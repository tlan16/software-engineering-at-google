use hf_hub::api::sync::ApiBuilder;
use log::info;
use qwen3_tts::audio::SAMPLE_RATE;
use qwen3_tts::{AudioBuffer, Language, Qwen3TTS, Speaker, SynthesisOptions, VoiceClonePrompt, auto_device};
use std::fs;
use std::io::{BufWriter, Write};
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const SPEECH_TOKENIZER_REPO: &str = "Qwen/Qwen3-TTS-Tokenizer-12Hz";
const TEXT_TOKENIZER_REPO: &str = "Qwen/Qwen2-0.5B";
const CHUNK_SILENCE_MS: usize = 300;
const DEFAULT_VOICE_DESIGN_INSTRUCT: &str =
    "A deep, calm, mature male voice with a steady audiobook narration pace.";

pub struct ChapterMeta<'a> {
    pub book_title: &'a str,
    pub author: &'a str,
    pub chapter_title: &'a str,
    pub track_num: usize,
    pub total_tracks: usize,
}

pub struct VoiceConfig<'a> {
    pub speaker: Speaker,
    pub instruct: Option<&'a str>,
    pub clone_prompt: Option<&'a VoiceClonePrompt>,
}

pub fn build_voice_clone_prompt(
    model: &Qwen3TTS,
    ref_audio_path: &Path,
    ref_text: Option<&str>,
) -> Result<VoiceClonePrompt, Box<dyn std::error::Error>> {
    let ref_audio = AudioBuffer::load(ref_audio_path)?;
    info!(
        "Loaded reference audio: {} ({:.2}s, {} Hz, mode={})",
        ref_audio_path.display(),
        ref_audio.duration(),
        ref_audio.sample_rate,
        if ref_text.is_some() { "ICL" } else { "x-vector" }
    );
    let prompt = model.create_voice_clone_prompt(&ref_audio, ref_text)?;
    Ok(prompt)
}

pub fn ensure_local_model(
    models_root: &Path,
    repo_id: &str,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let dir_name = repo_id.rsplit('/').next().unwrap_or(repo_id);
    let model_dir = models_root.join(dir_name);
    let st_dir = model_dir.join("speech_tokenizer");

    let needed = [
        model_dir.join("config.json"),
        model_dir.join("model.safetensors"),
        model_dir.join("tokenizer.json"),
        st_dir.join("model.safetensors"),
    ];
    if needed.iter().all(|p| p.exists()) {
        info!("Using local model: {}", model_dir.display());
        return Ok(model_dir);
    }

    fs::create_dir_all(&st_dir)?;
    let cache_dir = models_root.join(".hf-cache");
    info!(
        "Downloading model {} into {} ...",
        repo_id,
        cache_dir.display()
    );

    let api = ApiBuilder::new().with_cache_dir(cache_dir).build()?;
    let talker = api.model(repo_id.to_string());
    let speech_tok = api.model(SPEECH_TOKENIZER_REPO.to_string());
    let text_tok = api.model(TEXT_TOKENIZER_REPO.to_string());

    let links = [
        (talker.get("config.json")?, model_dir.join("config.json")),
        (
            talker.get("model.safetensors")?,
            model_dir.join("model.safetensors"),
        ),
        (
            text_tok.get("tokenizer.json")?,
            model_dir.join("tokenizer.json"),
        ),
        (
            speech_tok.get("model.safetensors")?,
            st_dir.join("model.safetensors"),
        ),
    ];

    for (src, dst) in links {
        let abs_src = fs::canonicalize(&src)?;
        if dst.exists() || dst.is_symlink() {
            fs::remove_file(&dst)?;
        }
        symlink(abs_src, dst)?;
    }

    Ok(model_dir)
}

pub fn load_model(
    models_root: &Path,
    repo_id: &str,
) -> Result<Qwen3TTS, Box<dyn std::error::Error>> {
    let model_dir = ensure_local_model(models_root, repo_id)?;
    let device = auto_device()?;
    info!("Qwen3-TTS device: {:?}", device);
    let model_path = model_dir
        .to_str()
        .ok_or("model directory path is not valid UTF-8")?;
    let model = Qwen3TTS::from_pretrained(model_path, device)?;
    Ok(model)
}

fn default_synthesis_options() -> SynthesisOptions {
    SynthesisOptions {
        temperature: 0.4,
        top_k: 20,
        top_p: 0.9,
        seed: Some(42),
        ..Default::default()
    }
}

fn synthesize_chunk(
    model: &Qwen3TTS,
    chunk: &str,
    voice: &VoiceConfig<'_>,
) -> Result<AudioBuffer, Box<dyn std::error::Error>> {
    let opts = default_synthesis_options();

    if let Some(prompt) = voice.clone_prompt {
        return Ok(model.synthesize_voice_clone(chunk, prompt, Language::English, Some(opts))?);
    }

    if model.supports_voice_design() {
        let instruct = voice.instruct.unwrap_or(DEFAULT_VOICE_DESIGN_INSTRUCT);
        return Ok(model.synthesize_voice_design(chunk, instruct, Language::English, Some(opts))?);
    }

    if let Some(instruct) = voice.instruct
        && !instruct.trim().is_empty()
        && model.supports_instruct()
    {
        let mut samples = Vec::new();
        for piece in model.synthesize_streaming_with_instruct(
            chunk,
            voice.speaker,
            Language::English,
            instruct,
            opts,
        )? {
            samples.extend_from_slice(&piece?.samples);
        }
        return Ok(AudioBuffer::new(samples, SAMPLE_RATE));
    }

    Ok(model.synthesize_with_voice(chunk, voice.speaker, Language::English, Some(opts))?)
}

pub fn synthesize_chapter_mka(
    model: &Qwen3TTS,
    voice: &VoiceConfig<'_>,
    chunks: &[String],
    ffmpeg: &Path,
    bitrate: &str,
    out_mka: &Path,
    meta: &ChapterMeta<'_>,
) -> Result<u64, Box<dyn std::error::Error>> {
    let parent = out_mka.parent().ok_or("invalid output mka path")?;
    let stem = out_mka
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or("invalid output mka filename")?;

    let tmp_audio = parent.join(format!(".tmp_{stem}.audio.mka"));
    let tmp_srt = parent.join(format!(".tmp_{stem}.srt"));
    let tmp_final = parent.join(format!(".tmp_{stem}.final.mka"));

    let mut child = Command::new(ffmpeg)
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "f32le",
            "-ar",
            &SAMPLE_RATE.to_string(),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-c:a",
            "libopus",
            "-b:a",
            bitrate,
            "-vbr",
            "on",
            "-compression_level",
            "10",
            "-application",
            "voip",
            "-f",
            "matroska",
        ])
        .arg(&tmp_audio)
        .stdin(Stdio::piped())
        .spawn()?;

    let stdin = child.stdin.take().ok_or("failed to open ffmpeg stdin")?;
    let mut writer = BufWriter::new(stdin);

    let silence_samples = (SAMPLE_RATE as usize * CHUNK_SILENCE_MS) / 1000;
    let silence_bytes = vec![0u8; silence_samples * 4];

    let mut total_samples: u64 = 0;
    let mut srt = String::new();

    for (i, chunk) in chunks.iter().enumerate() {
        let audio = synthesize_chunk(model, chunk, voice)?;
        let start_ms = samples_to_ms(total_samples);

        for &sample in &audio.samples {
            writer.write_all(&sample.clamp(-1.0, 1.0).to_le_bytes())?;
        }
        total_samples += audio.samples.len() as u64;
        let end_ms = samples_to_ms(total_samples);

        srt.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            format_srt_time(start_ms),
            format_srt_time(end_ms),
            chunk
        ));

        if i + 1 < chunks.len() {
            writer.write_all(&silence_bytes)?;
            total_samples += silence_samples as u64;
        }

        if (i + 1) % 10 == 0 || i + 1 == chunks.len() {
            info!(
                "  chunk {}/{} ({:.1}s audio)",
                i + 1,
                chunks.len(),
                total_samples as f64 / SAMPLE_RATE as f64
            );
        }
    }

    writer.flush()?;
    drop(writer);

    let status = child.wait()?;
    if !status.success() {
        return Err(format!("ffmpeg opus encode failed with status {status}").into());
    }

    fs::write(&tmp_srt, srt)?;

    let track_tag = format!("{}/{}", meta.track_num, meta.total_tracks);
    let mux_status = Command::new(ffmpeg)
        .args(["-y", "-loglevel", "error", "-i"])
        .arg(&tmp_audio)
        .arg("-i")
        .arg(&tmp_srt)
        .args([
            "-map",
            "0:a",
            "-map",
            "1:s",
            "-c:a",
            "copy",
            "-c:s",
            "srt",
            "-metadata",
            &format!("title={}", meta.chapter_title),
            "-metadata",
            &format!("album={}", meta.book_title),
            "-metadata",
            &format!("artist={}", meta.author),
            "-metadata",
            &format!("track={track_tag}"),
            "-f",
            "matroska",
        ])
        .arg(&tmp_final)
        .status()?;

    let _ = fs::remove_file(&tmp_audio);
    let _ = fs::remove_file(&tmp_srt);

    if !mux_status.success() {
        let _ = fs::remove_file(&tmp_final);
        return Err(format!("ffmpeg srt mux failed with status {mux_status}").into());
    }

    fs::rename(&tmp_final, out_mka)?;
    Ok(samples_to_ms(total_samples))
}

pub fn probe_duration_ms(ffmpeg: &Path, mka_path: &Path) -> Option<u64> {
    let ffprobe = ffmpeg
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join("ffprobe"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("ffprobe"));

    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
        ])
        .arg(mka_path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let secs: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    Some((secs * 1000.0).round() as u64)
}

fn samples_to_ms(samples: u64) -> u64 {
    samples * 1000 / SAMPLE_RATE as u64
}

fn format_srt_time(ms: u64) -> String {
    let hours = ms / 3_600_000;
    let mins = (ms % 3_600_000) / 60_000;
    let secs = (ms % 60_000) / 1_000;
    let millis = ms % 1_000;
    format!("{hours:02}:{mins:02}:{secs:02},{millis:03}")
}
