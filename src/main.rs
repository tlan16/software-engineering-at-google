mod text;
mod tts;

use clap::Parser;
use clap::builder::{PathBufValueParser, TypedValueParser};
use clap_verbosity_flag::{InfoLevel, Verbosity};
use log::info;
use qwen3_tts::Speaker;
use rbook::Epub;
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tts::{ChapterMeta, VoiceConfig};

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Cli {
    #[arg(long, value_parser = PathBufValueParser::new().try_map(validate_file))]
    epub: PathBuf,

    #[arg(long, value_parser = PathBufValueParser::new().try_map(validate_folder))]
    output_dir: Option<PathBuf>,

    #[arg(long, default_value = "models")]
    llm_dir: PathBuf,

    #[arg(long, default_value = "ffmpeg", value_parser = PathBufValueParser::new().try_map(validate_ffmpeg))]
    ffmpeg: PathBuf,

    #[arg(long, default_value = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")]
    model: String,

    #[arg(long, default_value = "ryan")]
    speaker: String,

    #[arg(long)]
    instruct: Option<String>,

    #[arg(long, value_parser = PathBufValueParser::new().try_map(validate_file))]
    ref_audio: Option<PathBuf>,

    /// Transcript of --ref-audio for ICL cloning (prefix with @ to read from file)
    #[arg(long)]
    ref_text: Option<String>,

    #[arg(long, default_value = "24k")]
    bitrate: String,

    #[arg(long)]
    only_chapter: Option<usize>,

    #[arg(long, default_value_t = false)]
    skip_tts: bool,

    #[command(flatten)]
    verbosity: Verbosity<InfoLevel>,
}

struct Chapter {
    title: String,
    sections: Vec<String>,
}

struct ProcessedChapter {
    num: usize,
    title: String,
    slug: String,
    txt_name: String,
    chunks: Vec<String>,
}

#[derive(Serialize)]
struct BookManifest {
    title: String,
    author: String,
    cover: Option<String>,
    chapters: Vec<ManifestChapter>,
}

#[derive(Serialize)]
struct ManifestChapter {
    index: usize,
    title: String,
    file: String,
    duration_ms: u64,
    bytes: u64,
}

fn validate_folder(path: PathBuf) -> Result<PathBuf, String> {
    if !path.is_dir() {
        return Err(format!("not an existing folder: {}", path.display()));
    }
    Ok(path)
}

fn validate_file(path: PathBuf) -> Result<PathBuf, String> {
    if !path.is_file() {
        return Err(format!("not an existing file: {}", path.display()));
    }
    Ok(path)
}

fn validate_ffmpeg(path: PathBuf) -> Result<PathBuf, String> {
    if path.components().count() > 1 && !path.is_file() {
        return Err(format!("ffmpeg binary not found: {}", path.display()));
    }
    Ok(path)
}

fn resolve_ref_text(raw: Option<&str>) -> Result<Option<String>, Box<dyn std::error::Error>> {
    let Some(s) = raw else {
        return Ok(None);
    };
    if let Some(path) = s.strip_prefix('@') {
        Ok(Some(fs::read_to_string(path)?.trim().to_owned()))
    } else {
        Ok(Some(s.trim().to_owned()))
    }
}

fn should_skip_chapter(title: &str, book_title: Option<&str>) -> bool {
    title == "Frontmatter"
        || title.eq_ignore_ascii_case("Index")
        || title.starts_with("Part ")
        || book_title.is_some_and(|bt| bt == title || bt.starts_with(title))
}

fn extract_chapters_spine(epub: &Epub) -> Result<Vec<Chapter>, Box<dyn std::error::Error>> {
    let mut toc_titles: HashMap<String, String> = HashMap::new();
    if let Some(root) = epub.toc().contents() {
        for entry in root.iter() {
            // d=1 only
            if let Some(href) = entry.href() {
                toc_titles
                    .entry(href.path().as_str().to_owned())
                    .or_insert_with(|| entry.label().to_owned());
            }
        }
    }

    let mut chapters: Vec<Chapter> = Vec::new();
    for item in epub.reader() {
        let data = item?;
        let path = data.manifest_entry().href().path().as_str();
        let xhtml = data.into_string();

        if let Some(title) = toc_titles.get(path) {
            chapters.push(Chapter {
                title: title.clone(),
                sections: vec![xhtml],
            });
        } else if let Some(last) = chapters.last_mut() {
            last.sections.push(xhtml);
        } else {
            chapters.push(Chapter {
                title: "Frontmatter".into(),
                sections: vec![xhtml],
            });
        }
    }

    let book_title = epub.metadata().title().map(|t| t.value().to_owned());
    chapters.retain(|c| !should_skip_chapter(&c.title, book_title.as_deref()));

    Ok(chapters)
}

fn extract_cover(
    epub: &Epub,
    dest_dir: &Path,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    let Some(cover) = epub.manifest().cover_image() else {
        return Ok(None);
    };
    let kind = cover.kind();
    let ext = match kind.subtype() {
        "jpeg" => "jpg",
        other => other,
    };
    let filename = format!("cover.{ext}");
    fs::write(dest_dir.join(&filename), cover.read_bytes()?)?;
    Ok(Some(filename))
}

async fn extract_chapters_parallel(
    chapters: Vec<Chapter>,
    text_dir: Option<PathBuf>,
) -> Result<Vec<ProcessedChapter>, Box<dyn std::error::Error>> {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let semaphore = Arc::new(Semaphore::new(cores));
    let mut join_set = JoinSet::new();

    for (idx, chapter) in chapters.into_iter().enumerate() {
        let num = idx + 1;
        let permit = semaphore.clone().acquire_owned().await?;
        let text_dir = text_dir.clone();

        join_set.spawn_blocking(move || -> Result<ProcessedChapter, String> {
            let _permit = permit;
            let slug = text::slugify(&chapter.title);
            let chunks = text::xhtml_sections_to_chunks(&chapter.sections);
            let txt_name = format!("{num:02}_{slug}.txt");

            if let Some(dir) = &text_dir {
                fs::write(dir.join(&txt_name), chunks.join("\n") + "\n")
                    .map_err(|e| format!("failed to write {txt_name}: {e}"))?;
            }

            Ok(ProcessedChapter {
                num,
                title: chapter.title,
                slug,
                txt_name,
                chunks,
            })
        });
    }

    let mut processed = Vec::new();
    while let Some(res) = join_set.join_next().await {
        processed.push(res??);
    }
    processed.sort_by_key(|c| c.num);
    Ok(processed)
}

async fn process_epub(cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    let speaker: Speaker = cli.speaker.parse()?;
    let epub = Epub::open(&cli.epub)?;
    let book_title = epub
        .metadata()
        .title()
        .map(|t| t.value().to_owned())
        .unwrap_or_else(|| "Untitled".to_owned());
    let author = epub
        .metadata()
        .creators()
        .next()
        .map(|c| c.value().to_owned())
        .unwrap_or_default();

    let chapters = extract_chapters_spine(&epub)?;
    let total_chapters = chapters.len();

    let text_dir = cli.output_dir.as_ref().map(|d| d.join("text"));
    let book_dir = cli.output_dir.as_ref().map(|d| d.join("book"));

    if let Some(dir) = &text_dir {
        fs::create_dir_all(dir)?;
    }
    if let Some(dir) = &book_dir {
        fs::create_dir_all(dir)?;
    }

    let cover_name = if let Some(dir) = &book_dir {
        let name = extract_cover(&epub, dir)?;
        if let Some(ref f) = name {
            info!("Cover extracted: {}", dir.join(f).display());
        }
        name
    } else {
        None
    };

    // Phase 1: parallel XHTML -> TTS-ready chunks (capped at CPU core count)
    let processed = extract_chapters_parallel(chapters, text_dir).await?;
    let mut manifest_lines = Vec::with_capacity(processed.len());
    for ch in &processed {
        let total_chars: usize = ch.chunks.iter().map(|c| c.chars().count()).sum();
        info!(
            "[{:02}/{total_chapters:02}] {} ({} chunks, {} chars)",
            ch.num,
            ch.title,
            ch.chunks.len(),
            total_chars
        );
        manifest_lines.push(format!("{:02}\t{}\t{}", ch.num, ch.title, ch.txt_name));
    }

    if let Some(out_dir) = &cli.output_dir {
        fs::write(out_dir.join("chapters.tsv"), manifest_lines.join("\n") + "\n")?;
    }

    if cli.skip_tts {
        return Ok(());
    }

    let Some(book_dir) = book_dir else {
        info!("No --output-dir provided; skipping TTS.");
        return Ok(());
    };

    // Phase 2: lazy-load model (and voice clone prompt) only if a chapter needs synthesis
    let ref_text = resolve_ref_text(cli.ref_text.as_deref())?;
    let mut model = None;
    let mut clone_prompt = None;
    let mut manifest_chapters = Vec::new();

    for ch in &processed {
        if cli.only_chapter.is_some_and(|only| only != ch.num) {
            continue;
        }
        if ch.chunks.is_empty() {
            continue;
        }

        let mka_name = format!("{:02}_{}.mka", ch.num, ch.slug);
        let mka_path = book_dir.join(&mka_name);

        let duration_ms = if mka_path.exists() {
            info!("[{:02}] Skipping existing {}", ch.num, mka_path.display());
            tts::probe_duration_ms(&cli.ffmpeg, &mka_path).unwrap_or(0)
        } else {
            if model.is_none() {
                let loaded = tts::load_model(&cli.llm_dir, &cli.model)?;
                if let Some(ref_audio) = &cli.ref_audio {
                    clone_prompt = Some(tts::build_voice_clone_prompt(
                        &loaded,
                        ref_audio,
                        ref_text.as_deref(),
                    )?);
                }
                model = Some(loaded);
            }
            info!(
                "[{:02}] Synthesizing {} -> {}",
                ch.num,
                ch.title,
                mka_path.display()
            );
            let voice = VoiceConfig {
                speaker,
                instruct: cli.instruct.as_deref(),
                clone_prompt: clone_prompt.as_ref(),
            };
            let meta = ChapterMeta {
                book_title: &book_title,
                author: &author,
                chapter_title: &ch.title,
                track_num: ch.num,
                total_tracks: total_chapters,
            };
            tts::synthesize_chapter_mka(
                model.as_ref().unwrap(),
                &voice,
                &ch.chunks,
                &cli.ffmpeg,
                &cli.bitrate,
                &mka_path,
                &meta,
            )?
        };

        let bytes = fs::metadata(&mka_path)?.len();
        manifest_chapters.push(ManifestChapter {
            index: ch.num,
            title: ch.title.clone(),
            file: mka_name,
            duration_ms,
            bytes,
        });
    }

    let manifest = BookManifest {
        title: book_title,
        author,
        cover: cover_name,
        chapters: manifest_chapters,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    fs::write(book_dir.join("manifest.json"), manifest_json + "\n")?;
    info!(
        "Manifest written: {}",
        book_dir.join("manifest.json").display()
    );

    Ok(())
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    env_logger::Builder::new()
        .filter_level(cli.verbosity.into())
        .init();
    info!("epub: {}", cli.epub.display());
    info!("llm_dir: {}", cli.llm_dir.display());
    info!("ffmpeg: {}", cli.ffmpeg.display());
    process_epub(&cli).await.unwrap();
}
