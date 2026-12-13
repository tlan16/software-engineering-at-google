use clap::Parser;
use clap::builder::{PathBufValueParser, TypedValueParser};
use clap_verbosity_flag::{InfoLevel, Verbosity};
use log::info;
use rbook::Epub;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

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

    #[command(flatten)]
    verbosity: Verbosity<InfoLevel>,
}

struct Chapter {
    title: String,
    content: String,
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


fn extract_chapters_spine(epub: &Epub) -> Result<Vec<Chapter>, Box<dyn std::error::Error>> {
    let mut toc_titles: HashMap<String, String> = HashMap::new();
    if let Some(root) = epub.toc().contents() {
        for entry in root.iter() { // d=1 only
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
            chapters.push(Chapter { title: title.clone(), content: xhtml });
        } else if let Some(last) = chapters.last_mut() {
            last.content.push_str(&xhtml);
        } else {
            chapters.push(Chapter { title: "Frontmatter".into(), content: xhtml });
        }
    }
    Ok(chapters)
}

fn process_epub(
    epub_path: &Path,
    _output_dir: Option<&PathBuf>,
    _llm_dir: &Path,
    _ffmpeg: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let epub = Epub::open(epub_path)?;
    let chapters = extract_chapters_spine(&epub)?;
    for chapter in chapters {
        info!("Chapter: {}", chapter.title);
    }
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    env_logger::Builder::new()
        .filter_level(cli.verbosity.into())
        .init();
    info!("epub: {}", cli.epub.display());
    info!("llm_dir: {}", cli.llm_dir.display());
    info!("ffmpeg: {}", cli.ffmpeg.display());
    process_epub(&cli.epub, cli.output_dir.as_ref(), &cli.llm_dir, &cli.ffmpeg).unwrap();
}
