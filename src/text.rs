use scraper::node::Node;
use scraper::{ElementRef, Html, Selector};

const MIN_CHUNK_CHARS: usize = 80;
const MAX_CHUNK_CHARS: usize = 350;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpokenBlock {
    Heading(String),
    Paragraph(String),
}

impl SpokenBlock {
    pub fn as_str(&self) -> &str {
        match self {
            SpokenBlock::Heading(s) | SpokenBlock::Paragraph(s) => s,
        }
    }
}

pub fn xhtml_sections_to_chunks(sections: &[String]) -> Vec<String> {
    let mut blocks = Vec::new();
    for xhtml in sections {
        extract_blocks(xhtml, &mut blocks);
    }

    let mut chunks = Vec::new();
    let mut prev_cue: Option<&str> = None;

    for block in &blocks {
        let text = block.as_str();
        if text.is_empty() {
            continue;
        }
        // Deduplicate consecutive omitted cues
        if matches!(text, "Code example omitted." | "Table omitted.") {
            if prev_cue == Some(text) {
                continue;
            }
            prev_cue = Some(text);
        } else {
            prev_cue = None;
        }

        match block {
            SpokenBlock::Heading(h) => {
                chunks.extend(chunk_text(&ensure_terminal_punct(h), MAX_CHUNK_CHARS));
            }
            SpokenBlock::Paragraph(p) => {
                chunks.extend(chunk_text(p, MAX_CHUNK_CHARS));
            }
        }
    }

    merge_short_chunks(chunks, MIN_CHUNK_CHARS, MAX_CHUNK_CHARS)
}

fn merge_short_chunks(chunks: Vec<String>, min_chars: usize, max_chars: usize) -> Vec<String> {
    let mut merged: Vec<String> = Vec::with_capacity(chunks.len());
    let mut pending = String::new();

    for chunk in chunks {
        if pending.is_empty() {
            if chunk.chars().count() < min_chars {
                pending = chunk;
            } else {
                merged.push(chunk);
            }
            continue;
        }

        let combined_len = pending.chars().count() + 1 + chunk.chars().count();
        if combined_len <= max_chars {
            pending.push(' ');
            pending.push_str(&chunk);
            if pending.chars().count() >= min_chars {
                merged.push(std::mem::take(&mut pending));
            }
        } else {
            merged.push(std::mem::take(&mut pending));
            if chunk.chars().count() < min_chars {
                pending = chunk;
            } else {
                merged.push(chunk);
            }
        }
    }

    if !pending.is_empty() {
        if let Some(last) = merged.last_mut()
            && last.chars().count() + 1 + pending.chars().count() <= max_chars
        {
            last.push(' ');
            last.push_str(&pending);
        } else {
            merged.push(pending);
        }
    }

    merged
}

fn extract_blocks(xhtml: &str, out: &mut Vec<SpokenBlock>) {
    let doc = Html::parse_document(xhtml);
    let body_sel = Selector::parse("body").unwrap();
    if let Some(body) = doc.select(&body_sel).next() {
        walk_element(body, out);
    } else {
        walk_element(doc.root_element(), out);
    }
}

fn is_skipped_container(el: ElementRef<'_>) -> bool {
    let tag = el.value().name();
    if matches!(
        tag,
        "script" | "style" | "nav" | "head" | "noscript" | "svg" | "math" | "figure" | "aside"
    ) {
        return true;
    }
    if matches!(el.attr("data-type"), Some("footnotes" | "footnote")) {
        return true;
    }
    if el
        .attr("epub:type")
        .is_some_and(|v| v.contains("footnote") || v.contains("endnote"))
    {
        return true;
    }
    if el
        .attr("class")
        .is_some_and(|c| c.split_whitespace().any(|cls| cls == "footnotes" || cls == "footnote"))
    {
        return true;
    }
    false
}

fn has_block_children(el: ElementRef<'_>) -> bool {
    el.child_elements().any(|child| {
        matches!(
            child.value().name(),
            "p" | "div"
                | "section"
                | "article"
                | "blockquote"
                | "ul"
                | "ol"
                | "dl"
                | "li"
                | "pre"
                | "table"
                | "h1"
                | "h2"
                | "h3"
                | "h4"
                | "h5"
                | "h6"
        )
    })
}

fn walk_element(el: ElementRef<'_>, out: &mut Vec<SpokenBlock>) {
    if is_skipped_container(el) {
        return;
    }

    match el.value().name() {
        "pre" => {
            out.push(SpokenBlock::Paragraph("Code example omitted.".into()));
        }
        "table" => {
            out.push(SpokenBlock::Paragraph("Table omitted.".into()));
        }
        "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
            let mut buf = String::new();
            collect_inline_text(el, &mut buf);
            let cleaned = normalize_text(&buf);
            if !cleaned.is_empty() {
                out.push(SpokenBlock::Heading(cleaned));
            }
        }
        "p" | "dt" | "dd" => {
            let mut buf = String::new();
            collect_inline_text(el, &mut buf);
            let cleaned = normalize_text(&buf);
            if !cleaned.is_empty() {
                out.push(SpokenBlock::Paragraph(cleaned));
            }
        }
        "li" => {
            if has_block_children(el) {
                for child in el.child_elements() {
                    walk_element(child, out);
                }
            } else {
                let mut buf = String::new();
                collect_inline_text(el, &mut buf);
                let cleaned = normalize_text(&buf);
                if !cleaned.is_empty() {
                    out.push(SpokenBlock::Paragraph(cleaned));
                }
            }
        }
        _ => {
            for child in el.child_elements() {
                walk_element(child, out);
            }
        }
    }
}

fn collect_inline_text(el: ElementRef<'_>, buf: &mut String) {
    for child in el.children() {
        match child.value() {
            Node::Text(t) => buf.push_str(&t.text),
            Node::Element(_) => {
                let Some(child_el) = ElementRef::wrap(child) else {
                    continue;
                };
                let tag = child_el.value().name();
                if matches!(tag, "sup" | "script" | "style" | "img" | "svg") {
                    continue;
                }
                if child_el.attr("data-type") == Some("noteref") {
                    continue;
                }
                if tag == "br" {
                    buf.push(' ');
                    continue;
                }
                collect_inline_text(child_el, buf);
            }
            _ => {}
        }
    }
}

fn normalize_text(raw: &str) -> String {
    let cleaned = raw.replace(['\u{00A0}', '\u{200B}', '\u{FEFF}'], " ");
    let mut out = String::with_capacity(cleaned.len());

    for token in cleaned.split_whitespace() {
        let trimmed = token.trim_matches(|c| matches!(c, '(' | ')' | '[' | ']' | '<' | '>'));
        if trimmed.starts_with("http://")
            || trimmed.starts_with("https://")
            || trimmed.starts_with("www.")
        {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(token);
    }

    out
}

fn ensure_terminal_punct(s: &str) -> String {
    if s.ends_with(['.', '?', '!', ':', ';']) {
        s.to_owned()
    } else {
        format!("{s}.")
    }
}

fn is_abbreviation(prefix: &str) -> bool {
    let last_word = prefix
        .split_whitespace()
        .last()
        .unwrap_or("")
        .trim_start_matches(|c: char| !c.is_alphanumeric());
    matches!(
        last_word,
        "e.g." | "i.e." | "etc." | "vs." | "Dr." | "Mr." | "Mrs." | "Ms." | "Prof." | "Fig." | "No." | "St."
    )
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut start = 0;
    let bytes = text.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let ch = text[i..].chars().next().unwrap();
        let next_i = i + ch.len_utf8();

        if matches!(ch, '.' | '?' | '!') {
            // Advance past optional closing quote/paren
            let mut end = next_i;
            while end < bytes.len() {
                let c = text[end..].chars().next().unwrap();
                if matches!(c, '"' | '\'' | '”' | '’' | ')' | ']') {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }

            let at_boundary = end == bytes.len()
                || text[end..].chars().next().is_some_and(char::is_whitespace);

            if at_boundary && !(ch == '.' && is_abbreviation(&text[start..next_i])) {
                let s = text[start..end].trim();
                if !s.is_empty() {
                    sentences.push(s.to_owned());
                }
                start = end;
                while start < bytes.len()
                    && text[start..].chars().next().is_some_and(char::is_whitespace)
                {
                    start += text[start..].chars().next().unwrap().len_utf8();
                }
                i = start;
                continue;
            }
        }
        i = next_i;
    }

    let tail = text[start..].trim();
    if !tail.is_empty() {
        sentences.push(tail.to_owned());
    }
    sentences
}

fn split_long_sentence(sentence: &str, max_chars: usize) -> Vec<String> {
    if sentence.chars().count() <= max_chars {
        return vec![sentence.to_owned()];
    }

    let mut parts = Vec::new();
    let mut current = String::new();

    for word in sentence.split_whitespace() {
        let extra = if current.is_empty() { 0 } else { 1 };
        if !current.is_empty() && current.chars().count() + extra + word.chars().count() > max_chars
        {
            parts.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(word);
    }

    if !current.is_empty() {
        parts.push(current);
    }
    parts
}

fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    if text.chars().count() <= max_chars {
        return vec![text.to_owned()];
    }

    let mut chunks = Vec::new();
    let mut current = String::new();

    for sentence in split_sentences(text) {
        if sentence.chars().count() > max_chars {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
            chunks.extend(split_long_sentence(&sentence, max_chars));
            continue;
        }

        let extra = if current.is_empty() { 0 } else { 1 };
        if !current.is_empty()
            && current.chars().count() + extra + sentence.chars().count() > max_chars
        {
            chunks.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(&sentence);
    }

    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

pub fn slugify(title: &str) -> String {
    let mut slug = String::with_capacity(title.len());
    let mut last_underscore = false;

    for c in title.chars() {
        if c.is_ascii_alphanumeric() {
            slug.push(c.to_ascii_lowercase());
            last_underscore = false;
        } else if !last_underscore && !slug.is_empty() {
            slug.push('_');
            last_underscore = true;
        }
    }

    slug.trim_end_matches('_').to_owned()
}
