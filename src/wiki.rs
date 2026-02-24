use serde::Deserialize;
use std::fs;
use std::path::Path;
use tracing::{info, warn};

#[derive(Debug, Clone, Deserialize, Default)]
pub struct WikiFrontmatter {
    pub title: Option<String>,
    pub topic: Option<String>,
    #[serde(default)]
    pub tags: Option<String>,
    #[serde(default)]
    pub see_also: Vec<SeeAlso>,
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct SeeAlso {
    pub label: String,
    pub url: String,
}

#[derive(Debug, Clone)]
pub struct WikiChunk {
    pub content: String,
    pub page_title: String,
    pub section: Option<String>,
    pub topic: Option<String>,
    pub see_also_json: String,
    pub source_file: String,
    pub source_url: String,
}

/// Derive a human-readable title from a filename.
/// e.g. "BVC-Server-Installation.md" -> "BVC Server Installation"
fn title_from_filename(filename: &str) -> String {
    filename
        .trim_end_matches(".md")
        .replace('-', " ")
        .replace("---", " - ")
}

/// Construct the embedding input text with metadata context.
pub fn embedding_text(chunk: &WikiChunk) -> String {
    let section = chunk
        .section
        .as_deref()
        .unwrap_or("Overview");
    let topic = chunk.topic.as_deref().unwrap_or("general");
    format!(
        "Title: {}\nSection: {}\nTopic: {}\n\n{}",
        chunk.page_title, section, topic, chunk.content
    )
}

/// Parse all wiki markdown files from a directory into chunks.
pub fn parse_wiki_dir(wiki_path: &str, wiki_base_url: &str) -> Vec<WikiChunk> {
    let dir = Path::new(wiki_path);
    if !dir.is_dir() {
        warn!("Wiki directory not found: {wiki_path}");
        return Vec::new();
    }

    let mut chunks = Vec::new();

    let mut entries: Vec<_> = fs::read_dir(dir)
        .expect("Failed to read wiki directory")
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path()
                .extension()
                .is_some_and(|ext| ext == "md")
        })
        .collect();
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let path = entry.path();
        let filename = entry.file_name().to_string_lossy().to_string();
        let file_content = match fs::read_to_string(&path) {
            Ok(c) => c,
            Err(e) => {
                warn!("Failed to read {filename}: {e}");
                continue;
            }
        };

        let page_name = filename.trim_end_matches(".md");
        let source_url = format!("{wiki_base_url}/{page_name}");

        let (frontmatter, body) = parse_frontmatter(&file_content);
        let page_title = frontmatter
            .title
            .clone()
            .unwrap_or_else(|| title_from_filename(&filename));
        let see_also_json =
            serde_json::to_string(&frontmatter.see_also).unwrap_or_else(|_| "[]".to_string());

        let body = body.trim();
        if body.is_empty() {
            continue;
        }

        // Chunk by size: small pages stay as one chunk, large pages split on ## headings
        if body.len() < 2000 {
            chunks.push(WikiChunk {
                content: body.to_string(),
                page_title: page_title.clone(),
                section: None,
                topic: frontmatter.topic.clone(),
                see_also_json: see_also_json.clone(),
                source_file: filename.clone(),
                source_url: source_url.clone(),
            });
        } else {
            let sections = split_by_headings(body);
            if sections.len() <= 1 {
                // No ## headings, keep as single chunk
                chunks.push(WikiChunk {
                    content: body.to_string(),
                    page_title: page_title.clone(),
                    section: None,
                    topic: frontmatter.topic.clone(),
                    see_also_json: see_also_json.clone(),
                    source_file: filename.clone(),
                    source_url: source_url.clone(),
                });
            } else {
                for (heading, section_content) in &sections {
                    if section_content.trim().is_empty() {
                        continue;
                    }
                    chunks.push(WikiChunk {
                        content: section_content.clone(),
                        page_title: page_title.clone(),
                        section: Some(heading.clone()),
                        topic: frontmatter.topic.clone(),
                        see_also_json: see_also_json.clone(),
                        source_file: filename.clone(),
                        source_url: source_url.clone(),
                    });
                }
            }
        }
    }

    info!("Parsed {} chunks from wiki", chunks.len());
    chunks
}

/// Parse YAML frontmatter from a markdown file.
fn parse_frontmatter(content: &str) -> (WikiFrontmatter, String) {
    match yaml_front_matter::YamlFrontMatter::parse::<WikiFrontmatter>(content) {
        Ok(doc) => (doc.metadata, doc.content),
        Err(_) => (WikiFrontmatter::default(), content.to_string()),
    }
}

/// Split markdown content by ## headings.
/// Returns Vec<(heading_text, section_content)>.
/// Content before the first ## heading gets heading "Introduction".
fn split_by_headings(content: &str) -> Vec<(String, String)> {
    let mut sections = Vec::new();
    let mut current_heading = "Introduction".to_string();
    let mut current_content = String::new();

    for line in content.lines() {
        if line.starts_with("## ") {
            // Save previous section
            if !current_content.trim().is_empty() {
                sections.push((current_heading.clone(), current_content.trim().to_string()));
            }
            current_heading = line.trim_start_matches("## ").trim().to_string();
            current_content = String::new();
        } else {
            current_content.push_str(line);
            current_content.push('\n');
        }
    }

    // Save last section
    if !current_content.trim().is_empty() {
        sections.push((current_heading, current_content.trim().to_string()));
    }

    sections
}
