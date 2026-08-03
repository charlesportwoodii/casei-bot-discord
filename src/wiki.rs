use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};
use tracing::{info, warn};

#[derive(Debug, Clone, Deserialize, Default)]
pub struct WikiFrontmatter {
    pub title: Option<String>,
    pub description: Option<String>,
}

#[derive(Debug, Clone)]
pub struct WikiChunk {
    pub content: String,
    pub page_title: String,
    pub description: Option<String>,
    pub section: Option<String>,
    pub topic: Option<String>,
    /// Path relative to the content root, e.g. "player/groups.md". Unique
    /// across the tree, unlike a bare filename now that index.md repeats.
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
    let section = chunk.section.as_deref().unwrap_or("Overview");
    let topic = chunk.topic.as_deref().unwrap_or("general");
    let description = chunk.description.as_deref().unwrap_or("");
    format!(
        "Title: {}\nDescription: {}\nTopic: {}\nSection: {}\n\n{}",
        chunk.page_title, description, topic, section, chunk.content
    )
}

/// Every `.md` file under `root`, at any depth, in a deterministic order.
pub fn find_markdown_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    collect_markdown(root, &mut out);
    out.sort();
    out
}

fn collect_markdown(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            warn!("Failed to read wiki directory {}: {e}", dir.display());
            return;
        }
    };
    for entry in entries.filter_map(|e| e.ok()) {
        let path = entry.path();
        if path.is_dir() {
            collect_markdown(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "md") {
            out.push(path);
        }
    }
}

/// Map a path relative to the content root onto its Starlight URL.
/// `index.md` collapses to its directory: `player/index.md` -> `{base}/player/`.
/// Every URL ends in a slash, matching Starlight's trailing-slash routes.
pub fn page_url(base_url: &str, rel: &Path) -> String {
    let base = base_url.trim_end_matches('/');
    let mut parts: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().to_string())
        .collect();

    if let Some(last) = parts.last_mut() {
        let stem = last.trim_end_matches(".md").to_string();
        if stem == "index" {
            parts.pop();
        } else {
            *last = stem;
        }
    }

    if parts.is_empty() {
        format!("{base}/")
    } else {
        format!("{base}/{}/", parts.join("/"))
    }
}

/// The directory tree is the taxonomy now: the first path segment is the topic.
/// Pages at the content root (only `index.md`) are "general".
pub fn topic_from_path(rel: &Path) -> Option<String> {
    let parts: Vec<_> = rel.components().collect();
    if parts.len() < 2 {
        return Some("general".to_string());
    }
    Some(parts[0].as_os_str().to_string_lossy().to_string())
}

/// Strip presentational HTML so it never reaches an embedding or an answer.
/// `<div class="shot">…</div>` blocks are alt-text for a screenshot and go
/// whole; other tags lose the tag and keep their text. Code spans and fenced
/// blocks are protected, because `<code>`-like text is legitimate there.
pub fn sanitize_markdown(body: &str) -> String {
    let shot = regex_lite::Regex::new(r#"(?s)<div class="shot">.*?</div>"#).unwrap();
    let without_shots = shot.replace_all(body, "");

    let tag = regex_lite::Regex::new(r"</?[a-zA-Z][a-zA-Z0-9-]*[^>]*>").unwrap();
    let mut out = String::with_capacity(without_shots.len());
    let mut in_fence = false;

    for line in without_shots.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            out.push_str(line);
            out.push('\n');
            continue;
        }
        if in_fence || line.contains('`') {
            out.push_str(line);
        } else {
            out.push_str(&tag.replace_all(line, ""));
        }
        out.push('\n');
    }
    out.trim().to_string()
}

/// Combine adjacent sections until each chunk clears `min_chars`, never
/// exceeding `max_chars`. A merged chunk is labelled with the first heading
/// that contributed to it. Called per-page, so merging never crosses a file.
fn merge_sections(
    sections: Vec<(String, String)>,
    min_chars: usize,
    max_chars: usize,
) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut heading: Option<String> = None;
    let mut buf = String::new();

    for (h, content) in sections {
        let content = content.trim();
        if content.is_empty() {
            continue;
        }

        // A single section wider than the cap is split on paragraph breaks.
        if content.len() > max_chars {
            flush(&mut out, &mut heading, &mut buf);
            for piece in split_on_paragraphs(content, max_chars) {
                out.push((h.clone(), piece));
            }
            continue;
        }

        // Only flush early when the section genuinely will not fit. An
        // undersized buffer always absorbs the next section, whatever its size —
        // flushing it first is what leaves stranded sub-floor chunks (a page's
        // short intro before its first `##` is the common case).
        if !buf.is_empty() && buf.len() + content.len() + 2 > max_chars {
            flush(&mut out, &mut heading, &mut buf);
        }
        if heading.is_none() {
            heading = Some(h.clone());
        }
        if !buf.is_empty() {
            buf.push_str("\n\n");
        }
        buf.push_str(content);

        if buf.len() >= min_chars {
            flush(&mut out, &mut heading, &mut buf);
        }
    }

    // Whatever is left is under the floor. Fold it into the previous chunk if
    // one exists and there is room; otherwise it stands alone (single-section page).
    if !buf.is_empty() {
        match out.last_mut() {
            Some(last) if last.1.len() + buf.len() + 2 <= max_chars => {
                last.1.push_str("\n\n");
                last.1.push_str(&buf);
            }
            _ => out.push((
                heading.unwrap_or_else(|| "Introduction".to_string()),
                buf.clone(),
            )),
        }
        buf.clear();
    }

    out
}

fn flush(out: &mut Vec<(String, String)>, heading: &mut Option<String>, buf: &mut String) {
    if !buf.is_empty() {
        out.push((
            heading.take().unwrap_or_else(|| "Introduction".to_string()),
            std::mem::take(buf),
        ));
    }
    // `take()` above already cleared it; this keeps the postcondition explicit
    // for the oversized-section path, which flushes an empty buffer.
    *heading = None;
}

/// Break an oversized section on blank lines, packing up to `max_chars`.
fn split_on_paragraphs(content: &str, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    for para in content.split("\n\n") {
        if !buf.is_empty() && buf.len() + para.len() + 2 > max_chars {
            out.push(std::mem::take(&mut buf));
        }
        if !buf.is_empty() {
            buf.push_str("\n\n");
        }
        buf.push_str(para);
    }
    if !buf.is_empty() {
        out.push(buf);
    }
    out
}

/// Parse a Starlight docs tree into chunks. `content_root` is the directory
/// holding the markdown (the `src/content/docs/wiki` subdir), not the repo root.
pub fn parse_wiki_dir(
    content_root: &str,
    wiki_base_url: &str,
    min_chars: usize,
    max_chars: usize,
) -> Vec<WikiChunk> {
    let root = Path::new(content_root);
    if !root.is_dir() {
        warn!("Wiki content directory not found: {content_root}");
        return Vec::new();
    }

    let mut chunks = Vec::new();

    for path in find_markdown_files(root) {
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        let rel_str = rel.to_string_lossy().replace('\\', "/");

        let file_content = match fs::read_to_string(&path) {
            Ok(c) => c,
            Err(e) => {
                warn!("Failed to read {rel_str}: {e}");
                continue;
            }
        };

        let (frontmatter, body) = parse_frontmatter(&file_content);
        let page_title = frontmatter.title.clone().unwrap_or_else(|| {
            title_from_filename(&path.file_name().unwrap_or_default().to_string_lossy())
        });
        let source_url = page_url(wiki_base_url, rel);
        let topic = topic_from_path(rel);

        let body = sanitize_markdown(&body);
        if body.trim().is_empty() {
            continue;
        }

        let sections = merge_sections(split_by_headings(&body), min_chars, max_chars);
        let single = sections.len() == 1;

        for (heading, content) in sections {
            chunks.push(WikiChunk {
                content,
                page_title: page_title.clone(),
                description: frontmatter.description.clone(),
                // A page that produced one chunk has no meaningful subsection.
                section: if single { None } else { Some(heading) },
                topic: topic.clone(),
                source_file: rel_str.clone(),
                source_url: source_url.clone(),
            });
        }
    }

    info!("Parsed {} chunks from wiki", chunks.len());
    chunks
}

/// Parse standard Astro/Starlight YAML frontmatter: `---\n{yaml}\n---`.
/// Unknown keys (`sidebar`) are ignored. Anything else is all body.
fn parse_frontmatter(content: &str) -> (WikiFrontmatter, String) {
    if !(content.starts_with("---\n") || content.starts_with("---\r\n")) {
        return (WikiFrontmatter::default(), content.to_string());
    }
    let search_from = if content.starts_with("---\r\n") { 5 } else { 4 };
    let Some(end_offset) = content[search_from..].find("\n---") else {
        return (WikiFrontmatter::default(), content.to_string());
    };

    let yaml_str = &content[search_from..search_from + end_offset];
    let body = content[search_from + end_offset + 4..]
        .trim_start_matches('\r')
        .trim_start_matches('\n');

    match serde_yaml::from_str::<WikiFrontmatter>(yaml_str) {
        Ok(fm) => (fm, body.to_string()),
        Err(e) => {
            warn!("Failed to parse frontmatter YAML: {e}");
            (WikiFrontmatter::default(), content.to_string())
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_markdown_at_every_depth_sorted() {
        let root = tempfile::tempdir().unwrap();
        let p = root.path();
        std::fs::create_dir_all(p.join("server/java-mod")).unwrap();
        std::fs::create_dir_all(p.join("player")).unwrap();
        std::fs::write(p.join("index.md"), "x").unwrap();
        std::fs::write(p.join("player/groups.md"), "x").unwrap();
        std::fs::write(p.join("server/java-mod/fabric.md"), "x").unwrap();
        std::fs::write(p.join("player/notes.txt"), "x").unwrap();

        let found = find_markdown_files(p);
        let rel: Vec<String> = found
            .iter()
            .map(|f| {
                f.strip_prefix(p)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();

        assert_eq!(
            rel,
            vec!["index.md", "player/groups.md", "server/java-mod/fabric.md"]
        );
    }

    #[test]
    fn derives_starlight_urls() {
        let base = "https://www.bedrockvoicechat.com/wiki";
        assert_eq!(page_url(base, Path::new("index.md")), format!("{base}/"));
        assert_eq!(
            page_url(base, Path::new("player/index.md")),
            format!("{base}/player/")
        );
        assert_eq!(
            page_url(base, Path::new("player/groups.md")),
            format!("{base}/player/groups/")
        );
        assert_eq!(
            page_url(base, Path::new("server/java-mod/fabric.md")),
            format!("{base}/server/java-mod/fabric/")
        );
    }

    #[test]
    fn trailing_slash_on_base_does_not_double_up() {
        assert_eq!(
            page_url("https://example.com/wiki/", Path::new("player/groups.md")),
            "https://example.com/wiki/player/groups/"
        );
    }

    fn secs(v: &[(&str, &str)]) -> Vec<(String, String)> {
        v.iter()
            .map(|(h, c)| (h.to_string(), c.to_string()))
            .collect()
    }

    #[test]
    fn undersized_buffer_absorbs_the_next_section_whatever_its_size() {
        // A short intro followed by a full-size section must NOT leave the intro
        // stranded as its own sub-floor chunk — that was a real regression.
        let input = secs(&[("Introduction", "tiny"), ("Creating one", &"c".repeat(500))]);
        let out = merge_sections(input, 400, 1800);
        assert_eq!(out.len(), 1, "the intro must be absorbed, not stranded");
        assert_eq!(out[0].0, "Introduction", "keeps the first heading");
        assert!(out[0].1.contains("tiny") && out[0].1.contains("ccc"));
    }

    #[test]
    fn accumulates_small_sections_until_the_floor_then_emits() {
        let input = secs(&[
            ("A", &"a".repeat(100)),
            ("B", &"b".repeat(100)),
            ("C", &"c".repeat(500)),
            ("D", &"d".repeat(450)),
        ]);
        let out = merge_sections(input, 400, 1800);
        // A+B+C crosses the floor and is emitted; D then stands on its own.
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].0, "A");
        assert!(out[0].1.contains("aaa") && out[0].1.contains("bbb") && out[0].1.contains("ccc"));
        assert_eq!(out[1].0, "D");
        assert!(out.iter().all(|(_, c)| c.len() >= 400));
    }

    #[test]
    fn tiny_trailing_section_never_stands_alone() {
        let input = secs(&[("A", &"a".repeat(500)), ("B", "x")]);
        let out = merge_sections(input, 400, 1800);
        assert_eq!(
            out.len(),
            1,
            "a 1-char tail must fold into the previous chunk"
        );
        assert!(out[0].1.contains("x"));
    }

    #[test]
    fn oversized_section_splits_on_paragraphs() {
        let para = format!("{}\n\n{}", "a".repeat(1200), "b".repeat(1200));
        let out = merge_sections(secs(&[("Big", &para)]), 400, 1800);
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|(_, c)| c.len() <= 1800));
        assert!(out.iter().all(|(h, _)| h == "Big"));
    }

    #[test]
    fn empty_input_yields_nothing() {
        assert!(merge_sections(Vec::new(), 400, 1800).is_empty());
    }

    #[test]
    fn removes_screenshot_placeholders_entirely() {
        let raw = "Intro line.\n\n<div class=\"shot\"><span>Group panel in the sidebar</span></div>\n\nNext line.";
        let out = sanitize_markdown(raw);
        assert!(!out.contains("Group panel"));
        assert!(out.contains("Intro line."));
        assert!(out.contains("Next line."));
    }

    #[test]
    fn strips_other_tags_but_keeps_their_text() {
        let out = sanitize_markdown("A <small>tiny note</small> here.");
        assert_eq!(out.trim(), "A tiny note here.");
    }

    #[test]
    fn leaves_code_fences_and_inline_code_alone() {
        let raw = "Run this:\n\n```sh\ngit clone x\n```\n\nOr `/bvc:groupjoin <code>` in game.";
        let out = sanitize_markdown(raw);
        assert!(out.contains("git clone x"));
        assert!(out.contains("/bvc:groupjoin <code>"));
    }

    #[test]
    fn parses_starlight_frontmatter_ignoring_sidebar() {
        let raw = "---\ntitle: Groups\ndescription: Talk to your party.\nsidebar:\n  label: Groups\n  order: 4\n---\n\nBody text here.\n";
        let (fm, body) = parse_frontmatter(raw);
        assert_eq!(fm.title.as_deref(), Some("Groups"));
        assert_eq!(fm.description.as_deref(), Some("Talk to your party."));
        assert_eq!(body.trim(), "Body text here.");
    }

    #[test]
    fn metadata_comment_block_is_no_longer_special() {
        // The old GitHub-wiki format must be treated as ordinary body text now.
        let raw = "Body.\n\n<!-- metadata\ntopic: audio\n-->\n";
        let (fm, body) = parse_frontmatter(raw);
        assert!(fm.title.is_none());
        assert!(body.contains("<!-- metadata"));
    }

    /// Profile the real Starlight tree. Parse-only, so it needs no API key and
    /// costs nothing. Point it at a clone with:
    ///   WIKI_PROFILE_PATH=../bvc-pages-src/src/content/docs/wiki \
    ///     cargo test profiles_the_real_wiki -- --ignored --nocapture
    #[test]
    #[ignore = "requires a local clone; set WIKI_PROFILE_PATH"]
    fn profiles_the_real_wiki() {
        let path = std::env::var("WIKI_PROFILE_PATH")
            .expect("set WIKI_PROFILE_PATH to the content root of a wiki clone");
        let chunks = parse_wiki_dir(&path, "https://www.bedrockvoicechat.com/wiki", 400, 1800);

        let files: std::collections::HashSet<&str> =
            chunks.iter().map(|c| c.source_file.as_str()).collect();
        let sizes: Vec<usize> = chunks.iter().map(|c| c.content.len()).collect();
        let total: usize = sizes.iter().sum();
        let under_floor = sizes.iter().filter(|&&s| s < 400).count();

        println!("chunks       : {}", chunks.len());
        println!("source files : {}", files.len());
        println!("avg size     : {}", total / chunks.len().max(1));
        println!("min / max    : {:?} / {:?}", sizes.iter().min(), sizes.iter().max());
        println!("under 400    : {under_floor}");

        let mut small: Vec<_> = chunks.iter().filter(|c| c.content.len() < 400).collect();
        small.sort_by_key(|c| c.content.len());
        println!("--- smallest 12 under-floor chunks ---");
        for c in small.iter().take(12) {
            println!(
                "  {:4} | {} > {}",
                c.content.len(),
                c.source_file,
                c.section.as_deref().unwrap_or("(whole page)")
            );
        }
        let per_file: std::collections::HashMap<&str, usize> =
            small.iter().fold(std::collections::HashMap::new(), |mut m, c| {
                *m.entry(c.source_file.as_str()).or_insert(0) += 1;
                m
            });
        let multi = per_file.values().filter(|&&n| n > 1).count();
        println!(
            "under-floor spread: {} files, {} of them with >1",
            per_file.len(),
            multi
        );

        assert!(!chunks.is_empty(), "parsed nothing — recursive walk regressed");
        assert!(
            sizes.iter().all(|&s| s <= 1800),
            "a chunk exceeded the max; merge/split is wrong"
        );
        assert!(
            chunks.iter().all(|c| c.source_url.ends_with('/')),
            "every Starlight URL must end in a slash"
        );
        assert!(
            chunks.iter().all(|c| !c.source_url.contains("/index")),
            "index.md must collapse to its directory"
        );
    }

    #[test]
    fn parses_a_starlight_tree_end_to_end() {
        let root = tempfile::tempdir().unwrap();
        let p = root.path();
        std::fs::create_dir_all(p.join("player")).unwrap();
        std::fs::write(
            p.join("player/groups.md"),
            format!(
                "---\ntitle: Groups\ndescription: Talk to your party.\nsidebar:\n  label: Groups\n---\n\n\
                 Intro paragraph.\n\n<div class=\"shot\"><span>screenshot</span></div>\n\n\
                 ## Creating one\n\n{}\n\n## Joining\n\n{}\n",
                "a".repeat(400),
                "b".repeat(400)
            ),
        )
        .unwrap();

        let chunks = parse_wiki_dir(
            p.to_str().unwrap(),
            "https://www.bedrockvoicechat.com/wiki",
            400,
            1800,
        );

        assert!(!chunks.is_empty());
        let c = &chunks[0];
        assert_eq!(c.page_title, "Groups");
        assert_eq!(c.description.as_deref(), Some("Talk to your party."));
        assert_eq!(c.topic.as_deref(), Some("player"));
        assert_eq!(c.source_file, "player/groups.md");
        assert_eq!(
            c.source_url,
            "https://www.bedrockvoicechat.com/wiki/player/groups/"
        );
        assert!(chunks.iter().all(|c| !c.content.contains("screenshot")));
    }

    #[test]
    fn embedding_text_carries_title_description_topic_section() {
        let chunk = WikiChunk {
            content: "Body.".into(),
            page_title: "Groups".into(),
            description: Some("Talk to your party.".into()),
            section: Some("Joining".into()),
            topic: Some("player".into()),
            source_file: "player/groups.md".into(),
            source_url: "https://example.com/wiki/player/groups/".into(),
        };
        let text = embedding_text(&chunk);
        assert!(text.contains("Title: Groups"));
        assert!(text.contains("Description: Talk to your party."));
        assert!(text.contains("Topic: player"));
        assert!(text.contains("Section: Joining"));
        assert!(text.ends_with("Body."));
    }

    #[test]
    fn derives_topic_from_first_path_segment() {
        assert_eq!(
            topic_from_path(Path::new("player/groups.md")),
            Some("player".into())
        );
        assert_eq!(
            topic_from_path(Path::new("server/java-mod/fabric.md")),
            Some("server".into())
        );
        assert_eq!(
            topic_from_path(Path::new("index.md")),
            Some("general".into())
        );
    }
}
