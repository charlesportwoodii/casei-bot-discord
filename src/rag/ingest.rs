use crate::{db, inference, wiki};
use reqwest::Client as HttpClient;
use sha2::{Digest, Sha256};
use tracing::{error, info};

/// Run standalone ingestion (CLI subcommand).
pub async fn run_ingest(
    wiki_path: &str,
    no_pull: bool,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let api_key = std::env::var("DO_INFERENCE_API_KEY").expect("DO_INFERENCE_API_KEY not set");
    let base_url = std::env::var("DO_INFERENCE_BASE_URL")
        .unwrap_or_else(|_| "https://inference.do-ai.run/v1".into());
    let embedding_model =
        std::env::var("EMBEDDING_MODEL").unwrap_or_else(|_| "qwen3-embedding-0.6b".into());
    let db_path = std::env::var("DB_PATH").unwrap_or_else(|_| "data/casei.db".into());
    let wiki_base_url = std::env::var("WIKI_BASE_URL")
        .unwrap_or_else(|_| "https://www.bedrockvoicechat.com/wiki".into());
    let repo_url = std::env::var("WIKI_REPO_URL")
        .unwrap_or_else(|_| "https://github.com/Alaydriem/bedrock-voice-chat.git".into());
    let repo_branch = std::env::var("WIKI_REPO_BRANCH").unwrap_or_else(|_| "gh-pages-src".into());
    let content_subdir =
        std::env::var("WIKI_CONTENT_SUBDIR").unwrap_or_else(|_| "src/content/docs/wiki".into());
    let min_chars: usize = std::env::var("WIKI_CHUNK_MIN_CHARS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(400);
    let max_chars: usize = std::env::var("WIKI_CHUNK_MAX_CHARS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1800);

    // Ensure data dir
    if let Some(parent) = std::path::Path::new(&db_path).parent() {
        std::fs::create_dir_all(parent).ok();
    }

    if !no_pull
        && let Err(e) = crate::rag::sync::sync_wiki_repo(&repo_url, &repo_branch, wiki_path).await
    {
        error!("Wiki sync failed (continuing with what is on disk): {e}");
    }

    let content_root = format!("{}/{}", wiki_path.trim_end_matches('/'), content_subdir);

    let db_conn = db::init_db(&db_path);
    let db = std::sync::Mutex::new(db_conn);
    let http = HttpClient::new();

    ingest_wiki(
        &content_root,
        &wiki_base_url,
        &http,
        &base_url,
        &api_key,
        &embedding_model,
        min_chars,
        max_chars,
        &db,
    )
    .await
}

/// Core ingestion logic: parse wiki, chunk, embed, store.
#[allow(clippy::too_many_arguments)]
pub async fn ingest_wiki(
    content_root: &str,
    wiki_base_url: &str,
    http: &HttpClient,
    base_url: &str,
    api_key: &str,
    embedding_model: &str,
    min_chars: usize,
    max_chars: usize,
    db: &std::sync::Mutex<rusqlite::Connection>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let chunks = wiki::parse_wiki_dir(content_root, wiki_base_url, min_chars, max_chars);
    if chunks.is_empty() {
        error!(
            "Wiki ingestion parsed ZERO chunks from '{content_root}' — leaving existing \
             chunks untouched. Check WIKI_CONTENT_SUBDIR and that the clone succeeded."
        );
        return Ok(());
    }

    info!("Processing {} chunks...", chunks.len());

    // Compute hashes and find chunks that need embedding
    let mut needs_embedding: Vec<(usize, String)> = Vec::new();
    let mut all_hashes: Vec<String> = Vec::new();

    for (i, chunk) in chunks.iter().enumerate() {
        let hash = content_hash(&chunk.content);
        all_hashes.push(hash.clone());

        // Check if this chunk already exists with the same hash AND was
        // embedded by the current model — a model switch re-embeds everything.
        let existing = {
            let conn = db.lock().unwrap();
            db::get_chunk_meta(&conn, &chunk.source_file, chunk.section.as_deref())
        };

        let unchanged = existing
            .as_ref()
            .is_some_and(|(h, m)| h == &hash && m.as_deref() == Some(embedding_model));

        if !unchanged {
            needs_embedding.push((i, hash));
        }
    }

    info!(
        "{} chunks need embedding ({} unchanged)",
        needs_embedding.len(),
        chunks.len() - needs_embedding.len()
    );

    // Batch embed chunks that need it
    if !needs_embedding.is_empty() {
        let texts: Vec<String> = needs_embedding
            .iter()
            .map(|(i, _)| wiki::embedding_text(&chunks[*i]))
            .collect();

        // Batch in groups of 20
        let batch_size = 20;
        let mut all_embeddings: Vec<Vec<f32>> = Vec::new();

        for batch_start in (0..texts.len()).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(texts.len());
            let batch = &texts[batch_start..batch_end];
            info!(
                "Embedding batch {}/{}...",
                batch_start / batch_size + 1,
                texts.len().div_ceil(batch_size)
            );

            let embeddings =
                inference::embed_texts(http, base_url, api_key, embedding_model, batch).await?;
            all_embeddings.extend(embeddings);
        }

        // Store in database
        let conn = db.lock().unwrap();
        for (j, (i, hash)) in needs_embedding.iter().enumerate() {
            let chunk = &chunks[*i];
            db::upsert_chunk(
                &conn,
                &chunk.page_title,
                chunk.section.as_deref(),
                chunk.topic.as_deref(),
                chunk.description.as_deref(),
                &chunk.source_file,
                &chunk.source_url,
                &chunk.content,
                hash,
                embedding_model,
                &all_embeddings[j],
            );
        }
    }

    // Delete stale chunks (pages that were removed from wiki)
    {
        let conn = db.lock().unwrap();
        let active_files: Vec<String> = chunks.iter().map(|c| c.source_file.clone()).collect();
        db::delete_stale_chunks(&conn, &active_files);
    }

    let total = {
        let conn = db.lock().unwrap();
        conn.query_row(
            "SELECT COUNT(*) FROM wiki_chunks WHERE embedding IS NOT NULL",
            [],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
    };
    info!("Ingestion complete. Total chunks with embeddings: {total}");

    Ok(())
}

fn content_hash(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    format!("{:x}", hasher.finalize())
}
