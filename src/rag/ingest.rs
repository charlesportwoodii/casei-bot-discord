use crate::{db, together, wiki};
use reqwest::Client as HttpClient;
use sha2::{Digest, Sha256};
use tracing::{error, info};

/// Run standalone ingestion (CLI subcommand).
pub async fn run_ingest(
    wiki_path: &str,
    no_pull: bool,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let together_api_key =
        std::env::var("TOGETHER_API_KEY").expect("TOGETHER_API_KEY not set");
    let embedding_model = std::env::var("TOGETHER_EMBEDDING_MODEL")
        .unwrap_or_else(|_| "BAAI/bge-large-en-v1.5".into());
    let db_path =
        std::env::var("DB_PATH").unwrap_or_else(|_| "data/casei.db".into());
    let wiki_base_url = std::env::var("WIKI_BASE_URL").unwrap_or_else(|_| {
        "https://github.com/Alaydriem/bedrock-voice-chat/wiki".into()
    });

    // Ensure data dir
    if let Some(parent) = std::path::Path::new(&db_path).parent() {
        std::fs::create_dir_all(parent).ok();
    }

    // Git pull
    if !no_pull {
        info!("Pulling wiki repo...");
        let output = tokio::process::Command::new("git")
            .args(["pull", "--ff-only"])
            .current_dir(wiki_path)
            .output()
            .await;
        match output {
            Ok(o) => {
                let stdout = String::from_utf8_lossy(&o.stdout);
                info!("Git pull: {}", stdout.trim());
            }
            Err(e) => {
                error!("Git pull failed: {e}");
            }
        }
    }

    let db_conn = db::init_db(&db_path);
    let db = std::sync::Mutex::new(db_conn);
    let http = HttpClient::new();

    ingest_wiki(wiki_path, &wiki_base_url, &http, &together_api_key, &embedding_model, &db).await
}

/// Core ingestion logic: parse wiki, chunk, embed, store.
pub async fn ingest_wiki(
    wiki_path: &str,
    wiki_base_url: &str,
    http: &HttpClient,
    together_api_key: &str,
    embedding_model: &str,
    db: &std::sync::Mutex<rusqlite::Connection>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let chunks = wiki::parse_wiki_dir(wiki_path, wiki_base_url);
    if chunks.is_empty() {
        info!("No wiki chunks found, nothing to ingest");
        return Ok(());
    }

    info!("Processing {} chunks...", chunks.len());

    // Compute hashes and find chunks that need embedding
    let mut needs_embedding: Vec<(usize, String)> = Vec::new();
    let mut all_hashes: Vec<String> = Vec::new();

    for (i, chunk) in chunks.iter().enumerate() {
        let hash = content_hash(&chunk.content);
        all_hashes.push(hash.clone());

        // Check if this chunk already exists with same hash
        let existing = {
            let conn = db.lock().unwrap();
            if let Some(ref section) = chunk.section {
                conn.query_row(
                    "SELECT content_hash FROM wiki_chunks WHERE source_file = ?1 AND section = ?2",
                    rusqlite::params![chunk.source_file, section],
                    |row| row.get::<_, String>(0),
                )
                .ok()
            } else {
                conn.query_row(
                    "SELECT content_hash FROM wiki_chunks WHERE source_file = ?1 AND section IS NULL",
                    rusqlite::params![chunk.source_file],
                    |row| row.get::<_, String>(0),
                )
                .ok()
            }
        };

        if existing.as_deref() != Some(&hash) {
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
                (texts.len() + batch_size - 1) / batch_size
            );

            let embeddings =
                together::embed_texts(http, together_api_key, embedding_model, batch).await?;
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
                &chunk.see_also_json,
                &chunk.source_file,
                &chunk.source_url,
                &chunk.content,
                hash,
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
