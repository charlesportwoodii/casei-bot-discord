use rusqlite::Connection;
use tracing::error;

pub fn init_db(path: &str) -> Connection {
    let conn = Connection::open(path).expect("Failed to open SQLite DB");
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS wiki_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            page_title TEXT NOT NULL,
            section TEXT,
            topic TEXT,
            description TEXT,
            source_file TEXT NOT NULL,
            source_url TEXT NOT NULL,
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            embedding BLOB,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS rag_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            author_id TEXT NOT NULL,
            channel_id TEXT NOT NULL,
            message_id TEXT NOT NULL,
            guild_id TEXT,
            content TEXT NOT NULL,
            mentioned BOOLEAN NOT NULL DEFAULT 0,
            owner_pinged BOOLEAN NOT NULL DEFAULT 0,
            top_similarity REAL,
            chunks_retrieved INTEGER,
            llm_confidence REAL,
            llm_response_intent BOOLEAN,
            llm_message TEXT,
            llm_raw_response TEXT,
            responded BOOLEAN NOT NULL DEFAULT 0,
            gate_reason TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );",
    )
    .expect("Failed to init DB schema");

    // Hard cutover from the flat GitHub wiki: see_also is gone. wiki_chunks is
    // a derived cache and a full re-embed costs ~$0.001, so recreate rather
    // than migrate. rag_log is deliberately untouched — it is the cost baseline.
    let has_legacy_col: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('wiki_chunks') WHERE name = 'see_also_json'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .map(|n| n > 0)
        .unwrap_or(false);
    if has_legacy_col {
        tracing::warn!("Legacy wiki_chunks schema detected — recreating for the Astro wiki");
        conn.execute_batch(
            "DROP TABLE wiki_chunks;
             CREATE TABLE wiki_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                page_title TEXT NOT NULL,
                section TEXT,
                topic TEXT,
                description TEXT,
                source_file TEXT NOT NULL,
                source_url TEXT NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                embedding BLOB,
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
             );",
        )
        .expect("Failed to recreate wiki_chunks");
    }

    // Migration: track which model produced each embedding so a model
    // change triggers a full re-embed (vectors across models aren't comparable).
    let has_model_col: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('wiki_chunks') WHERE name = 'embedding_model'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .map(|n| n > 0)
        .unwrap_or(false);
    if !has_model_col {
        conn.execute(
            "ALTER TABLE wiki_chunks ADD COLUMN embedding_model TEXT",
            [],
        )
        .expect("Failed to add embedding_model column");
    }

    conn
}

/// Returns (content_hash, embedding_model) for an existing chunk, if present.
pub fn get_chunk_meta(
    conn: &Connection,
    source_file: &str,
    section: Option<&str>,
) -> Option<(String, Option<String>)> {
    if let Some(sec) = section {
        conn.query_row(
            "SELECT content_hash, embedding_model FROM wiki_chunks
             WHERE source_file = ?1 AND section = ?2",
            rusqlite::params![source_file, sec],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .ok()
    } else {
        conn.query_row(
            "SELECT content_hash, embedding_model FROM wiki_chunks
             WHERE source_file = ?1 AND section IS NULL",
            rusqlite::params![source_file],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .ok()
    }
}

#[derive(Debug, Clone)]
/// A chunk as read back for retrieval. `description` is deliberately absent:
/// it is an ingest-time input to the embedding text, not something the query
/// path consumes.
pub struct ChunkRow {
    pub page_title: String,
    pub section: Option<String>,
    pub source_url: String,
    pub content: String,
    pub embedding: Vec<f32>,
}

/// Load all chunk embeddings from the database for brute-force search.
pub fn load_all_chunks(db: &std::sync::Mutex<Connection>) -> Vec<ChunkRow> {
    let conn = db.lock().unwrap();
    let mut stmt = conn
        .prepare(
            "SELECT page_title, section, source_url, content, embedding
             FROM wiki_chunks WHERE embedding IS NOT NULL",
        )
        .expect("Failed to prepare chunk query");

    let rows = stmt
        .query_map([], |row| {
            let blob: Vec<u8> = row.get(4)?;
            let embedding = blob
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            Ok(ChunkRow {
                page_title: row.get(0)?,
                section: row.get(1)?,
                source_url: row.get(2)?,
                content: row.get(3)?,
                embedding,
            })
        })
        .expect("Failed to query chunks");

    rows.filter_map(|r| r.ok()).collect()
}

/// Cosine similarity between two vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

/// Search for the top-k most similar chunks to the query embedding.
pub fn search_chunks(
    db: &std::sync::Mutex<Connection>,
    query_embedding: &[f32],
    top_k: usize,
) -> Vec<(ChunkRow, f32)> {
    let chunks = load_all_chunks(db);
    let mut scored: Vec<(ChunkRow, f32)> = chunks
        .into_iter()
        .map(|c| {
            let sim = cosine_similarity(query_embedding, &c.embedding);
            (c, sim)
        })
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(top_k);
    scored
}

/// Insert or update a chunk in the database. Returns the chunk ID.
#[allow(clippy::too_many_arguments)]
pub fn upsert_chunk(
    conn: &Connection,
    page_title: &str,
    section: Option<&str>,
    topic: Option<&str>,
    description: Option<&str>,
    source_file: &str,
    source_url: &str,
    content: &str,
    content_hash: &str,
    embedding_model: &str,
    embedding: &[f32],
) -> i64 {
    let embedding_bytes: Vec<u8> = embedding.iter().flat_map(|f| f.to_le_bytes()).collect();

    // Try to find existing chunk by source_file + section
    let existing_id: Option<i64> = if let Some(sec) = section {
        conn.query_row(
            "SELECT id FROM wiki_chunks WHERE source_file = ?1 AND section = ?2",
            rusqlite::params![source_file, sec],
            |row| row.get(0),
        )
        .ok()
    } else {
        conn.query_row(
            "SELECT id FROM wiki_chunks WHERE source_file = ?1 AND section IS NULL",
            rusqlite::params![source_file],
            |row| row.get(0),
        )
        .ok()
    };

    if let Some(id) = existing_id {
        // Check if content or embedding model changed
        let (old_hash, old_model): (String, Option<String>) = conn
            .query_row(
                "SELECT content_hash, embedding_model FROM wiki_chunks WHERE id = ?1",
                rusqlite::params![id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap_or_default();

        if old_hash == content_hash && old_model.as_deref() == Some(embedding_model) {
            return id; // No change, skip
        }

        conn.execute(
            "UPDATE wiki_chunks SET page_title=?1, topic=?2, description=?3,
             source_url=?4, content=?5, content_hash=?6, embedding=?7,
             embedding_model=?8, updated_at=datetime('now') WHERE id=?9",
            rusqlite::params![
                page_title,
                topic,
                description,
                source_url,
                content,
                content_hash,
                embedding_bytes,
                embedding_model,
                id,
            ],
        )
        .unwrap_or_else(|e| {
            error!("Failed to update chunk {id}: {e}");
            0
        });
        id
    } else {
        conn.execute(
            "INSERT INTO wiki_chunks
             (page_title, section, topic, description, source_file, source_url, content, content_hash, embedding, embedding_model)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            rusqlite::params![
                page_title,
                section,
                topic,
                description,
                source_file,
                source_url,
                content,
                content_hash,
                embedding_bytes,
                embedding_model,
            ],
        )
        .unwrap_or_else(|e| {
            error!("Failed to insert chunk: {e}");
            0
        });
        conn.last_insert_rowid()
    }
}

/// Delete chunks for source files that no longer exist.
pub fn delete_stale_chunks(conn: &Connection, active_source_files: &[String]) {
    if active_source_files.is_empty() {
        return;
    }
    let placeholders: Vec<String> = (1..=active_source_files.len())
        .map(|i| format!("?{i}"))
        .collect();
    let sql = format!(
        "DELETE FROM wiki_chunks WHERE source_file NOT IN ({})",
        placeholders.join(",")
    );
    let params: Vec<&dyn rusqlite::types::ToSql> = active_source_files
        .iter()
        .map(|s| s as &dyn rusqlite::types::ToSql)
        .collect();
    if let Err(e) = conn.execute(&sql, params.as_slice()) {
        error!("Failed to delete stale chunks: {e}");
    }
}

/// Insert a row into the rag_log table. The gate boolean lands in the
/// legacy llm_response_intent column; llm_confidence is no longer written.
#[allow(clippy::too_many_arguments)]
pub fn insert_rag_log(
    db: &std::sync::Mutex<Connection>,
    author_id: u64,
    channel_id: u64,
    message_id: u64,
    guild_id: Option<u64>,
    content: &str,
    mentioned: bool,
    owner_pinged: bool,
    top_similarity: Option<f64>,
    chunks_retrieved: Option<i32>,
    gate_answerable: Option<bool>,
    llm_message: Option<&str>,
    llm_raw_response: Option<&str>,
    responded: bool,
    gate_reason: &str,
) {
    let conn = db.lock().unwrap();
    if let Err(e) = conn.execute(
        "INSERT INTO rag_log
         (author_id, channel_id, message_id, guild_id, content, mentioned, owner_pinged,
          top_similarity, chunks_retrieved, llm_response_intent,
          llm_message, llm_raw_response, responded, gate_reason)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",
        rusqlite::params![
            author_id.to_string(),
            channel_id.to_string(),
            message_id.to_string(),
            guild_id.map(|g| g.to_string()),
            content,
            mentioned,
            owner_pinged,
            top_similarity,
            chunks_retrieved,
            gate_answerable,
            llm_message,
            llm_raw_response,
            responded,
            gate_reason,
        ],
    ) {
        error!("Failed to insert rag_log: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn has_column(conn: &Connection, table: &str, col: &str) -> bool {
        conn.query_row(
            "SELECT COUNT(*) FROM pragma_table_info(?1) WHERE name = ?2",
            rusqlite::params![table, col],
            |r| r.get::<_, i64>(0),
        )
        .map(|n| n > 0)
        .unwrap_or(false)
    }

    #[test]
    fn legacy_schema_is_rebuilt_and_rag_log_survives() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy.db");
        let p = path.to_str().unwrap();

        // Stand up the OLD schema with a row in each table.
        {
            let conn = Connection::open(p).unwrap();
            conn.execute_batch(
                "CREATE TABLE wiki_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    page_title TEXT NOT NULL, section TEXT, topic TEXT,
                    see_also_json TEXT NOT NULL DEFAULT '[]',
                    source_file TEXT NOT NULL, source_url TEXT NOT NULL,
                    content TEXT NOT NULL, content_hash TEXT NOT NULL,
                    embedding BLOB, updated_at TEXT);
                 INSERT INTO wiki_chunks (page_title, source_file, source_url, content, content_hash)
                    VALUES ('Old', 'Old-Page.md', 'http://x', 'c', 'h');
                 CREATE TABLE rag_log (id INTEGER PRIMARY KEY AUTOINCREMENT,
                    author_id TEXT NOT NULL, channel_id TEXT NOT NULL, message_id TEXT NOT NULL,
                    content TEXT NOT NULL, mentioned BOOLEAN NOT NULL DEFAULT 0,
                    owner_pinged BOOLEAN NOT NULL DEFAULT 0, responded BOOLEAN NOT NULL DEFAULT 0,
                    created_at TEXT);
                 INSERT INTO rag_log (author_id, channel_id, message_id, content)
                    VALUES ('1','2','3','hi');",
            )
            .unwrap();
        }

        let conn = init_db(p);

        assert!(
            !has_column(&conn, "wiki_chunks", "see_also_json"),
            "legacy column gone"
        );
        assert!(
            has_column(&conn, "wiki_chunks", "description"),
            "description added"
        );
        let chunks: i64 = conn
            .query_row("SELECT COUNT(*) FROM wiki_chunks", [], |r| r.get(0))
            .unwrap();
        assert_eq!(chunks, 0, "chunks are rebuilt from scratch");
        let logs: i64 = conn
            .query_row("SELECT COUNT(*) FROM rag_log", [], |r| r.get(0))
            .unwrap();
        assert_eq!(logs, 1, "rag_log must never be dropped");
    }

    #[test]
    fn current_schema_is_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fresh.db");
        let p = path.to_str().unwrap();

        {
            let conn = init_db(p);
            conn.execute(
                "INSERT INTO wiki_chunks (page_title, source_file, source_url, content, content_hash)
                 VALUES ('New', 'player/groups.md', 'http://x', 'c', 'h')",
                [],
            )
            .unwrap();
        }

        let conn = init_db(p);
        let n: i64 = conn
            .query_row("SELECT COUNT(*) FROM wiki_chunks", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 1, "a second init must not wipe current-schema rows");
    }
}
