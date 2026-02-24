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
            see_also_json TEXT NOT NULL DEFAULT '[]',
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
    conn
}

#[derive(Debug, Clone)]
pub struct ChunkRow {
    pub id: i64,
    pub page_title: String,
    pub section: Option<String>,
    pub topic: Option<String>,
    pub see_also_json: String,
    pub source_url: String,
    pub content: String,
    pub embedding: Vec<f32>,
}

/// Load all chunk embeddings from the database for brute-force search.
pub fn load_all_chunks(db: &std::sync::Mutex<Connection>) -> Vec<ChunkRow> {
    let conn = db.lock().unwrap();
    let mut stmt = conn
        .prepare(
            "SELECT id, page_title, section, topic, see_also_json, source_url, content, embedding
             FROM wiki_chunks WHERE embedding IS NOT NULL",
        )
        .expect("Failed to prepare chunk query");

    let rows = stmt
        .query_map([], |row| {
            let blob: Vec<u8> = row.get(7)?;
            let embedding = blob
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            Ok(ChunkRow {
                id: row.get(0)?,
                page_title: row.get(1)?,
                section: row.get(2)?,
                topic: row.get(3)?,
                see_also_json: row.get(4)?,
                source_url: row.get(5)?,
                content: row.get(6)?,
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
pub fn upsert_chunk(
    conn: &Connection,
    page_title: &str,
    section: Option<&str>,
    topic: Option<&str>,
    see_also_json: &str,
    source_file: &str,
    source_url: &str,
    content: &str,
    content_hash: &str,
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
        // Check if content changed
        let old_hash: String = conn
            .query_row(
                "SELECT content_hash FROM wiki_chunks WHERE id = ?1",
                rusqlite::params![id],
                |row| row.get(0),
            )
            .unwrap_or_default();

        if old_hash == content_hash {
            return id; // No change, skip
        }

        conn.execute(
            "UPDATE wiki_chunks SET page_title=?1, topic=?2, see_also_json=?3,
             source_url=?4, content=?5, content_hash=?6, embedding=?7,
             updated_at=datetime('now') WHERE id=?8",
            rusqlite::params![
                page_title,
                topic,
                see_also_json,
                source_url,
                content,
                content_hash,
                embedding_bytes,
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
             (page_title, section, topic, see_also_json, source_file, source_url, content, content_hash, embedding)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            rusqlite::params![
                page_title,
                section,
                topic,
                see_also_json,
                source_file,
                source_url,
                content,
                content_hash,
                embedding_bytes,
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

/// Insert a row into the rag_log table.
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
    llm_confidence: Option<f64>,
    llm_response_intent: Option<bool>,
    llm_message: Option<&str>,
    llm_raw_response: Option<&str>,
    responded: bool,
    gate_reason: &str,
) {
    let conn = db.lock().unwrap();
    if let Err(e) = conn.execute(
        "INSERT INTO rag_log
         (author_id, channel_id, message_id, guild_id, content, mentioned, owner_pinged,
          top_similarity, chunks_retrieved, llm_confidence, llm_response_intent,
          llm_message, llm_raw_response, responded, gate_reason)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)",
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
            llm_confidence,
            llm_response_intent,
            llm_message,
            llm_raw_response,
            responded,
            gate_reason,
        ],
    ) {
        error!("Failed to insert rag_log: {e}");
    }
}
