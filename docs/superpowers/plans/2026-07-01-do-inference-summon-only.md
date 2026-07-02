# DO Inference + Summon-Only Gating Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace Together.ai + Ollama with DigitalOcean serverless inference, make the bot respond only when explicitly summoned (mention or emoji reaction), and split the fused JSON gate into a schema-constrained boolean gate call plus a plain-prose generation call.

**Architecture:** The handler enqueues only explicit summons (bot mention, configured emoji reaction via a new `reaction_add` handler, or owner-ping protection). The RAG pipeline becomes a straight line: one similarity floor → one forced-tool-call boolean gate → one plain-text generation. All LLM/embedding traffic goes to `https://inference.do-ai.run/v1` (OpenAI-compatible) with one API key.

**Tech Stack:** Rust 2024, serenity 0.12, reqwest, redis streams, rusqlite. No new dependencies.

## Global Constraints

- DO inference base URL default: `https://inference.do-ai.run/v1`; auth header `Authorization: Bearer <key>`; env var `DO_INFERENCE_API_KEY` (required).
- Gate uses a **forced tool call** (`tool_choice: {"type":"function","function":{"name":"gate_decision"}}`) — DO documents tool calling for commercial models; `response_format` is NOT documented, do not use it.
- Model defaults (all env-overridable): `GATE_MODEL=openai-gpt-4o-mini`, `GENERATION_MODEL=openai-gpt-4o-mini`, `EMBEDDING_MODEL=qwen3-embedding-0.6b`.
- One similarity gate only: `SIMILARITY_THRESHOLD` (default 0.55). `REVIEW_THRESHOLD` and `GENERATION_CONFIDENCE_THRESHOLD` are deleted.
- Generation returns plain prose. No JSON parsing of the answer, no `clean_llm_response`, no confidence float anywhere.
- Bot responds ONLY when: (a) mentioned with a question it can answer from context, or (b) a message receives the configured summon emoji reaction and is answerable. Unable to answer → total silence (mention still gets the ack emoji reaction). Owner-ping warning/timeout is the sole non-summon action and is preserved.
- Changing `EMBEDDING_MODEL` must automatically re-embed all chunks (tracked via new `embedding_model` column in `wiki_chunks`).
- `ignore_channels` now blocks ALL triggers including mentions (channels where the bot is fully disabled).
- Commit after each task with `<type>: <description>` conventional format.

---

### Task 1: DO inference client (`src/inference.rs` replaces `src/together.rs`)

**Files:**
- Create: `src/inference.rs`
- Delete: `src/together.rs`
- Modify: `src/main.rs:5` (`mod together;` → `mod inference;`)

**Interfaces:**
- Produces:
  - `pub struct GateDecision { pub is_question: bool, pub answerable_from_context: bool }`
  - `pub async fn embed_texts(http: &HttpClient, base_url: &str, api_key: &str, model: &str, texts: &[String]) -> Result<Vec<Vec<f32>>, BoxError>`
  - `pub async fn embed_single(http: &HttpClient, base_url: &str, api_key: &str, model: &str, text: &str) -> Result<Vec<f32>, BoxError>`
  - `pub async fn chat_completion(http: &HttpClient, base_url: &str, api_key: &str, model: &str, system_prompt: &str, user_message: &str, max_tokens: u32, temperature: f64) -> Result<String, BoxError>` (returns plain prose)
  - `pub async fn gate_check(http: &HttpClient, base_url: &str, api_key: &str, model: &str, system_prompt: &str, user_message: &str) -> Result<GateDecision, BoxError>`
- `clean_llm_response` is deleted and must not reappear.

- [ ] **Step 1: Write `src/inference.rs`**

```rust
use reqwest::Client as HttpClient;
use serde::Deserialize;
use std::time::Duration;
use tracing::info;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

// ─── OpenAI-compatible wire types (DO serverless inference) ──

#[derive(Debug, Deserialize)]
struct EmbedResponse {
    data: Vec<EmbedData>,
}

#[derive(Debug, Deserialize)]
struct EmbedData {
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Deserialize)]
struct ToolCall {
    function: ToolCallFunction,
}

#[derive(Debug, Deserialize)]
struct ToolCallFunction {
    arguments: String,
}

/// The gate model's decision, produced via a forced tool call.
/// No message field exists — the gate is structurally unable to write a reply.
#[derive(Debug, Deserialize)]
pub struct GateDecision {
    pub is_question: bool,
    pub answerable_from_context: bool,
}

/// Embed a batch of texts via the DO /embeddings endpoint.
pub async fn embed_texts(
    http: &HttpClient,
    base_url: &str,
    api_key: &str,
    model: &str,
    texts: &[String],
) -> Result<Vec<Vec<f32>>, BoxError> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }

    let body = serde_json::json!({
        "model": model,
        "input": texts,
    });

    let resp = http
        .post(format!("{base_url}/embeddings"))
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&body)
        .timeout(Duration::from_secs(120))
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("DO embeddings API error {status}: {body}").into());
    }

    let embed_resp: EmbedResponse = resp.json().await?;
    sorted_embeddings(embed_resp.data, texts.len())
}

/// Order vectors by index and verify the count matches the input.
fn sorted_embeddings(
    mut data: Vec<EmbedData>,
    expected: usize,
) -> Result<Vec<Vec<f32>>, BoxError> {
    data.sort_by_key(|d| d.index);
    if data.len() != expected {
        return Err(format!(
            "DO embeddings returned {} vectors for {} inputs",
            data.len(),
            expected
        )
        .into());
    }
    Ok(data.into_iter().map(|d| d.embedding).collect())
}

/// Embed a single text.
pub async fn embed_single(
    http: &HttpClient,
    base_url: &str,
    api_key: &str,
    model: &str,
    text: &str,
) -> Result<Vec<f32>, BoxError> {
    let results = embed_texts(http, base_url, api_key, model, &[text.to_string()]).await?;
    results
        .into_iter()
        .next()
        .ok_or_else(|| "No embedding returned".into())
}

/// Chat completion returning plain prose — no JSON wrapping, nothing to parse.
pub async fn chat_completion(
    http: &HttpClient,
    base_url: &str,
    api_key: &str,
    model: &str,
    system_prompt: &str,
    user_message: &str,
    max_tokens: u32,
    temperature: f64,
) -> Result<String, BoxError> {
    let body = serde_json::json!({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    });

    let resp = http
        .post(format!("{base_url}/chat/completions"))
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&body)
        .timeout(Duration::from_secs(60))
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("DO chat API error {status}: {body}").into());
    }

    let chat: ChatResponse = resp.json().await?;
    let content = chat
        .choices
        .first()
        .and_then(|c| c.message.content.clone())
        .unwrap_or_default();

    let preview: String = content.chars().take(200).collect();
    info!("DO generation response: {preview}");
    Ok(content)
}

/// Gate call: booleans only, via a forced tool call. The schema has no
/// message field, so the gate cannot produce a reply even if it wants to.
pub async fn gate_check(
    http: &HttpClient,
    base_url: &str,
    api_key: &str,
    model: &str,
    system_prompt: &str,
    user_message: &str,
) -> Result<GateDecision, BoxError> {
    let body = serde_json::json!({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "gate_decision",
                "description": "Report whether the bot should answer this Discord message.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "is_question": {
                            "type": "boolean",
                            "description": "True only if the message asks a factual question about Bedrock Voice Chat."
                        },
                        "answerable_from_context": {
                            "type": "boolean",
                            "description": "True only if the provided context contains a specific, direct answer to the question."
                        }
                    },
                    "required": ["is_question", "answerable_from_context"],
                    "additionalProperties": false
                }
            }
        }],
        "tool_choice": {"type": "function", "function": {"name": "gate_decision"}},
        "max_tokens": 100,
        "temperature": 0,
    });

    let resp = http
        .post(format!("{base_url}/chat/completions"))
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&body)
        .timeout(Duration::from_secs(30))
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("DO gate API error {status}: {body}").into());
    }

    let chat: ChatResponse = resp.json().await?;
    parse_gate_decision(&chat)
}

fn parse_gate_decision(chat: &ChatResponse) -> Result<GateDecision, BoxError> {
    let args = chat
        .choices
        .first()
        .and_then(|c| c.message.tool_calls.first())
        .map(|t| t.function.arguments.as_str())
        .ok_or("gate model returned no tool call")?;
    Ok(serde_json::from_str(args)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gate_tool_call() {
        let raw = r#"{
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "gate_decision",
                            "arguments": "{\"is_question\": true, \"answerable_from_context\": false}"
                        }
                    }]
                }
            }]
        }"#;
        let chat: ChatResponse = serde_json::from_str(raw).unwrap();
        let gate = parse_gate_decision(&chat).unwrap();
        assert!(gate.is_question);
        assert!(!gate.answerable_from_context);
    }

    #[test]
    fn errors_when_no_tool_call() {
        let raw = r#"{"choices": [{"message": {"role": "assistant", "content": "hello"}}]}"#;
        let chat: ChatResponse = serde_json::from_str(raw).unwrap();
        assert!(parse_gate_decision(&chat).is_err());
    }

    #[test]
    fn embeddings_sorted_by_index() {
        let data = vec![
            EmbedData { index: 1, embedding: vec![2.0] },
            EmbedData { index: 0, embedding: vec![1.0] },
        ];
        let out = sorted_embeddings(data, 2).unwrap();
        assert_eq!(out, vec![vec![1.0], vec![2.0]]);
    }

    #[test]
    fn embeddings_count_mismatch_errors() {
        let data = vec![EmbedData { index: 0, embedding: vec![1.0] }];
        assert!(sorted_embeddings(data, 2).is_err());
    }
}
```

- [ ] **Step 2: Delete `src/together.rs` and update `src/main.rs`**

In `src/main.rs` change `mod together;` to `mod inference;`. Delete `src/together.rs`.

- [ ] **Step 3: Note on build/test cadence**

The crate will not compile until Tasks 2–5 update the callers (`config.rs`, `db.rs`, `ingest.rs`, `query.rs`, `bot/*`). Execute Tasks 1–7 as one commit train; run `cargo build` and `cargo test` at Task 7 Step 2, then commit once.

---

### Task 2: Config surface (`src/config.rs`)

**Files:**
- Modify: `src/config.rs`

**Interfaces:**
- Produces `AppState` fields consumed by later tasks: `do_api_key: String`, `do_base_url: String`, `gate_model: String`, `generation_model: String`, `embedding_model: String`, `similarity_threshold: f64`. Fields `together_api_key`, `ollama_url`, `review_threshold`, `generation_confidence_threshold` are deleted.

- [ ] **Step 1: Replace provider fields in `AppState`**

```rust
pub struct AppState {
    // DigitalOcean inference (chat + embeddings, one endpoint, one key)
    pub do_api_key: String,
    pub do_base_url: String,
    pub gate_model: String,
    pub generation_model: String,
    pub embedding_model: String,
    // Discord
    pub bot_user_id: AtomicU64,
    pub owner_user_id: Option<u64>,
    pub owner_ping_message: String,
    pub owner_ping_timeout_secs: u64,
    // Rate limiting
    pub cooldown_secs: u64,
    pub cooldowns: DashMap<u64, Instant>,
    // Channels
    pub ignore_channels: Vec<u64>,
    // Reactions
    pub react_emoji_id: Option<u64>,
    pub react_emoji_name: String,
    // HTTP
    pub http: HttpClient,
    // Redis
    pub redis: redis::aio::MultiplexedConnection,
    // SQLite
    pub db: std::sync::Mutex<rusqlite::Connection>,
    // RAG threshold (single floor)
    pub similarity_threshold: f64,
    // Wiki
    pub wiki_path: String,
    pub wiki_base_url: String,
    pub ingest_interval_secs: u64,
}
```

- [ ] **Step 2: Update `build_state()`**

Replace the Together/Ollama env reads and the two dead thresholds:

```rust
    let do_api_key = env::var("DO_INFERENCE_API_KEY").expect("DO_INFERENCE_API_KEY not set");
    let do_base_url = env_or("DO_INFERENCE_BASE_URL", "https://inference.do-ai.run/v1");
    let gate_model = env_or("GATE_MODEL", "openai-gpt-4o-mini");
    let generation_model = env_or("GENERATION_MODEL", "openai-gpt-4o-mini");
    let embedding_model = env_or("EMBEDDING_MODEL", "qwen3-embedding-0.6b");
```

Keep `similarity_threshold` (`SIMILARITY_THRESHOLD`, default 0.55). Delete `review_threshold` and `generation_confidence_threshold` reads and struct init. Update the startup `info!` lines:

```rust
    info!("DO inference: {do_base_url}");
    info!("Gate model: {gate_model} | Generation model: {generation_model} | Embedding model: {embedding_model}");
    info!("Similarity threshold: {similarity_threshold}");
```

Struct init replaces `together_api_key, generation_model, ollama_url, embedding_model` with `do_api_key, do_base_url, gate_model, generation_model, embedding_model` and drops the two deleted thresholds.

---

### Task 3: DB layer (`src/db.rs`)

**Files:**
- Modify: `src/db.rs`

**Interfaces:**
- Produces:
  - `embedding_model TEXT` column on `wiki_chunks` (migrated in `init_db`)
  - `pub fn get_chunk_meta(conn: &Connection, source_file: &str, section: Option<&str>) -> Option<(String, Option<String>)>` — returns `(content_hash, embedding_model)`
  - `upsert_chunk(..., content_hash: &str, embedding_model: &str, embedding: &[f32])` — new param before `embedding`
  - `insert_rag_log(db, author_id, channel_id, message_id, guild_id, content, mentioned: bool, owner_pinged: bool, top_similarity: Option<f64>, chunks_retrieved: Option<i32>, gate_answerable: Option<bool>, llm_message: Option<&str>, llm_raw_response: Option<&str>, responded: bool, gate_reason: &str)` — `llm_confidence`/`llm_response_intent` params replaced by `gate_answerable` (stored in the existing `llm_response_intent` column; `llm_confidence` column left NULL)

- [ ] **Step 1: Add `embedding_model` column migration to `init_db`**

After the existing `execute_batch`, add:

```rust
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
        conn.execute("ALTER TABLE wiki_chunks ADD COLUMN embedding_model TEXT", [])
            .expect("Failed to add embedding_model column");
    }
```

- [ ] **Step 2: Add `get_chunk_meta`**

```rust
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
```

- [ ] **Step 3: Thread `embedding_model` through `upsert_chunk`**

Add param `embedding_model: &str` between `content_hash` and `embedding`. Replace the unchanged-skip check and both SQL statements:

```rust
    if let Some(id) = existing_id {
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
            "UPDATE wiki_chunks SET page_title=?1, topic=?2, see_also_json=?3,
             source_url=?4, content=?5, content_hash=?6, embedding=?7,
             embedding_model=?8, updated_at=datetime('now') WHERE id=?9",
            rusqlite::params![
                page_title, topic, see_also_json, source_url, content,
                content_hash, embedding_bytes, embedding_model, id,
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
             (page_title, section, topic, see_also_json, source_file, source_url,
              content, content_hash, embedding, embedding_model)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            rusqlite::params![
                page_title, section, topic, see_also_json, source_file,
                source_url, content, content_hash, embedding_bytes, embedding_model,
            ],
        )
        .unwrap_or_else(|e| {
            error!("Failed to insert chunk: {e}");
            0
        });
        conn.last_insert_rowid()
    }
```

- [ ] **Step 4: Simplify `insert_rag_log`**

Replace the whole function:

```rust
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
```

---

### Task 4: Ingestion on DO embeddings (`src/rag/ingest.rs`, `src/bot/mod.rs`)

**Files:**
- Modify: `src/rag/ingest.rs`
- Modify: `src/bot/mod.rs:14-22` and `src/bot/mod.rs:90-98`

**Interfaces:**
- Consumes: `inference::embed_texts`, `db::get_chunk_meta`, `db::upsert_chunk` (Task 1/3 signatures)
- Produces: `pub async fn ingest_wiki(wiki_path: &str, wiki_base_url: &str, http: &HttpClient, base_url: &str, api_key: &str, embedding_model: &str, db: &std::sync::Mutex<rusqlite::Connection>) -> Result<(), BoxError>`

- [ ] **Step 1: Update `run_ingest` env reads**

```rust
    let api_key = std::env::var("DO_INFERENCE_API_KEY").expect("DO_INFERENCE_API_KEY not set");
    let base_url = std::env::var("DO_INFERENCE_BASE_URL")
        .unwrap_or_else(|_| "https://inference.do-ai.run/v1".into());
    let embedding_model = std::env::var("EMBEDDING_MODEL")
        .unwrap_or_else(|_| "qwen3-embedding-0.6b".into());
```

Final call: `ingest_wiki(wiki_path, &wiki_base_url, &http, &base_url, &api_key, &embedding_model, &db).await`

- [ ] **Step 2: Update `ingest_wiki` signature and re-embed check**

Change `use crate::{db, together, wiki};` to `use crate::{db, inference, wiki};`. New signature per Interfaces. Replace the per-chunk existing-hash check with:

```rust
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
```

Embedding call becomes:

```rust
            let embeddings =
                inference::embed_texts(http, base_url, api_key, embedding_model, batch).await?;
```

`upsert_chunk` call gains `embedding_model` before the embedding:

```rust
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
                embedding_model,
                &all_embeddings[j],
            );
```

- [ ] **Step 3: Fix both `ingest_wiki` call sites in `src/bot/mod.rs`**

Startup (lines 14–22) and `periodic_ingest` (lines 90–98) — note the periodic one currently passes `&state.together_api_key` where a URL belongs (latent bug this fixes). Both become:

```rust
    crate::rag::ingest::ingest_wiki(
        &state.wiki_path,
        &state.wiki_base_url,
        &state.http,
        &state.do_base_url,
        &state.do_api_key,
        &state.embedding_model,
        &state.db,
    )
    .await
```

---

### Task 5: RAG pipeline (`src/rag/query.rs`) + prompts

**Files:**
- Modify: `src/rag/query.rs`
- Modify: `config/system_prompt.txt`
- Create: `config/gate_prompt.txt`

**Interfaces:**
- Consumes: `inference::{embed_single, gate_check, chat_completion, GateDecision}`, `AppState` Task 2 fields
- Produces:
  ```rust
  pub enum RagResult {
      Answer { message: String, sources: String, top_similarity: f64, chunks_retrieved: i32 },
      NoResponse { gate_reason: String, top_similarity: Option<f64>, chunks_retrieved: Option<i32>, gate_answerable: Option<bool> },
  }
  pub async fn answer_question(state: &AppState, question: &str) -> Result<RagResult, BoxError>
  ```
  (no `mentioned` param, no `confidence`, no `raw_response` on Answer)

- [ ] **Step 1: Rewrite `src/rag/query.rs`**

Keep `build_context`, `format_source_links`, `format_matched_chunks` exactly as they are. Replace everything above them:

```rust
use crate::config::AppState;
use crate::db::{self, ChunkRow};
use crate::inference;
use crate::wiki::SeeAlso;
use std::collections::HashSet;
use tracing::info;

pub enum RagResult {
    Answer {
        message: String,
        sources: String,
        top_similarity: f64,
        chunks_retrieved: i32,
    },
    NoResponse {
        gate_reason: String,
        top_similarity: Option<f64>,
        chunks_retrieved: Option<i32>,
        gate_answerable: Option<bool>,
    },
}

pub async fn answer_question(
    state: &AppState,
    question: &str,
) -> Result<RagResult, Box<dyn std::error::Error + Send + Sync>> {
    // 1. Embed the question
    let query_embedding = inference::embed_single(
        &state.http,
        &state.do_base_url,
        &state.do_api_key,
        &state.embedding_model,
        question,
    )
    .await?;

    // 2. Vector search (top-5)
    let results = db::search_chunks(&state.db, &query_embedding, 5);
    let top_similarity = results.first().map(|(_, sim)| *sim as f64).unwrap_or(0.0);
    let chunks_retrieved = results.len() as i32;
    info!(
        "Vector search: {} results\n{}",
        chunks_retrieved,
        format_matched_chunks(&results)
    );

    // 3. Single similarity floor — the only numeric gate.
    if top_similarity < state.similarity_threshold {
        info!(
            "GATE: similarity_low ({:.3} < {:.3})",
            top_similarity, state.similarity_threshold
        );
        return Ok(RagResult::NoResponse {
            gate_reason: "similarity_low".to_string(),
            top_similarity: Some(top_similarity),
            chunks_retrieved: Some(chunks_retrieved),
            gate_answerable: None,
        });
    }

    // 4. Context from top chunks at/above the floor
    let context_chunks: Vec<&(ChunkRow, f32)> = results
        .iter()
        .filter(|(_, sim)| *sim as f64 >= state.similarity_threshold)
        .take(3)
        .collect();
    let context = build_context(&context_chunks);

    // 5. Gate call: schema-constrained booleans, structurally unable to chat.
    let gate_prompt = load_prompt("GATE_PROMPT_PATH", "config/gate_prompt.txt");
    let gate_input = format!("{context}\n\nUser message: {question}");
    let gate = inference::gate_check(
        &state.http,
        &state.do_base_url,
        &state.do_api_key,
        &state.gate_model,
        &gate_prompt,
        &gate_input,
    )
    .await?;
    info!(
        "Gate: is_question={} answerable={}",
        gate.is_question, gate.answerable_from_context
    );

    if !gate.is_question || !gate.answerable_from_context {
        let reason = if !gate.is_question {
            "not_a_question"
        } else {
            "not_answerable"
        };
        return Ok(RagResult::NoResponse {
            gate_reason: reason.to_string(),
            top_similarity: Some(top_similarity),
            chunks_retrieved: Some(chunks_retrieved),
            gate_answerable: Some(gate.answerable_from_context),
        });
    }

    // 6. Generation: plain prose, nothing to parse.
    let system_prompt = load_prompt("SYSTEM_PROMPT_PATH", "config/system_prompt.txt");
    let user_message = format!("{context}\n\nUser question: {question}");
    let message = inference::chat_completion(
        &state.http,
        &state.do_base_url,
        &state.do_api_key,
        &state.generation_model,
        &system_prompt,
        &user_message,
        600,
        0.1,
    )
    .await?
    .trim()
    .to_string();

    if message.is_empty() {
        return Ok(RagResult::NoResponse {
            gate_reason: "empty_generation".to_string(),
            top_similarity: Some(top_similarity),
            chunks_retrieved: Some(chunks_retrieved),
            gate_answerable: Some(true),
        });
    }

    Ok(RagResult::Answer {
        message,
        sources: format_source_links(&context_chunks),
        top_similarity,
        chunks_retrieved,
    })
}

fn load_prompt(env_key: &str, default_path: &str) -> String {
    let path = std::env::var(env_key).unwrap_or_else(|_| default_path.into());
    match std::fs::read_to_string(&path) {
        Ok(content) => content,
        Err(e) => {
            tracing::error!("Failed to read prompt from '{path}': {e}");
            std::process::exit(1);
        }
    }
}
```

(The old `build_system_prompt` is replaced by `load_prompt`; the `serde::Deserialize` import and `LlmResponse` struct are deleted.)

- [ ] **Step 2: Rewrite `config/system_prompt.txt`** (plain prose, no JSON)

```
You are Casei, a support bot for the Bedrock Voice Chat (BVC) Discord server. You answer factual questions about BVC using ONLY the provided context.

STRICT RULES:
- Only use information explicitly stated in the provided context. NEVER use outside knowledge.
- Keep answers concise and Discord-friendly (under 1800 characters).
- Do not include source URLs in your answer — they are appended automatically.
- Respond with the answer text only — no JSON, no preamble, no sign-off.
```

- [ ] **Step 3: Create `config/gate_prompt.txt`**

```
You decide whether Casei, the support bot for the Bedrock Voice Chat (BVC) Discord server, should answer a Discord message. You do NOT write answers.

Report your decision by calling the gate_decision function:
- is_question: true ONLY if the message asks a factual question about BVC. Greetings, casual chat, opinions, subjective questions ("what is the best...", "do you like..."), and off-topic messages are false.
- answerable_from_context: true ONLY if the provided context contains a specific, direct answer to the question. If you could not quote or paraphrase a specific passage to support an answer, it is false.

When unsure, report false.
```

---

### Task 6: Summon-only handler (`src/bot/handler.rs`, `src/bot/mod.rs` intents)

**Files:**
- Modify: `src/bot/handler.rs`
- Modify: `src/bot/mod.rs:39-41`

**Interfaces:**
- Produces Redis stream entries on `faqbot:messages` with fields: `content`, `author_id`, `channel_id`, `message_id`, `guild_id`, `trigger` (`"mention"` | `"reaction"` | `"owner_ping"`), `owner_pinged` (`"0"`/`"1"`). The `mentioned` field is gone.

- [ ] **Step 1: Rewrite `src/bot/handler.rs`** (full file)

```rust
use crate::config::AppStateKey;
use serenity::async_trait;
use serenity::model::channel::{Message, Reaction, ReactionType};
use serenity::model::gateway::Ready;
use serenity::prelude::*;
use tracing::{error, info, warn};

pub struct Handler;

#[async_trait]
impl EventHandler for Handler {
    async fn ready(&self, ctx: Context, ready: Ready) {
        info!("Bot online as {} (ID: {})", ready.user.name, ready.user.id);
        info!("Connected to {} guilds", ready.guilds.len());

        let data = ctx.data.read().await;
        let state = data.get::<AppStateKey>().unwrap();
        state
            .bot_user_id
            .store(ready.user.id.get(), std::sync::atomic::Ordering::Relaxed);
        drop(data);

        let ctx_clone = ctx.clone();
        tokio::spawn(async move {
            super::worker::worker_loop(ctx_clone).await;
        });
    }

    async fn cache_ready(&self, _ctx: Context, guilds: Vec<serenity::model::id::GuildId>) {
        info!("Cache ready — guilds: {:?}", guilds);
    }

    async fn message(&self, ctx: Context, msg: Message) {
        if msg.author.bot {
            return;
        }

        let data = ctx.data.read().await;
        let state = data.get::<AppStateKey>().unwrap().clone();
        drop(data);

        let bot_id = state
            .bot_user_id
            .load(std::sync::atomic::Ordering::Relaxed);
        let mentioned = bot_id != 0 && msg.mentions.iter().any(|u| u.id.get() == bot_id);
        let owner_pinged = state
            .owner_user_id
            .map(|oid| msg.mentions.iter().any(|u| u.id.get() == oid))
            .unwrap_or(false);

        // Summon-only: ambient chatter never enters the pipeline. The only
        // non-summon trigger is owner-ping protection.
        if !mentioned && !owner_pinged {
            return;
        }

        if state.ignore_channels.contains(&msg.channel_id.get()) {
            return;
        }

        let trigger = if mentioned { "mention" } else { "owner_ping" };
        info!(
            "MSG [#{} @{} trigger={trigger}]: {}",
            msg.channel_id.get(),
            msg.author.name,
            &msg.content[..msg.content.len().min(100)]
        );

        let mut conn = state.redis.clone();
        if let Err(e) = enqueue_message(&mut conn, &msg, trigger, owner_pinged).await {
            error!("Failed to enqueue: {e}");
        } else {
            info!("Enqueued message {}", msg.id.get());
        }
    }

    async fn reaction_add(&self, ctx: Context, reaction: Reaction) {
        let data = ctx.data.read().await;
        let state = data.get::<AppStateKey>().unwrap().clone();
        drop(data);

        // Only the configured summon emoji triggers anything.
        let Some(cfg_emoji) = state.react_emoji_id else {
            return;
        };
        let is_summon_emoji = matches!(
            &reaction.emoji,
            ReactionType::Custom { id, .. } if id.get() == cfg_emoji
        );
        if !is_summon_emoji {
            return;
        }

        // Ignore the bot's own ack reactions.
        let bot_id = state
            .bot_user_id
            .load(std::sync::atomic::Ordering::Relaxed);
        if reaction.user_id.map(|u| u.get()) == Some(bot_id) {
            return;
        }

        if state.ignore_channels.contains(&reaction.channel_id.get()) {
            return;
        }

        // Answer each message at most once, however many people react.
        let mut conn = state.redis.clone();
        let dedupe_key = format!("faqbot:reacted:{}", reaction.message_id.get());
        let claimed: Option<String> = redis::cmd("SET")
            .arg(&dedupe_key)
            .arg("1")
            .arg("NX")
            .arg("EX")
            .arg(86400)
            .query_async(&mut conn)
            .await
            .unwrap_or(None);
        if claimed.is_none() {
            return;
        }

        let msg = match reaction.message(&ctx.http).await {
            Ok(m) => m,
            Err(e) => {
                warn!(
                    "Failed to fetch reacted message {}: {e}",
                    reaction.message_id.get()
                );
                return;
            }
        };
        if msg.author.bot || msg.content.trim().is_empty() {
            return;
        }

        info!(
            "REACTION summon [#{}] msg {} by {:?}",
            reaction.channel_id.get(),
            msg.id.get(),
            reaction.user_id
        );

        if let Err(e) = enqueue_message(&mut conn, &msg, "reaction", false).await {
            error!("Failed to enqueue reaction summon: {e}");
        }
    }
}

const STREAM: &str = "faqbot:messages";

async fn enqueue_message(
    conn: &mut redis::aio::MultiplexedConnection,
    msg: &Message,
    trigger: &str,
    owner_pinged: bool,
) -> Result<(), redis::RedisError> {
    let guild = msg
        .guild_id
        .map(|g| g.get().to_string())
        .unwrap_or_default();
    redis::cmd("XADD")
        .arg(STREAM)
        .arg("MAXLEN")
        .arg("~")
        .arg("10000")
        .arg("*")
        .arg("content")
        .arg(&msg.content)
        .arg("author_id")
        .arg(msg.author.id.get().to_string())
        .arg("channel_id")
        .arg(msg.channel_id.get().to_string())
        .arg("message_id")
        .arg(msg.id.get().to_string())
        .arg("guild_id")
        .arg(guild)
        .arg("trigger")
        .arg(trigger)
        .arg("owner_pinged")
        .arg(if owner_pinged { "1" } else { "0" })
        .query_async(conn)
        .await
}
```

- [ ] **Step 2: Add the reactions gateway intent in `src/bot/mod.rs`**

```rust
    let intents = GatewayIntents::GUILDS
        | GatewayIntents::GUILD_MESSAGES
        | GatewayIntents::GUILD_MESSAGE_REACTIONS
        | GatewayIntents::MESSAGE_CONTENT;
```

---

### Task 7: Worker (`src/bot/worker.rs`) + verify + commit

**Files:**
- Modify: `src/bot/worker.rs`

**Interfaces:**
- Consumes: stream fields from Task 6, `query::answer_question(state, question)` from Task 5, `db::insert_rag_log` from Task 3.

- [ ] **Step 1: Rewrite `process_message`**

Behavior: unknown/legacy triggers are skipped; `owner_ping` trigger → timeout + warning only, no RAG; summons (`mention`/`reaction`) → cooldown check, mention gets ack emoji, then RAG; gated-out or errored summons stay silent. (`timeout_user`, `worker_loop`, `ensure_consumer_group` unchanged.)

```rust
async fn process_message(
    ctx: &Context,
    state: &AppState,
    fields: &HashMap<String, redis::Value>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let get_str = |k: &str| -> String {
        match fields.get(k) {
            Some(redis::Value::BulkString(bytes)) => {
                String::from_utf8_lossy(bytes).to_string()
            }
            Some(redis::Value::SimpleString(s)) => s.clone(),
            _ => String::new(),
        }
    };

    let content = get_str("content");
    let author_id: u64 = get_str("author_id").parse().unwrap_or(0);
    let channel_id: u64 = get_str("channel_id").parse().unwrap_or(0);
    let message_id: u64 = get_str("message_id").parse().unwrap_or(0);
    let trigger = get_str("trigger");
    let owner_pinged = get_str("owner_pinged") == "1";
    let guild_id: Option<u64> = get_str("guild_id").parse().ok().filter(|&id: &u64| id != 0);

    if author_id == 0 || channel_id == 0 {
        return Ok(());
    }
    // Skip legacy/unknown entries (e.g. pre-deploy stream backlog).
    if !matches!(trigger.as_str(), "mention" | "reaction" | "owner_ping") {
        return Ok(());
    }

    let chan = ChannelId::new(channel_id);
    let msg_id = serenity::model::id::MessageId::new(message_id);

    // Owner-ping protection is independent of answering.
    if owner_pinged {
        info!("Owner pinged by user {author_id} — timing out and sending warning");
        timeout_user(ctx, state, author_id, guild_id).await;
    }
    if trigger == "owner_ping" {
        chan.send_message(
            &ctx.http,
            serenity::builder::CreateMessage::new()
                .content(&state.owner_ping_message)
                .reference_message((chan, msg_id)),
        )
        .await?;
        db::insert_rag_log(
            &state.db, author_id, channel_id, message_id, guild_id, &content,
            false, true, None, None, None, None, None, true, "owner_ping",
        );
        return Ok(());
    }

    // ── Explicit summon (mention or reaction) from here on ──
    if state.is_on_cooldown(author_id) {
        info!("User {author_id} on cooldown, skipping");
        return Ok(());
    }

    let mentioned = trigger == "mention";

    // Ack a mention with the emoji; reaction summons already carry it.
    if mentioned {
        if let Some(emoji) = state.reaction_type() {
            if let Err(e) = ctx.http.create_reaction(chan, msg_id, &emoji).await {
                warn!("Failed to add reaction: {e}");
            }
        }
    }

    // Strip Discord mention tags for cleaner input
    let clean_content = {
        let re = regex_lite::Regex::new(r"<[@#][!&]?\d+>").unwrap();
        let stripped = re.replace_all(&content, "");
        let re2 = regex_lite::Regex::new(r"@\S+").unwrap();
        re2.replace_all(&stripped, "").trim().to_string()
    };
    if clean_content.is_empty() {
        return Ok(());
    }

    info!("RAG query: \"{}\"", &clean_content[..clean_content.len().min(80)]);

    match query::answer_question(state, &clean_content).await {
        Ok(RagResult::Answer {
            message,
            sources,
            top_similarity,
            chunks_retrieved,
        }) => {
            let mut reply = message.clone();
            if !sources.is_empty() {
                reply.push_str(&format!("\n\n{sources}"));
            }
            if owner_pinged {
                reply.push_str(&format!("\n\n{}", state.owner_ping_message));
            }

            chan.send_message(
                &ctx.http,
                serenity::builder::CreateMessage::new()
                    .content(&reply)
                    .reference_message((chan, msg_id)),
            )
            .await?;
            state.set_cooldown(author_id);

            db::insert_rag_log(
                &state.db, author_id, channel_id, message_id, guild_id, &content,
                mentioned, owner_pinged, Some(top_similarity), Some(chunks_retrieved),
                Some(true), Some(&message), None, true, "responded",
            );
        }
        Ok(RagResult::NoResponse {
            gate_reason,
            top_similarity,
            chunks_retrieved,
            gate_answerable,
        }) => {
            // Summoned but unable to answer → stay silent.
            // Owner-ping warning still applies.
            if owner_pinged {
                chan.send_message(
                    &ctx.http,
                    serenity::builder::CreateMessage::new()
                        .content(&state.owner_ping_message)
                        .reference_message((chan, msg_id)),
                )
                .await?;
            }

            db::insert_rag_log(
                &state.db, author_id, channel_id, message_id, guild_id, &content,
                mentioned, owner_pinged, top_similarity, chunks_retrieved,
                gate_answerable, None, None, owner_pinged, &gate_reason,
            );
        }
        Err(e) => {
            // Unable to answer → silence (per spec), just log.
            error!("RAG pipeline error: {e}");
            db::insert_rag_log(
                &state.db, author_id, channel_id, message_id, guild_id, &content,
                mentioned, owner_pinged, None, None, None, None,
                Some(&e.to_string()), false, "error",
            );
        }
    }

    Ok(())
}
```

- [ ] **Step 2: Full build + tests**

Run: `cargo build 2>&1 | tail -5` → Expected: success.
Run: `cargo test` → Expected: 4 inference tests pass.
Run: `cargo clippy 2>&1 | tail -20` (if installed) → Expected: no new warnings; delete any now-unused items it flags.

- [ ] **Step 3: Commit**

```bash
git add -A
git commit -m "feat: DO inference, summon-only gating, two-call gate/generate split"
```

---

### Task 8: Environment + rollout notes

**Files:**
- Modify: `.env` (user's local — list required changes, never invent secrets)

- [ ] **Step 1: Tell the user which env vars change**

Add: `DO_INFERENCE_API_KEY` (required). Optional overrides: `DO_INFERENCE_BASE_URL`, `GATE_MODEL`, `GENERATION_MODEL`, `EMBEDDING_MODEL`, `SIMILARITY_THRESHOLD`.
Now dead (safe to remove): `TOGETHER_API_KEY`, `TOGETHER_MODEL`, `TOGETHER_EMBEDDING_MODEL`, `OLLAMA_URL`, `OLLAMA_MODEL`, `CONFIDENCE_THRESHOLD`, `UNCERTAINTY_FLOOR`, `REVIEW_THRESHOLD`, `GENERATION_CONFIDENCE_THRESHOLD`.

- [ ] **Step 2: Note the one-time re-embed**

First startup after deploy re-embeds the entire wiki automatically (the `embedding_model` column mismatch triggers it). No manual wipe needed.

## Deleted by this plan (the "net effect")

- Both `!mentioned` similarity branches and `review_threshold`
- `generation_confidence_threshold` and the self-reported `confidence` float
- `clean_llm_response` and the `</think>`/```json``` scrubbing
- `json_parse_error` path and the fused `{confidence, message, response-intent}` parsing
- The "I'm not sure about that one!" and "having trouble thinking" fallback messages (silence instead)
- Ambient ≥10-char message ingestion
- Ollama as a second provider (one base URL, one key)
