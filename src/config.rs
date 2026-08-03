use dashmap::DashMap;
use reqwest::Client as HttpClient;
use serde::Deserialize;
use std::env;
use std::fs;
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant};
use tracing::{info, warn};

#[derive(Debug, Clone, Deserialize)]
pub struct BotConfig {
    #[serde(default)]
    pub ignore_channels: Vec<u64>,
}

pub struct AppState {
    // DigitalOcean inference (chat + embeddings, one endpoint, one key)
    pub do_api_key: String,
    pub do_base_url: String,
    pub gate_model: String,
    pub generation_model: String,
    pub embedding_model: String,
    // Prompts (loaded once at startup)
    pub intent_prompt: String,
    pub answerability_prompt: String,
    pub system_prompt: String,
    // How many top chunks stage 2 sees. Generation always gets up to 3.
    pub gate_context_chunks: usize,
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
    pub wiki_repo_url: String,
    pub wiki_repo_branch: String,
    pub wiki_content_subdir: String,
    pub wiki_base_url: String,
    pub wiki_chunk_min_chars: usize,
    pub wiki_chunk_max_chars: usize,
    pub ingest_interval_secs: u64,
}

impl AppState {
    pub fn is_on_cooldown(&self, user_id: u64) -> bool {
        self.cooldowns
            .get(&user_id)
            .is_some_and(|t| t.elapsed() < Duration::from_secs(self.cooldown_secs))
    }

    pub fn set_cooldown(&self, user_id: u64) {
        self.cooldowns.insert(user_id, Instant::now());
    }

    /// Where the markdown lives: the clone root plus the content subdirectory.
    /// Git acts on `wiki_path`; the parser acts on this.
    pub fn wiki_content_path(&self) -> String {
        join_content_path(&self.wiki_path, &self.wiki_content_subdir)
    }

    pub fn reaction_type(&self) -> Option<serenity::model::channel::ReactionType> {
        self.react_emoji_id
            .map(|id| serenity::model::channel::ReactionType::Custom {
                animated: false,
                id: serenity::model::id::EmojiId::new(id),
                name: Some(self.react_emoji_name.clone()),
            })
    }
}

pub struct AppStateKey;
impl serenity::prelude::TypeMapKey for AppStateKey {
    type Value = std::sync::Arc<AppState>;
}

fn env_or(key: &str, default: &str) -> String {
    env::var(key).unwrap_or_else(|_| default.into())
}

fn env_parse<T: std::str::FromStr>(key: &str, default: T) -> T {
    env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

/// Join the clone root to the content subdirectory without doubling slashes.
fn join_content_path(root: &str, subdir: &str) -> String {
    format!(
        "{}/{}",
        root.trim_end_matches('/'),
        subdir.trim_start_matches('/')
    )
}

fn load_prompt_file(env_key: &str, default_path: &str) -> String {
    let path = env::var(env_key).unwrap_or_else(|_| default_path.into());
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("Failed to read prompt from '{path}': {e}"))
}

pub async fn build_state() -> std::sync::Arc<AppState> {
    let do_api_key = env::var("DO_INFERENCE_API_KEY").expect("DO_INFERENCE_API_KEY not set");
    let do_base_url = env_or("DO_INFERENCE_BASE_URL", "https://inference.do-ai.run/v1");
    let gate_model = env_or("GATE_MODEL", "openai-gpt-4o-mini");
    let generation_model = env_or("GENERATION_MODEL", "openai-gpt-4o-mini");
    let embedding_model = env_or("EMBEDDING_MODEL", "qwen3-embedding-0.6b");
    let intent_prompt = load_prompt_file("INTENT_PROMPT_PATH", "config/intent_prompt.txt");
    let answerability_prompt =
        load_prompt_file("ANSWERABILITY_PROMPT_PATH", "config/answerability_prompt.txt");
    let system_prompt = load_prompt_file("SYSTEM_PROMPT_PATH", "config/system_prompt.txt");
    let gate_context_chunks: usize = env_parse("GATE_CONTEXT_CHUNKS", 1);

    let redis_url = env_or("REDIS_URL", "redis://127.0.0.1:6379/0");
    let cooldown_secs: u64 = env_parse("COOLDOWN_SECONDS", 120);
    let db_path = env_or("DB_PATH", "data/casei.db");

    let owner_user_id: Option<u64> = env::var("OWNER_USER_ID").ok().and_then(|s| s.parse().ok());
    let owner_ping_message = env_or(
        "OWNER_PING_MESSAGE",
        "Please don't ping the server owner directly. Use the support channels or ask @Casei for help!",
    );
    let owner_ping_timeout_secs: u64 = env_parse("OWNER_PING_TIMEOUT_SECS", 300);

    let react_emoji_name = env_or("REACT_EMOJI_NAME", "casei");
    let react_emoji_id: Option<u64> = env::var("REACT_EMOJI_ID").ok().and_then(|s| s.parse().ok());

    let similarity_threshold: f64 = env_parse("SIMILARITY_THRESHOLD", 0.55);

    let wiki_path = env_or("WIKI_PATH", "wiki");
    let wiki_repo_url = env_or(
        "WIKI_REPO_URL",
        "https://github.com/Alaydriem/bedrock-voice-chat.git",
    );
    let wiki_repo_branch = env_or("WIKI_REPO_BRANCH", "gh-pages-src");
    let wiki_content_subdir = env_or("WIKI_CONTENT_SUBDIR", "src/content/docs/wiki");
    let wiki_base_url = env_or("WIKI_BASE_URL", "https://www.bedrockvoicechat.com/wiki");
    let wiki_chunk_min_chars: usize = env_parse("WIKI_CHUNK_MIN_CHARS", 400);
    let wiki_chunk_max_chars: usize = env_parse("WIKI_CHUNK_MAX_CHARS", 1800);
    let ingest_interval_secs: u64 = env_parse("WIKI_INGEST_INTERVAL_SECS", 3600);

    if let Some(oid) = owner_user_id {
        info!("Owner ping protection enabled (ID: {oid}, timeout: {owner_ping_timeout_secs}s)");
    }
    if let Some(id) = react_emoji_id {
        info!("React emoji: :{react_emoji_name}: (ID: {id})");
    } else {
        warn!("REACT_EMOJI_ID not set — reactions disabled");
    }

    // Ensure data dir exists
    if let Some(parent) = std::path::Path::new(&db_path).parent() {
        fs::create_dir_all(parent).ok();
    }

    // SQLite
    let db_conn = crate::db::init_db(&db_path);

    // Redis
    let redis_client = redis::Client::open(redis_url).expect("Invalid REDIS_URL");
    let redis_conn = redis_client
        .get_multiplexed_async_connection()
        .await
        .expect("Failed to connect to Redis");

    // Bot config (ignore channels)
    let bot_config: BotConfig = fs::read_to_string("config/bot.json")
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(BotConfig {
            ignore_channels: Vec::new(),
        });

    info!("DO inference: {do_base_url}");
    info!(
        "Gate model: {gate_model} | Generation model: {generation_model} | Embedding model: {embedding_model}"
    );
    info!("Similarity threshold: {similarity_threshold}");
    info!("Cooldown: {cooldown_secs}s");
    info!("Ignoring {} channels", bot_config.ignore_channels.len());
    info!("Wiki: {wiki_repo_url} ({wiki_repo_branch}) -> {wiki_path}/{wiki_content_subdir}");
    info!("Chunk bounds: {wiki_chunk_min_chars}-{wiki_chunk_max_chars} chars");

    std::sync::Arc::new(AppState {
        do_api_key,
        do_base_url,
        gate_model,
        generation_model,
        embedding_model,
        intent_prompt,
        answerability_prompt,
        system_prompt,
        gate_context_chunks,
        bot_user_id: AtomicU64::new(0),
        owner_user_id,
        owner_ping_message,
        owner_ping_timeout_secs,
        cooldown_secs,
        cooldowns: DashMap::new(),
        ignore_channels: bot_config.ignore_channels,
        react_emoji_id,
        react_emoji_name,
        http: HttpClient::new(),
        redis: redis_conn,
        db: std::sync::Mutex::new(db_conn),
        similarity_threshold,
        wiki_path,
        wiki_repo_url,
        wiki_repo_branch,
        wiki_content_subdir,
        wiki_base_url,
        wiki_chunk_min_chars,
        wiki_chunk_max_chars,
        ingest_interval_secs,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn joins_clone_root_and_content_subdir() {
        assert_eq!(
            super::join_content_path("wiki", "src/content/docs/wiki"),
            "wiki/src/content/docs/wiki"
        );
        assert_eq!(
            super::join_content_path("wiki/", "/src/content/docs/wiki"),
            "wiki/src/content/docs/wiki"
        );
    }
}
