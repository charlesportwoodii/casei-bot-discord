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
    // Together.ai (generation)
    pub together_api_key: String,
    pub generation_model: String,
    // Ollama (embeddings)
    pub ollama_url: String,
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
    // RAG thresholds
    pub similarity_threshold: f64,
    pub review_threshold: f64,
    pub generation_confidence_threshold: f64,
    // Wiki
    pub wiki_path: String,
    pub wiki_base_url: String,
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

    pub fn reaction_type(&self) -> Option<serenity::model::channel::ReactionType> {
        self.react_emoji_id.map(|id| {
            serenity::model::channel::ReactionType::Custom {
                animated: false,
                id: serenity::model::id::EmojiId::new(id),
                name: Some(self.react_emoji_name.clone()),
            }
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

pub async fn build_state() -> std::sync::Arc<AppState> {
    let together_api_key = env::var("TOGETHER_API_KEY").expect("TOGETHER_API_KEY not set");
    let generation_model = env_or("TOGETHER_GENERATION_MODEL", "Qwen/Qwen2.5-7B-Instruct-Turbo");
    let ollama_url = env_or("OLLAMA_URL", "http://127.0.0.1:11434");
    let embedding_model = env_or("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:8b");

    let redis_url = env_or("REDIS_URL", "redis://127.0.0.1:6379/0");
    let cooldown_secs: u64 = env_parse("COOLDOWN_SECONDS", 120);
    let db_path = env_or("DB_PATH", "data/casei.db");

    let owner_user_id: Option<u64> = env::var("OWNER_USER_ID")
        .ok()
        .and_then(|s| s.parse().ok());
    let owner_ping_message = env_or(
        "OWNER_PING_MESSAGE",
        "Please don't ping the server owner directly. Use the support channels or ask @Casei for help!",
    );
    let owner_ping_timeout_secs: u64 = env_parse("OWNER_PING_TIMEOUT_SECS", 300);

    let react_emoji_name = env_or("REACT_EMOJI_NAME", "casei");
    let react_emoji_id: Option<u64> = env::var("REACT_EMOJI_ID")
        .ok()
        .and_then(|s| s.parse().ok());

    let similarity_threshold: f64 = env_parse("SIMILARITY_THRESHOLD", 0.55);
    let review_threshold: f64 = env_parse("REVIEW_THRESHOLD", 0.40);
    let generation_confidence_threshold: f64 = env_parse("GENERATION_CONFIDENCE_THRESHOLD", 0.7);

    let wiki_path = env_or("WIKI_PATH", "wiki");
    let wiki_base_url = env_or(
        "WIKI_BASE_URL",
        "https://github.com/Alaydriem/bedrock-voice-chat/wiki",
    );
    let ingest_interval_secs: u64 = env_parse("WIKI_INGEST_INTERVAL_SECS", 3600);

    if let Some(oid) = owner_user_id {
        info!("Owner ping protection enabled (ID: {oid}, timeout: {owner_ping_timeout_secs}s)");
    }
    if react_emoji_id.is_some() {
        info!(
            "React emoji: :{react_emoji_name}: (ID: {})",
            react_emoji_id.unwrap()
        );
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

    info!("Generation model: {generation_model} (Together.ai)");
    info!("Embedding model: {embedding_model} (Ollama @ {ollama_url})");
    info!("Similarity threshold: {similarity_threshold} | Review threshold: {review_threshold}");
    info!("Generation confidence threshold: {generation_confidence_threshold}");
    info!("Cooldown: {cooldown_secs}s");
    info!("Ignoring {} channels", bot_config.ignore_channels.len());

    std::sync::Arc::new(AppState {
        together_api_key,
        generation_model,
        ollama_url,
        embedding_model,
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
        review_threshold,
        generation_confidence_threshold,
        wiki_path,
        wiki_base_url,
        ingest_interval_secs,
    })
}
