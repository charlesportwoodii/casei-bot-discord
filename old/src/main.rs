use dashmap::DashMap;
use redis::AsyncCommands;
use redis::streams::{StreamReadOptions, StreamReadReply};
use reqwest::Client as HttpClient;
use serde::{Deserialize, Serialize};
use serenity::async_trait;
use serenity::model::channel::Message;
use serenity::model::gateway::Ready;
use serenity::model::id::ChannelId;
use serenity::prelude::*;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{error, info, warn};

// ─── Config Types ─────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FaqEntry {
    id: u32,
    topic: String,
    question: String,
    url: String,
    #[serde(default)]
    answer: Option<String>,
    #[serde(default)]
    variations: Vec<String>,
    #[serde(default)]
    keywords: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ChannelRule {
    correct_channels: Vec<u64>,
    redirect_message: String,
}

#[derive(Debug, Clone, Deserialize)]
struct BotConfig {
    #[serde(default)]
    ignore_channels: Vec<u64>,
}

#[derive(Debug, Deserialize)]
struct TogetherResponse {
    choices: Vec<TogetherChoice>,
}

#[derive(Debug, Deserialize)]
struct TogetherChoice {
    message: TogetherMessage,
}

#[derive(Debug, Deserialize)]
struct TogetherMessage {
    content: String,
}

#[derive(Debug, Deserialize)]
struct Classification {
    #[serde(default)]
    is_question: bool,
    #[serde(default)]
    is_faq: bool,
    #[serde(default)]
    faq_id: Option<u32>,
    #[serde(default)]
    topic: Option<String>,
    #[serde(default)]
    confidence: f64,
}

// ─── SQLite for uncertain messages ────────────────────────

fn init_review_db(path: &str) -> rusqlite::Connection {
    let conn = rusqlite::Connection::open(path).expect("Failed to open review DB");
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS uncertain_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            author_id TEXT NOT NULL,
            channel_id TEXT NOT NULL,
            message_id TEXT NOT NULL,
            classified_topic TEXT,
            confidence REAL NOT NULL,
            faq_id INTEGER,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_uncertain_confidence
            ON uncertain_messages(confidence);
        CREATE INDEX IF NOT EXISTS idx_uncertain_topic
            ON uncertain_messages(classified_topic);",
    )
    .expect("Failed to init review DB schema");
    conn
}

fn insert_uncertain(
    db: &std::sync::Mutex<rusqlite::Connection>,
    content: &str,
    author_id: u64,
    channel_id: u64,
    message_id: u64,
    topic: Option<&str>,
    confidence: f64,
    faq_id: Option<u32>,
) {
    let conn = db.lock().unwrap();
    if let Err(e) = conn.execute(
        "INSERT INTO uncertain_messages
         (content, author_id, channel_id, message_id, classified_topic, confidence, faq_id)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        rusqlite::params![
            content,
            author_id.to_string(),
            channel_id.to_string(),
            message_id.to_string(),
            topic,
            confidence,
            faq_id,
        ],
    ) {
        error!("Failed to insert uncertain message: {e}");
    }
}

// ─── App State ────────────────────────────────────────────

struct AppState {
    faq_entries: Vec<FaqEntry>,
    channel_rules: HashMap<String, ChannelRule>,
    system_prompt: String,
    together_api_key: String,
    together_model: String,
    bot_user_id: std::sync::atomic::AtomicU64,
    owner_user_id: Option<u64>,
    owner_ping_message: String,
    owner_ping_timeout_secs: u64,
    confidence_threshold: f64,
    uncertainty_floor: f64,
    cooldown_secs: u64,
    cooldowns: DashMap<u64, Instant>,
    ignore_channels: Vec<u64>,
    react_emoji_id: Option<u64>,
    react_emoji_name: String,
    http: HttpClient,
    redis: redis::aio::MultiplexedConnection,
    review_db: std::sync::Mutex<rusqlite::Connection>,
}

impl AppState {
    fn is_on_cooldown(&self, user_id: u64) -> bool {
        self.cooldowns
            .get(&user_id)
            .is_some_and(|t| t.elapsed() < Duration::from_secs(self.cooldown_secs))
    }

    fn set_cooldown(&self, user_id: u64) {
        self.cooldowns.insert(user_id, Instant::now());
    }

    fn reaction_type(&self) -> Option<serenity::model::channel::ReactionType> {
        self.react_emoji_id.map(|id| {
            serenity::model::channel::ReactionType::Custom {
                animated: false,
                id: serenity::model::id::EmojiId::new(id),
                name: Some(self.react_emoji_name.clone()),
            }
        })
    }
}

struct AppStateKey;
impl TypeMapKey for AppStateKey {
    type Value = Arc<AppState>;
}

// ─── Build system prompt ──────────────────────────────────

fn build_system_prompt(entries: &[FaqEntry]) -> String {
    let mut faq_block = String::new();
    for e in entries {
        faq_block.push_str(&format!(
            "\nFAQ #{} [topic:{}]: \"{}\"\n",
            e.id, e.topic, e.question
        ));
        if !e.variations.is_empty() {
            let max_variations = 4;
            let examples: Vec<&str> = e.variations.iter()
                .take(max_variations)
                .map(|s| s.as_str())
                .collect();
            faq_block.push_str(&format!("  Similar: {}\n", examples.join(" | ")));
            if e.variations.len() > max_variations {
                faq_block.push_str(&format!(
                    "  (+{} more phrasings)\n",
                    e.variations.len() - max_variations
                ));
            }
        }
    }

    format!(
        r#"Classify Discord messages. Determine if a message is someone ASKING A QUESTION answered by these FAQs:
{faq_block}
RULES:
- Match QUESTIONS (?, "how do I", "can I", "does it", requests for help)
- Match COMMANDS directed at the bot ("share the X info", "tell me about X", "explain X", "help me with X")
- Do NOT match opinions, statements, or casual chat
- Users have bad spelling. Focus on INTENT not exact words
- topic must be one of the FAQ topics above, or null
- Respond ONLY with JSON, nothing else

Format: {{"is_question":bool,"is_faq":bool,"faq_id":number|null,"topic":string|null,"confidence":0.0-1.0}}

Example: {{"is_question":true,"is_faq":true,"faq_id":1,"topic":"aternos","confidence":0.9}}
Not a question: {{"is_question":false,"is_faq":false,"faq_id":null,"topic":null,"confidence":0.0}}
Question but no FAQ match: {{"is_question":true,"is_faq":false,"faq_id":null,"topic":null,"confidence":0.0}}"#
    )
}

// ─── Together.ai Classification ───────────────────────────

async fn classify_message(state: &AppState, content: &str) -> Option<Classification> {
    let body = serde_json::json!({
        "model": state.together_model,
        "messages": [
            {"role": "system", "content": state.system_prompt},
            {"role": "user", "content": content},
        ],
        "max_tokens": 128,
        "temperature": 0.0,
    });

    let resp = state
        .http
        .post("https://api.together.xyz/v1/chat/completions")
        .header("Authorization", format!("Bearer {}", state.together_api_key))
        .json(&body)
        .timeout(Duration::from_secs(30))
        .send()
        .await;

    match resp {
        Ok(r) if r.status().is_success() => {
            let together_resp: TogetherResponse = match r.json().await {
                Ok(v) => v,
                Err(e) => {
                    error!("Deserialize Together response: {e}");
                    return None;
                }
            };
            let raw = together_resp
                .choices
                .first()?
                .message
                .content
                .trim()
                .to_string();
            let without_think = if let Some(end) = raw.find("</think>") {
                raw[end + 8..].trim()
            } else {
                raw.trim()
            };
            let cleaned = without_think
                .trim_start_matches("```json")
                .trim_start_matches("```")
                .trim_end_matches("```")
                .trim();
            info!("Together raw response: {cleaned}");
            match serde_json::from_str::<Classification>(cleaned) {
                Ok(c) => Some(c),
                Err(e) => {
                    error!("Parse classification JSON: {e} — raw: {cleaned}");
                    None
                }
            }
        }
        Ok(r) => {
            let status = r.status();
            let body = r.text().await.unwrap_or_default();
            error!("Together status {status}: {body}");
            None
        }
        Err(e) => {
            error!("Together request failed: {e}");
            None
        }
    }
}

// ─── Redis helpers ────────────────────────────────────────

const STREAM: &str = "faqbot:messages";
const GROUP: &str = "faqbot-workers";
const CONSUMER: &str = "worker-1";

async fn ensure_consumer_group(conn: &mut redis::aio::MultiplexedConnection) {
    let result: Result<(), _> = redis::cmd("XGROUP")
        .arg("CREATE")
        .arg(STREAM)
        .arg(GROUP)
        .arg("0")
        .arg("MKSTREAM")
        .query_async(conn)
        .await;
    match result {
        Ok(()) => info!("Created consumer group '{GROUP}'"),
        Err(e) if e.to_string().contains("BUSYGROUP") => {
            info!("Consumer group '{GROUP}' already exists");
        }
        Err(e) => panic!("Failed to create consumer group: {e}"),
    }
}

async fn enqueue_message(
    conn: &mut redis::aio::MultiplexedConnection,
    msg: &Message,
    mentioned: bool,
    owner_pinged: bool,
) -> Result<(), redis::RedisError> {
    let guild = msg.guild_id.map(|g| g.get().to_string()).unwrap_or_default();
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
        .arg("mentioned")
        .arg(if mentioned { "1" } else { "0" })
        .arg("owner_pinged")
        .arg(if owner_pinged { "1" } else { "0" })
        .query_async(conn)
        .await
}

// ─── Discord Event Handler ────────────────────────────────

struct Handler;

#[async_trait]
impl EventHandler for Handler {
    async fn ready(&self, ctx: Context, ready: Ready) {
        info!("Bot online as {} (ID: {})", ready.user.name, ready.user.id);
        info!("Connected to {} guilds", ready.guilds.len());

        let data = ctx.data.read().await;
        let state = data.get::<AppStateKey>().unwrap();
        state.bot_user_id.store(ready.user.id.get(), std::sync::atomic::Ordering::Relaxed);
        drop(data);

        let ctx_clone = ctx.clone();
        tokio::spawn(async move {
            worker_loop(ctx_clone).await;
        });
    }

    async fn cache_ready(&self, _ctx: Context, guilds: Vec<serenity::model::id::GuildId>) {
        info!("Cache ready — guilds: {:?}", guilds);
    }

    async fn message(&self, ctx: Context, msg: Message) {
        tracing::debug!(
            "RAW event: author={} bot={} channel={} len={} content={:?}",
            msg.author.name,
            msg.author.bot,
            msg.channel_id.get(),
            msg.content.len(),
            &msg.content[..msg.content.len().min(50)]
        );

        if msg.author.bot {
            return;
        }

        let data = ctx.data.read().await;
        let state = data.get::<AppStateKey>().unwrap().clone();

        let bot_id = state.bot_user_id.load(std::sync::atomic::Ordering::Relaxed);
        let mentioned = bot_id != 0 && msg.mentions.iter().any(|u| u.id.get() == bot_id);

        if msg.content.trim().len() < 10 && !mentioned {
            return;
        }

        if state.ignore_channels.contains(&msg.channel_id.get()) && !mentioned {
            return;
        }

        info!(
            "MSG [#{} @{}]: {}",
            msg.channel_id.get(),
            msg.author.name,
            &msg.content[..msg.content.len().min(100)]
        );

        let owner_pinged = state.owner_user_id
            .map(|oid| msg.mentions.iter().any(|u| u.id.get() == oid))
            .unwrap_or(false);

        let mut conn = state.redis.clone();

        if let Err(e) = enqueue_message(&mut conn, &msg, mentioned, owner_pinged).await {
            error!("Failed to enqueue: {e}");
        } else {
            info!("Enqueued message {}", msg.id.get());
        }
    }
}

// ─── Worker Loop ──────────────────────────────────────────

async fn worker_loop(ctx: Context) {
    info!("Worker started, reading from stream '{STREAM}'");

    let data = ctx.data.read().await;
    let state = data.get::<AppStateKey>().unwrap().clone();
    drop(data);

    let mut conn = state.redis.clone();
    let opts = StreamReadOptions::default()
        .group(GROUP, CONSUMER)
        .count(1)
        .block(5000);

    loop {
        let result: Result<StreamReadReply, _> =
            conn.xread_options(&[STREAM], &[">"], &opts).await;

        match result {
            Ok(reply) => {
                for key in reply.keys {
                    for stream_id in key.ids {
                        let id = stream_id.id.clone();
                        if let Err(e) =
                            process_message(&ctx, &state, &stream_id.map).await
                        {
                            error!("Processing {id}: {e}");
                        }
                        let _: Result<(), _> = redis::cmd("XACK")
                            .arg(STREAM)
                            .arg(GROUP)
                            .arg(&id)
                            .query_async(&mut conn)
                            .await;
                    }
                }
            }
            Err(e) => {
                error!("Worker read error: {e}");
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
        }
    }
}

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
    let mentioned = get_str("mentioned") == "1";
    let owner_pinged = get_str("owner_pinged") == "1";
    let guild_id: Option<u64> = get_str("guild_id").parse().ok().filter(|&id: &u64| id != 0);

    if author_id == 0 || channel_id == 0 {
        return Ok(());
    }

    if !mentioned && state.is_on_cooldown(author_id) {
        info!("User {author_id} on cooldown, skipping");
        return Ok(());
    }

    let chan = ChannelId::new(channel_id);
    let msg_id = serenity::model::id::MessageId::new(message_id);

    // Always react on mention
    if mentioned {
        if let Some(emoji) = state.reaction_type() {
            if let Err(e) = ctx.http.create_reaction(chan, msg_id, &emoji).await {
                warn!("Failed to add reaction: {e}");
            }
        }
    }

    // Strip Discord mention tags and @references for cleaner input
    let clean_content = {
        let re = regex_lite::Regex::new(r"<[@#][!&]?\d+>").unwrap();
        let stripped = re.replace_all(&content, "");
        let re2 = regex_lite::Regex::new(r"@\S+").unwrap();
        re2.replace_all(&stripped, "").trim().to_string()
    };

    info!("Classifying: \"{}\"", &clean_content[..clean_content.len().min(80)]);
    let c = match classify_message(state, &clean_content).await {
        Some(c) => c,
        None => {
            warn!("Classification failed, discarding");
            if mentioned {
                chan.send_message(
                    &ctx.http,
                    serenity::builder::CreateMessage::new()
                        .content("Hmm, I'm having trouble thinking right now. Try again in a moment!")
                        .reference_message((chan, msg_id)),
                )
                .await?;
            }
            return Ok(());
        }
    };

    info!(
        "Classified: is_q={} is_faq={} topic={:?} conf={:.2} faq_id={:?}",
        c.is_question, c.is_faq, c.topic, c.confidence, c.faq_id,
    );

    // ── Gate: not a question → discard (unless mentioned) ──
    if !c.is_question && !mentioned {
        info!("Not a question, discarding");
        return Ok(());
    }

    // ── Uncertain zone → log for review (unless mentioned) ──
    if !mentioned
        && c.confidence >= state.uncertainty_floor
        && c.confidence < state.confidence_threshold
    {
        info!(
            "UNCERTAIN (conf={:.2}), saving to review DB: \"{}\"",
            c.confidence,
            &content[..content.len().min(80)]
        );
        insert_uncertain(
            &state.review_db,
            &content,
            author_id,
            channel_id,
            message_id,
            c.topic.as_deref(),
            c.confidence,
            c.faq_id,
        );
        return Ok(());
    }

    // Below floor → discard (unless mentioned)
    if !mentioned && c.confidence < state.confidence_threshold {
        info!("Below threshold (conf={:.2}), discarding", c.confidence);
        return Ok(());
    }

    // ── Above threshold: take action ──
    let mut responded = false;

    // Resolve faq_id: model's id → topic lookup → keyword scan
    let resolved_faq_id = c.faq_id.or_else(|| {
        c.topic.as_ref().and_then(|topic| {
            state.faq_entries.iter()
                .find(|e| e.topic.eq_ignore_ascii_case(topic))
                .map(|e| {
                    info!("Resolved faq_id={} from topic '{topic}' (model didn't provide id)", e.id);
                    e.id
                })
        })
    }).or_else(|| {
        let lower = clean_content.to_lowercase();
        state.faq_entries.iter()
            .find(|e| {
                lower.contains(&e.topic.to_lowercase())
                    || e.keywords.iter().any(|k| lower.contains(&k.to_lowercase()))
            })
            .map(|e| {
                info!("Resolved faq_id={} from keyword scan (topic '{}')", e.id, e.topic);
                e.id
            })
    });

    // If owner was pinged and this is a question, timeout the user
    if owner_pinged && c.is_question {
        info!("Owner ping + question detected — timing out user {author_id}");

        if let Some(gid) = guild_id {
            let timeout_until = chrono::Utc::now()
                + chrono::Duration::seconds(state.owner_ping_timeout_secs as i64);

            let builder = serenity::builder::EditMember::new()
                .disable_communication_until(timeout_until.to_rfc3339());

            let guild = serenity::model::id::GuildId::new(gid);
            let user = serenity::model::id::UserId::new(author_id);

            if let Err(e) = guild.edit_member(&ctx.http, user, builder).await {
                warn!("Failed to timeout user {author_id}: {e}");
            }
        }
    }

    // Check wrong channel
    let mut redirect_sent = false;
    if let Some(ref topic) = c.topic {
        if let Some(rule) = state.channel_rules.get(topic.as_str()) {
            if !rule.correct_channels.is_empty()
                && !rule.correct_channels.contains(&channel_id)
            {
                chan.send_message(
                    &ctx.http,
                    serenity::builder::CreateMessage::new()
                        .content(&rule.redirect_message)
                        .reference_message((chan, msg_id)),
                )
                .await?;
                state.set_cooldown(author_id);
                redirect_sent = true;
                responded = true;
            }
        }
    }

    // Post FAQ answer
    if !responded {
        if let Some(faq_id) = resolved_faq_id {
            if let Some(entry) = state.faq_entries.iter().find(|e| e.id == faq_id) {
                let prefix = if redirect_sent {
                    "Also, this might already be answered:"
                } else {
                    "This looks like it might be answered in our FAQ:"
                };

                let mut faq_msg = format!("{prefix}\n**{}**", entry.question);
                if let Some(answer) = &entry.answer {
                    faq_msg.push_str(&format!("\n{answer}"));
                }
                if !entry.url.is_empty() {
                    faq_msg.push_str(&format!("\n→ {}", entry.url));
                }
                if owner_pinged {
                    faq_msg.push_str(&format!("\n\n{}", state.owner_ping_message));
                }

                chan.send_message(
                    &ctx.http,
                    serenity::builder::CreateMessage::new()
                        .content(&faq_msg)
                        .reference_message((chan, msg_id)),
                )
                .await?;
                state.set_cooldown(author_id);
                responded = true;
            }
        }
    }

    // React with custom emoji if we responded (and wasn't already reacted via mention)
    if responded && !mentioned {
        if let Some(emoji) = state.reaction_type() {
            if let Err(e) = ctx.http.create_reaction(chan, msg_id, &emoji).await {
                warn!("Failed to add reaction: {e}");
            }
        }
    }

    // Mentioned but nothing matched — send fallback
    if mentioned && !responded {
        let mut fallback = "I'm not sure about that one! Maybe someone else can help, or try rephrasing your question.".to_string();
        if owner_pinged {
            fallback.push_str(&format!("\n\n{}", state.owner_ping_message));
        }
        chan.send_message(
            &ctx.http,
            serenity::builder::CreateMessage::new()
                .content(&fallback)
                .reference_message((chan, msg_id)),
        )
        .await?;
    }

    Ok(())
}

// ─── Main ─────────────────────────────────────────────────

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "faqbot=info".into()),
        )
        .init();

    let token = env::var("DISCORD_BOT_TOKEN").expect("DISCORD_BOT_TOKEN not set");
    let together_api_key =
        env::var("TOGETHER_API_KEY").expect("TOGETHER_API_KEY not set");
    let together_model = env::var("TOGETHER_MODEL")
        .unwrap_or_else(|_| "Qwen/Qwen2.5-7B-Instruct-Turbo".into());
    let redis_url =
        env::var("REDIS_URL").unwrap_or_else(|_| "redis://127.0.0.1:6379/0".into());
    let confidence: f64 = env::var("CONFIDENCE_THRESHOLD")
        .unwrap_or_else(|_| "0.7".into())
        .parse()
        .unwrap_or(0.7);
    let uncertainty_floor: f64 = env::var("UNCERTAINTY_FLOOR")
        .unwrap_or_else(|_| "0.4".into())
        .parse()
        .unwrap_or(0.4);
    let cooldown: u64 = env::var("COOLDOWN_SECONDS")
        .unwrap_or_else(|_| "120".into())
        .parse()
        .unwrap_or(120);
    let db_path =
        env::var("REVIEW_DB_PATH").unwrap_or_else(|_| "data/review.db".into());

    // Owner ping protection
    let owner_user_id: Option<u64> = env::var("OWNER_USER_ID")
        .ok()
        .and_then(|s| s.parse().ok());
    let owner_ping_message = env::var("OWNER_PING_MESSAGE")
        .unwrap_or_else(|_| "Please don't ping the server owner directly. Use the support channels or ask @Casei for help!".into());
    let owner_ping_timeout_secs: u64 = env::var("OWNER_PING_TIMEOUT_SECS")
        .unwrap_or_else(|_| "300".into())
        .parse()
        .unwrap_or(300);

    if let Some(oid) = owner_user_id {
        info!("Owner ping protection enabled (ID: {oid}, timeout: {owner_ping_timeout_secs}s)");
    }

    // Custom reaction emoji
    let react_emoji_name =
        env::var("REACT_EMOJI_NAME").unwrap_or_else(|_| "casei".into());
    let react_emoji_id: Option<u64> = env::var("REACT_EMOJI_ID")
        .ok()
        .and_then(|s| s.parse().ok());

    if react_emoji_id.is_some() {
        info!("React emoji: :{react_emoji_name}: (ID: {})", react_emoji_id.unwrap());
    } else {
        warn!("REACT_EMOJI_ID not set — reactions disabled");
    }

    // Ensure data dir exists
    if let Some(parent) = Path::new(&db_path).parent() {
        fs::create_dir_all(parent).ok();
    }

    let faq_entries: Vec<FaqEntry> = serde_json::from_str(
        &fs::read_to_string("config/faq.json").expect("config/faq.json not found"),
    )
    .expect("Invalid faq.json");

    let channel_rules: HashMap<String, ChannelRule> =
        fs::read_to_string("config/channels.json")
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

    info!("FAQ entries: {}", faq_entries.len());
    info!("Channel rules: {} topics", channel_rules.len());
    info!("Model: {together_model} (Together.ai)");
    info!("Confidence threshold: {confidence} | Uncertainty floor: {uncertainty_floor}");

    // Redis
    let redis_client = redis::Client::open(redis_url).expect("Invalid REDIS_URL");
    let mut redis_conn = redis_client
        .get_multiplexed_async_connection()
        .await
        .expect("Failed to connect to Redis");
    ensure_consumer_group(&mut redis_conn).await;

    // SQLite review DB
    let review_db = std::sync::Mutex::new(init_review_db(&db_path));

    // Bot config (ignore list)
    let bot_config: BotConfig = fs::read_to_string("config/bot.json")
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(BotConfig {
            ignore_channels: Vec::new(),
        });

    info!("Ignoring {} channels", bot_config.ignore_channels.len());

    let system_prompt = build_system_prompt(&faq_entries);

    let state = Arc::new(AppState {
        faq_entries,
        channel_rules,
        system_prompt,
        together_api_key,
        together_model,
        bot_user_id: std::sync::atomic::AtomicU64::new(0),
        owner_user_id,
        owner_ping_message,
        owner_ping_timeout_secs,
        confidence_threshold: confidence,
        uncertainty_floor,
        cooldown_secs: cooldown,
        cooldowns: DashMap::new(),
        ignore_channels: bot_config.ignore_channels,
        react_emoji_id,
        react_emoji_name,
        http: HttpClient::new(),
        redis: redis_conn,
        review_db,
    });

    let intents = GatewayIntents::GUILDS
        | GatewayIntents::GUILD_MESSAGES
        | GatewayIntents::MESSAGE_CONTENT;
    let mut client = serenity::Client::builder(&token, intents)
        .event_handler(Handler)
        .await
        .expect("Failed to create Discord client");

    {
        let mut data = client.data.write().await;
        data.insert::<AppStateKey>(state);
    }

    info!("Starting bot...");
    if let Err(e) = client.start().await {
        error!("Bot crashed: {e}");
    }
}