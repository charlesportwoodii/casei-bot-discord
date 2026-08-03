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

        let bot_id = state.bot_user_id.load(std::sync::atomic::Ordering::Relaxed);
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
        let preview: String = msg.content.chars().take(100).collect();
        info!(
            "MSG [#{} @{} trigger={trigger}]: {preview}",
            msg.channel_id.get(),
            msg.author.name,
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
        let bot_id = state.bot_user_id.load(std::sync::atomic::Ordering::Relaxed);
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
                release_dedupe(&mut conn, &dedupe_key).await;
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
            release_dedupe(&mut conn, &dedupe_key).await;
        }
    }
}

/// Release a claimed dedupe key so a transient failure doesn't permanently
/// swallow the summon.
async fn release_dedupe(conn: &mut redis::aio::MultiplexedConnection, key: &str) {
    let released: Result<(), redis::RedisError> =
        redis::cmd("DEL").arg(key).query_async(conn).await;
    if let Err(e) = released {
        warn!("Failed to release dedupe key {key}: {e}");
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
    // If the summon is a Discord reply, carry the replied-to message along
    // so a bare "@casei" reply still has a question to answer.
    let (ref_author, ref_content) = msg
        .referenced_message
        .as_deref()
        .map(|m| (m.author.name.clone(), m.content.clone()))
        .unwrap_or_default();
    redis::cmd("XADD")
        .arg(STREAM)
        .arg("MAXLEN")
        .arg("~")
        .arg("10000")
        .arg("*")
        .arg("content")
        .arg(&msg.content)
        .arg("ref_author")
        .arg(ref_author)
        .arg("ref_content")
        .arg(ref_content)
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
