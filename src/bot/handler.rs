use crate::config::AppStateKey;
use serenity::async_trait;
use serenity::model::channel::Message;
use serenity::model::gateway::Ready;
use serenity::prelude::*;
use tracing::{error, info};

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

        let bot_id = state
            .bot_user_id
            .load(std::sync::atomic::Ordering::Relaxed);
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

        let owner_pinged = state
            .owner_user_id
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

const STREAM: &str = "faqbot:messages";

async fn enqueue_message(
    conn: &mut redis::aio::MultiplexedConnection,
    msg: &Message,
    mentioned: bool,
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
        .arg("mentioned")
        .arg(if mentioned { "1" } else { "0" })
        .arg("owner_pinged")
        .arg(if owner_pinged { "1" } else { "0" })
        .query_async(conn)
        .await
}
