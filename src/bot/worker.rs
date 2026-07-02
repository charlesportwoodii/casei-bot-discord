use crate::config::{AppState, AppStateKey};
use crate::db;
use crate::rag::query::{self, RagResult};
use redis::AsyncCommands;
use redis::streams::{StreamReadOptions, StreamReadReply};
use serenity::model::id::ChannelId;
use serenity::prelude::*;
use std::collections::HashMap;
use std::time::Duration;
use tracing::{error, info, warn};

const STREAM: &str = "faqbot:messages";
const GROUP: &str = "faqbot-workers";
const CONSUMER: &str = "worker-1";

pub async fn ensure_consumer_group(conn: &mut redis::aio::MultiplexedConnection) {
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

pub async fn worker_loop(ctx: Context) {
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
        let result: Result<StreamReadReply, _> = conn.xread_options(&[STREAM], &[">"], &opts).await;

        match result {
            Ok(reply) => {
                for key in reply.keys {
                    for stream_id in key.ids {
                        let id = stream_id.id.clone();
                        if let Err(e) = process_message(&ctx, &state, &stream_id.map).await {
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
            Some(redis::Value::BulkString(bytes)) => String::from_utf8_lossy(bytes).to_string(),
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
            &state.db,
            author_id,
            channel_id,
            message_id,
            guild_id,
            &content,
            false,
            true,
            None,
            None,
            None,
            None,
            None,
            true,
            "owner_ping",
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
    if mentioned
        && let Some(emoji) = state.reaction_type()
        && let Err(e) = ctx.http.create_reaction(chan, msg_id, &emoji).await
    {
        warn!("Failed to add reaction: {e}");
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

    let query_preview: String = clean_content.chars().take(80).collect();
    info!("RAG query: \"{query_preview}\"");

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
                &state.db,
                author_id,
                channel_id,
                message_id,
                guild_id,
                &content,
                mentioned,
                owner_pinged,
                Some(top_similarity),
                Some(chunks_retrieved),
                Some(true),
                Some(&message),
                None,
                true,
                "responded",
            );
        }
        Ok(RagResult::NoResponse {
            gate_reason,
            top_similarity,
            chunks_retrieved,
            gate_answerable,
        }) => {
            // Summoned but unable to answer → stay silent.
            // The owner-ping warning still applies.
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
                &state.db,
                author_id,
                channel_id,
                message_id,
                guild_id,
                &content,
                mentioned,
                owner_pinged,
                top_similarity,
                chunks_retrieved,
                gate_answerable,
                None,
                None,
                owner_pinged,
                &gate_reason,
            );
        }
        Err(e) => {
            // Unable to answer → silence, just log.
            error!("RAG pipeline error: {e}");
            db::insert_rag_log(
                &state.db,
                author_id,
                channel_id,
                message_id,
                guild_id,
                &content,
                mentioned,
                owner_pinged,
                None,
                None,
                None,
                None,
                Some(&e.to_string()),
                false,
                "error",
            );
        }
    }

    Ok(())
}

async fn timeout_user(ctx: &Context, state: &AppState, author_id: u64, guild_id: Option<u64>) {
    if let Some(gid) = guild_id {
        info!("Owner ping + question detected — timing out user {author_id}");
        let timeout_until =
            chrono::Utc::now() + chrono::Duration::seconds(state.owner_ping_timeout_secs as i64);

        let builder = serenity::builder::EditMember::new()
            .disable_communication_until(timeout_until.to_rfc3339());

        let guild = serenity::model::id::GuildId::new(gid);
        let user = serenity::model::id::UserId::new(author_id);

        if let Err(e) = guild.edit_member(&ctx.http, user, builder).await {
            warn!("Failed to timeout user {author_id}: {e}");
        }
    }
}
