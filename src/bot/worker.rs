use crate::config::{AppState, AppStateKey};
use crate::db;
use crate::rag::query::{self, RagResult};
use redis::streams::{StreamReadOptions, StreamReadReply};
use redis::AsyncCommands;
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

    // Strip Discord mention tags for cleaner input
    let clean_content = {
        let re = regex_lite::Regex::new(r"<[@#][!&]?\d+>").unwrap();
        let stripped = re.replace_all(&content, "");
        let re2 = regex_lite::Regex::new(r"@\S+").unwrap();
        re2.replace_all(&stripped, "").trim().to_string()
    };

    // ── Owner ping: ALWAYS timeout + send message, regardless of RAG ──
    if owner_pinged {
        info!("Owner pinged by user {author_id} — timing out and sending warning");
        timeout_user(ctx, state, author_id, guild_id).await;
    }

    info!("RAG query: \"{}\"", &clean_content[..clean_content.len().min(80)]);

    // Run the RAG pipeline
    let rag_result = query::answer_question(state, &clean_content, mentioned).await;

    match rag_result {
        Ok(RagResult::Answer {
            message,
            confidence,
            sources,
            raw_response,
            top_similarity,
            chunks_retrieved,
        }) => {
            // Build reply
            let mut reply = message.clone();
            if !sources.is_empty() {
                reply.push_str(&format!("\n\n{sources}"));
            }
            if owner_pinged {
                reply.push_str(&format!("\n\n{}", state.owner_ping_message));
            }

            // Send reply
            chan.send_message(
                &ctx.http,
                serenity::builder::CreateMessage::new()
                    .content(&reply)
                    .reference_message((chan, msg_id)),
            )
            .await?;
            state.set_cooldown(author_id);

            // React if not already reacted via mention
            if !mentioned {
                if let Some(emoji) = state.reaction_type() {
                    if let Err(e) = ctx.http.create_reaction(chan, msg_id, &emoji).await {
                        warn!("Failed to add reaction: {e}");
                    }
                }
            }

            // Log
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
                Some(confidence),
                Some(true),
                Some(&message),
                Some(&raw_response),
                true,
                "responded",
            );
        }
        Ok(RagResult::NoResponse {
            gate_reason,
            top_similarity,
            chunks_retrieved,
            llm_confidence,
            llm_response_intent,
            llm_message,
            llm_raw_response,
        }) => {
            // If owner was pinged but RAG had no answer, still send the ping warning
            if owner_pinged {
                chan.send_message(
                    &ctx.http,
                    serenity::builder::CreateMessage::new()
                        .content(&state.owner_ping_message)
                        .reference_message((chan, msg_id)),
                )
                .await?;
            } else if mentioned {
                // Bot was @mentioned but no relevant answer
                chan.send_message(
                    &ctx.http,
                    serenity::builder::CreateMessage::new()
                        .content("I'm not sure about that one! Maybe someone else can help, or try rephrasing your question.")
                        .reference_message((chan, msg_id)),
                )
                .await?;
            }

            // Log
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
                llm_confidence,
                llm_response_intent,
                llm_message.as_deref(),
                llm_raw_response.as_deref(),
                mentioned, // responded = true only if mentioned (sent fallback)
                &gate_reason,
            );
        }
        Err(e) => {
            error!("RAG pipeline error: {e}");
            if mentioned {
                chan.send_message(
                    &ctx.http,
                    serenity::builder::CreateMessage::new()
                        .content(
                            "Hmm, I'm having trouble thinking right now. Try again in a moment!",
                        )
                        .reference_message((chan, msg_id)),
                )
                .await?;
            }

            // Log the error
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
                None,
                Some(&e.to_string()),
                mentioned,
                "error",
            );
        }
    }

    Ok(())
}

async fn timeout_user(ctx: &Context, state: &AppState, author_id: u64, guild_id: Option<u64>) {
    if let Some(gid) = guild_id {
        info!("Owner ping + question detected — timing out user {author_id}");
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
