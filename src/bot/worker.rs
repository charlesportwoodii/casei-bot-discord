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
    let ref_author = get_str("ref_author");
    let ref_content = get_str("ref_content");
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

    let clean_content = strip_mentions(&content);
    let ref_content_clean = strip_mentions(&ref_content);

    // A bare "@casei" reply carries no text of its own — the question is
    // the message being replied to.
    let question = if clean_content.is_empty() {
        ref_content_clean.clone()
    } else {
        clean_content
    };
    if question.is_empty() {
        return Ok(());
    }

    // Conversation context: the replied-to message plus, inside a thread,
    // the recent thread history — so Casei knows what she's replying to.
    let mut conversation = String::new();
    if !ref_content_clean.is_empty() {
        conversation.push_str(&format!(
            "Message being replied to — {ref_author}: {ref_content_clean}\n"
        ));
    }
    let thread_history = fetch_thread_context(ctx, chan, msg_id).await;
    if !thread_history.is_empty() {
        conversation.push_str(&format!("Recent thread conversation:\n{thread_history}"));
    }

    let query_preview: String = question.chars().take(80).collect();
    info!(
        "RAG query: \"{query_preview}\" (conversation context: {} chars)",
        conversation.chars().count()
    );

    match query::answer_question(state, &question, &conversation).await {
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

            send_answer(ctx, chan, msg_id, &reply, &question).await?;
            state.set_cooldown(author_id);

            // The moderation warning stays inline where the ping happened,
            // not buried inside the answer thread.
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

/// Strip Discord mention tags (and loose @handles) for cleaner LLM input.
fn strip_mentions(text: &str) -> String {
    let re = regex_lite::Regex::new(r"<[@#][!&]?\d+>").unwrap();
    let stripped = re.replace_all(text, "");
    let re2 = regex_lite::Regex::new(r"@\S+").unwrap();
    re2.replace_all(&stripped, "").trim().to_string()
}

/// If the channel is a thread, return recent messages before the summon
/// (oldest first, capped) so Casei knows what the thread is about.
/// Returns an empty string for regular channels or on any fetch failure.
async fn fetch_thread_context(
    ctx: &Context,
    chan: ChannelId,
    before: serenity::model::id::MessageId,
) -> String {
    let is_thread = match chan.to_channel(&ctx.http).await {
        Ok(serenity::model::channel::Channel::Guild(gc)) => gc.thread_metadata.is_some(),
        Ok(_) => false,
        Err(e) => {
            warn!("Failed to resolve channel {}: {e}", chan.get());
            false
        }
    };
    if !is_thread {
        return String::new();
    }

    let messages = match chan
        .messages(
            &ctx.http,
            serenity::builder::GetMessages::new()
                .before(before)
                .limit(10),
        )
        .await
    {
        Ok(m) => m,
        Err(e) => {
            warn!("Failed to fetch thread history: {e}");
            return String::new();
        }
    };

    // messages() returns newest first; keep the most recent lines within a
    // character budget, then restore chronological order.
    // Sent to both the answerability stage and generation, so this budget is
    // paid twice per summon. Enough to disambiguate a follow-up, no more.
    const MAX_CONTEXT_CHARS: usize = 1200;
    let mut total = 0usize;
    let mut kept: Vec<String> = Vec::new();
    for m in &messages {
        let text = strip_mentions(&m.content);
        if text.is_empty() {
            continue;
        }
        let line = format!("{}: {}", m.author.name, text);
        total += line.chars().count() + 1;
        if total > MAX_CONTEXT_CHARS {
            break;
        }
        kept.push(line);
    }
    kept.reverse();
    kept.join("\n")
}

/// Post the answer in a public thread hanging off the summoned message,
/// falling back to an inline reply when a thread can't be created (the
/// message already lives inside a thread, or the bot lacks thread perms).
async fn send_answer(
    ctx: &Context,
    chan: ChannelId,
    msg_id: serenity::model::id::MessageId,
    reply: &str,
    question: &str,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // Discord caps thread names at 100 chars.
    let mut name: String = question.chars().take(90).collect();
    if name.trim().is_empty() {
        name = "Casei answer".to_string();
    }

    let thread = chan
        .create_thread_from_message(
            &ctx.http,
            msg_id,
            serenity::builder::CreateThread::new(name)
                .auto_archive_duration(serenity::model::channel::AutoArchiveDuration::OneDay),
        )
        .await;

    match thread {
        Ok(thread) => {
            thread
                .id
                .send_message(
                    &ctx.http,
                    serenity::builder::CreateMessage::new().content(reply),
                )
                .await?;
        }
        Err(e) => {
            warn!("Thread creation failed, replying inline: {e}");
            chan.send_message(
                &ctx.http,
                serenity::builder::CreateMessage::new()
                    .content(reply)
                    .reference_message((chan, msg_id)),
            )
            .await?;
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
