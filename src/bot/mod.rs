mod handler;
mod worker;

use crate::config;
use serenity::prelude::*;
use std::sync::Arc;
use tracing::{error, info};

pub async fn run() {
    let state = config::build_state().await;

    // Run startup ingestion. Sync first so a fresh container clones before its
    // first parse instead of logging zero chunks.
    info!("Running startup wiki ingestion...");
    if let Err(e) = crate::rag::sync::sync_wiki_repo(
        &state.wiki_repo_url,
        &state.wiki_repo_branch,
        &state.wiki_path,
    )
    .await
    {
        error!("Startup wiki sync failed (continuing with existing data): {e}");
    }
    if let Err(e) = crate::rag::ingest::ingest_wiki(
        &state.wiki_content_path(),
        &state.wiki_base_url,
        &state.http,
        &state.do_base_url,
        &state.do_api_key,
        &state.embedding_model,
        state.wiki_chunk_min_chars,
        state.wiki_chunk_max_chars,
        &state.db,
    )
    .await
    {
        error!("Startup ingestion failed (continuing with existing data): {e}");
    }

    // Ensure Redis consumer group
    let mut redis_conn = state.redis.clone();
    worker::ensure_consumer_group(&mut redis_conn).await;

    // Spawn periodic ingestion
    let ingest_state = Arc::clone(&state);
    tokio::spawn(async move {
        periodic_ingest(ingest_state).await;
    });

    let token = std::env::var("DISCORD_BOT_TOKEN").expect("DISCORD_BOT_TOKEN not set");
    let intents = GatewayIntents::GUILDS
        | GatewayIntents::GUILD_MESSAGES
        | GatewayIntents::GUILD_MESSAGE_REACTIONS
        | GatewayIntents::MESSAGE_CONTENT;

    let mut client = Client::builder(&token, intents)
        .event_handler(handler::Handler)
        .await
        .expect("Failed to create Discord client");

    {
        let mut data = client.data.write().await;
        data.insert::<config::AppStateKey>(state);
    }

    info!("Starting bot...");
    if let Err(e) = client.start().await {
        error!("Bot crashed: {e}");
    }
}

async fn periodic_ingest(state: Arc<config::AppState>) {
    if state.ingest_interval_secs == 0 {
        info!("Periodic ingestion disabled (interval = 0)");
        return;
    }

    let mut interval =
        tokio::time::interval(std::time::Duration::from_secs(state.ingest_interval_secs));
    // Skip the first tick (startup ingestion already ran)
    interval.tick().await;

    loop {
        interval.tick().await;
        info!("Periodic wiki ingestion check...");

        // Sync failure degrades to a stale wiki, never an empty one.
        if let Err(e) = crate::rag::sync::sync_wiki_repo(
            &state.wiki_repo_url,
            &state.wiki_repo_branch,
            &state.wiki_path,
        )
        .await
        {
            error!("Wiki sync failed (continuing with existing data): {e}");
        }

        if let Err(e) = crate::rag::ingest::ingest_wiki(
            &state.wiki_content_path(),
            &state.wiki_base_url,
            &state.http,
            &state.do_base_url,
            &state.do_api_key,
            &state.embedding_model,
            state.wiki_chunk_min_chars,
            state.wiki_chunk_max_chars,
            &state.db,
        )
        .await
        {
            error!("Periodic ingestion failed: {e}");
        }
    }
}
