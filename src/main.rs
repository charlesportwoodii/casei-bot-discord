mod bot;
mod config;
mod db;
mod inference;
mod rag;
mod wiki;

use clap::Parser;
use tracing::info;

#[derive(Parser)]
#[command(name = "casei", about = "Bedrock Voice Chat Discord support bot")]
enum Cli {
    /// Start the Discord bot
    Run,
    /// Ingest wiki content into the vector database
    Ingest {
        /// Path to wiki directory
        #[arg(long, default_value = "wiki")]
        wiki_path: String,
        /// Skip git pull
        #[arg(long)]
        no_pull: bool,
    },
}

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "casei=info".into()),
        )
        .init();

    let cli = Cli::parse();
    match cli {
        Cli::Run => bot::run().await,
        Cli::Ingest { wiki_path, no_pull } => {
            info!("Running wiki ingestion from '{wiki_path}'");
            if let Err(e) = rag::ingest::run_ingest(&wiki_path, no_pull).await {
                tracing::error!("Ingestion failed: {e}");
                std::process::exit(1);
            }
            info!("Ingestion complete");
        }
    }
}
