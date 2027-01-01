use anyhow::Result;
use clap::Parser;
use tokio::net::TcpListener;
use tracing::info;
use tracing_subscriber::EnvFilter;

use muninn::cli::{Cli, resolve};
use muninn::server;

#[tokio::main]
async fn main() -> Result<()> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let cfg = resolve(Cli::parse())?;
    let listener = TcpListener::bind(&cfg.listen).await?;
    let local = listener.local_addr()?;
    info!(addr = %local, policy = %cfg.policy, workers = cfg.workers.len(), "muninn listening");

    server::run(&cfg, listener, async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await?;
    Ok(())
}
