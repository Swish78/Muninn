use std::net::SocketAddr;

use anyhow::Result;
use clap::Parser;
use muninn_mock::{MockConfig, run};
use tokio::net::TcpListener;

#[derive(Debug, Parser)]
#[command(
    name = "muninn-mock",
    about = "Simulated vLLM worker for local Muninn testing"
)]
struct Cli {
    /// Worker name returned in `x-mock-worker`.
    #[arg(long, default_value = "mock-0")]
    name: String,

    /// Address to bind.
    #[arg(long, default_value = "127.0.0.1:8001")]
    listen: SocketAddr,

    /// Prefix cache chunk size in bytes.
    #[arg(long, default_value_t = 64)]
    chunk_bytes: usize,

    /// Prefix cache capacity in chunk nodes.
    #[arg(long, default_value_t = 4096)]
    cache_capacity: usize,

    /// Maximum concurrently executing requests.
    #[arg(long, default_value_t = 4)]
    max_running: usize,

    /// Delay per uncached chunk in milliseconds.
    #[arg(long, default_value_t = 2)]
    prefill_ms_per_chunk: u64,

    /// Number of tokens emitted per response.
    #[arg(long, default_value_t = 4)]
    decode_tokens: usize,

    /// Delay per emitted token in milliseconds.
    #[arg(long, default_value_t = 2)]
    decode_ms_per_token: u64,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = MockConfig {
        name: cli.name,
        chunk_bytes: cli.chunk_bytes,
        cache_capacity: cli.cache_capacity,
        max_running: cli.max_running,
        prefill_ms_per_chunk: cli.prefill_ms_per_chunk,
        decode_tokens: cli.decode_tokens,
        decode_ms_per_token: cli.decode_ms_per_token,
        start_healthy: true,
    };
    let listener = TcpListener::bind(cli.listen).await?;
    println!("muninn-mock `{}` listening on {}", cfg.name, cli.listen);
    run(cfg, listener, async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await?;
    Ok(())
}
