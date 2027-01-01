FROM rust:1.85-bookworm AS builder
WORKDIR /src

COPY Cargo.toml Cargo.lock ./
COPY crates/muninn-core crates/muninn-core
COPY crates/muninn crates/muninn
COPY crates/huginn crates/huginn
COPY crates/muninn-mock crates/muninn-mock

RUN cargo build --release -p muninn

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /src/target/release/muninn /usr/local/bin/muninn

EXPOSE 9000
ENTRYPOINT ["muninn"]
CMD ["--config", "/etc/muninn/muninn.toml"]
