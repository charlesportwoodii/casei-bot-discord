FROM rust:1.93.1-alpine AS builder

RUN apk add --no-cache musl-dev pkgconfig openssl-dev openssl-libs-static perl make

WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src/ src/

ENV RUSTFLAGS="-C target-feature=+crt-static"
RUN cargo build --release --target x86_64-unknown-linux-musl

FROM alpine:3.21

RUN apk add --no-cache ca-certificates git

COPY --from=builder /app/target/x86_64-unknown-linux-musl/release/casei /usr/local/bin/casei

WORKDIR /app

ENTRYPOINT ["casei"]
