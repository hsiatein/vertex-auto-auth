FROM rust:1.86-bookworm AS builder

WORKDIR /app

COPY Cargo.toml Cargo.lock ./
COPY src ./src

RUN cargo build --release

FROM gcr.io/google.com/cloudsdktool/google-cloud-cli:slim

WORKDIR /app

COPY --from=builder /app/target/release/vertex-auto-auth /usr/local/bin/vertex-auto-auth

EXPOSE 7865

CMD ["vertex-auto-auth"]
