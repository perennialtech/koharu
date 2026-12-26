FROM scratch AS cargo-cache

# Build only the Rust PyO3 extension (`koharu._render`) without touching `src/`,
# so Python-only edits never invalidate or recompile Rust.
FROM rust:1.99-bookworm AS builder

WORKDIR /src
COPY Cargo.toml Cargo.lock README.md ./
COPY crates ./crates

ENV CARGO_PROFILE_RELEASE_DEBUG=0 \
    CARGO_PROFILE_RELEASE_STRIP=symbols \
    CARGO_HOME=/cache/cargo \
    CARGO_TARGET_DIR=/cache/target \
    PYO3_NO_PYTHON=1
ARG EXPORT_CARGO_CACHE=false
RUN --mount=type=bind,from=cargo-cache,target=/cache,rw \
    cargo build --locked --release -p koharu-render --features python \
    && install -Dm755 /cache/target/release/lib_render.so /out/_render.abi3.so \
    && if [ "$EXPORT_CARGO_CACHE" = true ]; then cp -a /cache /build-cache; fi

FROM scratch AS cache-export
COPY --from=builder /build-cache/ /

FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /usr/local/bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libfontconfig1 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --home-dir /home/koharu --create-home koharu \
    && mkdir -p /var/cache/koharu /app \
    && chown koharu:koharu /var/cache/koharu

WORKDIR /app
COPY pyproject.toml uv.lock ./

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    XDG_CACHE_HOME=/var/cache \
    HF_XET_CACHE=/var/cache/koharu/xet \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN uv sync --frozen --no-dev --extra cuda --no-install-project \
    && printf '#!/bin/sh\nexec /opt/venv/bin/python -m koharu.server.cli "$@"\n' > /usr/local/bin/koharu-server \
    && chmod 755 /usr/local/bin/koharu-server \
    && rm -rf /root/.cache/uv

COPY src ./src
COPY --from=builder /out/_render.abi3.so /app/src/koharu/_render.abi3.so

USER koharu
VOLUME ["/var/cache/koharu"]
EXPOSE 8080
ENTRYPOINT ["koharu-server"]
