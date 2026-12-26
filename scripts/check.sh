#!/usr/bin/env bash
set -euo pipefail

case ${1:-all} in
    lint|test|all) ;;
    *) echo "usage: $0 [lint|test]" >&2; exit 2 ;;
esac

if [[ ${1:-all} != test ]]; then
    cargo fmt --all -- --check
    cargo clippy --workspace -- -D warnings
    if command -v uv >/dev/null 2>&1; then
        uv run --frozen ruff check src tests
        uv run --frozen ruff format --check src tests
        (cd ui && uv run --frozen ruff check . && uv run --frozen ruff format --check .)
    fi
fi
if [[ ${1:-all} != lint ]]; then
    cargo test --workspace --tests
    if command -v uv >/dev/null 2>&1; then
        uv run --frozen pytest
        (cd ui && uv run --frozen pytest)
    fi
fi
