#!/usr/bin/env bash
set -euo pipefail

case ${1:-all} in
    lint|test|all) ;;
    *) echo "usage: $0 [lint|test]" >&2; exit 2 ;;
esac

if [[ ${1:-all} != test ]]; then
    cargo fmt --all -- --check
    cargo clippy --workspace -- -D warnings
fi
if [[ ${1:-all} != lint ]]; then
    cargo test --workspace --tests
fi
