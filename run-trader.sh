#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BIN="$ROOT/app/target/release/bybit-btc-trader"

if [[ ! -x "$BIN" ]]; then
  echo "Building unified BYBIT-JEPA-MULTITOKEN-TRADER (bybit-btc-trader) release binary..." >&2
  cargo build --manifest-path "$ROOT/app/Cargo.toml" --release --bin bybit-btc-trader
fi

exec "$BIN" "$@"
