# `app/` — Unified Rust Workspace (`bybit-btc-trader`, v0.1.1)

This Cargo workspace (`edition = "2024"`, resolver `2`) builds the unified
single-process Rust binary `bybit-btc-trader` for `BYBIT-JEPA-MULTITOKEN-TRADER`.

> **Live Mode Safety:** Live exchange trading is strictly **DISARMED** and
> disabled across all crates, CLI subcommands, and web endpoints.

---

## Workspace Crates

- `crates/core` (`tr-core`) — shared domain models, Bybit-exact margin/fee math,
  and core types
- `crates/data` — Bybit market data ingestion, WebSocket ticker streams, and
  SQLite/cache storage (zero fake or synthetic runtime data)
- `crates/proto` (`tr-proto`) — shared protocol and serialization types
- `crates/strategy` — unified trading engines, Deep Neural JEPA, CLI, and
  Unified Single Hub Portal

---

## Unified Engines (`crates/strategy/src/engines/`)

All 6 supported symbols (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `SUIUSDT`,
`LINKUSDT`, `BNBUSDT`) run through the same unified engines:

- `execution.rs` — `$300.00` USDT starting balance per symbol, `11.0x`
  Bybit-exact isolated leverage (`BYBIT_TIER1_MMR = 0.005`,
  `Order Cost = IM + OpenFee + EstCloseFee`), intra-bar wick liquidation, and
  strictly 1 open position per symbol at a time
- `risk.rs` — hard trend gates, **Weak Candle Guard** (`>=0.15%` range,
  `>=40%` body, directional), **Volume Guard** (`>=0.80x` average volume),
  **JEPA Anomaly Guard**, `95%` max allocation, and `20%` drawdown kill-switch
- `jepa.rs` — pure-Rust **Deep Neural JEPA**:
  - 11 causal features
  - 2-layer Residual MLP + LayerNorm + GELU Context Encoder
  - EMA Target Encoder (`tau = 0.996`)
  - 2-layer Latent Predictor
  - Analytical backprop + AdamW + VICReg
  - Chronological 80/20 split, `neural_jepa_capability.json` persisted per
    symbol, and automatic retraining on every backtest cycle
- `replay.rs` — deterministic 30m replay enforcing strictly 5 days (`240` scored
  30m candles) + `<=72h` warmup (`144` 30m candles) = `384` required 30m candles
- `screener.rs` — 6-symbol screener
- `portal.rs` — Unified Single Hub Portal on `http://127.0.0.1:8787` (tabs:
  Paper Trader, Backtester & JEPA AI, 6-Symbol Screener, Live Mode [DISARMED]),
  hosting 6 isolated Paper Traders (`8790..=8795`, 5s dashboard auto-refresh,
  live Bybit `tickers.<SYM>` WebSockets) and 6 isolated Backtesters
  (`8800..=8805`, serialized via `BACKTEST_RUN_GATE` for low RAM)

---

## Building & Checking

Verify the workspace compiles cleanly:

```bash
cargo check --manifest-path app/Cargo.toml --workspace --all-targets
```

Build the optimized Linux `x86_64-unknown-linux-gnu` release binary:

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --manifest-path app/Cargo.toml --release --bin bybit-btc-trader
```

Runtime memory tuning uses a single shared Tokio runtime, `MALLOC_ARENA_MAX=2`,
and `malloc_trim(0)`.

---

## CLI Subcommands

- `bybit-btc-trader` *(default)* — Unified Single Hub Portal (`127.0.0.1:8787`)
- `bybit-btc-trader train-jepa [--symbol ALL|...] [--epochs 30]` — train Deep
  Neural JEPA and write `neural_jepa_capability.json`
- `bybit-btc-trader jepa` — JEPA evaluation/workflows
- `bybit-btc-trader screen` — 6-symbol screener
- `bybit-btc-trader paper` — simulated paper trading
- `bybit-btc-trader backtest` — deterministic backtesting
- `bybit-btc-trader live` — strictly disabled / DISARMED
