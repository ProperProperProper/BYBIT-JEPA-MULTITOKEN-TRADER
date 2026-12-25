# BYBIT-JEPA-MULTITOKEN-TRADER

Unified single-process Rust trading workbench (`bybit-btc-trader`, v0.1.1) for
multi-token perpetuals paper trading, deterministic Bybit-exact backtesting,
pure-Rust **Deep Neural JEPA** regime/anomaly modeling, and 6-symbol screening.

> **Live Trading Safety:** Live exchange order execution is strictly **DISARMED**
> and disabled everywhere by default. Neither the CLI, the Unified Hub Portal,
> nor the MCP control plane accepts exchange credentials or submits live orders.

---

## Supported Symbols & Trading Parameters

- **6 Supported Symbols:** `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `SUIUSDT`,
  `LINKUSDT`, `BNBUSDT`
- **Starting Balance:** `$300.00` USDT per symbol (isolated)
- **Leverage & Margin Model:** `11.0x` Bybit-exact isolated leverage
  - `BYBIT_TIER1_MMR = 0.005`
  - `Order Cost = IM + OpenFee + EstCloseFee`
  - Intra-bar wick liquidation checks
- **Evaluation Window:** Strictly **5 days** (`240` scored 30m candles) plus
  `<=72h` warmup (`144` 30m candles) = **`384` required 30m candles**
- **Position Limit:** 1 open position per symbol at a time
- **Data Integrity:** Zero fake or synthetic runtime data; live feeds and cached
  real Bybit 30m bars only

---

## Workspace Layout

- `app/` — unified Rust workspace (`edition = "2024"`, v0.1.1) building the
  single-process `bybit-btc-trader` binary
  - `app/crates/core/` — shared types, risk/execution primitives, and math
  - `app/crates/data/` — Bybit market data & SQLite/cache persistence
  - `app/crates/proto/` — protocol/message definitions
  - `app/crates/strategy/` — unified engines (`src/engines/`), CLI, and web hub
- `mcp-server/` — stdio MCP control plane (`mcp-server/server.py`, 9 allowlisted tools)
- `packaging/` — Linux `x86_64` desktop entry, systemd user service, RPM spec,
  and release tarball bundler
- `IMPLEMENTATION_PLAN.md` & `agent-notes/` — architecture plans and audit notes

---

## Unified Single Hub Portal (`http://127.0.0.1:8787`)

Running `bybit-btc-trader` with no subcommand starts the **Unified Single Hub
Portal** on `http://127.0.0.1:8787` inside a single shared Tokio runtime:

- **Portal Tabs:**
  - **Paper Trader** — hosts 6 isolated Paper Trader instances on ports
    `8790..=8795` with 5-second dashboard auto-refresh and live Bybit
    `tickers.<SYM>` WebSocket feeds
  - **Backtester & JEPA AI** — hosts 6 isolated Backtester instances on ports
    `8800..=8805`, serialized via `BACKTEST_RUN_GATE` to keep peak RAM low, with
    automatic Deep Neural JEPA retraining on every backtest cycle
  - **6-Symbol Screener** — ranks and compares all 6 symbols on real 30m data
  - **Live Mode [DISARMED]** — read-only safety status; live execution is
    hard-disabled

---

## Unified Engines (`app/crates/strategy/src/engines/`)

- `execution.rs` — Bybit-exact isolated margin, fee, order cost
  (`IM + OpenFee + EstCloseFee`), and intra-bar wick liquidation engine
- `risk.rs` — hard trend gates, **Weak Candle Guard** (`>=0.15%` range,
  `>=40%` body, directional), **Volume Guard** (`>=0.80x` average volume),
  **JEPA Anomaly Guard**, `95%` max capital allocation, and `20%` drawdown
  kill-switch
- `jepa.rs` — pure-Rust **Deep Neural JEPA** with 11 causal features, 2-layer
  Residual MLP + LayerNorm + GELU Context Encoder, EMA Target Encoder
  (`tau = 0.996`), 2-layer Latent Predictor, analytical backprop + AdamW +
  VICReg, chronological 80/20 split, per-symbol `neural_jepa_capability.json`,
  and automatic retraining every backtest cycle
- `replay.rs` — deterministic 30m bar replay (`144` warmup + `240` scored =
  `384` candles)
- `screener.rs` — 6-symbol opportunity and regime screener
- `portal.rs` — Unified Single Hub Portal HTTP server (`127.0.0.1:8787`) and
  embedded instance orchestration

---

## Build & CLI Usage

Build the native Linux release binary (`x86_64-unknown-linux-gnu` with
`-C target-cpu=native`, thin LTO, stripped):

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --manifest-path app/Cargo.toml --release --bin bybit-btc-trader
```

### Subcommands

- `bybit-btc-trader` *(default)* — launch the Unified Single Hub Portal on
  `http://127.0.0.1:8787` (6 Paper Traders on `8790..=8795`, 6 Backtesters on
  `8800..=8805`)
- `bybit-btc-trader train-jepa [--symbol ALL|BTCUSDT|ETHUSDT|SOLUSDT|SUIUSDT|LINKUSDT|BNBUSDT] [--epochs 30]`
  — train the pure-Rust Deep Neural JEPA model on cached 30m bars and persist
  `neural_jepa_capability.json` per symbol
- `bybit-btc-trader jepa` — run JEPA representation/evaluation workflows
- `bybit-btc-trader screen` — run the 6-symbol screener
- `bybit-btc-trader paper` — run simulated paper trading
- `bybit-btc-trader backtest` — run deterministic multi-token backtesting
- `bybit-btc-trader live` — **strictly DISARMED / disabled**; refuses to place
  live exchange orders

---

## Linux Optimization & Packaging

- **Target:** native `x86_64-unknown-linux-gnu` (`-C target-cpu=native`)
- **Memory Discipline:** single shared Tokio runtime, `MALLOC_ARENA_MAX=2`,
  periodic `malloc_trim(0)`, and `BACKTEST_RUN_GATE` serialization across the 6
  backtester instances
- **Packaging (`packaging/`):**
  - `./packaging/package-release.sh` — builds and bundles the release tarball
    (`dist/bybit-btc-trader-0.1.1-x86_64-linux.tar.gz`) and `.sha256` checksum
  - `packaging/bybit-btc-trader.service` — systemd user service unit
  - `packaging/bybit-btc-trader.spec` — RPM spec for `bybit-btc-trader` v0.1.1
  - `packaging/bybit-btc-trader.desktop` — freedesktop desktop launcher

---

## MCP Control Plane

Start the safe stdio MCP server (9 allowlisted tools, `live_enabled: False`):

```bash
python3 /home/local/Projects/BYBIT-JEPA-MULTITOKEN-TRADER/mcp-server/server.py
```

See [mcp-server/README.md](mcp-server/README.md) for the full tool list and
[app/README.md](app/README.md) for Rust workspace architecture details.
