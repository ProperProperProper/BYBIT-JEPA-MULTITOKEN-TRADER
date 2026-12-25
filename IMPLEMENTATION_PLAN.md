# BYBIT-JEPA-MULTITOKEN-TRADER Unified Implementation Plan

## Goal

Deliver a single-process, unified Rust application (`bybit-btc-trader` binary in
the `BYBIT-JEPA-MULTITOKEN-TRADER` workspace) supporting multi-token
backtesting, paper trading, and pure-Rust Deep Neural JEPA workflows across 6
Bybit perpetual symbols (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `SUIUSDT`,
`LINKUSDT`, `BNBUSDT`), supervised by a safe stdio MCP control plane. Live
exchange order execution remains strictly disabled and safety-gated by default
(`live_enabled: False`).

## Architecture Overview (Completed)

- **Single-process unified runtime**:
  - `:8787` — Unified Multi-Token Control Hub
  - `:8790..=8795` — Per-symbol Paper Trader dashboards (`BTCUSDT` through `BNBUSDT`)
  - `:8800..=8805` — Per-symbol Backtester dashboards (`BTCUSDT` through `BNBUSDT`)
- **5 Unified Strategy Engines**: shared across both backtesting and paper
  trading with Bybit-exact 11x isolated margin & liquidation math and tightened
  Weak Candle + Volume + JEPA Anomaly entry guards.
- **Pure-Rust Deep Neural JEPA (`DeepNeuralJepa-PureRust-v1`)**: 11 causal
  features, backpropagation with AdamW + EMA target encoder + VICReg
  regularization, and automatic retraining with persisted
  `neural_jepa_capability.json`.
- **Linux Memory & Concurrency Optimizations**: `BACKTEST_RUN_GATE`
  serialization, shared Tokio runtime, `MALLOC_ARENA_MAX=2`, and glibc
  `malloc_trim(0)` after heavy workloads.
- **Safe Stdio MCP Control Plane**: 9 allowlisted, typed tools with
  `live_enabled: False`, zero shell execution, and zero credential exposure.

## Phases & Milestones

### Phase 0 — Inventory and safety — [COMPLETED]

- [x] Audited legacy backtester and paper-trader workspaces and reconciled shared
      core/data/proto/strategy crates.
- [x] Established live-trading safety requirements: dry-run/disabled default,
      credential isolation, position limits, kill switch, audit log, and
      explicit confirmation gates.

### Phase 1 — Unified Rust workspace & multi-token runtime — [COMPLETED]

- [x] Consolidated into one Cargo workspace under `app/` building the unified
      binary.
- [x] Implemented single-process multi-token architecture (`:8787` Hub,
      `:8790..=8795` Paper Traders, `:8800..=8805` Backtesters) for all 6
      symbols (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `SUIUSDT`, `LINKUSDT`,
      `BNBUSDT`).
- [x] Unified the 5 strategy engines with Bybit-exact 11x isolated margin and
      liquidation math.
- [x] Implemented pure-Rust Deep Neural JEPA (`DeepNeuralJepa-PureRust-v1`: 11
      causal features, backprop + AdamW + EMA + VICReg, auto-retraining).
- [x] Added tightened Weak Candle + Volume + JEPA Anomaly guards.
- [x] Kept `live` mode strictly gated and disabled by default.

### Phase 2 — MCP control server — [COMPLETED]

- [x] Implemented Python stdio MCP server under `mcp-server/server.py`.
- [x] Exposed 9 typed, allowlisted tools (`project_status`,
      `start_paper_session`, `start_backtest`, `process_status`, `read_logs`,
      `stop_process`, `screen_symbols`, `train_deep_jepa`,
      `live_trading_status`).
- [x] Enforced `live_enabled: False` with no arbitrary shell tool and no
      credential/environment variable exposure.

### Phase 3 — Agent workflow & documentation — [COMPLETED]

- [x] Conducted architecture, backtester, paper-trader, and MCP control-plane
      reviews recorded in `agent-notes/`.
- [x] Enforced compile/test verification gates after integration slices.

### Phase 4 — Verification & Linux memory optimization — [COMPLETED]

- [x] Verified workspace builds cleanly with `cargo check` and
      `cargo build --release`.
- [x] Applied Linux memory optimizations (`BACKTEST_RUN_GATE`, shared Tokio
      runtime, `MALLOC_ARENA_MAX=2`, `malloc_trim(0)`).
- [x] Verified deterministic fixed-input backtesting, paper trading sessions,
      and live-mode refusal without safety gates.

### Phase 5 — Linux operations & packaging — [COMPLETED]

- [x] Added Linux desktop entry, `systemd` user unit
      (`packaging/bybit-btc-trader.service`), RPM spec, and release tarball
      bundler (`packaging/package-release.sh`).
- [x] Added `run-trader.sh` dispatcher and structured operational logging.
- [ ] **Future / Gated**: Unattended live trading remains permanently disabled
      until an independent safety review, authenticated control plane,
      reconciliation, and testnet verification are completed.
