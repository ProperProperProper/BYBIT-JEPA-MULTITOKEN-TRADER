# Backtester Review — BYBIT-JEPA-MULTITOKEN-TRADER

## Status: Unified & Verified

The multi-token backtester is integrated into the single-process unified Rust
application, serving per-symbol dashboards on ports **`:8800..=8805`**
(`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `SUIUSDT`, `LINKUSDT`, `BNBUSDT`) alongside
the `:8787` Control Hub.

## Deterministic Replay & Strategy Parity

- **Reusable deterministic entry point**: `tr-strategy::canonical::replay`
  provides fixed-input reproducibility, recording candle fingerprints, strategy
  parameters, event hashes, final-state hashes, and report paths.
- **5 Unified Engines**: Backtesting executes the exact same 5 unified strategy
  engines used in paper trading.
- **Bybit-Exact 11x Isolated Margin & Liquidation Math**: Position sizing,
  initial/maintenance margin, fees, slippage, and liquidation prices match
  Bybit 11x isolated perpetual semantics.
- **Tightened Entry Guards**: Weak Candle + Volume + JEPA Anomaly guards are
  evaluated causally on every bar.

## Pure-Rust Deep Neural JEPA Integration

- Runs **`DeepNeuralJepa-PureRust-v1`** using 11 causal features trained via
  backpropagation, AdamW, EMA target updates, and VICReg regularization.
- Supports automatic retraining and persists model capability metrics to
  `neural_jepa_capability.json`.

## Linux Memory & Concurrency Safeguards

- Heavy backtest runs are serialized behind `BACKTEST_RUN_GATE` on the shared
  Tokio runtime to prevent memory spikes across 6 symbols.
- Linux allocator tuning (`MALLOC_ARENA_MAX=2` and glibc `malloc_trim(0)`)
  reclaims transient heap allocations immediately after backtest completion.

## Verification

- Existing backtester unit tests, parity regressions, and fixed-input CLI/MCP
  backtest jobs (`start_backtest`) remain the baseline verification suite.
