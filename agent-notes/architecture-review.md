# Agent Architecture Review — BYBIT-JEPA-MULTITOKEN-TRADER

## Status: Completed Unified Architecture

The legacy separate workspaces have been consolidated into a single-process,
unified Rust application under `app/` supporting 6 Bybit perpetual symbols:
`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `SUIUSDT`, `LINKUSDT`, and `BNBUSDT`.

## Integration Boundary

```text
market data -> 5 unified engines + DeepNeuralJepa-PureRust-v1 -> Weak Candle / Volume / JEPA Anomaly guards -> 11x isolated margin & risk policy -> execution gateway -> ledger/audit
```

## Single-Process Port Topology

- **`:8787`** — Unified Multi-Token Control Hub
- **`:8790..=8795`** — Paper Trader dashboards (one per symbol: `BTCUSDT`,
  `ETHUSDT`, `SOLUSDT`, `SUIUSDT`, `LINKUSDT`, `BNBUSDT`)
- **`:8800..=8805`** — Backtester dashboards (one per symbol: `BTCUSDT`,
  `ETHUSDT`, `SOLUSDT`, `SUIUSDT`, `LINKUSDT`, `BNBUSDT`)

## Core Technical Components

1. **5 Unified Strategy Engines**: Shared across backtesting and paper trading
   with Bybit-exact 11x isolated margin and liquidation math.
2. **Pure-Rust Deep Neural JEPA (`DeepNeuralJepa-PureRust-v1`)**:
   - 11 causal features
   - Full backpropagation with AdamW optimizer, EMA target encoder, and VICReg
     regularization
   - Automatic retraining with persisted `neural_jepa_capability.json`
3. **Entry & Risk Guards**: Tightened Weak Candle + Volume + JEPA Anomaly
   guards prevent low-conviction or out-of-distribution entries.
4. **Linux Memory & Runtime Optimizations**:
   - `BACKTEST_RUN_GATE` to serialize heavy backtest runs
   - Shared Tokio runtime across hub, paper traders, and backtesters
   - `MALLOC_ARENA_MAX=2` and `malloc_trim(0)` to bound RSS on Linux
   - Native Linux `systemd` user unit and desktop/RPM packaging under
     `packaging/`

## Explicit Execution Modes

- **`backtest`**: Fixed-input deterministic replay, no credentials, no network
  writes.
- **`paper`**: Public Bybit market data and simulated fills with 11x isolated
  margin accounting.
- **`jepa`**: Pure-Rust Deep Neural JEPA training and capability evaluation.
- **`live`**: Strictly disabled and safety-gated (`live_enabled: False`);
  refuses to start without an independent safety review and explicit arming
  controls.

## MCP Control Plane

The Python stdio MCP server (`mcp-server/server.py`) acts strictly as a typed
control plane exposing 9 allowlisted tools. It never computes strategies,
exposes credentials, or permits arbitrary shell execution.
