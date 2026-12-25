# Paper-Trader Review — BYBIT-JEPA-MULTITOKEN-TRADER

## Status: Unified & Operational (Live Strictly Disabled)

The paper-trading runtime is integrated into the single-process unified Rust
application, serving 6 per-symbol paper-trader dashboards on ports
**`:8790..=8795`** (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `SUIUSDT`, `LINKUSDT`,
`BNBUSDT`) coordinated through the `:8787` Control Hub.

## Runtime & Execution Architecture

- **Execution Gateway Boundary**: Runtime, paper execution, risk governor,
  health checks, self-audit, and runner modules operate behind a clean
  execution-gateway interface rather than leaking into strategy logic.
- **5 Unified Engines**: Paper sessions run the exact same 5 unified strategy
  engines as the backtester, consuming live public market data with simulated
  fills.
- **Bybit-Exact 11x Isolated Margin & Liquidation Math**: Simulated positions
  track isolated margin, leverage, fees, unrealized/realized PnL, and exact
  liquidation thresholds.
- **Tightened Entry Guards & JEPA**: Every candidate signal passes through the
  Weak Candle + Volume + JEPA Anomaly guards backed by
  `DeepNeuralJepa-PureRust-v1` (11 causal features, backprop + AdamW + EMA +
  VICReg, auto-retraining).

## Linux Operations & Memory Management

- Runs on the shared Tokio runtime with `MALLOC_ARENA_MAX=2` and
  `malloc_trim(0)` to keep long-running Linux RSS bounded.
- Packaged for Linux with a `systemd` user service
  (`packaging/bybit-btc-trader.service`), desktop entry, and RPM spec.

## Live-Trading Safety Gate

Live mode remains **strictly disabled by default (`live_enabled: False`)**.
`bybit-btc-trader live` intentionally refuses to start. Any future live path
requires an independent safety review, explicit arming,
symbol/notional/leverage/daily-loss limits, exchange reconciliation, a kill
switch, expiring approval, and a testnet-first release gate.
