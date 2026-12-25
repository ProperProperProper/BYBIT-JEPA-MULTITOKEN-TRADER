# MCP Control-Plane Review — BYBIT-JEPA-MULTITOKEN-TRADER

## Status: Implemented & Verified

The control plane is implemented as a Python stdio MCP gateway
(`mcp-server/server.py`) supervising the unified Rust binary under `app/`. All
trading, margin, backtest, and Deep Neural JEPA computation remains in Rust.

## Security & Safety Guarantees

- **Live Trading Disabled (`live_enabled: False`)**: There is no `submit_order`
  tool, no exchange credential handling, and no live-order capability.
- **No Shell Execution**: Child processes invoke only the fixed unified binary
  with strictly typed, schema-validated arguments.
- **Workspace Isolation & State Persistence**: All file paths are validated to
  remain inside the workspace; job metadata and bounded logs (max 200 lines /
  64 KiB) are persisted under `.mcp-state/`.

## Implemented MCP Tools (9 Total)

1. `project_status` — Show safe project, binary, and managed process state.
2. `start_paper_session` — Launch a paper-trading session (default port `8790`,
   never enables live orders).
3. `start_backtest` — Launch a deterministic fixed-input backtest job with
   validated input/params/output paths and capital/slippage/commission settings.
4. `process_status` — Inspect the status of a managed job by `job_id`.
5. `read_logs` — Read a bounded tail (up to 200 lines) of a managed job's log.
6. `stop_process` — Gracefully stop a managed paper or backtest job.
7. `screen_symbols` — Run the 6-symbol screener (`BTCUSDT`, `ETHUSDT`,
   `SOLUSDT`, `SUIUSDT`, `LINKUSDT`, `BNBUSDT`).
8. `train_deep_jepa` — Train pure-Rust Deep Neural JEPA
   (`DeepNeuralJepa-PureRust-v1`: 11 causal features, backprop + AdamW + EMA +
   VICReg) on cached 30m bars and persist `neural_jepa_capability.json`.
9. `live_trading_status` — Explicitly report that live trading is disabled
   (`live_enabled: False`).
