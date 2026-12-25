# BYBIT-JEPA-MULTITOKEN-TRADER MCP Server

Safe stdio MCP control plane (`mcp-server/server.py`) for
`BYBIT-JEPA-MULTITOKEN-TRADER`. It exposes only 9 allowlisted, typed operations
backed by the unified `bybit-btc-trader` binary
(`app/target/{release,debug}/bybit-btc-trader`).

> **Live Mode Safety:** `live_enabled` is strictly `False`. The server has no
> shell/exec tool, accepts no exchange credentials or arbitrary environment
> variables, and never submits live exchange orders.

---

## Running the Server

```bash
python3 /home/local/Projects/BYBIT-JEPA-MULTITOKEN-TRADER/mcp-server/server.py
```

Managed jobs are tracked by opaque `job_id` values with bounded logs (`64 KiB`
cap, up to `200` tail lines) stored under
`/home/local/Projects/BYBIT-JEPA-MULTITOKEN-TRADER/.mcp-state/jobs`.

---

## Tools (9)

1. **`project_status`**
   - Arguments: none (`{}`)
   - Reports safe workspace, binary, and managed process state (including
     `live_enabled: False`).
2. **`start_paper_session`**
   - Arguments: `config_root` (default `"config"`), `tick_secs` (`1..=3600`,
     default `60`), `port` (`1024..=65535`, default `8790`), `once` (boolean,
     default `false`)
   - Launches a simulated paper-trading session using the unified
     `bybit-btc-trader` binary; never enables live orders.
3. **`start_backtest`**
   - Arguments: `input` *(required)*, `params` *(required)*, `output`
     *(required)*, `capital` (default `1000`), `allocation` (`(0, 1]`, default
     `0.95`), `slippage_bps` (`>= 0`, default `2`), `commission` (`>= 0`,
     default `0.0006`)
   - Launches a deterministic fixed-input backtest job; all paths are validated
     to stay inside the workspace.
4. **`process_status`**
   - Arguments: `job_id` *(required)*
   - Inspects the status of a managed job.
5. **`read_logs`**
   - Arguments: `job_id` *(required)*, `max_lines` (`1..=200`, default `50`)
   - Reads the bounded tail of a managed job's log file.
6. **`stop_process`**
   - Arguments: `job_id` *(required)*
   - Stops a running managed paper or backtest job.
7. **`screen_symbols`**
   - Arguments: `capital` (`> 0`, default `300`)
   - Runs the 6-symbol screener (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `SUIUSDT`,
     `LINKUSDT`, `BNBUSDT`).
8. **`train_deep_jepa`**
   - Arguments: `symbol` (default `"ALL"`, or one of `BTCUSDT`, `ETHUSDT`,
     `SOLUSDT`, `SUIUSDT`, `LINKUSDT`, `BNBUSDT`), `epochs` (`1..=200`,
     default `30`)
   - Trains the pure-Rust Deep Neural JEPA model on cached 30m bars and persists
     `neural_jepa_capability.json`.
9. **`live_trading_status`**
   - Arguments: none (`{}`)
   - Reports `live_enabled: False` and confirms live trading is DISARMED /
     unavailable.
