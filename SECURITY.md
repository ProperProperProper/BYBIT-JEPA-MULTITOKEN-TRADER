# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.1.x` (main) | Yes |

## Security Architecture

- **Live Trading Strictly DISARMED**: By default, `LiveBrokerGate` unconditionally rejects all live order submissions, the Hub Live Mode tab has no order execution controls, and the MCP server exposes `live_enabled: False` with zero exchange credentials.
- **Zero Fake/Synthetic Runtime Data**: All backtester, screener, paper trader, and Deep Neural JEPA metrics are computed strictly from real Bybit 30m candle data.
- **Workspace-Bounded MCP Server**: `mcp-server/server.py` enforces strict path-traversal guards, has no arbitrary shell tool, and never stores exchange API keys.
- **Memory & Concurrency Hardening**: Bounded HTTP concurrency (64-connection cap on Hub, 32 on Paper Traders), serialized staged backtests (`BACKTEST_RUN_GATE`), and bounded in-memory histories.

## Reporting a Vulnerability

Please report security vulnerabilities privately via [GitHub Security Advisories](https://github.com/ProperProperProper/BYBIT-JEPA-MULTITOKEN-TRADER/security/advisories/new). Do not open public issues for security vulnerabilities.
