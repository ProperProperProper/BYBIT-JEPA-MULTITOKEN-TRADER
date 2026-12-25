#!/usr/bin/env python3
"""Safe stdio MCP control plane for BYBIT-JEPA-MULTITOKEN-TRADER paper sessions and offline backtests.

There is deliberately no shell/exec tool, credential handling, or live-order
capability. Child commands use fixed binaries and typed arguments only.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
STATE_DIR = ROOT / ".mcp-state"
JOBS_DIR = STATE_DIR / "jobs"
STATE_DIR.mkdir(exist_ok=True)
JOBS_DIR.mkdir(exist_ok=True)
MAX_LOG_BYTES = 64 * 1024
MAX_TAIL_LINES = 200


def _unified_binary() -> Path:
    for profile in ("release", "debug"):
        candidate = APP_DIR / "target" / profile / "bybit-btc-trader"
        if candidate.is_file():
            return candidate
    raise RuntimeError(
        f"bybit-btc-trader binary not found under {APP_DIR / 'target' / '{release,debug}'}; "
        "build it first with `cargo build --manifest-path app/Cargo.toml --release --bin bybit-btc-trader`"
    )


def reply(request_id: Any, result: dict[str, Any] | None = None, error: dict[str, Any] | None = None) -> None:
    message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id}
    message["error" if error is not None else "result"] = error if error is not None else (result or {})
    sys.stdout.write(json.dumps(message, sort_keys=True) + "\n")
    sys.stdout.flush()


def text_result(value: Any) -> dict[str, Any]:
    text = value if isinstance(value, str) else json.dumps(value, indent=2, sort_keys=True)
    return {"content": [{"type": "text", "text": text}]}


def schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"type": "object", "additionalProperties": False, "properties": properties}
    if required:
        result["required"] = required
    return result


def tool_definitions() -> list[dict[str, Any]]:
    return [
        {"name": "project_status", "description": "Show safe project and process state.", "inputSchema": schema({})},
        {"name": "start_paper_session", "description": "Start the fixed paper-trading binary; never enables live orders.", "inputSchema": schema({
            "config_root": {"type": "string", "default": "config"},
            "tick_secs": {"type": "integer", "minimum": 1, "maximum": 3600, "default": 60},
            "port": {"type": "integer", "minimum": 1024, "maximum": 65535, "default": 8790},
            "once": {"type": "boolean", "default": False},
        })},
        {"name": "start_backtest", "description": "Start a deterministic fixed-input backtest job.", "inputSchema": schema({
            "input": {"type": "string", "description": "Candle fixture path relative to the backtester workspace."},
            "params": {"type": "string", "description": "Strategy parameter JSON path relative to the backtester workspace."},
            "output": {"type": "string", "description": "Result JSON path relative to the backtester workspace."},
            "capital": {"type": "number", "exclusiveMinimum": 0, "default": 1000},
            "allocation": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 0.95},
            "slippage_bps": {"type": "number", "minimum": 0, "default": 2},
            "commission": {"type": "number", "minimum": 0, "default": 0.0006},
        }, ["input", "params", "output"])},
        {"name": "process_status", "description": "Inspect a managed job.", "inputSchema": schema({"job_id": {"type": "string"}}, ["job_id"])},
        {"name": "read_logs", "description": "Read the bounded tail of a managed job log.", "inputSchema": schema({"job_id": {"type": "string"}, "max_lines": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50}}, ["job_id"])},
        {"name": "stop_process", "description": "Stop a managed paper/backtest job.", "inputSchema": schema({"job_id": {"type": "string"}}, ["job_id"])},
        {"name": "screen_symbols", "description": "Run the 6-symbol screener (BTCUSDT, ETHUSDT, SOLUSDT, SUIUSDT, LINKUSDT, BNBUSDT).", "inputSchema": schema({
            "capital": {"type": "number", "exclusiveMinimum": 0, "default": 300},
        })},
        {"name": "train_deep_jepa", "description": "Train pure-Rust Deep Neural JEPA on cached 30m bars and persist neural_jepa_capability.json.", "inputSchema": schema({
            "symbol": {"type": "string", "default": "ALL", "description": "ALL or one of BTCUSDT, ETHUSDT, SOLUSDT, SUIUSDT, LINKUSDT, BNBUSDT."},
            "epochs": {"type": "integer", "minimum": 1, "maximum": 200, "default": 30},
        })},
        {"name": "live_trading_status", "description": "Report that live trading is unavailable.", "inputSchema": schema({})},
    ]


def _safe_relative(root: Path, value: str, *, allow_missing: bool = False) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("path must be a non-empty string")
    candidate = (root / value).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError("path must stay inside its workspace")
    if not allow_missing and not candidate.is_file():
        raise ValueError(f"file not found: {value}")
    return candidate


def _job_file(job_id: str) -> Path:
    if not isinstance(job_id, str) or not job_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in job_id):
        raise ValueError("invalid job_id")
    path = JOBS_DIR / f"{job_id}.json"
    if not path.is_file():
        raise ValueError("unknown job_id")
    return path


def _load_job(job_id: str) -> dict[str, Any]:
    return json.loads(_job_file(job_id).read_text())


def _save_job(job: dict[str, Any]) -> None:
    path = JOBS_DIR / f"{job['job_id']}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(job, indent=2, sort_keys=True))
    temporary.replace(path)


def _refresh(job: dict[str, Any]) -> dict[str, Any]:
    if job.get("status") in {"running", "stopping"}:
        try:
            waited = os.waitpid(int(job["pid"]), os.WNOHANG)
        except (ChildProcessError, ProcessLookupError):
            try:
                os.kill(int(job["pid"]), 0)
            except ProcessLookupError:
                job["status"] = "finished"
                job["finished_at"] = time.time()
                _save_job(job)
            return job
        if waited[0] != 0:
            job["status"] = "succeeded" if waited[1] == 0 else "failed"
            job["exit_code"] = os.waitstatus_to_exitcode(waited[1])
            job["finished_at"] = time.time()
            _save_job(job)
    return job


def _start_job(mode: str, command: list[str], cwd: Path) -> dict[str, Any]:
    job_id = f"{mode}-{uuid.uuid4().hex[:12]}"
    log_path = JOBS_DIR / f"{job_id}.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    job = {"job_id": job_id, "mode": mode, "pid": process.pid, "command": command, "cwd": str(cwd), "log_file": str(log_path), "status": "running", "started_at": time.time()}
    _save_job(job)
    return job


def _paper(arguments: dict[str, Any]) -> dict[str, Any]:
    binary = _unified_binary()
    config_root = _safe_relative(APP_DIR, arguments.get("config_root", "config"), allow_missing=True)
    tick_secs, port, once = arguments.get("tick_secs", 60), arguments.get("port", 8790), arguments.get("once", False)
    if not isinstance(tick_secs, int) or isinstance(tick_secs, bool) or not 1 <= tick_secs <= 3600:
        raise ValueError("tick_secs must be an integer from 1 to 3600")
    if not isinstance(port, int) or isinstance(port, bool) or not 1024 <= port <= 65535:
        raise ValueError("port must be an integer from 1024 to 65535")
    if not isinstance(once, bool):
        raise ValueError("once must be boolean")
    command = [str(binary), "paper", "--config-root", str(config_root), "--tick-secs", str(tick_secs), "--port", str(port)]
    if once:
        command.append("--once")
    return text_result(_start_job("paper", command, APP_DIR))


def _backtest(arguments: dict[str, Any]) -> dict[str, Any]:
    binary = _unified_binary()
    input_path = _safe_relative(APP_DIR, arguments["input"])
    params_path = _safe_relative(APP_DIR, arguments["params"])
    output_path = _safe_relative(APP_DIR, arguments["output"], allow_missing=True)
    values = {"capital": arguments.get("capital", 1000), "allocation": arguments.get("allocation", 0.95), "slippage_bps": arguments.get("slippage_bps", 2), "commission": arguments.get("commission", 0.0006)}
    if not isinstance(values["capital"], (int, float)) or values["capital"] <= 0:
        raise ValueError("capital must be positive")
    if not isinstance(values["allocation"], (int, float)) or not 0 < values["allocation"] <= 1:
        raise ValueError("allocation must be between 0 and 1")
    if not isinstance(values["slippage_bps"], (int, float)) or values["slippage_bps"] < 0 or not isinstance(values["commission"], (int, float)) or values["commission"] < 0:
        raise ValueError("slippage_bps and commission must be non-negative")
    command = [str(binary), "deterministic", "--input", str(input_path), "--params", str(params_path), "--capital", str(values["capital"]), "--allocation", str(values["allocation"]), "--slippage-bps", str(values["slippage_bps"]), "--commission", str(values["commission"]), "--output", str(output_path)]
    return text_result(_start_job("backtest", command, APP_DIR))


def _screen(arguments: dict[str, Any]) -> dict[str, Any]:
    binary = _unified_binary()
    capital = arguments.get("capital", 300)
    if isinstance(capital, bool) or not isinstance(capital, (int, float)) or capital <= 0:
        raise ValueError("capital must be positive")
    command = [str(binary), "screen", "--capital", str(capital)]
    proc = subprocess.run(command, cwd=APP_DIR, capture_output=True, text=True, timeout=120)
    return text_result({
        "capital": capital,
        "exit_code": proc.returncode,
        "output": proc.stdout,
        "stderr": proc.stderr,
    })


def _train_deep_jepa(arguments: dict[str, Any]) -> dict[str, Any]:
    binary = _unified_binary()
    symbol = str(arguments.get("symbol", "ALL")).strip().upper()
    allowed = {"ALL", "BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "LINKUSDT", "BNBUSDT"}
    if symbol not in allowed:
        raise ValueError(f"symbol must be one of {sorted(allowed)}")
    epochs = arguments.get("epochs", 30)
    if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= epochs <= 200:
        raise ValueError("epochs must be an integer from 1 to 200")
    command = [str(binary), "train-jepa", "--symbol", symbol, "--epochs", str(epochs)]
    proc = subprocess.run(command, cwd=APP_DIR, capture_output=True, text=True, timeout=180)
    return text_result({
        "symbol": symbol,
        "epochs": epochs,
        "exit_code": proc.returncode,
        "output": proc.stdout,
        "stderr": proc.stderr,
    })


def handle_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be an object")
    if name == "project_status":
        jobs = [_refresh(json.loads(path.read_text())) for path in JOBS_DIR.glob("*.json")]
        return text_result({"root": str(ROOT), "modes": ["backtest", "paper", "screen", "train-jepa"], "live_enabled": False, "jobs": jobs})
    if name == "live_trading_status":
        return text_result({"enabled": False, "reason": "This MCP server has no credentials or live-order tool."})
    if name == "start_paper_session":
        return _paper(arguments)
    if name == "start_backtest":
        return _backtest(arguments)
    if name == "screen_symbols":
        return _screen(arguments)
    if name == "train_deep_jepa":
        return _train_deep_jepa(arguments)
    if name in {"process_status", "stop_process", "read_logs"}:
        job = _refresh(_load_job(arguments["job_id"]))
        if name == "stop_process" and job["status"] == "running":
            os.killpg(int(job["pid"]), signal.SIGTERM)
            job["status"] = "stopping"
            job["stopped_at"] = time.time()
            _save_job(job)
        if name == "read_logs":
            lines = int(arguments.get("max_lines", 50))
            if not 1 <= lines <= MAX_TAIL_LINES:
                raise ValueError("max_lines must be from 1 to 200")
            log = Path(job["log_file"]).read_bytes()[-MAX_LOG_BYTES:].decode(errors="replace")
            return text_result({"job_id": job["job_id"], "lines": "\n".join(log.splitlines()[-lines:])})
        return text_result(job)
    raise ValueError(f"Unknown tool: {name}")


def main() -> None:
    for line in sys.stdin:
        request: Any = None
        try:
            request = json.loads(line)
            method, request_id = request.get("method"), request.get("id")
            if method == "initialize":
                reply(request_id, {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "BYBIT-JEPA-MULTITOKEN-TRADER", "version": "0.2.0"}})
            elif method == "notifications/initialized":
                continue
            elif method == "tools/list":
                reply(request_id, {"tools": tool_definitions()})
            elif method == "tools/call":
                params = request.get("params", {})
                reply(request_id, handle_tool(params.get("name", ""), params.get("arguments", {})))
            else:
                reply(request_id, error={"code": -32601, "message": f"Method not found: {method}"})
        except Exception as exc:
            reply(request.get("id") if isinstance(request, dict) else None, error={"code": -32000, "message": str(exc)})


if __name__ == "__main__":
    main()
