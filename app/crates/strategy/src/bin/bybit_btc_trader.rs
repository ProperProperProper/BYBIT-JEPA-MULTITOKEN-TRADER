//! Unified `bybit-btc-trader` binary integrating the standalone backtester,
//! paper trader, deterministic canonical replay, pure-Rust JEPA AI engine,
//! unified Single-Bot Hub Portal, and safety-gated live mode into a single ELF executable.

#[path = "deterministic_backtest.rs"]
mod deterministic_backtest;
#[path = "paper_bot.rs"]
mod paper_bot;
#[path = "standalone_backtester.rs"]
mod standalone_backtester;

use std::env;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::ExitCode;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::thread;
use std::time::Duration;

use tr_core::Timeframe;
use tr_data::BarCache;
use tr_strategy::engines::jepa::{DeepJepaConfig, DeepNeuralJepa, DEEP_JEPA_LATENT_DIM};
use tr_strategy::engines::screener::{
    DEFAULT_CAPITAL, DEFAULT_LEVERAGE, FIVE_DAY_30M_BARS, SUPPORTED_SYMBOLS, WARMUP_BARS,
};
use tr_strategy::jepa_analyzer::JepaAnalysisReport;
use tr_strategy::jepa_regime::{JepaRegimeSnapshot, evaluate_jepa_regime};
use tr_strategy::rust_jepa::{RustJepaConfig, RustJepaModel};

const APP_NAME: &str = "bybit-btc-trader";
const DISPLAY_NAME: &str = "BYBIT-JEPA-MULTITOKEN-TRADER";
const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

const HUB_ADDR: &str = "127.0.0.1:8787";
const PAPER_BASE_PORT: u16 = 8790;
const BACKTESTER_BASE_PORT: u16 = 8800;

fn print_help() {
    println!(
        "{DISPLAY_NAME} ({APP_NAME} {APP_VERSION}) — Unified Multi-Token Backtester, Paper Trader & Deep JEPA AI\n\
         \n\
         Usage:\n\
         \x20 {APP_NAME} [COMMAND] [ARGS...]\n\
         \n\
         Running with no arguments (or `run`) launches the Unified Single Bot:\n\
         \x20 - Unified Hub Portal : http://{HUB_ADDR}\n\
         \x20 - Paper Trader Bots  : http://127.0.0.1:{PAPER_BASE_PORT}..={} (6 isolated instances)\n\
         \x20 - Backtester & JEPA  : http://127.0.0.1:{BACKTESTER_BASE_PORT}..={} (6 isolated instances)\n\
         \x20 - Live Mode          : DISARMED (safety-gated)\n\
         \n\
         Commands:\n\
         \x20 run                      Launch the unified single bot (default when no command given)\n\
         \x20 backtest [args...]       Run the standalone backtester + JEPA analyzer web portal\n\
         \x20 paper [args...]          Run the paper trader + JEPA regime engine\n\
         \x20 deterministic [args...]  Run offline deterministic canonical replay\n\
         \x20 screen [--capital 300] [--leverage 11]  Screen all 6 supported symbols (BTC, ETH, SOL, SUI, LINK, BNB)\n\
         \x20 train-jepa [--symbol ALL|BTCUSDT|...] [--epochs 30]  Train pure-Rust Deep Neural JEPA on cached 30m bars\n\
         \x20 jepa                     Print JEPA AI model configuration & active link status\n\
         \x20 live                     Safety-gated live mode (disabled by default; exits 1)\n\
         \x20 version                  Print version information\n\
         \x20 help                     Print this help message\n\
         \n\
         Options:\n\
         \x20 -h, --help               Print this help message\n\
         \x20 -V, --version            Print version information",
        PAPER_BASE_PORT + (SUPPORTED_SYMBOLS.len() as u16) - 1,
        BACKTESTER_BASE_PORT + (SUPPORTED_SYMBOLS.len() as u16) - 1
    );
}

fn print_version() {
    println!("{APP_NAME} {APP_VERSION} (paper_only={})", tr_data::PAPER_ONLY);
}

struct JepaProbeSummary {
    cfg: RustJepaConfig,
    bars_loaded: usize,
    regime: String,
    uncertainty: f64,
    prediction_error: f64,
    efficiency_ratio: f64,
    regime_snap: JepaRegimeSnapshot,
    analyzer_type: &'static str,
    deep_jepa_active: bool,
    deep_jepa_anomaly_score: f64,
    deep_jepa_anomaly_alert: bool,
    deep_jepa_latent_norm: f64,
    deep_jepa_train_loss: f64,
    deep_jepa_val_loss: f64,
}

fn probe_jepa() -> JepaProbeSummary {
    let cfg = RustJepaConfig::default();
    let analyzer_type = std::any::type_name::<JepaAnalysisReport>();

    let sym_dir = tr_data::runtime_dir().join("symbols").join("BTCUSDT");
    let db_path = sym_dir.join("bars.sqlite3");
    let cap_path = sym_dir.join("neural_jepa_capability.json");

    let bars = if db_path.exists() {
        BarCache::open(&db_path)
            .and_then(|cache| cache.load("BTCUSDT", Timeframe::M30, FIVE_DAY_30M_BARS))
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    if bars.is_empty() {
        return JepaProbeSummary {
            cfg,
            bars_loaded: 0,
            regime: "awaiting real cached bars".to_string(),
            uncertainty: 0.0,
            prediction_error: 0.0,
            efficiency_ratio: 0.0,
            regime_snap: JepaRegimeSnapshot::default(),
            analyzer_type,
            deep_jepa_active: false,
            deep_jepa_anomaly_score: 0.0,
            deep_jepa_anomaly_alert: false,
            deep_jepa_latent_norm: 0.0,
            deep_jepa_train_loss: 0.0,
            deep_jepa_val_loss: 0.0,
        };
    }

    let rust_jepa_outputs = RustJepaModel::fit_and_evaluate(&bars, cfg);
    let last_jepa = rust_jepa_outputs.last().copied().unwrap_or_default();
    let regime_snap: JepaRegimeSnapshot =
        evaluate_jepa_regime(&bars).unwrap_or_default();

    if cap_path.exists() {
        if let Ok((model, metrics)) = DeepNeuralJepa::load_capability_json(&cap_path) {
            let inf = model.infer(&bars);
            if inf.regime != "WARMUP" {
                return JepaProbeSummary {
                    cfg,
                    bars_loaded: bars.len(),
                    regime: inf.regime,
                    uncertainty: (inf.anomaly_score / 2.0).clamp(0.0, 1.0),
                    prediction_error: inf.prediction_error,
                    efficiency_ratio: last_jepa.efficiency_ratio,
                    regime_snap,
                    analyzer_type,
                    deep_jepa_active: true,
                    deep_jepa_anomaly_score: inf.anomaly_score,
                    deep_jepa_anomaly_alert: inf.anomaly_alert,
                    deep_jepa_latent_norm: inf.latent_norm,
                    deep_jepa_train_loss: metrics.train_loss,
                    deep_jepa_val_loss: metrics.val_loss,
                };
            }
        }
    }

    let fallback_alert = regime_snap.anomaly_alert;
    JepaProbeSummary {
        cfg,
        bars_loaded: bars.len(),
        regime: format!("{}", last_jepa.regime),
        uncertainty: last_jepa.uncertainty,
        prediction_error: last_jepa.prediction_error,
        efficiency_ratio: last_jepa.efficiency_ratio,
        regime_snap,
        analyzer_type,
        deep_jepa_active: false,
        deep_jepa_anomaly_score: 0.0,
        deep_jepa_anomaly_alert: fallback_alert,
        deep_jepa_latent_norm: 0.0,
        deep_jepa_train_loss: 0.0,
        deep_jepa_val_loss: 0.0,
    }
}

fn run_jepa_status() -> ExitCode {
    let probe = probe_jepa();

    println!("JEPA AI Engine Status (unified single binary)");
    if probe.deep_jepa_active {
        println!("  deep_neural_jepa: active (DeepNeuralJepa-PureRust-v1, neural_jepa_capability.json)");
        println!("    latent_dim    : {}", DEEP_JEPA_LATENT_DIM);
        println!(
            "    probe_output  : bars={} regime={} pred_err={:.4} anomaly={:.4} alert={} latent_norm={:.4}",
            probe.bars_loaded,
            probe.regime,
            probe.prediction_error,
            probe.deep_jepa_anomaly_score,
            probe.deep_jepa_anomaly_alert,
            probe.deep_jepa_latent_norm
        );
        println!(
            "    trained_loss  : train={:.4} val={:.4}",
            probe.deep_jepa_train_loss, probe.deep_jepa_val_loss
        );
    } else {
        println!("  deep_neural_jepa: not loaded (run `bybit-btc-trader train-jepa` to train)");
    }
    println!("  rust_jepa       : active (pure-Rust Path-Signature Distributional JEPA)");
    println!("    lookback      : {}", probe.cfg.lookback);
    println!("    latent_dim    : {}", probe.cfg.latent_dim);
    println!("    ridge_lambda  : {}", probe.cfg.ridge_lambda);
    println!("    jitter_bps    : {}", probe.cfg.noise_jitter_bps);
    if probe.bars_loaded == 0 {
        println!("    probe_output  : awaiting real cached bars");
        println!("  jepa_regime     : active (informational latent regime & anomaly detector)");
        println!("    probe_regime  : awaiting real cached bars");
    } else {
        println!(
            "    probe_output  : bars={} regime={} uncertainty={:.4} pred_err={:.4} eff={:.4}",
            probe.bars_loaded,
            probe.regime,
            probe.uncertainty,
            probe.prediction_error,
            probe.efficiency_ratio
        );
        println!("  jepa_regime     : active (informational latent regime & anomaly detector)");
        println!(
            "    probe_regime  : regime={} anomaly_alert={} pred_err={:.4}",
            probe.regime_snap.regime,
            probe.regime_snap.anomaly_alert,
            probe.regime_snap.prediction_error
        );
    }
    println!("  jepa_analyzer   : linked ({})", probe.analyzer_type);
    println!("  paper_only      : {}", tr_data::PAPER_ONLY);

    ExitCode::SUCCESS
}

fn run_train_jepa(args: Vec<String>) -> ExitCode {
    let mut symbol_arg = "ALL".to_string();
    let mut epochs: usize = DeepJepaConfig::default().epochs;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--symbol" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --symbol requires a value (ALL or BTCUSDT|ETHUSDT|SOLUSDT|SUIUSDT|LINKUSDT|BNBUSDT)");
                    return ExitCode::from(2);
                };
                symbol_arg = val.to_uppercase();
            }
            arg if arg.starts_with("--symbol=") => {
                symbol_arg = arg["--symbol=".len()..].to_uppercase();
            }
            "--epochs" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --epochs requires an integer value (1..=200)");
                    return ExitCode::from(2);
                };
                match val.parse::<usize>() {
                    Ok(v) if (1..=200).contains(&v) => epochs = v,
                    _ => {
                        eprintln!("error: invalid --epochs value (must be 1..=200): {val}");
                        return ExitCode::from(2);
                    }
                }
            }
            arg if arg.starts_with("--epochs=") => {
                let val = &arg["--epochs=".len()..];
                match val.parse::<usize>() {
                    Ok(v) if (1..=200).contains(&v) => epochs = v,
                    _ => {
                        eprintln!("error: invalid --epochs value (must be 1..=200): {val}");
                        return ExitCode::from(2);
                    }
                }
            }
            "-h" | "--help" => {
                println!("Usage: {APP_NAME} train-jepa [--symbol ALL|BTCUSDT|...] [--epochs 30]");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("error: unknown option for train-jepa: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let targets: Vec<String> = if symbol_arg == "ALL" {
        SUPPORTED_SYMBOLS.iter().map(|s| s.to_string()).collect()
    } else if SUPPORTED_SYMBOLS.contains(&symbol_arg.as_str()) {
        vec![symbol_arg]
    } else {
        eprintln!(
            "error: unsupported symbol '{symbol_arg}'. Supported: ALL, {}",
            SUPPORTED_SYMBOLS.join(", ")
        );
        return ExitCode::from(2);
    };

    let cfg = DeepJepaConfig {
        epochs,
        ..DeepJepaConfig::default()
    };

    println!(
        "Deep Neural JEPA Training (Pure Rust, Backprop + AdamW + EMA Target, epochs={epochs})"
    );
    println!(
        "{:<8} | {:>5} | {:>6} | {:>10} | {:>10} | {:>10} | {:<14} | {:>10}",
        "Symbol", "Bars", "Epochs", "TrainLoss", "ValLoss", "LatentStd", "Regime", "PredError"
    );
    println!("{}", "-".repeat(92));

    let mut trained_any = false;
    for sym in &targets {
        let sym_dir = tr_data::runtime_dir().join("symbols").join(sym);
        let db_path = sym_dir.join("bars.sqlite3");
        let bars = if db_path.exists() {
            BarCache::open(&db_path)
                .and_then(|cache| cache.load(sym, Timeframe::M30, 2000))
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        if bars.is_empty() {
            println!(
                "{:<8} | {:>5} | {:>6} | {:>10} | {:>10} | {:>10} | {:<14} | {:>10}",
                sym, 0, 0, "N/A", "N/A", "N/A", "NO_CACHED_BARS", "N/A"
            );
            continue;
        }

        let (model, metrics) = DeepNeuralJepa::train_on_bars(sym, &bars, cfg);
        let cap_path = sym_dir.join("neural_jepa_capability.json");
        if let Err(err) = model.save_capability_json(&metrics, &cap_path) {
            eprintln!("error: failed to save {}: {err}", cap_path.display());
            return ExitCode::FAILURE;
        }
        trained_any = true;
        println!(
            "{:<8} | {:>5} | {:>6} | {:>10.5} | {:>10.5} | {:>10.5} | {:<14} | {:>10.5}",
            metrics.symbol,
            metrics.bars_used,
            metrics.epochs,
            metrics.train_loss,
            metrics.val_loss,
            metrics.latent_std,
            metrics.regime,
            metrics.prediction_error
        );
    }

    if !trained_any {
        eprintln!("warning: no cached bars.sqlite3 found for requested symbol(s)");
    }
    ExitCode::SUCCESS
}

fn run_screen(args: Vec<String>) -> ExitCode {
    let mut capital: f64 = DEFAULT_CAPITAL;
    let mut leverage: f64 = DEFAULT_LEVERAGE;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--capital" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --capital requires a numeric value");
                    return ExitCode::from(2);
                };
                match val.parse::<f64>() {
                    Ok(v) if v.is_finite() && v > 0.0 => capital = v,
                    _ => {
                        eprintln!("error: invalid --capital value: {val}");
                        return ExitCode::from(2);
                    }
                }
            }
            arg if arg.starts_with("--capital=") => {
                let val = &arg["--capital=".len()..];
                match val.parse::<f64>() {
                    Ok(v) if v.is_finite() && v > 0.0 => capital = v,
                    _ => {
                        eprintln!("error: invalid --capital value: {val}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--leverage" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --leverage requires a numeric value (1.0..=50.0)");
                    return ExitCode::from(2);
                };
                match val.parse::<f64>() {
                    Ok(v) if v.is_finite() && (1.0..=50.0).contains(&v) => leverage = v,
                    _ => {
                        eprintln!("error: invalid --leverage value (must be 1.0..=50.0): {val}");
                        return ExitCode::from(2);
                    }
                }
            }
            arg if arg.starts_with("--leverage=") => {
                let val = &arg["--leverage=".len()..];
                match val.parse::<f64>() {
                    Ok(v) if v.is_finite() && (1.0..=50.0).contains(&v) => leverage = v,
                    _ => {
                        eprintln!("error: invalid --leverage value (must be 1.0..=50.0): {val}");
                        return ExitCode::from(2);
                    }
                }
            }
            "-h" | "--help" => {
                println!("Usage: {APP_NAME} screen [--capital 300] [--leverage 11]");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("error: unknown option for screen: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let results = load_real_screener_rows(capital, leverage);
    println!("6-Symbol JEPA + Real Backtest Screener (5d x 30m = {FIVE_DAY_30M_BARS} bars, warmup={WARMUP_BARS}, capital=${capital:.2}, leverage={leverage:.1}x)");
    println!(
        "{:<4} | {:<8} | {:<21} | {:>5} | {:>10} | {:>10} | {:>11} | {:>8} | {:>6} | {:>8} | {:>8}",
        "Rank", "Symbol", "JEPA Regime", "Lev", "Start Bal", "Equity", "Net PnL", "PnL %", "Trades", "WinRate", "MaxDD"
    );
    println!("{}", "-".repeat(126));
    for (idx, row) in results.iter().enumerate() {
        let symbol = row["symbol"].as_str().unwrap_or("UNKNOWN");
        let is_pending = row["status"].as_str() == Some("pending");
        let jepa_regime = row["jepa_regime"]
            .as_str()
            .unwrap_or("Pending real backtest");
        let lev = row["leverage"].as_f64().unwrap_or(leverage);
        let starting_balance = row["starting_balance"].as_f64().unwrap_or(capital);
        let equity = row["equity"].as_f64().unwrap_or(capital);
        let net_pnl = row["net_pnl"].as_f64().unwrap_or(0.0);
        let pnl_pct = row["pnl_pct"].as_f64().unwrap_or(0.0);
        let trades = row["trades"].as_u64().unwrap_or(0);
        let win_rate = row["win_rate"].as_f64().unwrap_or(0.0);
        let max_dd = row["max_drawdown"].as_f64().unwrap_or(0.0);

        let start_str = format!("${starting_balance:.2}");
        let equity_str = format!("${equity:.2}");
        let pnl_str = if net_pnl >= 0.0 {
            format!("+${net_pnl:.2}")
        } else {
            format!("-${:.2}", net_pnl.abs())
        };
        let pnl_pct_str = format!("{pnl_pct:+.2}%");
        let win_rate_str = if is_pending {
            "—".to_string()
        } else {
            format!("{win_rate:.1}%")
        };
        let max_dd_str = if is_pending {
            "—".to_string()
        } else {
            format!("{max_dd:.2}%")
        };
        println!(
            "{:<4} | {:<8} | {:<21} | {:>4.1}x | {:>10} | {:>10} | {:>11} | {:>8} | {:>6} | {:>8} | {:>8}",
            idx + 1,
            symbol,
            jepa_regime,
            lev,
            start_str,
            equity_str,
            pnl_str,
            pnl_pct_str,
            trades,
            win_rate_str,
            max_dd_str
        );
    }

    ExitCode::SUCCESS
}

fn build_hub_html(probe: &JepaProbeSummary) -> String {
    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>BYBIT-JEPA-MULTITOKEN-TRADER — Unified Multi-Token Bot</title>
<style>
  :root {{
    --bg: #0b0f17;
    --panel: #111827;
    --border: #1f2937;
    --text: #e5e7eb;
    --muted: #9ca3af;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    overflow: hidden;
  }}
  .app {{
    display: flex;
    flex-direction: column;
    height: 100vh;
  }}
  header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    letter-spacing: 0.02em;
    font-size: 14px;
  }}
  .brand .ver {{
    font-size: 11px;
    font-weight: 600;
    color: var(--muted);
    background: #1f2937;
    padding: 2px 7px;
    border-radius: 999px;
  }}
  .tabs {{
    display: flex;
    gap: 6px;
  }}
  .tab-btn {{
    appearance: none;
    border: 1px solid var(--border);
    background: #0f172a;
    color: var(--muted);
    padding: 7px 14px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .tab-btn:hover {{
    color: var(--text);
    border-color: #374151;
  }}
  .tab-btn.active {{
    background: #1e293b;
    color: var(--accent);
    border-color: var(--accent);
  }}
  .tab-btn.live-tab.active {{
    color: var(--red);
    border-color: var(--red);
  }}
  .badges {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: #0f172a;
  }}
  .dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
  }}
  .badge-jepa {{ color: #34d399; border-color: #065f46; background: #052e2b; }}
  .badge-jepa .dot {{ background: var(--green); }}
  .badge-live {{ color: #fca5a5; border-color: #7f1d1d; background: #2b0b0e; }}
  .badge-live .dot {{ background: var(--red); }}
  main {{
    position: relative;
    flex: 1;
    min-height: 0;
  }}
  .pane {{
    position: absolute;
    inset: 0;
    display: none;
    width: 100%;
    height: 100%;
  }}
  .pane.active {{
    display: block;
  }}
  .pane.pane-flex.active {{
    display: flex;
    flex-direction: column;
  }}
  .subtab-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 7px 14px;
    background: #0f172a;
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }}
  .subtab-group {{
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .subtab-btn {{
    appearance: none;
    border: 1px solid var(--border);
    background: #111827;
    color: var(--muted);
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .subtab-btn:hover {{
    color: var(--text);
    border-color: #374151;
  }}
  .subtab-btn.active {{
    background: #1e293b;
    color: var(--accent);
    border-color: var(--accent);
  }}
  .metrics-strip {{
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--text);
  }}
  .metrics-strip .m-item {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .metrics-strip .m-k {{
    color: var(--muted);
    font-size: 11px;
  }}
  iframe {{
    width: 100%;
    height: 100%;
    flex: 1;
    min-height: 0;
    border: 0;
    background: var(--bg);
  }}
  .live-panel {{
    max-width: 780px;
    margin: 48px auto;
    padding: 28px;
    background: var(--panel);
    border: 1px solid #7f1d1d;
    border-radius: 14px;
    box-shadow: 0 20px 50px rgba(0,0,0,0.45);
  }}
  .live-panel h2 {{
    color: #fca5a5;
    font-size: 20px;
    margin-bottom: 10px;
  }}
  .live-panel p {{
    color: var(--muted);
    line-height: 1.6;
    font-size: 14px;
    margin-bottom: 16px;
  }}
  .kv-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px;
    margin-top: 16px;
  }}
  .kv {{
    background: #0b1220;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }}
  .kv .k {{
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  .kv .v {{
    font-size: 14px;
    font-weight: 700;
    color: var(--text);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .screener-panel {{
    max-width: 1120px;
    margin: 24px auto;
    padding: 24px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: auto;
    max-height: calc(100vh - 96px);
  }}
  .screener-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 18px;
  }}
  .screener-controls {{
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }}
  .symbol-select {{
    background: #0f172a;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 13px;
    font-weight: 600;
  }}
  .screener-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .screener-table th, .screener-table td {{
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    text-align: right;
  }}
  .screener-table th:nth-child(1), .screener-table td:nth-child(1),
  .screener-table th:nth-child(2), .screener-table td:nth-child(2),
  .screener-table th:nth-child(3), .screener-table td:nth-child(3) {{
    text-align: left;
  }}
  .screener-table th {{
    color: var(--muted);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }}
  .screener-table tr.selected-row {{
    background: rgba(56, 189, 248, 0.12);
  }}
  .regime-badge {{
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    border: 1px solid var(--border);
  }}
  .regime-trend {{ color: #34d399; border-color: #065f46; background: #052e2b; }}
  .regime-range {{ color: #fbbf24; border-color: #78350f; background: #2c1a05; }}
  .regime-vol {{ color: #fca5a5; border-color: #7f1d1d; background: #2b0b0e; }}
  .regime-other {{ color: #7dd3fc; border-color: #0c4a6e; background: #082f49; }}
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <span>BYBIT-JEPA-MULTITOKEN-TRADER</span>
      <span class="ver">v{ver}</span>
    </div>
    <nav class="tabs" role="tablist">
      <button class="tab-btn active" data-tab="paper" onclick="switchTab('paper')">Paper Trader</button>
      <button class="tab-btn" data-tab="backtest" onclick="switchTab('backtest')">Backtester &amp; JEPA AI</button>
      <button class="tab-btn" data-tab="screener" onclick="switchTab('screener')">6-Symbol Screener</button>
      <button class="tab-btn live-tab" data-tab="live" onclick="switchTab('live')">Live Mode [DISARMED]</button>
    </nav>
    <div class="badges">
      <span class="badge badge-jepa" title="Pure-Rust Path-Signature Distributional JEPA Engine">
        <span class="dot"></span>JEPA AI: ACTIVE ({jepa_regime} | dim={latent_dim})
      </span>
      <span class="badge badge-live" title="Live exchange order submission is strictly disabled">
        <span class="dot"></span>LIVE GATE: DISARMED
      </span>
    </div>
  </header>
  <main>
    <section id="pane-paper" class="pane pane-flex active">
      <div class="subtab-bar">
        <div class="subtab-group" id="paper-subtabs">
          <button class="subtab-btn active" data-sym="BTCUSDT" onclick="selectPaperSymbol('BTCUSDT')">BTCUSDT</button>
          <button class="subtab-btn" data-sym="ETHUSDT" onclick="selectPaperSymbol('ETHUSDT')">ETHUSDT</button>
          <button class="subtab-btn" data-sym="SOLUSDT" onclick="selectPaperSymbol('SOLUSDT')">SOLUSDT</button>
          <button class="subtab-btn" data-sym="SUIUSDT" onclick="selectPaperSymbol('SUIUSDT')">SUIUSDT</button>
          <button class="subtab-btn" data-sym="LINKUSDT" onclick="selectPaperSymbol('LINKUSDT')">LINKUSDT</button>
          <button class="subtab-btn" data-sym="BNBUSDT" onclick="selectPaperSymbol('BNBUSDT')">BNBUSDT</button>
        </div>
      </div>
      <iframe id="iframe-paper" src="http://127.0.0.1:{paper_base_port}/" title="Paper Trader"></iframe>
    </section>
    <section id="pane-backtest" class="pane pane-flex">
      <div class="subtab-bar">
        <div class="subtab-group" id="backtest-subtabs">
          <button class="subtab-btn active" data-sym="BTCUSDT" onclick="selectBacktestSymbol('BTCUSDT')">BTCUSDT</button>
          <button class="subtab-btn" data-sym="ETHUSDT" onclick="selectBacktestSymbol('ETHUSDT')">ETHUSDT</button>
          <button class="subtab-btn" data-sym="SOLUSDT" onclick="selectBacktestSymbol('SOLUSDT')">SOLUSDT</button>
          <button class="subtab-btn" data-sym="SUIUSDT" onclick="selectBacktestSymbol('SUIUSDT')">SUIUSDT</button>
          <button class="subtab-btn" data-sym="LINKUSDT" onclick="selectBacktestSymbol('LINKUSDT')">LINKUSDT</button>
          <button class="subtab-btn" data-sym="BNBUSDT" onclick="selectBacktestSymbol('BNBUSDT')">BNBUSDT</button>
        </div>
      </div>
      <iframe id="iframe-backtest" src="http://127.0.0.1:{bt_base_port}/" title="Backtester &amp; JEPA AI"></iframe>
    </section>
    <section id="pane-screener" class="pane">
      <div class="screener-panel">
        <div class="screener-header">
          <div>
            <h2 style="font-size:18px;margin-bottom:4px;">6-Symbol JEPA &amp; Replay Screener</h2>
            <p style="color:var(--muted);font-size:13px;">Live Real Bybit Backtest Results (5d &times; 30m, $300.00 capital, 11.0x leverage)</p>
          </div>
          <div class="screener-controls">
            <label for="symbol-selector" style="font-size:12px;color:var(--muted);">Symbol Selector:</label>
            <select id="symbol-selector" class="symbol-select" onchange="renderScreenerTable()">
              <option value="ALL">All 6 Symbols</option>
              <option value="BTCUSDT">BTCUSDT</option>
              <option value="ETHUSDT">ETHUSDT</option>
              <option value="SOLUSDT">SOLUSDT</option>
              <option value="SUIUSDT">SUIUSDT</option>
              <option value="LINKUSDT">LINKUSDT</option>
              <option value="BNBUSDT">BNBUSDT</option>
            </select>
            <button class="tab-btn" onclick="loadScreener()">Refresh</button>
          </div>
        </div>
        <div id="screener-status" style="color:var(--muted);font-size:12px;margin-bottom:10px;">Loading /api/screener...</div>
        <table class="screener-table">
          <thead>
            <tr>
              <th>Rank</th>
              <th>Symbol</th>
              <th>JEPA Regime</th>
              <th>Lev</th>
              <th>Start Bal ($)</th>
              <th>Equity ($)</th>
              <th>Net PnL ($)</th>
              <th>PnL %</th>
              <th>Trades</th>
              <th>Win Rate</th>
              <th>Max DD</th>
            </tr>
          </thead>
          <tbody id="screener-tbody"></tbody>
        </table>
      </div>
    </section>
    <section id="pane-live" class="pane">
      <div class="live-panel">
        <h2>Live Trading Safety Gate — DISARMED</h2>
        <p>
          Live exchange order submission is strictly disabled and safety-gated in this unified
          <code>bybit-btc-trader</code> binary (<code>paper_only={paper_only}</code>).
          No live Bybit API orders can be placed from this process.
        </p>
        <div class="kv-grid">
          <div class="kv"><div class="k">Live Safety Gate</div><div class="v" style="color:#fca5a5;">DISARMED (BLOCKED)</div></div>
          <div class="kv"><div class="k">Paper Traders</div><div class="v">127.0.0.1:{paper_base_port}..={paper_end_port}</div></div>
          <div class="kv"><div class="k">Backtester &amp; JEPA</div><div class="v">127.0.0.1:{bt_base_port}..={bt_end_port}</div></div>
          <div class="kv"><div class="k">JEPA Probe Regime</div><div class="v">{jepa_regime}</div></div>
          <div class="kv"><div class="k">JEPA Uncertainty</div><div class="v">{uncertainty:.4}</div></div>
          <div class="kv"><div class="k">JEPA Pred Error</div><div class="v">{pred_err:.4}</div></div>
        </div>
      </div>
    </section>
  </main>
</div>
<script>
let screenerRows = [];
let selectedPaperSymbol = 'BTCUSDT';
let selectedBacktestSymbol = 'BTCUSDT';

function regimeBadgeClass(regime) {{
  const r = String(regime || '').toUpperCase();
  if (r.includes('TREND')) return 'regime-trend';
  if (r.includes('RANGE') || r.includes('CHOP') || r.includes('MEAN')) return 'regime-range';
  if (r.includes('VOL') || r.includes('ANOM') || r.includes('CHAOS')) return 'regime-vol';
  return 'regime-other';
}}

const PAPER_PORTS = {{
  BTCUSDT: {paper_base_port},
  ETHUSDT: {paper_eth_port},
  SOLUSDT: {paper_sol_port},
  SUIUSDT: {paper_sui_port},
  LINKUSDT: {paper_link_port},
  BNBUSDT: {paper_bnb_port},
}};

function selectPaperSymbol(sym) {{
  selectedPaperSymbol = sym;
  document.querySelectorAll('#paper-subtabs .subtab-btn').forEach(btn => {{
    btn.classList.toggle('active', btn.dataset.sym === sym);
  }});
  const iframe = document.getElementById('iframe-paper');
  if (iframe) {{
    const port = PAPER_PORTS[sym] || {paper_base_port};
    iframe.src = `http://127.0.0.1:${{port}}/`;
  }}
}}

const BACKTEST_PORTS = {{
  BTCUSDT: {bt_base_port},
  ETHUSDT: {bt_eth_port},
  SOLUSDT: {bt_sol_port},
  SUIUSDT: {bt_sui_port},
  LINKUSDT: {bt_link_port},
  BNBUSDT: {bt_bnb_port},
}};

function selectBacktestSymbol(sym) {{
  selectedBacktestSymbol = sym;
  document.querySelectorAll('#backtest-subtabs .subtab-btn').forEach(btn => {{
    btn.classList.toggle('active', btn.dataset.sym === sym);
  }});
  const iframe = document.getElementById('iframe-backtest');
  if (iframe) {{
    const port = BACKTEST_PORTS[sym] || {bt_base_port};
    iframe.src = `http://127.0.0.1:${{port}}/`;
  }}
}}

function renderScreenerTable() {{
  const selected = document.getElementById('symbol-selector').value;
  const tbody = document.getElementById('screener-tbody');
  const rows = selected === 'ALL'
    ? screenerRows
    : screenerRows.filter(item => item.row.symbol === selected);
  tbody.innerHTML = rows.map(item => {{
    const r = item.row;
    const isPending = r.status === 'pending';
    const pnlVal = Number(r.net_pnl || 0);
    const pnlPctVal = Number(r.pnl_pct || 0);
    const pnlSign = pnlVal >= 0 ? '+' : '-';
    const pnlPctSign = pnlPctVal >= 0 ? '+' : '';
    const pnlColor = isPending ? 'var(--muted)' : (pnlVal >= 0 ? '#34d399' : '#fca5a5');
    const pnlPctColor = isPending ? 'var(--muted)' : (pnlPctVal >= 0 ? '#34d399' : '#fca5a5');
    const cls = selected !== 'ALL' && r.symbol === selected ? 'selected-row' : '';
    const regimeCell = isPending
      ? `<span class="regime-badge regime-other">Pending real backtest</span>`
      : `<span class="regime-badge ${{regimeBadgeClass(r.jepa_regime)}}">${{r.jepa_regime}}</span>`;
    return `<tr class="${{cls}}">
      <td>#${{item.rank}}</td>
      <td style="font-weight:700;">${{r.symbol}}</td>
      <td>${{regimeCell}}</td>
      <td>${{Number(r.leverage || 11).toFixed(1)}}x</td>
      <td>$${{Number(r.starting_balance || 300).toFixed(2)}}</td>
      <td>$${{Number(r.equity || 300).toFixed(2)}}</td>
      <td style="color:${{pnlColor}};font-weight:600;">${{pnlSign}}$${{Math.abs(pnlVal).toFixed(2)}}</td>
      <td style="color:${{pnlPctColor}};font-weight:600;">${{pnlPctSign}}${{pnlPctVal.toFixed(2)}}%</td>
      <td>${{Number(r.trades || 0)}}</td>
      <td>${{isPending ? '—' : Number(r.win_rate || 0).toFixed(1) + '%'}}</td>
      <td>${{isPending ? '—' : Number(r.max_drawdown || 0).toFixed(2) + '%'}}</td>
    </tr>`;
  }}).join('');
}}

async function loadScreener() {{
  const statusEl = document.getElementById('screener-status');
  statusEl.textContent = 'Fetching /api/screener...';
  try {{
    const res = await fetch('/api/screener', {{ cache: 'no-store' }});
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    screenerRows = data.map((row, idx) => ({{ rank: idx + 1, row }}));
    statusEl.textContent = `Updated ${{screenerRows.length}} symbols at ${{new Date().toLocaleTimeString()}}`;
    renderScreenerTable();
  }} catch (err) {{
    statusEl.textContent = 'Failed to load /api/screener: ' + err.message;
  }}
}}

window.addEventListener('DOMContentLoaded', () => {{
  loadScreener();
}});

function switchTab(name) {{
  document.querySelectorAll('.tab-btn').forEach(btn => {{
    btn.classList.toggle('active', btn.dataset.tab === name);
  }});
  document.querySelectorAll('.pane').forEach(pane => {{
    pane.classList.toggle('active', pane.id === 'pane-' + name);
  }});
  if (name === 'screener' && screenerRows.length === 0) {{
    loadScreener();
  }}
}}
</script>
</body>
</html>
"##,
        ver = APP_VERSION,
        jepa_regime = probe.regime,
        latent_dim = probe.cfg.latent_dim,
        paper_base_port = PAPER_BASE_PORT,
        paper_eth_port = PAPER_BASE_PORT + 1,
        paper_sol_port = PAPER_BASE_PORT + 2,
        paper_sui_port = PAPER_BASE_PORT + 3,
        paper_link_port = PAPER_BASE_PORT + 4,
        paper_bnb_port = PAPER_BASE_PORT + 5,
        paper_end_port = PAPER_BASE_PORT + (SUPPORTED_SYMBOLS.len() as u16) - 1,
        bt_base_port = BACKTESTER_BASE_PORT,
        bt_eth_port = BACKTESTER_BASE_PORT + 1,
        bt_sol_port = BACKTESTER_BASE_PORT + 2,
        bt_sui_port = BACKTESTER_BASE_PORT + 3,
        bt_link_port = BACKTESTER_BASE_PORT + 4,
        bt_bnb_port = BACKTESTER_BASE_PORT + 5,
        bt_end_port = BACKTESTER_BASE_PORT + (SUPPORTED_SYMBOLS.len() as u16) - 1,
        paper_only = tr_data::PAPER_ONLY,
        uncertainty = probe.uncertainty,
        pred_err = probe.prediction_error,
    )
}

fn load_real_screener_rows(default_capital: f64, default_leverage: f64) -> Vec<serde_json::Value> {
    let symbols_root = tr_data::runtime_dir().join("symbols");
    let mut rows: Vec<(bool, f64, serde_json::Value)> = Vec::with_capacity(SUPPORTED_SYMBOLS.len());

    for sym in SUPPORTED_SYMBOLS {
        let report_path = symbols_root
            .join(sym)
            .join("latest_backtest_report.json");

        let parsed = std::fs::read_to_string(&report_path)
            .ok()
            .and_then(|txt| serde_json::from_str::<serde_json::Value>(&txt).ok());

        let row_opt = parsed.as_ref().and_then(|root| {
            let report = root.get("report").unwrap_or(root);
            let result = report.get("combined_long_short")?.get("result")?;
            let equity = result.get("ending_equity")?.as_f64()?;
            let starting_balance = report
                .get("config")
                .and_then(|c| c.get("capital"))
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(default_capital);
            let pnl_pct = result
                .get("total_return_pct")
                .and_then(|v| v.as_f64())
                .unwrap_or_else(|| ((equity - starting_balance) / starting_balance) * 100.0);
            let net_pnl = equity - starting_balance;
            let trades = result
                .get("total_trades")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let win_rate = result
                .get("win_rate")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let max_drawdown = result
                .get("max_drawdown")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);

            let jepa_regime = root
                .get("jepa_analysis")
                .and_then(|j| j.get("regime_counts"))
                .and_then(|rc| rc.as_object())
                .and_then(|map| {
                    map.iter()
                        .filter_map(|(k, v)| v.as_u64().map(|cnt| (k.as_str(), cnt)))
                        .max_by_key(|&(_, cnt)| cnt)
                        .map(|(k, _)| k.to_string())
                })
                .unwrap_or_else(|| "Active".to_string());

            Some((
                pnl_pct,
                serde_json::json!({
                    "symbol": sym,
                    "status": "ready",
                    "jepa_regime": jepa_regime,
                    "leverage": default_leverage,
                    "starting_balance": starting_balance,
                    "equity": equity,
                    "net_pnl": net_pnl,
                    "pnl_pct": pnl_pct,
                    "trades": trades,
                    "win_rate": win_rate,
                    "max_drawdown": max_drawdown,
                }),
            ))
        });

        if let Some((pnl_pct, val)) = row_opt {
            rows.push((true, pnl_pct, val));
        } else {
            rows.push((
                false,
                f64::NEG_INFINITY,
                serde_json::json!({
                    "symbol": sym,
                    "status": "pending",
                    "jepa_regime": "Pending real backtest",
                    "leverage": default_leverage,
                    "starting_balance": default_capital,
                    "equity": default_capital,
                    "net_pnl": 0.0,
                    "pnl_pct": 0.0,
                    "trades": 0,
                    "win_rate": 0.0,
                    "max_drawdown": 0.0,
                }),
            ));
        }
    }

    rows.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
    });

    rows.into_iter().map(|(_, _, v)| v).collect()
}

fn handle_hub_connection(mut stream: TcpStream, html: &str, status_json: &str) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let mut buf = [0u8; 2048];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let req = String::from_utf8_lossy(&buf[..n]);
    let mut first_line = req.lines().next().unwrap_or("").split_whitespace();
    let method = first_line.next().unwrap_or("");
    let raw_path = first_line.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or("/");

    let (status_line, content_type, body): (&str, &str, String) =
        if method != "GET" && method != "HEAD" {
            (
                "405 Method Not Allowed",
                "application/json; charset=utf-8",
                r#"{"error":"method not allowed"}"#.to_string(),
            )
        } else {
            match path {
                "/" | "/index.html" => ("200 OK", "text/html; charset=utf-8", html.to_string()),
                "/api/status" | "/status" | "/health" => (
                    "200 OK",
                    "application/json; charset=utf-8",
                    status_json.to_string(),
                ),
                "/api/screener" => {
                    let mut capital = DEFAULT_CAPITAL;
                    let mut leverage = DEFAULT_LEVERAGE;
                    if let Some(query) = raw_path.split('?').nth(1) {
                        for pair in query.split('&') {
                            if let Some((k, v)) = pair.split_once('=') {
                                match k {
                                    "capital" => {
                                        if let Ok(c) = v.parse::<f64>() {
                                            if c.is_finite() && c > 0.0 {
                                                capital = c;
                                            }
                                        }
                                    }
                                    "leverage" => {
                                        if let Ok(l) = v.parse::<f64>() {
                                            if l.is_finite() {
                                                leverage = l.clamp(1.0, 50.0);
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    let screened = load_real_screener_rows(capital, leverage);
                    match serde_json::to_string(&screened) {
                        Ok(json) => ("200 OK", "application/json; charset=utf-8", json),
                        Err(err) => (
                            "500 Internal Server Error",
                            "application/json; charset=utf-8",
                            serde_json::json!({"error": err.to_string()}).to_string(),
                        ),
                    }
                }
                _ => (
                    "404 Not Found",
                    "application/json; charset=utf-8",
                    r#"{"error":"not found"}"#.to_string(),
                ),
            }
        };

    let response_body = if method == "HEAD" { "" } else { body.as_str() };
    let response = format!(
        "HTTP/1.1 {status_line}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n\
         {response_body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

fn run_unified_bot() -> ExitCode {
    let probe = probe_jepa();
    let hub_html: Arc<str> = Arc::from(build_hub_html(&probe));
    let paper_bots_map: serde_json::Map<String, serde_json::Value> = SUPPORTED_SYMBOLS
        .iter()
        .enumerate()
        .map(|(idx, sym)| {
            let port = PAPER_BASE_PORT + idx as u16;
            (
                (*sym).to_string(),
                serde_json::Value::String(format!("http://127.0.0.1:{port}")),
            )
        })
        .collect();
    let backtesters_map: serde_json::Map<String, serde_json::Value> = SUPPORTED_SYMBOLS
        .iter()
        .enumerate()
        .map(|(idx, sym)| {
            let port = BACKTESTER_BASE_PORT + idx as u16;
            (
                (*sym).to_string(),
                serde_json::Value::String(format!("http://127.0.0.1:{port}")),
            )
        })
        .collect();
    let status_json: Arc<str> = Arc::from(
        serde_json::json!({
            "app": DISPLAY_NAME,
            "version": APP_VERSION,
            "hub": format!("http://{HUB_ADDR}"),
            "paper_bots": paper_bots_map,
            "backtesters": backtesters_map,
            "live_mode": "DISARMED",
            "paper_only": tr_data::PAPER_ONLY,
            "jepa": {
                "active": true,
                "deep_jepa_active": probe.deep_jepa_active,
                "model_type": if probe.deep_jepa_active { "DeepNeuralJepa-PureRust-v1" } else { "RustJepa-PathSignature" },
                "regime": probe.regime,
                "latent_dim": if probe.deep_jepa_active { DEEP_JEPA_LATENT_DIM } else { probe.cfg.latent_dim },
                "uncertainty": (probe.uncertainty * 10_000.0).round() / 10_000.0,
                "prediction_error": (probe.prediction_error * 10_000.0).round() / 10_000.0,
                "anomaly_score": (probe.deep_jepa_anomaly_score * 10_000.0).round() / 10_000.0,
                "anomaly_alert": probe.deep_jepa_anomaly_alert
            }
        })
        .to_string(),
    );

    // 1. Spawn 6 isolated Paper Trader Bot instances (one per symbol in SUPPORTED_SYMBOLS)
    //    on ports 8790..=8795 with isolated state directories under ~/.bybit-btc-strategy-lab/symbols/<SYM>.
    //    Share a single bounded Tokio runtime across all 6 bots to avoid 6x worker-thread pools
    //    and per-thread allocator arena bloat.
    let symbols_root = tr_data::runtime_dir().join("symbols");
    let paper_symbols_root = symbols_root.clone();
    thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .max_blocking_threads(8)
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(err) => {
                eprintln!("[paper_bots] failed to initialize shared async runtime: {err}");
                return;
            }
        };
        rt.block_on(async move {
            let mut handles = Vec::with_capacity(SUPPORTED_SYMBOLS.len());
            for (idx, sym) in SUPPORTED_SYMBOLS.iter().enumerate() {
                let symbol = (*sym).to_string();
                let port = PAPER_BASE_PORT + idx as u16;
                let config_root = paper_symbols_root.join(&symbol);
                handles.push(tokio::spawn(async move {
                    if let Err(err) = paper_bot::run_from_args(vec![
                        "--symbol".into(),
                        symbol.clone(),
                        "--config-root".into(),
                        config_root.to_string_lossy().into_owned(),
                        "--port".into(),
                        port.to_string(),
                    ])
                    .await
                    {
                        eprintln!("[paper_bot:{symbol}] exited with error: {err}");
                    }
                }));
            }
            for handle in handles {
                let _ = handle.await;
            }
        });
    });

    // 2. Spawn 6 isolated Standalone Backtester & JEPA Portal instances (one per symbol)
    //    on ports 8800..=8805 sharing each symbol's isolated directory under ~/.bybit-btc-strategy-lab/symbols/<SYM>.
    for (idx, sym) in SUPPORTED_SYMBOLS.iter().enumerate() {
        let symbol = (*sym).to_string();
        let addr = format!("127.0.0.1:{}", BACKTESTER_BASE_PORT + idx as u16);
        let config_root = symbols_root.join(&symbol);
        thread::spawn(move || {
            if let Err(err) = standalone_backtester::run_from_args(vec![
                "--symbol".into(),
                symbol.clone(),
                "--config-root".into(),
                config_root.to_string_lossy().into_owned(),
                "--addr".into(),
                addr,
            ]) {
                eprintln!("[backtester:{symbol}] exited with error: {err:#}");
            }
        });
    }

    // 3. Bind the zero-dependency Unified Single-Bot Hub Portal on 127.0.0.1:8787.
    let listener = match TcpListener::bind(HUB_ADDR) {
        Ok(l) => l,
        Err(err) => {
            eprintln!("failed to bind Unified Hub Portal on http://{HUB_ADDR}: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!("BYBIT-JEPA-MULTITOKEN-TRADER Unified Multi-Token Bot");
    println!("  Unified Hub : http://{HUB_ADDR}");
    for (idx, sym) in SUPPORTED_SYMBOLS.iter().enumerate() {
        let port = PAPER_BASE_PORT + idx as u16;
        println!("  Paper Bot   : http://127.0.0.1:{port} ({sym})");
    }
    for (idx, sym) in SUPPORTED_SYMBOLS.iter().enumerate() {
        let port = BACKTESTER_BASE_PORT + idx as u16;
        println!("  Backtester  : http://127.0.0.1:{port} ({sym})");
    }
    println!("  Live Mode   : DISARMED (safety-gated)");

    let active_hub_requests = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        match stream {
            Ok(mut stream) => {
                if active_hub_requests.fetch_add(1, Ordering::AcqRel) >= 64 {
                    active_hub_requests.fetch_sub(1, Ordering::AcqRel);
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                    let body = r#"{"error":"too many concurrent requests"}"#;
                    let resp = format!(
                        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                    continue;
                }
                let html = Arc::clone(&hub_html);
                let status = Arc::clone(&status_json);
                let active = Arc::clone(&active_hub_requests);
                thread::spawn(move || {
                    struct Guard(Arc<AtomicUsize>);
                    impl Drop for Guard {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                    let _guard = Guard(active);
                    handle_hub_connection(stream, &html, &status);
                });
            }
            Err(err) => {
                eprintln!("[hub] accept error: {err}");
            }
        }
    }

    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        return run_unified_bot();
    };
    let rest: Vec<String> = args.collect();

    match cmd.as_str() {
        "run" => run_unified_bot(),
        "-h" | "--help" | "help" => {
            print_help();
            ExitCode::SUCCESS
        }
        "-V" | "--version" | "version" => {
            print_version();
            ExitCode::SUCCESS
        }
        "backtest" => match standalone_backtester::run_from_args(rest) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("backtest error: {err:#}");
                ExitCode::FAILURE
            }
        },
        "paper" => {
            let rt = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(err) => {
                    eprintln!("failed to initialize async runtime: {err}");
                    return ExitCode::FAILURE;
                }
            };
            match rt.block_on(paper_bot::run_from_args(rest)) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("paper trader error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        "deterministic" => match deterministic_backtest::run_from_args(rest) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("deterministic backtest error: {err}");
                ExitCode::FAILURE
            }
        },
        "screen" => run_screen(rest),
        "train-jepa" => run_train_jepa(rest),
        "jepa" => run_jepa_status(),
        "live" => {
            eprintln!("SAFETY GATE BLOCKED: Live trading is strictly disabled by default.");
            eprintln!("Live exchange order submission is gated off in this unified binary.");
            eprintln!("Use `bybit-btc-trader` (unified bot), `bybit-btc-trader paper`, or `bybit-btc-trader backtest` instead.");
            ExitCode::from(1)
        }
        other => {
            eprintln!("unknown command: {other}\n");
            print_help();
            ExitCode::from(2)
        }
    }
}
