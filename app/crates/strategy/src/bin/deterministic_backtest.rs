//! Offline, reproducible entry point for the canonical replay contract.
//!
//! With no arguments this binary runs a checked-in-in-code deterministic
//! fixture. `--input` accepts a JSON replay document and `--config` accepts a
//! JSON `StrategySpec` that overrides the document's spec. Neither path makes
//! network calls or reads the clock.

use std::{env, fs, path::Path};

use serde::{Deserialize, Serialize};
use tr_core::Bar;
use tr_strategy::{
    AlternativeGridParams, ReplayRange, ReplayResult, StrategySpec, canonical_replay,
};

const DEFAULT_CAPITAL: f64 = 1_000.0;
const DEFAULT_ALLOCATION: f64 = 0.95;
const DEFAULT_SLIPPAGE_BPS: f64 = 2.0;
const DEFAULT_COMMISSION: f64 = 0.0006;

#[derive(Debug, Deserialize)]
struct ReplayDocument {
    #[serde(default = "default_symbol")]
    symbol: String,
    candles: Vec<Bar>,
    #[serde(default)]
    spec: Option<StrategySpec>,
    #[serde(default = "default_capital")]
    capital: f64,
    #[serde(default = "default_allocation")]
    allocation: f64,
    #[serde(default = "default_slippage_bps")]
    slippage_bps: f64,
    #[serde(default = "default_commission")]
    commission: f64,
    #[serde(default)]
    score_start: Option<usize>,
    #[serde(default)]
    score_end: Option<usize>,
    #[serde(default)]
    activation_ts: Option<i64>,
}

#[derive(Debug, Serialize)]
struct OutputEnvelope<'a> {
    deterministic: bool,
    source: &'static str,
    result: &'a ReplayResult,
}

fn default_symbol() -> String {
    "BTCUSDT".to_owned()
}

const fn default_capital() -> f64 {
    DEFAULT_CAPITAL
}

const fn default_allocation() -> f64 {
    DEFAULT_ALLOCATION
}

const fn default_slippage_bps() -> f64 {
    DEFAULT_SLIPPAGE_BPS
}

const fn default_commission() -> f64 {
    DEFAULT_COMMISSION
}

fn fixture_document() -> ReplayDocument {
    let candles = (0..80)
        .map(|i| {
            let close = 100.0 + (i as f64 * 0.07).sin() * 2.0 + i as f64 * 0.03;
            Bar {
                ts: i * 1_800,
                open: close,
                high: close + 0.4,
                low: close - 0.4,
                close,
                volume: 10.0,
            }
        })
        .collect();

    ReplayDocument {
        symbol: default_symbol(),
        candles,
        spec: Some(StrategySpec::AlternativeGrid(
            AlternativeGridParams::default(),
        )),
        capital: DEFAULT_CAPITAL,
        allocation: DEFAULT_ALLOCATION,
        slippage_bps: DEFAULT_SLIPPAGE_BPS,
        commission: DEFAULT_COMMISSION,
        score_start: Some(1),
        score_end: None,
        activation_ts: None,
    }
}

fn load_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, String> {
    let contents = fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    serde_json::from_str(&contents)
        .map_err(|error| format!("cannot parse {}: {error}", path.display()))
}

fn usage() -> &'static str {
    "Usage: deterministic_backtest [--fixture | --input PATH] [--config PATH] [--output PATH]\n\n\
Defaults to the built-in deterministic fixture. Input JSON is a replay document:\n\
{\"symbol\":\"BTCUSDT\",\"candles\":[...],\"spec\":{\"AlternativeGrid\":{...}},\n\
 \"capital\":1000,\"allocation\":0.95,\"slippage_bps\":2,\"commission\":0.0006,\n\
 \"score_start\":1,\"score_end\":80,\"activation_ts\":null}\n\n\
--config accepts a StrategySpec JSON object and overrides the input spec.\n\
The result is emitted as JSON to stdout, or to --output when supplied."
}

fn parse_args_from(
    args: Vec<String>,
) -> Result<(Option<String>, Option<String>, Option<String>), String> {
    let mut input = None;
    let mut config = None;
    let mut output = None;
    let mut fixture = false;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--help" | "-h" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            "--fixture" => fixture = true,
            "--input" => {
                index += 1;
                input = Some(args.get(index).ok_or("--input requires a path")?.clone());
            }
            "--config" => {
                index += 1;
                config = Some(args.get(index).ok_or("--config requires a path")?.clone());
            }
            "--output" => {
                index += 1;
                output = Some(args.get(index).ok_or("--output requires a path")?.clone());
            }
            other => return Err(format!("unknown argument: {other}\n\n{}", usage())),
        }
        index += 1;
    }
    if fixture && input.is_some() {
        return Err("--fixture and --input are mutually exclusive".into());
    }
    Ok((input, config, output))
}

pub fn run_from_args(args: Vec<String>) -> Result<(), String> {
    let (input_path, config_path, output_path) = parse_args_from(args)?;
    let source = if input_path.is_some() {
        "input"
    } else {
        "fixture"
    };
    let mut document = match input_path {
        Some(path) => load_json(Path::new(&path))?,
        None => fixture_document(),
    };

    if let Some(path) = config_path {
        document.spec = Some(load_json(Path::new(&path))?);
    }
    let spec = document
        .spec
        .unwrap_or_else(|| StrategySpec::AlternativeGrid(AlternativeGridParams::default()));
    let score_start = document.score_start.unwrap_or(1);
    let score_end = document.score_end.unwrap_or(document.candles.len());
    let replay = canonical_replay(
        &document.symbol,
        &document.candles,
        spec,
        document.capital,
        document.allocation,
        document.slippage_bps,
        document.commission,
        ReplayRange {
            score_start,
            score_end,
            activation_ts: document.activation_ts,
        },
    )
    .map_err(|error| format!("deterministic replay failed: {error}"))?;

    let json = serde_json::to_string_pretty(&OutputEnvelope {
        deterministic: true,
        source,
        result: &replay,
    })
    .map_err(|error| format!("cannot serialize replay result: {error}"))?;
    if let Some(path) = output_path {
        fs::write(&path, &json).map_err(|error| format!("cannot write {path}: {error}"))?;
    }
    println!("{json}");
    Ok(())
}

#[allow(dead_code)]
fn main() -> Result<(), String> {
    run_from_args(env::args().skip(1).collect())
}
