//! Multi-symbol JEPA + Replay Screener Engine.
//!
//! Evaluates supported Bybit perpetual symbols (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`,
//! `SUIUSDT`, `LINKUSDT`, `BNBUSDT`) using `JepaEngine` and `ReplayEngine` with
//! `MomentumProbeStrategy`, ranking them by a composite `fit_score`.

use serde::Serialize;
use tr_core::Bar;

use crate::engines::jepa::JepaEngine;
use crate::engines::replay::{MomentumProbeStrategy, ReplayEngine};

/// Supported Bybit perpetual symbols for multi-symbol screening.
pub const SUPPORTED_SYMBOLS: [&str; 6] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "LINKUSDT", "BNBUSDT",
];

/// Candle interval in seconds (30m = 1800s).
pub const CANDLE_INTERVAL_SECS: i64 = 1800;

/// Strictly 5 days of 30m candles (`5 * 24 * 2 = 240`).
pub const FIVE_DAY_30M_BARS: usize = 240;

/// Warmup window in 30m bars (8 hours default small warmup).
pub const WARMUP_BARS: usize = 16;

/// Maximum allowed warmup window in 30m bars (72 hours max = `72 * 2 = 144`).
pub const MAX_WARMUP_BARS: usize = 144;

/// Clamp any warmup bar count to the 72-hour maximum (`MAX_WARMUP_BARS = 144`).
pub const fn clamp_warmup_bars(bars: usize) -> usize {
    if bars > MAX_WARMUP_BARS {
        MAX_WARMUP_BARS
    } else {
        bars
    }
}

/// Default screening leverage (11.0x).
pub const DEFAULT_LEVERAGE: f64 = 11.0;

/// Default starting capital/balance in USDT (300.0).
pub const DEFAULT_CAPITAL: f64 = 300.0;

/// Composite evaluation of a single symbol across JEPA regime detection and replay.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SymbolEvaluation {
    pub symbol: String,
    pub jepa_regime: String,
    pub leverage: f64,
    pub uncertainty: f64,
    pub prediction_error: f64,
    pub bars_evaluated: usize,
    pub trades: u64,
    pub starting_balance: f64,
    pub final_equity: f64,
    pub realized_pnl: f64,
    pub pnl_pct: f64,
    pub total_fees: f64,
    pub rejected_by_risk: u64,
    pub fit_score: f64,
}

/// Evaluate a single symbol's bar series with `JepaEngine` + `ReplayEngine` at default 1.0x leverage.
pub fn evaluate_symbol(
    symbol: &str,
    bars: &[Bar],
    initial_balance: f64,
    fee_rate: f64,
) -> SymbolEvaluation {
    evaluate_symbol_with_leverage(symbol, bars, initial_balance, fee_rate, 1.0)
}

/// Evaluate a single symbol's bar series with `JepaEngine` + `ReplayEngine` at the given leverage.
///
/// The composite `fit_score` rewards higher percentage return, lower JEPA
/// uncertainty, and clean risk-gate compliance (fewer rejections).
pub fn evaluate_symbol_with_leverage(
    symbol: &str,
    bars: &[Bar],
    initial_balance: f64,
    fee_rate: f64,
    leverage: f64,
) -> SymbolEvaluation {
    let snapshots = JepaEngine::default().evaluate_series(bars);
    let (jepa_regime, uncertainty, prediction_error) = match snapshots.last() {
        Some(snap) => (snap.regime.clone(), snap.uncertainty, snap.prediction_error),
        None => ("UNKNOWN".to_string(), 1.0, 0.0),
    };

    let mut strategy = MomentumProbeStrategy::default();
    let summary =
        ReplayEngine::run_with_leverage(bars, &mut strategy, initial_balance, fee_rate, leverage);

    let return_pct = if initial_balance > 0.0 {
        ((summary.final_equity - initial_balance) / initial_balance) * 100.0
    } else {
        0.0
    };
    let pnl_pct = if initial_balance > 0.0 {
        summary.realized_pnl / initial_balance * 100.0
    } else {
        0.0
    };
    let uncertainty_bonus = (1.0 - uncertainty.clamp(0.0, 1.0)) * 25.0;
    let risk_penalty = (summary.rejected_by_risk as f64) * 1.5;
    let fit_score = return_pct + uncertainty_bonus - risk_penalty;

    SymbolEvaluation {
        symbol: symbol.to_string(),
        jepa_regime,
        leverage: summary.leverage,
        uncertainty,
        prediction_error,
        bars_evaluated: summary.bars_processed,
        trades: summary.trades,
        starting_balance: initial_balance,
        final_equity: summary.final_equity,
        realized_pnl: summary.realized_pnl,
        pnl_pct,
        total_fees: summary.total_fees,
        rejected_by_risk: summary.rejected_by_risk,
        fit_score,
    }
}

/// Generate a deterministic, realistic per-symbol OHLCV probe series.
///
/// Prices are anchored near realistic market levels (`BTCUSDT` ~95k, `ETHUSDT` ~3.4k,
/// `SOLUSDT` ~190, `SUIUSDT` ~4.2, `LINKUSDT` ~24, `BNBUSDT` ~690) with distinct
/// drift and volatility profiles so offline screening and unit tests work cleanly
/// without network access.
#[cfg(test)]
pub fn synthetic_probe_bars(symbol: &str, count: usize) -> Vec<Bar> {
    let (base_price, drift_bps, vol_bps, wave_amp_bps, base_volume): (f64, f64, f64, f64, f64) =
        match symbol {
            "BTCUSDT" => (95_000.0, 18.0, 35.0, 12.0, 420.0),
            "ETHUSDT" => (3_400.0, 14.0, 45.0, 18.0, 1_800.0),
            "SOLUSDT" => (190.0, 24.0, 65.0, 25.0, 8_500.0),
            "SUIUSDT" => (4.2, 28.0, 80.0, 30.0, 120_000.0),
            "LINKUSDT" => (24.0, 12.0, 50.0, 20.0, 22_000.0),
            "BNBUSDT" => (690.0, 10.0, 30.0, 10.0, 3_200.0),
            _ => (100.0, 10.0, 40.0, 15.0, 1_000.0),
        };

    let base_ts: i64 = 1_700_000_000;
    let mut bars = Vec::with_capacity(count);
    let mut prev_close = base_price;
    let pivot = (count / 2).max(1);

    for i in 0..count {
        let phase = (i as f64) * 0.25;
        let leg_sign = if i < pivot { 1.0 } else { -0.65 };
        let step_return =
            (drift_bps * leg_sign + wave_amp_bps * phase.sin()) / 10_000.0;
        let open = prev_close;
        let close = (open * (1.0 + step_return)).max(1e-6);
        let spread = open * (vol_bps / 10_000.0) * (0.6 + 0.4 * phase.cos().abs());
        let high = open.max(close) + spread;
        let low = (open.min(close) - spread).max(1e-6);
        let volume = base_volume * (1.0 + 0.15 * (i as f64 % 12.0) / 12.0);
        let ts = base_ts + (i as i64) * CANDLE_INTERVAL_SECS;

        bars.push(Bar::new(ts, open, high, low, close, volume));
        prev_close = close;
    }

    bars
}

/// Screen all 6 [`SUPPORTED_SYMBOLS`] using deterministic 5d x 30m probe bars at default 11.0x leverage
/// and return evaluations sorted by `fit_score` descending.
#[cfg(test)]
pub fn screen_supported_symbols(initial_balance: f64, fee_rate: f64) -> Vec<SymbolEvaluation> {
    screen_supported_symbols_with_leverage(initial_balance, fee_rate, DEFAULT_LEVERAGE)
}

/// Screen all 6 [`SUPPORTED_SYMBOLS`] using deterministic 5d x 30m probe bars with configurable leverage
/// and return evaluations sorted by `fit_score` descending.
#[cfg(test)]
pub fn screen_supported_symbols_with_leverage(
    initial_balance: f64,
    fee_rate: f64,
    leverage: f64,
) -> Vec<SymbolEvaluation> {
    let mut results: Vec<SymbolEvaluation> = SUPPORTED_SYMBOLS
        .iter()
        .map(|&symbol| {
            let bars = synthetic_probe_bars(symbol, FIVE_DAY_30M_BARS);
            evaluate_symbol_with_leverage(symbol, &bars, initial_balance, fee_rate, leverage)
        })
        .collect();

    results.sort_by(|a, b| {
        b.fit_score
            .total_cmp(&a.fit_score)
            .then_with(|| a.symbol.cmp(&b.symbol))
    });
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screen_evaluates_all_six_symbols_sorted_descending_and_deterministic() {
        let first = screen_supported_symbols(10_000.0, 0.0005);
        let second = screen_supported_symbols(10_000.0, 0.0005);

        assert_eq!(first, second, "screening must be strictly deterministic");
        assert_eq!(first.len(), SUPPORTED_SYMBOLS.len());

        for sym in SUPPORTED_SYMBOLS {
            assert!(
                first.iter().any(|e| e.symbol == sym),
                "missing evaluation for {sym}"
            );
        }

        for pair in first.windows(2) {
            assert!(
                pair[0].fit_score >= pair[1].fit_score,
                "results must be sorted descending by fit_score: {} ({}) < {} ({})",
                pair[0].symbol,
                pair[0].fit_score,
                pair[1].symbol,
                pair[1].fit_score
            );
        }

        for eval in &first {
            assert_eq!(eval.bars_evaluated, FIVE_DAY_30M_BARS);
            assert_eq!(eval.bars_evaluated, 240);
            assert_eq!(WARMUP_BARS, 16);
            assert_eq!(MAX_WARMUP_BARS, 144);
            assert_eq!(clamp_warmup_bars(200), MAX_WARMUP_BARS);
            assert_eq!(clamp_warmup_bars(WARMUP_BARS), WARMUP_BARS);
            assert!((eval.leverage - 11.0).abs() < 1e-9, "default leverage must be 11.0x");
            assert!((eval.starting_balance - 10_000.0).abs() < 1e-9);
            assert!((eval.pnl_pct - (eval.realized_pnl / 10_000.0 * 100.0)).abs() < 1e-9);
            assert!(eval.fit_score.is_finite());
            assert!(eval.final_equity.is_finite() && eval.final_equity > 0.0);
        }
    }

    #[test]
    fn synthetic_probe_bars_match_realistic_price_scales_and_30m_spacing() {
        let expected_anchors = [
            ("BTCUSDT", 95_000.0),
            ("ETHUSDT", 3_400.0),
            ("SOLUSDT", 190.0),
            ("SUIUSDT", 4.2),
            ("LINKUSDT", 24.0),
            ("BNBUSDT", 690.0),
        ];

        for (symbol, anchor) in expected_anchors {
            let bars = synthetic_probe_bars(symbol, FIVE_DAY_30M_BARS);
            assert_eq!(bars.len(), 240);
            let first_open = bars[0].open;
            assert!(
                (first_open - anchor).abs() / anchor < 1e-9,
                "{symbol} should open at anchor {anchor}, got {first_open}"
            );
            for pair in bars.windows(2) {
                assert_eq!(
                    pair[1].ts - pair[0].ts,
                    CANDLE_INTERVAL_SECS,
                    "{symbol} bars must be spaced by 1800s (30m)"
                );
            }
        }
    }

    #[test]
    fn all_six_symbols_replay_5d_30m_at_11x_from_300_with_exact_accounting() {
        let starting_balance = DEFAULT_CAPITAL;
        assert!((starting_balance - 300.0).abs() < 1e-12);
        let leverage = DEFAULT_LEVERAGE;
        assert!((leverage - 11.0).abs() < 1e-12);
        let fee_rate = 0.00055;

        for &symbol in &SUPPORTED_SYMBOLS {
            let bars = synthetic_probe_bars(symbol, FIVE_DAY_30M_BARS);
            assert_eq!(bars.len(), 240, "{symbol} must have 240 30m bars (5 days)");

            let eval = evaluate_symbol_with_leverage(
                symbol,
                &bars,
                starting_balance,
                fee_rate,
                leverage,
            );

            assert_eq!(eval.symbol, symbol);
            assert_eq!(eval.bars_evaluated, FIVE_DAY_30M_BARS);
            assert!((eval.leverage - 11.0).abs() < 1e-9);
            assert!((eval.starting_balance - 300.0).abs() < 1e-9);
            assert!(eval.uncertainty.is_finite(), "{symbol} uncertainty not finite");
            assert!(
                eval.prediction_error.is_finite(),
                "{symbol} prediction_error not finite"
            );
            assert!(
                (eval.final_equity - (300.0 + eval.realized_pnl)).abs() < 1e-6,
                "{symbol} equity invariant failed: final_equity={} vs 300.0 + realized_pnl={}",
                eval.final_equity,
                300.0 + eval.realized_pnl
            );
            assert!(
                (eval.pnl_pct - (eval.realized_pnl / 300.0 * 100.0)).abs() < 1e-6,
                "{symbol} pnl_pct invariant failed: pnl_pct={} vs expected={}",
                eval.pnl_pct,
                eval.realized_pnl / 300.0 * 100.0
            );
        }
    }

    #[test]
    fn multi_symbol_jepa_and_live_broker_gate_cover_all_six_symbols() {
        use crate::engines::execution::{ExecutionEngine, LiveBrokerGate, Side};
        use crate::engines::jepa::MultiSymbolJepaEngine;
        use crate::rust_jepa::RustJepaConfig;

        let mut jepa = MultiSymbolJepaEngine::new(RustJepaConfig::default());

        for &symbol in &SUPPORTED_SYMBOLS {
            let bars = synthetic_probe_bars(symbol, FIVE_DAY_30M_BARS);
            let first_bar = bars[0].clone();

            for bar in bars {
                let snap = jepa
                    .on_bar(symbol, bar)
                    .unwrap_or_else(|| panic!("expected JEPA snapshot for {symbol}"));
                assert!(snap.uncertainty.is_finite(), "{symbol} uncertainty not finite");
                assert!(
                    snap.prediction_error.is_finite(),
                    "{symbol} prediction_error not finite"
                );
            }

            let mut live_exec =
                ExecutionEngine::with_leverage(LiveBrokerGate, DEFAULT_CAPITAL, DEFAULT_LEVERAGE);
            assert_eq!(live_exec.mode_name(), "live-gated");
            let err = live_exec
                .open_position(Side::Long, first_bar.close, first_bar.ts)
                .expect_err(&format!("LiveBrokerGate must refuse orders for {symbol}"));
            assert!(
                err.contains("LIVE_DISABLED"),
                "unexpected error for {symbol}: {err}"
            );
            assert_eq!(live_exec.account().trades, 0);
            assert_eq!(live_exec.account().position_side, None);
        }

        assert_eq!(jepa.symbol_count(), SUPPORTED_SYMBOLS.len());
        let snapshots = jepa.snapshot_all();
        assert_eq!(snapshots.len(), SUPPORTED_SYMBOLS.len());
        for &symbol in &SUPPORTED_SYMBOLS {
            let snap = snapshots
                .get(symbol)
                .unwrap_or_else(|| panic!("missing JEPA snapshot for {symbol}"));
            assert!(snap.uncertainty.is_finite());
            assert!(snap.prediction_error.is_finite());
            assert_eq!(snap.bar_count, FIVE_DAY_30M_BARS);
        }
    }
}
