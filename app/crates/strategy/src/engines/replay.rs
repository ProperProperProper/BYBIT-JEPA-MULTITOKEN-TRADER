//! Unified Replay Engine.
//!
//! Runs `JepaEngine` + `RiskEngine` + `ExecutionEngine<BacktestBroker>` in one
//! deterministic bar-by-bar loop for any `Strategy` implementation.

use serde::Serialize;
use tr_core::Bar;

use crate::engines::execution::{BacktestBroker, ExecutionEngine, Side};
use crate::engines::jepa::{JepaEngine, JepaSnapshot};
use crate::engines::risk::{RiskConfig, RiskDecision, RiskEngine, TrendGate};

/// Strategy interface executed by [`ReplayEngine`].
pub trait Strategy {
    fn name(&self) -> &'static str;
    fn on_bar(&mut self, bar: &Bar, jepa: Option<&JepaSnapshot>) -> Option<Side>;
}

/// Summary metrics produced by [`ReplayEngine::run`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReplaySummary {
    pub strategy: String,
    pub leverage: f64,
    pub bars_processed: usize,
    pub trades: u64,
    pub liquidations: u64,
    pub final_equity: f64,
    pub realized_pnl: f64,
    pub total_fees: f64,
    pub rejected_by_risk: u64,
}

/// Unified bar-by-bar replay engine.
pub struct ReplayEngine;

impl ReplayEngine {
    /// Run a deterministic replay combining `JepaEngine`, `RiskEngine`, and
    /// `ExecutionEngine<BacktestBroker>` at default 1.0x leverage.
    pub fn run<S: Strategy>(
        bars: &[Bar],
        strategy: &mut S,
        initial_balance: f64,
        fee_rate: f64,
    ) -> ReplaySummary {
        Self::run_with_leverage(bars, strategy, initial_balance, fee_rate, 1.0)
    }

    /// Run a deterministic replay combining `JepaEngine`, `RiskEngine`, and
    /// `ExecutionEngine<BacktestBroker>` with configurable isolated-margin leverage (`1.0..=50.0`).
    pub fn run_with_leverage<S: Strategy>(
        bars: &[Bar],
        strategy: &mut S,
        initial_balance: f64,
        fee_rate: f64,
        leverage: f64,
    ) -> ReplaySummary {
        let mut jepa = JepaEngine::default();
        let risk = RiskEngine::new(RiskConfig::default());
        let mut exec = ExecutionEngine::with_leverage(
            BacktestBroker {
                fee_rate,
                slippage_bps: 0.0,
            },
            initial_balance,
            leverage,
        );
        let mut rejected_by_risk: u64 = 0;

        for bar in bars {
            exec.check_liquidation(bar);
            let snap = jepa.on_bar(bar.clone());
            exec.mark_to_market(bar.close);

            let trend = match snap.as_ref().map(|s| s.regime.as_str()) {
                Some("TREND_UP") => TrendGate::Uptrend,
                Some("TREND_DOWN") => TrendGate::Downtrend,
                _ => TrendGate::Neutral,
            };

            if let Some(desired_side) = strategy.on_bar(bar, snap.as_ref()) {
                if let Some(current_side) = exec.account().position_side {
                    if current_side != desired_side {
                        let _ = exec.close_position(bar.close, bar.ts);
                    }
                }

                if exec.account().position_side.is_none() {
                    let weak_guard = RiskEngine::check_weak_candle_guard(
                        desired_side,
                        bar.open,
                        bar.high,
                        bar.low,
                        bar.close,
                    );
                    let jepa_guard = match snap.as_ref() {
                        Some(s) => RiskEngine::check_jepa_guard(s.anomaly_alert, &s.regime),
                        None => RiskDecision::Approved,
                    };
                    match (
                        weak_guard,
                        jepa_guard,
                        risk.approve(desired_side, trend, exec.account(), 0.95),
                    ) {
                        (
                            RiskDecision::Approved,
                            RiskDecision::Approved,
                            RiskDecision::Approved,
                        ) => {
                            let _ = exec.open_position(desired_side, bar.close, bar.ts);
                        }
                        _ => {
                            rejected_by_risk += 1;
                        }
                    }
                }
            }
        }

        if let Some(last) = bars.last() {
            if exec.account().position_side.is_some() {
                let _ = exec.close_position(last.close, last.ts);
            }
        }

        let acct = exec.account();
        ReplaySummary {
            strategy: strategy.name().to_string(),
            leverage: acct.leverage,
            bars_processed: bars.len(),
            trades: acct.trades,
            liquidations: acct.liquidations,
            final_equity: acct.equity,
            realized_pnl: acct.realized_pnl,
            total_fees: acct.total_fees,
            rejected_by_risk,
        }
    }
}

/// Built-in momentum probe strategy gated by JEPA regime snapshots.
#[derive(Debug, Default)]
pub struct MomentumProbeStrategy {
    prev_close: Option<f64>,
}

impl Strategy for MomentumProbeStrategy {
    fn name(&self) -> &'static str {
        "momentum_probe"
    }

    fn on_bar(&mut self, bar: &Bar, jepa: Option<&JepaSnapshot>) -> Option<Side> {
        let signal = match (self.prev_close, jepa) {
            (Some(prev), Some(snap)) if !snap.anomaly_alert => {
                if snap.regime == "TREND_UP" && bar.close > prev {
                    Some(Side::Long)
                } else if snap.regime == "TREND_DOWN" && bar.close < prev {
                    Some(Side::Short)
                } else {
                    None
                }
            }
            _ => None,
        };
        self.prev_close = Some(bar.close);
        signal
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_two_leg_bars() -> Vec<Bar> {
        let mut bars = Vec::with_capacity(96);
        let mut price = 50_000.0;
        for i in 0..96 {
            let delta = if i < 48 { 160.0 } else { -160.0 };
            price += delta;
            let vol = 120.0 + (i as f64) * 1.5;
            let (open, high, low) = if delta >= 0.0 {
                (price - 100.0, price + 20.0, price - 110.0)
            } else {
                (price + 100.0, price + 110.0, price - 20.0)
            };
            bars.push(Bar::new((i as i64) * 300, open, high, low, price, vol));
        }
        bars
    }

    #[test]
    fn replay_is_deterministic_and_executes_trades() {
        let bars = make_two_leg_bars();

        let mut s1 = MomentumProbeStrategy::default();
        let mut s2 = MomentumProbeStrategy::default();

        let r1 = ReplayEngine::run(&bars, &mut s1, 10_000.0, 0.0005);
        let r2 = ReplayEngine::run(&bars, &mut s2, 10_000.0, 0.0005);

        assert_eq!(r1, r2, "replay must be strictly deterministic");
        assert_eq!(r1.strategy, "momentum_probe");
        assert_eq!(r1.bars_processed, bars.len());
        assert!(r1.trades >= 1, "expected at least one completed trade");
        assert!(r1.final_equity.is_finite() && r1.final_equity > 0.0);
        assert!(r1.total_fees > 0.0);
    }
}
