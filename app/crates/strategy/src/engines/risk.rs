//! Unified risk and trend-gate engine.

use serde::Serialize;

use super::execution::{AccountState, Side};

/// Directional trend classification used for hard trend gating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TrendGate {
    Uptrend,
    Downtrend,
    Neutral,
}

/// Risk limits and trend-gating configuration.
#[derive(Debug, Clone, Serialize)]
pub struct RiskConfig {
    pub max_allocation: f64,
    pub max_drawdown_pct: f64,
    pub enforce_trend_gates: bool,
}

impl Default for RiskConfig {
    fn default() -> Self {
        Self {
            max_allocation: 0.95,
            max_drawdown_pct: 20.0,
            enforce_trend_gates: true,
        }
    }
}

/// Outcome of a pre-trade risk evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum RiskDecision {
    Approved,
    Rejected(String),
}

/// Evaluates hard trend, allocation, and drawdown gates before order execution.
#[derive(Debug, Clone, Default)]
pub struct RiskEngine {
    pub config: RiskConfig,
}

impl RiskEngine {
    pub fn new(config: RiskConfig) -> Self {
        Self { config }
    }

    /// Evaluates whether a proposed trade is permitted under all hard risk gates.
    pub fn approve(
        &self,
        side: Side,
        trend: TrendGate,
        account: &AccountState,
        requested_alloc: f64,
    ) -> RiskDecision {
        if self.config.enforce_trend_gates {
            match (side, trend) {
                (Side::Long, TrendGate::Downtrend) => {
                    return RiskDecision::Rejected("no-long-in-downtrend gate".into());
                }
                (Side::Short, TrendGate::Uptrend) => {
                    return RiskDecision::Rejected("no-short-in-uptrend gate".into());
                }
                _ => {}
            }
        }

        if requested_alloc > self.config.max_allocation {
            return RiskDecision::Rejected("exceeds 95% max allocation".into());
        }

        let drawdown_pct = if account.peak_equity > 0.0 {
            ((account.peak_equity - account.equity) / account.peak_equity) * 100.0
        } else {
            0.0
        };
        if drawdown_pct >= self.config.max_drawdown_pct {
            return RiskDecision::Rejected("max drawdown kill-switch triggered".into());
        }

        RiskDecision::Approved
    }

    /// Weak Candle Guard: blocks entries on dead-range chop (<0.15% range),
    /// doji/indecision candles (body < 40% of range), or wrong-direction signal candles.
    pub fn check_weak_candle_guard(
        side: Side,
        open: f64,
        high: f64,
        low: f64,
        close: f64,
    ) -> RiskDecision {
        if !open.is_finite()
            || !high.is_finite()
            || !low.is_finite()
            || !close.is_finite()
            || close <= 0.0
        {
            return RiskDecision::Rejected("weak-candle guard: invalid OHLC".into());
        }
        let range = (high - low).max(0.0);
        if range / close < 0.0015 {
            return RiskDecision::Rejected(
                "weak-candle guard: dead-range chop (<0.15% range)".into(),
            );
        }
        let body = (close - open).abs();
        let body_ratio = body / range;
        if body_ratio < 0.40 {
            return RiskDecision::Rejected(format!(
                "weak-candle guard: weak doji body ({:.0}% < 40% of range)",
                body_ratio * 100.0
            ));
        }
        match side {
            Side::Long if close <= open => RiskDecision::Rejected(
                "weak-candle guard: long entry blocked on bearish candle".into(),
            ),
            Side::Short if close >= open => RiskDecision::Rejected(
                "weak-candle guard: short entry blocked on bullish candle".into(),
            ),
            _ => RiskDecision::Approved,
        }
    }

    /// Volume Guard: requires entry bar volume to be at least 80% of average
    /// volume when `avg_volume > 0.0`.
    pub fn check_volume_guard(volume: f64, avg_volume: f64) -> RiskDecision {
        if !volume.is_finite() || !avg_volume.is_finite() || volume < 0.0 || avg_volume < 0.0 {
            return RiskDecision::Rejected("volume guard: invalid volume data".into());
        }
        if avg_volume > 0.0 && volume < 0.80 * avg_volume {
            return RiskDecision::Rejected(format!(
                "volume guard: low relative volume ({:.0}% < 80% of avg)",
                (volume / avg_volume) * 100.0
            ));
        }
        RiskDecision::Approved
    }

    /// JEPA Anomaly Guard: blocks entries when JEPA reports a high latent
    /// surprise / structural break anomaly alert.
    pub fn check_jepa_guard(anomaly_alert: bool, regime: &str) -> RiskDecision {
        if anomaly_alert {
            return RiskDecision::Rejected(format!(
                "jepa guard: anomaly alert active in regime {regime}"
            ));
        }
        RiskDecision::Approved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weak_candle_guard_blocks_doji_dead_range_and_wrong_direction() {
        // Dead-range chop (< 0.15%): 50 / 50000 = 0.10% -> Rejected
        assert!(matches!(
            RiskEngine::check_weak_candle_guard(Side::Long, 50000.0, 50040.0, 49990.0, 50035.0),
            RiskDecision::Rejected(_)
        ));
        // Doji / weak body (< 40% of range): body=350, range=1000 -> 35% -> Rejected
        assert!(matches!(
            RiskEngine::check_weak_candle_guard(Side::Long, 50000.0, 50500.0, 49500.0, 50350.0),
            RiskDecision::Rejected(_)
        ));
        // Wrong direction (short on bullish candle)
        assert!(matches!(
            RiskEngine::check_weak_candle_guard(Side::Short, 50000.0, 50500.0, 49950.0, 50400.0),
            RiskDecision::Rejected(_)
        ));
        // Strong directional bullish candle for Long -> Approved
        assert_eq!(
            RiskEngine::check_weak_candle_guard(Side::Long, 50000.0, 50500.0, 49950.0, 50400.0),
            RiskDecision::Approved
        );
        // Strong directional bearish candle for Short -> Approved
        assert_eq!(
            RiskEngine::check_weak_candle_guard(Side::Short, 50400.0, 50450.0, 49900.0, 50000.0),
            RiskDecision::Approved
        );
    }

    #[test]
    fn volume_guard_enforces_80_pct_floor() {
        assert!(matches!(
            RiskEngine::check_volume_guard(79.0, 100.0),
            RiskDecision::Rejected(_)
        ));
        assert_eq!(
            RiskEngine::check_volume_guard(80.0, 100.0),
            RiskDecision::Approved
        );
        assert_eq!(
            RiskEngine::check_volume_guard(150.0, 100.0),
            RiskDecision::Approved
        );
        assert_eq!(
            RiskEngine::check_volume_guard(0.0, 0.0),
            RiskDecision::Approved
        );
    }

    #[test]
    fn jepa_guard_blocks_anomaly_alert() {
        assert!(matches!(
            RiskEngine::check_jepa_guard(true, "HIGH_VOL"),
            RiskDecision::Rejected(_)
        ));
        assert_eq!(
            RiskEngine::check_jepa_guard(false, "TREND_UP"),
            RiskDecision::Approved
        );
    }

    fn sample_account(equity: f64, peak_equity: f64) -> AccountState {
        AccountState {
            balance: equity,
            equity,
            peak_equity,
            leverage: 1.0,
            locked_margin: 0.0,
            unrealized_pnl: 0.0,
            position_side: None,
            position_qty: 0.0,
            entry_price: 0.0,
            bankruptcy_price: 0.0,
            liquidation_price: 0.0,
            est_close_fee_reserved: 0.0,
            realized_pnl: 0.0,
            gross_realized_pnl: 0.0,
            net_realized_pnl: 0.0,
            total_fees: 0.0,
            trades: 0,
            liquidations: 0,
        }
    }

    #[test]
    fn test_hard_gate_no_long_in_downtrend() {
        let engine = RiskEngine::default();
        let account = sample_account(10_000.0, 10_000.0);
        let decision = engine.approve(Side::Long, TrendGate::Downtrend, &account, 0.95);
        assert_eq!(
            decision,
            RiskDecision::Rejected("no-long-in-downtrend gate".into())
        );
    }

    #[test]
    fn test_hard_gate_no_short_in_uptrend() {
        let engine = RiskEngine::default();
        let account = sample_account(10_000.0, 10_000.0);
        let decision = engine.approve(Side::Short, TrendGate::Uptrend, &account, 0.95);
        assert_eq!(
            decision,
            RiskDecision::Rejected("no-short-in-uptrend gate".into())
        );
    }

    #[test]
    fn test_hard_gate_max_allocation() {
        let engine = RiskEngine::default();
        let account = sample_account(10_000.0, 10_000.0);
        let decision = engine.approve(Side::Long, TrendGate::Uptrend, &account, 0.96);
        assert_eq!(
            decision,
            RiskDecision::Rejected("exceeds 95% max allocation".into())
        );
    }

    #[test]
    fn test_hard_gate_max_drawdown_kill_switch() {
        let engine = RiskEngine::default();
        let account = sample_account(8_000.0, 10_000.0); // 20.0% drawdown
        let decision = engine.approve(Side::Long, TrendGate::Uptrend, &account, 0.95);
        assert_eq!(
            decision,
            RiskDecision::Rejected("max drawdown kill-switch triggered".into())
        );
    }

    #[test]
    fn test_valid_approvals() {
        let engine = RiskEngine::default();
        let account = sample_account(9_000.0, 10_000.0); // 10.0% drawdown (< 20%)

        assert_eq!(
            engine.approve(Side::Long, TrendGate::Uptrend, &account, 0.95),
            RiskDecision::Approved
        );
        assert_eq!(
            engine.approve(Side::Long, TrendGate::Neutral, &account, 0.50),
            RiskDecision::Approved
        );
        assert_eq!(
            engine.approve(Side::Short, TrendGate::Downtrend, &account, 0.95),
            RiskDecision::Approved
        );
        assert_eq!(
            engine.approve(Side::Short, TrendGate::Neutral, &account, 0.50),
            RiskDecision::Approved
        );
    }
}
