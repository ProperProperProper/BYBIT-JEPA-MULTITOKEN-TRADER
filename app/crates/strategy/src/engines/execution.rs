//! Unified execution engine for backtest, paper, and gated-off live modes.

use serde::{Deserialize, Serialize};
use tr_core::Bar;

/// Bybit Tier 1 Maintenance Margin Rate (0.5%) for USDT Linear Perpetuals.
pub const BYBIT_TIER1_MMR: f64 = 0.005;

/// Exact Bybit isolated-margin bankruptcy price.
pub fn bankruptcy_price(side: Side, entry: f64, lev: f64) -> f64 {
    match side {
        Side::Long => entry * (1.0 - 1.0 / lev),
        Side::Short => entry * (1.0 + 1.0 / lev),
    }
}

/// Exact Bybit isolated-margin liquidation price.
pub fn liquidation_price(side: Side, entry: f64, lev: f64, mmr: f64) -> f64 {
    match side {
        Side::Long => entry * (1.0 - 1.0 / lev + mmr),
        Side::Short => entry * (1.0 + 1.0 / lev - mmr),
    }
}

/// Position or order direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Side {
    Long,
    Short,
}

/// Standardized order request submitted to a [`BrokerAdapter`].
#[derive(Debug, Clone, Serialize)]
pub struct OrderRequest {
    pub side: Side,
    pub price: f64,
    pub qty: f64,
    pub timestamp: i64,
}

/// Standardized execution fill returned by a [`BrokerAdapter`].
#[derive(Debug, Clone, Serialize)]
pub struct Fill {
    pub side: Side,
    pub fill_price: f64,
    pub qty: f64,
    pub fee: f64,
    pub timestamp: i64,
}

/// Unified account and position state tracked by [`ExecutionEngine`].
#[derive(Debug, Clone, Serialize)]
pub struct AccountState {
    pub balance: f64,
    pub equity: f64,
    pub peak_equity: f64,
    pub leverage: f64,
    pub locked_margin: f64,
    pub unrealized_pnl: f64,
    pub position_side: Option<Side>,
    pub position_qty: f64,
    pub entry_price: f64,
    pub bankruptcy_price: f64,
    pub liquidation_price: f64,
    pub est_close_fee_reserved: f64,
    pub realized_pnl: f64,
    pub gross_realized_pnl: f64,
    pub net_realized_pnl: f64,
    pub total_fees: f64,
    pub trades: u64,
    pub liquidations: u64,
}

/// Adapter abstraction across backtest, paper, and gated live execution modes.
pub trait BrokerAdapter {
    fn mode_name(&self) -> &'static str;
    fn fee_rate(&self) -> f64 {
        0.0
    }
    fn submit_order(&mut self, req: OrderRequest) -> Result<Fill, String>;
}

fn simulate_fill(req: OrderRequest, fee_rate: f64, slippage_bps: f64) -> Result<Fill, String> {
    if !req.price.is_finite() || req.price <= 0.0 {
        return Err("invalid order price".into());
    }
    if !req.qty.is_finite() || req.qty <= 0.0 {
        return Err("invalid order quantity".into());
    }

    let slip = slippage_bps / 10_000.0;
    let fill_price = match req.side {
        Side::Long => req.price * (1.0 + slip),
        Side::Short => req.price * (1.0 - slip),
    };
    let fee = fill_price * req.qty * fee_rate;

    Ok(Fill {
        side: req.side,
        fill_price,
        qty: req.qty,
        fee,
        timestamp: req.timestamp,
    })
}

/// Deterministic simulated broker for historical backtests.
#[derive(Debug, Clone, Copy)]
pub struct BacktestBroker {
    pub fee_rate: f64,
    pub slippage_bps: f64,
}

impl BrokerAdapter for BacktestBroker {
    fn mode_name(&self) -> &'static str {
        "backtest"
    }

    fn fee_rate(&self) -> f64 {
        self.fee_rate
    }

    fn submit_order(&mut self, req: OrderRequest) -> Result<Fill, String> {
        simulate_fill(req, self.fee_rate, self.slippage_bps)
    }
}

/// Simulated broker for real-time paper trading.
#[derive(Debug, Clone, Copy)]
pub struct PaperBroker {
    pub fee_rate: f64,
    pub slippage_bps: f64,
}

impl BrokerAdapter for PaperBroker {
    fn mode_name(&self) -> &'static str {
        "paper"
    }

    fn fee_rate(&self) -> f64 {
        self.fee_rate
    }

    fn submit_order(&mut self, req: OrderRequest) -> Result<Fill, String> {
        simulate_fill(req, self.fee_rate, self.slippage_bps)
    }
}

/// Safety-gated live broker stub that always refuses order submission.
#[derive(Debug, Clone, Copy, Default)]
pub struct LiveBrokerGate;

impl BrokerAdapter for LiveBrokerGate {
    fn mode_name(&self) -> &'static str {
        "live-gated"
    }

    fn submit_order(&mut self, _req: OrderRequest) -> Result<Fill, String> {
        Err("LIVE_DISABLED: live exchange execution is gated off by safety policy".into())
    }
}

/// Unified execution engine managing sizing, fills, fees, and mark-to-market equity
/// using Bybit linear USDT-M isolated-margin perpetual accounting.
pub struct ExecutionEngine<B: BrokerAdapter> {
    broker: B,
    account: AccountState,
    entry_fee_paid: f64,
}

impl<B: BrokerAdapter> ExecutionEngine<B> {
    /// Creates a new execution engine with the given broker, starting balance, and default 1x leverage.
    pub fn new(broker: B, initial_balance: f64) -> Self {
        Self::with_leverage(broker, initial_balance, 1.0)
    }

    /// Creates a new execution engine with the given broker, starting balance, and leverage (clamped `1.0..=50.0`).
    pub fn with_leverage(broker: B, initial_balance: f64, leverage: f64) -> Self {
        let clamped_leverage = if leverage.is_finite() {
            leverage.clamp(1.0, 50.0)
        } else {
            1.0
        };
        Self {
            broker,
            account: AccountState {
                balance: initial_balance,
                equity: initial_balance,
                peak_equity: initial_balance,
                leverage: clamped_leverage,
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
            },
            entry_fee_paid: 0.0,
        }
    }

    /// Returns the current account state.
    pub fn account(&self) -> &AccountState {
        &self.account
    }

    /// Returns the active broker mode name.
    pub fn mode_name(&self) -> &'static str {
        self.broker.mode_name()
    }

    /// Computes capped isolated margin using Bybit's exact Order Cost formula
    /// (strictly <= 95% of available balance and leaving room for open + estimated close fees).
    fn compute_isolated_margin(&self, side: Side) -> f64 {
        let available = self.account.balance;
        if !available.is_finite() || available <= 0.0 {
            return 0.0;
        }
        let lev = self.account.leverage;
        let fee_rate = self.broker.fee_rate().max(0.0);
        let open_fee_factor = lev * fee_rate;
        let close_fee_factor = match side {
            Side::Long => (lev - 1.0).max(0.0) * fee_rate,
            Side::Short => (lev + 1.0) * fee_rate,
        };
        let max_margin = available / (1.0 + open_fee_factor + close_fee_factor);
        (available * 0.95).min(max_margin).max(0.0)
    }

    /// Computes order quantity using strictly 95% of available balance (capped for fees) times leverage.
    pub fn size_order_95pct(&self, price: f64) -> f64 {
        if !price.is_finite() || price <= 0.0 {
            return 0.0;
        }
        let margin = self.compute_isolated_margin(Side::Long);
        if margin <= 0.0 {
            return 0.0;
        }
        (margin * self.account.leverage) / price
    }

    /// Opens a new isolated-margin position sized at 95% of available balance
    /// using Bybit's exact Order Cost reservation (margin + entry fee + estimated close fee).
    pub fn open_position(&mut self, side: Side, price: f64, timestamp: i64) -> Result<Fill, String> {
        if self.account.position_side.is_some() {
            return Err("position already open".into());
        }

        let available = self.account.balance;
        let lev = self.account.leverage;
        let fee_rate = self.broker.fee_rate().max(0.0);
        let mut margin = self.compute_isolated_margin(side);
        let notional = margin * lev;
        let qty = if price.is_finite() && price > 0.0 && margin > 0.0 {
            notional / price
        } else {
            0.0
        };
        if qty <= 0.0 {
            return Err("insufficient balance or invalid price".into());
        }

        let fill = self.broker.submit_order(OrderRequest {
            side,
            price,
            qty,
            timestamp,
        })?;

        let bp = bankruptcy_price(side, fill.fill_price, lev);
        let lp = liquidation_price(side, fill.fill_price, lev, BYBIT_TIER1_MMR);
        let entry_fee = fill.fee;
        let mut est_close_fee = fill.qty * bp * fee_rate;

        if margin + entry_fee + est_close_fee > available {
            margin = (available - entry_fee - est_close_fee).max(0.0);
            if margin + entry_fee + est_close_fee > available {
                est_close_fee = (available - margin - entry_fee).max(0.0);
            }
        }

        self.account.balance = (available - margin - entry_fee - est_close_fee).max(0.0);
        self.account.locked_margin = margin;
        self.account.bankruptcy_price = bp;
        self.account.liquidation_price = lp;
        self.account.est_close_fee_reserved = est_close_fee;
        self.entry_fee_paid = entry_fee;
        self.account.total_fees += entry_fee;
        self.account.position_side = Some(side);
        self.account.position_qty = fill.qty;
        self.account.entry_price = fill.fill_price;
        self.mark_to_market(fill.fill_price);

        Ok(fill)
    }

    /// Checks whether the current open position is liquidated intra-bar against `bar.low` / `bar.high`.
    /// If triggered, liquidates at `bankruptcy_price`, consuming locked margin and reserved close fee.
    pub fn check_liquidation(&mut self, bar: &Bar) -> bool {
        let Some(pos_side) = self.account.position_side else {
            return false;
        };

        let triggered = match pos_side {
            Side::Long => bar.low <= self.account.liquidation_price,
            Side::Short => bar.high >= self.account.liquidation_price,
        };
        if !triggered {
            return false;
        }

        let bp = self.account.bankruptcy_price;
        let gross_pnl = match pos_side {
            Side::Long => (bp - self.account.entry_price) * self.account.position_qty,
            Side::Short => (self.account.entry_price - bp) * self.account.position_qty,
        };
        let net_trade_pnl = -(self.account.locked_margin
            + self.account.est_close_fee_reserved
            + self.entry_fee_paid);

        self.account.realized_pnl += net_trade_pnl;
        self.account.net_realized_pnl += net_trade_pnl;
        self.account.gross_realized_pnl += gross_pnl;
        self.account.total_fees += self.account.est_close_fee_reserved;
        self.account.liquidations += 1;
        self.account.trades += 1;
        self.account.position_side = None;
        self.account.position_qty = 0.0;
        self.account.entry_price = 0.0;
        self.account.bankruptcy_price = 0.0;
        self.account.liquidation_price = 0.0;
        self.account.locked_margin = 0.0;
        self.account.est_close_fee_reserved = 0.0;
        self.account.unrealized_pnl = 0.0;
        self.entry_fee_paid = 0.0;
        self.account.equity = self.account.balance;

        true
    }

    /// Closes the currently open position, releasing reserved close fee and realizing NET PnL.
    pub fn close_position(&mut self, price: f64, timestamp: i64) -> Result<Option<Fill>, String> {
        let Some(pos_side) = self.account.position_side else {
            return Ok(None);
        };

        let close_side = match pos_side {
            Side::Long => Side::Short,
            Side::Short => Side::Long,
        };

        let fill = self.broker.submit_order(OrderRequest {
            side: close_side,
            price,
            qty: self.account.position_qty,
            timestamp,
        })?;

        let gross_pnl = match pos_side {
            Side::Long => (fill.fill_price - self.account.entry_price) * fill.qty,
            Side::Short => (self.account.entry_price - fill.fill_price) * fill.qty,
        };
        let exit_fee = fill.fee;

        // Release est_close_fee_reserved when settling actual exit_fee.
        let returned = (self.account.locked_margin
            + self.account.est_close_fee_reserved
            + gross_pnl
            - exit_fee)
            .max(0.0);
        let net_trade_pnl = returned
            - self.account.locked_margin
            - self.account.est_close_fee_reserved
            - self.entry_fee_paid;

        self.account.balance += returned;
        self.account.realized_pnl += net_trade_pnl;
        self.account.net_realized_pnl += net_trade_pnl;
        self.account.gross_realized_pnl += gross_pnl;
        self.account.total_fees += exit_fee;
        self.account.trades += 1;
        self.account.position_side = None;
        self.account.position_qty = 0.0;
        self.account.entry_price = 0.0;
        self.account.bankruptcy_price = 0.0;
        self.account.liquidation_price = 0.0;
        self.account.locked_margin = 0.0;
        self.account.est_close_fee_reserved = 0.0;
        self.account.unrealized_pnl = 0.0;
        self.entry_fee_paid = 0.0;
        self.account.equity = self.account.balance;
        if self.account.equity > self.account.peak_equity {
            self.account.peak_equity = self.account.equity;
        }

        Ok(Some(fill))
    }

    /// Updates mark-to-market unrealized PnL, equity, and peak equity for the current market price.
    pub fn mark_to_market(&mut self, price: f64) {
        let unrealized = match self.account.position_side {
            Some(Side::Long) => (price - self.account.entry_price) * self.account.position_qty,
            Some(Side::Short) => (self.account.entry_price - price) * self.account.position_qty,
            None => 0.0,
        };
        self.account.unrealized_pnl = unrealized;
        self.account.equity = (self.account.balance
            + self.account.locked_margin
            + self.account.est_close_fee_reserved
            + unrealized)
            .max(0.0);
        if self.account.equity > self.account.peak_equity {
            self.account.peak_equity = self.account.equity;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_size_order_95pct() {
        let broker = BacktestBroker {
            fee_rate: 0.0005,
            slippage_bps: 0.0,
        };
        let engine = ExecutionEngine::new(broker, 10_000.0);
        let qty = engine.size_order_95pct(50_000.0);
        assert!((qty - 0.19).abs() < 1e-12);
        assert_eq!(engine.size_order_95pct(0.0), 0.0);
    }

    #[test]
    fn test_fee_and_pnl_accounting_long_and_short() {
        let broker = PaperBroker {
            fee_rate: 0.001,
            slippage_bps: 0.0,
        };
        let initial_balance = 10_000.0;
        let mut engine = ExecutionEngine::new(broker, initial_balance);

        // Open long at 100.0 -> margin = 9500.0, qty = 95.0, entry fee = 9.5
        // balance = 10000 - 9500 - 9.5 = 490.5, locked_margin = 9500.0
        let entry = engine.open_position(Side::Long, 100.0, 1_000).unwrap();
        assert!((entry.qty - 95.0).abs() < 1e-9);
        assert!((entry.fee - 9.5).abs() < 1e-9);
        assert!((engine.account().balance - 490.5).abs() < 1e-9);
        assert!((engine.account().locked_margin - 9_500.0).abs() < 1e-9);
        assert!((engine.account().unrealized_pnl - 0.0).abs() < 1e-9);
        assert!((engine.account().equity - 9_990.5).abs() < 1e-9);

        // Mark to market at 110.0 -> unrealized = +950.0, equity = 490.5 + 9500 + 950 = 10940.5
        engine.mark_to_market(110.0);
        assert!((engine.account().unrealized_pnl - 950.0).abs() < 1e-9);
        assert!((engine.account().equity - 10_940.5).abs() < 1e-9);
        assert!((engine.account().peak_equity - 10_940.5).abs() < 1e-9);

        // Close at 110.0 -> gross = +950.0, exit fee = 10.45
        // returned = 9500 + 950 - 10.45 = 10439.55
        // net_trade_pnl = 10439.55 - 9500 - 9.5 = 930.05 (net of BOTH entry & exit fees!)
        let exit = engine.close_position(110.0, 2_000).unwrap().unwrap();
        assert_eq!(exit.side, Side::Short);
        assert!((exit.fee - 10.45).abs() < 1e-9);
        assert!((engine.account().gross_realized_pnl - 950.0).abs() < 1e-9);
        assert!((engine.account().realized_pnl - 930.05).abs() < 1e-9);
        assert!((engine.account().net_realized_pnl - 930.05).abs() < 1e-9);
        assert!((engine.account().total_fees - 19.95).abs() < 1e-9);
        assert!((engine.account().balance - 10_930.05).abs() < 1e-9);
        assert!((engine.account().equity - (initial_balance + engine.account().realized_pnl)).abs() < 1e-6);
        assert_eq!(engine.account().trades, 1);
        assert_eq!(engine.account().position_side, None);
        assert_eq!(engine.account().locked_margin, 0.0);
        assert_eq!(engine.account().unrealized_pnl, 0.0);
    }

    #[test]
    fn test_exact_accounting_invariants_across_leverages_long_and_short() {
        let initial_balance = 1_000.0;
        let fee_rate = 0.0006;

        for &lev in &[1.0, 5.0, 10.0] {
            for &side in &[Side::Long, Side::Short] {
                let broker = BacktestBroker {
                    fee_rate,
                    slippage_bps: 0.0,
                };
                let mut engine = ExecutionEngine::with_leverage(broker, initial_balance, lev);
                assert!((engine.account().leverage - lev).abs() < 1e-12);

                let entry_px = 50_000.0;
                let mark_px = match side {
                    Side::Long => 51_500.0,
                    Side::Short => 48_500.0,
                };
                let exit_px = match side {
                    Side::Long => 52_000.0,
                    Side::Short => 48_000.0,
                };

                let entry = engine.open_position(side, entry_px, 1_000).unwrap();
                assert!(engine.account().balance >= 0.0, "balance must never go negative");
                assert!(engine.account().locked_margin > 0.0);

                engine.mark_to_market(mark_px);
                let expected_unrealized = match side {
                    Side::Long => (mark_px - entry.fill_price) * entry.qty,
                    Side::Short => (entry.fill_price - mark_px) * entry.qty,
                };
                assert!(
                    (engine.account().unrealized_pnl - expected_unrealized).abs() < 1e-6,
                    "unrealized_pnl mismatch at {lev}x {side:?}"
                );
                let expected_open_equity = (engine.account().balance
                    + engine.account().locked_margin
                    + engine.account().est_close_fee_reserved
                    + engine.account().unrealized_pnl)
                    .max(0.0);
                assert!(
                    (engine.account().equity - expected_open_equity).abs() < 1e-6,
                    "open equity invariant violated at {lev}x {side:?}"
                );

                let _ = engine.close_position(exit_px, 2_000).unwrap().unwrap();
                let acct = engine.account();
                assert_eq!(acct.position_side, None);
                assert_eq!(acct.locked_margin, 0.0);
                assert_eq!(acct.unrealized_pnl, 0.0);
                assert!(
                    (acct.equity - (initial_balance + acct.realized_pnl)).abs() < 1e-6,
                    "flat equity invariant violated at {lev}x {side:?}: equity={} vs initial+realized={}",
                    acct.equity,
                    initial_balance + acct.realized_pnl
                );
                assert!((acct.realized_pnl - acct.net_realized_pnl).abs() < 1e-12);
                assert!(
                    (acct.gross_realized_pnl - acct.total_fees - acct.realized_pnl).abs() < 1e-6,
                    "gross - fees must equal net realized_pnl when not liquidated"
                );
            }
        }
    }

    #[test]
    fn test_isolated_margin_liquidation_floor_and_high_leverage_fee_cap() {
        let initial_balance = 1_000.0;
        let broker = BacktestBroker {
            fee_rate: 0.002,
            slippage_bps: 0.0,
        };
        let mut engine = ExecutionEngine::with_leverage(broker, initial_balance, 50.0);
        assert_eq!(engine.account().leverage, 50.0);

        let _ = engine.open_position(Side::Long, 100.0, 1_000).unwrap();
        assert!(engine.account().balance >= 0.0, "balance must never go negative at 50x");

        // Catastrophic -20% drop at 50x -> isolated margin floor caps loss at locked_margin
        let _ = engine.close_position(80.0, 2_000).unwrap().unwrap();
        let acct = engine.account();
        assert!(acct.balance >= 0.0);
        assert!((acct.equity - (initial_balance + acct.realized_pnl)).abs() < 1e-6);
    }

    #[test]
    fn test_11x_intra_bar_liquidation_exact_accounting() {
        let initial_balance = 10_000.0;
        let broker = BacktestBroker {
            fee_rate: 0.00055,
            slippage_bps: 0.0,
        };
        let mut engine = ExecutionEngine::with_leverage(broker, initial_balance, 11.0);

        let _ = engine.open_position(Side::Long, 100_000.0, 1_000).unwrap();
        let expected_liq = 100_000.0 * (1.0 - 1.0 / 11.0 + BYBIT_TIER1_MMR);
        assert!(
            (engine.account().liquidation_price - expected_liq).abs() < 1e-6,
            "expected liq ~91409.09, got {}",
            engine.account().liquidation_price
        );
        assert!(engine.account().balance >= 0.0);
        assert!(engine.account().est_close_fee_reserved > 0.0);

        // Wicked down to $91,000 (< $91,409.09) even though bar closes at $102,000
        let wick_bar = Bar::new(2_000, 99_500.0, 102_500.0, 91_000.0, 102_000.0, 500.0);
        assert!(
            engine.check_liquidation(&wick_bar),
            "11x long at $100,000 must be liquidated when bar.low=$91,000"
        );

        let acct = engine.account();
        assert_eq!(acct.position_side, None);
        assert_eq!(acct.liquidations, 1);
        assert_eq!(acct.trades, 1);
        assert_eq!(acct.locked_margin, 0.0);
        assert_eq!(acct.est_close_fee_reserved, 0.0);
        assert!(acct.balance >= 0.0);
        assert!(
            (acct.equity - (initial_balance + acct.realized_pnl)).abs() < 1e-6,
            "flat equity invariant violated after liquidation: equity={} vs initial+realized={}",
            acct.equity,
            initial_balance + acct.realized_pnl
        );
    }

    #[test]
    fn test_live_broker_gate_refuses_orders() {
        let mut engine = ExecutionEngine::new(LiveBrokerGate, 10_000.0);
        assert_eq!(engine.mode_name(), "live-gated");
        let err = engine.open_position(Side::Long, 50_000.0, 1_000).unwrap_err();
        assert_eq!(
            err,
            "LIVE_DISABLED: live exchange execution is gated off by safety policy"
        );
        assert_eq!(engine.account().position_side, None);
        assert_eq!(engine.account().trades, 0);
    }
}
