//! Unified Single-Port Portal Engine.
//!
//! Exposes a canonical JSON status snapshot of all 5 unified engines with live
//! execution explicitly reported as `DISARMED`.

use serde_json::json;

/// Return a JSON summary of all 5 unified engines.
pub fn unified_engines_status_json() -> String {
    json!({
        "app": "BYBIT-JEPA-MULTITOKEN-TRADER",
        "engines": {
            "execution": {
                "status": "ready",
                "mode": "paper_and_backtest",
                "broker": "BacktestBroker / PaperBroker"
            },
            "risk": {
                "status": "ready",
                "trend_gate": "enabled",
                "drawdown_guard": "enabled"
            },
            "jepa": {
                "status": "ready",
                "model": "pure_rust_path_signature_jepa",
                "window_cap": crate::engines::jepa::JEPA_MAX_WINDOW
            },
            "replay": {
                "status": "ready",
                "pipeline": "JepaEngine -> RiskEngine -> ExecutionEngine<BacktestBroker>"
            },
            "portal": {
                "status": "ready",
                "architecture": "single_port_unified"
            }
        },
        "live_mode": "DISARMED",
        "supported_symbols": crate::engines::screener::SUPPORTED_SYMBOLS
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_json_reports_all_five_engines_and_disarmed_live_mode() {
        let raw = unified_engines_status_json();
        let parsed: serde_json::Value =
            serde_json::from_str(&raw).expect("status json should be valid JSON");
        assert_eq!(parsed["live_mode"], "DISARMED");
        assert_eq!(
            parsed["supported_symbols"],
            json!(["BTCUSDT", "ETHUSDT", "SOLUSDT", "SUIUSDT", "LINKUSDT", "BNBUSDT"])
        );
        for key in ["execution", "risk", "jepa", "replay", "portal"] {
            assert_eq!(
                parsed["engines"][key]["status"], "ready",
                "engine {key} should be ready"
            );
        }
    }
}
