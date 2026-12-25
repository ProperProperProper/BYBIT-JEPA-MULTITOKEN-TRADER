//! Standalone offline backtester portal. It never starts or controls paper_bot.
use anyhow::{Context, Result, anyhow};
use serde::Serialize;
use std::{
    env,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tr_data::BarCache;
use tr_strategy::randomized_research::RandomizedResearchBounds;
use tr_strategy::staged_research::{
    ResearchStageKind, StagedResearchConfig, StagedResearchReport,
    run_staged_research_with_seed_winner_progress_in_dir,
};

#[derive(Clone, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
enum RunState {
    Idle,
    Running {
        stage: String,
        completed: usize,
        total: usize,
    },
    Complete {
        run_id: String,
    },
    Failed {
        error: String,
    },
}
#[derive(Clone)]
struct AppState {
    state: RunState,
    report: Option<StagedResearchReport>,
    candles: Vec<tr_core::Bar>,
    jepa_analysis: Option<tr_strategy::JepaAnalysisReport>,
    strategy_bag_count: usize,
    next_run_at: Option<Instant>,
}

fn strategy_bag_path(db: &std::path::Path) -> PathBuf {
    db.parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("learned_strategies.json")
}

#[derive(Serialize)]
struct ChartCandle {
    ts: i64,
    o: f64,
    h: f64,
    l: f64,
    c: f64,
    v: f64,
    ema_fast: f64,
    ema_slow: f64,
}

#[derive(Serialize)]
struct ChartPayload {
    fast_period: usize,
    slow_period: usize,
    total_candles: usize,
    winning_candidate_id: Option<String>,
    candles: Vec<ChartCandle>,
}

fn compute_ema(closes: &[f64], period: usize) -> Vec<f64> {
    if closes.is_empty() {
        return Vec::new();
    }
    let p = period.max(1);
    let alpha = 2.0 / (p as f64 + 1.0);
    let mut out = Vec::with_capacity(closes.len());
    let mut ema = closes[0];
    out.push(ema);
    for &c in &closes[1..] {
        ema = alpha * c + (1.0 - alpha) * ema;
        out.push(ema);
    }
    out
}

fn winning_ema_periods(report: &StagedResearchReport) -> (usize, usize) {
    if let Some(cls) = report.combined_long_short.as_ref() {
        return (
            cls.long_params.safety_ema_fast,
            cls.long_params.safety_ema_slow,
        );
    }
    (12, 26)
}

fn reply<T: Serialize>(
    mut stream: TcpStream,
    status: &str,
    value: &T,
    head_only: bool,
) -> Result<()> {
    let body = serde_json::to_string(value)?;
    let out = if head_only { "" } else { body.as_str() };
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{out}",
        body.len()
    )?;
    Ok(())
}
fn html(mut stream: TcpStream, status: &str, body: &str, head_only: bool) -> Result<()> {
    let out = if head_only { "" } else { body };
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{out}",
        body.len()
    )?;
    Ok(())
}
#[derive(serde::Serialize, serde::Deserialize)]
struct PersistedBacktestState {
    report: StagedResearchReport,
    jepa_analysis: Option<tr_strategy::JepaAnalysisReport>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct BacktestHistoryEntry {
    ts: i64,
    run_id: String,
    winning_candidate_id: String,
    total_return_pct: f64,
    max_drawdown: f64,
    win_rate: f64,
    trades: usize,
}

fn persisted_report_path(config_root: &Path) -> PathBuf {
    config_root.join("latest_backtest_report.json")
}

fn history_log_path(config_root: &Path) -> PathBuf {
    config_root.join("backtest_history.jsonl")
}

fn append_history_entry(config_root: &Path, report: &StagedResearchReport) {
    let Some(cls) = report.combined_long_short.as_ref() else {
        return;
    };
    let entry = BacktestHistoryEntry {
        ts: chrono::Utc::now().timestamp(),
        run_id: report.run_id.clone(),
        winning_candidate_id: format!(
            "combined:{}+{}",
            cls.best_long_candidate_id, cls.best_short_candidate_id
        ),
        total_return_pct: cls.result.total_return_pct,
        max_drawdown: cls.result.max_drawdown,
        win_rate: cls.result.win_rate,
        trades: cls.result.trades.len(),
    };
    let path = history_log_path(config_root);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(line) = serde_json::to_string(&entry)
        && let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
    {
        let _ = writeln!(f, "{line}");
    }
}

fn load_history_entries(config_root: &Path, limit: usize) -> Vec<BacktestHistoryEntry> {
    let Ok(raw) = std::fs::read_to_string(history_log_path(config_root)) else {
        return Vec::new();
    };
    let mut entries: Vec<BacktestHistoryEntry> = raw
        .lines()
        .filter_map(|l| serde_json::from_str::<BacktestHistoryEntry>(l).ok())
        .collect();
    if entries.len() > limit {
        entries.drain(0..entries.len() - limit);
    }
    entries.reverse();
    entries
}

fn save_persisted_state(
    config_root: &Path,
    report: &StagedResearchReport,
    jepa_analysis: &Option<tr_strategy::JepaAnalysisReport>,
) {
    let path = persisted_report_path(config_root);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let payload = PersistedBacktestState {
        report: report.clone(),
        jepa_analysis: jepa_analysis.clone(),
    };
    if let Ok(json) = serde_json::to_string(&payload) {
        let _ = std::fs::write(path, json);
    }
}

fn load_persisted_state(config_root: &Path) -> Option<PersistedBacktestState> {
    let raw = std::fs::read_to_string(persisted_report_path(config_root)).ok()?;
    serde_json::from_str(&raw).ok()
}

fn load_snapshot(path: &Path, symbol: &str) -> Result<Vec<tr_core::Bar>> {
    let required = tr_strategy::ema_grid_optimizer::RESEARCH_WINDOW_35M_CANDLE_COUNT;
    let mut cache = BarCache::open(path).context("open market cache")?;
    let now = chrono::Utc::now().timestamp();
    let cached_bars = cache.load(symbol, tr_core::Timeframe::M30, required)?;
    if cached_bars.len() == required
        && cached_bars.windows(2).all(|p| p[1].ts - p[0].ts == 1800)
        && cached_bars
            .last()
            .map(|b| now - b.ts < 1800)
            .unwrap_or(false)
    {
        return Ok(cached_bars);
    }

    let rt = tokio::runtime::Runtime::new().context("create tokio runtime")?;
    let fetched = rt
        .block_on(
            tr_data::bybit::BybitClient::new()
                .fetch_recent_5m_candles_for_symbol(symbol, required),
        )
        .with_context(|| format!("fetch recent 5m {symbol} candles from Bybit"))
        .and_then(|bars_5m| {
            let candles_30m = tr_data::markets::Markets::production_candles(&bars_5m, now)
                .context("aggregate 5m candles to 30m")?;
            if candles_30m.len() < required {
                return Err(anyhow!(
                    "fetched only {} 30m candles for {symbol}, need {required}",
                    candles_30m.len()
                ));
            }
            let trailing = &candles_30m[candles_30m.len() - required..];
            cache
                .store(symbol, tr_core::Timeframe::M30, trailing)
                .with_context(|| format!("store 30m {symbol} candles into cache"))?;
            Ok(trailing.to_vec())
        });
    match fetched {
        Ok(bars) => Ok(bars),
        Err(err) => {
            if cached_bars.len() == required
                && cached_bars.windows(2).all(|p| p[1].ts - p[0].ts == 1800)
            {
                eprintln!(
                    "warning: live Bybit refresh for {symbol} failed ({err}); falling back to cached bars"
                );
                return Ok(cached_bars);
            }
            Err(err)
        }
    }
}
/// Process-wide gate ensuring at most one heavy staged backtest runs at a time
/// when multiple symbol backtesters share a single unified process.
static BACKTEST_RUN_GATE: Mutex<()> = Mutex::new(());

/// Trims heavy per-trade vectors and robustness payloads from non-finalist
/// candidates so retained `AppState` reports and persisted JSON stay compact
/// while preserving all scalar metrics, finalists, and `combined_long_short`.
fn trim_report_for_retention(report: &mut StagedResearchReport) {
    for stage in &mut report.stages {
        for cand in &mut stage.candidates {
            if !cand.selected_as_finalist {
                cand.result.trades.clear();
                cand.result.trades.shrink_to_fit();
                cand.robustness_result = None;
            }
        }
    }
    for cand in &mut report.parameter_refinements {
        if !cand.selected_as_finalist {
            cand.result.trades.clear();
            cand.result.trades.shrink_to_fit();
            cand.robustness_result = None;
        }
    }
}

fn start(state: Arc<Mutex<AppState>>, db: PathBuf, symbol: String, config_root: PathBuf) {
    let go = {
        let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(s.state, RunState::Running { .. }) {
            false
        } else {
            s.state = RunState::Running {
                stage: "loading_snapshot".into(),
                completed: 0,
                total: 3,
            };
            true
        }
    };
    if !go {
        return;
    }
    state.lock().unwrap_or_else(|e| e.into_inner()).next_run_at = None;
    thread::spawn(move || {
        {
            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
            if let RunState::Running { stage, .. } = &mut s.state {
                *stage = "queued".into();
            }
        }
        let _run_guard = BACKTEST_RUN_GATE.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
            if let RunState::Running { stage, .. } = &mut s.state {
                *stage = "loading_snapshot".into();
            }
        }
        let result = (|| -> Result<(Vec<tr_core::Bar>, StagedResearchReport)> {
            let candles = load_snapshot(&db, &symbol)?;
            let progress_state = state.clone();
            let progress = move |stage: ResearchStageKind, done: usize, total: usize| {
                let mut s = progress_state.lock().unwrap_or_else(|e| e.into_inner());
                if let RunState::Running {
                    stage: current,
                    completed,
                    total: all,
                } = &mut s.state
                {
                    *current = stage.label().into();
                    *completed = done;
                    *all = (*all).max(total);
                }
            };
            let bag = tr_strategy::load_strategy_bag(&strategy_bag_path(&db));
            let seed_winner = bag
                .entries
                .iter()
                .max_by(|a, b| a.total_return_pct.total_cmp(&b.total_return_pct))
                .map(|e| &e.params);
            let report = run_staged_research_with_seed_winner_progress_in_dir(
                &symbol,
                &candles,
                StagedResearchConfig::default(),
                RandomizedResearchBounds::default(),
                seed_winner,
                Some(&progress),
                &config_root,
            )
            .map_err(|e| anyhow!(e))?;
            Ok((candles, report))
        })();
        match result {
            Ok((mut candles, mut report)) => {
                trim_report_for_retention(&mut report);
                candles.shrink_to_fit();
                let id = report.run_id.clone();
                let mut jepa_analysis = None;
                let mut bag_count_opt = None;
                if let Some(cls) = report.combined_long_short.as_ref() {
                    let combined_candidate = tr_strategy::StagedCandidateReport {
                        candidate_id: format!(
                            "combined:{}+{}",
                            cls.best_long_candidate_id, cls.best_short_candidate_id
                        ),
                        generation_seed: 0,
                        strategy_spec_hash: String::new(),
                        parent_candidate_ids: vec![
                            cls.best_long_candidate_id.clone(),
                            cls.best_short_candidate_id.clone(),
                        ],
                        params: cls.long_params.clone(),
                        result: cls.result.clone(),
                        robustness_result: None,
                        selected_as_finalist: true,
                        jepa_risk_score: None,
                        jepa_risk_directive: None,
                        family: tr_strategy::staged_research::CandidateFamily::Custom,
                    };
                    let analysis =
                        tr_strategy::analyze_winner_with_jepa(&id, &combined_candidate, &candles);
                    let bag_path = strategy_bag_path(&db);
                    if let Ok(bag) =
                        tr_strategy::update_strategy_bag(&bag_path, &analysis, &combined_candidate)
                    {
                        bag_count_opt = Some(bag.entries.len());
                    }
                    jepa_analysis = Some(analysis);
                }
                let rust_jepa_outputs = tr_strategy::RustJepaModel::fit_and_evaluate(
                    &candles,
                    tr_strategy::RustJepaConfig::default(),
                );
                if let Some(latest) = rust_jepa_outputs.last() {
                    eprintln!(
                        "[rust-jepa] run_id={id} regime={} uncertainty={:.4} prediction_error={:.4}",
                        latest.regime, latest.uncertainty, latest.prediction_error
                    );
                }
                {
                    use tr_strategy::engines::jepa::{DeepJepaConfig, DeepNeuralJepa};
                    let deep_cfg = DeepJepaConfig {
                        epochs: 15,
                        ..DeepJepaConfig::default()
                    };
                    let (deep_model, deep_metrics) =
                        DeepNeuralJepa::train_on_bars(&symbol, &candles, deep_cfg);
                    let cap_path = config_root.join("neural_jepa_capability.json");
                    if let Err(err) = deep_model.save_capability_json(&deep_metrics, &cap_path) {
                        eprintln!(
                            "[deep-jepa] run_id={id} symbol={symbol} failed to save {}: {err}",
                            cap_path.display()
                        );
                    } else {
                        eprintln!(
                            "[deep-jepa] run_id={id} symbol={symbol} regime={} pred_err={:.4} anomaly={:.4} train_loss={:.4} val_loss={:.4}",
                            deep_metrics.regime,
                            deep_metrics.prediction_error,
                            deep_metrics.anomaly_score,
                            deep_metrics.train_loss,
                            deep_metrics.val_loss
                        );
                    }
                }
                if let Some(cls) = report.combined_long_short.as_ref() {
                    let trade_returns: Vec<f64> = cls
                        .result
                        .trades
                        .iter()
                        .map(|t| t.return_pct / 100.0)
                        .collect();
                    let (lw_cvar_score, cvar_loss) =
                        tr_strategy::compute_log_wealth_cvar_score(&trade_returns, 0.95, 1.0);
                    eprintln!(
                        "[combined-ls] run_id={id} trades={} log_wealth_cvar_score={:.6} cvar_loss={:.6}",
                        trade_returns.len(),
                        lw_cvar_score,
                        cvar_loss
                    );
                }
                save_persisted_state(&config_root, &report, &jepa_analysis);
                append_history_entry(&config_root, &report);

                let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
                s.candles = candles;
                s.report = Some(report);
                s.jepa_analysis = jepa_analysis;
                if let Some(cnt) = bag_count_opt {
                    s.strategy_bag_count = cnt;
                }
                s.state = RunState::Complete { run_id: id };
                s.next_run_at = Some(Instant::now() + Duration::from_secs(15 * 60));
            }
            Err(e) => {
                let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
                s.state = RunState::Failed {
                    error: e.to_string(),
                };
            }
        }
        trim_glibc_heap();
    });
}

#[cfg(target_os = "linux")]
fn trim_glibc_heap() {
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> std::ffi::c_int;
    }
    // Safety: glibc `malloc_trim(0)` is thread-safe and returns freed heap pages to the OS.
    unsafe {
        let _ = malloc_trim(0);
    }
}

#[cfg(not(target_os = "linux"))]
fn trim_glibc_heap() {}
fn scheduler(state: Arc<Mutex<AppState>>, db: PathBuf, symbol: String, config_root: PathBuf) {
    thread::spawn(move || {
        loop {
            thread::sleep(Duration::from_secs(1));
            let due = {
                let s = state.lock().unwrap_or_else(|e| e.into_inner());
                matches!(s.state, RunState::Complete { .. })
                    && s.next_run_at.is_some_and(|at| Instant::now() >= at)
            };
            if due {
                start(state.clone(), db.clone(), symbol.clone(), config_root.clone());
            }
        }
    });
}
fn hourly_scheduler(
    state: Arc<Mutex<AppState>>,
    db: PathBuf,
    symbol: String,
    config_root: PathBuf,
) {
    thread::spawn(move || {
        loop {
            let now_epoch_secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let secs_until_next_hour = 3600 - (now_epoch_secs % 3600);
            thread::sleep(Duration::from_secs(secs_until_next_hour));
            let recently_completed = {
                let s = state.lock().unwrap_or_else(|e| e.into_inner());
                s.next_run_at.is_some_and(|at| {
                    at.saturating_duration_since(Instant::now()) > Duration::from_secs(10 * 60)
                })
            };
            if !recently_completed {
                start(state.clone(), db.clone(), symbol.clone(), config_root.clone());
            }
        }
    });
}
fn handle(
    mut stream: TcpStream,
    state: Arc<Mutex<AppState>>,
    db: PathBuf,
    symbol: String,
    config_root: PathBuf,
) -> Result<()> {
    let mut buf = [0u8; 4096];
    let n = stream.read(&mut buf)?;
    let first = String::from_utf8_lossy(&buf[..n])
        .lines()
        .next()
        .unwrap_or("")
        .to_owned();
    let parts: Vec<_> = first.split_whitespace().collect();
    let method = parts.first().copied();
    let head_only = method == Some("HEAD");
    let route = parts.get(1).and_then(|p| p.split('?').next());
    match (method, route) {
        (Some("GET" | "HEAD"), Some("/")) => html(
            stream,
            "200 OK",
            include_str!("standalone_backtester_dashboard.html"),
            head_only,
        ),
        (Some("GET" | "HEAD"), Some("/health")) => {
            reply(stream, "200 OK", &serde_json::json!({"ok":true}), head_only)
        }
        (Some("POST"), Some("/start")) => {
            start(state, db, symbol, config_root);
            reply(
                stream,
                "202 Accepted",
                &serde_json::json!({"accepted":true}),
                false,
            )
        }
        (Some("GET" | "HEAD"), Some("/status")) => {
            let run_state = {
                let s = state.lock().unwrap_or_else(|e| e.into_inner());
                s.state.clone()
            };
            reply(stream, "200 OK", &run_state, head_only)
        }
        (Some("GET"), Some("/results")) => {
            let report = {
                let s = state.lock().unwrap_or_else(|e| e.into_inner());
                s.report.clone()
            };
            match &report {
                Some(r) => reply(stream, "200 OK", r, false),
                None => reply(
                    stream,
                    "404 Not Found",
                    &serde_json::json!({"error":"results not available"}),
                    false,
                ),
            }
        }
        (Some("GET"), Some("/signal")) => {
            let (combined_opt, candles) = {
                let s = state.lock().unwrap_or_else(|e| e.into_inner());
                (
                    s.report
                        .as_ref()
                        .and_then(|r| r.combined_long_short.clone()),
                    s.candles.clone(),
                )
            };

            // Hard rule: always serve combined long+short strategies; never fall back to single-direction.
            if let (Some(comb), Some(last_bar)) = (combined_opt.as_ref(), candles.last().cloned())
                && candles.len() >= 2
            {
                let comb_params = tr_strategy::alternative_grid::CombinedLongShortParams {
                    long: comb.long_params.clone(),
                    short: comb.short_params.clone(),
                    long_allocation: comb.long_allocation,
                    short_allocation: comb.short_allocation,
                };
                match tr_strategy::alternative_grid::run_combined_long_short_event_stream_range_incremental(
                    &symbol,
                    tr_data::PRODUCTION_STRATEGY_INTERVAL_MINUTES,
                    &candles,
                    comb_params,
                    300.0,
                    0.0,
                    0.00055,
                    1,
                    candles.len(),
                ) {
                    Ok(r) => {
                        let ev = r.events.iter().rev().find(|e| e.timestamp == last_bar.ts);
                        let is_entry = ev.is_some_and(|e| {
                            matches!(
                                e.kind,
                                tr_strategy::alternative_grid::AlternativeGridEventKind::Entry
                            )
                        });
                        let is_exit = ev.is_some_and(|e| {
                            matches!(
                                e.kind,
                                tr_strategy::alternative_grid::AlternativeGridEventKind::PartialExit
                                    | tr_strategy::alternative_grid::AlternativeGridEventKind::FullExit
                            )
                        });
                        let active_dir =
                            r.open_position.as_ref().map(|p| p.direction).or_else(|| {
                                r.result
                                    .trades
                                    .last()
                                    .and_then(|t| t.strategy_snapshot.as_ref())
                                    .map(|snap| snap.params.direction)
                            });
                        let closes: Vec<f64> = candles.iter().map(|b| b.close).collect();
                        let long_ema_fast =
                            compute_ema(&closes, comb.long_params.safety_ema_fast);
                        let long_ema_slow =
                            compute_ema(&closes, comb.long_params.safety_ema_slow);
                        let latest_downtrend = long_ema_fast
                            .last()
                            .zip(long_ema_slow.last())
                            .is_some_and(|(&ef, &es)| {
                                tr_strategy::is_downtrend(last_bar.close, ef, es)
                            });
                        let short_ema_fast =
                            compute_ema(&closes, comb.short_params.safety_ema_fast);
                        let short_ema_slow =
                            compute_ema(&closes, comb.short_params.safety_ema_slow);
                        let latest_uptrend = short_ema_fast
                            .last()
                            .zip(short_ema_slow.last())
                            .is_some_and(|(&ef, &es)| {
                                tr_strategy::is_uptrend(last_bar.close, ef, es)
                            });
                        // Hard rule: double-gate long_signal to false during a downtrend.
                        let long_signal = is_entry
                            && active_dir == Some(tr_strategy::TradeDirection::Long)
                            && !latest_downtrend;
                        // Hard rule: double-gate short_signal to false during an uptrend.
                        let short_signal = is_entry
                            && active_dir == Some(tr_strategy::TradeDirection::Short)
                            && !latest_uptrend;
                        let buy_signal = long_signal || short_signal;
                        let direction_str = match active_dir {
                            Some(tr_strategy::TradeDirection::Long) => "long",
                            Some(tr_strategy::TradeDirection::Short) => "short",
                            Some(tr_strategy::TradeDirection::Combined) => "combined",
                            None => "flat",
                        };
                        reply(
                            stream,
                            "200 OK",
                            &serde_json::json!({
                                "bar_time": last_bar.ts,
                                "open": last_bar.open,
                                "high": last_bar.high,
                                "low": last_bar.low,
                                "close": last_bar.close,
                                "direction": direction_str,
                                "buy_signal": buy_signal,
                                "long_signal": long_signal,
                                "short_signal": short_signal,
                                "combined_active": true,
                                "close_signal": is_exit,
                                "entry_strategy": "BACKTESTER_COMBINED_LS",
                                "exit_mode": "BACKTESTER_COMBINED_LS"
                            }),
                            false,
                        )
                    }
                    Err(e) => reply(
                        stream,
                        "500 Internal Server Error",
                        &serde_json::json!({"error": e}),
                        false,
                    ),
                }
            } else {
                // Hard rule: never fall back to a single-direction strategy when combined_long_short is unavailable.
                reply(
                    stream,
                    "200 OK",
                    &serde_json::json!({
                        "buy_signal": false,
                        "long_signal": false,
                        "short_signal": false,
                        "close_signal": false,
                        "combined_active": false,
                        "entry_strategy": "WAITING_FOR_COMBINED_LS"
                    }),
                    false,
                )
            }
        }
        (Some("GET"), Some("/history")) => {
            let entries = load_history_entries(&config_root, 50);
            reply(stream, "200 OK", &entries, false)
        }
        (Some("GET"), Some("/analysis")) => {
            let (jepa_analysis, strategy_bag_count) = {
                let s = state.lock().unwrap_or_else(|e| e.into_inner());
                (s.jepa_analysis.clone(), s.strategy_bag_count)
            };
            let bag_path = strategy_bag_path(&db);
            let bag = tr_strategy::load_strategy_bag(&bag_path);
            reply(
                stream,
                "200 OK",
                &serde_json::json!({
                    "jepa_analysis": jepa_analysis,
                    "strategy_bag_count": bag.entries.len().max(strategy_bag_count),
                    "strategy_bag": bag.entries,
                }),
                false,
            )
        }
        (Some("GET"), Some("/chart")) => {
            let chart_data = {
                let s = state.lock().unwrap_or_else(|e| e.into_inner());
                match (&s.report, s.candles.is_empty()) {
                    (Some(report), false) => {
                        let (fast_period, slow_period) = winning_ema_periods(report);
                        let winning_candidate_id = report.combined_long_short.as_ref().map(|cls| {
                            format!(
                                "combined:{}+{}",
                                cls.best_long_candidate_id, cls.best_short_candidate_id
                            )
                        });
                        Some((fast_period, slow_period, winning_candidate_id, s.candles.clone()))
                    }
                    _ => None,
                }
            };
            match chart_data {
                Some((fast_period, slow_period, winning_candidate_id, candles)) => {
                    let closes: Vec<f64> = candles.iter().map(|b| b.close).collect();
                    let ema_fast = compute_ema(&closes, fast_period);
                    let ema_slow = compute_ema(&closes, slow_period);
                    let start_idx = candles.len().saturating_sub(500);
                    let chart_candles = (start_idx..candles.len())
                        .map(|i| {
                            let b = &candles[i];
                            ChartCandle {
                                ts: b.ts,
                                o: b.open,
                                h: b.high,
                                l: b.low,
                                c: b.close,
                                v: b.volume,
                                ema_fast: ema_fast[i],
                                ema_slow: ema_slow[i],
                            }
                        })
                        .collect();
                    reply(
                        stream,
                        "200 OK",
                        &ChartPayload {
                            fast_period,
                            slow_period,
                            total_candles: candles.len(),
                            winning_candidate_id,
                            candles: chart_candles,
                        },
                        false,
                    )
                }
                None => reply(
                    stream,
                    "404 Not Found",
                    &serde_json::json!({"error":"chart not available"}),
                    false,
                ),
            }
        }
        _ => reply(
            stream,
            "404 Not Found",
            &serde_json::json!({"error":"not found"}),
            false,
        ),
    }
}
pub fn run_from_args(args: Vec<String>) -> Result<()> {
    let mut addr_override: Option<String> = None;
    let mut symbol = String::from("BTCUSDT");
    let mut config_root_override: Option<PathBuf> = None;
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "usage: bybit-btc-trader backtest [--addr HOST:PORT] [--symbol SYM] [--config-root PATH]\n\
                     \n\
                     Options:\n\
                     \x20 --addr HOST:PORT    Bind address for the backtester web portal (default: BACKTESTER_ADDR or 0.0.0.0:8788)\n\
                     \x20 --symbol SYM        Bybit trading symbol to backtest (default: BTCUSDT)\n\
                     \x20 --config-root PATH  Directory for bars.sqlite3 and staged backtest artifacts"
                );
                return Ok(());
            }
            "--addr" => {
                let value = iter
                    .next()
                    .ok_or_else(|| anyhow!("--addr requires a HOST:PORT value"))?;
                addr_override = Some(value);
            }
            "--symbol" => {
                let value = iter
                    .next()
                    .ok_or_else(|| anyhow!("--symbol requires a trading symbol value"))?;
                let norm = value.trim().to_ascii_uppercase();
                if norm.is_empty() {
                    return Err(anyhow!("--symbol cannot be empty"));
                }
                symbol = norm;
            }
            "--config-root" => {
                let value = iter
                    .next()
                    .ok_or_else(|| anyhow!("--config-root requires a directory path"))?;
                config_root_override = Some(PathBuf::from(value));
            }
            other => {
                return Err(anyhow!("unknown argument: {other} (try --help)"));
            }
        }
    }

    let (config_root, db) = match config_root_override {
        Some(root) => {
            let _ = std::fs::create_dir_all(&root);
            let db_path = root.join("bars.sqlite3");
            (root, db_path)
        }
        None => (
            PathBuf::from("config"),
            tr_data::runtime_dir().join("bars.sqlite3"),
        ),
    };
    let addr = addr_override
        .or_else(|| env::var("BACKTESTER_ADDR").ok())
        .unwrap_or_else(|| "0.0.0.0:8788".into());
    let listener = TcpListener::bind(&addr).with_context(|| format!("bind {addr}"))?;
    let bag_count = tr_strategy::load_strategy_bag(&strategy_bag_path(&db))
        .entries
        .len();
    let restored = load_persisted_state(&config_root);
    let initial_candles = load_snapshot(&db, &symbol).unwrap_or_default();
    let (initial_state, initial_report, initial_jepa) = match restored {
        Some(p) => (
            RunState::Complete {
                run_id: p.report.run_id.clone(),
            },
            Some(p.report),
            p.jepa_analysis,
        ),
        None => (RunState::Idle, None, None),
    };
    let state = Arc::new(Mutex::new(AppState {
        state: initial_state,
        report: initial_report,
        candles: initial_candles,
        jepa_analysis: initial_jepa,
        strategy_bag_count: bag_count,
        next_run_at: None,
    }));
    scheduler(
        state.clone(),
        db.clone(),
        symbol.clone(),
        config_root.clone(),
    );
    hourly_scheduler(
        state.clone(),
        db.clone(),
        symbol.clone(),
        config_root.clone(),
    );
    start(
        state.clone(),
        db.clone(),
        symbol.clone(),
        config_root.clone(),
    );
    let active_requests = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming().flatten() {
        if active_requests.fetch_add(1, Ordering::AcqRel) >= 32 {
            active_requests.fetch_sub(1, Ordering::AcqRel);
            let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
            let _ = reply(
                stream,
                "503 Service Unavailable",
                &serde_json::json!({"error":"too many concurrent requests"}),
                false,
            );
            continue;
        }
        let state = state.clone();
        let db = db.clone();
        let symbol = symbol.clone();
        let config_root = config_root.clone();
        let active_requests = active_requests.clone();
        thread::spawn(move || {
            struct Guard(Arc<AtomicUsize>);
            impl Drop for Guard {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::AcqRel);
                }
            }
            let _guard = Guard(active_requests);
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
            let _ = handle(stream, state, db, symbol, config_root);
        });
    }
    Ok(())
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_from_args(env::args().skip(1).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn initial_state_is_idle_and_empty() {
        let s = AppState {
            state: RunState::Idle,
            report: None,
            candles: Vec::new(),
            jepa_analysis: None,
            strategy_bag_count: 0,
            next_run_at: None,
        };
        assert!(matches!(s.state, RunState::Idle));
        assert!(s.report.is_none());
    }
}
