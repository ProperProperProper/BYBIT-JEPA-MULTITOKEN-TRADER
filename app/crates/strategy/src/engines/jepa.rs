//! Unified JEPA AI Engine.
//!
//! Wraps the pure-Rust Path-Signature Distributional JEPA model (`crate::rust_jepa`)
//! with both a streaming causal `on_bar` API (for paper/live) and a batch
//! `evaluate_series` API (for backtest/research).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use tr_core::Bar;

use crate::rust_jepa::{RustJepaConfig, RustJepaModel, RustJepaOutput};

/// Maximum rolling window retained by `JepaEngine::on_bar`.
pub const JEPA_MAX_WINDOW: usize = 256;

/// Causal JEPA regime & uncertainty snapshot for a single bar.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct JepaSnapshot {
    pub regime: String,
    pub uncertainty: f64,
    pub prediction_error: f64,
    pub efficiency_ratio: f64,
    pub anomaly_alert: bool,
    pub bar_count: usize,
}

impl JepaSnapshot {
    fn from_output(out: RustJepaOutput, bar_count: usize) -> Self {
        let anomaly_alert =
            out.regime == "VOL_EXPANSION" || out.uncertainty >= 0.75 || out.prediction_error >= 2.0;
        Self {
            regime: out.regime.to_string(),
            uncertainty: out.uncertainty,
            prediction_error: out.prediction_error,
            efficiency_ratio: out.efficiency_ratio,
            anomaly_alert,
            bar_count,
        }
    }
}

/// Unified streaming & batch JEPA AI engine.
#[derive(Debug, Clone)]
pub struct JepaEngine {
    config: RustJepaConfig,
    window: Vec<Bar>,
}

impl Default for JepaEngine {
    fn default() -> Self {
        Self::new(RustJepaConfig::default())
    }
}

impl JepaEngine {
    pub fn new(config: RustJepaConfig) -> Self {
        Self {
            config,
            window: Vec::with_capacity(JEPA_MAX_WINDOW),
        }
    }

    /// Streaming causal evaluation for paper/live execution.
    ///
    /// Maintains a bounded rolling window of up to `JEPA_MAX_WINDOW` (256) bars.
    pub fn on_bar(&mut self, bar: Bar) -> Option<JepaSnapshot> {
        self.window.push(bar);
        if self.window.len() > JEPA_MAX_WINDOW {
            let excess = self.window.len() - JEPA_MAX_WINDOW;
            self.window.drain(..excess);
        }
        let outputs = RustJepaModel::fit_and_evaluate(&self.window, self.config);
        let last = outputs.last().copied()?;
        Some(JepaSnapshot::from_output(last, self.window.len()))
    }

    /// Batch causal evaluation for backtest/research.
    pub fn evaluate_series(&self, bars: &[Bar]) -> Vec<JepaSnapshot> {
        RustJepaModel::fit_and_evaluate(bars, self.config)
            .into_iter()
            .enumerate()
            .map(|(idx, out)| JepaSnapshot::from_output(out, (idx + 1).min(JEPA_MAX_WINDOW)))
            .collect()
    }
}

/// Multi-symbol causal JEPA AI engine maintaining one independent [`JepaEngine`] per symbol.
#[derive(Debug, Clone)]
pub struct MultiSymbolJepaEngine {
    config: RustJepaConfig,
    engines: BTreeMap<String, JepaEngine>,
    last_snapshots: BTreeMap<String, JepaSnapshot>,
}

impl Default for MultiSymbolJepaEngine {
    fn default() -> Self {
        Self::new(RustJepaConfig::default())
    }
}

impl MultiSymbolJepaEngine {
    pub fn new(config: RustJepaConfig) -> Self {
        Self {
            config,
            engines: BTreeMap::new(),
            last_snapshots: BTreeMap::new(),
        }
    }

    /// Feed a single bar for `symbol` into its independent causal JEPA model.
    pub fn on_bar(&mut self, symbol: &str, bar: Bar) -> Option<JepaSnapshot> {
        let engine = self
            .engines
            .entry(symbol.to_string())
            .or_insert_with(|| JepaEngine::new(self.config));
        let snap = engine.on_bar(bar)?;
        self.last_snapshots
            .insert(symbol.to_string(), snap.clone());
        Some(snap)
    }

    /// Return the latest causal [`JepaSnapshot`] for every tracked symbol.
    pub fn snapshot_all(&self) -> BTreeMap<String, JepaSnapshot> {
        self.last_snapshots.clone()
    }

    /// Number of independent symbol models currently tracked.
    pub fn symbol_count(&self) -> usize {
        self.engines.len()
    }
}

// ============================================================================
// Deep Neural JEPA (Zero-Dependency Pure Rust, Backprop + AdamW + EMA Target)
// ============================================================================

/// Number of strictly causal market features extracted per 30m bar.
pub const DEEP_JEPA_NUM_FEATURES: usize = 11;
/// Hidden layer width for Context/Target Encoders and Predictor.
pub const DEEP_JEPA_HIDDEN_DIM: usize = 32;
/// Latent embedding dimension for JEPA representations.
pub const DEEP_JEPA_LATENT_DIM: usize = 16;

/// Configuration for [`DeepNeuralJepa`] training and inference.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DeepJepaConfig {
    pub window_len: usize,
    pub horizon: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub ema_tau: f64,
    pub var_weight: f64,
    pub seed: u64,
}

impl Default for DeepJepaConfig {
    fn default() -> Self {
        Self {
            window_len: 8,
            horizon: 2,
            epochs: 30,
            batch_size: 16,
            lr: 1e-3,
            weight_decay: 1e-4,
            ema_tau: 0.996,
            var_weight: 0.25,
            seed: 42,
        }
    }
}

/// Metrics produced by [`DeepNeuralJepa::train_on_bars`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepJepaTrainMetrics {
    pub symbol: String,
    pub bars_used: usize,
    pub epochs: usize,
    pub train_loss: f64,
    pub val_loss: f64,
    pub latent_std: f64,
    pub regime: String,
    pub anomaly_score: f64,
    pub prediction_error: f64,
    pub epoch_losses: Vec<f64>,
}

/// Real-time causal inference output from [`DeepNeuralJepa::infer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepJepaInference {
    pub regime: String,
    pub prediction_error: f64,
    pub anomaly_score: f64,
    pub anomaly_alert: bool,
    pub latent_norm: f64,
}

/// Persisted capability artifact (`neural_jepa_capability.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepJepaCapabilityArtifact {
    pub model_type: String,
    pub metrics: DeepJepaTrainMetrics,
    pub model: DeepNeuralJepa,
}

#[inline]
fn sanitize(v: f64, lo: f64, hi: f64) -> f64 {
    if !v.is_finite() {
        0.0
    } else {
        v.clamp(lo, hi)
    }
}

/// Extract 11 strictly causal market features for each bar (zero lookahead, NaN/Inf-guarded).
pub fn extract_causal_market_features(bars: &[Bar]) -> Vec<[f64; DEEP_JEPA_NUM_FEATURES]> {
    let n = bars.len();
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }

    let mut log_rets = Vec::with_capacity(n);
    let mut log_vols = Vec::with_capacity(n);

    let alpha_fast = 2.0 / (8.0 + 1.0);
    let alpha_slow = 2.0 / (21.0 + 1.0);
    let mut ema_fast = bars[0].close.max(1e-9);
    let mut ema_slow = bars[0].close.max(1e-9);

    let mut avg_gain = 0.0_f64;
    let mut avg_loss = 0.0_f64;
    let rsi_alpha = 1.0 / 14.0;

    for i in 0..n {
        let b = &bars[i];
        let close = b.close.max(1e-9);
        let open = b.open.max(1e-9);
        let high = b.high.max(close).max(open);
        let low = b.low.min(close).min(open).max(1e-9);
        let range = (high - low).max(1e-9);

        // 1-3: Causal log returns (1, 3, 12 bars)
        let r1 = if i >= 1 {
            sanitize((close / bars[i - 1].close.max(1e-9)).ln(), -0.25, 0.25)
        } else {
            0.0
        };
        let r3 = if i >= 3 {
            sanitize((close / bars[i - 3].close.max(1e-9)).ln(), -0.50, 0.50)
        } else {
            r1
        };
        let r12 = if i >= 12 {
            sanitize((close / bars[i - 12].close.max(1e-9)).ln(), -1.0, 1.0)
        } else {
            r3
        };
        log_rets.push(r1);

        // 4-7: Candle geometry
        let hl_range = sanitize((high - low) / close, 0.0, 0.5);
        let body_ratio = sanitize((close - open) / range, -1.0, 1.0);
        let upper_wick = sanitize((high - open.max(close)) / range, 0.0, 1.0);
        let lower_wick = sanitize((open.min(close) - low) / range, 0.0, 1.0);

        // 8: Causal EMA slope
        if i > 0 {
            ema_fast = alpha_fast * close + (1.0 - alpha_fast) * ema_fast;
            ema_slow = alpha_slow * close + (1.0 - alpha_slow) * ema_slow;
        }
        let ema_slope = sanitize((ema_fast - ema_slow) / close, -0.25, 0.25);

        // 9: Causal 14-bar rolling volatility of r1
        let vol_start = i.saturating_sub(13);
        let ret_slice = &log_rets[vol_start..=i];
        let rolling_vol = if ret_slice.len() >= 2 {
            let mean = ret_slice.iter().sum::<f64>() / (ret_slice.len() as f64);
            let var = ret_slice
                .iter()
                .map(|r| (r - mean) * (r - mean))
                .sum::<f64>()
                / (ret_slice.len() as f64);
            sanitize(var.max(0.0).sqrt(), 0.0, 0.25)
        } else {
            0.0
        };

        // 10: Causal 20-bar volume z-score
        let lv = (1.0 + b.volume.max(0.0)).ln();
        log_vols.push(lv);
        let v_start = i.saturating_sub(19);
        let v_slice = &log_vols[v_start..=i];
        let vol_zscore = if v_slice.len() >= 2 {
            let mean = v_slice.iter().sum::<f64>() / (v_slice.len() as f64);
            let var = v_slice
                .iter()
                .map(|v| (v - mean) * (v - mean))
                .sum::<f64>()
                / (v_slice.len() as f64);
            let std = var.max(0.0).sqrt().max(1e-6);
            sanitize((lv - mean) / std, -4.0, 4.0)
        } else {
            0.0
        };

        // 11: Causal 14-bar RSI normalized to [-1, 1]
        if i > 0 {
            let delta = close - bars[i - 1].close.max(1e-9);
            let gain = delta.max(0.0);
            let loss = (-delta).max(0.0);
            if i == 1 {
                avg_gain = gain;
                avg_loss = loss;
            } else {
                avg_gain = rsi_alpha * gain + (1.0 - rsi_alpha) * avg_gain;
                avg_loss = rsi_alpha * loss + (1.0 - rsi_alpha) * avg_loss;
            }
        }
        let rsi = if avg_loss <= 1e-12 && avg_gain <= 1e-12 {
            50.0
        } else if avg_loss <= 1e-12 {
            100.0
        } else {
            let rs = avg_gain / avg_loss;
            100.0 - (100.0 / (1.0 + rs))
        };
        let rsi_norm = sanitize((rsi - 50.0) / 50.0, -1.0, 1.0);

        out.push([
            r1, r3, r12, hl_range, body_ratio, upper_wick, lower_wick, ema_slope, rolling_vol,
            vol_zscore, rsi_norm,
        ]);
    }
    out
}

/// Deterministic xorshift64 PRNG for zero-dependency weight init and train shuffling.
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    /// Approximate standard normal via Box-Muller transform.
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LinearLayer {
    in_dim: usize,
    out_dim: usize,
    weights: Vec<f64>, // [out_dim * in_dim]
    bias: Vec<f64>,    // [out_dim]
}

impl LinearLayer {
    fn new(in_dim: usize, out_dim: usize, rng: &mut XorShift64) -> Self {
        let scale = (2.0 / (in_dim + out_dim) as f64).sqrt();
        let weights = (0..out_dim * in_dim)
            .map(|_| rng.next_normal() * scale)
            .collect();
        let bias = vec![0.0; out_dim];
        Self {
            in_dim,
            out_dim,
            weights,
            bias,
        }
    }

    fn forward(&self, x: &[f64]) -> Vec<f64> {
        let mut y = self.bias.clone();
        for o in 0..self.out_dim {
            let row = &self.weights[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = y[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            y[o] = acc;
        }
        y
    }

    fn backward(
        &self,
        x: &[f64],
        dy: &[f64],
        dw: &mut [f64],
        db: &mut [f64],
    ) -> Vec<f64> {
        let mut dx = vec![0.0; self.in_dim];
        for o in 0..self.out_dim {
            let d = dy[o];
            db[o] += d;
            let base = o * self.in_dim;
            let row = &self.weights[base..base + self.in_dim];
            let dw_row = &mut dw[base..base + self.in_dim];
            for i in 0..self.in_dim {
                dw_row[i] += d * x[i];
                dx[i] += d * row[i];
            }
        }
        dx
    }

    fn ema_update(&mut self, src: &Self, tau: f64) {
        let one_minus_tau = 1.0 - tau;
        for (t, s) in self.weights.iter_mut().zip(src.weights.iter()) {
            *t = tau * *t + one_minus_tau * *s;
        }
        for (t, s) in self.bias.iter_mut().zip(src.bias.iter()) {
            *t = tau * *t + one_minus_tau * *s;
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LayerNorm {
    dim: usize,
    gamma: Vec<f64>,
    beta: Vec<f64>,
}

struct LayerNormCache {
    x_hat: Vec<f64>,
    inv_std: f64,
}

impl LayerNorm {
    fn new(dim: usize) -> Self {
        Self {
            dim,
            gamma: vec![1.0; dim],
            beta: vec![0.0; dim],
        }
    }

    fn forward(&self, x: &[f64]) -> (Vec<f64>, LayerNormCache) {
        let d = self.dim as f64;
        let mean = x.iter().sum::<f64>() / d;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / d;
        let inv_std = 1.0 / (var + 1e-5).sqrt();
        let mut x_hat = vec![0.0; self.dim];
        let mut y = vec![0.0; self.dim];
        for i in 0..self.dim {
            x_hat[i] = (x[i] - mean) * inv_std;
            y[i] = self.gamma[i] * x_hat[i] + self.beta[i];
        }
        (y, LayerNormCache { x_hat, inv_std })
    }

    fn backward(
        &self,
        dy: &[f64],
        cache: &LayerNormCache,
        dgamma: &mut [f64],
        dbeta: &mut [f64],
    ) -> Vec<f64> {
        let d = self.dim as f64;
        let mut dx_hat = vec![0.0; self.dim];
        let mut sum1 = 0.0;
        let mut sum2 = 0.0;
        for i in 0..self.dim {
            dgamma[i] += dy[i] * cache.x_hat[i];
            dbeta[i] += dy[i];
            dx_hat[i] = dy[i] * self.gamma[i];
            sum1 += dx_hat[i];
            sum2 += dx_hat[i] * cache.x_hat[i];
        }
        let scale = cache.inv_std / d;
        let mut dx = vec![0.0; self.dim];
        for i in 0..self.dim {
            dx[i] = scale * (d * dx_hat[i] - sum1 - cache.x_hat[i] * sum2);
        }
        dx
    }

    fn ema_update(&mut self, src: &Self, tau: f64) {
        let one_minus_tau = 1.0 - tau;
        for (t, s) in self.gamma.iter_mut().zip(src.gamma.iter()) {
            *t = tau * *t + one_minus_tau * *s;
        }
        for (t, s) in self.beta.iter_mut().zip(src.beta.iter()) {
            *t = tau * *t + one_minus_tau * *s;
        }
    }
}

#[inline]
fn gelu(x: f64) -> f64 {
    const K: f64 = 0.797_884_560_802_865_4; // sqrt(2 / pi)
    let u = K * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + u.tanh())
}

#[inline]
fn gelu_grad(x: f64) -> f64 {
    const K: f64 = 0.797_884_560_802_865_4;
    let x2 = x * x;
    let u = K * (x + 0.044_715 * x2 * x);
    let t = u.tanh();
    let du_dx = K * (1.0 + 3.0 * 0.044_715 * x2);
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du_dx
}

/// 2-layer Residual MLP with LayerNorm + GELU: `in_dim -> 32 -> res(32->32) -> 16`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct JepaEncoder {
    fc1: LinearLayer,
    ln1: LayerNorm,
    fc2: LinearLayer,
    ln2: LayerNorm,
    fc3: LinearLayer,
}

struct EncoderCache {
    x: Vec<f64>,
    ln1_cache: LayerNormCache,
    ln1_out: Vec<f64>,
    h1: Vec<f64>,
    ln2_cache: LayerNormCache,
    ln2_out: Vec<f64>,
    h2: Vec<f64>,
}

struct EncoderGrads {
    fc1_w: Vec<f64>,
    fc1_b: Vec<f64>,
    ln1_g: Vec<f64>,
    ln1_b: Vec<f64>,
    fc2_w: Vec<f64>,
    fc2_b: Vec<f64>,
    ln2_g: Vec<f64>,
    ln2_b: Vec<f64>,
    fc3_w: Vec<f64>,
    fc3_b: Vec<f64>,
}

impl EncoderGrads {
    fn zeros_like(enc: &JepaEncoder) -> Self {
        Self {
            fc1_w: vec![0.0; enc.fc1.weights.len()],
            fc1_b: vec![0.0; enc.fc1.bias.len()],
            ln1_g: vec![0.0; enc.ln1.gamma.len()],
            ln1_b: vec![0.0; enc.ln1.beta.len()],
            fc2_w: vec![0.0; enc.fc2.weights.len()],
            fc2_b: vec![0.0; enc.fc2.bias.len()],
            ln2_g: vec![0.0; enc.ln2.gamma.len()],
            ln2_b: vec![0.0; enc.ln2.beta.len()],
            fc3_w: vec![0.0; enc.fc3.weights.len()],
            fc3_b: vec![0.0; enc.fc3.bias.len()],
        }
    }

    fn zero_out(&mut self) {
        for v in self
            .fc1_w
            .iter_mut()
            .chain(self.fc1_b.iter_mut())
            .chain(self.ln1_g.iter_mut())
            .chain(self.ln1_b.iter_mut())
            .chain(self.fc2_w.iter_mut())
            .chain(self.fc2_b.iter_mut())
            .chain(self.ln2_g.iter_mut())
            .chain(self.ln2_b.iter_mut())
            .chain(self.fc3_w.iter_mut())
            .chain(self.fc3_b.iter_mut())
        {
            *v = 0.0;
        }
    }
}

impl JepaEncoder {
    fn new(in_dim: usize, rng: &mut XorShift64) -> Self {
        Self {
            fc1: LinearLayer::new(in_dim, DEEP_JEPA_HIDDEN_DIM, rng),
            ln1: LayerNorm::new(DEEP_JEPA_HIDDEN_DIM),
            fc2: LinearLayer::new(DEEP_JEPA_HIDDEN_DIM, DEEP_JEPA_HIDDEN_DIM, rng),
            ln2: LayerNorm::new(DEEP_JEPA_HIDDEN_DIM),
            fc3: LinearLayer::new(DEEP_JEPA_HIDDEN_DIM, DEEP_JEPA_LATENT_DIM, rng),
        }
    }

    fn forward_with_cache(&self, x: &[f64]) -> (Vec<f64>, EncoderCache) {
        let a1 = self.fc1.forward(x);
        let (ln1_out, ln1_cache) = self.ln1.forward(&a1);
        let h1: Vec<f64> = ln1_out.iter().map(|&v| gelu(v)).collect();

        let a2 = self.fc2.forward(&h1);
        let (ln2_out, ln2_cache) = self.ln2.forward(&a2);
        let h2: Vec<f64> = h1
            .iter()
            .zip(ln2_out.iter())
            .map(|(&skip, &v)| skip + gelu(v))
            .collect();

        let z = self.fc3.forward(&h2);
        (
            z,
            EncoderCache {
                x: x.to_vec(),
                ln1_cache,
                ln1_out,
                h1,
                ln2_cache,
                ln2_out,
                h2,
            },
        )
    }

    fn forward(&self, x: &[f64]) -> Vec<f64> {
        self.forward_with_cache(x).0
    }

    fn backward(&self, dz: &[f64], cache: &EncoderCache, grads: &mut EncoderGrads) {
        let dh2 = self
            .fc3
            .backward(&cache.h2, dz, &mut grads.fc3_w, &mut grads.fc3_b);

        // Residual split: h2 = h1 + gelu(ln2_out)
        let dln2_out: Vec<f64> = dh2
            .iter()
            .zip(cache.ln2_out.iter())
            .map(|(&g, &v)| g * gelu_grad(v))
            .collect();
        let da2 =
            self.ln2
                .backward(&dln2_out, &cache.ln2_cache, &mut grads.ln2_g, &mut grads.ln2_b);
        let dh1_from_res = self
            .fc2
            .backward(&cache.h1, &da2, &mut grads.fc2_w, &mut grads.fc2_b);

        let dh1: Vec<f64> = dh2
            .iter()
            .zip(dh1_from_res.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        let dln1_out: Vec<f64> = dh1
            .iter()
            .zip(cache.ln1_out.iter())
            .map(|(&g, &v)| g * gelu_grad(v))
            .collect();
        let da1 =
            self.ln1
                .backward(&dln1_out, &cache.ln1_cache, &mut grads.ln1_g, &mut grads.ln1_b);
        let _dx = self
            .fc1
            .backward(&cache.x, &da1, &mut grads.fc1_w, &mut grads.fc1_b);
    }

    fn ema_update(&mut self, src: &Self, tau: f64) {
        self.fc1.ema_update(&src.fc1, tau);
        self.ln1.ema_update(&src.ln1, tau);
        self.fc2.ema_update(&src.fc2, tau);
        self.ln2.ema_update(&src.ln2, tau);
        self.fc3.ema_update(&src.fc3, tau);
    }
}

/// 2-layer Latent Predictor MLP: `16 -> 32 (GELU) -> 16`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct JepaPredictor {
    fc1: LinearLayer,
    fc2: LinearLayer,
}

struct PredictorCache {
    z: Vec<f64>,
    a1: Vec<f64>,
    h1: Vec<f64>,
}

struct PredictorGrads {
    fc1_w: Vec<f64>,
    fc1_b: Vec<f64>,
    fc2_w: Vec<f64>,
    fc2_b: Vec<f64>,
}

impl PredictorGrads {
    fn zeros_like(pred: &JepaPredictor) -> Self {
        Self {
            fc1_w: vec![0.0; pred.fc1.weights.len()],
            fc1_b: vec![0.0; pred.fc1.bias.len()],
            fc2_w: vec![0.0; pred.fc2.weights.len()],
            fc2_b: vec![0.0; pred.fc2.bias.len()],
        }
    }

    fn zero_out(&mut self) {
        for v in self
            .fc1_w
            .iter_mut()
            .chain(self.fc1_b.iter_mut())
            .chain(self.fc2_w.iter_mut())
            .chain(self.fc2_b.iter_mut())
        {
            *v = 0.0;
        }
    }
}

impl JepaPredictor {
    fn new(rng: &mut XorShift64) -> Self {
        Self {
            fc1: LinearLayer::new(DEEP_JEPA_LATENT_DIM, DEEP_JEPA_HIDDEN_DIM, rng),
            fc2: LinearLayer::new(DEEP_JEPA_HIDDEN_DIM, DEEP_JEPA_LATENT_DIM, rng),
        }
    }

    fn forward_with_cache(&self, z: &[f64]) -> (Vec<f64>, PredictorCache) {
        let a1 = self.fc1.forward(z);
        let h1: Vec<f64> = a1.iter().map(|&v| gelu(v)).collect();
        let pred = self.fc2.forward(&h1);
        (
            pred,
            PredictorCache {
                z: z.to_vec(),
                a1,
                h1,
            },
        )
    }

    fn forward(&self, z: &[f64]) -> Vec<f64> {
        self.forward_with_cache(z).0
    }

    fn backward(&self, dpred: &[f64], cache: &PredictorCache, grads: &mut PredictorGrads) -> Vec<f64> {
        let dh1 = self
            .fc2
            .backward(&cache.h1, dpred, &mut grads.fc2_w, &mut grads.fc2_b);
        let da1: Vec<f64> = dh1
            .iter()
            .zip(cache.a1.iter())
            .map(|(&g, &v)| g * gelu_grad(v))
            .collect();
        self.fc1
            .backward(&cache.z, &da1, &mut grads.fc1_w, &mut grads.fc1_b)
    }
}

struct AdamWState {
    m: Vec<f64>,
    v: Vec<f64>,
    step: usize,
}

impl AdamWState {
    fn new(num_params: usize) -> Self {
        Self {
            m: vec![0.0; num_params],
            v: vec![0.0; num_params],
            step: 0,
        }
    }

    fn update_slice(
        &mut self,
        offset: &mut usize,
        params: &mut [f64],
        grads: &[f64],
        lr: f64,
        weight_decay: f64,
        grad_scale: f64,
        bc1: f64,
        bc2: f64,
    ) {
        const BETA1: f64 = 0.9;
        const BETA2: f64 = 0.999;
        const EPS: f64 = 1e-8;
        let start = *offset;
        for i in 0..params.len() {
            let idx = start + i;
            let g = grads[i] * grad_scale;
            self.m[idx] = BETA1 * self.m[idx] + (1.0 - BETA1) * g;
            self.v[idx] = BETA2 * self.v[idx] + (1.0 - BETA2) * g * g;
            let m_hat = self.m[idx] / bc1;
            let v_hat = self.v[idx] / bc2;
            params[i] -= lr * (m_hat / (v_hat.sqrt() + EPS) + weight_decay * params[i]);
        }
        *offset += params.len();
    }
}

fn smooth_l1_loss_and_grad(pred: &[f64], target: &[f64], scale: f64) -> (f64, Vec<f64>) {
    const BETA: f64 = 0.5;
    let mut loss = 0.0;
    let mut grad = vec![0.0; pred.len()];
    for i in 0..pred.len() {
        let diff = pred[i] - target[i];
        let abs_d = diff.abs();
        if abs_d < BETA {
            loss += 0.5 * diff * diff / BETA;
            grad[i] = (diff / BETA) * scale;
        } else {
            loss += abs_d - 0.5 * BETA;
            grad[i] = diff.signum() * scale;
        }
    }
    (loss / (pred.len() as f64), grad)
}

/// Zero-dependency Deep Neural JEPA model with Context Encoder, EMA Target Encoder,
/// and Latent Predictor trained with Backpropagation + AdamW.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepNeuralJepa {
    pub config: DeepJepaConfig,
    pub feature_mean: [f64; DEEP_JEPA_NUM_FEATURES],
    pub feature_std: [f64; DEEP_JEPA_NUM_FEATURES],
    pub baseline_pred_error: f64,
    context_encoder: JepaEncoder,
    target_encoder: JepaEncoder,
    predictor: JepaPredictor,
}

impl DeepNeuralJepa {
    fn build_windows(
        features: &[[f64; DEEP_JEPA_NUM_FEATURES]],
        mean: &[f64; DEEP_JEPA_NUM_FEATURES],
        std: &[f64; DEEP_JEPA_NUM_FEATURES],
        window_len: usize,
    ) -> Vec<Vec<f64>> {
        if features.len() < window_len {
            return Vec::new();
        }
        let mut windows = Vec::with_capacity(features.len() - window_len + 1);
        for end in (window_len - 1)..features.len() {
            let mut w = Vec::with_capacity(window_len * DEEP_JEPA_NUM_FEATURES);
            for t in (end + 1 - window_len)..=end {
                for f in 0..DEEP_JEPA_NUM_FEATURES {
                    let norm = sanitize((features[t][f] - mean[f]) / std[f].max(1e-6), -6.0, 6.0);
                    w.push(norm);
                }
            }
            windows.push(w);
        }
        windows
    }

    /// Train Deep Neural JEPA on historical OHLCV bars with chronological 80/20 split,
    /// Smooth L1 + VICReg variance loss, analytical backpropagation, AdamW, and EMA target updates.
    pub fn train_on_bars(
        symbol: &str,
        bars: &[Bar],
        config: DeepJepaConfig,
    ) -> (Self, DeepJepaTrainMetrics) {
        let mut rng = XorShift64::new(config.seed);
        let in_dim = config.window_len * DEEP_JEPA_NUM_FEATURES;
        let mut context_encoder = JepaEncoder::new(in_dim, &mut rng);
        let mut target_encoder = context_encoder.clone();
        let mut predictor = JepaPredictor::new(&mut rng);

        let features = extract_causal_market_features(bars);
        let min_bars = config.window_len + config.horizon + 4;
        if features.len() < min_bars {
            let model = Self {
                config,
                feature_mean: [0.0; DEEP_JEPA_NUM_FEATURES],
                feature_std: [1.0; DEEP_JEPA_NUM_FEATURES],
                baseline_pred_error: 0.25,
                context_encoder,
                target_encoder,
                predictor,
            };
            let metrics = DeepJepaTrainMetrics {
                symbol: symbol.to_string(),
                bars_used: bars.len(),
                epochs: 0,
                train_loss: 0.0,
                val_loss: 0.0,
                latent_std: 0.0,
                regime: "INSUFFICIENT_DATA".to_string(),
                anomaly_score: 0.0,
                prediction_error: 0.0,
                epoch_losses: Vec::new(),
            };
            return (model, metrics);
        }

        // Chronological 80/20 split boundary BEFORE computing standardization stats (zero leakage).
        let total_windows = features.len() - config.window_len + 1;
        let total_pairs = total_windows - config.horizon;
        let train_pairs = ((total_pairs as f64) * 0.8).floor() as usize;
        let train_pairs = train_pairs.max(2).min(total_pairs.saturating_sub(1).max(2));
        let train_bar_limit = (train_pairs + config.window_len).min(features.len());

        let mut feature_mean = [0.0; DEEP_JEPA_NUM_FEATURES];
        let mut feature_std = [1.0; DEEP_JEPA_NUM_FEATURES];
        for f in 0..DEEP_JEPA_NUM_FEATURES {
            let m = features[..train_bar_limit].iter().map(|r| r[f]).sum::<f64>()
                / (train_bar_limit as f64);
            let v = features[..train_bar_limit]
                .iter()
                .map(|r| (r[f] - m) * (r[f] - m))
                .sum::<f64>()
                / (train_bar_limit as f64);
            feature_mean[f] = m;
            feature_std[f] = v.max(0.0).sqrt().max(1e-6);
        }

        let windows = Self::build_windows(&features, &feature_mean, &feature_std, config.window_len);
        let pairs: Vec<(usize, usize)> = (0..total_pairs).map(|i| (i, i + config.horizon)).collect();
        let (train_slice, val_slice) = pairs.split_at(train_pairs.min(pairs.len()));

        let mut enc_grads = EncoderGrads::zeros_like(&context_encoder);
        let mut pred_grads = PredictorGrads::zeros_like(&predictor);

        let total_param_count = context_encoder.fc1.weights.len()
            + context_encoder.fc1.bias.len()
            + context_encoder.ln1.gamma.len()
            + context_encoder.ln1.beta.len()
            + context_encoder.fc2.weights.len()
            + context_encoder.fc2.bias.len()
            + context_encoder.ln2.gamma.len()
            + context_encoder.ln2.beta.len()
            + context_encoder.fc3.weights.len()
            + context_encoder.fc3.bias.len()
            + predictor.fc1.weights.len()
            + predictor.fc1.bias.len()
            + predictor.fc2.weights.len()
            + predictor.fc2.bias.len();
        let mut adam = AdamWState::new(total_param_count);

        let mut train_indices: Vec<usize> = (0..train_slice.len()).collect();
        let mut epoch_losses = Vec::with_capacity(config.epochs);
        let mut final_train_loss = 0.0;

        for _epoch in 0..config.epochs {
            // Fisher-Yates shuffle strictly inside the chronological train split
            for i in (1..train_indices.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                train_indices.swap(i, j);
            }

            let mut epoch_loss_sum = 0.0;
            let mut epoch_batches = 0usize;

            for chunk in train_indices.chunks(config.batch_size.max(2)) {
                if chunk.is_empty() {
                    continue;
                }
                enc_grads.zero_out();
                pred_grads.zero_out();

                let b_len = chunk.len();
                let mut z_ctx_batch = Vec::with_capacity(b_len);
                let mut enc_caches = Vec::with_capacity(b_len);
                let mut pred_caches = Vec::with_capacity(b_len);
                let mut dz_pred_list = Vec::with_capacity(b_len);
                let mut batch_pred_loss = 0.0;

                let grad_inv = 1.0 / ((b_len * DEEP_JEPA_LATENT_DIM) as f64);

                for &idx in chunk {
                    let (ctx_i, tgt_i) = train_slice[idx];
                    let (z_ctx, e_cache) = context_encoder.forward_with_cache(&windows[ctx_i]);
                    let z_tgt = target_encoder.forward(&windows[tgt_i]); // stop-gradient
                    let (z_pred, p_cache) = predictor.forward_with_cache(&z_ctx);

                    let (sample_loss, dpred) = smooth_l1_loss_and_grad(&z_pred, &z_tgt, grad_inv);
                    batch_pred_loss += sample_loss;

                    let dz_from_pred = predictor.backward(&dpred, &p_cache, &mut pred_grads);
                    z_ctx_batch.push(z_ctx);
                    enc_caches.push(e_cache);
                    pred_caches.push(p_cache);
                    dz_pred_list.push(dz_from_pred);
                }
                let _ = pred_caches;
                batch_pred_loss /= b_len as f64;

                // VICReg variance regularization on z_ctx_batch (prevents representation collapse)
                let mut var_loss = 0.0;
                if b_len >= 2 && config.var_weight > 0.0 {
                    const GAMMA: f64 = 1.0;
                    const EPS: f64 = 1e-4;
                    for d in 0..DEEP_JEPA_LATENT_DIM {
                        let mean = z_ctx_batch.iter().map(|z| z[d]).sum::<f64>() / (b_len as f64);
                        let var = z_ctx_batch
                            .iter()
                            .map(|z| (z[d] - mean) * (z[d] - mean))
                            .sum::<f64>()
                            / ((b_len - 1) as f64);
                        let std = (var + EPS).sqrt();
                        if std < GAMMA {
                            var_loss += (GAMMA - std) / (DEEP_JEPA_LATENT_DIM as f64);
                            let coeff = -config.var_weight
                                / ((DEEP_JEPA_LATENT_DIM as f64) * std * ((b_len - 1) as f64));
                            for b in 0..b_len {
                                dz_pred_list[b][d] += coeff * (z_ctx_batch[b][d] - mean);
                            }
                        }
                    }
                }

                // Backprop into Context Encoder
                for b in 0..b_len {
                    context_encoder.backward(&dz_pred_list[b], &enc_caches[b], &mut enc_grads);
                }

                // Global L2 gradient norm clipping at 5.0
                let grad_sq: f64 = enc_grads
                    .fc1_w
                    .iter()
                    .chain(enc_grads.fc1_b.iter())
                    .chain(enc_grads.ln1_g.iter())
                    .chain(enc_grads.ln1_b.iter())
                    .chain(enc_grads.fc2_w.iter())
                    .chain(enc_grads.fc2_b.iter())
                    .chain(enc_grads.ln2_g.iter())
                    .chain(enc_grads.ln2_b.iter())
                    .chain(enc_grads.fc3_w.iter())
                    .chain(enc_grads.fc3_b.iter())
                    .chain(pred_grads.fc1_w.iter())
                    .chain(pred_grads.fc1_b.iter())
                    .chain(pred_grads.fc2_w.iter())
                    .chain(pred_grads.fc2_b.iter())
                    .map(|g| g * g)
                    .sum();
                let grad_norm = grad_sq.sqrt();
                let clip_scale = if grad_norm > 5.0 { 5.0 / grad_norm } else { 1.0 };

                // AdamW step
                adam.step += 1;
                let bc1 = 1.0 - 0.9_f64.powi(adam.step as i32);
                let bc2 = 1.0 - 0.999_f64.powi(adam.step as i32);
                let mut off = 0;
                adam.update_slice(&mut off, &mut context_encoder.fc1.weights, &enc_grads.fc1_w, config.lr, config.weight_decay, clip_scale, bc1, bc2);
                adam.update_slice(&mut off, &mut context_encoder.fc1.bias, &enc_grads.fc1_b, config.lr, 0.0, clip_scale, bc1, bc2);
                adam.update_slice(&mut off, &mut context_encoder.ln1.gamma, &enc_grads.ln1_g, config.lr, 0.0, clip_scale, bc1, bc2);
                adam.update_slice(&mut off, &mut context_encoder.ln1.beta, &enc_grads.ln1_b, config.lr, 0.0, clip_scale, bc1, bc2);
                adam.update_slice(&mut off, &mut context_encoder.fc2.weights, &enc_grads.fc2_w, config.lr, config.weight_decay, clip_scale, bc1, bc2);
                adam.update_slice(&mut off, &mut context_encoder.fc2.bias, &enc_grads.fc2_b, config.lr, 0.0, clip_scale, bc1, bc2);
                adam.update_slice(&mut off, &mut context_encoder.ln2.gamma, &enc_grads.ln2_g, config.lr, 0.0, clip_scale, bc1, bc2);
                adam.update_slice(&mut off, &mut context_encoder.ln2.beta, &enc_grads.ln2_b, config.lr, 0.0, clip_scale, bc1, bc2);
                adam.update_slice(&mut off, &mut context_encoder.fc3.weights, &enc_grads.fc3_w, config.lr, config.weight_decay, clip_scale, bc1, bc2);
                adam.update_slice(&mut off, &mut context_encoder.fc3.bias, &enc_grads.fc3_b, config.lr, 0.0, clip_scale, bc1, bc2);
                adam.update_slice(&mut off, &mut predictor.fc1.weights, &pred_grads.fc1_w, config.lr, config.weight_decay, clip_scale, bc1, bc2);
                adam.update_slice(&mut off, &mut predictor.fc1.bias, &pred_grads.fc1_b, config.lr, 0.0, clip_scale, bc1, bc2);
                adam.update_slice(&mut off, &mut predictor.fc2.weights, &pred_grads.fc2_w, config.lr, config.weight_decay, clip_scale, bc1, bc2);
                adam.update_slice(&mut off, &mut predictor.fc2.bias, &pred_grads.fc2_b, config.lr, 0.0, clip_scale, bc1, bc2);

                // EMA update of Target Encoder (stop-gradient)
                target_encoder.ema_update(&context_encoder, config.ema_tau);

                epoch_loss_sum += batch_pred_loss + config.var_weight * var_loss;
                epoch_batches += 1;
            }

            final_train_loss = if epoch_batches > 0 {
                epoch_loss_sum / (epoch_batches as f64)
            } else {
                0.0
            };
            epoch_losses.push(final_train_loss);
        }

        // Evaluate validation loss & latent representation std
        let eval_slice = if val_slice.is_empty() { train_slice } else { val_slice };
        let mut val_loss_sum = 0.0;
        let mut latents = Vec::with_capacity(eval_slice.len());
        for &(ctx_i, tgt_i) in eval_slice {
            let z_ctx = context_encoder.forward(&windows[ctx_i]);
            let z_tgt = target_encoder.forward(&windows[tgt_i]);
            let z_pred = predictor.forward(&z_ctx);
            let (loss, _) = smooth_l1_loss_and_grad(&z_pred, &z_tgt, 0.0);
            val_loss_sum += loss;
            latents.push(z_ctx);
        }
        let val_loss = if eval_slice.is_empty() {
            final_train_loss
        } else {
            val_loss_sum / (eval_slice.len() as f64)
        };

        let latent_std = if latents.len() >= 2 {
            let mut std_sum = 0.0;
            for d in 0..DEEP_JEPA_LATENT_DIM {
                let m = latents.iter().map(|z| z[d]).sum::<f64>() / (latents.len() as f64);
                let v = latents
                    .iter()
                    .map(|z| (z[d] - m) * (z[d] - m))
                    .sum::<f64>()
                    / (latents.len() as f64);
                std_sum += v.max(0.0).sqrt();
            }
            std_sum / (DEEP_JEPA_LATENT_DIM as f64)
        } else {
            0.0
        };

        let model = Self {
            config,
            feature_mean,
            feature_std,
            baseline_pred_error: val_loss.max(1e-4),
            context_encoder,
            target_encoder,
            predictor,
        };
        let inf = model.infer(bars);
        let metrics = DeepJepaTrainMetrics {
            symbol: symbol.to_string(),
            bars_used: bars.len(),
            epochs: config.epochs,
            train_loss: final_train_loss,
            val_loss,
            latent_std,
            regime: inf.regime,
            anomaly_score: inf.anomaly_score,
            prediction_error: inf.prediction_error,
            epoch_losses,
        };
        (model, metrics)
    }

    /// Run causal inference on recent bars, returning regime, prediction error, and anomaly alert.
    pub fn infer(&self, bars: &[Bar]) -> DeepJepaInference {
        let features = extract_causal_market_features(bars);
        let windows = Self::build_windows(
            &features,
            &self.feature_mean,
            &self.feature_std,
            self.config.window_len,
        );
        if windows.len() <= self.config.horizon {
            return DeepJepaInference {
                regime: "WARMUP".to_string(),
                prediction_error: 0.0,
                anomaly_score: 0.0,
                anomaly_alert: false,
                latent_norm: 0.0,
            };
        }

        let last_idx = windows.len() - 1;
        let ctx_idx = last_idx - self.config.horizon;
        let z_ctx = self.context_encoder.forward(&windows[ctx_idx]);
        let z_tgt = self.target_encoder.forward(&windows[last_idx]);
        let z_pred = self.predictor.forward(&z_ctx);

        let (pred_err, _) = smooth_l1_loss_and_grad(&z_pred, &z_tgt, 0.0);
        let z_now = self.context_encoder.forward(&windows[last_idx]);
        let latent_norm = z_now.iter().map(|v| v * v).sum::<f64>().sqrt();
        let anomaly_score = sanitize(pred_err / self.baseline_pred_error.max(1e-4), 0.0, 20.0);
        let anomaly_alert = anomaly_score >= 2.0;

        let last_feat = features[features.len() - 1];
        let ema_slope = last_feat[7];
        let rolling_vol = last_feat[8];
        let regime = if anomaly_alert || rolling_vol >= 0.025 {
            "VOL_EXPANSION"
        } else if ema_slope > 0.002 {
            "TRENDING_UP"
        } else if ema_slope < -0.002 {
            "TRENDING_DOWN"
        } else {
            "RANGING"
        };

        DeepJepaInference {
            regime: regime.to_string(),
            prediction_error: sanitize(pred_err, 0.0, 100.0),
            anomaly_score,
            anomaly_alert,
            latent_norm: sanitize(latent_norm, 0.0, 1000.0),
        }
    }

    /// Persist trained weights + metrics to `neural_jepa_capability.json`.
    pub fn save_capability_json(
        &self,
        metrics: &DeepJepaTrainMetrics,
        path: &Path,
    ) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let artifact = DeepJepaCapabilityArtifact {
            model_type: "DeepNeuralJepa-PureRust-v1".to_string(),
            metrics: metrics.clone(),
            model: self.clone(),
        };
        let json = serde_json::to_string_pretty(&artifact)
            .map_err(|e| std::io::Error::other(format!("serialize error: {e}")))?;
        fs::write(path, json)
    }

    /// Load a previously trained `neural_jepa_capability.json` artifact.
    pub fn load_capability_json(path: &Path) -> std::io::Result<(Self, DeepJepaTrainMetrics)> {
        let raw = fs::read_to_string(path)?;
        let artifact: DeepJepaCapabilityArtifact = serde_json::from_str(&raw)
            .map_err(|e| std::io::Error::other(format!("deserialize error: {e}")))?;
        Ok((artifact.model, artifact.metrics))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_trend_bars(n: usize) -> Vec<Bar> {
        (0..n)
            .map(|i| {
                let close = 50_000.0 * (1.0 + 0.003 * (i as f64));
                let vol = 100.0 + (i as f64) * 2.5;
                Bar::new((i as i64) * 300, close - 5.0, close + 10.0, close - 10.0, close, vol)
            })
            .collect()
    }

    #[test]
    fn streaming_on_bar_matches_batch_evaluate_series_causally() {
        let cfg = RustJepaConfig::default();
        let bars = make_trend_bars(64);

        let mut streaming = JepaEngine::new(cfg);
        let mut streamed_snapshots = Vec::with_capacity(bars.len());
        for bar in &bars {
            let snap = streaming
                .on_bar(bar.clone())
                .expect("on_bar should return a snapshot");
            streamed_snapshots.push(snap);
        }

        let batch_snapshots = JepaEngine::new(cfg).evaluate_series(&bars);
        assert_eq!(streamed_snapshots.len(), batch_snapshots.len());

        for (idx, (s, b)) in streamed_snapshots
            .iter()
            .zip(batch_snapshots.iter())
            .enumerate()
        {
            assert_eq!(s.regime, b.regime, "regime mismatch at bar {idx}");
            assert!(
                (s.uncertainty - b.uncertainty).abs() < 1e-12,
                "uncertainty mismatch at bar {idx}"
            );
            assert!(
                (s.prediction_error - b.prediction_error).abs() < 1e-12,
                "prediction_error mismatch at bar {idx}"
            );
            assert!(
                (s.efficiency_ratio - b.efficiency_ratio).abs() < 1e-12,
                "efficiency_ratio mismatch at bar {idx}"
            );
            assert_eq!(
                s.anomaly_alert, b.anomaly_alert,
                "anomaly_alert mismatch at bar {idx}"
            );
            assert_eq!(s.bar_count, b.bar_count, "bar_count mismatch at bar {idx}");
        }
    }

    #[test]
    fn rolling_window_is_bounded_at_256_bars() {
        let mut engine = JepaEngine::default();
        let bars = make_trend_bars(300);
        let mut last_count = 0;
        for bar in bars {
            if let Some(snap) = engine.on_bar(bar) {
                last_count = snap.bar_count;
            }
        }
        assert_eq!(last_count, JEPA_MAX_WINDOW);
    }

    #[test]
    fn multi_symbol_jepa_tracks_all_six_symbols_independently() {
        use crate::engines::screener::{
            synthetic_probe_bars, FIVE_DAY_30M_BARS, SUPPORTED_SYMBOLS,
        };

        let cfg = RustJepaConfig::default();
        let mut multi = MultiSymbolJepaEngine::new(cfg);

        for &symbol in &SUPPORTED_SYMBOLS {
            let bars = synthetic_probe_bars(symbol, FIVE_DAY_30M_BARS);
            let mut single = JepaEngine::new(cfg);
            let mut last_single = None;
            let mut last_multi = None;

            for bar in bars {
                last_single = single.on_bar(bar.clone());
                last_multi = multi.on_bar(symbol, bar);
            }

            let expected = last_single.expect("single engine should produce snapshot");
            let actual = last_multi.expect("multi engine should produce snapshot");
            assert_eq!(
                actual, expected,
                "MultiSymbolJepaEngine diverged from independent JepaEngine for {symbol}"
            );
            assert!(
                actual.uncertainty.is_finite(),
                "uncertainty must be finite for {symbol}"
            );
            assert!(
                actual.prediction_error.is_finite(),
                "prediction_error must be finite for {symbol}"
            );
            assert_eq!(actual.bar_count, FIVE_DAY_30M_BARS);
        }

        assert_eq!(multi.symbol_count(), SUPPORTED_SYMBOLS.len());
        let snapshots = multi.snapshot_all();
        assert_eq!(snapshots.len(), SUPPORTED_SYMBOLS.len());
        for &symbol in &SUPPORTED_SYMBOLS {
            let snap = snapshots
                .get(symbol)
                .unwrap_or_else(|| panic!("missing snapshot for {symbol}"));
            assert!(snap.uncertainty.is_finite());
            assert!(snap.prediction_error.is_finite());
            assert_eq!(snap.bar_count, FIVE_DAY_30M_BARS);
        }
    }

    fn make_oscillating_bars(n: usize) -> Vec<Bar> {
        let mut bars = Vec::with_capacity(n);
        let mut price = 60_000.0;
        for i in 0..n {
            let t = i as f64;
            let ret = 0.004 * (t * 0.17).sin() + 0.002 * (t * 0.05).cos();
            let open = price;
            let close = (open * (1.0 + ret)).max(100.0);
            let spread = open * (0.003 + 0.0015 * (t * 0.23).abs().sin());
            let high = open.max(close) + spread;
            let low = (open.min(close) - spread).max(1.0);
            let vol = 120.0 + 45.0 * (t * 0.11).sin().abs() + (i % 7) as f64 * 10.0;
            bars.push(Bar::new((i as i64) * 1800, open, high, low, close, vol));
            price = close;
        }
        bars
    }

    #[test]
    fn deep_jepa_training_decreases_loss_and_prevents_collapse() {
        let bars = make_oscillating_bars(160);
        let cfg = DeepJepaConfig {
            epochs: 25,
            batch_size: 16,
            lr: 2e-3,
            seed: 7,
            ..DeepJepaConfig::default()
        };
        let (model, metrics) = DeepNeuralJepa::train_on_bars("BTCUSDT", &bars, cfg);

        assert_eq!(metrics.epochs, 25);
        assert_eq!(metrics.epoch_losses.len(), 25);
        let first_loss = metrics.epoch_losses[0];
        let last_loss = *metrics.epoch_losses.last().unwrap();
        assert!(
            first_loss.is_finite() && last_loss.is_finite(),
            "losses must be finite: first={first_loss}, last={last_loss}"
        );
        assert!(
            last_loss < first_loss,
            "expected training loss to decrease: first={first_loss:.6}, last={last_loss:.6}"
        );
        assert!(
            metrics.val_loss.is_finite() && metrics.val_loss >= 0.0,
            "val_loss must be finite and non-negative"
        );
        assert!(
            metrics.latent_std > 0.05,
            "latent_std should be > 0.05 (no representation collapse), got {}",
            metrics.latent_std
        );

        let inf = model.infer(&bars);
        assert!(!inf.regime.is_empty());
        assert!(inf.prediction_error.is_finite() && inf.prediction_error >= 0.0);
        assert!(inf.anomaly_score.is_finite() && inf.anomaly_score >= 0.0);
        assert!(inf.latent_norm.is_finite() && inf.latent_norm > 0.0);
    }

    #[test]
    fn deep_jepa_ema_target_encoder_diverges_from_init_and_tracks_context() {
        let bars = make_oscillating_bars(120);
        let cfg = DeepJepaConfig {
            epochs: 15,
            batch_size: 16,
            lr: 2e-3,
            ema_tau: 0.99,
            seed: 99,
            ..DeepJepaConfig::default()
        };
        let mut init_rng = XorShift64::new(cfg.seed);
        let init_enc = JepaEncoder::new(cfg.window_len * DEEP_JEPA_NUM_FEATURES, &mut init_rng);

        let (model, _metrics) = DeepNeuralJepa::train_on_bars("ETHUSDT", &bars, cfg);

        let init_to_target: f64 = init_enc
            .fc1
            .weights
            .iter()
            .zip(model.target_encoder.fc1.weights.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        let context_to_target: f64 = model
            .context_encoder
            .fc1
            .weights
            .iter()
            .zip(model.target_encoder.fc1.weights.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        let init_to_context: f64 = init_enc
            .fc1
            .weights
            .iter()
            .zip(model.context_encoder.fc1.weights.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();

        assert!(
            init_to_target > 1e-4,
            "EMA target encoder must diverge from initial weights (diff={init_to_target})"
        );
        assert!(
            context_to_target > 1e-4,
            "EMA target encoder should lag behind context encoder (diff={context_to_target})"
        );
        assert!(
            init_to_context > init_to_target,
            "context encoder should move further from init than EMA target encoder"
        );
    }

    #[test]
    fn deep_jepa_infer_handles_empty_short_and_flat_bars_without_nan() {
        let cfg = DeepJepaConfig {
            epochs: 5,
            batch_size: 8,
            ..DeepJepaConfig::default()
        };

        // 1. Empty bars
        let (empty_model, empty_metrics) = DeepNeuralJepa::train_on_bars("BTCUSDT", &[], cfg);
        assert_eq!(empty_metrics.regime, "INSUFFICIENT_DATA");
        let inf_empty = empty_model.infer(&[]);
        assert_eq!(inf_empty.regime, "WARMUP");
        assert!(inf_empty.prediction_error.is_finite());
        assert!(inf_empty.anomaly_score.is_finite());
        assert!(inf_empty.latent_norm.is_finite());

        // 2. Short bars (< window_len + horizon)
        let short_bars = make_oscillating_bars(5);
        let inf_short = empty_model.infer(&short_bars);
        assert_eq!(inf_short.regime, "WARMUP");
        assert!(inf_short.prediction_error.is_finite());

        // 3. Flat bars (zero price movement, zero volume)
        let flat_bars: Vec<Bar> = (0..64)
            .map(|i| Bar::new((i as i64) * 1800, 50_000.0, 50_000.0, 50_000.0, 50_000.0, 0.0))
            .collect();
        let (flat_model, flat_metrics) = DeepNeuralJepa::train_on_bars("BTCUSDT", &flat_bars, cfg);
        assert!(flat_metrics.train_loss.is_finite());
        assert!(flat_metrics.val_loss.is_finite());
        assert!(flat_metrics.latent_std.is_finite());
        let inf_flat = flat_model.infer(&flat_bars);
        assert!(!inf_flat.regime.is_empty());
        assert!(inf_flat.prediction_error.is_finite());
        assert!(inf_flat.anomaly_score.is_finite());
        assert!(inf_flat.latent_norm.is_finite());
    }
}
