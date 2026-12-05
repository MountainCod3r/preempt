//! A Gemma-3 decoder backend, running the model one layer at a time so the
//! runtime can preempt between layers.
//!
//! Two modes:
//!
//! * **Stage 1** — random weights (`[GemmaBackend::new]`), proving the
//!   layer-by-layer decode and preemption correctness of the architecture.
//! * **Stage 2** — real weights (`[GemmaBackend::from_safetensors]`, feature
//!   `gemma-loader`), mapping the model's safetensors shards onto the decoder.
//!
//! The architecture is faithful to Gemma 3 (`google/gemma-3-27b-it` text
//! config): causal decode, grouped-query attention with QK-norm, RoPE with
//! separate global (1M) / local (10k) bases and linear scaling, alternating
//! sliding-window/full attention (one global layer in six), a GeGLU MLP, the
//! sandwich (pre + post) norm structure, and tied embeddings scaled by
//! `sqrt(hidden)` on input.

use std::time::{Duration, Instant};

use candle_core::{DType, Device, Result, Tensor};

use crate::backend::Backend;

/// Model configuration.
#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub hidden: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    /// Per-head dimension. Explicit (not `hidden / n_heads`): Gemma 3 decouples
    /// the attention width from the model width — e.g. 32 heads of 128 make the
    /// Q/K/V projections 4096/2048 wide inside a 5376-wide residual stream.
    pub head_dim: usize,
    pub vocab: usize,
    /// MLP intermediate size.
    pub intermediate: usize,
    /// Sliding window for "local" attention layers (in tokens).
    pub sliding_window: usize,
    /// RoPE base for *global* (full-attention) layers.
    pub rope_theta: f32,
    /// RoPE base for *local* (sliding-window) layers.
    pub rope_local_base_freq: f32,
    /// Linear RoPE scaling factor (`inv_freq /= factor`).
    pub rope_scaling_factor: f32,
    pub max_len: usize,
    pub eps: f32,
    /// Every `global_every`-th layer uses full attention; the rest are local.
    /// A layer is global when `(layer + 1) % global_every == 0`.
    pub global_every: usize,
    /// Attention score scale is `1 / sqrt(query_pre_attn_scalar)`. Gemma 3 27B
    /// scales by `1/sqrt(168)` — the width-per-head of the *whole* model — rather
    /// than `1/sqrt(head_dim)`.
    pub query_pre_attn_scalar: f32,
    pub logits_chunk_size: usize,
}

impl Config {
    /// A tiny config for Stage 1 correctness tests. `head_dim` is the standard
    /// `hidden / n_heads`, so `n_heads * head_dim == hidden`.
    pub fn tiny() -> Self {
        Config {
            hidden: 256,
            n_layers: 6,
            n_heads: 8,
            n_kv_heads: 2,
            head_dim: 32,
            vocab: 4096,
            intermediate: 1024,
            sliding_window: 64,
            rope_theta: 10_000.0,
            rope_local_base_freq: 10_000.0,
            rope_scaling_factor: 1.0,
            max_len: 2048,
            eps: 1e-6,
            global_every: 6,
            query_pre_attn_scalar: 32.0,
            logits_chunk_size: 4096,
        }
    }

    /// Like [`Config::tiny`], but with `head_dim` decoupled from `hidden /
    /// n_heads` — the Gemma 3 layout — so the projection reshape paths are
    /// exercised even though `n_heads * head_dim != hidden`.
    pub fn tiny_mismatched_head() -> Self {
        let mut c = Config::tiny();
        c.head_dim = 24; // 8 * 24 = 192 != 256
        c
    }

    /// Gemma 3 4B (text config, from `google/gemma-3-4b-it`; the smaller
    /// same-generation sibling of 27B, used for the side-by-side vLLM baseline).
    pub fn gemma3_4b() -> Self {
        Config {
            hidden: 2560,
            n_layers: 34,
            n_heads: 8,
            n_kv_heads: 4,
            head_dim: 256,
            vocab: 262_208,
            intermediate: 10_240,
            sliding_window: 1024,
            rope_theta: 1_000_000.0,
            rope_local_base_freq: 10_000.0,
            rope_scaling_factor: 8.0,
            max_len: 131_072,
            eps: 1e-6,
            global_every: 6,
            query_pre_attn_scalar: 256.0,
            logits_chunk_size: 4096,
        }
    }

    /// Gemma 3 27B (text config, from `google/gemma-3-27b-it` `config.json`).
    pub fn gemma3_27b() -> Self {
        Config {
            hidden: 5376,
            n_layers: 62,
            n_heads: 32,
            n_kv_heads: 16,
            head_dim: 128,
            vocab: 262_208,
            intermediate: 21_504,
            sliding_window: 1024,
            rope_theta: 1_000_000.0,
            rope_local_base_freq: 10_000.0,
            rope_scaling_factor: 8.0,
            max_len: 131_072,
            eps: 1e-6,
            global_every: 6,
            query_pre_attn_scalar: 168.0,
            logits_chunk_size: 4096,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
}

struct Layer {
    w_q: Tensor,   // [hidden, n_heads*head_dim]
    w_k: Tensor,   // [hidden, n_kv_heads*head_dim]
    w_v: Tensor,   // [hidden, n_kv_heads*head_dim]
    w_o: Tensor,   // [n_heads*head_dim, hidden]
    q_norm: Tensor, // [head_dim]
    k_norm: Tensor, // [head_dim]
    w_gate: Tensor, // [hidden, intermediate]
    w_up: Tensor,   // [hidden, intermediate]
    w_down: Tensor, // [intermediate, hidden]
    input_norm: Tensor,       // [hidden]
    post_attn_norm: Tensor,   // [hidden]
    pre_ffn_norm: Tensor,     // [hidden]
    post_ffn_norm: Tensor,    // [hidden]
}

/// Cached cos/sin tables for one RoPE base at the current position.
struct RopeCache {
    cos: Tensor, // [head_dim] (first half == second half, per Gemma 3)
    sin: Tensor, // [head_dim]
}

fn rand(shape: (usize, usize), device: &Device) -> Tensor {
    Tensor::rand(-0.02f32, 0.02f32, shape, device).unwrap()
}

fn rand1(shape: (usize,), device: &Device) -> Tensor {
    Tensor::rand(-0.02f32, 0.02f32, shape, device).unwrap()
}

/// Gemma RMSNorm over the *last* dimension (works for both `[1, hidden]` and
/// `[1, heads, 1, head_dim]`). Gemma's norm is `(1 + weight)`-centered (the
/// weights are initialized to zero) and computes in f32 internally.
fn rms_norm(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    let dtype = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let dim = xf.rank() - 1;
    let n = xf.dim(dim)? as f64;
    let mean_sq = xf.sqr()?.sum_keepdim(dim)?.affine(1.0 / n, 0.0)?;
    let rms = mean_sq.affine(1.0, eps as f64)?.sqrt()?;
    // (1 + weight), matching Gemma's 1-centered RMSNorm.
    let w1 = w.to_dtype(DType::F32)?.affine(1.0, 1.0)?;
    xf.broadcast_div(&rms)?.broadcast_mul(&w1)?.to_dtype(dtype)
}

fn softmax(x: &Tensor, dim: usize) -> Result<Tensor> {
    // Subtract the max for numerical stability — essential in f16, where `exp`
    // overflows at ~11.09 (attention scores on a real model reach that).
    let max = x.max_keepdim(dim)?;
    let e = x.broadcast_sub(&max)?.exp()?;
    let s = e.sum_keepdim(dim)?;
    e.broadcast_div(&s)
}

/// GELU (tanh approximation) — `gelu_pytorch_tanh`, exactly what Gemma 3 uses.
fn gelu(x: &Tensor) -> Result<Tensor> {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    let x3 = x.mul(x)?.mul(x)?;
    let inner = x3.affine(0.044_715, 0.0)?.add(x)?;
    let t = inner.affine(c as f64, 0.0)?.tanh()?;
    let one_plus = t.affine(1.0, 1.0)?;
    x.mul(&one_plus)?.affine(0.5, 0.0)
}

/// Gemma 3 RoPE: `inv_freq[j] = 1/(base^(2j/head_dim)) / scaling`, then the
/// cos/sin of `pos * inv_freq`, duplicated to full `head_dim` length, cast to
/// the compute dtype.
fn rope_cos_sin(
    base: f32,
    scaling: f32,
    pos: usize,
    head_dim: usize,
    device: &Device,
    dtype: DType,
) -> (Tensor, Tensor) {
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; head_dim];
    let mut sin = vec![0.0f32; head_dim];
    for j in 0..half {
        let inv_freq = 1.0 / base.powf(2.0 * j as f32 / head_dim as f32) / scaling;
        let angle = pos as f32 * inv_freq;
        let c = angle.cos();
        let s = angle.sin();
        cos[j] = c;
        cos[j + half] = c;
        sin[j] = s;
        sin[j + half] = s;
    }
    (
        Tensor::from_vec(cos, head_dim, device).unwrap().to_dtype(dtype).unwrap(),
        Tensor::from_vec(sin, head_dim, device).unwrap().to_dtype(dtype).unwrap(),
    )
}

/// Apply RoPE to a `[1, heads, 1, head_dim]` tensor (standard half rotation).
fn rope_apply(x: &Tensor, cos: &Tensor, sin: &Tensor, head_dim: usize) -> Result<Tensor> {
    let half = head_dim / 2;
    let x1 = x.narrow(3, 0, half)?;
    let x2 = x.narrow(3, half, half)?;
    let c = cos.narrow(0, 0, half)?.reshape((1, 1, 1, half))?;
    let s = sin.narrow(0, 0, half)?.reshape((1, 1, 1, half))?;
    let o1 = x1.broadcast_mul(&c)?.sub(&x2.broadcast_mul(&s)?)?;
    let o2 = x2.broadcast_mul(&c)?.add(&x1.broadcast_mul(&s)?)?;
    Tensor::cat(&[o1, o2], 3)
}

pub struct GemmaBackend {
    cfg: Config,
    head_dim: usize,
    device: Device,
    /// Compute/weight dtype (f32 for random-weight Stage 1, f16 for the real
    /// model so 27B fits in 128 GB).
    dtype: DType,
    embed: Tensor,       // [vocab, hidden]
    layers: Vec<Layer>,
    final_norm: Tensor,  // [hidden]
    /// Contiguous `[hidden, chunk]` slices of the tied `lm_head` (= `embed^T`).
    lm_chunks: Vec<Tensor>,
    embed_scale: f32,    // sqrt(hidden)
    residual: Option<Tensor>, // [1, hidden]
    k_cache: Vec<Option<Tensor>>, // per layer: [1, n_kv_heads, seq, head_dim]
    v_cache: Vec<Option<Tensor>>,
    rope_global: Option<RopeCache>,
    rope_local: Option<RopeCache>,
    pending_steer: Option<Vec<f32>>,
    /// A deferred KV-cache truncation (set by `truncate_to`, applied on the next
    /// `begin_token` — which runs on the engine thread, where the CUDA context
    /// is current).
    pending_truncate: Option<usize>,
    layer_times: Vec<Duration>,
    /// Per-chunk `lm_head` durations (interior mutability: `logits_chunk` is `&self`).
    logits_times: std::cell::RefCell<Vec<Duration>>,
}

impl GemmaBackend {
    fn build(cfg: Config, device: Device, embed: Tensor, layers: Vec<Layer>, final_norm: Tensor) -> Self {
        let head_dim = cfg.head_dim();
        assert_eq!(cfg.n_heads % cfg.n_kv_heads, 0, "n_heads must divide n_kv_heads");

        // Tied embeddings: `lm_head = embed^T`, sliced into contiguous chunks so
        // `logits_chunk` always multiplies against a dense matrix.
        let lm_head = embed.transpose(0, 1).unwrap().contiguous().unwrap();
        let chunk_size = if cfg.logits_chunk_size == 0 || cfg.logits_chunk_size >= cfg.vocab {
            cfg.vocab
        } else {
            cfg.logits_chunk_size
        };
        let n_chunks = cfg.vocab.div_ceil(chunk_size);
        let mut lm_chunks = Vec::with_capacity(n_chunks);
        for i in 0..n_chunks {
            let start = i * chunk_size;
            let end = (start + chunk_size).min(cfg.vocab);
            lm_chunks.push(lm_head.narrow(1, start, end - start).unwrap().contiguous().unwrap());
        }

        GemmaBackend {
            cfg,
            head_dim,
            device,
            dtype: embed.dtype(),
            embed,
            layers,
            final_norm,
            lm_chunks,
            embed_scale: (cfg.hidden as f32).sqrt(),
            residual: None,
            k_cache: vec![None; cfg.n_layers],
            v_cache: vec![None; cfg.n_layers],
            rope_global: None,
            rope_local: None,
            pending_steer: None,
            pending_truncate: None,
            layer_times: Vec::new(),
            logits_times: std::cell::RefCell::new(Vec::new()),
        }
    }

    /// Build a backend with random weights on the given device (CPU or CUDA).
    pub fn new_on(cfg: Config, device: Device) -> Self {
        let head_dim = cfg.head_dim();
        let embed = rand((cfg.vocab, cfg.hidden), &device);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(Layer {
                w_q: rand((cfg.hidden, cfg.n_heads * head_dim), &device),
                w_k: rand((cfg.hidden, cfg.n_kv_heads * head_dim), &device),
                w_v: rand((cfg.hidden, cfg.n_kv_heads * head_dim), &device),
                w_o: rand((cfg.n_heads * head_dim, cfg.hidden), &device),
                q_norm: rand1((head_dim,), &device),
                k_norm: rand1((head_dim,), &device),
                w_gate: rand((cfg.hidden, cfg.intermediate), &device),
                w_up: rand((cfg.hidden, cfg.intermediate), &device),
                w_down: rand((cfg.intermediate, cfg.hidden), &device),
                input_norm: rand1((cfg.hidden,), &device),
                post_attn_norm: rand1((cfg.hidden,), &device),
                pre_ffn_norm: rand1((cfg.hidden,), &device),
                post_ffn_norm: rand1((cfg.hidden,), &device),
            });
        }
        let final_norm = rand1((cfg.hidden,), &device);
        Self::build(cfg, device, embed, layers, final_norm)
    }

    pub fn new(cfg: Config) -> Self {
        Self::new_on(cfg, Device::Cpu)
    }

    #[cfg(feature = "cuda")]
    pub fn cuda(cfg: Config, ordinal: usize) -> candle_core::Result<Self> {
        Ok(Self::new_on(cfg, Device::new_cuda(ordinal)?))
    }

    pub fn layer_times(&self) -> &[Duration] {
        &self.layer_times
    }

    /// Per-chunk `lm_head` durations.
    pub fn logits_times(&self) -> std::cell::Ref<'_, Vec<Duration>> {
        self.logits_times.borrow()
    }

    /// Clear accumulated layer timings (to time a clean post-warm-up pass).
    pub fn clear_layer_times(&mut self) {
        self.layer_times.clear();
    }

    /// Clear accumulated `lm_head` chunk timings.
    pub fn clear_logits_times(&self) {
        self.logits_times.borrow_mut().clear();
    }

    /// Whether layer `layer` uses full (global) attention.
    fn is_global(&self, layer: usize) -> bool {
        (layer % self.cfg.global_every) == (self.cfg.global_every - 1)
    }
}

impl Backend for GemmaBackend {
    fn n_layers(&self) -> usize {
        self.cfg.n_layers
    }

    fn vocab(&self) -> usize {
        self.cfg.vocab
    }

    fn begin_token(&mut self, token: u32, pos: usize) {
        // Apply a deferred truncation (rollback to `len`) before embedding the
        // next token. This runs on the engine thread, so the CUDA narrow/copy is
        // safe here.
        if let Some(len) = self.pending_truncate.take() {
            for layer in 0..self.cfg.n_layers {
                if let Some(k) = self.k_cache[layer].as_ref() {
                    if k.dim(2).unwrap() > len {
                        self.k_cache[layer] = Some(k.narrow(2, 0, len).unwrap().contiguous().unwrap());
                    }
                }
                if let Some(v) = self.v_cache[layer].as_ref() {
                    if v.dim(2).unwrap() > len {
                        self.v_cache[layer] = Some(v.narrow(2, 0, len).unwrap().contiguous().unwrap());
                    }
                }
            }
            self.residual = None;
            self.rope_global = None;
            self.rope_local = None;
        }

        // Scaled embedding (Gemma 3 multiplies the input embedding by sqrt(hidden)).
        let mut e = self
            .embed
            .narrow(0, token as usize, 1)
            .unwrap()
            .affine(self.embed_scale as f64, 0.0)
            .unwrap();
        if let Some(delta) = self.pending_steer.take() {
            let dt = Tensor::from_vec(delta, (1, self.cfg.hidden), &self.device)
                .unwrap()
                .to_dtype(self.dtype)
                .unwrap();
            e = e.add(&dt).unwrap();
        }
        // RoPE tables for this position: one per base (global vs local layers).
        // Gemma 3 applies the linear scaling (factor) to *global* (full-attention)
        // layers only; local (sliding-window) layers use the default rope with no
        // scaling.
        let (gc, gs) = rope_cos_sin(
            self.cfg.rope_theta,
            self.cfg.rope_scaling_factor,
            pos,
            self.head_dim,
            &self.device,
            self.dtype,
        );
        let (lc, ls) = rope_cos_sin(
            self.cfg.rope_local_base_freq,
            1.0,
            pos,
            self.head_dim,
            &self.device,
            self.dtype,
        );
        self.rope_global = Some(RopeCache { cos: gc, sin: gs });
        self.rope_local = Some(RopeCache { cos: lc, sin: ls });
        self.residual = Some(e);
    }

    fn steer(&mut self, delta: &[f32]) {
        if self.residual.is_some() {
            let dt = Tensor::from_vec(delta.to_vec(), (1, self.cfg.hidden), &self.device)
                .unwrap()
                .to_dtype(self.dtype)
                .unwrap();
            let r = self.residual.take().unwrap();
            self.residual = Some(r.add(&dt).unwrap());
        } else {
            self.pending_steer = Some(delta.to_vec());
        }
    }

    fn run_layer(&mut self, layer: usize) -> bool {
        let t0 = Instant::now();
        let n_heads = self.cfg.n_heads;
        let n_kv_heads = self.cfg.n_kv_heads;
        let head_dim = self.head_dim;
        let group = n_heads / n_kv_heads;
        let eps = self.cfg.eps;

        let h0 = self.residual.as_ref().unwrap();

        // ---- attention (sandwich norm: input_norm → attn → post_attn_norm → +residual) ----
        let residual = h0.clone();
        let x = rms_norm(h0, &self.layers[layer].input_norm, eps).unwrap();
        let q = x
            .matmul(&self.layers[layer].w_q)
            .unwrap()
            .reshape((1, n_heads, 1, head_dim))
            .unwrap();
        let k = x
            .matmul(&self.layers[layer].w_k)
            .unwrap()
            .reshape((1, n_kv_heads, 1, head_dim))
            .unwrap();
        let v = x
            .matmul(&self.layers[layer].w_v)
            .unwrap()
            .reshape((1, n_kv_heads, 1, head_dim))
            .unwrap();

        // QK-norm over head_dim.
        let q = rms_norm(&q, &self.layers[layer].q_norm, eps).unwrap();
        let k = rms_norm(&k, &self.layers[layer].k_norm, eps).unwrap();

        // RoPE with the layer's base (global vs local).
        let rope = if self.is_global(layer) {
            self.rope_global.as_ref().unwrap()
        } else {
            self.rope_local.as_ref().unwrap()
        };
        let q = rope_apply(&q, &rope.cos, &rope.sin, head_dim).unwrap();
        let k = rope_apply(&k, &rope.cos, &rope.sin, head_dim).unwrap();

        // Append k/v to the growing cache.
        let (k_cache, v_cache) = {
            let kc = match self.k_cache[layer].as_ref() {
                Some(prev) => Tensor::cat(&[prev, &k], 2).unwrap(),
                None => k,
            };
            let vc = match self.v_cache[layer].as_ref() {
                Some(prev) => Tensor::cat(&[prev, &v], 2).unwrap(),
                None => v,
            };
            (kc, vc)
        };

        // Sliding window: local layers attend only to the recent window.
        let seq = k_cache.dim(2).unwrap();
        let is_global = self.is_global(layer);
        let (k_eff, v_eff) = if is_global {
            (k_cache.clone(), v_cache.clone())
        } else {
            let start = seq.saturating_sub(self.cfg.sliding_window);
            (
                k_cache.narrow(2, start, seq - start).unwrap(),
                v_cache.narrow(2, start, seq - start).unwrap(),
            )
        };
        let eff_seq = k_eff.dim(2).unwrap();

        // GQA: expand each KV head across its `group` query heads.
        let k_rep = k_eff
            .unsqueeze(2)
            .unwrap()
            .repeat((1, 1, group, 1, 1))
            .unwrap()
            .reshape((1, n_heads, eff_seq, head_dim))
            .unwrap();
        let v_rep = v_eff
            .unsqueeze(2)
            .unwrap()
            .repeat((1, 1, group, 1, 1))
            .unwrap()
            .reshape((1, n_heads, eff_seq, head_dim))
            .unwrap();

        let scale = 1.0 / (self.cfg.query_pre_attn_scalar as f64).sqrt();
        let att = q.matmul(&k_rep.transpose(2, 3).unwrap()).unwrap();
        let att = softmax(&att.affine(scale, 0.0).unwrap(), 3).unwrap();
        let attn_out = att
            .matmul(&v_rep)
            .unwrap()
            .reshape((1, n_heads * head_dim))
            .unwrap()
            .matmul(&self.layers[layer].w_o)
            .unwrap();
        let attn_out = rms_norm(&attn_out, &self.layers[layer].post_attn_norm, eps).unwrap();
        let h1 = residual.add(&attn_out).unwrap();

        // ---- MLP (sandwich norm: pre_ffn_norm → mlp → post_ffn_norm → +residual) ----
        let residual = h1.clone();
        let x = rms_norm(&h1, &self.layers[layer].pre_ffn_norm, eps).unwrap();
        let gate = x.matmul(&self.layers[layer].w_gate).unwrap();
        let up = x.matmul(&self.layers[layer].w_up).unwrap();
        let mlp = gelu(&gate)
            .unwrap()
            .mul(&up)
            .unwrap()
            .matmul(&self.layers[layer].w_down)
            .unwrap();
        let mlp = rms_norm(&mlp, &self.layers[layer].post_ffn_norm, eps).unwrap();
        let h2 = residual.add(&mlp).unwrap();

        self.residual = Some(h2);
        self.k_cache[layer] = Some(k_cache);
        self.v_cache[layer] = Some(v_cache);
        // On CUDA the kernels launch asynchronously; synchronize so the recorded
        // layer time reflects actual execution (and a preempted layer is truly
        // quiescent). A no-op on CPU.
        self.device.synchronize().unwrap();
        self.layer_times.push(t0.elapsed());
        layer + 1 == self.cfg.n_layers
    }

    fn logits_chunks(&self) -> usize {
        self.lm_chunks.len()
    }

    fn logits_chunk(&self, i: usize) -> Vec<f32> {
        let t0 = Instant::now();
        let h = self.residual.as_ref().unwrap();
        // The final norm is recomputed per chunk; it is O(hidden) and negligible
        // next to the O(hidden * chunk) matmul this splits.
        let x = rms_norm(h, &self.final_norm, self.cfg.eps).unwrap();
        let out = x
            .matmul(&self.lm_chunks[i])
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // On CUDA the `to_vec1` host copy synchronizes the kernel, so this
        // reflects actual execution (a no-op concern on CPU).
        self.logits_times.borrow_mut().push(t0.elapsed());
        out
    }

    fn fork(&self) -> Self {
        GemmaBackend {
            cfg: self.cfg,
            head_dim: self.head_dim,
            device: self.device.clone(),
            dtype: self.dtype,
            embed: self.embed.clone(),
            layers: self.layers.iter().map(clone_layer).collect(),
            final_norm: self.final_norm.clone(),
            lm_chunks: self.lm_chunks.clone(),
            embed_scale: self.embed_scale,
            residual: self.residual.clone(),
            k_cache: self.k_cache.clone(),
            v_cache: self.v_cache.clone(),
            rope_global: self.rope_global.as_ref().map(clone_rope),
            rope_local: self.rope_local.as_ref().map(clone_rope),
            pending_steer: self.pending_steer.clone(),
            pending_truncate: None,
            layer_times: Vec::new(),
            logits_times: std::cell::RefCell::new(Vec::new()),
        }
    }

    fn truncate_to(&mut self, len: usize) {
        // Defer the KV narrow (a CUDA copy) to the next `begin_token`, which runs
        // on the engine thread where the CUDA context is current. `Session::truncate_to`
        // has already truncated the sequence and reset pos/state.
        self.pending_truncate = Some(len);
    }
}

fn clone_layer(l: &Layer) -> Layer {
    Layer {
        w_q: l.w_q.clone(),
        w_k: l.w_k.clone(),
        w_v: l.w_v.clone(),
        w_o: l.w_o.clone(),
        q_norm: l.q_norm.clone(),
        k_norm: l.k_norm.clone(),
        w_gate: l.w_gate.clone(),
        w_up: l.w_up.clone(),
        w_down: l.w_down.clone(),
        input_norm: l.input_norm.clone(),
        post_attn_norm: l.post_attn_norm.clone(),
        pre_ffn_norm: l.pre_ffn_norm.clone(),
        post_ffn_norm: l.post_ffn_norm.clone(),
    }
}

fn clone_rope(r: &RopeCache) -> RopeCache {
    RopeCache {
        cos: r.cos.clone(),
        sin: r.sin.clone(),
    }
}

// ---------------------------------------------------------------------------
// Weight loading (feature `gemma-loader`)
// ---------------------------------------------------------------------------

#[cfg(feature = "gemma-loader")]
mod load {
    use std::collections::HashMap;
    use std::path::Path;

    use candle_core::{Device, Tensor};
    use half::{bf16, f16};
    use safetensors::tensor::TensorView;
    use safetensors::{Dtype, SafeTensors};

    use super::{Config, GemmaBackend, Layer};

    /// Errors from loading Gemma 3 weights.
    #[derive(Debug)]
    pub enum LoadError {
        Io(std::io::Error),
        Safetensors(safetensors::SafeTensorError),
        Candle(candle_core::Error),
        Missing(String),
        UnsupportedDtype(String),
        Shape { name: String, expected: Vec<usize>, got: Vec<usize> },
    }

    impl std::fmt::Display for LoadError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                LoadError::Io(e) => write!(f, "io: {e}"),
                LoadError::Safetensors(e) => write!(f, "safetensors: {e}"),
                LoadError::Candle(e) => write!(f, "candle: {e}"),
                LoadError::Missing(n) => write!(f, "missing tensor: {n}"),
                LoadError::UnsupportedDtype(d) => write!(f, "unsupported dtype: {d}"),
                LoadError::Shape { name, expected, got } => {
                    write!(f, "shape mismatch for {name}: expected {expected:?}, got {got:?}")
                }
            }
        }
    }

    impl std::error::Error for LoadError {}

    impl From<std::io::Error> for LoadError {
        fn from(e: std::io::Error) -> Self {
            LoadError::Io(e)
        }
    }
    impl From<safetensors::SafeTensorError> for LoadError {
        fn from(e: safetensors::SafeTensorError) -> Self {
            LoadError::Safetensors(e)
        }
    }
    impl From<candle_core::Error> for LoadError {
        fn from(e: candle_core::Error) -> Self {
            LoadError::Candle(e)
        }
    }

    /// Convert a safetensors view to a candle tensor of `target` dtype on `device`.
    fn view_to_tensor(
        view: &TensorView<'_>,
        target: candle_core::DType,
        device: &Device,
    ) -> Result<Tensor, LoadError> {
        let shape = view.shape().to_vec();
        let data = view.data();
        match target {
            candle_core::DType::F32 => {
                let out: Vec<f32> = match view.dtype() {
                    Dtype::F32 => data
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect(),
                    Dtype::F16 => data
                        .chunks_exact(2)
                        .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                        .collect(),
                    Dtype::BF16 => data
                        .chunks_exact(2)
                        .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                        .collect(),
                    other => return Err(LoadError::UnsupportedDtype(format!("{other:?}"))),
                };
                Tensor::from_vec(out, shape, device).map_err(LoadError::Candle)
            }
            candle_core::DType::F16 => {
                let out: Vec<f16> = match view.dtype() {
                    Dtype::F32 => data
                        .chunks_exact(4)
                        .map(|b| f16::from_f32(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
                        .collect(),
                    Dtype::F16 => data
                        .chunks_exact(2)
                        .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                        .collect(),
                    Dtype::BF16 => data
                        .chunks_exact(2)
                        .map(|b| {
                            f16::from_f32(bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                        })
                        .collect(),
                    other => return Err(LoadError::UnsupportedDtype(format!("{other:?}"))),
                };
                Tensor::from_vec(out, shape, device).map_err(LoadError::Candle)
            }
            candle_core::DType::BF16 => {
                let out: Vec<bf16> = match view.dtype() {
                    Dtype::F32 => data
                        .chunks_exact(4)
                        .map(|b| bf16::from_f32(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
                        .collect(),
                    Dtype::F16 => data
                        .chunks_exact(2)
                        .map(|b| {
                            bf16::from_f32(f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                        })
                        .collect(),
                    Dtype::BF16 => data
                        .chunks_exact(2)
                        .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                        .collect(),
                    other => return Err(LoadError::UnsupportedDtype(format!("{other:?}"))),
                };
                Tensor::from_vec(out, shape, device).map_err(LoadError::Candle)
            }
            other => Err(LoadError::UnsupportedDtype(format!("target {other:?}"))),
        }
    }

    /// Read every `*.safetensors` shard in `dir`, keeping only the
    /// `language_model.*` (text) tensors, converted to `dtype` on `device`.
    fn read_shards(
        dir: &Path,
        device: &Device,
        dtype: candle_core::DType,
    ) -> Result<HashMap<String, Tensor>, LoadError> {
        let mut map = HashMap::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("safetensors") {
                continue;
            }
            let bytes = std::fs::read(&path)?;
            let st = SafeTensors::deserialize(&bytes)?;
            for (name, view) in st.tensors() {
                if !name.starts_with("language_model.") {
                    continue; // skip vision tower / multimodal projector
                }
                let t = view_to_tensor(&view, dtype, device)?;
                map.insert(name, t);
            }
        }
        Ok(map)
    }

    fn get<'a>(m: &'a HashMap<String, Tensor>, name: &str) -> Result<&'a Tensor, LoadError> {
        m.get(name).ok_or_else(|| LoadError::Missing(name.to_string()))
    }

    /// Fetch `name` and verify its shape is exactly `expected`.
    fn get_shaped(
        m: &HashMap<String, Tensor>,
        name: &str,
        expected: &[usize],
    ) -> Result<Tensor, LoadError> {
        let t = get(m, name)?.clone();
        let got = t.dims().to_vec();
        if got != expected {
            return Err(LoadError::Shape {
                name: name.to_string(),
                expected: expected.to_vec(),
                got,
            });
        }
        Ok(t)
    }

    /// Fetch a linear projection weight and transpose it from HF's `[out, in]`
    /// layout to the decoder's `[in, out]` layout.
    fn get_proj(m: &HashMap<String, Tensor>, name: &str, expected: &[usize]) -> Result<Tensor, LoadError> {
        let t = get_shaped(m, name, expected)?;
        t.transpose(0, 1)
            .map_err(LoadError::Candle)?
            .contiguous()
            .map_err(LoadError::Candle)
    }

    fn layer_prefix(i: usize) -> String {
        format!("language_model.model.layers.{i}.")
    }

    fn load_layer(m: &HashMap<String, Tensor>, cfg: &Config, i: usize) -> Result<Layer, LoadError> {
        let p = layer_prefix(i);
        let hidden = cfg.hidden;
        let inter = cfg.intermediate;
        let hd = cfg.head_dim;
        let qk = cfg.n_heads * hd;
        let kv = cfg.n_kv_heads * hd;

        Ok(Layer {
            w_q: get_proj(m, &format!("{p}self_attn.q_proj.weight"), &[qk, hidden])?,
            w_k: get_proj(m, &format!("{p}self_attn.k_proj.weight"), &[kv, hidden])?,
            w_v: get_proj(m, &format!("{p}self_attn.v_proj.weight"), &[kv, hidden])?,
            w_o: get_proj(m, &format!("{p}self_attn.o_proj.weight"), &[hidden, qk])?,
            q_norm: get_shaped(m, &format!("{p}self_attn.q_norm.weight"), &[hd])?,
            k_norm: get_shaped(m, &format!("{p}self_attn.k_norm.weight"), &[hd])?,
            w_gate: get_proj(m, &format!("{p}mlp.gate_proj.weight"), &[inter, hidden])?,
            w_up: get_proj(m, &format!("{p}mlp.up_proj.weight"), &[inter, hidden])?,
            w_down: get_proj(m, &format!("{p}mlp.down_proj.weight"), &[hidden, inter])?,
            input_norm: get_shaped(m, &format!("{p}input_layernorm.weight"), &[hidden])?,
            post_attn_norm: get_shaped(m, &format!("{p}post_attention_layernorm.weight"), &[hidden])?,
            pre_ffn_norm: get_shaped(m, &format!("{p}pre_feedforward_layernorm.weight"), &[hidden])?,
            post_ffn_norm: get_shaped(m, &format!("{p}post_feedforward_layernorm.weight"), &[hidden])?,
        })
    }

    impl GemmaBackend {
        /// Load a Gemma 3 model from a directory of safetensors shards onto the
        /// given device, transposing projections and tying embeddings.
        ///
        /// `cfg` must match the checkpoint exactly (see [`Config::gemma3_27b`]).
        /// `dtype` is the compute dtype: `F32` for tests, `F16` for the 27B
        /// model (to fit in 128 GB of unified memory).
        pub fn from_safetensors_on(
            dir: &Path,
            cfg: Config,
            device: Device,
            dtype: candle_core::DType,
        ) -> Result<GemmaBackend, LoadError> {
            let m = read_shards(dir, &device, dtype)?;

            let embed = get_shaped(
                &m,
                "language_model.model.embed_tokens.weight",
                &[cfg.vocab, cfg.hidden],
            )?;
            let final_norm = get_shaped(
                &m,
                "language_model.model.norm.weight",
                &[cfg.hidden],
            )?;
            let mut layers = Vec::with_capacity(cfg.n_layers);
            for i in 0..cfg.n_layers {
                layers.push(load_layer(&m, &cfg, i)?);
            }

            Ok(GemmaBackend::build(cfg, device, embed, layers, final_norm))
        }

        /// CPU, f32 convenience wrapper around [`GemmaBackend::from_safetensors_on`].
        pub fn from_safetensors(dir: &Path, cfg: Config) -> Result<GemmaBackend, LoadError> {
            Self::from_safetensors_on(dir, cfg, Device::Cpu, candle_core::DType::F32)
        }

        /// CPU, f16 convenience wrapper around [`GemmaBackend::from_safetensors_on`].
        pub fn from_safetensors_f16(dir: &Path, cfg: Config) -> Result<GemmaBackend, LoadError> {
            Self::from_safetensors_on(dir, cfg, Device::Cpu, candle_core::DType::F16)
        }

        /// CPU, bf16 convenience wrapper around [`GemmaBackend::from_safetensors_on`].
        /// bf16 is Gemma 3's native dtype: it has f32's exponent range, so the
        /// model's large MLP intermediates don't overflow (f16's 65504 max does).
        pub fn from_safetensors_bf16(dir: &Path, cfg: Config) -> Result<GemmaBackend, LoadError> {
            Self::from_safetensors_on(dir, cfg, Device::Cpu, candle_core::DType::BF16)
        }

        /// CUDA, bf16 convenience wrapper (requires the `cuda` feature).
        #[cfg(feature = "cuda")]
        pub fn from_safetensors_cuda(
            dir: &Path,
            cfg: Config,
            ordinal: usize,
        ) -> Result<GemmaBackend, LoadError> {
            let device = Device::new_cuda(ordinal).map_err(LoadError::Candle)?;
            Self::from_safetensors_on(dir, cfg, device, candle_core::DType::BF16)
        }
    }
}

#[cfg(feature = "gemma-loader")]
pub use load::LoadError;
