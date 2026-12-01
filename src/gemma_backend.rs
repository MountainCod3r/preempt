//! A Gemma-3-style decoder backend, running the model one layer at a time so the
//! runtime can preempt between layers.
//!
//! Stage 1 of the real-model integration: the architecture is faithful (causal
//! decoder, grouped-query attention, RoPE, alternating sliding-window/full
//! attention layers, GeGLU MLP, RMSNorm), but the weights are **random** — the
//! goal is to prove the layer-by-layer decode and preemption correctness before
//! loading real Gemma 3 27B weights (Stage 2).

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
    /// RoPE base.
    pub rope_theta: f32,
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
    w_q: Tensor, // [hidden, n_heads*head_dim]
    w_k: Tensor, // [hidden, n_kv_heads*head_dim]
    w_v: Tensor, // [hidden, n_kv_heads*head_dim]
    w_o: Tensor, // [n_heads*head_dim, hidden]
    w_gate: Tensor, // [hidden, intermediate]
    w_up: Tensor, // [hidden, intermediate]
    w_down: Tensor, // [intermediate, hidden]
    norm1: Tensor, // [hidden]
    norm2: Tensor, // [hidden]
}

fn rand(shape: (usize, usize), device: &Device) -> Tensor {
    Tensor::rand(-0.02f32, 0.02f32, shape, device).unwrap()
}

fn rand1(shape: (usize,), device: &Device) -> Tensor {
    Tensor::rand(-0.02f32, 0.02f32, shape, device).unwrap()
}

fn rms_norm(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    let n = x.dim(1)? as f64;
    let mean_sq = x.sqr()?.sum(1)?.affine(1.0 / n, 0.0)?;
    let rms = mean_sq.affine(1.0, eps as f64)?.sqrt()?.unsqueeze(1)?;
    x.broadcast_div(&rms)?.broadcast_mul(w)
}

fn softmax(x: &Tensor, dim: usize) -> Result<Tensor> {
    let e = x.exp()?;
    let s = e.sum_keepdim(dim)?;
    e.broadcast_div(&s)
}

/// GELU (tanh approximation; exact enough for random-weight correctness).
fn gelu(x: &Tensor) -> Result<Tensor> {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    let x3 = x.mul(x)?.mul(x)?;
    let inner = x3.affine(0.044_715, 0.0)?.add(x)?;
    let t = inner.affine(c as f64, 0.0)?.tanh()?;
    let one_plus = t.affine(1.0, 1.0)?;
    x.mul(&one_plus)?.affine(0.5, 0.0)
}

pub struct GemmaBackend {
    cfg: Config,
    head_dim: usize,
    device: Device,
    embed: Tensor, // [vocab, hidden]
    layers: Vec<Layer>,
    final_norm: Tensor, // [hidden]
    lm_chunks: Vec<Tensor>, // contiguous [hidden, chunk] slices of lm_head
    residual: Option<Tensor>, // [1, hidden]
    k_cache: Vec<Option<Tensor>>, // per layer: [1, n_kv_heads, seq, head_dim]
    v_cache: Vec<Option<Tensor>>,
    rope_cos: Option<Tensor>, // [1, 1, 1, head_dim/2] for the current position
    rope_sin: Option<Tensor>,
    pending_steer: Option<Vec<f32>>,
    layer_times: Vec<Duration>,
}

impl GemmaBackend {
    pub fn new_on(cfg: Config, device: Device) -> Self {
        let head_dim = cfg.head_dim();
        assert_eq!(cfg.n_heads % cfg.n_kv_heads, 0, "n_heads must divide n_kv_heads");

        let embed = rand((cfg.vocab, cfg.hidden), &device);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut k_cache = Vec::with_capacity(cfg.n_layers);
        let mut v_cache = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(Layer {
                w_q: rand((cfg.hidden, cfg.n_heads * head_dim), &device),
                w_k: rand((cfg.hidden, cfg.n_kv_heads * head_dim), &device),
                w_v: rand((cfg.hidden, cfg.n_kv_heads * head_dim), &device),
                w_o: rand((cfg.n_heads * head_dim, cfg.hidden), &device),
                w_gate: rand((cfg.hidden, cfg.intermediate), &device),
                w_up: rand((cfg.hidden, cfg.intermediate), &device),
                w_down: rand((cfg.intermediate, cfg.hidden), &device),
                norm1: rand1((cfg.hidden,), &device),
                norm2: rand1((cfg.hidden,), &device),
            });
            k_cache.push(None);
            v_cache.push(None);
        }

        // Slice the lm_head into contiguous chunks (tiled-lm_head preemption).
        let lm_head = rand((cfg.hidden, cfg.vocab), &device);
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
        let final_norm = rand1((cfg.hidden,), &device);

        GemmaBackend {
            cfg,
            head_dim,
            device,
            embed,
            layers,
            final_norm,
            lm_chunks,
            residual: None,
            k_cache,
            v_cache,
            rope_cos: None,
            rope_sin: None,
            pending_steer: None,
            layer_times: Vec::new(),
        }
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

    /// Apply RoPE to a `[1, heads, 1, head_dim]` tensor using the cached cos/sin.
    fn apply_rope(&self, x: &Tensor, heads: usize) -> Result<Tensor> {
        let half = self.head_dim / 2;
        let cos = self.rope_cos.as_ref().unwrap();
        let sin = self.rope_sin.as_ref().unwrap();
        let x2 = x.reshape((1, heads, 1, half, 2))?;
        let even = x2.narrow(4, 0, 1)?.squeeze(4)?;
        let odd = x2.narrow(4, 1, 1)?.squeeze(4)?;
        let even_rot = even.broadcast_mul(cos)?.sub(&odd.broadcast_mul(sin)?)?;
        let odd_rot = even.broadcast_mul(sin)?.add(&odd.broadcast_mul(cos)?)?;
        Tensor::stack(&[even_rot.unsqueeze(4)?, odd_rot.unsqueeze(4)?], 4)?
            .reshape((1, heads, 1, self.head_dim))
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
        let mut e = self.embed.narrow(0, token as usize, 1).unwrap(); // [1, hidden]
        if let Some(delta) = self.pending_steer.take() {
            let dt = Tensor::from_vec(delta, (1, self.cfg.hidden), &self.device).unwrap();
            e = e.add(&dt).unwrap();
        }
        // Precompute RoPE cos/sin for this position.
        let half = self.head_dim / 2;
        let mut cos = Vec::with_capacity(half);
        let mut sin = Vec::with_capacity(half);
        for i in 0..half {
            let freq = 1.0 / self.cfg.rope_theta.powf((2 * i) as f32 / self.head_dim as f32);
            let angle = pos as f32 * freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
        self.rope_cos = Some(Tensor::from_vec(cos, (1, 1, 1, half), &self.device).unwrap());
        self.rope_sin = Some(Tensor::from_vec(sin, (1, 1, 1, half), &self.device).unwrap());
        self.residual = Some(e);
    }

    fn steer(&mut self, delta: &[f32]) {
        if self.residual.is_some() {
            let dt = Tensor::from_vec(delta.to_vec(), (1, self.cfg.hidden), &self.device).unwrap();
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

        let h = self.residual.as_ref().unwrap();

        // --- attention ---
        let x = rms_norm(h, &self.layers[layer].norm1, self.cfg.eps).unwrap();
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

        // RoPE on q and k.
        let q = self.apply_rope(&q, n_heads).unwrap();
        let k = self.apply_rope(&k, n_kv_heads).unwrap();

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

        // Sliding window: local layers attend only to the last `sliding_window` positions.
        let seq = k_cache.dim(2).unwrap();
        let is_global = (layer % self.cfg.global_every) == (self.cfg.global_every - 1);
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

        // GQA: expand each KV head across its `group` query heads (head `h`
        // attends to KV head `h / group`). `repeat` takes *repeat counts*, so we
        // insert a size-1 axis at dim 2 and repeat it `group` times, then fold
        // the result so `n_heads == n_kv_heads * group`.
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
        let out = att
            .matmul(&v_rep)
            .unwrap()
            .reshape((1, n_heads * head_dim))
            .unwrap();
        let out = out.matmul(&self.layers[layer].w_o).unwrap();
        let h = h.add(&out).unwrap();

        // --- GeGLU MLP ---
        let x = rms_norm(&h, &self.layers[layer].norm2, self.cfg.eps).unwrap();
        let gate = x.matmul(&self.layers[layer].w_gate).unwrap();
        let up = x.matmul(&self.layers[layer].w_up).unwrap();
        let mlp = gelu(&gate).unwrap().mul(&up).unwrap().matmul(&self.layers[layer].w_down).unwrap();
        let h = h.add(&mlp).unwrap();

        self.residual = Some(h);
        self.k_cache[layer] = Some(k_cache);
        self.v_cache[layer] = Some(v_cache);
        self.layer_times.push(t0.elapsed());
        layer + 1 == self.cfg.n_layers
    }

    fn logits_chunks(&self) -> usize {
        self.lm_chunks.len()
    }

    fn logits_chunk(&self, i: usize) -> Vec<f32> {
        let h = self.residual.as_ref().unwrap();
        let x = rms_norm(h, &self.final_norm, self.cfg.eps).unwrap();
        x.matmul(&self.lm_chunks[i])
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    }

    fn fork(&self) -> Self {
        GemmaBackend {
            cfg: self.cfg,
            head_dim: self.head_dim,
            device: self.device.clone(),
            embed: self.embed.clone(),
            layers: self.layers.iter().map(clone_layer).collect(),
            final_norm: self.final_norm.clone(),
            lm_chunks: self.lm_chunks.clone(),
            residual: self.residual.clone(),
            k_cache: self.k_cache.clone(),
            v_cache: self.v_cache.clone(),
            rope_cos: self.rope_cos.clone(),
            rope_sin: self.rope_sin.clone(),
            pending_steer: self.pending_steer.clone(),
            layer_times: Vec::new(),
        }
    }
}

fn clone_layer(l: &Layer) -> Layer {
    Layer {
        w_q: l.w_q.clone(),
        w_k: l.w_k.clone(),
        w_v: l.w_v.clone(),
        w_o: l.w_o.clone(),
        w_gate: l.w_gate.clone(),
        w_up: l.w_up.clone(),
        w_down: l.w_down.clone(),
        norm1: l.norm1.clone(),
        norm2: l.norm2.clone(),
    }
}
