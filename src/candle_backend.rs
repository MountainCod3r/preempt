//! `candle-core` backend: a real, randomly-initialized transformer decoder.
//!
//! This binds a real tensor library behind the [`Backend`] trait. Weights are
//! randomly initialized — their *values* are irrelevant to the point of this
//! backend, which is to exercise real GEMMs with real shapes and to measure
//! preemption latency. The compute graph (RMSNorm + attention with a growing KV
//! cache + SwiGLU MLP per layer, final RMSNorm + `lm_head`) matches a production
//! decoder.
//!
//! The residual and KV cache are owned by the backend and stay as candle tensors
//! for the whole forward pass — nothing is copied through a host buffer at layer
//! boundaries except the small logits vector, which is exactly the property the
//! trait was designed around.

use std::time::{Duration, Instant};

use candle_core::{Device, DType, Result, Tensor};

use crate::backend::Backend;

/// Model configuration.
#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub n_layers: usize,
    pub hidden: usize,
    pub n_heads: usize,
    pub vocab: usize,
    /// MLP hidden dimension; `0` selects `4 * hidden`.
    pub intermediate: usize,
    pub eps: f32,
    /// Vocabulary entries per `lm_head` chunk. Larger = fewer, bigger poll
    /// points; smaller = finer-grained preemption. `0` or `>= vocab` disables
    /// chunking (one monolithic `lm_head`).
    pub logits_chunk_size: usize,
}

impl Config {
    pub fn new(n_layers: usize, hidden: usize, n_heads: usize, vocab: usize) -> Self {
        Config {
            n_layers,
            hidden,
            n_heads,
            vocab,
            intermediate: 4 * hidden,
            eps: 1e-5,
            logits_chunk_size: 4096,
        }
    }
}

#[derive(Clone)]
struct Layer {
    w_qkv: Tensor, // [hidden, 3*hidden]
    w_o: Tensor,   // [hidden, hidden]
    w_gate: Tensor, // [hidden, intermediate]
    w_up: Tensor,  // [hidden, intermediate]
    w_down: Tensor, // [intermediate, hidden]
    norm1: Tensor, // [hidden]
    norm2: Tensor, // [hidden]
}

pub struct CandleBackend {
    cfg: Config,
    head_dim: usize,
    device: Device,
    embed: Tensor,       // [vocab, hidden]
    layers: Vec<Layer>,
    final_norm: Tensor,  // [hidden]
    /// Contiguous `[hidden, chunk]` slices of the `lm_head`, one per chunk.
    lm_chunks: Vec<Tensor>,
    residual: Option<Tensor>,      // [1, hidden]
    k_cache: Vec<Option<Tensor>>,  // per layer: [1, n_heads, seq, head_dim]
    v_cache: Vec<Option<Tensor>>,
    pending_steer: Option<Vec<f32>>,
    layer_times: Vec<Duration>,
    /// Per-chunk `lm_head` durations (interior mutability: `logits_chunk` is `&self`).
    logits_times: std::cell::RefCell<Vec<Duration>>,
}

fn rand(shape: (usize, usize), device: &Device) -> Result<Tensor> {
    Tensor::rand(-0.02f32, 0.02f32, shape, device)
}

fn rand1(shape: (usize,), device: &Device) -> Result<Tensor> {
    Tensor::rand(-0.02f32, 0.02f32, shape, device)
}

fn rms_norm(x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    let n = x.dim(1)? as f64;
    // mean(x^2) over the feature dim -> [1], then [1,1] for broadcast.
    let mean_sq = x.sqr()?.sum(1)?.affine(1.0 / n, 0.0)?;
    let rms = mean_sq.affine(1.0, eps as f64)?.sqrt()?.unsqueeze(1)?;
    x.broadcast_div(&rms)?.broadcast_mul(w)
}

// `softmax` and `sigmoid` live in `candle-nn`, not `candle-core`; reimplemented
// here from primitives to keep the dependency surface minimal. Numerical
// stability of the softmax is irrelevant for a latency measurement (and for
// these small random weights the inputs are already small).
fn softmax(x: &Tensor, dim: usize) -> Result<Tensor> {
    let e = x.exp()?;
    let s = e.sum_keepdim(dim)?;
    e.broadcast_div(&s)
}

fn sigmoid(x: &Tensor) -> Result<Tensor> {
    // 1 / (1 + exp(-x))
    let denom = x.neg()?.exp()?.affine(1.0, 1.0)?;
    denom.recip()
}

impl CandleBackend {
    /// Build a backend on the given device (CPU or CUDA).
    ///
    /// This is the only constructor that touches tensors: everything is created
    /// directly on `device`, so a CUDA backend keeps weights, residuals, and the
    /// KV cache on-device for the whole forward pass.
    pub fn new_on(cfg: Config, device: Device) -> Self {
        assert_eq!(cfg.hidden % cfg.n_heads, 0, "hidden must be divisible by n_heads");
        let head_dim = cfg.hidden / cfg.n_heads;
        let intermediate = if cfg.intermediate == 0 { 4 * cfg.hidden } else { cfg.intermediate };

        let embed = rand((cfg.vocab, cfg.hidden), &device).unwrap();
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut k_cache = Vec::with_capacity(cfg.n_layers);
        let mut v_cache = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(Layer {
                w_qkv: rand((cfg.hidden, 3 * cfg.hidden), &device).unwrap(),
                w_o: rand((cfg.hidden, cfg.hidden), &device).unwrap(),
                w_gate: rand((cfg.hidden, intermediate), &device).unwrap(),
                w_up: rand((cfg.hidden, intermediate), &device).unwrap(),
                w_down: rand((intermediate, cfg.hidden), &device).unwrap(),
                norm1: rand1((cfg.hidden,), &device).unwrap(),
                norm2: rand1((cfg.hidden,), &device).unwrap(),
            });
            k_cache.push(None);
            v_cache.push(None);
        }

        // Slice the lm_head into contiguous chunks up front, so `logits_chunk`
        // always multiplies against a dense matrix (a `narrow` view is strided
        // and can fall off the GEMM fast path).
        let lm_head = rand((cfg.hidden, cfg.vocab), &device).unwrap();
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
        let final_norm = rand1((cfg.hidden,), &device).unwrap();

        CandleBackend {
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
            pending_steer: None,
            layer_times: Vec::new(),
            logits_times: std::cell::RefCell::new(Vec::new()),
        }
    }

    /// Build a CPU backend.
    pub fn new(cfg: Config) -> Self {
        Self::new_on(cfg, Device::Cpu)
    }

    /// Build a CUDA backend on device `ordinal` (requires the `cuda` feature).
    ///
    /// Compile with `--features cuda` and a CUDA toolchain; validate on a GPU
    /// host. The forward pass and KV cache stay on-device; only the (small)
    /// logits vector crosses back to the host each token.
    #[cfg(feature = "cuda")]
    pub fn cuda(cfg: Config, ordinal: usize) -> candle_core::Result<Self> {
        Ok(Self::new_on(cfg, Device::new_cuda(ordinal)?))
    }

    /// Per-layer wall-clock durations recorded during the last forward pass.
    pub fn layer_times(&self) -> &[Duration] {
        &self.layer_times
    }

    /// Per-chunk `lm_head` durations.
    pub fn logits_times(&self) -> std::cell::Ref<'_, Vec<Duration>> {
        self.logits_times.borrow()
    }

    /// Clear accumulated layer timings (to time a single clean pass).
    pub fn clear_layer_times(&mut self) {
        self.layer_times.clear();
    }
}

impl Backend for CandleBackend {
    fn n_layers(&self) -> usize {
        self.cfg.n_layers
    }

    fn vocab(&self) -> usize {
        self.cfg.vocab
    }

    fn begin_token(&mut self, token: u32, _pos: usize) {
        let mut e = self.embed.narrow(0, token as usize, 1).unwrap(); // [1, hidden]
        if let Some(delta) = self.pending_steer.take() {
            let dt = Tensor::from_vec(delta, (1, self.cfg.hidden), &self.device).unwrap();
            e = e.add(&dt).unwrap();
        }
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
        let head_dim = self.head_dim;
        let n_heads = self.cfg.n_heads;
        let hidden = self.cfg.hidden;

        let h = self.residual.as_ref().unwrap();

        // --- attention ---
        let x = rms_norm(h, &self.layers[layer].norm1, self.cfg.eps).unwrap();
        let qkv = x.matmul(&self.layers[layer].w_qkv).unwrap(); // [1, 3*hidden]
        let q = qkv.narrow(1, 0, hidden).unwrap().reshape((1, n_heads, 1, head_dim)).unwrap();
        let k = qkv.narrow(1, hidden, hidden).unwrap().reshape((1, n_heads, 1, head_dim)).unwrap();
        let v = qkv.narrow(1, 2 * hidden, hidden).unwrap().reshape((1, n_heads, 1, head_dim)).unwrap();

        // Append this token's k/v to the growing cache.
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

        let scale = 1.0 / (head_dim as f64).sqrt();
        let att = q.matmul(&k_cache.transpose(2, 3).unwrap()).unwrap();
        let att = softmax(&att.affine(scale, 0.0).unwrap(), 3).unwrap();
        let out = att.matmul(&v_cache).unwrap().reshape((1, hidden)).unwrap();
        let out = out.matmul(&self.layers[layer].w_o).unwrap();
        let h = h.add(&out).unwrap();

        // --- SwiGLU MLP ---
        let x = rms_norm(&h, &self.layers[layer].norm2, self.cfg.eps).unwrap();
        let gate = x.matmul(&self.layers[layer].w_gate).unwrap();
        let up = x.matmul(&self.layers[layer].w_up).unwrap();
        let mlp = sigmoid(&gate).unwrap().mul(&up).unwrap().matmul(&self.layers[layer].w_down).unwrap();
        let h = h.add(&mlp).unwrap();

        self.residual = Some(h);
        self.k_cache[layer] = Some(k_cache);
        self.v_cache[layer] = Some(v_cache);
        // On CUDA the kernels launch asynchronously; synchronize so the recorded
        // layer time reflects actual execution (and a preempted layer is truly
        // quiescent before the scheduler resumes or switches). A no-op on CPU.
        self.device.synchronize().unwrap();
        self.layer_times.push(t0.elapsed());
        layer + 1 == self.cfg.n_layers
    }

    fn logits_chunks(&self) -> usize {
        self.lm_chunks.len()
    }

    fn logits_chunk(&self, i: usize) -> Vec<f32> {
        let t0 = std::time::Instant::now();
        let h = self.residual.as_ref().unwrap();
        // The final norm is recomputed per chunk; it is O(hidden) and negligible
        // next to the O(hidden * chunk) matmul this splits.
        let x = rms_norm(h, &self.final_norm, self.cfg.eps).unwrap();
        let out = x
            .matmul(&self.lm_chunks[i])
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        self.logits_times.borrow_mut().push(t0.elapsed());
        out
    }

    fn fork(&self) -> Self {
        // Candle tensors are Arc-backed, so cloning is shallow; the KV cache
        // grows via `Tensor::cat`, which never mutates in place, so a fork
        // shares past state and diverges on the next append (implicit COW).
        CandleBackend {
            cfg: self.cfg,
            head_dim: self.head_dim,
            device: self.device.clone(),
            embed: self.embed.clone(),
            layers: self.layers.clone(),
            final_norm: self.final_norm.clone(),
            lm_chunks: self.lm_chunks.clone(),
            residual: self.residual.clone(),
            k_cache: self.k_cache.clone(),
            v_cache: self.v_cache.clone(),
            pending_steer: self.pending_steer.clone(),
            // Diagnostics are reset for the new branch.
            layer_times: Vec::new(),
            logits_times: std::cell::RefCell::new(Vec::new()),
        }
    }
}
