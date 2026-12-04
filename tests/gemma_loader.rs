//! Stage 2a: weight loading + exact forward, validated against an independent
//! pure-f32 reference.
//!
//! The test writes a synthetic Gemma-3-layout checkpoint (using the *real*
//! HuggingFace weight names) to a safetensors file, loads it through
//! [`GemmaBackend::from_safetensors`], and compares the logits against a
//! hand-written reference forward (no candle, just `Vec<f32>`). A mismatch
//! anywhere — name mapping, transpose, tied embeddings, sandwich norms,
//! QK-norm, RoPE, GeGLU — shows up as a numeric difference here, *before* the
//! 54 GB real download.

#![cfg(feature = "gemma-loader")]

use std::path::PathBuf;

use preempt::*;

// A tiny config that exercises the Gemma 3 specifics: mismatched head width
// (n_heads * head_dim != hidden), GQA, dual RoPE bases (layer 0 local @ 10k,
// layer 1 global @ 1M).
fn cfg() -> GemmaConfig {
    GemmaConfig {
        hidden: 16,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 8,
        vocab: 32,
        intermediate: 24,
        sliding_window: 8,
        rope_theta: 1_000_000.0,
        rope_local_base_freq: 10_000.0,
        rope_scaling_factor: 8.0,
        max_len: 64,
        eps: 1e-6,
        global_every: 2,
        query_pre_attn_scalar: 8.0,
        logits_chunk_size: 32,
    }
}

/// Deterministic small weights in [-0.05, 0.05].
fn gen(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15).max(1);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let u = (s >> 33) as u32;
            (u as f32 / u32::MAX as f32 - 0.5) * 0.1
        })
        .collect()
}

struct W {
    q: Vec<f32>, // [n_heads*head_dim, hidden]
    k: Vec<f32>, // [n_kv*head_dim, hidden]
    v: Vec<f32>, // [n_kv*head_dim, hidden]
    o: Vec<f32>, // [hidden, n_heads*head_dim]
    qn: Vec<f32>, // [head_dim]
    kn: Vec<f32>, // [head_dim]
    gate: Vec<f32>, // [inter, hidden]
    up: Vec<f32>, // [inter, hidden]
    down: Vec<f32>, // [hidden, inter]
    in_norm: Vec<f32>, // [hidden]
    pa_norm: Vec<f32>, // [hidden]
    pf_norm: Vec<f32>, // [hidden]
    pp_norm: Vec<f32>, // [hidden]
}

struct Model {
    c: GemmaConfig,
    embed: Vec<f32>, // [vocab, hidden]
    layers: Vec<W>,
    final_norm: Vec<f32>, // [hidden]
}

fn build_model(c: GemmaConfig) -> Model {
    let hidden = c.hidden;
    let qk = c.n_heads * c.head_dim;
    let kv = c.n_kv_heads * c.head_dim;
    let inter = c.intermediate;
    let mut s = 1u64;
    let mut next = |n: usize| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        gen(n, s)
    };
    Model {
        embed: next(c.vocab * hidden),
        layers: (0..c.n_layers)
            .map(|_| W {
                q: next(qk * hidden),
                k: next(kv * hidden),
                v: next(kv * hidden),
                o: next(hidden * qk),
                qn: next(c.head_dim),
                kn: next(c.head_dim),
                gate: next(inter * hidden),
                up: next(inter * hidden),
                down: next(hidden * inter),
                in_norm: next(hidden),
                pa_norm: next(hidden),
                pf_norm: next(hidden),
                pp_norm: next(hidden),
            })
            .collect(),
        final_norm: next(hidden),
        c,
    }
}

/// Write the model as a single safetensors shard using real HF names.
/// When `bf16` is set, weights are rounded to bf16 (as the real checkpoint is).
fn write_checkpoint(m: &Model, path: &std::path::Path, bf16: bool) {
    use half::bf16;
    use serde_json::json;

    let c = &m.c;
    let qk = c.n_heads * c.head_dim;
    let kv = c.n_kv_heads * c.head_dim;

    // (name, flat f32 data, shape)
    let mut tensors: Vec<(String, Vec<f32>, Vec<usize>)> = Vec::new();
    tensors.push((
        "language_model.model.embed_tokens.weight".into(),
        m.embed.clone(),
        vec![c.vocab, c.hidden],
    ));
    tensors.push((
        "language_model.model.norm.weight".into(),
        m.final_norm.clone(),
        vec![c.hidden],
    ));
    for (i, w) in m.layers.iter().enumerate() {
        let p = format!("language_model.model.layers.{i}.");
        tensors.push((format!("{p}self_attn.q_proj.weight"), w.q.clone(), vec![qk, c.hidden]));
        tensors.push((format!("{p}self_attn.k_proj.weight"), w.k.clone(), vec![kv, c.hidden]));
        tensors.push((format!("{p}self_attn.v_proj.weight"), w.v.clone(), vec![kv, c.hidden]));
        tensors.push((format!("{p}self_attn.o_proj.weight"), w.o.clone(), vec![c.hidden, qk]));
        tensors.push((format!("{p}self_attn.q_norm.weight"), w.qn.clone(), vec![c.head_dim]));
        tensors.push((format!("{p}self_attn.k_norm.weight"), w.kn.clone(), vec![c.head_dim]));
        tensors.push((format!("{p}mlp.gate_proj.weight"), w.gate.clone(), vec![c.intermediate, c.hidden]));
        tensors.push((format!("{p}mlp.up_proj.weight"), w.up.clone(), vec![c.intermediate, c.hidden]));
        tensors.push((format!("{p}mlp.down_proj.weight"), w.down.clone(), vec![c.hidden, c.intermediate]));
        tensors.push((format!("{p}input_layernorm.weight"), w.in_norm.clone(), vec![c.hidden]));
        tensors.push((format!("{p}post_attention_layernorm.weight"), w.pa_norm.clone(), vec![c.hidden]));
        tensors.push((format!("{p}pre_feedforward_layernorm.weight"), w.pf_norm.clone(), vec![c.hidden]));
        tensors.push((format!("{p}post_feedforward_layernorm.weight"), w.pp_norm.clone(), vec![c.hidden]));
    }

    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, vals, shape) in &tensors {
        let start = data.len();
        for &v in vals {
            if bf16 {
                data.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            } else {
                data.extend_from_slice(&v.to_le_bytes());
            }
        }
        let end = data.len();
        header.insert(
            name.clone(),
            json!({ "dtype": if bf16 { "BF16" } else { "F32" }, "shape": shape, "data_offsets": [start, end] }),
        );
    }
    let header_json = serde_json::to_vec(&header).unwrap();
    let mut out = Vec::with_capacity(8 + header_json.len() + data.len());
    out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_json);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

// ---- independent reference forward (pure f32, no candle) ----

fn matvec(w: &[f32], x: &[f32], out: usize) -> Vec<f32> {
    let cols = x.len();
    let mut r = vec![0.0f32; out];
    for i in 0..out {
        let mut acc = 0.0;
        for j in 0..cols {
            acc += w[i * cols + j] * x[j];
        }
        r[i] = acc;
    }
    r
}

fn rms_norm_ref(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / n;
    let rms = (mean_sq + eps).sqrt();
    // Gemma's RMSNorm is (1 + weight)-centered.
    x.iter().zip(w).map(|(a, b)| a * (1.0 + b) / rms).collect()
}

fn rms_norm_heads(x: &[f32], w: &[f32], heads: usize, head_dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for h in 0..heads {
        let row = &x[h * head_dim..(h + 1) * head_dim];
        let n = rms_norm_ref(row, w, eps);
        out[h * head_dim..(h + 1) * head_dim].copy_from_slice(&n);
    }
    out
}

fn gelu_ref(x: f32) -> f32 {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
}

fn rope_ref(x: &[f32], head_dim: usize, base: f32, scaling: f32, pos: usize) -> Vec<f32> {
    let half = head_dim / 2;
    let mut out = vec![0.0f32; head_dim];
    for j in 0..half {
        let inv = 1.0 / base.powf(2.0 * j as f32 / head_dim as f32) / scaling;
        let a = pos as f32 * inv;
        let c = a.cos();
        let s = a.sin();
        out[j] = x[j] * c - x[j + half] * s;
        out[j + half] = x[j + half] * c + x[j] * s;
    }
    out
}

fn softmax_ref(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - max).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

fn reference_logits(m: &Model, prompt: &[u32]) -> Vec<f32> {
    let c = &m.c;
    let hidden = c.hidden;
    let qk = c.n_heads * c.head_dim;
    let kv = c.n_kv_heads * c.head_dim;
    let group = c.n_heads / c.n_kv_heads;
    let embed_scale = (hidden as f32).sqrt();
    let scale = 1.0 / c.query_pre_attn_scalar.sqrt();

    // KV caches: per layer, a flat list of per-kv-head vectors, in token order.
    let mut k_cache: Vec<Vec<f32>> = vec![Vec::new(); c.n_layers];
    let mut v_cache: Vec<Vec<f32>> = vec![Vec::new(); c.n_layers];

    let mut residual: Vec<f32> = Vec::new();

    for (step, &tok) in prompt.iter().enumerate() {
        // scaled embedding
        residual = m.embed[tok as usize * hidden..(tok as usize + 1) * hidden]
            .iter()
            .map(|v| v * embed_scale)
            .collect();

        for (li, w) in m.layers.iter().enumerate() {
            let is_global = (li % c.global_every) == (c.global_every - 1);
            let base = if is_global { c.rope_theta } else { c.rope_local_base_freq };
            // Linear scaling applies to global (full-attention) layers only.
            let rope_scaling = if is_global { c.rope_scaling_factor } else { 1.0 };

            // attention
            let x = rms_norm_ref(&residual, &w.in_norm, c.eps);
            let q = rms_norm_heads(&matvec(&w.q, &x, qk), &w.qn, c.n_heads, c.head_dim, c.eps);
            let k = rms_norm_heads(&matvec(&w.k, &x, kv), &w.kn, c.n_kv_heads, c.head_dim, c.eps);
            let v = matvec(&w.v, &x, kv);

            // RoPE per head
            let q: Vec<f32> = (0..c.n_heads)
                .flat_map(|h| rope_ref(&q[h * c.head_dim..(h + 1) * c.head_dim], c.head_dim, base, rope_scaling, step))
                .collect();
            let k: Vec<f32> = (0..c.n_kv_heads)
                .flat_map(|h| rope_ref(&k[h * c.head_dim..(h + 1) * c.head_dim], c.head_dim, base, rope_scaling, step))
                .collect();

            // append k/v to cache (k/v are [kv heads * head_dim] for this token)
            k_cache[li].extend_from_slice(&k);
            v_cache[li].extend_from_slice(&v);

            let seq = step + 1;
            let start = if is_global { 0 } else { seq.saturating_sub(c.sliding_window) };
            let eff = seq - start;
            let k_slice = &k_cache[li][start * kv..(start + eff) * kv];
            let v_slice = &v_cache[li][start * kv..(start + eff) * kv];

            // attention per query head
            let mut attn_out = vec![0.0f32; qk];
            for h in 0..c.n_heads {
                let kh = h / group;
                let qh = &q[h * c.head_dim..(h + 1) * c.head_dim];
                let mut scores = Vec::with_capacity(eff);
                for t in 0..eff {
                    let kh_vec = &k_slice[(kh * eff + t) * c.head_dim..(kh * eff + t + 1) * c.head_dim];
                    scores.push(qh.iter().zip(kh_vec).map(|(a, b)| a * b).sum::<f32>() * scale);
                }
                let wts = softmax_ref(&scores);
                for d in 0..c.head_dim {
                    let mut acc = 0.0;
                    for t in 0..eff {
                        acc += wts[t] * v_slice[(kh * eff + t) * c.head_dim + d];
                    }
                    attn_out[h * c.head_dim + d] = acc;
                }
            }
            let attn_out = rms_norm_ref(&matvec(&w.o, &attn_out, hidden), &w.pa_norm, c.eps);
            residual = residual.iter().zip(&attn_out).map(|(a, b)| a + b).collect();

            // MLP
            let x = rms_norm_ref(&residual, &w.pf_norm, c.eps);
            let gate = matvec(&w.gate, &x, c.intermediate);
            let up = matvec(&w.up, &x, c.intermediate);
            let mut gated = vec![0.0f32; c.intermediate];
            for i in 0..c.intermediate {
                gated[i] = gelu_ref(gate[i]) * up[i];
            }
            let mlp = rms_norm_ref(&matvec(&w.down, &gated, hidden), &w.pp_norm, c.eps);
            residual = residual.iter().zip(&mlp).map(|(a, b)| a + b).collect();
        }
    }

    // final norm + tied lm_head (embed^T)
    let final_h = rms_norm_ref(&residual, &m.final_norm, c.eps);
    (0..c.vocab)
        .map(|v| {
            final_h
                .iter()
                .zip(&m.embed[v * hidden..(v + 1) * hidden])
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

fn tmp_dir() -> PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("preempt_gemma_test_{}_{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn loader_logits_match_reference() {
    let c = cfg();
    let model = build_model(c);
    let dir = tmp_dir();
    write_checkpoint(&model, &dir.join("model-00001-of-00001.safetensors"), false);

    let mut backend = GemmaBackend::from_safetensors(&dir, c).unwrap();

    // Drive the backend over the same prompt and read the logits.
    let prompt = [1u32, 2u32];
    backend.begin_token(prompt[0], 0);
    for l in 0..c.n_layers {
        backend.run_layer(l);
    }
    backend.begin_token(prompt[1], 1);
    for l in 0..c.n_layers {
        backend.run_layer(l);
    }
    let got = backend.logits_chunk(0);

    let want = reference_logits(&model, &prompt);
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() < 1e-3,
            "logit {i}: backend {g} != reference {w} (diff {})",
            (g - w).abs()
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn loader_decodes_in_vocab() {
    let c = cfg();
    let model = build_model(c);
    let dir = tmp_dir();
    write_checkpoint(&model, &dir.join("model.safetensors"), false);

    let backend = GemmaBackend::from_safetensors(&dir, c).unwrap();
    let mut s = Session::new(
        0,
        backend,
        vec![1, 2],
        SessionConfig { max_new_tokens: 4, temperature: 0.0, seed: 7 },
    );
    let mut out = Vec::new();
    loop {
        match s.step() {
            Yield::Token { id } => out.push(id),
            Yield::Finished => break,
            Yield::Continue => {}
            other => panic!("unexpected yield: {other:?}"),
        }
    }
    assert_eq!(out.len(), 4);
    assert!(out.iter().all(|&t| (t as usize) < c.vocab));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn loader_bf16_matches_f32_within_tolerance() {
    // The real checkpoint is bf16. Load the same weights in f32 and bf16 and
    // confirm the logits agree to within bf16's ~0.4% relative precision.
    let c = cfg();
    let model = build_model(c);

    let dir_f32 = tmp_dir();
    write_checkpoint(&model, &dir_f32.join("model.safetensors"), false);
    let mut f32 = GemmaBackend::from_safetensors(&dir_f32, c).unwrap();

    let dir_bf16 = tmp_dir();
    write_checkpoint(&model, &dir_bf16.join("model.safetensors"), true);
    let mut bf16 = GemmaBackend::from_safetensors(&dir_bf16, c).unwrap();

    let prompt = [1u32, 2u32];
    for (b, label) in [(&mut f32, "f32"), (&mut bf16, "bf16")] {
        b.begin_token(prompt[0], 0);
        for l in 0..c.n_layers {
            b.run_layer(l);
        }
        b.begin_token(prompt[1], 1);
        for l in 0..c.n_layers {
            b.run_layer(l);
        }
        let _ = label;
    }
    let got_f32 = f32.logits_chunk(0);
    let got_bf16 = bf16.logits_chunk(0);

    for (i, (a, b)) in got_f32.iter().zip(&got_bf16).enumerate() {
        let rel = (a - b).abs() / (a.abs() + 1e-4);
        assert!(rel < 0.05, "logit {i}: f32 {a} vs bf16 {b} (rel {rel})");
    }

    let _ = std::fs::remove_dir_all(&dir_f32);
    let _ = std::fs::remove_dir_all(&dir_bf16);
}

#[test]
fn loader_f16_matches_f32_within_tolerance() {
    // The real 27B model runs in f16 to fit in memory. Load the same weights in
    // f32 and f16 and confirm the f16 forward (gelu/softmax/rope/norm/matmul
    // all in f16) agrees with the proven f32 path to f16 precision.
    let c = cfg();
    let model = build_model(c);

    let dir_f32 = tmp_dir();
    write_checkpoint(&model, &dir_f32.join("model.safetensors"), false);
    let mut f32 = GemmaBackend::from_safetensors(&dir_f32, c).unwrap();

    let dir_f16 = tmp_dir();
    write_checkpoint(&model, &dir_f16.join("model.safetensors"), false);
    let mut f16 = GemmaBackend::from_safetensors_f16(&dir_f16, c).unwrap();

    let prompt = [1u32, 2u32];
    for b in [&mut f32, &mut f16] {
        b.begin_token(prompt[0], 0);
        for l in 0..c.n_layers {
            b.run_layer(l);
        }
        b.begin_token(prompt[1], 1);
        for l in 0..c.n_layers {
            b.run_layer(l);
        }
    }
    let got_f32 = f32.logits_chunk(0);
    let got_f16 = f16.logits_chunk(0);

    for (i, (a, b)) in got_f32.iter().zip(&got_f16).enumerate() {
        let rel = (a - b).abs() / (a.abs() + 1e-3);
        assert!(rel < 0.05, "logit {i}: f32 {a} vs f16 {b} (rel {rel})");
    }

    let _ = std::fs::remove_dir_all(&dir_f32);
    let _ = std::fs::remove_dir_all(&dir_f16);
}
