//! Load a real Gemma 3 checkpoint and compare its logits against a reference
//! produced by HF transformers (see `tools/parity_ref.py`).
//!
//! Usage:
//!   gemma_parity <model_dir> <ref.json> [f16|f32]
//!
//! Reads `{ "input_ids": [...], "logits": [...] }` from `ref.json` (the
//! reference next-token logits for the last position), drives the same token
//! ids through the decoder, and reports the argmax token plus the numeric
//! difference. Exits non-zero on an argmax mismatch.

use std::path::PathBuf;

use preempt::{Backend, GemmaBackend, GemmaConfig};

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap()
}

fn top_k(v: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].partial_cmp(&v[a]).unwrap());
    idx.into_iter().take(k).map(|i| (i, v[i])).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: gemma_parity <model_dir> <ref.json> [f16|f32]");
        std::process::exit(2);
    }
    let model_dir = PathBuf::from(&args[1]);
    let ref_path = PathBuf::from(&args[2]);
    let dtype = args.get(3).map(|s| s.as_str()).unwrap_or("bf16");

    let cfg = GemmaConfig::gemma3_27b();
    let mut backend = match dtype {
        "f32" => GemmaBackend::from_safetensors(&model_dir, cfg),
        "f16" => GemmaBackend::from_safetensors_f16(&model_dir, cfg),
        _ => GemmaBackend::from_safetensors_bf16(&model_dir, cfg),
    }
    .unwrap_or_else(|e| panic!("load failed: {e}"));

    let ref_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&ref_path).unwrap()).unwrap();
    let ids: Vec<u32> = ref_json["input_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let ref_logits: Vec<f32> = ref_json["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();

    // Drive the decoder over the prompt (prefill).
    for (pos, &id) in ids.iter().enumerate() {
        backend.begin_token(id, pos);
        for l in 0..cfg.n_layers {
            backend.run_layer(l);
        }
    }

    // Assemble the full logits vector from the tiled lm_head.
    let n_chunks = backend.logits_chunks();
    let mut logits = Vec::with_capacity(cfg.vocab);
    for i in 0..n_chunks {
        logits.extend_from_slice(&backend.logits_chunk(i));
    }

    let n = logits.len().min(ref_logits.len());
    let am = argmax(&logits[..n]);
    let am_ref = argmax(&ref_logits[..n]);
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    for i in 0..n {
        let d = (logits[i] - ref_logits[i]).abs();
        max_abs = max_abs.max(d);
        sum_abs += d as f64;
    }

    println!("vocab={} chunks={} seq_len={} dtype={dtype}", cfg.vocab, n_chunks, ids.len());
    println!("argmax: rust={am} ref={am_ref} -> {}", if am == am_ref { "MATCH" } else { "MISMATCH" });
    println!("max_abs_diff={max_abs:.4}  mean_abs_diff={:.4}", sum_abs / n as f64);
    println!("rust top-5: {:?}", top_k(&logits[..n], 5));
    println!("ref  top-5: {:?}", top_k(&ref_logits[..n], 5));

    if am != am_ref {
        eprintln!("argmax MISMATCH");
        std::process::exit(1);
    }
    println!("PARITY OK");
}
