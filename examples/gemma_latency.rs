//! Measure per-layer preemption latency of the real Gemma 3 27B.
//!
//! Loads the checkpoint (bf16) on CPU or CUDA and drives a decode through the
//! layer-granularity poll loop, reporting the per-layer time (the preemption
//! bound), the tiled `lm_head` chunk time, the step (poll-interval) time, and —
//! with an interrupt thread — the observed interrupt→yield latency.
//!
//! Usage:
//!   gemma_latency <model_dir> [cuda|cpu] [tokens] [interval_ms]

use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use preempt::*;

fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx]
}

fn print_stats(name: &str, values: &[f64]) {
    if values.is_empty() {
        println!("{name:<22} (no samples)");
        return;
    }
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = s.iter().sum::<f64>() / s.len() as f64;
    println!(
        "{name:<22} n={:>6}  min={:>7.2}  med={:>7.2}  mean={:>7.2}  p95={:>7.2}  p99={:>7.2}  max={:>7.2}  (ms)",
        s.len(),
        s[0] * 1e3,
        pct(&s, 0.5) * 1e3,
        mean * 1e3,
        pct(&s, 0.95) * 1e3,
        pct(&s, 0.99) * 1e3,
        s[s.len() - 1] * 1e3,
    );
}

#[cfg(feature = "cuda")]
fn load(dir: &std::path::Path, cfg: GemmaConfig, device: &str) -> GemmaBackend {
    match device {
        "cpu" => GemmaBackend::from_safetensors_bf16(dir, cfg).expect("load failed"),
        _ => GemmaBackend::from_safetensors_cuda(dir, cfg, 0).expect("CUDA load failed"),
    }
}

#[cfg(not(feature = "cuda"))]
fn load(dir: &std::path::Path, cfg: GemmaConfig, _device: &str) -> GemmaBackend {
    GemmaBackend::from_safetensors_bf16(dir, cfg).expect("load failed")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: gemma_latency <model_dir> [cuda|cpu] [tokens] [interval_ms]");
        std::process::exit(2);
    }
    let model_dir = PathBuf::from(&args[1]);
    let device = args.get(2).map(|s| s.as_str()).unwrap_or("cuda").to_string();
    let tokens: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let interval_ms: u64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);

    println!("== preempt: Gemma 3 27B (bf16) on {device} ==");
    println!("generating {tokens} tokens; interrupt interval {interval_ms}ms\n");

    let cfg = GemmaConfig::gemma3_27b();
    let backend = load(&model_dir, cfg, &device);
    let mut session = Session::new(
        0,
        backend,
        vec![2, 818, 5279, 529, 7001, 563], // "The capital of France is"
        SessionConfig {
            max_new_tokens: tokens + 1, // +1 for the warm-up token
            temperature: 0.0,
            seed: 0,
        },
    );

    // Warm-up: run the prefill + one generated token so CUDA JIT-compiles its
    // kernels and allocates context. The first invocation carries a one-time
    // multi-second cost that would otherwise dominate the max/mean.
    {
        let mut warmed = 0;
        while warmed < 1 {
            match session.step() {
                Yield::Token { .. } => warmed += 1,
                Yield::Finished => break,
                _ => {}
            }
        }
        session.backend_mut().clear_layer_times();
        session.backend_mut().clear_logits_times();
    }

    if interval_ms == 0 {
        // Pure decode: the poll-interval (step) distribution, plus per-layer and
        // per-lm_head-chunk timings from the backend.
        let mut step_times: Vec<f64> = Vec::new();
        loop {
            let t0 = Instant::now();
            let y = session.step();
            step_times.push(t0.elapsed().as_secs_f64());
            if matches!(y, Yield::Finished) {
                break;
            }
        }
        let layer: Vec<f64> = session.backend().layer_times().iter().map(|d| d.as_secs_f64()).collect();
        let logits: Vec<f64> = session.backend().logits_times().iter().map(|d| d.as_secs_f64()).collect();
        println!("pure-decode timings (no interrupt thread):");
        print_stats("layer time", &layer);
        print_stats("lm_head chunk time", &logits);
        print_stats("step time", &step_times);
        return;
    }

    // Interrupt thread: fire at a fixed rate, measure interrupt->yield latency.
    let ctl = Arc::new(Control::new());
    let fire_t: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
    let (ack_tx, ack_rx) = mpsc::channel::<()>();

    let ctl2 = ctl.clone();
    let fire2 = fire_t.clone();
    let irq = std::thread::spawn(move || {
        let interval = Duration::from_millis(interval_ms);
        loop {
            std::thread::sleep(interval);
            *fire2.lock().unwrap() = Some(Instant::now());
            ctl2.request_preempt(0);
            if ack_rx.recv().is_err() {
                break;
            }
        }
    });

    let mut latencies: Vec<f64> = Vec::new();
    let mut step_times: Vec<f64> = Vec::new();
    let mut tokens_done = 0u64;
    loop {
        if ctl.should_preempt(0) {
            let now = Instant::now();
            if let Some(ft) = fire_t.lock().unwrap().take() {
                latencies.push(now.duration_since(ft).as_secs_f64());
            }
            ctl.clear();
            let _ = ack_tx.send(());
            continue;
        }
        let t0 = Instant::now();
        match session.step() {
            Yield::Finished => break,
            Yield::Token { .. } => tokens_done += 1,
            _ => {}
        }
        step_times.push(t0.elapsed().as_secs_f64());
    }
    drop(ack_tx);
    let _ = irq.join();

    let layer: Vec<f64> = session.backend().layer_times().iter().map(|d| d.as_secs_f64()).collect();
    println!("results ({tokens_done} tokens decoded):");
    print_stats("layer time", &layer);
    print_stats("step time", &step_times);
    print_stats("preemption latency", &latencies);
}
