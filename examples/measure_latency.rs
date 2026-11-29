//! Measure the preemption-latency distribution on the candle (CPU) backend.
//!
//! A decode session runs on the main thread, polling the [`Control`] token once
//! per step (i.e., once per layer, plus the embed / finalize / sample steps).
//! An "interrupt source" thread fires interrupts at a fixed rate and records the
//! fire time; the main thread records how long the decode takes to observe the
//! interrupt and yield. The result is the layer-granularity preemption latency.
//!
//! Two distributions are reported:
//!   * `step time`        — the poll interval (what actually bounds latency),
//!   * `preemption latency` — time from interrupt request to the decode yielding.
//!
//! Usage:
//!   cargo run --release --example measure_latency --features candle \
//!     [hidden] [n_layers] [n_heads] [vocab] [samples] [interval_ms] [lm_head_chunk]
//!
//! With `--features cuda`, an 8th arg selects a CUDA device ordinal (e.g. `0`);
//! omit it to run on CPU.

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
        println!("{name:<20} (no samples)");
        return;
    }
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = s.iter().sum::<f64>() / s.len() as f64;
    println!(
        "{name:<20} n={:>6}  min={:>7.1}  med={:>7.1}  mean={:>7.1}  p95={:>7.1}  p99={:>7.1}  max={:>7.1}  (µs)",
        s.len(),
        s[0] * 1e6,
        pct(&s, 0.5) * 1e6,
        mean * 1e6,
        pct(&s, 0.95) * 1e6,
        pct(&s, 0.99) * 1e6,
        s[s.len() - 1] * 1e6,
    );
}

// Device selection: with the `cuda` feature, an 8th arg selects a CUDA device
// ordinal (omitted => CPU). Without the feature, the CPU path is used.
#[cfg(feature = "cuda")]
fn build_backend(cfg: CandleConfig, args: &[String]) -> CandleBackend {
    match args.get(8).and_then(|a| a.parse::<usize>().ok()) {
        Some(ordinal) => CandleBackend::cuda(cfg, ordinal).expect("CUDA device unavailable"),
        None => CandleBackend::new(cfg),
    }
}

#[cfg(not(feature = "cuda"))]
fn build_backend(cfg: CandleConfig, _args: &[String]) -> CandleBackend {
    CandleBackend::new(cfg)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |i: usize, d: usize| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(d);
    let hidden = get(1, 384);
    let n_layers = get(2, 8);
    let n_heads = get(3, 8);
    let vocab = get(4, 32000);
    let samples = get(5, 500);
    let interval_ms = get(6, 1);
    let chunk = get(7, 4096); // lm_head chunk size; 0 = monolithic (no chunking)

    println!("== preempt: candle backend (CPU) ==");
    println!("config: hidden={hidden} n_layers={n_layers} n_heads={n_heads} vocab={vocab} lm_head_chunk={chunk}");
    println!("interrupts: {samples} at {interval_ms}ms intervals\n");

    let mut cfg = CandleConfig::new(n_layers, hidden, n_heads, vocab);
    cfg.logits_chunk_size = chunk;
    let backend = build_backend(cfg, &args);
    let mut session = Session::new(
        0,
        backend,
        vec![1, 2, 3, 4],
        SessionConfig {
            max_new_tokens: 1_000_000,
            temperature: 0.0,
            seed: 0,
        },
    );

    // `interval_ms == 0` selects a clean mode: no interrupt thread, just the
    // step-time (poll-interval) distribution of a pure decode. This isolates the
    // compute from the interrupt thread's scheduling noise.
    if interval_ms == 0 {
        let mut step_times: Vec<f64> = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        while step_times.len() < 5000 && Instant::now() < deadline {
            let t0 = Instant::now();
            let y = session.step();
            step_times.push(t0.elapsed().as_secs_f64());
            if matches!(y, Yield::Finished) {
                break;
            }
        }
        let layer_times: Vec<f64> = session
            .backend()
            .layer_times()
            .iter()
            .map(|d| d.as_secs_f64())
            .collect();
        let logits_times: Vec<f64> = session
            .backend()
            .logits_times()
            .iter()
            .map(|d| d.as_secs_f64())
            .collect();
        println!("pure-decode step-time distribution (no interrupt thread):");
        print_stats("layer time", &layer_times);
        print_stats("lm_head chunk time", &logits_times);
        print_stats("step time", &step_times);
        return;
    }

    let ctl = Arc::new(Control::new());
    let fire_t: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
    let (ack_tx, ack_rx) = mpsc::channel::<()>();

    // The interrupt source: fire, then wait for the decoder to acknowledge
    // before firing again (serializes samples and avoids races).
    let ctl2 = ctl.clone();
    let fire2 = fire_t.clone();
    let irq = std::thread::spawn(move || {
        let interval = Duration::from_millis(interval_ms as u64);
        loop {
            std::thread::sleep(interval);
            *fire2.lock().unwrap() = Some(Instant::now());
            ctl2.request_preempt(0);
            if ack_rx.recv().is_err() {
                break; // decoder side shut down
            }
        }
    });

    // Drive the decode one step at a time, polling `Control` between steps. This
    // is exactly what `Session::run` does internally; we inline it to time each
    // poll interval.
    let mut latencies: Vec<f64> = Vec::with_capacity(samples);
    let mut step_times: Vec<f64> = Vec::new();
    let mut tokens = 0u64;
    let safety = Instant::now() + Duration::from_secs(120);
    while latencies.len() < samples && Instant::now() < safety {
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
            Yield::Token { .. } => tokens += 1,
            _ => {}
        }
        step_times.push(t0.elapsed().as_secs_f64());
    }

    drop(ack_tx);
    let _ = irq.join();

    let layer_times: Vec<f64> = session
        .backend()
        .layer_times()
        .iter()
        .map(|d| d.as_secs_f64())
        .collect();

    println!("results ({tokens} tokens decoded):");
    print_stats("layer time", &layer_times);
    print_stats("step time", &step_times);
    print_stats("preemption latency", &latencies);

    if !latencies.is_empty() && !step_times.is_empty() {
        let mut s = step_times.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_step = pct(&s, 0.5);
        let mut l = latencies.clone();
        l.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p99 = pct(&l, 0.99);
        println!(
            "\np99 preemption latency ≈ {:.2}x median step time (expected ~1x: the decode yields within one step)",
            p99 / med_step
        );
    }
}
