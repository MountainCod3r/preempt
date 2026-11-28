# Preempt

A preemptible, resumable LLM inference runtime in Rust, structured like a small
real-time operating system.

The core idea: an LLM generation should be a **task**, not a function call. When a
higher-priority event arrives — a sensor interrupt, a user pressing *stop*, a tool
result, a steering request — the runtime should:

1. **pause** the generation at a bounded point (a transformer layer boundary),
2. **handle** the interrupt immediately, and
3. **resume** with the attention state fully intact, recomputing nothing.

This is exactly how an RTOS treats a hardware interrupt, with the KV cache
playing the role of the register file.

## Key properties

- **Bounded preemption latency** — interrupts are observed once per *layer*
  (~sub-ms to few-ms), not once per token.
- **Zero-loss resume** — pausing never recomputes past work; the KV cache is
  *held*, not rebuilt.
- **Backend-agnostic core** — scheduling and preemption are independent of the
  compute backend (`Backend` trait; `std`-only core).

## Reading order

1. [`DESIGN.md`](DESIGN.md) — the architecture and the core arguments.
2. [`docs/scheduling.md`](docs/scheduling.md) — priorities, deadlines, priority inheritance.
3. [`docs/kv-cache.md`](docs/kv-cache.md) — paged KV cache and fork-on-write branching.
4. [`docs/measurements.md`](docs/measurements.md) — measured preemption latency on a real (candle) backend.

## Quick start

```bash
cargo test                                    # core (std-only): proves preempt+resume
cargo test --features candle                  # + candle-backend smoke tests
cargo run --release --example measure_latency --features candle  # measured preemption latency
```

```rust
use preempt::*;

// 1. A backend executes the actual math (here: a deterministic stub).
let backend = DummyBackend::new(/* n_layers */ 4, /* hidden */ 16, /* kv_dim */ 8, /* vocab */ 8);

// 2. A session is a resumable generation.
let mut session = Session::new(0, backend, vec![1, 2, 3], SessionConfig {
    max_new_tokens: 8,
    temperature: 0.0,
    seed: 42,
});

// 3. Drive it; it can be preempted and resumed at any layer boundary.
let control = Control::new();
loop {
    match session.run(&control, TimeBudget::none()) {
        Yield::Token { id } => println!("token {id}"),
        Yield::Preempted => { /* handle interrupt, then resume */ }
        Yield::Finished => break,
        _ => {}
    }
}
```

## Docker

A multi-stage image builds the crate, runs the test suite, and ships a minimal
runtime with the measurement runner.

```bash
docker build -t preempt .                    # build the runtime image
docker run --rm preempt                      # run the latency measurement (default config)
docker run --rm preempt 512 8 8 32000 500 1 4096   # custom: hidden layers heads vocab samples interval chunk
docker build --target test -t preempt:test . # build AND run the full test suite (fails on failure)
```

For a GPU station, once a CUDA backend lands: base the builder on a CUDA devel
image, pass `--build-arg FEATURES="candle,cuda"`, base the runtime on a CUDA
runtime image, and run with `--gpus all`.

## Status

Resumable decode loop, control token, scheduler, paged KV cache with copy-on-write
fork, a deterministic reference backend, and a `candle-core` backend (feature
`candle`) with a measured preemption-latency distribution. See the roadmap in
[`DESIGN.md`](DESIGN.md#10-roadmap).

## License

MIT OR Apache-2.0.
