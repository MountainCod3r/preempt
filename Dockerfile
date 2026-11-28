# syntax=docker/dockerfile:1.7

# ---------------------------------------------------------------------------
# Preempt — a preemptible, resumable LLM inference runtime.
#
# CPU build (current state). To run on a GPU station later:
#   1. base the builder on a CUDA devel image (nvidia/cuda:XX-devel-...),
#   2. build with --build-arg FEATURES="candle,cuda" (once a CUDA backend lands),
#   3. base the runtime on a CUDA runtime image and run with `--gpus all`.
# ---------------------------------------------------------------------------

ARG FEATURES="candle"

# ---- builder ---------------------------------------------------------------
FROM rust:1.98-slim AS builder

WORKDIR /app

# Warm the dependency cache: copy manifests, write a stub crate, and compile —
# this fetches and builds all third-party crates (candle-core + gemm + ...) so
# that later source changes rebuild only `preempt` itself.
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src examples && \
    echo '// stub (dependency warm-up)' > src/lib.rs && \
    echo 'fn main() {}' > examples/measure_latency.rs && \
    cargo build --release --features "$FEATURES" --example measure_latency

# Build the real crate and the measurement binary.
COPY . .
RUN cargo build --release --features "$FEATURES" --example measure_latency

# ---- test ------------------------------------------------------------------
# `docker build --target test` compiles and runs the full suite (core + candle).
# Fails the build if any test fails.
FROM builder AS test
RUN cargo test && cargo test --features "$FEATURES"

# ---- runtime ----------------------------------------------------------------
# Minimal image carrying only the measurement runner.
FROM debian:bookworm-slim AS runtime

COPY --from=builder /app/target/release/examples/measure_latency /usr/local/bin/measure_latency

ENTRYPOINT ["/usr/local/bin/measure_latency"]
# Default args: hidden n_layers n_heads vocab samples interval_ms lm_head_chunk
CMD ["384", "8", "8", "32000", "500", "1", "4096"]
