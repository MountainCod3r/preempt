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

# Re-declared inside the stage so the global build-arg value is usable here.
ARG FEATURES

WORKDIR /app

# Warm the dependency cache: copy manifests, write a stub crate, and compile —
# this fetches and builds all third-party crates (candle-core + gemm + ...) so
# that later source changes rebuild only `preempt` itself.
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src examples && \
    echo '// stub (dependency warm-up)' > src/lib.rs && \
    echo 'fn main() {}' > examples/measure_latency.rs && \
    cargo build --release --features "$FEATURES" --example measure_latency

# Build the real crate and the measurement binary. Docker's COPY preserves the
# source mtimes, which can predate the warm-up artifacts above, so cargo would
# skip the rebuild; touch the sources to force it.
COPY . .
RUN find src examples tests -type f -exec touch {} + && \
    cargo build --release --features "$FEATURES" --example measure_latency

# ---- test ------------------------------------------------------------------
# `docker build --target test` compiles and runs the full suite (core + candle).
# Fails the build if any test fails.
FROM builder AS test
ARG FEATURES
RUN cargo test && cargo test --features "$FEATURES"

# ---- runtime ----------------------------------------------------------------
# Minimal image carrying only the measurement runner. The base must have a glibc
# at least as new as the builder's (`rust:1.98-slim` → Debian trixie, glibc 2.41;
# `bookworm-slim`'s 2.36 is too old).
FROM debian:trixie-slim AS runtime

COPY --from=builder /app/target/release/examples/measure_latency /usr/local/bin/measure_latency

ENTRYPOINT ["/usr/local/bin/measure_latency"]
# Default args: hidden n_layers n_heads vocab samples interval_ms lm_head_chunk
CMD ["384", "8", "8", "32000", "500", "1", "4096"]
