# The paged KV cache and fork-on-write branching

This document specifies the memory layer: the state in the attention heads, and
how it survives preemption, fork, and branching without ever being copied
unnecessarily.

---

## 1. What the KV cache is

During autoregressive decode, every attention head needs, for every past
position, a key vector and a value vector. Recomputing them on every step would
make decode quadratic in context length, so they are *cached*. The cache is:

- **Append-only during decode.** Each new token writes `n_layers × n_heads`
  K/V vectors and nothing is ever overwritten (within a single generation).
- **The dominant memory cost.** For a 7B model at 4k context: ~2 GB in fp16
  with full multi-head attention, ~0.5 GB with grouped-query attention.

The single most important design rule of this runtime follows directly:

> **Never copy the KV cache on pause, fork, or preempt. Copy only on *write* to
> a block that is shared with another branch.**

## 2. Paged layout: why blocks, why fixed-size

A naive per-session cache is a contiguous `[seq_len × layers × heads × dim]`
buffer. It is simple but wrong for two reasons:

1. **Fragmentation.** Interleaving sessions of very different lengths — the whole
   point of preemptive scheduling — leaves holes that a contiguous buffer cannot
   reuse. Fixed-size *blocks* of `BLOCK_TOKENS` tokens (default 16) are uniformly
   sized, so any free block fits any allocation.
2. **Fork cost.** A contiguous buffer makes "branch here" a full memcpy of the
   entire prefix. A page table makes it a shallow copy of a `Vec<Arc<Block>>` —
   a few hundred bytes of pointers.

The layout in [`kv.rs`](../src/kv.rs):

```
logical block 0 ──► Arc<Block> ──► [layer 0: token 0..15 | layer 1: token 0..15 | ...]
logical block 1 ──► Arc<Block> ──► [layer 0: token 16..31 | ...]
```

A token position `pos` maps to `(pos / BLOCK_TOKENS, pos % BLOCK_TOKENS)`; the
block itself is a flat `f32` array of `n_layers × BLOCK_TOKENS × kv_dim`.

This is the same idea as vLLM's PagedAttention — the page table decouples
*logical* sequence positions from *physical* memory, which is what makes both
preemption (swap a page out) and fork (share a page) cheap.

## 3. Fork-on-write: `Arc::make_mut` does the hard part

Branching is the interesting case. "Pause and resume" needs no copy at all
(§ [DESIGN](../DESIGN.md#21-what-the-state-actually-is)), but "try a steering
path and keep the original to fall back to" requires the branch to diverge from a
shared prefix.

The implementation is one line, and it is the entire fork-on-write mechanism:

```rust
pub fn fork(&self) -> Self {
    KvHandle {
        blocks: self.blocks.clone(), // shallow: clones the Arc handles, shares the blocks
        seq_len: self.seq_len,
        n_layers: self.n_layers,
        kv_dim: self.kv_dim,
    }
}

// On append:
let block = Arc::make_mut(&mut self.blocks[block_idx]);
// ^ clones the block iff it is shared (strong_count > 1); mutates in place otherwise
```

`Arc::make_mut` is Rust's built-in copy-on-write for `Arc<T: Clone>`: it returns
a `&mut T`, cloning the inner value only when another `Arc` still references it.
This is *exactly* fork-on-write, and it lets the whole mechanism be:

1. **Correct** — no manual reference counting to get wrong.
2. **Safe** — `unsafe`-free; the borrow checker guarantees the clone happens
   before any mutation.
3. **Cheap** — the common path (unshared block) is a strong-count check plus an
   in-place write.

The tests in [`tests/kv.rs`](../tests/kv.rs) assert the two load-bearing
properties directly:

- After `fork`, `block_refcount(0) == 2` — the block is *shared*, not copied.
- After the child writes, `block_refcount(0) == 1` on both sides and the parent's
  bytes are untouched — the write *copied*, and only then.

## 4. When the copy actually happens

Copy-on-write defers cost to the first divergent write, and only for the block
being written. Two forks that never both write to the same block never copy it at
all. The practical consequence:

- **Branching a 4k-context generation** copies *nothing* at fork time. If the
  branch appends a few tokens, it copies only the final partially-filled block
  (≤ `BLOCK_TOKENS` tokens' worth), not the 4k-token prefix.
- **Speculative decoding / beam search** — many candidate continuations of one
  prefix — is the natural beneficiary: the shared prefix is stored once, and each
  beam owns only its divergent tail.

## 5. Fork semantics at a token vs. layer boundary

- **Fork at a token boundary** (the common case): both branches share all
  completed blocks, including the last, fully- or partially-written one. Clean.
- **Fork mid-token** (between layers): the current token's block is partially
  written (layers `0..l`). `Arc::make_mut` still handles it — the first branch
  to write layer `l` clones the block, and each branch keeps the partial layers
  it has already written. Correct, at the cost of duplicating one partial block.

The runtime does not restrict where a fork may happen; the mechanism is uniform.

## 6. A shared arena (future work)

The current prototype gives each session its own block arena, which is simple and
sidesteps priority inversion (§ [`scheduling.md`](scheduling.md#4)). The next
step — required for many concurrent sessions — is a *global* arena:

- **Lock-free free-list** of physical blocks (CAS on a list head).
- **Eviction to host/disk** when GPU blocks are exhausted: swap a block's bytes
  out and reuse the physical slot, marking the owning session's page-table entry
  as "paged out". On access, fault it back in — the paging mechanism from
  OS virtual memory, applied to the KV cache.
- **Reference-counted GC**: a block is free when no live page table references
  it. `Arc` gives us this for free; a sweep that checks `strong_count == 1`
  against a registry of active handles suffices.

These are the mechanisms that connect this design to the KV-offloading systems
literature (PulseInfer's layer-granularity offload, LMCache/infinite-LLM-style
tiering, and the "preemptive serving" KV-swap work in vLLM-family schedulers).

## 7. Why not just recompute on fork?

The obvious alternative — on branch, re-run the prefix (recompute the KV cache
from the prompt) — is always correct and always available. It is the *baseline*
against which copy-on-write must be measured. For short prefixes it wins (no
memory to copy); for long prefixes it loses by `O(prefix)` compute *per branch*.
The right policy is a runtime choice: **recompute if `prefix_cost < copy_cost`,
else copy-on-write.** The page table makes both cheap to *decide*; only the
bytes differ.
