//! Paged key/value cache with copy-on-write fork.
//!
//! The KV cache is the "state in the attention heads": per-head K and V for every
//! past position. It is the single largest piece of a session's context-switch
//! state, and the design rule here is simple and absolute:
//!
//! > **Never copy the KV cache on pause or fork.** Only copy on *write* to a
//! > shared block.
//!
//! The cache is laid out as fixed-size *blocks* of `BLOCK_TOKENS` tokens. A
//! session holds a page table (`Vec<Arc<Block>>`) mapping logical blocks to
//! physical blocks. Forking a session clones only the page table — a cheap array
//! of `Arc`s — and shares the blocks. When a fork writes into a shared block,
//! `Arc::make_mut` clones it, giving copy-on-write semantics with zero manual
//! reference counting.
//!
//! See `docs/kv-cache.md` for the full design.

use std::sync::Arc;

/// Tokens per physical block. Powers of two are convenient for the
/// divide/modulo used to map a token position to a (block, offset) pair.
pub const BLOCK_TOKENS: usize = 16;

/// A handle into the KV cache: a logical→physical page table plus the number of
/// fully-written tokens.
///
/// The handle owns its *references* but not the blocks themselves; multiple
/// handles (forks) may share blocks via `Arc`. Dropping a handle does not free a
/// shared block until the last reference is gone.
#[derive(Debug, Clone)]
pub struct KvHandle {
    /// Logical block index → physical block. Each block stores
    /// `n_layers * BLOCK_TOKENS * kv_dim` floats, laid out as
    /// `[layer][token_offset][kv_dim]`.
    blocks: Vec<Arc<Vec<f32>>>,
    /// Number of tokens whose forward pass is fully written (all layers).
    seq_len: usize,
    n_layers: usize,
    kv_dim: usize,
}

impl KvHandle {
    pub fn new(n_layers: usize, kv_dim: usize) -> Self {
        KvHandle {
            blocks: Vec::new(),
            seq_len: 0,
            n_layers,
            kv_dim,
        }
    }

    #[inline]
    fn block_size(&self) -> usize {
        self.n_layers * BLOCK_TOKENS * self.kv_dim
    }

    /// Number of fully-written tokens.
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    /// Append one layer's key/value vector for the token currently being
    /// computed (position `self.seq_len`).
    ///
    /// A token is written layer-by-layer as its forward pass proceeds. The first
    /// layer (`layer == 0`) of a token may allocate a fresh block; subsequent
    /// layers write into it. A token is "complete" once its last layer is
    /// written, at which point `seq_len` advances.
    ///
    /// Copy-on-write happens here: if the target block is shared with a fork,
    /// `Arc::make_mut` clones it before the write, leaving the other fork's view
    /// untouched.
    pub fn append_layer(&mut self, layer: usize, kvs: &[f32]) {
        assert!(layer < self.n_layers, "layer out of range");
        assert_eq!(kvs.len(), self.kv_dim, "KV vector length mismatch");

        let pos = self.seq_len;
        let block_idx = pos / BLOCK_TOKENS;
        let offset = pos % BLOCK_TOKENS;

        if offset == 0 && layer == 0 {
            self.blocks.push(Arc::new(vec![0.0; self.block_size()]));
        }

        // Copy-on-write: clone the block if it is shared, mutate in place if not.
        let block = Arc::make_mut(&mut self.blocks[block_idx]);
        let base = (layer * BLOCK_TOKENS + offset) * self.kv_dim;
        block[base..base + self.kv_dim].copy_from_slice(kvs);

        if layer == self.n_layers - 1 {
            self.seq_len += 1;
        }
    }

    /// Read the key/value vector for `layer` at token `pos`.
    pub fn read(&self, layer: usize, pos: usize) -> &[f32] {
        assert!(pos < self.seq_len, "position not yet written");
        let block_idx = pos / BLOCK_TOKENS;
        let offset = pos % BLOCK_TOKENS;
        let base = (layer * BLOCK_TOKENS + offset) * self.kv_dim;
        &self.blocks[block_idx][base..base + self.kv_dim]
    }

    /// Fork this cache: a new handle sharing all blocks, positioned at the same
    /// `seq_len`. The fork is a *branch point* — subsequent writes by either side
    /// copy blocks on demand, so both can diverge independently.
    pub fn fork(&self) -> Self {
        KvHandle {
            blocks: self.blocks.clone(),
            seq_len: self.seq_len,
            n_layers: self.n_layers,
            kv_dim: self.kv_dim,
        }
    }

    /// Number of physical blocks currently referenced by this handle.
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Number of handles referencing logical block `idx`. `1` means unshared;
    /// `> 1` means it is shared with a fork and the next write will copy.
    pub fn block_refcount(&self, idx: usize) -> usize {
        Arc::strong_count(&self.blocks[idx])
    }
}
