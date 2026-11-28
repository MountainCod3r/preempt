//! Copy-on-write fork semantics for the paged KV cache.

use preempt::kv::{KvHandle, BLOCK_TOKENS};

const N_LAYERS: usize = 4;
const KV_DIM: usize = 8;

#[test]
fn fork_is_copy_on_write() {
    let mut parent = KvHandle::new(N_LAYERS, KV_DIM);

    // Write token 0 (all layers).
    for l in 0..N_LAYERS {
        parent.append_layer(l, &vec![l as f32; KV_DIM]);
    }
    assert_eq!(parent.seq_len(), 1);

    // Fork: both handles now share block 0.
    let mut child = parent.fork();
    assert_eq!(parent.block_refcount(0), 2, "fork should share the block");
    assert_eq!(child.block_refcount(0), 2);

    // Child writes token 1 into the shared block 0 (still within BLOCK_TOKENS).
    for l in 0..N_LAYERS {
        child.append_layer(l, &vec![100.0 + l as f32; KV_DIM]);
    }

    // The parent is untouched: seq_len unchanged, token 0 intact, and the block
    // was copied on write (each side now uniquely owns its copy).
    assert_eq!(parent.seq_len(), 1);
    assert_eq!(parent.read(0, 0), &vec![0.0; KV_DIM][..]);
    assert_eq!(parent.block_refcount(0), 1, "parent block should be unique after child wrote");

    // The child diverged: it has two tokens, token 1 differs, token 0 matches
    // (copied faithfully, not corrupted).
    assert_eq!(child.seq_len(), 2);
    assert_eq!(child.read(0, 1), &vec![100.0; KV_DIM][..]);
    assert_eq!(child.read(0, 0), &vec![0.0; KV_DIM][..]);
    assert_eq!(child.block_refcount(0), 1, "child block should be unique after write");
}

#[test]
fn fork_across_block_boundary_allocates_independently() {
    let mut parent = KvHandle::new(N_LAYERS, KV_DIM);

    // Fill an entire block (BLOCK_TOKENS tokens).
    for t in 0..BLOCK_TOKENS {
        for l in 0..N_LAYERS {
            parent.append_layer(l, &vec![t as f32; KV_DIM]);
        }
    }
    assert_eq!(parent.seq_len(), BLOCK_TOKENS);
    assert_eq!(parent.num_blocks(), 1);

    // Fork at a block boundary.
    let mut child = parent.fork();
    // Child appends one more token, requiring a brand-new block 1.
    for l in 0..N_LAYERS {
        child.append_layer(l, &vec![999.0; KV_DIM]);
    }

    assert_eq!(parent.seq_len(), BLOCK_TOKENS, "parent unchanged");
    assert_eq!(parent.num_blocks(), 1, "parent still references one block");
    assert_eq!(child.seq_len(), BLOCK_TOKENS + 1);
    assert_eq!(child.num_blocks(), 2, "child allocated a new block");
    // Parent's last token is intact.
    assert_eq!(parent.read(0, BLOCK_TOKENS - 1), &vec![(BLOCK_TOKENS - 1) as f32; KV_DIM][..]);
}
