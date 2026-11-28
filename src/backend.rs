//! The backend abstraction.
//!
//! The scheduler and session logic are fully backend-agnostic: they only know
//! how to *drive* a model one layer at a time. A backend executes the actual
//! math and knows nothing about scheduling, preemption, or the KV cache layout.

/// A minimal owned tensor. Real backends (candle, CUDA, ...) substitute their
/// own device tensors behind the [`Backend`] trait; this type exists so the core
/// crate has *something* concrete to move around without pulling in a framework.
#[derive(Clone, PartialEq, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn from_vec(shape: Vec<usize>, data: Vec<f32>) -> Self {
        assert_eq!(
            shape.iter().product::<usize>(),
            data.len(),
            "shape/data length mismatch"
        );
        Tensor { shape, data }
    }

    pub fn zeros(shape: &[usize]) -> Self {
        let n = shape.iter().product::<usize>();
        Tensor {
            shape: shape.to_vec(),
            data: vec![0.0; n],
        }
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// A backend executes the model one layer at a time.
///
/// The trait is shaped around the *preemptible* decode loop, not a monolithic
/// `forward` call: each [`Backend::run_layer`] call is one transformer block, and
/// the scheduler may yield *between* any two calls.
pub trait Backend {
    /// Number of transformer layers.
    fn n_layers(&self) -> usize;

    /// Dimensionality of the per-layer key/value vectors appended to the KV cache.
    fn kv_dim(&self) -> usize;

    /// Vocabulary size (for logits).
    fn vocab(&self) -> usize;

    /// Embed a token id into the initial residual for its position.
    fn embed(&self, token: u32) -> Tensor;

    /// Run one transformer layer on `residual`, producing the next residual and
    /// this layer's key/value vector for the *current* token position.
    ///
    /// The KV vector is returned to the caller (the session), which owns the KV
    /// cache and decides where to write it. This keeps the backend free of any
    /// knowledge of paging, copy-on-write, or preemption.
    fn run_layer(&mut self, layer: usize, residual: &Tensor) -> (Tensor, Vec<f32>);

    /// Compute logits (one per vocab entry) from the final residual.
    fn logits(&self, residual: &Tensor) -> Vec<f32>;
}
