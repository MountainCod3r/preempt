//! # Preempt
//!
//! A preemptible, resumable LLM inference runtime, structured like a small
//! real-time operating system.
//!
//! The core abstraction is the [`Session`]: a generation expressed as a
//! resumable continuation rather than a running function. Driving a session via
//! [`Session::run`] polls a [`Control`] token once per transformer layer, so a
//! higher-priority interrupt can preempt the generation at a bounded point and
//! it can later resume with its attention state fully intact.
//!
//! ```
//! use preempt::*;
//!
//! let backend = DummyBackend::new(4, 16, 8, 8);
//! let mut session = Session::new(0, backend, vec![1, 2, 3], SessionConfig {
//!     max_new_tokens: 8,
//!     temperature: 0.0,
//!     seed: 42,
//! });
//!
//! let control = Control::new();
//! loop {
//!     match session.run(&control, TimeBudget::none()) {
//!         Yield::Token { id } => println!("token {id}"),
//!         Yield::Finished => break,
//!         Yield::Preempted => { /* handle interrupt, then resume */ }
//!         _ => {}
//!     }
//! }
//! ```
//!
//! See `DESIGN.md` for the full architecture, `docs/scheduling.md` for the
//! scheduling model, and `docs/kv-cache.md` for the paged KV cache and
//! copy-on-write fork.

pub mod backend;
pub mod control;
pub mod dummy;
pub mod gate;
pub mod kv;
pub mod scheduler;
pub mod session;

#[cfg(feature = "candle")]
pub mod candle_backend;

#[cfg(feature = "candle")]
pub mod gemma_backend;

#[cfg(feature = "ort")]
pub mod gate_ort;

pub use backend::Backend;
pub use control::{Control, Interrupt, InterruptQueue, TimeBudget};
pub use dummy::DummyBackend;
pub use gate::{Action, Context, Decision, Deliberation, Gate, StubGate};
pub use kv::{KvHandle, BLOCK_TOKENS};
pub use scheduler::Scheduler;
pub use session::{DecodeState, Rng, Session, SessionConfig, SessionId, Yield};

#[cfg(feature = "candle")]
pub use candle_backend::{CandleBackend, Config as CandleConfig};

#[cfg(feature = "candle")]
pub use gemma_backend::{Config as GemmaConfig, GemmaBackend};

#[cfg(feature = "gemma-loader")]
pub use gemma_backend::LoadError;

#[cfg(feature = "ort")]
pub use gate_ort::{ContextRenderer, OrtGate, OrtGateError};
