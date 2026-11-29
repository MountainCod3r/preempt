//! The control token and interrupt types.
//!
//! These are the "interrupt flag" of the runtime: a tiny, cache-friendly set of
//! atomics that the decode kernel polls once per layer, plus the interrupt
//! payloads the scheduler dispatches between slices.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::time::Instant;

use crate::session::SessionId;

/// Shared control token, polled by decode kernels.
///
/// `preempt_priority` tracks the priority of the highest *pending* interrupt so
/// that a session only yields to interrupts at or above its own effective
/// priority — this is the primitive that keeps a low-priority event from
/// needlessly preempting high-priority work.
#[derive(Debug, Default)]
pub struct Control {
    preempt_pending: AtomicBool,
    preempt_priority: AtomicI32,
}

impl Control {
    pub fn new() -> Self {
        Control {
            preempt_pending: AtomicBool::new(false),
            preempt_priority: AtomicI32::new(i32::MIN),
        }
    }

    /// Request preemption at `priority` (higher wins). Idempotent; safe to call
    /// from an interrupt handler on another thread.
    pub fn request_preempt(&self, priority: i32) {
        // Raise the recorded priority before setting the flag, so a concurrent
        // poll never observes "pending" with a stale (too-low) priority.
        self.preempt_priority.fetch_max(priority, Ordering::Relaxed);
        self.preempt_pending.store(true, Ordering::Release);
    }

    /// True if there is a pending interrupt at or above `current_priority`.
    #[inline]
    pub fn should_preempt(&self, current_priority: i32) -> bool {
        self.preempt_pending.load(Ordering::Acquire)
            && self.preempt_priority.load(Ordering::Relaxed) >= current_priority
    }

    /// Clear all pending preemption requests (e.g., after dispatching).
    pub fn clear(&self) {
        self.preempt_pending.store(false, Ordering::Release);
        self.preempt_priority.store(i32::MIN, Ordering::Relaxed);
    }
}

/// An interrupt — the runtime's equivalent of an ISR request.
///
/// Interrupts are *dispatchable state*, not code: the scheduler applies them
/// between time slices. The actual "handler" runs in the scheduler, and a
/// preempted decode observes the result at its next poll point.
#[derive(Debug, Clone, PartialEq)]
pub enum Interrupt {
    /// Stop the session after the current token.
    ForceEos { session: SessionId },
    /// Force-decode the given tokens next (e.g., a tool result), then continue.
    Inject { session: SessionId, tokens: Vec<u32> },
    /// Activation steering: add `delta` to the residual before the next embed.
    Steering { session: SessionId, delta: Vec<f32> },
    /// Change priority and/or deadline.
    Reprioritize {
        session: SessionId,
        priority: i32,
        deadline: Option<Instant>,
    },
    /// A deliberation interrupt: consult the decision gate to either fold
    /// context into the current path or fork a divergent branch. (Research —
    /// see `docs/decision-gate.md`.)
    Deliberate {
        session: SessionId,
        question: crate::gate::Deliberation,
    },
    /// Move a session out of the ready queue.
    Pause { session: SessionId },
    /// Move a paused session back into the ready queue.
    Resume { session: SessionId },
}

/// A simple FIFO of pending interrupts.
///
/// In a real deployment this would be a lock-free MPSC fed by signal handlers and
/// async event sources; a `VecDeque` behind a `Mutex` is adequate for the core.
#[derive(Debug, Default)]
pub struct InterruptQueue {
    queue: VecDeque<Interrupt>,
}

impl InterruptQueue {
    pub fn new() -> Self {
        InterruptQueue {
            queue: VecDeque::new(),
        }
    }

    pub fn push(&mut self, i: Interrupt) {
        self.queue.push_back(i);
    }

    pub fn pop(&mut self) -> Option<Interrupt> {
        self.queue.pop_front()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

/// A time/step budget for a scheduler slice.
///
/// Both wall-clock and step-count limits are supported. Step-count budgets are
/// useful for deterministic tests; wall-clock budgets are what the scheduler
/// actually uses for time-slicing.
#[derive(Debug, Clone, Copy)]
pub struct TimeBudget {
    deadline: Option<Instant>,
    max_steps: Option<usize>,
    steps: usize,
}

impl TimeBudget {
    pub fn none() -> Self {
        TimeBudget {
            deadline: None,
            max_steps: None,
            steps: 0,
        }
    }

    pub fn with_steps(max_steps: usize) -> Self {
        TimeBudget {
            deadline: None,
            max_steps: Some(max_steps),
            steps: 0,
        }
    }

    pub fn from_now(window: std::time::Duration) -> Self {
        TimeBudget {
            deadline: Some(Instant::now() + window),
            max_steps: None,
            steps: 0,
        }
    }

    /// Consume one step.
    pub fn tick(&mut self) {
        self.steps += 1;
    }

    #[inline]
    pub fn exhausted(&self) -> bool {
        if let Some(m) = self.max_steps {
            if self.steps >= m {
                return true;
            }
        }
        if let Some(d) = self.deadline {
            if Instant::now() >= d {
                return true;
            }
        }
        false
    }
}
