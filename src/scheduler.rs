//! The scheduler: the runtime's "kernel".
//!
//! Owns all sessions and a priority/earliest-deadline-first ready queue, applies
//! interrupts between slices, and hands each ready session a time slice through
//! the [`Control`] token. This mirrors a tickless RTOS scheduler.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::time::Instant;

use crate::backend::Backend;
use crate::control::{Control, Interrupt, TimeBudget};
use crate::session::{Session, SessionId, Yield};

/// A ready-queue entry. [`BinaryHeap`] is a max-heap, so [`Ord`] is defined such
/// that the "best" entry (highest priority, then earliest deadline, then FIFO)
/// is the greatest.
#[derive(Debug, PartialEq, Eq)]
struct QueueEntry {
    priority: i32,
    /// Deadline encoded as a `u64` urgency key; `u64::MAX` means "no deadline".
    deadline_key: u64,
    id: SessionId,
    /// Monotonic FIFO tie-breaker.
    counter: u64,
}

impl QueueEntry {
    fn new(s: &Session<impl Backend>, counter: u64) -> Self {
        QueueEntry {
            priority: s.effective_priority(),
            deadline_key: Self::deadline_key(s.deadline),
            id: s.id,
            counter,
        }
    }

    fn deadline_key(deadline: Option<Instant>) -> u64 {
        match deadline {
            None => u64::MAX,
            Some(d) => d
                .saturating_duration_since(Instant::now())
                .as_millis()
                .min(u128::from(u64::MAX)) as u64,
        }
    }
}

impl Ord for QueueEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            // Smaller key (earlier deadline) is "greater" here so it pops first.
            .then_with(|| other.deadline_key.cmp(&self.deadline_key))
            // FIFO: earlier counter is "greater".
            .then_with(|| other.counter.cmp(&self.counter))
    }
}

impl PartialOrd for QueueEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A priority/EDF scheduler over resumable sessions.
pub struct Scheduler<B: Backend> {
    ready: BinaryHeap<QueueEntry>,
    sessions: HashMap<SessionId, Session<B>>,
    paused: HashMap<SessionId, Session<B>>,
    counter: u64,
}

impl<B: Backend> Scheduler<B> {
    pub fn new() -> Self {
        Scheduler {
            ready: BinaryHeap::new(),
            sessions: HashMap::new(),
            paused: HashMap::new(),
            counter: 0,
        }
    }

    /// Register a session and make it runnable.
    pub fn spawn(&mut self, session: Session<B>) {
        let entry = QueueEntry::new(&session, self.counter);
        self.counter += 1;
        self.sessions.insert(session.id, session);
        self.ready.push(entry);
    }

    pub fn has_ready(&self) -> bool {
        !self.ready.is_empty()
    }

    /// True if no runnable or paused work remains.
    pub fn is_idle(&self) -> bool {
        self.ready.is_empty() && self.sessions.is_empty() && self.paused.is_empty()
    }

    /// Run the highest-priority ready session for one slice.
    pub fn slice(&mut self, ctl: &Control, budget: TimeBudget) {
        let Some(entry) = self.ready.pop() else {
            return;
        };
        let mut session = self
            .sessions
            .remove(&entry.id)
            .expect("ready entry without a session");
        match session.run(ctl, budget) {
            Yield::Finished => { /* drop the session */ }
            _ => self.requeue(session),
        }
    }

    /// Run slices until no runnable sessions remain.
    pub fn run_until_idle(&mut self, ctl: &Control, budget: TimeBudget) {
        while self.has_ready() {
            self.slice(ctl, budget);
        }
    }

    fn requeue(&mut self, session: Session<B>) {
        let entry = QueueEntry::new(&session, self.counter);
        self.counter += 1;
        self.sessions.insert(session.id, session);
        self.ready.push(entry);
    }

    /// Apply one interrupt. Runs in the scheduler, between slices — this is the
    /// runtime's "ISR". A preempted session observes the effect at its next
    /// poll point.
    pub fn apply(&mut self, intr: Interrupt) {
        match intr {
            Interrupt::ForceEos { session } => {
                if let Some(s) = self.sessions.get_mut(&session) {
                    s.force_stop();
                }
            }
            Interrupt::Inject { session, tokens } => {
                if let Some(s) = self.sessions.get_mut(&session) {
                    s.inject(&tokens);
                }
            }
            Interrupt::Steering { session, delta } => {
                if let Some(s) = self.sessions.get_mut(&session) {
                    s.steer(delta);
                }
            }
            Interrupt::Reprioritize {
                session,
                priority,
                deadline,
            } => {
                if let Some(s) = self.sessions.get_mut(&session) {
                    s.reprioritize(priority, deadline);
                }
                // Re-key the ready entry (BinaryHeap has no in-place decrease-key).
                if self.sessions.contains_key(&session) {
                    self.ready.retain(|e| e.id != session);
                    let s = &self.sessions[&session];
                    let entry = QueueEntry::new(s, self.counter);
                    self.counter += 1;
                    self.ready.push(entry);
                }
            }
            Interrupt::Pause { session } => {
                if let Some(s) = self.sessions.remove(&session) {
                    self.paused.insert(session, s);
                    self.ready.retain(|e| e.id != session);
                }
            }
            Interrupt::Resume { session } => {
                if let Some(s) = self.paused.remove(&session) {
                    let entry = QueueEntry::new(&s, self.counter);
                    self.counter += 1;
                    self.sessions.insert(session, s);
                    self.ready.push(entry);
                }
            }
        }
    }
}

impl<B: Backend> Default for Scheduler<B> {
    fn default() -> Self {
        Self::new()
    }
}
