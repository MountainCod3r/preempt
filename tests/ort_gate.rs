//! End-to-end test for the ONNX Runtime gate (compiled only with the `ort`
//! feature, and run only where a trained `fork.onnx` + `tokenizer.json` exist).
//!
//! Point it at the artifacts with `ORT_MODEL` and `ORT_TOKENIZER`, or run from
//! the repo root so the default relative paths resolve.

#![cfg(feature = "ort")]

use preempt::*;

fn default_model() -> String {
    std::env::var("ORT_MODEL")
        .unwrap_or_else(|_| "training/runs_gemma/small/fork.onnx".to_string())
}

fn default_tokenizer() -> String {
    std::env::var("ORT_TOKENIZER")
        .unwrap_or_else(|_| "training/runs_gemma/tokenizer.json".to_string())
}

fn load() -> OrtGate {
    OrtGate::from_files(&default_model(), &default_tokenizer())
        .expect("failed to load the ONNX gate (run from repo root, or set ORT_MODEL/ORT_TOKENIZER)")
}

#[test]
fn ort_gate_decides() {
    let gate = load();
    let question = Deliberation {
        prompt: "A tool returned new information. Should the agent fold this into \
                 its current path, or fork a divergent branch?"
            .into(),
        inject: None,
    };
    let context = Context {
        generated_tokens: vec![],
    };

    let d = gate.decide(&question, &context);
    assert!(
        (0.0..=1.0).contains(&d.confidence),
        "confidence out of range: {}",
        d.confidence
    );
    // Either action is valid; the decision just needs to be well-formed.
    let _ = d.action;
}

#[test]
fn ort_gate_threshold_zero_forces_branch() {
    // threshold 0.0 => P(branch) >= 0.0 is always true => always Branch.
    let gate = load().with_threshold(0.0);
    let d = gate.decide(
        &Deliberation {
            prompt: "anything".into(),
            inject: None,
        },
        &Context {
            generated_tokens: vec![],
        },
    );
    assert_eq!(d.action, Action::Branch);
}

#[test]
fn ort_gate_abstains_to_inject() {
    // abstain 1.01 => confidence < 1.01 always => always defers to Inject.
    let gate = load().with_abstain(1.01);
    let d = gate.decide(
        &Deliberation {
            prompt: "anything".into(),
            inject: None,
        },
        &Context {
            generated_tokens: vec![],
        },
    );
    assert_eq!(d.action, Action::Inject);
}
