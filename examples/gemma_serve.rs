//! End-to-end: the real Gemma 3 27B + the trained fork/inject classifier,
//! wired through the preemptible scheduler.
//!
//! Usage:
//!   gemma_serve <model_dir> <main_tokenizer> <gate_model> <gate_tokenizer> <prompt>
//!
//! Loads the 27B in bf16, the main SentencePiece tokenizer, and the trained
//! `OrtGate` (ONNX classifier), generates a few tokens, then fires a
//! deliberation interrupt and reports the gate's verdict (fold vs branch) plus
//! any forked branch.

use std::path::PathBuf;
use std::sync::Arc;

use preempt::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!("usage: gemma_serve <model_dir> <main_tokenizer> <gate_model> <gate_tokenizer> <prompt>");
        std::process::exit(2);
    }
    let model_dir = PathBuf::from(&args[1]);
    let main_tok_path = &args[2];
    let gate_model = &args[3];
    let gate_tokenizer = &args[4];
    let prompt = &args[5];

    // ---- main model + tokenizer ----
    let cfg = GemmaConfig::gemma3_27b();
    let backend = GemmaBackend::from_safetensors_bf16(&model_dir, cfg)
        .unwrap_or_else(|e| panic!("load model failed: {e}"));

    let tok = tokenizers::Tokenizer::from_file(main_tok_path)
        .unwrap_or_else(|e| panic!("load main tokenizer failed: {e}"));
    let enc = tok
        .encode(prompt.as_str(), true)
        .unwrap_or_else(|e| panic!("encode failed: {e}"));
    let ids: Vec<u32> = enc.get_ids().iter().map(|&i| i as u32).collect();
    println!("prompt: {prompt:?}");
    println!("  -> {} token ids: {:?}", ids.len(), ids);

    // ---- gate, with the main detokenizer wired in ----
    let tok_for_gate = tok.clone();
    let gate: Arc<dyn Gate> = Arc::new(
        OrtGate::from_files(gate_model, gate_tokenizer)
            .unwrap_or_else(|e| panic!("load gate failed: {e}"))
            .with_renderer(Arc::new(move |ctx: &Context| {
                tok_for_gate
                    .decode(&ctx.generated_tokens, true)
                    .unwrap_or_else(|_| "<decode error>".into())
            })),
    );

    // ---- scheduler + session ----
    let mut sched = Scheduler::with_gate(gate.clone());
    let session = Session::new(
        0,
        backend,
        ids.clone(),
        SessionConfig {
            max_new_tokens: 8,
            temperature: 0.0,
            seed: 0,
        },
    )
    .with_eos(106); // Gemma 3 eos_token_id
    sched.spawn(session);

    let ctl = Control::new();
    let mut last_len = 0usize;
    let mut deliberated = false;

    while sched.has_ready() && !sched.is_idle() {
        sched.slice(&ctl, TimeBudget::none());

        // Report newly generated tokens.
        if let Some(s) = sched.get(0) {
            let gen = s.generated();
            if gen.len() > last_len {
                let text = tok
                    .decode(&gen[last_len..], true)
                    .unwrap_or_else(|_| "<decode error>".into());
                println!("  generated: {text:?} (tokens {:?})", &gen[last_len..]);
                last_len = gen.len();
            }

            // Fire one deliberation interrupt mid-generation.
            if !deliberated && gen.len() >= 3 {
                deliberated = true;
                let question = Deliberation {
                    prompt: "A tool returned new information mid-task. Should the agent \
                             fold it into the current path, or fork a divergent branch?"
                        .into(),
                    inject: None,
                };
                let context = Context {
                    generated_tokens: gen.to_vec(),
                };
                // Observe the verdict, then apply it (spawns a branch if Branch).
                let decision = gate.decide(&question, &context);
                println!("  [deliberate] gate -> {:?} (confidence {:.3})",
                    decision.action, decision.confidence);
                sched.apply(Interrupt::Deliberate {
                    session: 0,
                    question,
                });
                println!("  [deliberate] live sessions now {}", sched.session_count());
            }
        }
    }

    println!("done. finished sessions: {}", sched.finished_sessions().len());
    for s in sched.finished_sessions() {
        let text = tok
            .decode(s.generated(), true)
            .unwrap_or_else(|_| "<decode error>".into());
        println!("  session {} -> {text:?}", s.id);
    }
}
