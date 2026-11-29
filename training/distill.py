"""Distillation: generate fork/inject labels with a strong teacher LLM.

Two phases, both driven by the teacher:

1. *generate* — invent a diverse set of `(context, question)` examples (agents
   mid-task + interruptions), so we get variety rather than hand-written cases.
2. *label* — for each example, ask the teacher to decide fold vs branch, with a
   confidence and a one-line rationale.

Run on the DGX Spark against a strong instruct model:

    python distill.py --teacher Qwen/Qwen3.8-27B --n 3000 --output data.jsonl

`transformers` is used for the teacher here; swap in vLLM (or any OpenAI-
compatible endpoint) behind the `Teacher.complete` method for higher throughput.
"""

from __future__ import annotations

import argparse
import json
import re


GENERATE_PROMPT = """\
You are generating training data for an agent's decision gate. Invent {n} diverse, \
realistic examples of an autonomous agent mid-task (researching, coding, planning, \
answering, triaging) when an interruption (new information, a result, an event) arrives.

In real agent workflows MOST interruptions are FOLDS — new information the agent can \
incorporate into its current plan without changing direction (a new fact, an updated \
estimate, feedback that refines a choice). Only SOME are BRANCHES — events that genuinely \
force a different approach (a contradiction that invalidates the plan, a competing \
alternative, a discovery that changes the goal). Produce roughly 2/3 fold-able and 1/3 \
branch-worthy interruptions.

For each example emit a JSON object with exactly two keys:
- "context": the agent's task, what it has decided or produced so far, and its goal \
(2-3 sentences).
- "question": one sentence describing the interruption, ending with "Should the agent fold \
this into its current path, or fork a divergent branch?".

Make the fold/branch distinction clear from the text alone. Return ONLY a JSON array of \
{n} objects, nothing else."""


LABEL_PROMPT = """\
You are labeling examples for an agent's decision gate. For each, decide whether the \
interruption is a FOLD or a BRANCH.

- "fold" (the DEFAULT): the interruption can be incorporated into the current plan without \
changing the approach — new information, a refined estimate, feedback that adjusts a choice, \
an extra detail. Label "fold" whenever the agent can simply incorporate it and continue.
- "branch" (RARE): the interruption forces a fundamentally different approach or a separate \
line of exploration — a contradiction that invalidates the plan, a competing alternative, a \
discovery that changes the goal. Label "branch" only when the interruption cannot be folded in.

For each example emit a JSON object with three keys:
- "label": "fold" or "branch",
- "confidence": a number 0.0 to 1.0 for how sure you are,
- "reason": one short sentence.

Input (JSON array):
{examples}

Return a JSON array with one object per input example, in the same order. Nothing else."""


class Teacher:
    """Minimal wrapper around a local instruct model via `transformers`.

    Override `complete` to use vLLM or an HTTP endpoint instead.
    """

    def __init__(self, model_id: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16
        ).to(device)
        self.pipe = pipeline("text-generation", model=model, tokenizer=self.tokenizer)

    def complete(self, prompt: str, max_new_tokens: int = 512) -> str:
        # Wrap in the chat template and pin the output format with a system
        # message (bare JSON, no reasoning), so a reasoning-capable model (e.g.
        # Qwen3.x) doesn't burn the token budget on a leading think block.
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a data-labeling assistant. Output only a bare JSON "
                    "array. Do not explain, do not reason, do not use markdown fences."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # Qwen3.5: suppress the <think> reasoning block
        )
        out = self.pipe(
            text,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            return_full_text=False,
        )[0]["generated_text"]
        return out


def extract_json_list(text: str):
    """Pull a JSON array out of model output, tolerating markdown fences, a
    leading reasoning block, trailing prose, and *truncated* arrays (salvages
    every complete object)."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    start = text.find("[")
    if start == -1:
        raise ValueError(f"no JSON array found in: {text[:200]!r}")
    end = text.rfind("]")
    if end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    # Salvage a truncated array: parse complete objects in order.
    objs = []
    decoder = json.JSONDecoder()
    i = start + 1
    n = len(text)
    while i < n:
        while i < n and text[i] in " \t\r\n,":
            i += 1
        if i >= n or text[i] == "]":
            break
        try:
            obj, i = decoder.raw_decode(text, i)
            objs.append(obj)
        except json.JSONDecodeError:
            break
    if objs:
        return objs
    raise ValueError(f"no parseable objects in: {text[:200]!r}")


def complete_json_list(teacher: Teacher, prompt: str, max_new_tokens: int, retries: int = 3) -> list:
    """Complete + parse, retrying on parse failure (transient truncation/format)."""
    last = None
    for attempt in range(retries):
        raw = teacher.complete(prompt, max_new_tokens=max_new_tokens)
        try:
            return extract_json_list(raw)
        except ValueError as e:
            last = e
            print(f"  parse failed (attempt {attempt + 1}/{retries}); retrying...", flush=True)
    raise last


def generate_scenarios(teacher: Teacher, n: int, batch: int = 10) -> list[dict]:
    examples: list[dict] = []
    while len(examples) < n:
        k = min(batch, n - len(examples))
        batch_examples = complete_json_list(
            teacher, GENERATE_PROMPT.format(n=k), max_new_tokens=4096
        )
        examples.extend(batch_examples)
        print(f"  generated {len(examples)}/{n}", flush=True)
    return examples[:n]


def label_examples(teacher: Teacher, examples: list[dict], chunk: int = 15) -> list[dict]:
    labeled: list[dict] = []
    for i in range(0, len(examples), chunk):
        batch = examples[i : i + chunk]
        labels = None
        for attempt in range(3):
            raw = teacher.complete(
                LABEL_PROMPT.format(examples=json.dumps(batch)), max_new_tokens=4096
            )
            try:
                labels = extract_json_list(raw)
                if len(labels) == len(batch):
                    break
                print(
                    f"  got {len(labels)}/{len(batch)} labels (attempt {attempt + 1}); retrying...",
                    flush=True,
                )
            except ValueError:
                print(f"  parse failed (attempt {attempt + 1}); retrying...", flush=True)
            labels = None
        if labels is None or len(labels) != len(batch):
            raise ValueError("could not label a batch after retries")
        for ex, lab in zip(batch, labels):
            assert lab["label"] in ("fold", "branch"), lab
            labeled.append({**ex, **lab})
    return labeled


def main() -> None:
    ap = argparse.ArgumentParser(description="Distill fork/inject labels from a teacher LLM.")
    ap.add_argument("--teacher", required=True, help="HF model id of the teacher instruct model.")
    ap.add_argument("--n", type=int, default=2000, help="number of examples to generate.")
    ap.add_argument("--chunk", type=int, default=15, help="examples per labeling request.")
    ap.add_argument("--gen-batch", type=int, default=10, help="scenarios per generation request.")
    ap.add_argument("--output", default="data.jsonl", help="output JSONL path.")
    args = ap.parse_args()

    teacher = Teacher(args.teacher)
    print(f"generating {args.n} scenarios with {args.teacher} ...")
    examples = generate_scenarios(teacher, args.n, args.gen_batch)
    print(f"labeling {len(examples)} examples ...")
    labeled = label_examples(teacher, examples, args.chunk)

    with open(args.output, "w", encoding="utf-8") as f:
        for ex in labeled:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    n_branch = sum(1 for ex in labeled if ex["label"] == "branch")
    print(
        f"wrote {len(labeled)} examples to {args.output} "
        f"({n_branch} branch, {len(labeled) - n_branch} fold)"
    )


if __name__ == "__main__":
    main()
