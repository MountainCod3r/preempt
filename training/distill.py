"""Distillation: generate fork/inject labels with a strong teacher LLM.

Two phases, both driven by the teacher:

1. *generate* — invent a diverse set of `(context, question)` examples (agents
   mid-task + interruptions), so we get variety rather than hand-written cases.
2. *label* — for each example, ask the teacher to decide fold vs branch, with a
   confidence and a one-line rationale.

Run on the DGX Spark against a strong instruct model:

    python distill.py --teacher google/gemma-4-31B-it --n 2000 --output data.jsonl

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
incorporate into its current plan without changing direction. SOME are BRANCHES — events \
that force a different approach but where the current work is still worth keeping (a \
competing alternative, a contradiction worth exploring alongside). A FEW are ABANDONS — \
interruptions so divergent the current task is now pointless and should be killed outright \
(the user completely changes the goal, or new information makes the entire task obsolete).

Produce roughly 55% fold-able, 30% branch-worthy, and 15% abandon-worthy interruptions.

For each example emit a JSON object with exactly two keys:
- "context": the agent's task, what it has decided or produced so far, and its goal \
(2-3 sentences).
- "question": one sentence describing the interruption, ending with "Should the agent fold \
this in, fork a branch, or abandon the current path?".

Make the fold/branch/abandon distinction clear from the text alone. Return ONLY a JSON \
array of {n} objects, nothing else."""


LABEL_PROMPT = """\
You are labeling examples for an agent's decision gate. For each, decide whether the \
interruption is a FOLD, a BRANCH, or an ABANDON.

- "fold" (the DEFAULT): the interruption can be incorporated into the current plan without \
changing the approach — new information, a refined estimate, feedback that adjusts a choice. \
Label "fold" whenever the agent can simply incorporate it and continue.
- "branch": the interruption forces a different approach, but the current work is still \
valuable and should be kept — a competing alternative, a contradiction worth exploring \
alongside the current path. Label "branch" when the current path should be kept AND a \
divergent branch explored.
- "abandon": the interruption makes the current task pointless or obsolete — the user has \
completely changed the goal, or the new information invalidates everything done so far. \
Label "abandon" when the current path should be killed and all effort redirected to the new \
ask.

For each example emit a JSON object with three keys:
- "label": "fold", "branch", or "abandon",
- "confidence": a number 0.0 to 1.0 for how sure you are,
- "reason": one short sentence.

Input (JSON array):
{examples}

Return a JSON array with one object per input example, in the same order. Nothing else."""


class Teacher:
    """Minimal wrapper around a local instruct model via `transformers`.

    Uses `AutoTokenizer` (the text-only path — avoids the multimodal image
    processor, which needs `torchvision`/`Pillow`) and direct `model.generate`,
    with SDPA attention (no Triton / flash-attn — required on aarch64 hosts like
    the DGX Spark). Override `complete` to use vLLM or an HTTP endpoint instead.
    """

    def __init__(self, model_id: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(self.device)
        self.model.eval()

    def complete(self, prompt: str, max_new_tokens: int = 512) -> str:
        # Wrap in the chat template and pin the output format with a system
        # message (bare JSON, no reasoning), so a reasoning-capable model (e.g.
        # Qwen3.x / Gemma 4) doesn't burn the token budget on a think block.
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
            enable_thinking=False,  # suppress the <think> reasoning block
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        import torch

        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
            )
        input_len = inputs["input_ids"].shape[-1]
        return self.tokenizer.decode(out_ids[0][input_len:], skip_special_tokens=True)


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
            assert lab["label"] in ("fold", "branch", "abandon"), lab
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
    from collections import Counter
    counts = Counter(ex["label"] for ex in labeled)
    print(
        f"wrote {len(labeled)} examples to {args.output} "
        f"({dict(counts)})"
    )


if __name__ == "__main__":
    main()
