# opencode-preempt

Run models through the [Preempt](https://github.com/preempt) preemptible
inference runtime from OpenCode.

This is a thin adapter: Preempt's Rust server (`preempt-server`) keeps the KV
cache across turns (no re-prefill) and applies the 3-way **fold / branch /
abandon** decision gate when a new message lands mid-generation. This plugin
registers Preempt as an OpenAI-compatible provider and maps each OpenCode
session to one persistent Preempt conversation.

## Status

- [x] Provider registration + per-session conversation mapping.
- [x] Standard OpenAI-compatible SSE from the server.
- [ ] Disconnect → abandon (stop frees the KV cache instead of keeping it warm).
- [ ] Explicit pause/resume of a parked generation.
- [ ] Branch surfaced as an OpenCode session fork (`session.hook("fork")`).

## Setup

1. Start `preempt-server` (see the main repo):

   ```sh
   preempt_server --model /models/gemma-3-27b-it --tokenizer .../tokenizer.json \
     --size 27b --device cuda --gate-model .../fork.onnx --gate-tokenizer .../tokenizer.json \
     --host 0.0.0.0 --port 8200
   ```

2. Add the plugin to OpenCode (`opencode.jsonc`):

   ```jsonc
   {
     "$schema": "https://opencode.ai/config.json",
     "plugins": [
       { "package": "opencode-preempt", "options": { "baseURL": "http://10.0.0.145:8200/v1" } }
     ]
   }
   ```

3. `/models` → select `preempt/gemma-3-27b-it`.

## How the mapping works

| OpenCode | Preempt |
| --- | --- |
| session ID (header `x-conversation-id`) | persistent `conversation` (KV cache survives turns) |
| new message mid-generation | `handle_message` interrupts → gate → fold / branch / abandon |
| `delivery: "steer"` / `"queue"` (prompt hook) | fold (inject) / branch (fork) |
| stop (Esc) | *(future)* abandon / pause |

## Notes

- The server serves **one** model at a time; the plugin's model ID must match
  the `--size` the server was started with (`gemma-3-27b-it` for coding,
  `gemma-3-4b-it` for the demo).
- The `x-preempt-format: openai` header makes the server stream standard
  OpenAI-compatible chunks (main branch only); without it the server uses its
  branch-tagged research protocol (for the side-by-side Flutter client).
