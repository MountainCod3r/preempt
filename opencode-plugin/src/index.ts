import { Model, Plugin, Provider } from "@opencode/plugin"

/**
 * OpenCode plugin for the Preempt preemptible inference runtime.
 *
 * It registers `preempt` as an OpenAI-compatible provider pointing at a running
 * `preempt-server`, and maps each OpenCode session to a persistent Preempt
 * conversation (the server keeps the KV cache across turns, and applies the
 * fold/branch/abandon gate when a new message lands mid-generation).
 *
 * Configuration (project `opencode.jsonc` or global):
 *
 * ```jsonc
 * {
 *   "plugins": [
 *     {
 *       "package": "opencode-preempt",
 *       "options": { "baseURL": "http://10.0.0.145:8200/v1" }
 *     }
 *   ]
 * }
 * ```
 *
 * Then `/models` and pick `preempt/gemma-3-27b-it`.
 */

export default Plugin.define({
  id: "preempt",

  async setup(ctx) {
    const baseURL =
      (ctx.options.baseURL as string | undefined) ??
      "http://127.0.0.1:8200/v1"

    const providerID = Provider.ID.make("preempt")
    const modelID = Model.ID.make("gemma-3-27b-it")

    // Register the provider + the model it serves. The server reports a single
    // model (`/v1/models`); the model ID here must match what the server loaded
    // (--size 27b by default; use "gemma-3-4b-it" for the demo build).
    await ctx.provider.transform((editor) => {
      editor.add({
        info: {
          ...Provider.Info.empty(providerID),
          name: "Preempt",
          activation: "enabled",
          package: "@opencode/ai/providers/openai-compatible",
          settings: { baseURL },
        },
        models: [
          {
            ...Model.Info.default(providerID, modelID),
            name: "Preempt Gemma 3 27B",
          },
        ],
      })
    })

    // Map each OpenCode session to one persistent Preempt conversation and ask
    // the server for standard OpenAI-compatible SSE (the stock provider format).
    // Fires for every model request; the extra headers are ignored by other
    // providers' servers, so no per-provider scoping is needed.
    await ctx.session.hook("http.request", (event) => {
      event.request.headers.set("x-conversation-id", event.sessionID)
      event.request.headers.set("x-preempt-format", "openai")
    })
  },
})
