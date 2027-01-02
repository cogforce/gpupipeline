# Client adoption guide

[0.9.0 release candidate](release-0.9.0.md) · Optional model fields, inpainting context and retry handling

This guide describes how LLM Studio and World Studio can submit inference jobs to the shared GPU Pipeline service. The service owns the llama.cpp/Metal and MLX processes, keeps one model runtime resident, and arbitrates requests from both apps.

## Current app state

LLM Studio currently has a Python inference path in `App/Contents/Resources/studio.py`. Its `complete()` function calls a locally managed OpenAI-compatible endpoint, and its runtime loader starts `llama-server` or `mlx_lm.server` itself. Adopting GPU Pipeline means routing those requests through the service and disabling that app-side model launch for service-managed models.

World Studio has a local Swift client integration in `CreativeInputPanel.swift`. It uses service task metadata to distinguish image-generation models from image helpers such as upscalers.

## Prerequisites shared by both apps

1. Install and start the GPU Pipeline LaunchAgent. The default socket is `~/Library/Application Support/GPU Pipeline/pipeline.sock`.
2. Add available model aliases to `~/Library/Application Support/GPU Pipeline/config.json`. The current local aliases are `qwen3-8b` and `gemma4-mlx`.
3. In each app, call `models()` during startup or when opening its model picker. Use the service's `name` as the model identifier in requests. Do not launch a separate local inference process for a request sent to this service.
4. Keep the client request context as role/content messages. Pass app-owned temperature and output-token settings under `context.options`.

## Shared request and result shape

The client-facing transport is a Unix domain socket. SDKs exchange one newline-terminated JSON object per operation. A request uses a service model alias:

```json
{
  "op": "submit",
  "model": "qwen3-8b",
  "client": "llm-studio",
  "priority": 1,
  "context": {
    "messages": [
      {"role": "system", "content": "Be concise."},
      {"role": "user", "content": "Summarize this code."}
    ],
    "options": {"temperature": 0.35, "max_tokens": 1200}
  }
}
```

The first response is an `accepted` event with a request ID. The connection then receives a `completed` event containing the result:

```json
{
  "request_id": "...",
  "status": "succeeded",
  "model": "qwen3-8b",
  "output": "...",
  "input_tokens": 431,
  "output_tokens": 97,
  "total_tokens": 528,
  "token_count_source": "runtime",
  "queued_seconds": 0.02,
  "model_load_seconds": 4.8,
  "inference_seconds": 2.1,
  "execution_seconds": 6.9,
  "total_seconds": 6.92,
  "error": null
}
```

Token fields may be null if a runtime does not return usage data. `model_load_seconds` is zero when the selected model is already resident. `queued_seconds` is the time before dispatch. `execution_seconds` includes model loading and inference. `total_seconds` runs from submission through completion.

Priority defaults to zero. Higher values increase the cost of delaying that request in the scheduler's dispatch plan. Keep priority values small and reserve higher values for latency-sensitive interactive work.

## LLM Studio adoption

### Request path

Keep LLM Studio's UI-facing routes, conversation storage, agent tools, and context management. Replace the model selection and inference portion behind `complete()`:

1. Add a service mode or make service-managed models the default. Represent each service model as an LLM Studio model row with its service alias stored alongside the app's existing model ID.
2. Populate those rows from `InferenceClient.models()`. Preserve the service alias, runtime, model path, context size, and memory estimate in the row metadata.
3. For a service-managed row, skip LLM Studio's `load_model()` and its `llama-server`/`mlx_lm.server` process lifecycle. Send messages and options to GPU Pipeline instead.
4. Convert the returned result into the OpenAI-compatible object shape expected by existing internal call sites. Keep recording token use and the returned timings in LLM Studio's conversation/performance metadata.
5. Leave non-pipeline providers on their existing path during a staged rollout. Apple Intelligence is outside this service's current llama.cpp/MLX scope.

The Python SDK is asynchronous while LLM Studio's `complete()` is currently synchronous. Its HTTP request handlers run on worker threads, so a narrow adapter can call `asyncio.run(client.infer(...))` there. If the request layer becomes async, await the SDK directly instead.

```python
import asyncio
import io
import json
from gpu_pipeline import InferenceClient

pipeline_client = InferenceClient(client_name="llm-studio")

def pipeline_complete(model_alias, messages, temperature, max_tokens):
    return asyncio.run(pipeline_client.infer(
        model_alias,
        {
            "messages": messages,
            "options": {"temperature": temperature, "max_tokens": max_tokens},
        },
        priority=1,
    ))

def as_openai_response(result):
    payload = {
        "choices": [{"message": {"role": "assistant", "content": result["output"]}}],
        "usage": {
            "prompt_tokens": result["input_tokens"],
            "completion_tokens": result["output_tokens"],
            "total_tokens": result["total_tokens"],
        },
        "gpu_pipeline": {
            "request_id": result["request_id"],
            "timings": {
                "queued_seconds": result["queued_seconds"],
                "model_load_seconds": result["model_load_seconds"],
                "inference_seconds": result["inference_seconds"],
                "execution_seconds": result["execution_seconds"],
                "total_seconds": result["total_seconds"],
            },
        },
    }
    return io.BytesIO(json.dumps(payload).encode())
```

### Streaming and context notes

GPU Pipeline currently returns a completed response, not incremental tokens. LLM Studio's existing `stream=True` UI path can temporarily wrap the final text in one SSE content chunk followed by `[DONE]`. The UI will show the answer after inference finishes. True token-by-token streaming requires a later service protocol addition.

LLM Studio's `context_manager.py` currently asks the selected runtime to render and tokenize a prompt before inference. The shared socket API does not expose a tokenizer operation. For service-backed rows, keep the conservative local context estimate and use the `context_size` from `models()` as the ceiling. Treat the returned runtime token counts as authoritative after completion.

LLM Studio's native launcher currently allows Python 3.9. The GPU Pipeline package requires Python 3.11 or newer. Either raise that check and ensure the selected interpreter can import the packaged SDK, or keep a small stdlib Unix-socket client shim inside LLM Studio's resources. Do not point the app at the service's internal loopback runtime server.

### LLM Studio validation checklist

- Service model rows appear in the picker with their aliases intact.
- A chat request reaches the service and does not spawn a second inference process.
- The returned answer still enters the existing conversation store.
- Input/output token counts and timings appear in the performance view.
- The current one-chunk SSE compatibility mode works for chat UI.
- Agent, coding, and benchmark call sites using `complete()` all use the same service path for service-managed models.
- A service or socket failure produces an actionable UI error and does not leave the app's runtime lock held.

## World Studio adoption

World Studio can use the included Swift package directly. Add `SwiftClient/` as a local Swift package dependency in Xcode, then create one client for the app lifecycle:

```swift
import GPUPipelineClient

let inference = InferenceClient(clientName: "world-studio")
let availableModels = try await inference.models()
// Bind availableModels to the model picker. Store the selected `name` alias.

let job = try await inference.submit(
    model: selectedModel.name,
    context: [
        "messages": [
            ["role": "system", "content": "Help create and revise a world."],
            ["role": "user", "content": userPrompt],
        ],
        "options": ["temperature": 0.7, "max_tokens": 1600],
    ],
    priority: 1
)

let result = try await job.result()
guard result.status == "succeeded" else {
    throw PipelineClientError.service(result.error ?? "Inference failed")
}
worldDocument.appendAssistantText(result.output ?? "")
usageView.update(input: result.input_tokens, output: result.output_tokens)
performanceView.update(
    queue: result.queued_seconds,
    load: result.model_load_seconds,
    inference: result.inference_seconds,
    total: result.total_seconds
)
```

The SDK also offers `infer(model:context:priority:)` for a single submit-and-wait call. `submit()` returns a `JobHandle` as soon as the service accepts a request. The handle remains connected while the request runs. If the app loses that connection, retain `requestID` and use `get(requestID:wait:)` to check the result while the service process remains alive.

For image generation, select a model whose service metadata has `task == "image-generation"`, then send a prompt and generation options:

```swift
let result = try await inference.infer(
    model: "flux2-klein-mlx",
    context: [
        "prompt": "A quiet mountain observatory at dusk",
        "width": 512,
        "height": 512,
        "steps": 20,
        "guidance": 1.5,
    ],
    priority: 1
)
guard result.status == "succeeded",
      let artifact = result.outputPayload?.objectValue,
      let path = artifact["path"]?.stringValue else {
    throw PipelineClientError.service(result.error ?? "Image generation failed")
}
let imageURL = URL(fileURLWithPath: path)
```

The current World Studio adapter shows only image-generation aliases in the image model picker and previews the returned PNG. Image references are passed as local paths in `image_paths`. For the `flux2-klein-gguf` alias, GPU Pipeline sends text-only prompts to `/v1/images/generations` and reference-image prompts to `/v1/images/edits` on its private loopback stable-diffusion.cpp worker. The GGUF needs the matching Qwen3 4B GGUF and FLUX.2 VAE paths in its runtime config. The FLUX.2 Klein guide documents 4B GGUF image generation and editing with reference images.

### World Studio validation checklist

- The model picker uses service aliases from `models()` rather than hard-coded paths.
- The app connects to the default per-user socket and shows an error if the LaunchAgent is unavailable.
- The UI distinguishes accepted/running work from completed and failed work.
- Results are associated with the originating world/project and conversation.
- Token and timing fields are displayed or retained in project telemetry.
- Disconnecting a client does not falsely report that an accepted job was cancelled. Use explicit cancellation in next-release builds.

## Operations and known limits

Check service health with the Swift or Python client's `status()` call. The LaunchAgent also appears as `com.gpupipeline.service` in the current user's launchd domain. The socket is private to that user.

Jobs and request IDs are currently held in memory and are not persisted across service restarts. Token streaming is unsupported. Model aliases must be unique in the service config. Keep all Llama/MLX requests that should share GPU scheduling on GPU Pipeline rather than letting an app launch a private runtime alongside it.

## Next release controls

Read each model's optional `input_constraints` from `models()`. Show a prompt field when `accepts_prompt` is true and require it when `requires_prompt` is true. Enable the reference picker when `accepts_reference_images` is true. Enforce `min_images` and `max_images` (null means no declared count limit). A model's optional `max_reference_images` catalog setting can lower that limit. Image generation accepts local paths up to 128 MiB combined. Check `accepts_inline_images` before offering inline data. On older services with missing constraints, preserve existing task-specific forms.

Version 1 chains run 1–64 named steps in order. Put literal values in `context` and references to earlier results in `inputs`. Use a list for multiple reference images. Paths must exist when the consuming step starts. Each step competes for the queue independently. Failure or cancellation skips downstream steps.

```python
job = await client.submit_chain([
    {"name": "scene", "model": "flux2-klein-gguf", "context": {"prompt": "A cedar cabin"}},
    {"name": "edit", "model": "flux2-klein-gguf", "context": {"prompt": "Add snow"},
     "inputs": {"reference_images": ["scene.output.path"]}},
])
progress = await client.get(job.request_id)
result = await job.result()
```

```swift
let job = try await client.submitChain(steps: [
    ["name": "scene", "model": "flux2-klein-gguf", "context": ["prompt": "A cedar cabin"]],
    ["name": "edit", "model": "flux2-klein-gguf", "context": ["prompt": "Add snow"],
     "inputs": ["reference_images": ["scene.output.path"]]]
])
let progress = try await client.progress(requestID: job.requestID)
let result = try await job.result()
```

Save the request ID to reconnect until service restart. A Stop button can call `await client.cancel(job.request_id)` or `try await client.cancel(requestID: job.requestID)`. Wait for the confirmed result. Stopping an active worker can require reloading the model. Repeated cancellation returns the terminal result. Generated files remain on disk.

When macOS reports critical RAM pressure, the scheduler pauses cold loads until a safe reading arrives. Missing readings cannot lift the pause. Set the top-level catalog field `pressure_timeout_seconds` to a positive number (default 60). Offer a retry on `memory_pressure_timeout` with `retryable` set to true. Use `loads_paused` for the pause indicator and `metrics_timestamp` for freshness. GPU utilization and estimated model bytes are separate readings.

## Klein image recipes

Use an image-generation alias with a Klein 4B, Klein 9B or Klein Base 9B GGUF checkpoint, matching text encoder and VAE. The editor needs a compatible Metal build of sd-cli beside sd-server. Weights are local and separate. Check the **Monitor and Image Editor** menu, then open **Image Editor**.

### Scan and confirm

Use **Scan folders** for an offline preview. Scans skip symlinks and read safetensors headers. Content hashes identify copies and moved adapters. A missing file remains visible. A generic 9B label alone cannot establish base versus distilled compatibility. Check the training checkpoint before confirming the family. Expand a library item, edit its label, category, trigger and default strength, click **Apply changes to preview**, then **Confirm**. Confirming writes a private loras.json alongside config.json and backs up the previous adapter catalog.

The Unix socket operation `loras` accepts optional `roots` and returns `revision`, `adapters`, `models` and `warnings`. To save, repeat the same roots with the preview revision and a list of changes keyed by ID. The service resolves all paths itself. Review a refreshed preview if the revision changes. The status bridge cannot save changes.

```python
preview = await client.loras(["/path/to/adapters"])
for entry in preview["adapters"]:
    print(entry["id"], entry["name"], entry["category"], entry["hint"])
# After checking the training checkpoint, substitute the reviewed ID.
await client.loras(["/path/to/adapters"], revision=preview["revision"],
                   changes=[{"id": reviewed_id, "family": "klein-9b", "category": "Pencil & sketch"}])
```

### Combine or sequence

Each stage blends the enabled layers together. Stage one accepts ordered source images. Later stages edit the preceding output. Reorder the stages to change the sequence. The editor uses the explicit layer list, so use **Add preset** to include an alias's configured adapter. API requests that omit `loras` retain the single-adapter preset. An empty array explicitly bypasses all adapters.

```python
steps = [
    {"name": "compose", "model": alias, "context": {
        "image_paths": [subject_path, background_path],
        "prompt": "Place the bicycle from image 1 in the alley from image 2.",
        "loras": [{"id": ink_id, "strength": 0.65, "use_trigger": True},
                  {"id": wash_id, "strength": 0.3}],
        "width": 768, "height": 512, "seed": 42, "steps": 4, "guidance": 1}},
    {"name": "finish", "model": alias, "inputs": {"image_paths": ["compose.output.path"]},
     "context": {"prompt": "Keep the layout and soften the shadows.",
                 "width": 768, "height": 512, "loras": [{"id": wash_id, "strength": 0.2}]}}
]
job = await client.submit_chain(steps)
result = await job.result()
print(result["status"], result["steps"])
```

In Swift, use `try await client.loras(roots: folders)`, then `client.loras(roots: folders, changes: changes, revision: preview.revision)` after review. Pass the same step dictionaries to `try await client.submitChain(steps: steps)`. Read `result.outputPayload?.objectValue?["path"]?.stringValue` and inspect `result.steps` for failures.

Strength defaults to the catalog value. Use 0 to bypass or set `enabled` to false. The editor permits up to 2, or down to −2 after explicitly confirming negative strength support for that adapter. Use only ranges documented by its author. Optional `use_trigger` adds the catalog trigger text. Seed accepts 0–2147483647, steps 1–100 and guidance 0–30. Images must be 256–1024 pixels per output side in increments of 16. Input files total at most 128 MiB per stage. Output includes the checkpoint, applied adapter list and effective context in `recipe`. Saved editor recipes contain local paths, prompts and settings. Keep them private and retain the original files.

The service checks parsed multipliers and full tensor counts. An incompatible CLI or partial application fails the edit. Each CLI invocation ends before the next job starts. For an opt-in integration check, run a fixed seed with one known-compatible 9B adapter at two strengths, then bypass it. Compare the application records, outputs and source hashes. Repeat with two references, two adapters and reversed stages. Follow with a plain edit and check for residual styles.

MLX chat requires exactly one matching resolved startup path in the server model list. If it is absent or repeated, check the configured directory and MLX server version. GPU Pipeline rejects the request before sending its prompt.

### LoRA cards in 0.5.2

Read optional fields on each adapter from the existing loras response. Show suggested_category only when the saved category is empty or Uncategorized. Suggestions come from filename hints and a digest lookup. Saving remains explicit. compatible_models lists configured aliases with matching checkpoint family, excluding missing adapters. Check the selected alias's input_constraints for its image limits. A family match does not establish successful inference.

inputs describes ordered image_paths, prompt, dimensions, steps, seed, guidance and layer strength. Send an ordered loras array as above. result describes the PNG path and metadata. preview is null unless a verified bundled example matches the exact adapter digest and family. The included PixelArt Redmond example used two project assets at strength 0.7 and seed 42. Display `preview.path` locally when available. Otherwise use the publisher sample from `lora_samples` keyed by adapter ID, then a placeholder. See the [socket snapshot](models/catalog.md) for example coverage. No user edits are collected. Older services omit these fields.

### Route discovery in 0.6.0

The models operation adds optional result and verification objects. Read result.kind as text, structured, summary, file, files or unknown. A file result uses output.path. A material bundle uses output.maps and output.height_npy. RIFE, depth, SAM3, the LTX encoder and Stable Audio currently return summaries. Use input_constraints for accepted references. Input-only image tasks now advertise image-input even when an old config defaults to text.

Verification covers the configured alias. A missing or unreadable checked component reports blocked with a reason. Otherwise unverified means no matching validated run in this daemon session. Verified includes checked_at in Unix seconds. The service checks file identities and timestamps for weights, companion files and the runtime executable. This does not audit imported Python packages or prove that every request or custom adapter blend will work. Explicit CLI edits on a server alias cannot verify the server. Pressure and current residency remain in status. Treat missing fields from older daemons as unknown and preserve working legacy actions.

## Recovering accepted requests in 0.8.0

Generate a unique request ID and save it before submission. The installed daemon commits the request before sending accepted. If the socket closes, reconnect to the same socket and ask for that ID. Do not automatically generate a replacement ID. A second submission using a retained ID returns a duplicate error.

```python
reply = await client.get(request_id, wait=True)
```

```swift
let result = try await client.get(requestID: requestID, wait: true)
```

The installed launchd agent uses KeepAlive. On startup the service restores unfinished requests in acceptance order with their priorities and runs them through the scheduler. Scheduling can reorder work. A committed chain step is reused. An interrupted step may run again, including after writing its output but before recording success. Use distinct artifact paths and tolerate extra files. A recorded cancellation prevents replay. A missing model or required input can produce a terminal failure. Keep referenced files, model aliases and adapter files unchanged until completion. File contents are not backed up by the queue.

The service keeps a user-only SQLite file beside the socket, normally ~/Library/Application Support/GPU Pipeline/pipeline.sock.sqlite3. It contains pending inputs and completed step outputs. Terminal writes clear the request payload and intermediate checkpoint field. Results including chain outputs, paths and errors remain available for seven days, with expired rows removed hourly or at startup. Result text can contain prompts. Output files have separate lifetimes. Protect the database and backups like the original inputs. Status counts in-memory jobs, while get and wait also consult stored results.

For a backup or rollback, drain the service and stop it before copying the configuration and SQLite database with any journal files. Keep the queue in place across upgrades. Earlier versions ignore this database and cannot export their in-memory history. Do not run a second daemon on another socket against the same GPU during recovery.

### Optional local LoRA stills

On a service with an imported sample cache, `models[].lora_samples` maps registered compatible adapter IDs to local stills. The `loras` operation also exposes `adapters[].sample`, including when scanning an unregistered file that matches the cache. Each entry has `path`, `mime_type`, `width`, `height` and a publisher `source` URL. Use the local path to display the image. These fields are optional. Older clients can continue reading the bundled `preview` object.

Prefer a known local `preview`, then `sample`, then a placeholder. A publisher image shows an example style. Its generation settings and compatibility with a particular checkpoint are unknown. Keep using `compatible_models` for selection and check `output.applied` after inference. A missing sample never enables or disables an adapter.

The offline importer `gpu_pipeline.samples.install(folder, records)` needs Pillow and a trusted map of adapter SHA-256 to a tuple containing the weight Path, image Path named by the digest and verified publisher URL. Use the `lora-samples` folder beside loras.json. Import only approved images matched to the publisher's exact version. No preview downloads occur during queries. Reimport after moving or replacing weights. Keep third-party images out of release packages.

### LoRA prompts and stack evidence

Use the existing `loras` request. For each adapter, display `guidance.status` (required, suggested, unnecessary or unknown), `phrases`, `source`, `evidence`, `example`, `family` and `conflict` when present. A missing phrase leaves its necessity unknown unless the source explicitly says otherwise. Examples are starting points. Display the saved `trigger` first and preserve it when changing a recipe. New fields are optional and read-only.

Treat an empty `compatible_models` as no recommended aliases. Only fall back to matching nonempty families if the field is absent. Hide recommendations for missing files or conflicts, including a base checkpoint paired with a distilled variant. A warning on an existing recipe preserves the layers. Existing server validation and explicit cross-lineage requirements still apply.

To import a local JSON manifest, run `python3 -m gpu_pipeline.guidance /path/to/reviewed.json` in the service environment. Use `--folder` for a separate service support directory. The command replaces the local guidance index after checking the full SHA-256 of each catalogued match. Supply a complete manifest and retain the original. Uncatalogued records are skipped. The imported file must be a regular JSON file of at most 8 MiB. A sample input follows. Substitute an actual digest.

```json
{"models":[{"sha256":"<64 hexadecimal digits>","base_model":"Flux.2 Klein 9B","status":"suggested","phrases":["ink drawing of <subject>"],"example":"ink drawing of a lighthouse","source":"Local model card","evidence":"Creator suggestion"}]}
```

A version manifest can use `triggers` instead of `phrases`. Separate alternatives, fill template slots and preview changes before applying them. The editor keeps selected phrases on individual layers. When a custom phrase is active, the editor combines all active phrases in order with the stage text and sends the result as `prompt` with `use_trigger` false on every layer. Otherwise the existing service applies requested saved triggers. Disabled and zero-strength layers contribute nothing. Engine-specific loader tags remain internal.

The optional `tested_stacks` array lists checkpoint aliases and ordered `layers` with `id` and `strength`. Require an exact match to label a stack tested. This records successful application and a valid output image, without judging its appearance. The private `lora-stacks.json` keeps up to 32 recent combinations per checkpoint file, with its digest. A hash of file identity and timestamps prevents reuse after a checkpoint changes or moves. It contains no prompts or reference images. Experimental suggestions are untested. The separate `lora-guidance.json` contains imported examples. Removing these files clears the corresponding evidence without modifying saved recipes or the catalog.
