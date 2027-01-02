import Foundation

// Run against the isolated fake service in test_chains.py.
@main
struct InferenceControlTests {
    static func main() async throws {
        precondition(LoRAPrompt.fill("<one> [two]", slots: ["<one>":"[two]", "[two]":"ink"]) == "[two] ink")
        precondition(LoRAPrompt.fill("<x><x>", slots: ["<x>": String(repeating: "x", count: 2049)]) == nil)
        precondition(!LoRAPrompt.contains("pink", phrase: "ink"))
        precondition(LoRAPrompt.contains("Blue INK, paper", phrase: "ink"))
        let legacyRow = #"{"id":"a","path":"p","hint":"","missing":false,"name":"Ink","family":"klein-9b","category":"Uncategorized","trigger":"","negative":false,"strength":1}"#
        let old = try JSONDecoder().decode(AdapterCatalog.Adapter.self, from: Data(legacyRow.utf8))
        precondition(old.preview == nil && old.sample == nil && old.displayCategory == "Uncategorized")
        let extra = #","suggested_category":"Ink","compatible_models":["a"],"result":{"kind":"file"}}"#
        let card = try JSONDecoder().decode(AdapterCatalog.Adapter.self, from: Data((String(legacyRow.dropLast()) + extra).utf8))
        precondition(card.displayCategory == "Ink (suggested)" && card.compatible_models == ["a"])
        precondition(card.changes["suggested_category"] == nil)
        let decoder = JSONDecoder()
        let checkpoint = try decoder.decode(AdapterCatalog.Checkpoint.self,
            from: Data(#"{"name":"a","family":"klein-9b"}"#.utf8))
        let blocked = try decoder.decode(AdapterCatalog.Adapter.self,
            from: Data((String(legacyRow.dropLast()) + #","compatible_models":[]}"#).utf8))
        precondition(old.supports(checkpoint) && card.supports(checkpoint) && !blocked.supports(checkpoint))
        let stack = try decoder.decode(AdapterCatalog.Stack.self,
            from: Data(#"{"checkpoint":"a","layers":[{"id":"ink","strength":0.4},{"id":"metal","strength":0.7}]}"#.utf8))
        precondition(stack.matches("a", stack.layers))
        precondition(!stack.matches("b", stack.layers))
        precondition(!stack.matches("a", Array(stack.layers.reversed())))
        precondition(!stack.matches("a", [.init(id: "ink", strength: 0.5), stack.layers[1]]))
        precondition(!stack.matches("a", [.init(id: "paper", strength: 0.4), stack.layers[1]]))
        let sample = #"{"path":"/tmp/example.jpg","mime_type":"image/jpeg","width":512,"height":768,"source":"https://image.civitai.com/test.jpg"}"#
        let sampleRow = String(legacyRow.dropLast()) + #","sample":"# + sample + "}"
        let sampled = try JSONDecoder().decode(AdapterCatalog.Adapter.self, from: Data(sampleRow.utf8))
        precondition(sampled.sample?.width == 512 && sampled.sample?.height == 768 && sampled.preview == nil)
        precondition(sampled.changes["sample"] == nil)
        let model = #"{"name":"base","runtime":"sd-cli","path":"p","memory_bytes":4,"context_size":0}"#
        let indexed = String(model.dropLast()) + #","lora_samples":{"a":"# + sample + "}}"
        let indexedModel = try JSONDecoder().decode(ModelInfo.self, from: Data(indexed.utf8))
        precondition(indexedModel.lora_samples?[sampled.id]?.path == sampled.sample?.path)
        precondition(indexedModel.lora_samples?[sampled.id]?.source == "https://image.civitai.com/test.jpg")
        let gib = 1 << 30
        func reading(_ used: Int, _ budget: Int) -> ModelMemoryReading {
            ModelMemoryReading(status: ["estimated_model_bytes": used, "memory_budget_bytes": budget])
        }
        precondition(reading(Int(3.7 * Double(gib)), 32 * gib).percentage == "12%")
        precondition(reading(0, gib).percentage == "0%")
        precondition(reading(gib, 0).budget == 0 && reading(gib, 0).fill == nil)
        let absent = ModelMemoryReading(status: [:])
        precondition(absent.used == nil && absent.budget == nil && absent.percentage == nil)
        precondition(reading(5, 4).percentage == "125%" && reading(5, 4).fill == 1)
        let legacy: [String: Any] = ["resident_models": ["a"], "loading_model": "a"]
        precondition(ModelMemoryReading(status: legacy) { _ in gib }.used == gib)
        precondition(ModelMemoryReading(status: legacy).used == nil)
        precondition(ModelMemoryReading(status: ["resident_models": ["a"], "loading_model": "b"]) { _ in gib }.used == 2 * gib)

        let client = InferenceClient(socketPath: CommandLine.arguments[1], clientName: "swift-test")
        let catalog = try await client.loras()
        precondition(catalog.adapters.isEmpty && !catalog.revision.isEmpty)
        let confirmed = try await client.loras(changes: [], revision: catalog.revision)
        precondition(confirmed.revision == catalog.revision)
        let models = try await client.models()
        let route = models.first { $0.name == "draw" }
        precondition(route?.verification?.state == "unverified")
        precondition(route?.result?.objectValue?["kind"]?.stringValue == "file")
        let legacyModel = #"{"name":"legacy","runtime":"mlx","path":"p","memory_bytes":1,"context_size":0}"#
        let decoded = try JSONDecoder().decode(ModelInfo.self, from: Data(legacyModel.utf8))
        precondition(decoded.verification == nil && decoded.result == nil && decoded.lora_samples == nil)
        let limits = models.first { $0.name == "draw" }?.input_constraints
        precondition(limits?.accepts_reference_images == true && limits?.requires_prompt == true)
        precondition(limits?.max_images == 2)
        if CommandLine.arguments.last == "paused" {
            let status = try await client.status()
            precondition(PipelineMetrics(status: status).loadsPaused)
            let timed = try await client.infer(model: "cold", context: ["text": "night"])
            precondition(timed.error_code == "memory_pressure_timeout" && timed.retryable == true)
            return
        }
        let job = try await client.submitChain(steps: [
            ["name": "make", "model": "draw", "context": ["prompt": "moon"]],
            ["name": "edit", "model": "draw", "context": ["prompt": "add stars"],
             "inputs": ["reference_images": ["make.output.path"]]]
        ])
        let result = try await job.result()
        precondition(result.steps?.count == 2 && result.status == "succeeded")
        let progress = try await client.progress(requestID: job.requestID)
        precondition(progress.chainSteps?.last?.status == "succeeded")
        let held = try await client.submit(model: "text", context: ["text": "hold"])
        let cancelled = try await client.cancel(requestID: held.requestID)
        precondition(cancelled.status == "cancelled")
        let repeated = try await client.get(requestID: held.requestID, wait: true)
        precondition(repeated?.status == "cancelled")
        await held.close()
    }
}
