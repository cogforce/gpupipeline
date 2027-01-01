import AppKit
import SwiftUI
import GPUPipelineClient

private struct Layer: Codable, Identifiable {
    var id: String
    var strength: Double
    var enabled = true
    var trigger = false
    var phrase: String?
    var active: Bool { enabled && strength != 0 }
    var fields: [String: Any] {
        ["id": id, "strength": strength, "enabled": enabled, "use_trigger": trigger]
    }
}

private struct EditStage: Codable {
    var prompt = ""
    var layers: [Layer] = []
    func prefix(_ adapters: [AdapterCatalog.Adapter]) -> [String] {
        layers.filter(\.active).compactMap { layer in
            if let phrase = layer.phrase { return phrase }
            guard layer.trigger, let row = adapters.first(where: { $0.id == layer.id }),
                  !row.trigger.isEmpty else { return nil }
            return row.trigger
        }
    }

    func rendered(_ adapters: [AdapterCatalog.Adapter]) -> String {
        (prefix(adapters) + [prompt]).joined(separator: " ")
    }

    var steps = 4
    var guidance = 1.0
    var seed = 42
}

private struct Recipe: Codable {
    var model = ""
    var images: [String] = []
    var stages = [EditStage()]
    var width = 512
    var height = 512

    func requests(_ adapters: [AdapterCatalog.Adapter]) -> [[String: Any]] {
        stages.enumerated().map { i, stage in
            var context: [String: Any] = ["prompt": stage.prompt, "loras": stage.layers.map(\.fields),
                "seed": stage.seed, "steps": stage.steps, "guidance": stage.guidance,
                "width": width, "height": height]
            // Only materialize selected phrases for new recipes. Preserve the legacy wire format.
            if stage.layers.contains(where: { $0.active && $0.phrase != nil }) {
                context["prompt"] = stage.rendered(adapters)
                context["loras"] = stage.layers.map { layer in
                    var fields = layer.fields
                    fields["use_trigger"] = false
                    return fields
                }
            }
            var inputs: [String: Any] = [:]
            if i == 0 { context["image_paths"] = images }
            else { inputs["image_paths"] = ["edit\(i).output.path"] }
            return ["name": "edit\(i+1)", "model": model, "context": context, "inputs": inputs]
        }
    }
}

struct ImageEditor: View {
    private let client = InferenceClient(clientName: "gpu-pipeline-editor")
    @State private var catalog: AdapterCatalog?
    @State private var recipe = Recipe()
    @State private var search = ""
    @State private var selected = 0
    @State private var roots: [String] = []
    @State private var dirty = false
    @State private var busy = false
    @State private var job: String?
    @State private var message = ""
    @State private var output: String?

    private var checkpoint: AdapterCatalog.Checkpoint? {
        catalog?.models.first { $0.name == recipe.model }
    }
    private func adapter(_ id: String) -> AdapterCatalog.Adapter? {
        catalog?.adapters.first { $0.id == id }
    }
    private func load(_ folders: [String] = [], save: Bool = false) async {
        busy = true
        defer { busy = false }
        do {
            let data = try await client.loras(roots: folders,
                changes: save ? catalog?.adapters.map(\.changes) : nil, revision: catalog?.revision)
            catalog = data
            roots = save ? [] : folders
            dirty = !roots.isEmpty
            if recipe.model.isEmpty { recipe.model = data.models.first?.name ?? "" }
            message = data.warnings.joined(separator: "\n")
            if data.models.isEmpty { message += " Configure a Klein checkpoint, VAE and text encoder first." }
        } catch { message = error.localizedDescription }
    }

    private func choose(folders: Bool) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = folders
        panel.canChooseFiles = !folders
        if !folders { panel.allowedContentTypes = [.png, .jpeg] }
        panel.allowsMultipleSelection = true
        guard panel.runModal() == .OK else { return }
        let paths = panel.urls.map(\.path)
        if folders { Task { await load(paths) } }
        else { recipe.images += paths }
    }

    private func recipeFile(save: Bool) {
        do {
            if save {
                let panel = NSSavePanel()
                panel.nameFieldStringValue = "Klein recipe.json"
                if panel.runModal() == .OK, let url = panel.url {
                    try JSONEncoder().encode(recipe).write(to: url, options: .atomic)
                }
            } else {
                let panel = NSOpenPanel()
                panel.allowedContentTypes = [.json]
                if panel.runModal() == .OK, let url = panel.url {
                    let loaded = try JSONDecoder().decode(Recipe.self, from: Data(contentsOf: url))
                    guard (1...64).contains(loaded.stages.count) else { throw CocoaError(.fileReadCorruptFile) }
                    selected = 0
                    recipe = loaded
                    output = nil
                }
            }
        } catch { message = error.localizedDescription }
    }

    private func submit() async {
        busy = true
        output = nil
        message = "Submitting edits…"
        defer { busy = false; job = nil }
        do {
            let handle = try await client.submitChain(steps: recipe.requests(catalog?.adapters ?? []))
            job = handle.requestID
            message = "Queued · \(handle.requestID)"
            let result = try await handle.result()
            let failed = result.steps?.first { $0.status == "failed" }?.name
            message = [failed, result.error ?? result.status].compactMap { $0 }.joined(separator: " · ")
            if result.status == "succeeded", let refreshed = try? await client.loras() {
                catalog = refreshed
            }
            output = result.outputPayload?.objectValue?["path"]?.stringValue
        } catch { message = error.localizedDescription }
    }

    var body: some View {
        VStack(alignment: .leading) {
            HSplitView {
                library.frame(minWidth: 290, idealWidth: 320)
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        Picker("Checkpoint alias", selection: $recipe.model) {
                            ForEach(catalog?.models ?? [], id: \.name) { item in
                                Text(item.name).tag(item.name)
                            }
                        }
                        Text("The layers below replace the alias preset. An empty list runs the plain checkpoint.")
                            .font(.caption).foregroundStyle(.secondary)
                        if let id = checkpoint?.default_id, let preset = adapter(id) {
                            Button("Add preset · " + preset.name) {
                                recipe.stages[selected].layers.append(Layer(id: id, strength: checkpoint?.default_strength ?? preset.strength))
                            }.disabled(dirty || !preset.supports(checkpoint) ||
                                       recipe.stages[selected].layers.contains { $0.id == id })
                        }
                        references
                        stages
                        HStack {
                            Button("Open recipe…") { recipeFile(save: false) }
                            Button("Save recipe…") { recipeFile(save: true) }
                            Spacer()
                            Button("Run edits") { Task { await submit() } }
                                .buttonStyle(.borderedProminent)
                                .disabled(dirty || checkpoint == nil || recipe.stages.contains { $0.prompt.isEmpty })
                        }
                        if let output {
                            preview(output, size: 320)
                            Button("Show result in Finder") {
                                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: output)])
                            }
                        }
                    }.padding()
                }.frame(minWidth: 540)
            }.disabled(busy)
            HStack {
                if busy { ProgressView().controlSize(.small) }
                ScrollView { Text(message).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) }
                    .frame(height: 46)
                if let job {
                    Button("Cancel") {
                        Task {
                            do { _ = try await client.cancel(requestID: job) }
                            catch { message = error.localizedDescription }
                        }
                    }
                }
            }.padding(.horizontal)
        }.frame(minWidth: 900, minHeight: 620).task { await load() }
    }

    private var library: some View {
        VStack(alignment: .leading) {
            Text("LoRA library").font(.title2.bold())
            HStack {
                Button("Scan folders…") { choose(folders: true) }.disabled(dirty)
                if dirty {
                    Button("Confirm") { Task { await load(roots, save: true) } }
                    Button("Discard") { Task { await load() } }
                }
            }
            if dirty { Text("Review changes before saving the catalog.").font(.caption) }
            TextField("Search names or categories", text: $search)
            let rows = (catalog?.adapters ?? []).filter {
                search.isEmpty || ($0.name + " " + $0.displayCategory).localizedCaseInsensitiveContains(search)
            }
            let groups = Dictionary(grouping: rows, by: \.displayCategory)
            List {
                ForEach(groups.keys.sorted(), id: \.self) { category in
                    Section(category) {
                        ForEach(groups[category] ?? []) { row in
                            adapterRow(row)
                        }
                    }
                }
            }
        }.padding(12)
    }

    @ViewBuilder private func adapterRow(_ row: AdapterCatalog.Adapter) -> some View {
        let reason = row.missing ? "File missing" : row.family.isEmpty ? "Confirm checkpoint family" :
            row.supports(checkpoint) ? "" : "No compatible checkpoint selected"
        DisclosureGroup {
            if let sample = row.preview, !row.missing,
               let image = NSImage(contentsOfFile: sample.path) {
                Image(nsImage: image).resizable().scaledToFit().frame(maxHeight: 160)
                    .accessibilityLabel("Sample for " + row.name)
                Text("Strength \(sample.strength, specifier: "%.2f") · \(sample.reference_count) references")
            } else if !row.missing, let sample = row.sample,
                      let image = NSImage(contentsOfFile: sample.path) {
                Image(nsImage: image).resizable().scaledToFit().frame(maxHeight: 160)
                    .accessibilityLabel("Catalog sample for " + row.name)
                Text("Catalog sample · \(sample.width) × \(sample.height)")
                    .font(.caption).help(sample.source)
            } else {
                Label("No verified sample", systemImage: "photo")
            }
            if row.inputs != nil {
                Text("Prompt + ordered images → PNG")
                Text("Strength \(row.negative ? "−2" : "0") to 2 · 1–100 steps · 256–1024 px")
                let aliases = (catalog?.models ?? []).filter { row.supports($0) }
                Text(aliases.isEmpty ? "No matching checkpoint" : aliases.map(\.name).joined(separator: ", "))
                    .font(.caption).textSelection(.enabled)
            }
            PhrasePanel(stage: $recipe.stages[selected], row: row, adapters: catalog?.adapters ?? [],
                        checkpoint: checkpoint, stacks: catalog?.tested_stacks ?? [])
                .id(selected)
                .disabled(dirty)
            Text(row.path).font(.caption).textSelection(.enabled)
            if !row.hint.isEmpty { Text(row.hint).font(.caption) }
            AdapterSettings(row: row) { updated in
                if let index = catalog?.adapters.firstIndex(where: { $0.id == row.id }) {
                    catalog?.adapters[index] = updated
                    dirty = true
                }
            }
        } label: {
            HStack {
                VStack(alignment: .leading) {
                    Text(row.name)
                    if !reason.isEmpty { Text(reason).font(.caption).foregroundStyle(.secondary) }
                    if !row.trigger.isEmpty {
                        Text(row.trigger).font(.caption)
                    } else if let info = row.guidance {
                        Text("Trigger · " + info.status.capitalized).font(.caption)
                    }
                }
                Spacer()
                Button("Add") {
                    recipe.stages[selected].layers.append(Layer(id: row.id, strength: row.strength))
                }.disabled(!reason.isEmpty || dirty || recipe.stages[selected].layers.contains { $0.id == row.id })
            }
        }
    }

    @ViewBuilder private func preview(_ path: String, size: CGFloat) -> some View {
        if let image = NSImage(contentsOfFile: path) {
            Image(nsImage: image).resizable().scaledToFit().frame(height: size).help(path)
        } else { Text("Missing image: \(path)") }
    }

    private var references: some View {
        VStack(alignment: .leading) {
            Button("Add reference images…") { choose(folders: false) }
            ScrollView(.horizontal) {
                HStack {
                    ForEach(recipe.images.indices, id: \.self) { i in
                        VStack {
                            preview(recipe.images[i], size: 78)
                            HStack {
                                Text("#\(i+1)")
                                Button("←") { recipe.images.swapAt(i, i-1) }.disabled(i == 0)
                                Button("Remove") { recipe.images.remove(at: i) }
                            }
                        }
                    }
                }
            }
            HStack {
                Stepper("Width \(recipe.width)", value: $recipe.width, in: 256...1024, step: 16)
                Stepper("Height \(recipe.height)", value: $recipe.height, in: 256...1024, step: 16)
            }
        }
    }

    private var stages: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Picker("Stage", selection: $selected) {
                    ForEach(recipe.stages.indices, id: \.self) { Text("\($0+1)").tag($0) }
                }
                Button("Move earlier") {
                    recipe.stages.swapAt(selected, selected - 1)
                    selected -= 1
                }.disabled(selected == 0)
                Button("Add stage") {
                    recipe.stages.append(EditStage())
                    selected = recipe.stages.count - 1
                }.disabled(recipe.stages.count >= 64)
                Button("Remove") {
                    let old = selected
                    selected = 0
                    recipe.stages.remove(at: old)
                }.disabled(recipe.stages.count == 1)
            }
            Text(selected == 0 ? "Describe each reference by number." : "This stage edits the previous result.")
            StageEditor(stage: $recipe.stages[selected], adapters: catalog?.adapters ?? [],
                        checkpoint: checkpoint, stacks: catalog?.tested_stacks ?? []).id(selected)
        }
    }
}

private struct AdapterSettings: View {
    @State var row: AdapterCatalog.Adapter
    let update: (AdapterCatalog.Adapter) -> Void
    var body: some View {
        TextField("Name", text: $row.name)
        TextField("Category", text: $row.category)
        if let suggestion = row.suggested_category, row.displayCategory != row.category {
            Button("Use " + suggestion) { row.category = suggestion }
        }
        TextField("Trigger words", text: $row.trigger)
        Picker("Family", selection: $row.family) {
            Text("Unconfirmed").tag("")
            ForEach(["klein-4b", "klein-9b", "klein-base-9b", "sd15", "sdxl", "juggernaut-15", "juggernaut-xl", "pony", "illustrious"], id: \.self) { Text($0).tag($0) }
        }
        Toggle("Adapter supports negative strength", isOn: $row.negative)
        Stepper("Default \(row.strength, specifier: "%.2f")", value: $row.strength, in: (row.negative ? -2 : 0)...2, step: 0.05)
        Button("Apply changes to preview") { update(row) }
    }
}

private struct StageEditor: View {
    @Binding var stage: EditStage
    let adapters: [AdapterCatalog.Adapter]
    let checkpoint: AdapterCatalog.Checkpoint?
    let stacks: [AdapterCatalog.Stack]
    var body: some View {
        TextField("Edit prompt", text: $stage.prompt, axis: .vertical).lineLimit(2...6)
        HStack {
            Stepper("Steps \(stage.steps)", value: $stage.steps, in: 1...100)
            Text("Guidance")
            TextField("Guidance", value: $stage.guidance, format: .number).frame(width: 55)
            Text("Seed")
            TextField("Seed", value: $stage.seed, format: .number).frame(width: 100)
        }
        GroupBox("Final prompt") {
            VStack(alignment: .leading, spacing: 5) {
                Text(verbatim: stage.rendered(adapters)).textSelection(.enabled)
                let cues = stage.prefix(adapters)
                if cues.enumerated().contains(where: { i, cue in
                    (Array(cues.prefix(i)) + [stage.prompt]).contains { $0.localizedCaseInsensitiveContains(cue) }
                }) {
                    Label("Repeated trigger in this stage", systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange)
                }
                if let checkpoint {
                    let active = stage.layers.filter(\.active)
                    let key = active.map { AdapterCatalog.Stack.Layer(id: $0.id, strength: $0.strength) }
                    let verified = stacks.contains { $0.matches(checkpoint.name, key) }
                    Text(checkpoint.name).font(.caption)
                    if active.count > 1 {
                        Text(verified ? "Tested locally · execution only" : "Untested combination")
                            .font(.caption.bold())
                        ForEach(Array(active.enumerated()), id: \.element.id) { position, layer in
                            let name = adapters.first { $0.id == layer.id }?.name ?? "Missing"
                            Text("\(position + 1). \(name) × \(layer.strength.formatted())").font(.caption)
                        }
                    }
                }
            }.frame(maxWidth: .infinity, alignment: .leading)
        }
        Text("Blend layers").font(.headline)
        ForEach($stage.layers) { $layer in
            let row = adapters.first { $0.id == layer.id }
            VStack(alignment: .leading) {
                Toggle(row?.name ?? "Missing adapter", isOn: $layer.enabled)
                HStack {
                    Slider(value: $layer.strength, in: (row?.negative == true ? -2 : 0)...2, step: 0.01)
                    TextField("Strength", value: $layer.strength, format: .number).frame(width: 62)
                    Button("Reset") { layer.strength = row?.strength ?? 1 }
                }
                HStack {
                    if let phrase = layer.phrase {
                        Text(verbatim: phrase).lineLimit(2)
                        Button("Clear phrase") { layer.phrase = nil }
                    } else {
                        Toggle("Use trigger", isOn: $layer.trigger).disabled(row?.trigger.isEmpty != false)
                    }
                    Spacer()
                    let id = layer.id
                    Button("Move up") {
                        if let i = stage.layers.firstIndex(where: { $0.id == id }), i > 0 {
                            stage.layers.swapAt(i, i-1)
                        }
                    }
                    Button("Remove") { stage.layers.removeAll { $0.id == id } }
                }
                if let row {
                    if !row.supports(checkpoint) {
                        Label("Check layer compatibility", systemImage: "exclamationmark.triangle")
                            .foregroundStyle(.orange)
                    }
                    DisclosureGroup("Prompts and stacking") {
                        PhrasePanel(stage: $stage, row: row, adapters: adapters,
                                    checkpoint: checkpoint, stacks: stacks)
                    }
                }
            }.padding(8).background(.quaternary, in: RoundedRectangle(cornerRadius: 8))
        }
    }
}

private struct PhrasePanel: View {
    @Binding var stage: EditStage
    let row: AdapterCatalog.Adapter
    let adapters: [AdapterCatalog.Adapter]
    let checkpoint: AdapterCatalog.Checkpoint?
    let stacks: [AdapterCatalog.Stack]
    @State private var choice: String?
    @State private var slots: [String: String] = [:]

    private var index: Int? { stage.layers.firstIndex { $0.id == row.id } }
    private var phrase: String { choice ?? row.phraseChoices.first ?? "" }
    private var placeholders: [String] {
        var result: [String] = []
        for match in phrase.matches(of: #/<[^<>]+>|\[[^\[\]]+\]/#) {
            let key = String(phrase[match.range])
            if !result.contains(key) { result.append(key) }
        }
        return result
    }
    private var filled: String {
        placeholders.reduce(phrase) { text, key in
            text.replacingOccurrences(of: key, with: slots[key, default: ""].trimmingCharacters(in: .whitespacesAndNewlines))
        }
    }
    private var complete: Bool {
        placeholders.allSatisfy { !slots[$0, default: ""].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    }
    private var proposal: EditStage {
        var draft = stage
        if let index {
            draft.layers[index].trigger = false
            draft.layers[index].phrase = filled
        } else {
            draft.layers.append(Layer(id: row.id, strength: row.strength, phrase: filled))
        }
        return draft
    }
    private var duplicate: Bool {
        guard !filled.isEmpty else { return false }
        var other = stage
        other.layers.removeAll { $0.id == row.id }
        return other.rendered(adapters).localizedCaseInsensitiveContains(filled)
    }
    private func copy(_ value: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(value, forType: .string)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            let info = row.guidance
            Text("Trigger · " + (row.trigger.isEmpty ? (info?.status.capitalized ?? "Unknown") : "Saved"))
                .font(.subheadline.bold())
            if let info {
                if !row.trigger.isEmpty {
                    Text("Saved phrase takes priority · source " + info.status)
                }
                if !info.conflict.isEmpty { Text(info.conflict).foregroundStyle(.orange) }
                Text(verbatim: [info.evidence, info.source].filter { !$0.isEmpty }.joined(separator: " · "))
                    .foregroundStyle(.secondary).textSelection(.enabled)
            }
            if row.phraseChoices.isEmpty && info?.status != "unnecessary" {
                Text("No verified phrase. Enter one in Trigger words if known.").foregroundStyle(.secondary)
            }
            if !row.phraseChoices.isEmpty {
                Menu("Choose phrase") {
                    ForEach(row.phraseChoices, id: \.self) { word in
                        Button(word) { choice = word; slots = [:] }
                    }
                }
                Text(verbatim: phrase).textSelection(.enabled)
                ForEach(placeholders, id: \.self) { key in
                    TextField("Fill " + key, text: Binding(get: { slots[key] ?? "" }, set: { slots[key] = $0 }))
                }
                let ready = complete
                    && !filled.lowercased().contains("<lora:") && row.phraseChoices.contains(phrase)
                if duplicate { Text("Already present in this prompt").foregroundStyle(.orange) }
                if ready && row.supports(checkpoint) {
                    Text("Preview").bold()
                    Text(verbatim: proposal.rendered(adapters)).textSelection(.enabled)
                }
                HStack {
                    Button("Copy phrase") { copy(filled) }.disabled(!ready)
                    Button(index == nil ? "Add with phrase" : "Apply phrase") { stage = proposal }
                        .disabled(!ready || duplicate || !row.supports(checkpoint) ||
                                  index.map { !stage.layers[$0].active } == true)
                }
            }
            if let example = info?.example, !example.isEmpty {
                Text("Example · untested").bold()
                Text(verbatim: example).textSelection(.enabled)
                let joined = stage.rendered(adapters)
                let repeats = stage.prefix(adapters).contains { example.localizedCaseInsensitiveContains($0) }
                if repeats { Text("Example repeats an active trigger").foregroundStyle(.orange) }
                DisclosureGroup("Preview appended prompt") {
                    Text(verbatim: joined + (stage.prompt.isEmpty ? "" : " ") + example).textSelection(.enabled)
                }
                HStack {
                    Button("Copy example") { copy(example) }
                    Button("Append example") {
                        stage.prompt += (stage.prompt.isEmpty ? "" : " ") + example
                    }.disabled(stage.prompt.contains(example) || repeats)
                }
            }
            if row.supports(checkpoint), let checkpoint, stage.layers.allSatisfy({ layer in
                !layer.active || adapters.first(where: { $0.id == layer.id })?.supports(checkpoint) == true
            }) {
                let matches = stacks.filter { stack in
                    stack.checkpoint == checkpoint.name && stack.layers.contains { $0.id == row.id }
                }
                ForEach(Array(matches.prefix(3).enumerated()), id: \.offset) { _, stack in
                    Text("Tested locally · " + stack.checkpoint).bold()
                    ForEach(Array(stack.layers.enumerated()), id: \.offset) { i, layer in
                        let name = adapters.first { $0.id == layer.id }?.name ?? "Missing"
                        Text("\(i + 1). \(name) × \(layer.strength.formatted())")
                    }
                }
                if matches.isEmpty, let partner = adapters.first(where: {
                    $0.id != row.id && $0.guidance?.family == row.family &&
                    $0.supports(checkpoint) && $0.displayCategory != row.displayCategory &&
                    ["Lighting", "Illustration & painting", "Pixel art"].contains($0.displayCategory.replacingOccurrences(of: " (suggested)", with: ""))
                }), info?.family == row.family {
                    Text("Experimental pairing · " + checkpoint.name).bold()
                    Text("1. \(row.name) × \(row.strength.formatted())\n2. \(partner.name) × 0.2")
                    Text("Compare with the first layer alone at the same seed.").foregroundStyle(.secondary)
                }
            }
        }
        .font(.caption)
        .buttonStyle(.borderless)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
