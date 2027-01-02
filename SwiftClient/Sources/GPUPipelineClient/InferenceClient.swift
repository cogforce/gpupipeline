import Foundation
import Darwin

public indirect enum PipelineJSONValue: Decodable, Sendable {
    case object([String: PipelineJSONValue])
    case array([PipelineJSONValue])
    case string(String)
    case integer(Int)
    case number(Double)
    case boolean(Bool)
    case null

    public var stringValue: String? {
        if case .string(let value) = self { return value }
        return nil
    }

    public var objectValue: [String: PipelineJSONValue]? {
        if case .object(let value) = self { return value }
        return nil
    }

    public init(from decoder: Decoder) throws {
        let value = try decoder.singleValueContainer()
        if value.decodeNil() { self = .null }
        else if let decoded = try? value.decode(Bool.self) { self = .boolean(decoded) }
        else if let decoded = try? value.decode(Int.self) { self = .integer(decoded) }
        else if let decoded = try? value.decode(Double.self) { self = .number(decoded) }
        else if let decoded = try? value.decode(String.self) { self = .string(decoded) }
        else if let decoded = try? value.decode([PipelineJSONValue].self) { self = .array(decoded) }
        else { self = .object(try value.decode([String: PipelineJSONValue].self)) }
    }
}

public struct ChainStepProgress: Decodable, Sendable {
    public let name: String
    public let model: String
    public let status: String
    public let result: InferenceResult?
}

public struct JobProgress: Decodable, Sendable {
    public let request_id: String
    public let status: String
    public let model: String?
    public let result: InferenceResult?
    public let steps: [ChainStepProgress]?
    public var chainSteps: [ChainStepProgress]? { result?.steps ?? steps }
}

public struct InferenceResult: Decodable, Sendable {
    public let request_id: String
    public let status: String
    public let output: String?
    public let outputPayload: PipelineJSONValue?
    public let error: String?
    public let error_code: String?
    public let retryable: Bool?
    public let steps: [ChainStepProgress]?
    public let model: String?
    public let input_tokens: Int?
    public let output_tokens: Int?
    public let total_tokens: Int?
    public let token_count_source: String?
    public let queued_seconds: Double?
    public let model_load_seconds: Double?
    public let inference_seconds: Double?
    public let execution_seconds: Double?
    public let total_seconds: Double?

    private enum CodingKeys: String, CodingKey {
        case request_id, status, output, error, model, input_tokens, output_tokens
        case error_code, retryable, steps
        case total_tokens, token_count_source, queued_seconds, model_load_seconds
        case inference_seconds, execution_seconds, total_seconds
    }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        request_id = try values.decode(String.self, forKey: .request_id)
        status = try values.decode(String.self, forKey: .status)
        outputPayload = try? values.decode(PipelineJSONValue.self, forKey: .output)
        output = outputPayload?.stringValue
        steps = try values.decodeIfPresent([ChainStepProgress].self, forKey: .steps)
        retryable = try values.decodeIfPresent(Bool.self, forKey: .retryable)
        error_code = try values.decodeIfPresent(String.self, forKey: .error_code)
        error = try values.decodeIfPresent(String.self, forKey: .error)
        model = try values.decodeIfPresent(String.self, forKey: .model)
        input_tokens = try values.decodeIfPresent(Int.self, forKey: .input_tokens)
        output_tokens = try values.decodeIfPresent(Int.self, forKey: .output_tokens)
        total_tokens = try values.decodeIfPresent(Int.self, forKey: .total_tokens)
        token_count_source = try values.decodeIfPresent(String.self, forKey: .token_count_source)
        queued_seconds = try values.decodeIfPresent(Double.self, forKey: .queued_seconds)
        model_load_seconds = try values.decodeIfPresent(Double.self, forKey: .model_load_seconds)
        inference_seconds = try values.decodeIfPresent(Double.self, forKey: .inference_seconds)
        execution_seconds = try values.decodeIfPresent(Double.self, forKey: .execution_seconds)
        total_seconds = try values.decodeIfPresent(Double.self, forKey: .total_seconds)
    }
}

public struct ModelInputConstraints: Decodable, Sendable {
    public let accepts_prompt: Bool
    public let requires_prompt: Bool
    public let accepts_reference_images: Bool
    public let accepts_inline_images: Bool
    public let min_images: Int
    public let max_images: Int?
    public let requires_mask: Bool?
    public let max_reference_bytes: Int?
}

/// Locally cached catalog still. The source identifies its origin, not an inference recipe.
public struct LoRASample: Decodable, Sendable {
    public let path, mime_type, source: String
    public let width, height: Int
}

public struct ModelInfo: Decodable, Sendable {
    public let lora_samples: [String: LoRASample]?
    public let checkpoint_role: String?
    public let generation_defaults: PipelineJSONValue?
    public let architecture, family, revision: String?
    public let name: String
    public let runtime: String
    public let path: String
    public let memory_bytes: Int
    public let context_size: Int
    public let task: String?
    public let modalities: [String]?
    public let input_constraints: ModelInputConstraints?
    public let result: PipelineJSONValue?
    public struct Verification: Decodable, Sendable {
        public let state: String
        public let reason, scope: String?
        public let checked_at: Double?
    }
    public let verification: Verification?
}

public enum PipelineClientError: Error, LocalizedError {
    case socket(String)
    case service(String)
    case invalidResponse(String)

    public var errorDescription: String? {
        switch self {
        case .socket(let detail): return "GPU Pipeline socket error: \(detail)"
        case .service(let detail): return "GPU Pipeline service error: \(detail)"
        case .invalidResponse(let detail): return "Invalid GPU Pipeline response: \(detail)"
        }
    }
}

public actor JobHandle {
    public nonisolated let requestID: String
    private var descriptor: Int32?
    private var buffered = Data()

    fileprivate init(requestID: String, descriptor: Int32, buffered: Data) {
        self.requestID = requestID
        self.descriptor = descriptor
        self.buffered = buffered
    }

    public func result() async throws -> InferenceResult {
        guard let fd = descriptor else {
            throw PipelineClientError.socket("completion stream is already closed")
        }
        descriptor = nil
        var data = buffered
        buffered = Data()
        return try await Task.detached {
            defer { Darwin.close(fd) }
            let completed = try InferenceClient.readObject(fd: fd, buffered: &data)
            if let error = completed["error"] as? String { throw PipelineClientError.service(error) }
            guard completed["event"] as? String == "completed", let result = completed["result"] else {
                throw PipelineClientError.invalidResponse(String(describing: completed))
            }
            let resultData = try JSONSerialization.data(withJSONObject: result)
            return try JSONDecoder().decode(InferenceResult.self, from: resultData)
        }.value
    }

    public func close() {
        if let descriptor {
            Darwin.close(descriptor)
            self.descriptor = nil
        }
    }
}

/// Swift client for the shared per-user GPU Pipeline Unix-socket service.
public struct InferenceClient: Sendable {
    public let socketPath: String
    public let clientName: String
    public let loopbackPort: UInt16?

    public init(
        socketPath: String? = nil,
        loopbackPort: UInt16? = nil,
        clientName: String
    ) {
        if let socketPath {
            self.socketPath = socketPath
        } else if let account = getpwuid(getuid()) {
            // WidgetKit runs extensions from a containerized HOME. The passwd
            // record retains the user's real home, where the service socket lives.
            let home = String(cString: account.pointee.pw_dir)
            self.socketPath = home + "/Library/Application Support/GPU Pipeline/pipeline.sock"
        } else {
            self.socketPath = NSHomeDirectory() + "/Library/Application Support/GPU Pipeline/pipeline.sock"
        }
        self.loopbackPort = loopbackPort
        self.clientName = clientName
    }

    /// Submit and wait for a completion event. The service retains the job if
    /// the client disconnects, so the request ID can be used with `get` later.
    public func infer(
        model: String,
        context: Any,
        priority: Int = 0,
        requestID: String = UUID().uuidString
    ) async throws -> InferenceResult {
        let handle = try await submit(model: model, context: context, priority: priority, requestID: requestID)
        return try await handle.result()
    }

    public func submit(
        model: String,
        context: Any,
        priority: Int = 0,
        requestID: String = UUID().uuidString
    ) async throws -> JobHandle {
        try await start(["op": "submit", "model": model, "context": context],
                        priority: priority, requestID: requestID)
    }

    public func submitChain(steps: [[String: Any]], priority: Int = 0,
                            requestID: String = UUID().uuidString) async throws -> JobHandle {
        try await start(["op": "submit_chain", "version": 1, "steps": steps],
                        priority: priority, requestID: requestID)
    }

    private func start(_ fields: [String: Any], priority: Int, requestID: String) async throws -> JobHandle {
        let path = socketPath
        let name = clientName
        return try await Task.detached {
            let fd = try Self.connect(path: path)
            var keepConnection = false
            defer { if !keepConnection { close(fd) } }
            var message = fields
            message["priority"] = priority
            message["client"] = name
            message["request_id"] = requestID
            try Self.send(message, fd: fd)
            var buffered = Data()
            let accepted = try Self.readObject(fd: fd, buffered: &buffered)
            if let error = accepted["error"] as? String { throw PipelineClientError.service(error) }
            guard accepted["event"] as? String == "accepted" else {
                throw PipelineClientError.invalidResponse(String(describing: accepted))
            }
            keepConnection = true
            return JobHandle(requestID: requestID, descriptor: fd, buffered: buffered)
        }.value
    }

    public func get(requestID: String, wait: Bool = false) async throws -> InferenceResult? {
        try await query(wait ? "wait" : "get", requestID: requestID).result
    }

    public func progress(requestID: String) async throws -> JobProgress {
        try await query("get", requestID: requestID)
    }

    public func cancel(requestID: String) async throws -> InferenceResult {
        guard let result = try await query("cancel", requestID: requestID).result else {
            throw PipelineClientError.invalidResponse("Missing cancellation result")
        }
        return result
    }

    private func query(_ op: String, requestID: String) async throws -> JobProgress {
        let path = socketPath
        return try await Task.detached {
            let response = try Self.call(["op": op, "request_id": requestID], path: path)
            let data = try JSONSerialization.data(withJSONObject: response)
            return try JSONDecoder().decode(JobProgress.self, from: data)
        }.value
    }

    public func loras(roots: [String] = [], changes: [[String: Any]]? = nil,
                      revision: String? = nil) async throws -> AdapterCatalog {
        let path = socketPath
        return try await Task.detached {
            var message: [String: Any] = ["op": "loras", "roots": roots]
            if let changes { message["changes"] = changes }
            if let revision { message["revision"] = revision }
            let response = try Self.call(message, path: path)
            return try JSONDecoder().decode(AdapterCatalog.self,
                from: JSONSerialization.data(withJSONObject: response))
        }.value
    }

    public func models() async throws -> [ModelInfo] {
        let path = socketPath
        return try await Task.detached {
            let object = try Self.call(["op": "models"], path: path)
            if let error = object["error"] as? String { throw PipelineClientError.service(error) }
            guard let values = object["models"] else {
                throw PipelineClientError.invalidResponse(String(describing: object))
            }
            let data = try JSONSerialization.data(withJSONObject: values)
            return try JSONDecoder().decode([ModelInfo].self, from: data)
        }.value
    }

    public func status() async throws -> [String: Any] {
        let path = socketPath
        let port = loopbackPort
        return try await Task.detached { try Self.call(["op": "status"], path: path, loopbackPort: port) }.value
    }

    private static func call(_ object: [String: Any], path: String, loopbackPort: UInt16? = nil) throws -> [String: Any] {
        let fd: Int32
        if let loopbackPort {
            fd = try connect(port: loopbackPort)
        } else {
            fd = try connect(path: path)
        }
        defer { Darwin.close(fd) }
        try send(object, fd: fd)
        var buffered = Data()
        let response = try readObject(fd: fd, buffered: &buffered)
        if let error = response["error"] as? String { throw PipelineClientError.service(error) }
        return response
    }

    private static func connect(port: UInt16) throws -> Int32 {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw PipelineClientError.socket(String(cString: strerror(errno))) }
        var noSignal: Int32 = 1
        _ = withUnsafePointer(to: &noSignal) {
            setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, $0, socklen_t(MemoryLayout<Int32>.size))
        }
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = port.bigEndian
        _ = "127.0.0.1".withCString { inet_pton(AF_INET, $0, &address.sin_addr) }
        let result = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard result == 0 else {
            let detail = String(cString: strerror(errno))
            close(fd)
            throw PipelineClientError.socket(detail)
        }
        return fd
    }

    private static func connect(path: String) throws -> Int32 {
        guard path.utf8.count < MemoryLayout.size(ofValue: sockaddr_un().sun_path) - 1 else {
            throw PipelineClientError.socket("socket path is too long")
        }
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw PipelineClientError.socket(String(cString: strerror(errno))) }
        var noSignal: Int32 = 1
        _ = withUnsafePointer(to: &noSignal) {
            setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, $0, socklen_t(MemoryLayout<Int32>.size))
        }
        var address = sockaddr_un()
        address.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = path.utf8CString.map { UInt8(bitPattern: $0) }
        withUnsafeMutableBytes(of: &address.sun_path) { destination in
            _ = destination.initializeMemory(as: UInt8.self, from: bytes)
        }
        let result = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard result == 0 else {
            let detail = String(cString: strerror(errno))
            close(fd)
            throw PipelineClientError.socket(detail)
        }
        return fd
    }

    private static func send(_ object: [String: Any], fd: Int32) throws {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.fragmentsAllowed]) + Data([10])
        try data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var sent = 0
            while sent < raw.count {
                let count = Darwin.write(fd, base.advanced(by: sent), raw.count - sent)
                if count < 0 && errno == EINTR { continue }
                guard count > 0 else { throw PipelineClientError.socket(String(cString: strerror(errno))) }
                sent += count
            }
        }
    }

    fileprivate static func readObject(fd: Int32, buffered data: inout Data) throws -> [String: Any] {
        var buffer = [UInt8](repeating: 0, count: 8192)
        while data.count < 16 * 1024 * 1024 {
            if let newline = data.firstIndex(of: 10) {
                let line = data[..<newline]
                data.removeSubrange(...newline)
                let object = try JSONSerialization.jsonObject(with: Data(line))
                guard let result = object as? [String: Any] else {
                    throw PipelineClientError.invalidResponse(String(describing: object))
                }
                return result
            }
            let count = Darwin.read(fd, &buffer, buffer.count)
            if count < 0 && errno == EINTR { continue }
            guard count > 0 else { throw PipelineClientError.socket("service closed before replying") }
            data.append(contentsOf: buffer.prefix(count))
        }
        throw PipelineClientError.invalidResponse("response exceeded 16 MiB")
    }
}

/// Model estimates are scheduler reservations, not measured system RAM.
public struct ModelMemoryReading: Sendable {
    public let used: Int?
    public let budget: Int?

    public init(status: [String: Any], modelBytes: (String) -> Int? = { _ in nil }) {
        budget = (status["memory_budget_bytes"] as? Int).flatMap { $0 >= 0 ? $0 : nil }
        if status["estimated_model_bytes"] != nil {
            used = PipelineMetrics(status: status).estimatedModelBytes
            return
        }
        // Older services only reported model names. Never display a partial sum.
        guard let residents = status["resident_models"] as? [String] else {
            used = nil
            return
        }
        var names = Set(residents)
        if let loading = status["loading_model"] as? String { names.insert(loading) }
        var total = 0
        for name in names {
            guard let bytes = modelBytes(name), bytes >= 0, bytes <= Int.max - total else {
                used = nil
                return
            }
            total += bytes
        }
        used = total
    }

    public var fraction: Double? {
        guard let used, let budget, budget > 0 else { return nil }
        return Double(used) / Double(budget)
    }

    public var fill: Double? { fraction.map { min(1, $0) } }
    public var percentage: String? { fraction.map { String(format: "%.0f%%", 100 * $0) } }
}

/// Optional service readings. A missing utilization reading is distinct from an idle GPU.
public struct PipelineMetrics: Sendable {
    public enum Pressure: String, Sendable {
        case normal, warning, critical, unknown
    }

    public let gpuUtilizationPercent: Double?
    public let memoryPressure: Pressure
    public let estimatedModelBytes: Int?
    public let sampledAt: Date?
    public let loadsPaused: Bool
    public let pauseReason: String?

    public init(status: [String: Any]) {
        gpuUtilizationPercent = (status["gpu_utilization_percent"] as? Double)
            .flatMap { (0...100).contains($0) ? $0 : nil }
        memoryPressure = Pressure(rawValue: status["memory_pressure"] as? String ?? "") ?? .unknown
        estimatedModelBytes = (status["estimated_model_bytes"] as? Int).flatMap { $0 >= 0 ? $0 : nil }
        sampledAt = (status["metrics_timestamp"] as? Double).flatMap {
            $0.isFinite && $0 > 0 ? Date(timeIntervalSince1970: $0) : nil
        }
        loadsPaused = status["loads_paused"] as? Bool ?? false
        pauseReason = status["pause_reason"] as? String
    }

    /// WidgetKit may miss the requested one-minute refresh. Mark readings stale after two.
    public var staleAt: Date? { sampledAt?.addingTimeInterval(120) }
}

public enum LoRAPrompt {
    public static func fill(_ template: String, slots: [String: String]) -> String? {
        var output = ""
        var start = template.startIndex
        for match in template.matches(of: #/<[^<>]+>|\[[^\[\]]+\]/#) {
            let key = String(template[match.range])
            guard let value = slots[key]?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !value.isEmpty, value.utf8.count <= 4096 else { return nil }
            output += template[start..<match.range.lowerBound] + value
            guard output.utf8.count <= 4096 else { return nil }
            start = match.range.upperBound
        }
        output += template[start...]
        return output.utf8.count <= 4096 ? output : nil
    }

    public static func contains(_ text: String, phrase: String) -> Bool {
        guard !phrase.isEmpty else { return false }
        let literal = NSRegularExpression.escapedPattern(for: phrase)
        return text.range(of: #"(?<!\w)"# + literal + #"(?!\w)"#,
                          options: [.regularExpression, .caseInsensitive]) != nil
    }
}

public struct AdapterCatalog: Decodable, Sendable {
    public struct Guidance: Decodable, Sendable {
        public let phrases: [String]
        public let status, source, evidence, example, family, conflict: String
    }

    public struct Stack: Decodable, Sendable {
        public struct Layer: Decodable, Sendable, Equatable {
            public let id: String
            public let strength: Double
            public init(id: String, strength: Double) {
                self.id = id
                self.strength = strength
            }
        }
        public let checkpoint: String
        public let layers: [Layer]
        public func matches(_ name: String, _ active: [Layer]) -> Bool {
            checkpoint == name && layers == active
        }
    }
    public let tested_stacks: [Stack]?

    public struct Checkpoint: Decodable, Sendable {
        public let name, family: String
        public let default_id: String?
        public let default_strength: Double?
    }
    public struct Adapter: Decodable, Identifiable, Sendable {
        public let id, path, hint: String
        public struct Preview: Decodable, Sendable {
            public let path, mime_type: String
            public let width, height, reference_count, seed: Int
            public let strength: Double
        }
        public let preview: Preview?
        public let sample: LoRASample?
        public let suggested_category: String?
        public let compatible_models: [String]?
        public let guidance: Guidance?

        public func supports(_ checkpoint: Checkpoint?) -> Bool {
            guard let checkpoint, !missing, !family.isEmpty, family == checkpoint.family,
                  guidance?.conflict.isEmpty != false else { return false }
            return compatible_models?.contains(checkpoint.name) ?? true
        }

        public var phraseChoices: [String] {
            let imported = guidance?.phrases ?? []
            return trigger.isEmpty ? imported : [trigger] + imported.filter { $0 != trigger }
        }
        public let inputs, result: PipelineJSONValue?
        public var displayCategory: String {
            if let suggestion = suggested_category,
               category.isEmpty || category.lowercased() == "uncategorized" {
                return suggestion + " (suggested)"
            }
            return category
        }
        public let missing: Bool
        public var name, family, category, trigger: String
        public var negative: Bool
        public var strength: Double
        public var changes: [String: Any] {
            ["id": id, "name": name, "family": family, "category": category,
             "trigger": trigger, "strength": strength, "negative": negative]
        }
    }
    public let models: [Checkpoint]
    public var adapters: [Adapter]
    public let revision: String
    public let warnings: [String]
}
