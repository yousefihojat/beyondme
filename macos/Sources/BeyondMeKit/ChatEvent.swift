import Foundation

public struct DocumentRef: Codable, Equatable, Sendable, Identifiable {
    public let id: Int
    public let title: String?

    public init(id: Int, title: String?) {
        self.id = id
        self.title = title
    }
}

public struct ChatRef: Codable, Equatable, Sendable {
    public let id: Int
    public let exists: Bool
}

/// One event of a streamed answer from POST /api/chat (server-sent events).
public enum ChatEvent: Equatable, Sendable {
    case start(conversationID: Int, model: String)
    case tool(name: String, summary: String)
    case thinking
    case token(String)
    case stats(tokens: Int?)
    case done(documents: [DocumentRef], chats: [ChatRef], unsavedClaim: Bool, retrievalError: String?)
    case error(String)

    private struct Raw: Decodable {
        let type: String
        let conversation_id: Int?
        let model: String?
        let name: String?
        let summary: String?
        let text: String?
        let tokens: Int?
        let documents: [DocumentRef]?
        let chats: [ChatRef]?
        let unsaved_claim: Bool?
        let retrieval_error: String?
        let message: String?
    }

    /// Parses one line of the event stream. Lines that are not `data:` lines, and
    /// event types this version does not know, give nil.
    public static func parse(line: String) -> ChatEvent? {
        guard line.hasPrefix("data:") else { return nil }
        let payload = line.dropFirst("data:".count).trimmingCharacters(in: .whitespaces)
        guard let raw = try? JSONDecoder().decode(Raw.self, from: Data(payload.utf8)) else { return nil }
        switch raw.type {
        case "start": return .start(conversationID: raw.conversation_id ?? 0, model: raw.model ?? "")
        case "tool": return .tool(name: raw.name ?? "tool", summary: raw.summary ?? "")
        case "thinking": return .thinking
        case "token": return .token(raw.text ?? "")
        case "stats": return .stats(tokens: raw.tokens)
        case "done":
            return .done(documents: raw.documents ?? [], chats: raw.chats ?? [],
                         unsavedClaim: raw.unsaved_claim ?? false, retrievalError: raw.retrieval_error)
        case "error": return .error(raw.message ?? "unknown error")
        default: return nil
        }
    }
}

/// What the server knows, from GET /api/status.
public struct ServerStatus: Codable, Equatable, Sendable {
    public let version: String
    public let model: String
    public let documents: Int
    public let memories: Int
    public let conversations: Int
    /// True when the server can turn speech into text (nil from servers before voice input).
    public var voice: Bool? = nil
}

/// Recognised speech, from POST /api/transcribe.
public struct Transcript: Codable, Equatable, Sendable {
    public let text: String
    public let language: String?
}

/// The result for one uploaded file, from POST /api/documents.
public struct UploadResult: Codable, Equatable, Sendable {
    public struct Document: Codable, Equatable, Sendable {
        public let id: Int
        public let title: String?
        public let type: String?
    }

    public let name: String
    public let status: String
    public let message: String?
    public let document: Document?
}
