import Foundation
import Testing
@testable import BeyondMeKit

/// A stand-in server: answers requests inside the process, records what was sent.
final class StubProtocol: URLProtocol, @unchecked Sendable {
    struct Reply: Sendable {
        var status = 200
        var body: Data
        var headers: [String: String] = [:]
    }

    nonisolated(unsafe) static var replies: [String: Reply] = [:]
    nonisolated(unsafe) static var seen: [URLRequest] = []
    static let lock = NSLock()

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let reply: Reply? = Self.lock.withLock {
            Self.seen.append(request)
            return Self.replies[request.url?.path() ?? ""]
        }
        let answer = reply ?? Reply(status: 404, body: Data(#"{"detail": "no such page"}"#.utf8))
        let response = HTTPURLResponse(url: request.url!, statusCode: answer.status, httpVersion: "HTTP/1.1",
                                       headerFields: answer.headers)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: answer.body)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

@Suite(.serialized) struct APIClientTests {
    let client: APIClient

    init() throws {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubProtocol.self]
        client = try APIClient(baseURL: URL(string: "http://127.0.0.1:8765")!, token: "tok-123",
                               session: URLSession(configuration: configuration))
        StubProtocol.lock.withLock {
            StubProtocol.replies = [:]
            StubProtocol.seen = []
        }
    }

    func reply(_ path: String, _ reply: StubProtocol.Reply) {
        StubProtocol.lock.withLock { StubProtocol.replies[path] = reply }
    }

    var lastRequest: URLRequest? { StubProtocol.lock.withLock { StubProtocol.seen.last } }

    @Test func statusSendsTokenAsBearer() async throws {
        reply("/api/status", .init(body: Data((#"{"version": "0.1.0", "model": "gemma4", "documents": 8, "#
                                                + #""memories": 2, "conversations": 5}"#).utf8)))
        let status = try await client.status()
        #expect(status == ServerStatus(version: "0.1.0", model: "gemma4", documents: 8, memories: 2, conversations: 5))
        #expect(lastRequest?.value(forHTTPHeaderField: "Authorization") == "Bearer tok-123")
        #expect(lastRequest?.url?.host() == "127.0.0.1")
    }

    @Test func wrongTokenIsReported() async {
        reply("/api/status", .init(status: 401, body: Data(#"{"detail": "not paired"}"#.utf8)))
        await #expect(throws: APIError.unauthorized) { try await client.status() }
    }

    @Test func serverErrorsCarryTheMessage() async {
        reply("/api/status", .init(status: 503, body: Data(#"{"detail": "Ollama is not running"}"#.utf8)))
        await #expect(throws: APIError.server(status: 503, message: "Ollama is not running")) {
            try await client.status()
        }
    }

    @Test func streamsAnAnswer() async throws {
        let stream = """
        data: {"type": "start", "conversation_id": 9, "model": "gemma4"}

        data: {"type": "tool", "name": "spending", "summary": "spending: 3 receipts, 11.40 EUR"}

        data: {"type": "token", "text": "Im November "}

        data: {"type": "token", "text": "11,40 EUR [#3]."}

        data: {"type": "done", "documents": [{"id": 3, "title": "Bäckerei"}], "chats": [], "unsaved_claim": false, "retrieval_error": null}


        """
        reply("/api/chat", .init(body: Data(stream.utf8), headers: ["Content-Type": "text/event-stream"]))
        var events: [ChatEvent] = []
        for try await event in client.chat(ChatRequest(message: "Wie viel?", conversationID: 9)) {
            events.append(event)
        }
        #expect(events == [
            .start(conversationID: 9, model: "gemma4"),
            .tool(name: "spending", summary: "spending: 3 receipts, 11.40 EUR"),
            .token("Im November "), .token("11,40 EUR [#3]."),
            .done(documents: [DocumentRef(id: 3, title: "Bäckerei")], chats: [], unsavedClaim: false,
                  retrievalError: nil),
        ])
        let sent = try #require(lastRequest)
        #expect(sent.httpMethod == "POST")
        #expect(sent.value(forHTTPHeaderField: "Authorization") == "Bearer tok-123")
    }

    @Test func chatWithWrongTokenThrows() async {
        reply("/api/chat", .init(status: 401, body: Data(#"{"detail": "not paired"}"#.utf8)))
        await #expect(throws: APIError.unauthorized) {
            for try await _ in client.chat(ChatRequest(message: "Hi")) {}
        }
    }

    @Test func uploadsFiles() async throws {
        reply("/api/documents", .init(body: Data((#"[{"name": "r.txt", "status": "added", "message": null, "#
                                                   + #""document": {"id": 12, "title": "Bäckerei", "type": "receipt"}}]"#).utf8)))
        let file = FileManager.default.temporaryDirectory.appending(path: "r.txt")
        try "Brot 3,20".write(to: file, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: file) }
        let results = try await client.upload([file])
        #expect(results.first?.document?.id == 12)
        #expect(results.first?.status == "added")
        let sent = try #require(lastRequest)
        #expect(sent.value(forHTTPHeaderField: "Content-Type")?.hasPrefix("multipart/form-data; boundary=") == true)
    }

    @Test func transcribesARecording() async throws {
        reply("/api/transcribe", .init(body: Data(#"{"text": "Wann läuft mein Ausweis ab?", "language": "de"}"#.utf8)))
        let file = FileManager.default.temporaryDirectory.appending(path: "rec-\(UUID().uuidString).wav")
        try Data("RIFF".utf8).write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        let transcript = try await client.transcribe(file)
        #expect(transcript == Transcript(text: "Wann läuft mein Ausweis ab?", language: "de"))
        #expect(lastRequest?.value(forHTTPHeaderField: "Authorization") == "Bearer tok-123")
    }

    @Test func statusWithAndWithoutVoice() async throws {
        reply("/api/status", .init(body: Data(#"{"version": "0.1.0", "model": "m", "documents": 1, "memories": 0, "conversations": 0, "voice": true}"#.utf8)))
        #expect(try await client.status().voice == true)
        reply("/api/status", .init(body: Data(#"{"version": "0.1.0", "model": "m", "documents": 1, "memories": 0, "conversations": 0}"#.utf8)))
        #expect(try await client.status().voice == nil)
    }

    @Test func webLinkKeepsTokenInFragment() {
        let link = client.webAppLink()
        #expect(link.absoluteString == "http://127.0.0.1:8765/#token=tok-123")
        #expect(link.query() == nil)
        #expect(client.webAppLink(tab: "models").absoluteString == "http://127.0.0.1:8765/#token=tok-123&tab=models")
    }
}
