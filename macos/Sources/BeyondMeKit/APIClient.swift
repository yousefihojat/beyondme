import Foundation

public enum APIError: Error, Equatable, CustomStringConvertible {
    case offline(String)
    case unauthorized
    case server(status: Int, message: String)
    case badResponse

    public var description: String {
        switch self {
        case .offline(let detail): return "The BeyondMe server is not reachable (\(detail))."
        case .unauthorized: return "The server refused the pairing token. Restart the app after 'beyondme serve --new-token'."
        case .server(let status, let message): return "Server error \(status): \(message)"
        case .badResponse: return "The server sent an answer this app does not understand."
        }
    }
}

public struct ChatRequest: Encodable, Sendable {
    public var message: String
    public var conversationID: Int?
    public var think = false
    public var superMode = false
    public var documents = true

    public init(message: String, conversationID: Int? = nil, think: Bool = false, superMode: Bool = false,
                documents: Bool = true) {
        self.message = message
        self.conversationID = conversationID
        self.think = think
        self.superMode = superMode
        self.documents = documents
    }

    enum CodingKeys: String, CodingKey {
        case message, think, documents
        case conversationID = "conversation_id"
        case superMode = "super"
    }
}

/// Talks to the local BeyondMe server with the pairing token as a Bearer header.
public struct APIClient: Sendable {
    public let baseURL: URL
    private let token: String
    private let session: URLSession

    /// Fails for any address that is not this computer (see `LocalServer.validate`).
    public init(baseURL: URL, token: String, session: URLSession = .shared) throws(LocalServer.Problem) {
        self.baseURL = try LocalServer.validate(baseURL.absoluteString)
        self.token = token
        self.session = session
    }

    func request(_ path: String, method: String = "GET", query: [URLQueryItem] = []) -> URLRequest {
        var components = URLComponents(url: baseURL.appending(path: path), resolvingAgainstBaseURL: false)!
        if !query.isEmpty { components.queryItems = query }
        var request = URLRequest(url: components.url!)
        request.httpMethod = method
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        request.timeoutInterval = 30
        return request
    }

    private func send(_ request: URLRequest) async throws -> Data {
        let data: Data, response: URLResponse
        do {
            (data, response) = try await session.data(for: request)
        } catch let error as URLError where error.code != .cancelled {
            throw APIError.offline(error.localizedDescription)
        }
        try Self.check(response, body: data)
        return data
    }

    static func check(_ response: URLResponse, body: Data?) throws {
        guard let http = response as? HTTPURLResponse else { throw APIError.badResponse }
        switch http.statusCode {
        case 200..<300: return
        case 401: throw APIError.unauthorized
        default:
            var message = HTTPURLResponse.localizedString(forStatusCode: http.statusCode)
            if let body, let json = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
               let detail = (json["detail"] ?? json["error"]) as? String {
                message = detail
            }
            throw APIError.server(status: http.statusCode, message: message)
        }
    }

    public func status() async throws -> ServerStatus {
        let data = try await send(request("api/status"))
        guard let status = try? JSONDecoder().decode(ServerStatus.self, from: data) else { throw APIError.badResponse }
        return status
    }

    /// Streams one answer. Cancelling the consuming task stops the request.
    public func chat(_ body: ChatRequest) -> AsyncThrowingStream<ChatEvent, Error> {
        var request = request("api/chat", method: "POST")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.httpBody = try? JSONEncoder().encode(body)
        request.timeoutInterval = 600  // a long answer with tools can take minutes on a laptop
        let session = self.session
        let prepared = request
        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let (bytes, response) = try await session.bytes(for: prepared)
                    if (response as? HTTPURLResponse)?.statusCode != 200 {
                        var body = Data()
                        for try await byte in bytes { body.append(byte) }
                        try Self.check(response, body: body)
                    }
                    for try await line in bytes.lines {
                        if let event = ChatEvent.parse(line: line) { continuation.yield(event) }
                    }
                    continuation.finish()
                } catch let error as URLError where error.code != .cancelled {
                    continuation.finish(throwing: APIError.offline(error.localizedDescription))
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Adds documents (photos, PDFs, text) to BeyondMe; each file is read by the local model.
    public func upload(_ files: [URL]) async throws -> [UploadResult] {
        let boundary = "BeyondMe-\(UUID().uuidString)"
        var request = request("api/documents", method: "POST")
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        request.httpBody = try Multipart.body(files: files, field: "files", boundary: boundary)
        request.timeoutInterval = 600  // reading a scanned page with the vision model takes a while
        let data = try await send(request)
        guard let results = try? JSONDecoder().decode([UploadResult].self, from: data) else {
            throw APIError.badResponse
        }
        return results
    }

    /// Turns a recording into text on the local server (whisper.cpp); the server deletes it right after.
    public func transcribe(_ audio: URL) async throws -> Transcript {
        let boundary = "BeyondMe-\(UUID().uuidString)"
        var request = request("api/transcribe", method: "POST")
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        request.httpBody = try Multipart.body(files: [audio], field: "audio", boundary: boundary)
        request.timeoutInterval = 200
        let data = try await send(request)
        guard let transcript = try? JSONDecoder().decode(Transcript.self, from: data) else { throw APIError.badResponse }
        return transcript
    }

    /// Downloads the stored original of a document into a private temporary folder.
    public func downloadDocument(id: Int, into folder: URL) async throws -> URL {
        let response: URLResponse, data: Data
        do {
            (data, response) = try await session.data(for: request("api/documents/\(id)/file"))
        } catch let error as URLError where error.code != .cancelled {
            throw APIError.offline(error.localizedDescription)
        }
        try Self.check(response, body: data)
        let name = Multipart.safeFileName(response.suggestedFilename ?? "document-\(id)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        let target = folder.appending(path: name)
        try data.write(to: target, options: [.atomic, .completeFileProtection])
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: target.path)
        return target
    }

    /// The link that opens the web app in a browser and pairs it (the token stays in the fragment).
    /// `tab` opens one part of the page, for example "models".
    public func webAppLink(tab: String? = nil) -> URL {
        var components = URLComponents(url: baseURL, resolvingAgainstBaseURL: false)!
        components.path = "/"
        components.fragment = "token=\(token)" + (tab.map { "&tab=\($0)" } ?? "")
        return components.url!
    }
}

enum Multipart {
    static func body(files: [URL], field: String, boundary: String) throws -> Data {
        var body = Data()
        for file in files {
            let name = safeFileName(file.lastPathComponent)
            body.append(Data("--\(boundary)\r\n".utf8))
            body.append(Data("Content-Disposition: form-data; name=\"\(field)\"; filename=\"\(name)\"\r\n".utf8))
            body.append(Data("Content-Type: application/octet-stream\r\n\r\n".utf8))
            body.append(try Data(contentsOf: file))
            body.append(Data("\r\n".utf8))
        }
        body.append(Data("--\(boundary)--\r\n".utf8))
        return body
    }

    /// A file name without path parts, quotes or line breaks.
    static func safeFileName(_ name: String) -> String {
        let last = (name as NSString).lastPathComponent
        let unsafe = Set("\"\\/\r\n".unicodeScalars)
        var scalars = String.UnicodeScalarView()
        for scalar in last.unicodeScalars { scalars.append(unsafe.contains(scalar) ? "_" : scalar) }
        let cleaned = String(scalars)
        return cleaned.isEmpty || cleaned == "." || cleaned == ".." ? "document" : cleaned
    }
}
