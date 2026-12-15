import AppKit
import BeyondMeKit
import Foundation
import Observation

struct ChatMessage: Identifiable, Equatable {
    enum Role { case user, assistant, notice }

    let id = UUID()
    let role: Role
    var text: String
    var tools: [String] = []
    var sources: [DocumentRef] = []
    var note: String?
    var thinking = false
    var streaming = false
}

@MainActor
@Observable
final class ChatViewModel {
    var messages: [ChatMessage] = []
    var input = ""
    var useDocuments = true
    var superMode = false
    var think = false
    var connection: Connection = .checking
    var busy = false
    var showSettings = false
    var preferences = Preferences.load()
    /// Increased to move the keyboard focus into the question field.
    var focusRequest = 0
    var recording = false
    var transcribing = false

    @ObservationIgnored private var client: APIClient?
    @ObservationIgnored private var conversationID: Int?
    @ObservationIgnored private var answerTask: Task<Void, Never>?
    @ObservationIgnored let server = ServerController()
    @ObservationIgnored private let recorder = VoiceRecorder()

    var voiceAvailable: Bool {
        if case .connected(let status) = connection { return status.voice == true }
        return false
    }

    var statusLine: String {
        switch connection {
        case .checking: return "connecting..."
        case .starting: return "starting the server..."
        case .connected(let status): return "\(status.documents) documents · \(status.memories) memories"
        case .problem: return "not connected"
        }
    }

    func connect() async {
        connection = preferences.startServer && server.process == nil ? .starting : .checking
        let (state, client) = await server.connect(preferences)
        connection = state
        self.client = client
    }

    func refreshStatus() async {
        guard let client else { return await connect() }
        if let status = try? await client.status() {
            connection = .connected(status)
        } else {
            await connect()
        }
    }

    func send() {
        let question = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !question.isEmpty, !busy else { return }
        input = ""
        messages.append(ChatMessage(role: .user, text: question))
        let answer = ChatMessage(role: .assistant, text: "", streaming: true)
        messages.append(answer)
        busy = true
        answerTask = Task { await stream(question, into: answer.id) }
    }

    /// Changes one message, if it is still shown (a new chat removes the old ones).
    private func update(_ id: UUID, _ change: (inout ChatMessage) -> Void) {
        if let index = messages.firstIndex(where: { $0.id == id }) { change(&messages[index]) }
    }

    private func stream(_ question: String, into id: UUID) async {
        defer {
            update(id) { $0.streaming = false; $0.thinking = false }
            busy = false
            answerTask = nil
        }
        if client == nil { await connect() }
        guard let client else {
            update(id) { $0.note = problemText }
            return
        }
        let request = ChatRequest(message: question, conversationID: conversationID, think: think,
                                  superMode: superMode, documents: useDocuments)
        do {
            for try await event in client.chat(request) { apply(event, to: id) }
            if Task.isCancelled { update(id) { $0.note = "stopped" } }
        } catch {
            if Task.isCancelled {
                update(id) { $0.note = "stopped" }
            } else {
                update(id) { $0.note = "\(error)" }
                if case APIError.offline = error { self.client = nil; connection = .problem("\(error)") }
            }
        }
        await refreshStatus()
    }

    private func apply(_ event: ChatEvent, to id: UUID) {
        switch event {
        case .start(let conversation, _):
            conversationID = conversation
        case .tool(_, let summary):
            update(id) { $0.tools.append(summary) }
        case .thinking:
            update(id) { $0.thinking = true }
        case .token(let text):
            update(id) { $0.thinking = false; $0.text += text }
        case .stats:
            break
        case .done(let documents, _, let unsavedClaim, let retrievalError):
            update(id) {
                $0.sources = documents
                if unsavedClaim {
                    $0.note = "Nothing was saved - say \"remember ...\" to save it."
                } else if let retrievalError {
                    $0.note = "Document search failed: \(retrievalError)"
                }
            }
        case .error(let message):
            update(id) { $0.note = message }
        }
    }

    /// First click starts recording, the second turns the speech into text in the question field.
    func toggleRecording() {
        if recording {
            recording = false
            guard let file = recorder.stop() else { return }
            transcribing = true
            Task {
                defer {
                    transcribing = false
                    try? FileManager.default.removeItem(at: file)
                }
                guard let client else { return }
                do {
                    let transcript = try await client.transcribe(file)
                    if !transcript.text.isEmpty {
                        input = input.isEmpty ? transcript.text : input + " " + transcript.text
                        focusRequest += 1
                    }
                } catch {
                    messages.append(ChatMessage(role: .notice, text: "Voice input: \(error)"))
                }
            }
        } else {
            Task {
                do {
                    try await recorder.start()
                    recording = true
                } catch {
                    messages.append(ChatMessage(role: .notice, text: "\(error)"))
                }
            }
        }
    }

    var problemText: String {
        if case .problem(let text) = connection { return text }
        return "not connected"
    }

    func stop() {
        answerTask?.cancel()
    }

    func newChat() {
        stop()
        messages = []
        conversationID = nil
        focusRequest += 1
    }

    /// Adds files as documents; each one is read by the local model, which can take a while.
    func upload(_ files: [URL]) {
        guard !files.isEmpty else { return }
        let names = files.map(\.lastPathComponent).joined(separator: ", ")
        let notice = ChatMessage(role: .notice, text: "Reading \(names) ...", streaming: true)
        messages.append(notice)
        Task {
            if client == nil { await connect() }
            var text: String
            if let client {
                do {
                    let results = try await client.upload(files)
                    text = results.map { result in
                        let title = result.document.map { "#\($0.id) \($0.title ?? result.name)" } ?? result.name
                        return "\(result.status): \(title)" + (result.message.map { " - \($0)" } ?? "")
                    }.joined(separator: "\n")
                } catch {
                    text = "Could not add \(names): \(error)"
                }
            } else {
                text = "Could not add \(names): \(problemText)"
            }
            update(notice.id) { $0.text = text; $0.streaming = false }
            await refreshStatus()
        }
    }

    func chooseFiles() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [.image, .pdf, .plainText, .text]
        panel.message = "Add receipts, letters, ID cards or other documents to BeyondMe"
        NSApp.activate()
        if panel.runModal() == .OK { upload(panel.urls) }
    }

    /// Opens the stored original of a cited document (downloaded to a private temporary folder).
    func open(_ document: DocumentRef) {
        guard let client else { return }
        Task {
            let folder = FileManager.default.temporaryDirectory.appending(path: "BeyondMe", directoryHint: .isDirectory)
            do {
                let file = try await client.downloadDocument(id: document.id, into: folder)
                NSWorkspace.shared.open(file)
            } catch {
                messages.append(ChatMessage(role: .notice, text: "Could not open #\(document.id): \(error)"))
            }
        }
    }

    func openWebApp(tab: String? = nil) {
        guard let client else { return }
        NSWorkspace.shared.open(client.webAppLink(tab: tab))
    }

    func savePreferences(_ new: Preferences) async {
        let restart = new.serverURL != preferences.serverURL || new.executable != preferences.executable
        preferences = new
        new.save()
        if restart { server.stop() }
        client = nil
        await connect()
    }
}
