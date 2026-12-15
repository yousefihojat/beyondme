import AppKit
import BeyondMeKit
import Foundation

// `BeyondMeBar --check ["question"]` tests the connection without a window:
// it finds or starts the server, prints its status and, with a question, the streamed answer.
// `BeyondMeBar --check-voice recording.wav` does the same with a recording: the
// server turns it into text, which is then asked as the question.
if let flag = CommandLine.arguments.firstIndex(where: { $0 == "--check" || $0 == "--check-voice" }) {
    let argument = CommandLine.arguments.dropFirst(flag + 1).first
    let voice = CommandLine.arguments[flag] == "--check-voice"
    Task { @MainActor in exit(await checkConnection(question: argument, audio: voice)) }
    RunLoop.main.run()
}

@MainActor
func checkConnection(question argument: String?, audio: Bool = false) async -> Int32 {
    let prefs = Preferences.load()
    let server = ServerController()
    defer { server.stop() }
    print("server: \(prefs.serverURL)   data folder: \(prefs.dataFolder)")
    let (state, client) = await server.connect(prefs)
    guard case .connected(let status) = state, let client else {
        if case .problem(let text) = state { print("problem: \(text)") }
        return 1
    }
    print("connected: BeyondMe \(status.version), \(status.model), \(status.documents) documents, "
          + "\(status.memories) memories\(server.process != nil ? " (server started by this check)" : "")")
    var question = argument
    if audio, let path = argument {
        print("voice input: \(status.voice == true ? "ready" : "not set up on the server")")
        do {
            let transcript = try await client.transcribe(URL(fileURLWithPath: path))
            print("heard (\(transcript.language ?? "?")): \(transcript.text)")
            question = transcript.text
        } catch {
            print("voice error: \(error)")
            return 1
        }
    }
    guard let question else { return 0 }
    do {
        for try await event in client.chat(ChatRequest(message: question)) {
            switch event {
            case .tool(_, let summary): print("[\(summary)]")
            case .token(let text): print(text, terminator: ""); fflush(stdout)
            case .done(let documents, _, _, _):
                print("\nsources: " + documents.map { "#\($0.id) \($0.title ?? "")" }.joined(separator: ", "))
            case .error(let message): print("\nerror: \(message)"); return 1
            default: break
            }
        }
    } catch {
        print("\nerror: \(error)")
        return 1
    }
    return 0
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.run()
