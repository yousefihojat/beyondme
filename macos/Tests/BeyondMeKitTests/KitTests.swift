import Foundation
import Testing
@testable import BeyondMeKit

@Suite struct LocalServerTests {
    @Test func acceptsThisComputer() throws {
        #expect(try LocalServer.validate("http://127.0.0.1:8765").absoluteString == "http://127.0.0.1:8765")
        #expect(try LocalServer.validate(" http://localhost:9000/ ").absoluteString == "http://localhost:9000")
        #expect(try LocalServer.validate("http://[::1]:8765").host() == "::1")
        #expect(LocalServer.port(of: try LocalServer.validate("http://127.0.0.1:8765")) == 8765)
    }

    @Test(arguments: ["http://192.168.1.20:8765", "https://example.com", "http://127.0.0.1.example.com",
                      "http://10.0.0.5"])
    func refusesOtherHosts(_ address: String) {
        #expect(throws: LocalServer.Problem.self) { try LocalServer.validate(address) }
    }

    @Test(arguments: ["127.0.0.1:8765", "ftp://127.0.0.1", "http://127.0.0.1/api", "http://user@127.0.0.1",
                      "http://127.0.0.1/#token=x", ""])
    func refusesMalformed(_ address: String) {
        #expect(throws: LocalServer.Problem.self) { try LocalServer.validate(address) }
    }

    @Test func clientRefusesRemoteServer() {
        #expect(throws: LocalServer.Problem.self) {
            try APIClient(baseURL: URL(string: "https://example.com")!, token: "secret")
        }
    }
}

@Suite struct CoreConfigTests {
    let home = URL(fileURLWithPath: "/Users/test")

    @Test func readsDataDir() {
        #expect(CoreConfig.dataDir(inConfig: "model = \"x\"\ndata_dir = \"~/Docs/BM\"\n") == "~/Docs/BM")
        #expect(CoreConfig.dataDir(inConfig: "data_dir='/tmp/bm'  # comment") == "/tmp/bm")
        #expect(CoreConfig.dataDir(inConfig: "data_directory = \"x\"") == nil)
        #expect(CoreConfig.dataDir(inConfig: "[other]\ndata_dir = \"/nope\"") == nil)
        #expect(CoreConfig.dataDir(inConfig: "") == nil)
    }

    @Test func configFileLookup() {
        #expect(CoreConfig.configFile(environment: [:], home: home).path == "/Users/test/.config/beyondme/config.toml")
        #expect(CoreConfig.configFile(environment: ["BEYONDME_CONFIG": "~/bm.toml"], home: home).path
                == "/Users/test/bm.toml")
    }

    @Test func dataFolderFromConfigOrDefault() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let config = folder.appending(path: "config.toml")
        try "data_dir = \"~/Private/BM\"\n".write(to: config, atomically: true, encoding: .utf8)
        #expect(CoreConfig.dataFolder(environment: ["BEYONDME_CONFIG": config.path], home: home).path
                == "/Users/test/Private/BM")
        #expect(CoreConfig.dataFolder(environment: ["BEYONDME_CONFIG": "/missing.toml"], home: home).path
                == "/Users/test/BeyondMeData")
    }

    @Test func readsTokenOnlyWhenPrivate() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        #expect(throws: CoreConfig.TokenProblem.self) { try CoreConfig.readToken(dataFolder: folder) }

        let file = folder.appending(path: "server_token")
        try "abc123\n".write(to: file, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: file.path)
        #expect(throws: CoreConfig.TokenProblem.tooOpen(file.path)) { try CoreConfig.readToken(dataFolder: folder) }

        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
        #expect(try CoreConfig.readToken(dataFolder: folder) == "abc123")
    }
}

@Suite struct ChatEventTests {
    @Test func parsesEveryEventType() {
        #expect(ChatEvent.parse(line: #"data: {"type": "start", "conversation_id": 4, "model": "gemma"}"#)
                == .start(conversationID: 4, model: "gemma"))
        #expect(ChatEvent.parse(line: #"data: {"type": "tool", "name": "spending", "summary": "spending: 3"}"#)
                == .tool(name: "spending", summary: "spending: 3"))
        #expect(ChatEvent.parse(line: #"data: {"type": "thinking"}"#) == .thinking)
        #expect(ChatEvent.parse(line: #"data: {"type": "token", "text": "Hallo ä ۱۴۰۵"}"#) == .token("Hallo ä ۱۴۰۵"))
        #expect(ChatEvent.parse(line: #"data: {"type": "stats", "tokens": null}"#) == .stats(tokens: nil))
        #expect(ChatEvent.parse(line: #"data: {"type": "done", "documents": [{"id": 2, "title": "Vertrag"}], "#
                                + #""chats": [{"id": 1, "exists": false}], "unsaved_claim": true, "#
                                + #""retrieval_error": null}"#)
                == .done(documents: [DocumentRef(id: 2, title: "Vertrag")], chats: [ChatRef(id: 1, exists: false)],
                         unsavedClaim: true, retrievalError: nil))
        #expect(ChatEvent.parse(line: #"data: {"type": "error", "message": "model missing"}"#) == .error("model missing"))
    }

    @Test func ignoresOtherLines() {
        #expect(ChatEvent.parse(line: "") == nil)
        #expect(ChatEvent.parse(line: ": keep-alive") == nil)
        #expect(ChatEvent.parse(line: "data: not json") == nil)
        #expect(ChatEvent.parse(line: #"data: {"type": "future-event"}"#) == nil)
    }

    @Test func requestUsesServerFieldNames() throws {
        let data = try JSONEncoder().encode(ChatRequest(message: "Hi", conversationID: 3, think: true, superMode: true,
                                                        documents: false))
        let json = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(json["message"] as? String == "Hi")
        #expect(json["conversation_id"] as? Int == 3)
        #expect(json["super"] as? Bool == true)
        #expect(json["think"] as? Bool == true)
        #expect(json["documents"] as? Bool == false)
    }
}

@Suite struct TextToolsTests {
    @Test func detectsDirectionFromFirstLetter() {
        #expect(TextTools.isRightToLeft("بیمه ماشینم کی تمام می‌شود؟"))
        #expect(TextTools.isRightToLeft("[#2] ۱۴۰۶/۰۱/۱۵ بیمه"))
        #expect(TextTools.isRightToLeft("12.5 € ist zu viel") == false)
        #expect(TextTools.isRightToLeft("Wie viel habe ich im November ausgegeben? بیمه") == false)
        #expect(TextTools.isRightToLeft("") == false)
    }

    @Test func findsCitations() {
        #expect(TextTools.citedDocuments("Die Kaution [#2] und [#7, #3], wieder [#2].") == [2, 7, 3])
        #expect(TextTools.citedDocuments("no sources, #5 alone, [chat 3]") == [])
    }

    @Test func preparesMarkdown() {
        #expect(TextTools.displayMarkdown("Liste:\n- eins\n  * zwei\n## Titel") == "Liste:\n• eins\n  • zwei\n**Titel**")
        let attributed = TextTools.attributed("**11,40 EUR** für `Brot`")
        #expect(String(attributed.characters) == "11,40 EUR für Brot")
    }

    @Test func keepsCitationsLeftToRight() {
        #expect(TextTools.displayMarkdown("تمام می‌شود [#2].") == "تمام می‌شود \u{2066}[#2]\u{2069}.")
        #expect(TextTools.displayMarkdown("- 11,40 EUR [#3, #7]") == "• 11,40 EUR \u{2066}[#3, #7]\u{2069}")
    }

    @Test func removesLinks() {
        let attributed = TextTools.attributed("Siehe [hier](https://example.com) [#2]")
        #expect(String(attributed.characters) == "Siehe hier \u{2066}[#2]\u{2069}")
        #expect(attributed.runs.allSatisfy { $0.link == nil })
    }
}

@Suite struct MultipartTests {
    @Test func cleansFileNames() {
        #expect(Multipart.safeFileName("../../etc/passwd") == "passwd")
        #expect(Multipart.safeFileName("Quit\"tung\r\n.pdf") == "Quit_tung__.pdf")
        #expect(Multipart.safeFileName("..") == "document")
        #expect(Multipart.safeFileName("Bäckerei Rechnung.pdf") == "Bäckerei Rechnung.pdf")
    }

    @Test func buildsBody() throws {
        let file = FileManager.default.temporaryDirectory.appending(path: "receipt-\(UUID().uuidString).txt")
        try "Bäckerei 11,40".write(to: file, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: file) }
        let body = String(decoding: try Multipart.body(files: [file], field: "files", boundary: "XYZ"), as: UTF8.self)
        #expect(body.hasPrefix("--XYZ\r\nContent-Disposition: form-data; name=\"files\"; filename=\"\(file.lastPathComponent)\""))
        #expect(body.contains("\r\n\r\nBäckerei 11,40\r\n--XYZ--\r\n"))
    }
}
