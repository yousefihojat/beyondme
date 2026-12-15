import BeyondMeKit
import Foundation

enum Connection: Equatable {
    case checking
    case starting
    case connected(ServerStatus)
    case problem(String)

    var isConnected: Bool {
        if case .connected = self { return true }
        return false
    }
}

/// Finds the local server, and starts `beyondme serve` when it is not running.
///
/// A server the app started is stopped again when the app quits; a server started
/// in a terminal is left alone.
@MainActor
final class ServerController {
    private(set) var process: Process?

    /// Connects with the current settings, starting the server first when allowed.
    func connect(_ prefs: Preferences) async -> (Connection, APIClient?) {
        let url: URL
        do {
            url = try LocalServer.validate(prefs.serverURL)
        } catch {
            return (.problem(error.description), nil)
        }
        if let client = try? makeClient(url, prefs), let status = try? await client.status() {
            return (.connected(status), client)
        }
        guard prefs.startServer else {
            return (.problem("The server is not running. Start it with: beyondme serve"), nil)
        }
        if process?.isRunning != true {
            if let problem = start(prefs, port: LocalServer.port(of: url)) { return (.problem(problem), nil) }
        }
        // The first start loads Python and opens the database; give it up to 30 seconds.
        var lastError = "the server did not start"
        for _ in 0..<60 {
            try? await Task.sleep(for: .milliseconds(500))
            if process?.isRunning == false { lastError = "the server stopped - see \(Self.logFile.path)"; break }
            do {
                let client = try makeClient(url, prefs)
                return (.connected(try await client.status()), client)
            } catch let error as CoreConfig.TokenProblem {
                lastError = error.description
            } catch {
                lastError = "\(error)"
            }
        }
        return (.problem(lastError), nil)
    }

    private func makeClient(_ url: URL, _ prefs: Preferences) throws -> APIClient {
        let token = try CoreConfig.readToken(dataFolder: URL(fileURLWithPath: prefs.dataFolder))
        return try APIClient(baseURL: url, token: token)
    }

    static var logFile: URL {
        FileManager.default.homeDirectoryForCurrentUser.appending(path: "Library/Logs/BeyondMe/server.log")
    }

    /// Starts the server; returns a message when that is not possible.
    private func start(_ prefs: Preferences, port: Int) -> String? {
        let executable = URL(fileURLWithPath: prefs.executable)
        guard FileManager.default.isExecutableFile(atPath: executable.path) else {
            return "Cannot start the server: \(executable.path) not found. Set the path in Settings."
        }
        let process = Process()
        process.executableURL = executable
        process.arguments = ["serve", "--port", String(port)]
        // The normal output contains the pairing link, so it is thrown away; errors go to a private log.
        process.standardOutput = FileHandle.nullDevice
        process.standardError = Self.openLog()
        do {
            try process.run()
        } catch {
            return "Cannot start \(executable.path): \(error.localizedDescription)"
        }
        self.process = process
        return nil
    }

    private static func openLog() -> FileHandle {
        let folder = logFile.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true,
                                                 attributes: [.posixPermissions: 0o700])
        if !FileManager.default.fileExists(atPath: logFile.path) {
            FileManager.default.createFile(atPath: logFile.path, contents: nil, attributes: [.posixPermissions: 0o600])
        }
        guard let handle = try? FileHandle(forWritingTo: logFile) else { return FileHandle.nullDevice }
        handle.seekToEndOfFile()
        return handle
    }

    func stop() {
        guard let process, process.isRunning else { return }
        process.terminate()
        process.waitUntilExit()
        self.process = nil
    }
}
