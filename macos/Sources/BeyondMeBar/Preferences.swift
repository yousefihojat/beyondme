import BeyondMeKit
import Foundation

/// The app's settings, kept in UserDefaults. None of them is secret: the pairing
/// token is always read from the data folder, never stored by the app.
struct Preferences: Equatable {
    var serverURL: String
    var dataFolder: String
    var executable: String
    var startServer: Bool
    var hotKey: Bool

    private enum Key {
        static let serverURL = "serverURL", dataFolder = "dataFolder", executable = "executable"
        static let startServer = "startServer", hotKey = "hotKey"
    }

    /// The `beyondme` command to start the server with. The build script writes the
    /// path of the project's own environment into Info.plist; otherwise common places are tried.
    static func defaultExecutable(bundle: Bundle = .main) -> String {
        if let baked = bundle.object(forInfoDictionaryKey: "BeyondMeExecutable") as? String, !baked.isEmpty {
            return baked
        }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let candidates = ["\(home)/.local/bin/beyondme", "/opt/homebrew/bin/beyondme", "/usr/local/bin/beyondme"]
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0) } ?? candidates[0]
    }

    static func load(_ defaults: UserDefaults = .standard) -> Preferences {
        Preferences(
            serverURL: defaults.string(forKey: Key.serverURL) ?? LocalServer.defaultURL.absoluteString,
            dataFolder: defaults.string(forKey: Key.dataFolder) ?? CoreConfig.dataFolder().path,
            executable: defaults.string(forKey: Key.executable) ?? defaultExecutable(),
            startServer: defaults.object(forKey: Key.startServer) as? Bool ?? true,
            hotKey: defaults.object(forKey: Key.hotKey) as? Bool ?? true)
    }

    func save(_ defaults: UserDefaults = .standard) {
        defaults.set(serverURL, forKey: Key.serverURL)
        defaults.set(dataFolder, forKey: Key.dataFolder)
        defaults.set(executable, forKey: Key.executable)
        defaults.set(startServer, forKey: Key.startServer)
        defaults.set(hotKey, forKey: Key.hotKey)
    }
}
