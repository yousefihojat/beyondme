import Foundation

/// Where the BeyondMe server runs and how to reach it.
///
/// The menu-bar app only ever talks to this computer: a server address that is
/// not a loopback address is refused, so the pairing token cannot leak to the network.
public enum LocalServer {
    public static let defaultURL = URL(string: "http://127.0.0.1:8765")!
    static let loopbackHosts: Set<String> = ["127.0.0.1", "localhost", "::1"]

    public enum Problem: Error, Equatable, CustomStringConvertible {
        case invalid(String)
        case notLocal(String)

        public var description: String {
            switch self {
            case .invalid(let text): return "'\(text)' is not a server address like http://127.0.0.1:8765"
            case .notLocal(let host): return "\(host) is not this computer - the menu-bar app only talks to 127.0.0.1"
            }
        }
    }

    /// Checks a server address typed by the user; returns it without a trailing slash.
    public static func validate(_ text: String) throws(Problem) -> URL {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let components = URLComponents(string: trimmed),
              let scheme = components.scheme?.lowercased(), ["http", "https"].contains(scheme),
              let host = components.host, !host.isEmpty,
              components.path.isEmpty || components.path == "/",
              components.query == nil, components.fragment == nil, components.user == nil
        else { throw .invalid(trimmed) }
        let bare = host.trimmingCharacters(in: CharacterSet(charactersIn: "[]")).lowercased()
        guard loopbackHosts.contains(bare) else { throw .notLocal(host) }
        var clean = components
        clean.path = ""
        guard let url = clean.url else { throw .invalid(trimmed) }
        return url
    }

    /// The port in a server address (80 or 443 when none is given).
    public static func port(of url: URL) -> Int {
        url.port ?? (url.scheme == "https" ? 443 : 80)
    }
}

/// Finds the data folder the Python core uses, to read the pairing token.
///
/// Mirrors the lookup in beyondme/config.py: $BEYONDME_CONFIG, else
/// ~/.config/beyondme/config.toml; data_dir defaults to ~/BeyondMeData.
public enum CoreConfig {
    public static func configFile(environment: [String: String], home: URL) -> URL {
        if let path = environment["BEYONDME_CONFIG"], !path.isEmpty {
            return URL(fileURLWithPath: expand(path, home: home))
        }
        return home.appending(path: ".config/beyondme/config.toml")
    }

    public static func dataFolder(environment: [String: String] = ProcessInfo.processInfo.environment,
                                  home: URL = FileManager.default.homeDirectoryForCurrentUser) -> URL {
        let file = configFile(environment: environment, home: home)
        if let text = try? String(contentsOf: file, encoding: .utf8), let value = dataDir(inConfig: text) {
            return URL(fileURLWithPath: expand(value, home: home))
        }
        return home.appending(path: "BeyondMeData")
    }

    /// The data_dir value from a config.toml, or nil. Only the top-level key is read.
    public static func dataDir(inConfig text: String) -> String? {
        for line in text.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("[") { return nil }  // a table starts; data_dir is a top-level key
            guard trimmed.hasPrefix("data_dir") else { continue }
            let rest = trimmed.dropFirst("data_dir".count).trimmingCharacters(in: .whitespaces)
            guard rest.hasPrefix("=") else { continue }
            let value = rest.dropFirst().trimmingCharacters(in: .whitespaces)
            guard let quote = value.first, quote == "\"" || quote == "'" else { return nil }
            let body = value.dropFirst()
            guard let end = body.firstIndex(of: quote) else { return nil }
            return String(body[..<end])
        }
        return nil
    }

    static func expand(_ path: String, home: URL) -> String {
        if path == "~" { return home.path }
        if path.hasPrefix("~/") { return home.appending(path: String(path.dropFirst(2))).path }
        return path
    }

    public enum TokenProblem: Error, Equatable, CustomStringConvertible {
        case missing(String)
        case tooOpen(String)

        public var description: String {
            switch self {
            case .missing(let path): return "No pairing token at \(path) - start 'beyondme serve' once."
            case .tooOpen(let path): return "\(path) can be read by other users; run: chmod 600 \(path)"
            }
        }
    }

    /// The pairing token written by `beyondme serve` (file mode 600).
    public static func readToken(dataFolder: URL) throws(TokenProblem) -> String {
        let file = dataFolder.appending(path: "server_token")
        guard let text = try? String(contentsOf: file, encoding: .utf8),
              case let token = text.trimmingCharacters(in: .whitespacesAndNewlines), !token.isEmpty
        else { throw .missing(file.path) }
        if let mode = (try? FileManager.default.attributesOfItem(atPath: file.path))?[.posixPermissions] as? Int,
           mode & 0o077 != 0 {
            throw .tooOpen(file.path)
        }
        return token
    }
}
