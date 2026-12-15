import BeyondMeKit
import ServiceManagement
import SwiftUI

struct SettingsView: View {
    @Bindable var model: ChatViewModel
    @State private var draft = Preferences.load()
    @State private var error: String?
    @State private var launchAtLogin = SMAppService.mainApp.status == .enabled

    var body: some View {
        Form {
            Section("Server") {
                TextField("Address", text: $draft.serverURL, prompt: Text(LocalServer.defaultURL.absoluteString))
                TextField("Data folder", text: $draft.dataFolder)
                    .help("The folder with server_token; the same data_dir as in config.toml")
                Toggle("Start the server when it is not running", isOn: $draft.startServer)
                TextField("beyondme command", text: $draft.executable)
                    .disabled(!draft.startServer)
            }
            Section("App") {
                Toggle("Open with Option-Space", isOn: $draft.hotKey)
                Toggle("Open at login", isOn: $launchAtLogin)
                    .onChange(of: launchAtLogin) { setLaunchAtLogin(launchAtLogin) }
            }
            if let error {
                Text(error).foregroundStyle(.red).font(.caption)
            }
            HStack {
                Text("Server log: ~/Library/Logs/BeyondMe/server.log").font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button("Cancel") { model.showSettings = false }
                Button("Save") { save() }.keyboardShortcut(.defaultAction)
            }
        }
        .formStyle(.grouped)
        .onAppear { draft = model.preferences }
    }

    private func save() {
        do {
            _ = try LocalServer.validate(draft.serverURL)
        } catch let problem {
            error = problem.description
            return
        }
        error = nil
        model.showSettings = false
        let new = draft
        Task { await model.savePreferences(new) }
    }

    private func setLaunchAtLogin(_ on: Bool) {
        do {
            if on { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() }
        } catch {
            self.error = "Open at login: \(error.localizedDescription) (the app must be in /Applications)"
            launchAtLogin = SMAppService.mainApp.status == .enabled
        }
    }
}
