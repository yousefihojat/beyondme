import BeyondMeKit
import SwiftUI
import UniformTypeIdentifiers

/// The popover: a short conversation, one question field, and a few switches.
struct ChatView: View {
    @Bindable var model: ChatViewModel
    @FocusState private var inputFocused: Bool
    @State private var dropTargeted = false

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            if model.showSettings {
                SettingsView(model: model)
            } else {
                conversation
                Divider()
                composer
            }
        }
        .frame(width: 440, height: 560)
        .overlay {
            if dropTargeted {
                RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 3, dash: [8]))
                    .overlay(Text("Drop to add to BeyondMe").font(.headline).padding(8)
                        .background(.regularMaterial, in: Capsule()))
                    .padding(6)
            }
        }
        .onDrop(of: [.fileURL], isTargeted: $dropTargeted) { providers in
            Task { model.upload(await Self.fileURLs(from: providers)) }
            return true
        }
        .onChange(of: model.focusRequest) { inputFocused = true }
        .task { await model.refreshStatus() }
    }

    private var header: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(model.connection.isConnected ? Color.green : model.connection == .checking
                      || model.connection == .starting ? Color.orange : Color.red)
                .frame(width: 8, height: 8)
            VStack(alignment: .leading, spacing: 0) {
                Text("BeyondMe").font(.headline)
                Text(model.statusLine).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if !model.showSettings {
                Toggle("Docs", isOn: $model.useDocuments).help("Use your documents")
                Toggle("Super", isOn: $model.superMode).help("Also search earlier conversations")
                Toggle("Think", isOn: $model.think).help("Think longer (slower)")
            }
            Menu {
                Button("New chat", action: model.newChat).keyboardShortcut("n")
                Button("Add documents...", action: model.chooseFiles)
                Button("Open web app") { model.openWebApp() }.disabled(!model.connection.isConnected)
                Button("Models...") { model.openWebApp(tab: "models") }.disabled(!model.connection.isConnected)
                    .help("Suggest, test and switch models for this Mac")
                Divider()
                Button(model.showSettings ? "Back to chat" : "Settings...") { model.showSettings.toggle() }
                    .keyboardShortcut(",")
                Button("Quit BeyondMe") { NSApp.terminate(nil) }.keyboardShortcut("q")
            } label: {
                Image(systemName: "ellipsis.circle")
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .fixedSize()
        }
        .toggleStyle(.button)
        .controlSize(.small)
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }

    private var conversation: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 10) {
                    if model.messages.isEmpty { emptyState }
                    ForEach(model.messages) { message in
                        MessageView(message: message, open: model.open).id(message.id)
                    }
                }
                .padding(12)
            }
            .onChange(of: model.messages.last?.text) {
                if let last = model.messages.last { proxy.scrollTo(last.id, anchor: .bottom) }
            }
            .onChange(of: model.messages.count) {
                if let last = model.messages.last { proxy.scrollTo(last.id, anchor: .bottom) }
            }
        }
    }

    private var emptyState: some View {
        VStack(spacing: 8) {
            if case .problem(let text) = model.connection {
                Image(systemName: "exclamationmark.triangle").font(.title2).foregroundStyle(.orange)
                Text(text).multilineTextAlignment(.center).textSelection(.enabled)
                Button("Try again") { Task { await model.connect() } }
            } else {
                Image(systemName: "sparkles").font(.title2).foregroundStyle(.secondary)
                Text("Ask about your documents, your spending, deadlines - or anything else. "
                     + "Drop a receipt here to add it. Everything stays on this Mac.")
                    .multilineTextAlignment(.center)
                    .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.top, 120)
        .padding(.horizontal, 24)
    }

    private var composer: some View {
        HStack(alignment: .bottom, spacing: 8) {
            if model.voiceAvailable {
                Button(action: model.toggleRecording) {
                    Image(systemName: model.recording ? "stop.circle.fill" : "mic.circle")
                        .font(.title2)
                        .foregroundStyle(model.recording ? Color.red : Color.secondary)
                        .symbolEffect(.pulse, isActive: model.recording)
                }
                .buttonStyle(.plain)
                .disabled(model.transcribing)
                .overlay { if model.transcribing { ProgressView().controlSize(.small) } }
                .help(model.recording ? "Stop and turn into text" : "Speak your question (recognised on this Mac)")
                .keyboardShortcut("d", modifiers: [.command])
            }
            TextField("Ask BeyondMe", text: $model.input, axis: .vertical)
                .textFieldStyle(.plain)
                .lineLimit(1...6)
                .focused($inputFocused)
                .onSubmit(model.send)
                .padding(8)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color(nsColor: .textBackgroundColor)))
                .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Color.secondary.opacity(0.3)))
                .environment(\.layoutDirection, TextTools.isRightToLeft(model.input) ? .rightToLeft : .leftToRight)
            if model.busy {
                Button(action: model.stop) { Image(systemName: "stop.circle.fill").font(.title2) }
                    .buttonStyle(.plain).help("Stop the answer")
            } else {
                Button(action: model.send) { Image(systemName: "arrow.up.circle.fill").font(.title2) }
                    .buttonStyle(.plain)
                    .disabled(model.input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    .help("Send (Return)")
            }
        }
        .padding(10)
    }

    static func fileURLs(from providers: [NSItemProvider]) async -> [URL] {
        var urls: [URL] = []
        for provider in providers {
            if let url = try? await provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier) as? Data,
               let fileURL = URL(dataRepresentation: url, relativeTo: nil) {
                urls.append(fileURL)
            }
        }
        return urls
    }
}

struct MessageView: View {
    let message: ChatMessage
    let open: (DocumentRef) -> Void

    var body: some View {
        switch message.role {
        case .user:
            HStack {
                Spacer(minLength: 40)
                Text(message.text)
                    .textSelection(.enabled)
                    .padding(.horizontal, 10).padding(.vertical, 7)
                    .background(RoundedRectangle(cornerRadius: 10).fill(Color.accentColor.opacity(0.25)))
                    .environment(\.layoutDirection, direction(message.text))
            }
        case .notice:
            HStack(alignment: .top, spacing: 6) {
                if message.streaming { ProgressView().controlSize(.small) }
                Text(message.text).font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
            }
        case .assistant:
            VStack(alignment: .leading, spacing: 6) {
                if !message.tools.isEmpty {
                    FlowTools(tools: message.tools)
                }
                if message.text.isEmpty && message.streaming {
                    HStack(spacing: 6) {
                        ProgressView().controlSize(.small)
                        Text(message.thinking ? "thinking..." : "reading...").foregroundStyle(.secondary)
                    }
                } else {
                    Text(styled(message.text))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .environment(\.layoutDirection, direction(message.text))
                }
                if !message.sources.isEmpty {
                    sources
                }
                if let note = message.note {
                    Label(note, systemImage: "info.circle").font(.caption).foregroundStyle(.orange)
                }
            }
            .padding(10)
            .background(RoundedRectangle(cornerRadius: 10).fill(Color.secondary.opacity(0.1)))
        }
    }

    private var sources: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Sources").font(.caption).foregroundStyle(.secondary)
            ForEach(message.sources) { doc in
                Button {
                    open(doc)
                } label: {
                    // "#2" stays left-to-right; the title takes its own direction (first-strong isolate).
                    Text(TextTools.isolatedLTR("#\(doc.id)") + " \u{2068}\(doc.title ?? "document")\u{2069}")
                        .font(.caption).lineLimit(1)
                }
                .buttonStyle(.link)
                .help("Open the original document")
            }
        }
    }

    private func direction(_ text: String) -> LayoutDirection {
        TextTools.isRightToLeft(text) ? .rightToLeft : .leftToRight
    }

    /// Markdown with citations like [#2] in the accent colour.
    private func styled(_ text: String) -> AttributedString {
        var result = TextTools.attributed(text)
        let plain = String(result.characters)
        for match in plain.matches(of: /\[#\d+(?:\s*,\s*#\d+)*\]/) {
            let lower = plain.distance(from: plain.startIndex, to: match.range.lowerBound)
            let length = plain.distance(from: match.range.lowerBound, to: match.range.upperBound)
            let start = result.characters.index(result.startIndex, offsetBy: lower)
            let end = result.characters.index(start, offsetBy: length)
            result[start..<end].foregroundColor = .accentColor
            result[start..<end].font = .caption.bold()
        }
        return result
    }
}

/// Tool calls shown as small chips above the answer.
struct FlowTools: View {
    let tools: [String]

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(Array(tools.enumerated()), id: \.offset) { _, tool in
                Label(tool, systemImage: "wrench.and.screwdriver")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 8).padding(.vertical, 3)
                    .background(Capsule().fill(Color.accentColor.opacity(0.12)))
            }
        }
    }
}
