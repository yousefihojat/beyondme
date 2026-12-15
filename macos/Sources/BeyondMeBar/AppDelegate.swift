import AppKit
import SwiftUI

/// The menu-bar icon, its popover, and a floating window for when the icon is hidden.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem?
    private let popover = NSPopover()
    private let model = ChatViewModel()
    private var panel: NSPanel?
    private var hotKey: HotKey?
    private var observer: Any?
    private var signalSources: [DispatchSourceSignal] = []

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)  // no Dock icon, also when started without the app bundle

        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        if let button = item.button {
            button.image = NSImage(systemSymbolName: "brain", accessibilityDescription: "BeyondMe")
            button.image?.isTemplate = true
            button.toolTip = "BeyondMe (Option-Space)"
            button.target = self
            button.action = #selector(toggle)
        }
        statusItem = item

        popover.behavior = .transient
        popover.animates = true
        popover.contentViewController = NSHostingController(rootView: ChatView(model: model))

        updateHotKey()
        observer = NotificationCenter.default.addObserver(forName: UserDefaults.didChangeNotification, object: nil,
                                                          queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.updateHotKey() }
        }
        stopServerOnSignals()

        // `--open` shows the chat at start; `--ask "question"` also sends a question.
        // Wait a moment so the menu-bar icon has its place on screen first.
        let arguments = CommandLine.arguments
        let question = arguments.firstIndex(of: "--ask").flatMap { $0 + 1 < arguments.count ? arguments[$0 + 1] : nil }
        if question != nil || arguments.contains("--open") {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [self] in
                show()
                if let question {
                    model.input = question
                    model.send()
                }
            }
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        model.server.stop()  // only stops a server this app started
    }

    /// Quitting with Ctrl-C or `kill` also stops a server the app started.
    private func stopServerOnSignals() {
        for number in [SIGTERM, SIGINT, SIGHUP] {
            signal(number, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: number, queue: .main)
            source.setEventHandler { NSApp.terminate(nil) }
            source.resume()
            signalSources.append(source)
        }
    }

    private func updateHotKey() {
        if model.preferences.hotKey, hotKey == nil {
            hotKey = HotKey { [weak self] in self?.toggle() }
        } else if !model.preferences.hotKey, let current = hotKey {
            current.unregister()
            hotKey = nil
        }
    }

    /// True when the menu-bar icon can be seen. With a full menu bar, macOS hides
    /// icons behind the camera notch; the user can also remove the icon.
    private var iconVisible: Bool {
        guard let item = statusItem, item.isVisible, let window = item.button?.window,
              window.occlusionState.contains(.visible), let screen = window.screen else { return false }
        let frame = window.frame
        if screen.safeAreaInsets.top > 0, let left = screen.auxiliaryTopLeftArea,
           let right = screen.auxiliaryTopRightArea {
            return left.contains(frame) || right.contains(frame)
        }
        return screen.frame.contains(frame)
    }

    @objc func toggle() {
        if popover.isShown {
            popover.performClose(nil)
        } else if let panel, panel.isVisible {
            panel.orderOut(nil)
        } else {
            show()
        }
    }

    private func show() {
        NSApp.activate()
        if iconVisible, let button = statusItem?.button {
            popover.show(relativeTo: button.bounds, of: button, preferredEdge: .minY)
            popover.contentViewController?.view.window?.makeKey()
        } else {
            let panel = self.panel ?? makePanel()
            if let screen = NSScreen.main {
                let visible = screen.visibleFrame
                panel.setFrameTopLeftPoint(NSPoint(x: visible.midX - panel.frame.width / 2, y: visible.maxY - 8))
            }
            panel.orderFrontRegardless()
            panel.makeKey()
        }
        model.focusRequest += 1  // the status is refreshed by the view when it appears
    }

    /// A Spotlight-like panel: it takes the keyboard without bringing the app to the
    /// front, and hides when another window gets the focus, like the popover.
    private func makePanel() -> NSPanel {
        let panel = ChatPanel(contentRect: NSRect(x: 0, y: 0, width: 440, height: 560),
                              styleMask: [.titled, .closable, .fullSizeContentView, .nonactivatingPanel],
                              backing: .buffered, defer: false)
        panel.title = "BeyondMe"
        panel.titleVisibility = .hidden
        panel.titlebarAppearsTransparent = true
        panel.isFloatingPanel = true
        panel.level = .floating
        panel.hidesOnDeactivate = false
        panel.becomesKeyOnlyIfNeeded = false
        panel.isReleasedWhenClosed = false
        panel.collectionBehavior = [.moveToActiveSpace, .fullScreenAuxiliary]
        panel.contentViewController = NSHostingController(rootView: ChatView(model: model))
        panel.standardWindowButton(.miniaturizeButton)?.isHidden = true
        panel.standardWindowButton(.zoomButton)?.isHidden = true
        panel.delegate = self
        self.panel = panel
        return panel
    }
}

extension AppDelegate: NSWindowDelegate {
    func windowDidResignKey(_ notification: Notification) {
        // Keep the panel while a file dialog or menu of the app is open.
        guard let panel, notification.object as? NSPanel === panel, NSApp.modalWindow == nil else { return }
        if NSApp.keyWindow == nil || NSApp.keyWindow === panel { panel.orderOut(nil) }
    }
}

final class ChatPanel: NSPanel {
    override var canBecomeKey: Bool { true }

    override func cancelOperation(_ sender: Any?) {
        orderOut(nil)  // Escape closes the panel
    }
}
