# ADR 0005 - Native menu-bar app

- Status: accepted
- Date: 2026-12-15

## Context

Phase 7 adds a macOS app for quick questions that is always one shortcut away.
The Python core already has a local HTTP API (ADR 0004) with streaming answers,
uploads and a pairing token.

## Decision

1. **A Swift package, not an Xcode project.** `macos/Package.swift` has a library
   (`BeyondMeKit`) with everything that can be tested without a window, and the
   app (`BeyondMeBar`). It builds with `swift build` on any Mac with Xcode, and in
   CI. `scripts/build_mac_app.sh` wraps the binary into `BeyondMe.app`
   (`LSUIElement`, no Dock icon) and signs it ad hoc.
2. **The app is a client of the existing API.** No second copy of the assistant
   logic: answers, tools, memory and sources come from `beyondme serve`. The app
   reads the pairing token from `<data_dir>/server_token` (it refuses a token file
   other users can read) and sends it as a Bearer header.
3. **Only this computer.** The server address must be a loopback address
   (127.0.0.1, localhost, ::1); anything else is refused before a request is made,
   so the token cannot be sent to the network. A source scan in the Python tests
   covers the Swift code too.
4. **The app can start the server.** When nothing answers, it runs the `beyondme`
   command of the project environment (path written into Info.plist at build
   time, changeable in Settings) and stops it on quit, Ctrl-C or `kill`. A server
   started in a terminal is left alone. The server's normal output contains the
   pairing link, so it is discarded; errors go to a private log
   (`~/Library/Logs/BeyondMe/server.log`, mode 600).
5. **AppKit for the window handling, SwiftUI for the content.** `MenuBarExtra`
   cannot be opened from code, but a global shortcut needs that, so an
   `NSStatusItem` with an `NSPopover` is used. The shortcut is a Carbon hot key:
   it needs no accessibility permission and the app sees no other key presses.
6. **A floating panel when the icon is hidden.** On a MacBook with a notch, a full
   menu bar hides icons behind the camera. The app checks whether its icon is
   visible and otherwise shows the chat as a non-activating panel (like
   Spotlight) at the top of the screen.
7. **Answer text is treated as untrusted.** Answers can quote document text, so
   Markdown links are removed and only bold, italic and code are rendered.
   Citations are wrapped in Unicode left-to-right isolates so `[#2]` keeps its
   order inside Persian sentences.

## Measurements

25 Swift tests (address checks, config and token lookup, event parsing, a
stand-in server for status, streaming, uploads and wrong tokens, text direction,
citations, link removal, multipart bodies). Real runs with the demo documents:
`--check` started the server, streamed an answer citing the ID card and stopped
the server; the panel answered a German spending question (with the duplicate
receipt left out) and a Persian insurance question shown right to left.

## Open

- Not notarised: the app is built and signed on the Mac that uses it.
- "Open at login" uses `SMAppService` and needs the app in an Applications folder.
- Option-Space is taken from all apps while the shortcut is on (it normally types a
  non-breaking space); it can be switched off in Settings.
