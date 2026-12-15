// swift-tools-version: 6.0
// BeyondMe menu-bar app. The app talks to the local BeyondMe server
// (beyondme serve) on 127.0.0.1; it never contacts any other address.

import PackageDescription

let package = Package(
    name: "BeyondMeBar",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "BeyondMeBar", targets: ["BeyondMeBar"]),
    ],
    targets: [
        // Everything that can be tested without a window: server access, events, settings, text.
        .target(name: "BeyondMeKit"),
        .executableTarget(name: "BeyondMeBar", dependencies: ["BeyondMeKit"]),
        .testTarget(name: "BeyondMeKitTests", dependencies: ["BeyondMeKit"]),
    ]
)
