#!/bin/zsh
# Builds the BeyondMe menu-bar app into macos/build/BeyondMe.app.
#
# Usage: scripts/build_mac_app.sh [--install]
#   --install  also copies the app to ~/Applications
#
# The app starts the server with this project's own environment
# (.venv/bin/beyondme); that path is written into the app's Info.plist.

set -euo pipefail

ROOT=${0:A:h:h}
PACKAGE="$ROOT/macos"
APP="$PACKAGE/build/BeyondMe.app"
VERSION=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$ROOT/src/beyondme/__init__.py")

echo "Building BeyondMeBar $VERSION (release) ..."
xcrun swift build --package-path "$PACKAGE" -c release --product BeyondMeBar
BINARY="$(xcrun swift build --package-path "$PACKAGE" -c release --show-bin-path)/BeyondMeBar"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BINARY" "$APP/Contents/MacOS/BeyondMe"

ICONSET="$PACKAGE/build/BeyondMe.iconset"
xcrun swift "$ROOT/scripts/make_app_icon.swift" "$ICONSET" > /dev/null
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/BeyondMe.icns"
rm -rf "$ICONSET"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>BeyondMe</string>
    <key>CFBundleDisplayName</key><string>BeyondMe</string>
    <key>CFBundleIdentifier</key><string>local.beyondme.menubar</string>
    <key>CFBundleExecutable</key><string>BeyondMe</string>
    <key>CFBundleIconFile</key><string>BeyondMe</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$VERSION</string>
    <key>CFBundleVersion</key><string>$VERSION</string>
    <key>LSMinimumSystemVersion</key><string>14.0</string>
    <key>LSUIElement</key><true/>
    <key>NSHighResolutionCapable</key><true/>
    <key>NSMicrophoneUsageDescription</key><string>BeyondMe turns your spoken questions into text on this Mac. Nothing is sent to the internet.</string>
    <key>NSAppTransportSecurity</key>
    <dict><key>NSAllowsLocalNetworking</key><true/></dict>
    <key>BeyondMeExecutable</key><string>$ROOT/.venv/bin/beyondme</string>
</dict>
</plist>
PLIST

# Ad-hoc signature: enough for this Mac, needed for "Open at login".
codesign --force --sign - "$APP" > /dev/null
echo "Built $APP"

if [[ "${1:-}" == "--install" ]]; then
    mkdir -p "$HOME/Applications"
    rm -rf "$HOME/Applications/BeyondMe.app"
    cp -R "$APP" "$HOME/Applications/"
    echo "Installed to ~/Applications/BeyondMe.app"
fi
