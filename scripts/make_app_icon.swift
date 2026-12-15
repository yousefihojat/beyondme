// Draws the BeyondMe app icon (the pink "B" of assets/icon.svg) as an .iconset folder.
// Usage: xcrun swift scripts/make_app_icon.swift <output.iconset>
// Then: iconutil -c icns <output.iconset>

import AppKit

let output = URL(fileURLWithPath: CommandLine.arguments.dropFirst().first ?? "BeyondMe.iconset")
try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)

func icon(pixels: Int) -> Data {
    let size = CGFloat(pixels)
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels, bitsPerSample: 8,
                               samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                               bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    // macOS icons leave a margin around the rounded square (824 of 1024 points).
    let inset = size * 100 / 1024
    let square = NSRect(x: inset, y: inset, width: size - 2 * inset, height: size - 2 * inset)
    let radius = square.width * 0.225
    NSColor(red: 0xdb / 255, green: 0x27 / 255, blue: 0x77 / 255, alpha: 1).setFill()
    NSBezierPath(roundedRect: square, xRadius: radius, yRadius: radius).fill()
    let font = NSFont.systemFont(ofSize: square.width * 0.55, weight: .semibold)
    let text = NSAttributedString(string: "B", attributes: [.font: font, .foregroundColor: NSColor.white])
    let bounds = text.boundingRect(with: square.size, options: [.usesLineFragmentOrigin])
    text.draw(at: NSPoint(x: square.midX - bounds.width / 2, y: square.midY - bounds.height / 2 - font.descender / 2))
    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])!
}

for points in [16, 32, 128, 256, 512] {
    try icon(pixels: points).write(to: output.appending(path: "icon_\(points)x\(points).png"))
    try icon(pixels: points * 2).write(to: output.appending(path: "icon_\(points)x\(points)@2x.png"))
}
print("wrote \(output.path)")
