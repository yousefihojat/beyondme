// Renders the made-up demo documents from benchmarks/questions.json as
// photo-like PNG images (paper on a gray table, slightly rotated).
// CoreText does the text shaping, so Persian letters join correctly.
//
// Usage: swift scripts/make_demo_images.swift benchmarks/questions.json demo_data/images

import AppKit
import Foundation

let args = CommandLine.arguments
guard args.count == 3 else {
    print("usage: make_demo_images.swift <questions.json> <output dir>")
    exit(1)
}
let data = try Data(contentsOf: URL(fileURLWithPath: args[1]))
let json = try JSONSerialization.jsonObject(with: data) as! [String: Any]
let documents = json["documents"] as! [String: String]
let outDir = URL(fileURLWithPath: args[2])
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

// name -> (document key, right-to-left, rotation in degrees)
let jobs: [(String, String, Bool, CGFloat)] = [
    ("receipt_en", "receipt_en", false, 1.5),
    ("receipt_de", "receipt_de", false, -2.0),
    ("receipt_fa", "receipt_fa", true, 2.5),
    ("id_card_de", "id_card_de", false, -1.0),
    ("insurance_fa", "insurance_fa", true, 1.0),
]

for (name, key, rtl, degrees) in jobs {
    guard let text = documents[key] else { continue }
    let paragraph = NSMutableParagraphStyle()
    paragraph.alignment = rtl ? .right : .left
    paragraph.baseWritingDirection = rtl ? .rightToLeft : .leftToRight
    paragraph.lineSpacing = 6
    let font = NSFont(name: "Menlo", size: 26) ?? NSFont.monospacedSystemFont(ofSize: 26, weight: .regular)
    let attributed = NSAttributedString(string: text, attributes: [
        .font: font,
        .foregroundColor: NSColor(calibratedWhite: 0.12, alpha: 1),
        .paragraphStyle: paragraph,
    ])

    let textSize = attributed.boundingRect(with: NSSize(width: 1000, height: 4000),
                                           options: [.usesLineFragmentOrigin, .usesFontLeading]).size
    let paper = NSSize(width: ceil(textSize.width) + 80, height: ceil(textSize.height) + 80)
    let canvas = NSSize(width: paper.width + 160, height: paper.height + 160)

    let image = NSImage(size: canvas)
    image.lockFocus()
    NSColor(calibratedRed: 0.55, green: 0.53, blue: 0.5, alpha: 1).setFill()   // table
    NSRect(origin: .zero, size: canvas).fill()
    let ctx = NSGraphicsContext.current!.cgContext
    ctx.translateBy(x: canvas.width / 2, y: canvas.height / 2)
    ctx.rotate(by: degrees * .pi / 180)
    ctx.translateBy(x: -paper.width / 2, y: -paper.height / 2)
    let shadow = NSShadow()
    shadow.shadowBlurRadius = 12
    shadow.shadowOffset = NSSize(width: 4, height: -4)
    shadow.shadowColor = NSColor(calibratedWhite: 0, alpha: 0.35)
    shadow.set()
    NSColor(calibratedRed: 0.98, green: 0.97, blue: 0.94, alpha: 1).setFill()  // paper
    NSRect(origin: .zero, size: paper).fill()
    NSShadow().set()
    attributed.draw(with: NSRect(x: 40, y: 40, width: paper.width - 80, height: paper.height - 80),
                    options: [.usesLineFragmentOrigin, .usesFontLeading])
    image.unlockFocus()

    let rep = NSBitmapImageRep(data: image.tiffRepresentation!)!
    let png = rep.representation(using: .png, properties: [:])!
    let url = outDir.appendingPathComponent("\(name).png")
    try png.write(to: url)
    print("wrote \(url.path)")
}
