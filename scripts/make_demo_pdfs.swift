// Writes made-up demo PDFs: two with a real text layer (contract, tax letter)
// and one "scanned" PDF that only contains an image of a receipt.
//
// Usage: swift scripts/make_demo_pdfs.swift benchmarks/questions.json demo_data

import AppKit
import Foundation

let args = CommandLine.arguments
guard args.count == 3 else {
    print("usage: make_demo_pdfs.swift <questions.json> <demo_data dir>")
    exit(1)
}
let json = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: args[1]))) as! [String: Any]
let documents = json["documents"] as! [String: String]
let outDir = URL(fileURLWithPath: args[2]).appendingPathComponent("pdfs")
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

let a4 = CGRect(x: 0, y: 0, width: 595, height: 842)

func writePDF(_ name: String, draw: (CGContext) -> Void) {
    let url = outDir.appendingPathComponent(name) as CFURL
    var box = a4
    let ctx = CGContext(url, mediaBox: &box, nil)!
    ctx.beginPDFPage(nil)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(cgContext: ctx, flipped: false)
    draw(ctx)
    NSGraphicsContext.restoreGraphicsState()
    ctx.endPDFPage()
    ctx.closePDF()
    print("wrote \(outDir.appendingPathComponent(name).path)")
}

for key in ["contract_de", "tax_letter_de"] {
    let style = NSMutableParagraphStyle()
    style.lineSpacing = 3
    let text = NSAttributedString(string: documents[key]!, attributes: [
        .font: NSFont(name: "Helvetica", size: 10.5)!, .paragraphStyle: style, .foregroundColor: NSColor.black,
    ])
    writePDF("\(key).pdf") { _ in
        text.draw(with: a4.insetBy(dx: 56, dy: 56), options: [.usesLineFragmentOrigin, .usesFontLeading])
    }
}

let receiptImage = NSImage(contentsOf: URL(fileURLWithPath: args[2]).appendingPathComponent("images/receipt_de.png"))!
writePDF("scanned_receipt_de.pdf") { _ in
    let width: CGFloat = 420
    let height = width * receiptImage.size.height / receiptImage.size.width
    receiptImage.draw(in: CGRect(x: (a4.width - width) / 2, y: a4.height - height - 80, width: width, height: height))
}
