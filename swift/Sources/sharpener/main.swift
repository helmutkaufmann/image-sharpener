// Copyright (c) 2026, Helmut Kaufmann <software@mercator.li> - BSD-3-Clause, see LICENSE
import Foundation
import SharpenerCore

let usage = """
usage: sharpener classic <input> [-o out] [--sigma 1.5] [--psf gauss|disc] [--iterations 30] [--tv 0.002] [--bits 8|16]
       sharpener ai      <input> [-o out] [--strength 1] [--keep-scale] [--tile 384] [--precision float16|bfloat16|float32] [--weights file.safetensors] [--keep-rgb] [--bits 8|16]
       sharpener --license
common: --resize 50% | --resize 3000 (resize first: percent, or pixels on the long side)
        --format tiff|png|jpg|heic|webp (output type; default: same as input, or from -o)
        --quality 1-100 (jpg/heic/webp, default 80; webp 100 = lossless)   --tiff-compression none|deflate (default deflate)
        note: 16-bit only for tiff/png
"""

func fail(_ m: String) -> Never { FileHandle.standardError.write(Data((m + "\n").utf8)); exit(1) }

var args = Array(CommandLine.arguments.dropFirst())
if args.contains("--version") { print("sharpener \(appVersion)"); exit(0) }
if args.contains("--license") { print(licenseText); exit(0) }
guard let mode = args.first, mode == "classic" || mode == "ai" else { fail(usage) }
args.removeFirst()

var input: String?
var output: String?
var opts: [String: String] = [:]
let flags: Set<String> = ["--keep-scale", "--keep-rgb"]
var i = 0
while i < args.count {
    let a = args[i]
    if a == "-o" { i += 1; guard i < args.count else { fail(usage) }; output = args[i] }
    else if flags.contains(a) { opts[a] = "1" }
    else if a.hasPrefix("--") { i += 1; guard i < args.count else { fail(usage) }; opts[a] = args[i] }
    else { input = a }
    i += 1
}
guard let inPath = input else { fail(usage) }
let inURL = URL(fileURLWithPath: inPath)
let suffix = mode == "ai" ? "_ai" : "_sharp"
let outExt = opts["--format"].map { $0 == "jpg" ? "jpeg" : $0 }.map { $0 == "tiff" ? "tif" : $0 }.map { $0 == "heif" ? "heic" : $0 } ?? inURL.pathExtension
let outURL = output.map { URL(fileURLWithPath: $0) }
    ?? inURL.deletingLastPathComponent().appendingPathComponent(
        inURL.deletingPathExtension().lastPathComponent + suffix + "." + outExt)

do {
    var (img, info) = try readImage(inURL)
    let bits = Int(opts["--bits"] ?? "") ?? info.bits
    print("input: \(img.width)x\(img.height), \(info.bits)-bit")
    if let r = opts["--resize"] {
        let spec: ResizeSpec = r.hasSuffix("%") ? .percent(Double(r.dropLast()) ?? 100) : .longSide(Int(r) ?? 0)
        if case .longSide(0) = spec { fail("--resize needs e.g. 50% or 3000") }
        img = try resized(img, spec)
        print("resized to \(img.width)x\(img.height)")
    }
    let t0 = Date()
    var result: FloatImage
    if mode == "classic" {
        let kind = PSFKind(rawValue: opts["--psf"] ?? "gauss") ?? .gauss
        result = sharpenClassic(img, sigma: Double(opts["--sigma"] ?? "1.5") ?? 1.5, psf: kind,
                                iterations: Int(opts["--iterations"] ?? "30") ?? 30,
                                tv: Float(opts["--tv"] ?? "0.002") ?? 0.002)
    } else {
        let strength = Float(opts["--strength"] ?? "1") ?? 1
        guard (0...3).contains(strength) else { fail("--strength must be between 0 and 3") }
        let exe = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
        let defaultW = FileManager.default.currentDirectoryPath + "/models/RealESRGAN_x4plus.safetensors"
        let wURL = URL(fileURLWithPath: opts["--weights"] ?? defaultW, relativeTo: exe)
        var st = AISettings()
        if let p = opts["--precision"] { guard let v = Precision(rawValue: p) else { fail(usage) }; st.precision = v }
        st.tile = Int(opts["--tile"] ?? "384") ?? 384
        st.keepScale = opts["--keep-scale"] != nil
        let model = try loadModel(weights: wURL.standardizedFileURL, precision: st.precision)
        let grey = opts["--keep-rgb"] == nil && isGrey(img)
        if grey { print("input is black-and-white (R=G=B): keeping it exactly grey (--keep-rgb to disable)"); img = makeGrey(img) }
        let keep = st.keepScale
        var ai = enhanceAI(img, model: model, settings: st) { p in
            FileHandle.standardError.write(Data(String(format: "\r%3.0f%%", p * 100).utf8))
        }
        FileHandle.standardError.write(Data("\n".utf8))
        if grey { ai = makeGrey(ai) }
        result = keep ? ai : blend(original: img, result: ai, strength: strength)
        if keep { info.dpiX = nil; info.dpiY = nil }
    }
    let q = Int(opts["--quality"] ?? "") ?? 80
    guard (1...100).contains(q) else { fail("--quality must be 1-100") }
    let comp: TIFFCompression = opts["--tiff-compression"] == "none" ? .none : .deflate
    try writeImage(outURL, result, bits: bits, info: info, quality: q, tiff: comp)
    print(String(format: "wrote %@ (%.1f s)", outURL.path, Date().timeIntervalSince(t0)))
} catch {
    fail("error: \(error)")
}
