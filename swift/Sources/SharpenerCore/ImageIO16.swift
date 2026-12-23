// Copyright (c) 2026, Helmut Kaufmann <software@mercator.li> - BSD-3-Clause, see LICENSE
import CoreGraphics
import Foundation
import ImageIO
import libwebp
import UniformTypeIdentifiers

public struct SharpenerError: Error, CustomStringConvertible {
    public let description: String
    public init(_ d: String) { description = d }
}

/// Interleaved RGB float image, values 0...1.
public struct FloatImage {
    public var width: Int
    public var height: Int
    public var data: [Float]            // count = width * height * 3
    public init(width: Int, height: Int, data: [Float]) {
        self.width = width; self.height = height; self.data = data
    }
}

public struct ImageInfo {
    public var bits: Int = 8
    public var colorSpace: CGColorSpace?
    public var dpiX: Double?
    public var dpiY: Double?
    public var orientation: Int?
    public init() {}
}

public func readImage(_ url: URL) throws -> (FloatImage, ImageInfo) {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cg = CGImageSourceCreateImageAtIndex(src, 0, nil)
    else { throw SharpenerError("cannot read image: \(url.path)") }

    var info = ImageInfo()
    info.bits = cg.bitsPerComponent > 8 ? 16 : 8
    if let p = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any] {
        info.dpiX = (p[kCGImagePropertyDPIWidth] as? NSNumber)?.doubleValue
        info.dpiY = (p[kCGImagePropertyDPIHeight] as? NSNumber)?.doubleValue
        info.orientation = (p[kCGImagePropertyOrientation] as? NSNumber)?.intValue
    }
    var cs = cg.colorSpace
    if cs == nil || cs!.model != .rgb { cs = CGColorSpace(name: CGColorSpace.sRGB) }
    info.colorSpace = cs

    let w = cg.width, h = cg.height
    var out = [Float](repeating: 0, count: w * h * 3)
    if info.bits == 16 {
        let bi = CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 16,
                                  bytesPerRow: w * 8, space: cs!, bitmapInfo: bi)
        else { throw SharpenerError("cannot create 16-bit context") }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        let p = ctx.data!.assumingMemoryBound(to: UInt16.self)
        let k: Float = 1.0 / 65535.0
        for i in 0..<(w * h) {
            out[3 * i] = Float(p[4 * i]) * k
            out[3 * i + 1] = Float(p[4 * i + 1]) * k
            out[3 * i + 2] = Float(p[4 * i + 2]) * k
        }
    } else {
        let bi = CGImageAlphaInfo.noneSkipLast.rawValue
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8,
                                  bytesPerRow: w * 4, space: cs!, bitmapInfo: bi)
        else { throw SharpenerError("cannot create 8-bit context") }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        let p = ctx.data!.assumingMemoryBound(to: UInt8.self)
        let k: Float = 1.0 / 255.0
        for i in 0..<(w * h) {
            out[3 * i] = Float(p[4 * i]) * k
            out[3 * i + 1] = Float(p[4 * i + 1]) * k
            out[3 * i + 2] = Float(p[4 * i + 2]) * k
        }
    }
    return (FloatImage(width: w, height: h, data: out), info)
}

/// Lossless TIFF compression choices.
public enum TIFFCompression: Int { case none = 1, deflate = 8 }

/// Formats whose file size is set by a quality value (0-100).
public func formatUsesQuality(_ ext: String) -> Bool {
    ["jpg", "jpeg", "heic", "heif", "webp"].contains(ext.lowercased())
}

public func writeImage(_ url: URL, _ img: FloatImage, bits requested: Int, info: ImageInfo,
                       quality: Int = 90, tiff: TIFFCompression = .deflate) throws {
    let ext = url.pathExtension.lowercased()
    let type: UTType
    switch ext {
    case "tif", "tiff": type = .tiff
    case "png": type = .png
    case "jpg", "jpeg": type = .jpeg
    case "heic", "heif": type = .heic
    case "webp": try writeWebP(url, img, quality: quality, info: info); return
    default: throw SharpenerError("unsupported output format: .\(ext)")
    }
    var bits = requested
    if bits == 16 && !(type == .tiff || type == .png) {
        FileHandle.standardError.write(Data("note: \(ext) cannot hold 16 bits, writing 8-bit\n".utf8))
        bits = 8
    }
    let w = img.width, h = img.height
    let cs = info.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB)!
    let n = w * h * 3
    var cg: CGImage?
    if bits == 16 {
        var buf = [UInt16](repeating: 0, count: n)
        for i in 0..<n { buf[i] = UInt16(max(0, min(65535, (img.data[i] * 65535).rounded()))) }
        let data = buf.withUnsafeBufferPointer { Data(buffer: $0) }
        let prov = CGDataProvider(data: data as CFData)!
        cg = CGImage(width: w, height: h, bitsPerComponent: 16, bitsPerPixel: 48, bytesPerRow: w * 6,
                     space: cs, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue
                                                         | CGBitmapInfo.byteOrder16Little.rawValue),
                     provider: prov, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    } else {
        var buf = [UInt8](repeating: 0, count: n)
        for i in 0..<n { buf[i] = UInt8(max(0, min(255, (img.data[i] * 255).rounded()))) }
        let data = Data(buf)
        let prov = CGDataProvider(data: data as CFData)!
        cg = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: w * 3,
                     space: cs, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                     provider: prov, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
    guard let image = cg,
          let dest = CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil)
    else { throw SharpenerError("cannot create \(url.path)") }

    var props: [CFString: Any] = [:]
    if let x = info.dpiX { props[kCGImagePropertyDPIWidth] = x }
    if let y = info.dpiY { props[kCGImagePropertyDPIHeight] = y }
    if let o = info.orientation { props[kCGImagePropertyOrientation] = o }
    if type == .jpeg { props[kCGImageDestinationLossyCompressionQuality] = Double(quality) / 100 }
    if type == .heic { props[kCGImageDestinationLossyCompressionQuality] = Double(quality) / 100 }
    if type == .tiff { props[kCGImagePropertyTIFFDictionary] = [kCGImagePropertyTIFFCompression: tiff.rawValue] }
    CGImageDestinationAddImage(dest, image, props as CFDictionary)
    guard CGImageDestinationFinalize(dest) else { throw SharpenerError("cannot write \(url.path)") }
}

/// WebP via libwebp (ImageIO cannot write WebP).  8-bit sRGB; quality 100 = lossless.
func writeWebP(_ url: URL, _ img: FloatImage, quality: Int, info: ImageInfo) throws {
    let w = img.width, h = img.height
    var rgb = [UInt8](repeating: 0, count: w * h * 3)
    for i in 0..<(w * h * 3) { rgb[i] = UInt8(max(0, min(255, (img.data[i] * 255).rounded()))) }
    // convert to sRGB so the untagged file displays correctly
    if let src = info.colorSpace, let srgb = CGColorSpace(name: CGColorSpace.sRGB),
       src.name != srgb.name, src.model == .rgb {
        let bi = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)
        var rgba = [UInt8](repeating: 255, count: w * h * 4)
        for i in 0..<(w * h) { rgba[4*i] = rgb[3*i]; rgba[4*i+1] = rgb[3*i+1]; rgba[4*i+2] = rgb[3*i+2] }
        rgba.withUnsafeMutableBytes { p in
            if let c1 = CGContext(data: p.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: src, bitmapInfo: bi.rawValue),
               let im = c1.makeImage(),
               let c2 = CGContext(data: p.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: srgb, bitmapInfo: bi.rawValue) {
                c2.draw(im, in: CGRect(x: 0, y: 0, width: w, height: h))
            }
        }
        for i in 0..<(w * h) { rgb[3*i] = rgba[4*i]; rgb[3*i+1] = rgba[4*i+1]; rgb[3*i+2] = rgba[4*i+2] }
    }
    var out: UnsafeMutablePointer<UInt8>? = nil
    let size: Int = rgb.withUnsafeBufferPointer { p in
        quality >= 100 ? WebPEncodeLosslessRGB(p.baseAddress, Int32(w), Int32(h), Int32(w * 3), &out)
                       : WebPEncodeRGB(p.baseAddress, Int32(w), Int32(h), Int32(w * 3), Float(quality), &out)
    }
    guard size > 0, let o = out else { throw SharpenerError("WebP encoding failed") }
    defer { WebPFree(o) }
    try Data(bytes: o, count: size).write(to: url)
}

/// True when R = G = B for (nearly) every pixel.
public func isGrey(_ img: FloatImage, tol: Float = 1e-4) -> Bool {
    var sum: Double = 0, count = 0
    var i = 0
    let px = img.width * img.height
    while i < px {
        let r = img.data[3 * i], g = img.data[3 * i + 1], b = img.data[3 * i + 2]
        sum += Double(abs(r - g) + abs(g - b)); count += 2
        i += 3
    }
    return count > 0 && Float(sum / Double(count)) < tol
}

public func makeGrey(_ img: FloatImage) -> FloatImage {
    var o = img
    let px = img.width * img.height
    for i in 0..<px {
        let m = (img.data[3 * i] + img.data[3 * i + 1] + img.data[3 * i + 2]) / 3
        o.data[3 * i] = m; o.data[3 * i + 1] = m; o.data[3 * i + 2] = m
    }
    return o
}


// MARK: - Resize

public enum ResizeSpec: Equatable {
    case none
    case percent(Double)      // 50 = half size
    case longSide(Int)        // pixels on the longer side

    public func size(width w: Int, height h: Int) -> (Int, Int) {
        switch self {
        case .none: return (w, h)
        case .percent(let p):
            let f = max(0.01, p / 100)
            return (max(1, Int((Double(w) * f).rounded())), max(1, Int((Double(h) * f).rounded())))
        case .longSide(let n):
            let f = Double(max(1, n)) / Double(max(w, h))
            return (max(1, Int((Double(w) * f).rounded())), max(1, Int((Double(h) * f).rounded())))
        }
    }
}

/// High-quality resample (Core Graphics, 16-bit intermediate).
public func resized(_ img: FloatImage, _ spec: ResizeSpec) throws -> FloatImage {
    let (nw, nh) = spec.size(width: img.width, height: img.height)
    if nw == img.width && nh == img.height { return img }
    let w = img.width, h = img.height
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let bi = CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue
    var src = [UInt16](repeating: 65535, count: w * h * 4)
    for i in 0..<(w * h) {
        for c in 0..<3 { src[4 * i + c] = UInt16(max(0, min(65535, (img.data[3 * i + c] * 65535).rounded()))) }
    }
    let data = src.withUnsafeBufferPointer { Data(buffer: $0) }
    guard let cg = CGImage(width: w, height: h, bitsPerComponent: 16, bitsPerPixel: 64, bytesPerRow: w * 8,
                           space: cs, bitmapInfo: CGBitmapInfo(rawValue: bi), provider: CGDataProvider(data: data as CFData)!,
                           decode: nil, shouldInterpolate: true, intent: .defaultIntent),
          let ctx = CGContext(data: nil, width: nw, height: nh, bitsPerComponent: 16, bytesPerRow: nw * 8,
                              space: cs, bitmapInfo: bi)
    else { throw SharpenerError("resize failed") }
    ctx.interpolationQuality = .high
    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: nw, height: nh))
    let p = ctx.data!.assumingMemoryBound(to: UInt16.self)
    var out = [Float](repeating: 0, count: nw * nh * 3)
    let k: Float = 1.0 / 65535.0
    for i in 0..<(nw * nh) {
        out[3 * i] = Float(p[4 * i]) * k; out[3 * i + 1] = Float(p[4 * i + 1]) * k; out[3 * i + 2] = Float(p[4 * i + 2]) * k
    }
    return FloatImage(width: nw, height: nh, data: out)
}
