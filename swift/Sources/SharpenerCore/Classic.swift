// Copyright (c) 2026, Helmut Kaufmann <software@mercator.li> - BSD-3-Clause, see LICENSE
import Foundation
import MLX
import MLXFFT

public enum PSFKind: String { case gauss, disc }

public func makePSF(_ kind: PSFKind, sigma: Double) -> (data: [Float], size: Int) {
    let r = max(1, Int(ceil(sigma * 3)))
    let n = 2 * r + 1
    var psf = [Double](repeating: 0, count: n * n)
    var sum = 0.0
    for j in 0..<n {
        for i in 0..<n {
            let x = Double(i - r), y = Double(j - r)
            let r2 = x * x + y * y
            let v: Double
            switch kind {
            case .gauss: v = exp(-r2 / (2 * sigma * sigma))
            case .disc: v = min(1, max(0, sigma * 1.6 + 0.5 - r2.squareRoot()))
            }
            psf[j * n + i] = v; sum += v
        }
    }
    return (psf.map { Float($0 / sum) }, n)
}

/// numpy "reflect" index (no edge repeat)
private func reflect(_ j: Int, _ n: Int) -> Int {
    if n == 1 { return 0 }
    let period = 2 * (n - 1)
    var m = j % period
    if m < 0 { m += period }
    return m < n ? m : period - m
}

/// Richardson-Lucy with total-variation regularisation (Dey et al.), on the GPU via MLX.
/// `luma` is h*w floats in 0...1.
public func rlTV(luma: [Float], width w: Int, height h: Int, psf: (data: [Float], size: Int),
                 iterations: Int, tv: Float) -> [Float] {
    let eps: Float = 1e-6
    let pad = psf.size
    let H = h + 2 * pad, W = w + 2 * pad

    let rows = MLXArray((0..<H).map { Int32(reflect($0 - pad, h)) })
    let cols = MLXArray((0..<W).map { Int32(reflect($0 - pad, w)) })
    let img = MLXArray(luma, [h, w])
    let work = img.take(rows, axis: 0).take(cols, axis: 1)

    // PSF centred at the origin (circular), padded to H x W
    var k = [Float](repeating: 0, count: H * W)
    let r = psf.size / 2
    for j in 0..<psf.size {
        for i in 0..<psf.size {
            k[((j - r + H) % H) * W + ((i - r + W) % W)] = psf.data[j * psf.size + i]
        }
    }
    let kf = MLXFFT.rfft2(MLXArray(k, [H, W]), axes: [0, 1])
    let kfc = conjugate(kf)

    func conv(_ a: MLXArray, _ f: MLXArray) -> MLXArray {
        MLXFFT.irfft2(MLXFFT.rfft2(a, axes: [0, 1]) * f, s: [H, W], axes: [0, 1])
    }

    var u = work
    for _ in 0..<iterations {
        let est = conv(u, kf)
        let ratio = work / maximum(est, MLXArray(eps))
        let corr = conv(ratio, kfc)
        if tv > 0 {
            let gx = roll(u, shift: -1, axis: 1) - u
            let gy = roll(u, shift: -1, axis: 0) - u
            let norm = sqrt(gx * gx + gy * gy) + eps
            let px = gx / norm, py = gy / norm
            let div = (px - roll(px, shift: 1, axis: 1)) + (py - roll(py, shift: 1, axis: 0))
            let reg = 1 - tv * div
            u = u * corr / maximum(reg, MLXArray(Float(0.5)))
        } else {
            u = u * corr
        }
        u = clip(u, min: 0, max: 1)
        eval(u)
    }
    let res = u[pad..<(pad + h), pad..<(pad + w)]
    return res.asArray(Float.self)
}

/// Deconvolve only the luminance; colour differences stay as they were.
public func sharpenClassic(_ img: FloatImage, sigma: Double, psf kind: PSFKind,
                           iterations: Int, tv: Float) -> FloatImage {
    let w = img.width, h = img.height, n = w * h
    var y = [Float](repeating: 0, count: n)
    for i in 0..<n {
        y[i] = 0.299 * img.data[3 * i] + 0.587 * img.data[3 * i + 1] + 0.114 * img.data[3 * i + 2]
    }
    let yn = rlTV(luma: y, width: w, height: h, psf: makePSF(kind, sigma: sigma),
                  iterations: iterations, tv: tv)
    var out = img
    for i in 0..<n {
        let d = yn[i] - y[i]
        out.data[3 * i] = min(1, max(0, img.data[3 * i] + d))
        out.data[3 * i + 1] = min(1, max(0, img.data[3 * i + 1] + d))
        out.data[3 * i + 2] = min(1, max(0, img.data[3 * i + 2] + d))
    }
    return out
}
