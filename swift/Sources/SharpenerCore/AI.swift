// Copyright (c) 2026, Helmut Kaufmann <software@mercator.li> - BSD-3-Clause, see LICENSE
import Foundation
import MLX
import MLXNN

public let aiScale = 4

public enum Precision: String, CaseIterable, Identifiable {
    case float32, float16, bfloat16
    public var id: String { rawValue }
    var dtype: DType { switch self { case .float32: return .float32; case .float16: return .float16; case .bfloat16: return .bfloat16 } }
}

/// Tunable settings for the AI mode.
public struct AISettings {
    public var precision: Precision = .float32   // reference quality; float16 is ~25% faster
    public var tile = 384                         // pixels; lower if memory runs out
    public var pad = 16                           // overlap around each tile
    public var keepScale = false
    public init() {}
}

public func loadModel(weights url: URL, precision: Precision = .float32) throws -> RRDBNet {
    guard FileManager.default.fileExists(atPath: url.path) else {
        throw SharpenerError("""
            model weights not found: \(url.path)
            Convert the Real-ESRGAN weights once with:
              python convert_weights.py models/RealESRGAN_x4plus.pth models/RealESRGAN_x4plus.safetensors
            (the .pth comes from https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0, BSD-3-Clause)
            """)
    }
    let model = RRDBNet()
    let arrays = try loadArrays(url: url)
    try model.update(parameters: ModuleParameters.unflattened(arrays), verify: [.all])
    if precision != .float32 {
        let dt = precision.dtype
        model.update(parameters: model.parameters().mapValues { $0.asType(dt) })
    }
    eval(model)
    return model
}

/// Enhance 4x tile by tile, shrink each tile back by averaging 4x4 blocks (or keep 4x).
/// The GPU works on the next tile while the previous one is copied out.
public func enhanceAI(_ img: FloatImage, model: RRDBNet, settings st: AISettings = AISettings(),
                      progress: ((Double) -> Void)? = nil) -> FloatImage {
    let w = img.width, h = img.height, S = aiScale
    let tile = st.tile, pad = st.pad, keepScale = st.keepScale
    let ow = keepScale ? w * S : w, oh = keepScale ? h * S : h
    var out = [Float](repeating: 0, count: ow * oh * 3)
    let full = MLXArray(img.data, [h, w, 3]).asType(st.precision.dtype)

    struct Job { let y0, x0, y1, x1: Int }
    var jobs: [Job] = []
    for y0 in stride(from: 0, to: h, by: tile) {
        for x0 in stride(from: 0, to: w, by: tile) {
            jobs.append(Job(y0: y0, x0: x0, y1: min(y0 + tile, h), x1: min(x0 + tile, w)))
        }
    }
    func launch(_ j: Job) -> MLXArray {
        let ya = max(j.y0 - pad, 0), xa = max(j.x0 - pad, 0)
        let yb = min(j.y1 + pad, h), xb = min(j.x1 + pad, w)
        let inp = full[ya..<yb, xa..<xb, 0...].expandedDimensions(axis: 0)
        var res = model(inp)[0]
        let ty = (j.y0 - ya) * S, tx = (j.x0 - xa) * S
        let th = j.y1 - j.y0, tw = j.x1 - j.x0
        res = clip(res[ty..<(ty + th * S), tx..<(tx + tw * S), 0...].asType(.float32), min: 0, max: 1)
        if !keepScale { res = res.reshaped([th, S, tw, S, 3]).mean(axes: [1, 3]) }
        asyncEval(res)
        return res
    }
    var pending: MLXArray? = jobs.isEmpty ? nil : launch(jobs[0])
    for (k, j) in jobs.enumerated() {
        let cur = pending!
        pending = k + 1 < jobs.count ? launch(jobs[k + 1]) : nil
        let flat = cur.asArray(Float.self)
        let th = j.y1 - j.y0, tw = j.x1 - j.x0
        let rw = keepScale ? tw * S : tw, rh = keepScale ? th * S : th
        let oy = keepScale ? j.y0 * S : j.y0, ox = keepScale ? j.x0 * S : j.x0
        for r in 0..<rh {
            let dst = ((oy + r) * ow + ox) * 3, so = r * rw * 3
            for i in 0..<(rw * 3) { out[dst + i] = flat[so + i] }
        }
        progress?(Double(k + 1) / Double(jobs.count))
    }
    return FloatImage(width: ow, height: oh, data: out)
}

/// strength: 0 = original, 1 = full result, >1 exaggerates.
public func blend(original: FloatImage, result: FloatImage, strength: Float) -> FloatImage {
    var o = result
    for i in 0..<o.data.count {
        o.data[i] = min(1, max(0, original.data[i] + strength * (result.data[i] - original.data[i])))
    }
    return o
}
