// Copyright (c) 2026, Helmut Kaufmann <software@mercator.li> - BSD-3-Clause, see LICENSE
// RRDBNet as used by Real-ESRGAN x4plus, written for MLX (NHWC layout).
import Foundation
import MLX
import MLXNN

private func lrelu(_ x: MLXArray) -> MLXArray { leakyRelu(x, negativeSlope: 0.2) }

final class ResidualDenseBlock: Module {
    @ModuleInfo var conv1: Conv2d
    @ModuleInfo var conv2: Conv2d
    @ModuleInfo var conv3: Conv2d
    @ModuleInfo var conv4: Conv2d
    @ModuleInfo var conv5: Conv2d

    init(nf: Int = 64, gc: Int = 32) {
        func c(_ i: Int, _ o: Int) -> Conv2d { Conv2d(inputChannels: i, outputChannels: o, kernelSize: 3, padding: 1) }
        conv1 = c(nf, gc); conv2 = c(nf + gc, gc); conv3 = c(nf + 2 * gc, gc)
        conv4 = c(nf + 3 * gc, gc); conv5 = c(nf + 4 * gc, nf)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x1 = lrelu(conv1(x))
        let x2 = lrelu(conv2(concatenated([x, x1], axis: -1)))
        let x3 = lrelu(conv3(concatenated([x, x1, x2], axis: -1)))
        let x4 = lrelu(conv4(concatenated([x, x1, x2, x3], axis: -1)))
        let x5 = conv5(concatenated([x, x1, x2, x3, x4], axis: -1))
        return x5 * 0.2 + x
    }
}

final class RRDB: Module {
    @ModuleInfo var rdb1: ResidualDenseBlock
    @ModuleInfo var rdb2: ResidualDenseBlock
    @ModuleInfo var rdb3: ResidualDenseBlock

    init(nf: Int = 64, gc: Int = 32) {
        rdb1 = ResidualDenseBlock(nf: nf, gc: gc)
        rdb2 = ResidualDenseBlock(nf: nf, gc: gc)
        rdb3 = ResidualDenseBlock(nf: nf, gc: gc)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        rdb3(rdb2(rdb1(x))) * 0.2 + x
    }
}

public final class RRDBNet: Module {
    @ModuleInfo(key: "conv_first") var convFirst: Conv2d
    var body: [RRDB]
    @ModuleInfo(key: "conv_body") var convBody: Conv2d
    @ModuleInfo(key: "conv_up1") var convUp1: Conv2d
    @ModuleInfo(key: "conv_up2") var convUp2: Conv2d
    @ModuleInfo(key: "conv_hr") var convHr: Conv2d
    @ModuleInfo(key: "conv_last") var convLast: Conv2d

    public override init() {
        func c(_ i: Int, _ o: Int) -> Conv2d { Conv2d(inputChannels: i, outputChannels: o, kernelSize: 3, padding: 1) }
        _convFirst.wrappedValue = c(3, 64)
        body = (0..<23).map { _ in RRDB() }
        _convBody.wrappedValue = c(64, 64)
        _convUp1.wrappedValue = c(64, 64)
        _convUp2.wrappedValue = c(64, 64)
        _convHr.wrappedValue = c(64, 64)
        _convLast.wrappedValue = c(64, 3)
        super.init()
    }

    private func up(_ x: MLXArray) -> MLXArray {      // nearest-neighbour x2
        repeated(repeated(x, count: 2, axis: 1), count: 2, axis: 2)
    }

    /// x: (B, H, W, 3) in 0...1  ->  (B, 4H, 4W, 3)
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let feat = convFirst(x)
        var t = feat
        for b in body { t = b(t) }
        var f = feat + convBody(t)
        f = lrelu(convUp1(up(f)))
        f = lrelu(convUp2(up(f)))
        return convLast(lrelu(convHr(f)))
    }
}
