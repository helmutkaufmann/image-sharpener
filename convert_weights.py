#!/usr/bin/env python3
"""convert_weights.py - convert RealESRGAN_x4plus.pth to MLX-layout safetensors.

One-off helper for the Swift/MLX app (needs torch + numpy, nothing else):
    python convert_weights.py models/RealESRGAN_x4plus.pth models/RealESRGAN_x4plus.safetensors

Conv weights are transposed from PyTorch (O,I,H,W) to MLX (O,H,W,I).
Copyright (c) 2026, Helmut Kaufmann <software@mercator.li>  - BSD-3-Clause, see LICENSE.
The weights themselves keep the Real-ESRGAN licence (BSD-3-Clause).
"""
import json
import struct
import sys

import numpy as np
import torch


def main(src, dst):
    sd = torch.load(src, map_location="cpu", weights_only=True)
    sd = sd.get("params_ema", sd.get("params", sd))
    header, blobs, off = {}, [], 0
    for name, t in sd.items():
        a = t.float().numpy()
        if a.ndim == 4:
            a = a.transpose(0, 2, 3, 1)
        b = np.ascontiguousarray(a).tobytes()
        header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(dst, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)
    print(f"wrote {dst}: {len(header)} tensors")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
