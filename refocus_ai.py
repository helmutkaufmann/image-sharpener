#!/usr/bin/env python3
"""refocus_ai.py - AI sharpening for Apple Silicon (PyTorch + Metal/MPS).

Runs the RRDBNet network used by Real-ESRGAN "x4plus": the image is enhanced
4x, then (by default) scaled back down to its original size, which gives a
sharper picture at the same resolution.  Use --keep-scale to keep the 4x size.

This file contains only the network *code* (BSD-3-Clause, see below).  The model
*weights* are a separate download with their own copyright holders (Real-ESRGAN,
BSD-3-Clause, https://github.com/xinntao/Real-ESRGAN); keep their notice if you
redistribute them.

Setup:
    .venv/bin/pip install torch numpy pillow
    # the model weights (RealESRGAN_x4plus.pth, about 64 MB) are downloaded
    # automatically into ./models/ on the first run (see --no-download)
    # (also: tifffile, opencv-python-headless; see imageio16.py)

Usage:
    python refocus_ai.py portrait.jpg
    python refocus_ai.py portrait.jpg --strength 0.7      # blend with original
    python refocus_ai.py portrait.jpg --keep-scale        # 4x larger output
    python refocus_ai.py portrait.jpg --weights path/to/RealESRGAN_x4plus.pth

AI sharpening invents plausible detail; do not use it where fidelity matters.

------------------------------------------------------------------------
BSD 3-Clause License

Copyright (c) 2026, Helmut Kaufmann <software@mercator.li>
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
------------------------------------------------------------------------
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from imageio16 import ShowLicense, is_grey, read_image, write_image

SCALE = 4
DEFAULT_WEIGHTS = Path(__file__).with_name("models") / "RealESRGAN_x4plus.pth"
WEIGHTS_URL = ("https://github.com/xinntao/Real-ESRGAN/releases/download/"
               "v0.1.0/RealESRGAN_x4plus.pth")
WEIGHTS_SHA256 = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"


# ------------------------------------------------------- network ----------
# Layer names match the published RealESRGAN_x4plus weights.

class ResidualDenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.act(self.conv1(x))
        x2 = self.act(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.act(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.act(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(nf, gc)
        self.rdb2 = ResidualDenseBlock(nf, gc)
        self.rdb3 = ResidualDenseBlock(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, nf=64, nb=23, gc=32):
        super().__init__()
        self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.act(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.act(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.act(self.conv_hr(feat)))


# ------------------------------------------------------- inference --------

def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def download_weights(dest: Path):
    """Fetch the Real-ESRGAN weights (about 64 MB) and verify their SHA-256."""
    print(f"model weights not found, downloading to {dest}\n"
          f"  from {WEIGHTS_URL}\n"
          "  (Real-ESRGAN, BSD-3-Clause licence; weights are a separate download)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    sha = hashlib.sha256()
    try:
        with urllib.request.urlopen(WEIGHTS_URL, timeout=60) as resp, open(tmp, "wb") as f:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                sha.update(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        print()
        if sha.hexdigest() != WEIGHTS_SHA256:
            raise RuntimeError("checksum mismatch - the download is corrupt or has changed")
        tmp.replace(dest)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        sys.exit(f"download failed: {exc}\n"
                 f"Download it yourself from {WEIGHTS_URL} and put it at {dest}")


def load_model(weights: Path, device: torch.device, allow_download: bool = True) -> RRDBNet:
    if not weights.exists():
        if allow_download and weights.resolve() == DEFAULT_WEIGHTS.resolve():
            download_weights(weights)
        else:
            sys.exit(f"weights not found: {weights}\n"
                     f"Download them from {WEIGHTS_URL}\n"
                     "or run without --no-download / --weights to fetch them automatically")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    for key in ("params_ema", "params"):
        if key in state:
            state = state[key]
            break
    model = RRDBNet()
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


@torch.no_grad()
def enhance_tiled(model, img: torch.Tensor, tile: int, pad: int = 16) -> torch.Tensor:
    """img: (1,3,H,W) in [0,1] on the model's device -> (1,3,4H,4W) on CPU."""
    _, _, h, w = img.shape
    out = torch.zeros(1, 3, h * SCALE, w * SCALE)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
            yb, xb = min(y1 + pad, h), min(x1 + pad, w)
            res = model(img[:, :, ya:yb, xa:xb]).float().cpu()
            ty, tx = (y0 - ya) * SCALE, (x0 - xa) * SCALE
            out[:, :, y0 * SCALE:y1 * SCALE, x0 * SCALE:x1 * SCALE] = \
                res[:, :, ty:ty + (y1 - y0) * SCALE, tx:tx + (x1 - x0) * SCALE]
    return out.clamp_(0, 1)


def to_tensor(arr: np.ndarray, device) -> torch.Tensor:
    """float32 (H, W, 3) in 0..1 -> (1, 3, H, W)"""
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0).to(device)


def to_array(t: torch.Tensor) -> np.ndarray:
    return t.squeeze(0).permute(1, 2, 0).numpy()


# ---------------------------------------------------------------- main -----

def main(argv=None):
    p = argparse.ArgumentParser(description="AI sharpening (Real-ESRGAN network, MPS).")
    p.add_argument("--license", action=ShowLicense)
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, help="default: <input>_ai.<ext>")
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--strength", type=float, default=1.0,
                   help="0 = original, 1 = full AI result (default 1), "
                        "above 1 exaggerates the change (max 3)")
    p.add_argument("--keep-scale", action="store_true",
                   help="keep the 4x enlarged result instead of resizing back")
    p.add_argument("--tile", type=int, default=256,
                   help="tile size in pixels; lower it if memory runs out")
    p.add_argument("--cpu", action="store_true", help="do not use the GPU")
    p.add_argument("--no-download", action="store_true",
                   help="never download the model weights automatically")
    p.add_argument("--keep-rgb", action="store_true",
                   help="process the three channels separately even for a black-and-white "
                        "image (default: grey images stay exactly grey, R=G=B)")
    p.add_argument("--bits", type=int, choices=[8, 16], default=None,
                   help="output bit depth (default: same as the input; 16 needs TIFF or PNG)")
    args = p.parse_args(argv)

    if not args.input.exists():
        sys.exit(f"not found: {args.input}")
    if not 0.0 <= args.strength <= 3.0:
        sys.exit("--strength must be between 0 and 3")

    arr, info = read_image(args.input)
    bits = args.bits or info["bits"]
    h, w = arr.shape[:2]
    print(f"input: {w}x{h}, {info['bits']}-bit")

    device = torch.device("cpu") if args.cpu else pick_device()
    print(f"device: {device}")
    model = load_model(args.weights, device, not args.no_download)

    grey = (not args.keep_rgb) and is_grey(arr)
    if grey:
        print("input is black-and-white (R=G=B): keeping it exactly grey (--keep-rgb to disable)")
        arr = np.repeat(arr.mean(axis=2, keepdims=True), 3, axis=2)

    def make_grey(x):
        return np.repeat(x.mean(axis=2, keepdims=True), 3, axis=2) if grey else x

    big = enhance_tiled(model, to_tensor(arr, device), args.tile)     # (1,3,4H,4W), float
    if args.keep_scale:
        result = make_grey(to_array(big))
        info = {**info, "resolution": None}                           # size changed
    else:
        small = F.interpolate(big, size=(h, w), mode="bicubic",
                              align_corners=False, antialias=True).clamp_(0, 1)
        result = make_grey(to_array(small))
        if args.strength != 1.0:
            result = arr + args.strength * (result - arr)             # >1 exaggerates

    out = args.output or args.input.with_name(args.input.stem + "_ai" + args.input.suffix)
    write_image(out, result, bits, info)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
