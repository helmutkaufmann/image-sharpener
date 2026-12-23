#!/usr/bin/env python3
"""refocus.py - sharpen slightly out-of-focus photos (no AI model, no downloads).

Method: Richardson-Lucy deconvolution with total-variation regularisation
(RL-TV), applied to the luminance channel only so colours stay untouched.
The blur is modelled as a Gaussian of radius SIGMA pixels.  Real defocus is
closer to a disc, so --psf disc is also offered.

Usage:
    python refocus.py photo.jpg                    # sigma 1.5, writes photo_sharp.jpg
    python refocus.py photo.jpg --sigma 2.2
    python refocus.py photo.jpg --sweep            # contact sheet of several sigmas
    python refocus.py photo.jpg --psf disc --sigma 2.5 --iterations 40

Tip: start with --sweep, pick the sigma that looks best (before ringing or
noise appears), then run again with that --sigma.

Dependencies: numpy, scipy, pillow, tifffile, opencv-python-headless
(+ imagecodecs for compressed TIFF); all have native Apple Silicon wheels.

16-bit: TIFF and PNG inputs keep their bit depth (override with --bits 8|16).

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
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import fftconvolve

from imageio16 import ShowLicense, read_image, write_image


# ---------------------------------------------------------------- PSF ------

def make_psf(kind: str, sigma: float) -> np.ndarray:
    """Return a normalised, odd-sized blur kernel."""
    radius = max(1, int(np.ceil(sigma * 3)))
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float64)
    r2 = x * x + y * y
    if kind == "gauss":
        psf = np.exp(-r2 / (2.0 * sigma * sigma))
    elif kind == "disc":
        # Anti-aliased disc of radius sigma*1.6 (a typical lens-defocus shape).
        rad = sigma * 1.6
        psf = np.clip(rad + 0.5 - np.sqrt(r2), 0.0, 1.0)
    else:
        raise ValueError(f"unknown psf kind: {kind}")
    return psf / psf.sum()


# ------------------------------------------------------------ RL-TV --------

def _grad(u):
    gx = np.roll(u, -1, axis=1) - u
    gy = np.roll(u, -1, axis=0) - u
    return gx, gy


def _div(px, py):
    return (px - np.roll(px, 1, axis=1)) + (py - np.roll(py, 1, axis=0))


def rl_tv(img: np.ndarray, psf: np.ndarray, iterations: int, tv: float) -> np.ndarray:
    """Richardson-Lucy with total-variation regularisation (Dey et al. 2006).

    img: 2-D float array in [0, 1].  Returns an array of the same shape.
    """
    eps = 1e-6
    pad = psf.shape[0]
    work = np.pad(img, pad, mode="reflect")        # avoids edge ringing
    psf_flip = psf[::-1, ::-1]
    u = work.copy()
    for _ in range(iterations):
        est = fftconvolve(u, psf, mode="same")
        ratio = work / np.maximum(est, eps)
        corr = fftconvolve(ratio, psf_flip, mode="same")
        if tv > 0:
            gx, gy = _grad(u)
            norm = np.sqrt(gx * gx + gy * gy) + eps
            reg = 1.0 - tv * _div(gx / norm, gy / norm)
            u = u * corr / np.maximum(reg, 0.5)
        else:
            u = u * corr
        np.clip(u, 0.0, 1.0, out=u)
    return u[pad:-pad, pad:-pad]


# ----------------------------------------------------------- image work ----

def sharpen_array(rgb: np.ndarray, sigma: float, psf_kind: str,
                  iterations: int, tv: float) -> np.ndarray:
    """Deconvolve only the luminance; colour differences stay as they were.

    rgb: float32 (H, W, 3) in 0..1.  Adding the change in luma to all three
    channels is the same as editing Y with Cb/Cr fixed.
    """
    y = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    y_new = rl_tv(y.astype(np.float64), make_psf(psf_kind, sigma), iterations, tv)
    out = rgb + (y_new - y).astype(np.float32)[..., None]
    return np.clip(out, 0.0, 1.0)


def contact_sheet(rgb: np.ndarray, sigmas, args) -> Image.Image:
    """Crop the centre of the image and show original + several sigmas (8-bit)."""
    h, w = rgb.shape[:2]
    cw, ch = min(w, 600), min(h, 600)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    crop = rgb[y0:y0 + ch, x0:x0 + cw]

    def pil(a):
        return Image.fromarray(np.uint8(np.rint(np.clip(a, 0, 1) * 255)))

    tiles = [("original", pil(crop))]
    for s in sigmas:
        tiles.append((f"sigma {s:g}",
                      pil(sharpen_array(crop, s, args.psf, args.iterations, args.tv))))
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cw, rows * (ch + 20)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (label, tile) in enumerate(tiles):
        x, y = (i % cols) * cw, (i // cols) * (ch + 20)
        sheet.paste(tile, (x, y + 20))
        d.text((x + 6, y + 4), label, fill="black")
    return sheet


# ---------------------------------------------------------------- main -----

def main(argv=None):
    p = argparse.ArgumentParser(description="Sharpen slightly out-of-focus photos.")
    p.add_argument("--license", action=ShowLicense)
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, help="default: <input>_sharp.<ext>")
    p.add_argument("--sigma", type=float, default=1.5,
                   help="blur radius in pixels (default 1.5; bigger = stronger)")
    p.add_argument("--psf", choices=["gauss", "disc"], default="gauss")
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--tv", type=float, default=0.002,
                   help="regularisation, suppresses noise/ringing (0 = off)")
    p.add_argument("--bits", type=int, choices=[8, 16], default=None,
                   help="output bit depth (default: same as the input; 16 needs TIFF or PNG)")
    p.add_argument("--sweep", action="store_true",
                   help="write a contact sheet of several sigmas instead")
    args = p.parse_args(argv)

    if not args.input.exists():
        sys.exit(f"not found: {args.input}")
    if args.sigma <= 0:
        sys.exit("--sigma must be > 0")

    rgb, info = read_image(args.input)
    bits = args.bits or info["bits"]
    print(f"input: {rgb.shape[1]}x{rgb.shape[0]}, {info['bits']}-bit")

    if args.sweep:
        out = args.output or args.input.with_name(args.input.stem + "_sweep.jpg")
        write_image(out, np.asarray(contact_sheet(rgb, [0.8, 1.2, 1.6, 2.0, 2.6], args),
                                    dtype=np.float32) / 255.0, 8, {})
    else:
        out = args.output or args.input.with_name(
            args.input.stem + "_sharp" + args.input.suffix)
        res = sharpen_array(rgb, args.sigma, args.psf, args.iterations, args.tv)
        write_image(out, res, bits, info)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
