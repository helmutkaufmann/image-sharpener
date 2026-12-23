"""imageio16.py - read and write 8/16-bit RGB images as float arrays.

Shared by refocus.py and refocus_ai.py.

* TIFF  : 8 and 16 bit, via tifffile.  ICC profile, resolution and orientation kept.
* PNG   : 8 and 16 bit, via OpenCV (no ICC profile is kept for 16-bit PNG).
* other : 8 bit, via Pillow (JPEG etc.).  ICC profile kept.

Images are returned as float32 arrays (H, W, 3) scaled to 0..1.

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
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ICC_TAG = 34675
ORIENTATION_TAG = 274

Image.MAX_IMAGE_PIXELS = None          # big photographs are expected

LICENSE_TEXT = 'BSD 3-Clause License\n\nCopyright (c) 2026, Helmut Kaufmann <software@mercator.li>\nAll rights reserved.\n\nRedistribution and use in source and binary forms, with or without\nmodification, are permitted provided that the following conditions are met:\n\n1. Redistributions of source code must retain the above copyright notice, this\n   list of conditions and the following disclaimer.\n\n2. Redistributions in binary form must reproduce the above copyright notice,\n   this list of conditions and the following disclaimer in the documentation\n   and/or other materials provided with the distribution.\n\n3. Neither the name of the copyright holder nor the names of its contributors\n   may be used to endorse or promote products derived from this software\n   without specific prior written permission.\n\nTHIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"\nAND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE\nIMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE\nDISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE\nFOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL\nDAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR\nSERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER\nCAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,\nOR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE\nOF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.\n'


class ShowLicense(argparse.Action):
    """argparse action for --license: print the licence and exit."""

    def __init__(self, option_strings, dest, **kw):
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS,
                         help="show the software licence and exit")

    def __call__(self, parser, namespace, values, option_string=None):
        print(LICENSE_TEXT)
        print("Note: refocus_ai.py also uses the Real-ESRGAN model weights, which are "
              "separately licensed\n(BSD-3-Clause, https://github.com/xinntao/Real-ESRGAN).")
        parser.exit()


def _is_tiff(path: Path) -> bool:
    return path.suffix.lower() in (".tif", ".tiff")


def _is_png(path: Path) -> bool:
    return path.suffix.lower() == ".png"


def _to_rgb(arr: np.ndarray) -> np.ndarray:
    """Make an (H, W, 3) array from grey, RGB or RGBA data."""
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 4:
        arr = arr[:, :, :3]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"unsupported image layout: {arr.shape}")
    return arr


def _apply_orientation(arr: np.ndarray, orientation: int) -> np.ndarray:
    ops = {
        2: lambda a: a[:, ::-1],
        3: lambda a: a[::-1, ::-1],
        4: lambda a: a[::-1, :],
        5: lambda a: np.transpose(a, (1, 0, 2)),
        6: lambda a: np.rot90(a, -1),
        7: lambda a: np.rot90(a[:, ::-1], -1),
        8: lambda a: np.rot90(a, 1),
    }
    return np.ascontiguousarray(ops[orientation](arr)) if orientation in ops else arr


def is_grey(arr: np.ndarray, tol: float = 1e-4) -> bool:
    """True if the three channels are (almost) identical, i.e. a black-and-white
    image stored as RGB.  tol is the mean channel difference, as a fraction of full scale."""
    sample = arr[::3, ::3]
    diff = np.abs(sample[..., 0] - sample[..., 1]) + np.abs(sample[..., 1] - sample[..., 2])
    return float(diff.mean()) < tol


def read_image(path: Path):
    """Return (float32 RGB array in 0..1, info dict with bits/icc/resolution)."""
    path = Path(path)
    info = {"bits": 8, "icc": None, "resolution": None}

    if _is_tiff(path):
        import tifffile
        with tifffile.TiffFile(path) as tf:
            page = tf.pages[0]
            data = page.asarray()
            tag = page.tags.get(ICC_TAG)
            if tag is not None:
                info["icc"] = bytes(tag.value)
            xres, yres = page.tags.get("XResolution"), page.tags.get("YResolution")
            if xres is not None and yres is not None:
                unit = page.tags.get("ResolutionUnit")
                info["resolution"] = (xres.value, yres.value,
                                      unit.value.name if unit is not None else "INCH")
            ori = page.tags.get(ORIENTATION_TAG)
            orientation = int(ori.value) if ori is not None else 1
        if data.dtype not in (np.uint8, np.uint16):
            raise ValueError(f"unsupported TIFF sample type: {data.dtype}")
        info["bits"] = 16 if data.dtype == np.uint16 else 8
        data = _apply_orientation(_to_rgb(data), orientation)
        return data.astype(np.float32) / (65535.0 if info["bits"] == 16 else 255.0), info

    if _is_png(path):
        import cv2
        data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if data is not None and data.dtype == np.uint16:
            data = _to_rgb(data)[:, :, ::-1]                 # BGR -> RGB
            info["bits"] = 16
            return np.ascontiguousarray(data).astype(np.float32) / 65535.0, info

    im = Image.open(path)
    info["icc"] = im.info.get("icc_profile")
    im = ImageOps.exif_transpose(im).convert("RGB")
    return np.asarray(im, dtype=np.float32) / 255.0, info


def write_image(path: Path, arr: np.ndarray, bits: int, info: dict | None = None):
    """Save a float RGB array (0..1) as 8 or 16 bit."""
    path = Path(path)
    info = info or {}
    arr = np.clip(arr, 0.0, 1.0)
    if bits == 16 and path.suffix.lower() not in (".tif", ".tiff", ".png"):
        print(f"note: {path.suffix} cannot hold 16 bits; saving 8-bit")
        bits = 8
    if bits == 16:
        data = np.uint16(np.rint(arr * 65535.0))
    else:
        data = np.uint8(np.rint(arr * 255.0))

    if _is_tiff(path):
        import tifffile
        kwargs = {"photometric": "rgb", "compression": "zlib"}
        if info.get("icc"):
            icc = info["icc"]
            kwargs["extratags"] = [(ICC_TAG, "B", len(icc), icc, True)]
        if info.get("resolution"):
            xres, yres, unit = info["resolution"]
            kwargs["resolution"] = (xres, yres)
            kwargs["resolutionunit"] = unit
        tifffile.imwrite(path, data, **kwargs)
        return
    if _is_png(path) and bits == 16:
        import cv2
        if info.get("icc"):
            print("note: 16-bit PNG output cannot keep the ICC profile; use TIFF to keep it")
        if not cv2.imwrite(str(path), np.ascontiguousarray(data[:, :, ::-1])):
            raise OSError(f"could not write {path}")
        return

    kwargs = {}
    if path.suffix.lower() in (".jpg", ".jpeg"):
        kwargs.update(quality=95, subsampling=0)
    if info.get("icc"):
        kwargs["icc_profile"] = info["icc"]
    Image.fromarray(data).save(path, **kwargs)
