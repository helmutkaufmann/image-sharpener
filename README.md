# Image Sharpener

A native macOS app that sharpens slightly out-of-focus photos on Apple Silicon.
It runs entirely on your Mac's GPU (Apple's [MLX](https://github.com/ml-explore/mlx-swift)),
needs no Python, and never uploads anything.

![Image Sharpener](docs/screenshot.png)

*(The screenshot uses synthetic demo images.)*

## Features

* **Two methods:** AI sharpening with the Real-ESRGAN x4plus network, or classic
  Richardson-Lucy deblurring with total-variation regularisation (set the blur radius).
* **Many images at once:** drag in or add files, see thumbnails, tick the ones
  you want, sharpen one, the ticked ones, or all.
* **Resize before sharpening:** by percent or pixels on the long side.
* **Output your way:** TIFF, PNG, JPEG, HEIF (HEIC) or WebP; 8 or 16 bit
  (TIFF/PNG); quality 1-100 for JPEG/HEIF/WebP (WebP 100 = lossless);
  lossless TIFF compression. The quality slider appears only for formats that
  have one; defaults per file type (80) are set in Settings and used for
  "Same as original"; "Save automatically"; save next to the originals
  or into one folder. Existing files are never overwritten.
* **Careful with your pictures:** 16-bit TIFF/PNG in and out, ICC profile, DPI and
  orientation kept, black-and-white images stay exactly grey.
* **Tunable:** Settings (⌘,) for precision (float32 default, float16 about 24 %
  faster) and tile size 128-2048 (larger tiles: fewer seams, much more memory).

## Build and install

You need a Mac with Apple Silicon, Xcode, and its Metal Toolchain
(`xcodebuild -downloadComponent MetalToolchain`).

```bash
git clone https://github.com/helmutkaufmann/image-sharpener.git
cd image-sharpener
python3 -m venv .venv && .venv/bin/pip install torch numpy pillow   # only to convert the model, once
mkdir -p models && curl -L -o models/RealESRGAN_x4plus.pth \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
./build_app.sh --install     # builds Sharpener.app and copies it to /Applications
```

`build_app.sh` converts the model weights to MLX format, bundles them, and
ad-hoc signs the app (set `SIGN_ID` to use your own identity). The first build
downloads the Swift packages (mlx-swift, libwebp). Without `--install` the app
is left in the project folder. After rebuilding, quit and reopen the app.

You can also start the app with files: `Sharpener.app/Contents/MacOS/Sharpener a.tif b.jpg`.

## Command line (optional)

The same engine is available as a command-line tool.

```bash
cd swift
xcodebuild -scheme sharpener -configuration Release -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath build -skipMacroValidation build
cd .. && swift/build/Build/Products/Release/sharpener ai photo.tif     # run from the project folder
```

`sharpener classic|ai <input> [-o out]`. Output defaults to `<name>_sharp.<ext>` (classic)
or `<name>_ai.<ext>` (AI) next to the input. Options:

| Option | Mode | Meaning | Default |
|---|---|---|---|
| `--sigma N` | classic | Radius of the blur to undo, in pixels. Raise it for blurrier photos; too high gives halos. | 1.5 |
| `--psf gauss\|disc` | classic | Shape of that blur: `gauss` = soft lens blur, `disc` = out-of-focus disc (bokeh). | gauss |
| `--iterations N` | classic | Deconvolution passes. More = sharper but slower and noisier. | 30 |
| `--tv N` | classic | Noise suppression (total-variation weight). Higher = smoother, less ringing, less detail. | 0.002 |
| `--strength N` | AI | How much of the AI result to mix into the original, 0-3. 1 = the AI result, below 1 = gentler, above 1 = exaggerated. | 1 |
| `--keep-scale` | AI | Keep the AI network's native 4x enlargement instead of scaling back to the input size. | off |
| `--tile N` | AI | Tile size in pixels. Larger = fewer seams but much more memory. | 384 |
| `--precision float16\|bfloat16\|float32` | AI | Number format: float16 is about 24 % faster, float32 is the most exact. | float32 |
| `--weights FILE` | AI | Model weights (`.safetensors`) if not in `models/`. | models/RealESRGAN_x4plus.safetensors |
| `--keep-rgb` | AI | Process R, G, B separately; otherwise black-and-white images stay exactly grey. | off |
| `--resize 50%\|3000` | both | Resize first: by percent, or to this many pixels on the long side. | off |
| `--format tiff\|png\|jpg\|heic\|webp` | both | Output format. | same as input |
| `--bits 8\|16` | both | Bit depth (16 only for TIFF/PNG). | same as input |
| `--quality 1-100` | both | JPEG/HEIF/WebP quality; WebP 100 = lossless. | 80 |
| `--tiff-compression none\|deflate` | both | Lossless TIFF compression. | deflate |
| `--version`, `--license` | | Print the version / the licence. | |

The app offers these too (blur shape, passes and noise suppression under "Advanced" for Classic; "Keep 4× enlargement" for AI), except `--weights`: the app bundles its model.

## Python reference tools

`refocus.py` (classic) and `refocus_ai.py` (Real-ESRGAN on PyTorch/MPS) are the
original Python versions, kept for reference; the Swift version reproduces their
results (classic: 0.002 % mean difference; AI: 0.2 %).

```bash
.venv/bin/pip install numpy scipy pillow tifffile imagecodecs opencv-python-headless torch
.venv/bin/python refocus.py photo.tif --sweep          # contact sheet of blur radii
.venv/bin/python refocus_ai.py photo.tif               # -> photo_ai.tif (downloads the model on first use)
```

## Versioning

The version lives in `VERSION` (currently 00.90.00) and is shown in the app's About window
and by `sharpener --version`. Use `./push.sh` instead of `git push`: from the second push on
it increases the last digits (00.90.00 → 00.90.01 → …), commits, tags `v<version>` and pushes.

## Licence

Copyright (c) 2026, Helmut Kaufmann <software@mercator.li>, released under the
**BSD 3-Clause licence** (see [LICENSE](LICENSE)). The AI model weights come from
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (also BSD-3-Clause) and are not
part of this repository. Dependencies keep their own licences; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
