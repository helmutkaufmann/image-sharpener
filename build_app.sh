#!/bin/bash
# build_app.sh - build Sharpener.app (Swift + MLX) with the model weights inside.
# Copyright (c) 2026, Helmut Kaufmann <software@mercator.li> - BSD-3-Clause, see LICENSE
# Needs: Xcode with the Metal Toolchain (xcodebuild -downloadComponent MetalToolchain).
# Usage: ./build_app.sh [--install]     (--install copies the app to /Applications)
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
./bump_version.sh >/dev/null            # sync Version.swift from VERSION
VERSION=$(tr -d " \n" < VERSION)
WEIGHTS="$ROOT/models/RealESRGAN_x4plus.safetensors"
PTH="$ROOT/models/RealESRGAN_x4plus.pth"
PY="$ROOT/.venv/bin/python"

if [ ! -f "$WEIGHTS" ]; then
  [ -f "$PTH" ] || { echo "missing $PTH - download it from https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0" >&2; exit 1; }
  echo "converting weights..."
  "$PY" convert_weights.py "$PTH" "$WEIGHTS"
fi

echo "building..."
( cd swift && xcodebuild -scheme SharpenerApp -configuration Release \
    -destination 'platform=macOS,arch=arm64' -derivedDataPath build -skipMacroValidation build 2>&1 \
    | grep -E "error:|BUILD" | grep -v "Symbol not found\|CoreSimulator" || true )
PRODUCTS="$ROOT/swift/build/Build/Products/Release"
[ -x "$PRODUCTS/SharpenerApp" ] || { echo "build failed" >&2; exit 1; }

APP="$ROOT/Sharpener.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$PRODUCTS/SharpenerApp" "$APP/Contents/MacOS/Sharpener"
cp -R "$PRODUCTS/mlx-swift_Cmlx.bundle" "$APP/Contents/Resources/"
cp "$WEIGHTS" "$APP/Contents/Resources/"
cp LICENSE THIRD_PARTY_NOTICES.md Sharpener.icns "$APP/Contents/Resources/"
cat > "$APP/Contents/Info.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
 <key>CFBundleName</key><string>Sharpener</string>
 <key>CFBundleDisplayName</key><string>Sharpener</string>
 <key>CFBundleIdentifier</key><string>li.mercator.sharpener</string>
 <key>CFBundleIconFile</key><string>Sharpener</string>
 <key>CFBundleExecutable</key><string>Sharpener</string>
 <key>CFBundlePackageType</key><string>APPL</string>
 <key>CFBundleShortVersionString</key><string>$VERSION</string>
 <key>CFBundleVersion</key><string>$VERSION</string>
 <key>LSMinimumSystemVersion</key><string>14.0</string>
 <key>NSHighResolutionCapable</key><true/>
 <key>NSHumanReadableCopyright</key><string>Copyright (c) 2026, Helmut Kaufmann</string>
</dict></plist>
PL

# Ad-hoc signature (runs on this Mac). Set SIGN_ID to your "Apple Development: ..." identity to use it.
codesign --force --deep --sign "${SIGN_ID:--}" "$APP"
echo "built: $APP ($(du -sh "$APP" | cut -f1))"

if [ "${1:-}" = "--install" ]; then
  rm -rf /Applications/Sharpener.app
  cp -R "$APP" /Applications/
  echo "installed: /Applications/Sharpener.app"
fi
