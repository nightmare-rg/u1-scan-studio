#!/usr/bin/env bash
# U1 Scan Studio setup (macOS, Apple Silicon): a private Python 3.11 environment in .venv, the packages including
# model building on the Mac's GPU, and "dist/U1 Scan Studio.app". The app starts the code in THIS folder: after moving
# the folder, delete .venv and run this again. Needs uv (brew install uv).
set -euo pipefail
APP="$(cd "$(dirname "$0")" && pwd)"; cd "$APP"
[ "$(uname -sm)" = "Darwin arm64" ] || { echo "This setup is for Macs with Apple Silicon (this is $(uname -sm))."; exit 1; }
command -v uv >/dev/null || { echo "uv is missing: brew install uv"; exit 1; }
PY="$APP/.venv/bin/python"
# 2026-12-28 (issue #9): 3.11, not 3.10 as on Windows and Linux: the newest PyObjC (the app window) for 3.10 is 12.2.2,
# and the window did not open on macOS 27 until the reporter switched to 3.11 (PyObjC 13). An older .venv is replaced
[ -x "$PY" ] && ! "$PY" -c "import sys; sys.exit(sys.version_info[:2] != (3, 11))" 2>/dev/null && { echo "Replacing the Python $("$PY" -c "import sys; print(sys.version.split()[0])" 2>/dev/null) environment with 3.11"; rm -rf .venv; }
[ -x "$PY" ] || uv venv .venv --python 3.11 --managed-python
uv pip install --python "$PY" -r requirements.txt -r requirements-gpu-mac.txt -r requirements-cloud.txt
"$PY" tools/gpu.py

B="$APP/dist/U1 Scan Studio.app/Contents"; mkdir -p "$B/MacOS" "$B/Resources"
VER="$("$PY" -c 'import sys; sys.path.insert(0, "app"); import version; print(version.VERSION)')"
SET="$(mktemp -d)/icon.iconset"; mkdir "$SET"
for s in 16 32 128 256; do
  sips -z $s $s app/static/icon-512.png --out "$SET/icon_${s}x$s.png" >/dev/null
  sips -z $((s * 2)) $((s * 2)) app/static/icon-512.png --out "$SET/icon_${s}x$s@2x.png" >/dev/null
done
iconutil -c icns "$SET" -o "$B/Resources/icon.icns"
cat > "$B/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>U1 Scan Studio</string>
<key>CFBundleIdentifier</key><string>local.u1scanstudio</string>
<key>CFBundleExecutable</key><string>u1-scan-studio</string>
<key>CFBundleIconFile</key><string>icon</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>$VER</string>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSLocalNetworkUsageDescription</key><string>U1 Scan Studio talks to your Snapmaker U1 on the local network.</string>
<key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
</dict></plist>
EOF
{ echo '#!/bin/bash'; printf 'APP=%q\n' "$APP"; cat <<'EOF'
LOGS="${XDG_DATA_HOME:-$HOME/.local/share}/u1-scan-studio/logs"; mkdir -p "$LOGS"
cd "$APP" && exec "$APP/.venv/bin/python" app/desktop.py "$@" >>"$LOGS/desktop.log" 2>&1
EOF
} > "$B/MacOS/u1-scan-studio"
chmod +x "$B/MacOS/u1-scan-studio"
codesign --force --sign - "$APP/dist/U1 Scan Studio.app"
echo "Done: $APP/dist/U1 Scan Studio.app"
