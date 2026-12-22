#!/bin/zsh
set -euo pipefail
here=${0:A:h}
if (( $# < 1 || $# > 2 )); then
  print -u2 "Usage: $0 <praxis native tar.gz> [browser companion archive]"
  exit 2
fi
runtime=${1:A}
companion=""
if (( $# == 2 )); then companion=${2:A}; fi
verify() {
  local file="$1"
  (cd "${file:h}" && /usr/bin/shasum -a 256 -c "${file:t}.sha256")
}
verify "$runtime"
if [[ -n "$companion" ]]; then verify "$companion"; fi
mkdir -p "$here/.build" "$here/Release"
staging="$(/usr/bin/mktemp -d "$here/.build/assemble.XXXXXXXX")"
trap '/bin/rm -rf "$staging"' EXIT
app="$staging/Praxis Workbench.app"
contents="$app/Contents"
resources="$contents/Resources"
mkdir -p "$contents/MacOS" "$resources/web" "$resources/companion"
for file in index.html style.css boot.js scenarios.js live.js settings.js workbench.js; do
  cp "$here/web/$file" "$resources/web/$file"
done
cp "$here/runtime/bridge.py" "$here/runtime/settings.py" "$here/runtime/attachment_import.py" "$resources/"
/usr/bin/tar -xzf "$runtime" -C "$resources"
if [[ -n "$companion" ]]; then cp "$companion" "$resources/companion/"; fi
test -x "$resources/praxis/bin/agent"
binary="$contents/MacOS/PraxisWorkbench"
arch="$(/usr/bin/uname -m)"
/usr/bin/swiftc -target "$arch-apple-macosx13.0" -module-cache-path "$here/.build/SwiftModuleCache" -O \
  -framework AppKit -framework WebKit -framework Vision -framework ImageIO \
  "$here/App.swift" "$here/RuntimeProcess.swift" -o "$binary"
iconset="$staging/Praxis.iconset"
mkdir "$iconset"
"$binary" --render-icon "$staging/icon.png"
for size in 16 32 128 256 512; do
  /usr/bin/sips -z "$size" "$size" "$staging/icon.png" --out "$iconset/icon_${size}x${size}.png" >/dev/null
  /usr/bin/sips -z "$((size * 2))" "$((size * 2))" "$staging/icon.png" --out "$iconset/icon_${size}x${size}@2x.png" >/dev/null
done
/usr/bin/iconutil -c icns "$iconset" -o "$resources/Praxis.icns"
cat > "$contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleExecutable</key><string>PraxisWorkbench</string>
  <key>CFBundleIdentifier</key><string>local.praxis.workbench</string>
  <key>CFBundleName</key><string>Praxis Workbench</string>
  <key>CFBundleIconFile</key><string>Praxis</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.6.9</string>
  <key>CFBundleVersion</key><string>16</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>PraxisLiveMode</key><true/>
</dict></plist>
PLIST
/usr/bin/codesign --force --sign - "$app"
"$resources/praxis/bin/agent" --help >/dev/null
/usr/bin/codesign --verify --strict "$app"
release="$here/Release/Praxis Workbench.app"
previous="$here/.build/Previous Praxis Workbench.app"
saved="$staging/Previous Praxis Workbench.app"
if [[ -e "$release" ]]; then
  mv "$release" "$saved"
fi
if ! mv "$app" "$release"; then
  if [[ -e "$saved" ]] && ! mv "$saved" "$release"; then
    trap - EXIT
    print -u2 "Could not restore the previous app. It is available at $saved."
  fi
  exit 1
fi
if [[ -e "$saved" ]]; then
  if [[ -e "$previous" || -L "$previous" ]]; then
    mv "$previous" "$staging/retired-backup"
  fi
  mv "$saved" "$previous"
fi
print -r -- "$release"
