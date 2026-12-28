#!/bin/zsh
set -euo pipefail
binary=$1
resources=$2
staging="$(mktemp -d "${TMPDIR:-/tmp}/praxis-icon.XXXXXXXX")"
trap '/bin/rm -rf "$staging"' EXIT
iconset="$staging/Praxis.iconset"
mkdir "$iconset"
"$binary" --render-icon "$staging/icon.png"
for size in 16 32 128 256 512; do
  /usr/bin/sips -z "$size" "$size" "$staging/icon.png" --out "$iconset/icon_${size}x${size}.png" >/dev/null
  /usr/bin/sips -z "$((size * 2))" "$((size * 2))" "$staging/icon.png" --out "$iconset/icon_${size}x${size}@2x.png" >/dev/null
done
/usr/bin/iconutil -c icns "$iconset" -o "$resources/Praxis.icns"
