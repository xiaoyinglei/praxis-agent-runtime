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
mkdir -p "$here/.build" "$here/Release"
staging="$(/usr/bin/mktemp -d "$here/.build/assemble.XXXXXXXX")"
trap '/bin/rm -rf "$staging"' EXIT
app="$staging/Praxis Workbench.app"
contents="$app/Contents"
resources="$contents/Resources"
mkdir -p "$contents/MacOS"
zsh "$here/stage-runtime.sh" "$resources" "$runtime" "$companion"
cp "$here/Info.plist" "$contents/Info.plist"
binary="$contents/MacOS/PraxisWorkbench"
arch="$(/usr/bin/uname -m)"
/usr/bin/swiftc -target "$arch-apple-macosx13.0" -module-cache-path "$here/.build/SwiftModuleCache" -O \
  -framework AppKit -framework SwiftUI -framework Vision -framework ImageIO \
  "$here/App.swift" "$here/RuntimeProcess.swift" "$here"/Native/*.swift -o "$binary"
zsh "$here/make-icon.sh" "$binary" "$resources"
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
