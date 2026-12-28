#!/bin/zsh
# Package the already-built local application for Finder installation.
set -euo pipefail
here=${0:A:h}
app="$here/Release/Praxis Workbench.app"
/usr/bin/codesign --verify --strict "$app"
version="$(/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "$app/Contents/Info.plist")"
arch="$(/usr/bin/uname -m)"
name="Praxis-Workbench-$version-macOS-$arch.dmg"
work="$(mktemp -d "$here/.build/dmg.XXXXXXXX")"
trap '/bin/rm -rf "$work"' EXIT
mkdir "$work/image"
/usr/bin/ditto "$app" "$work/image/Praxis Workbench.app"
/bin/ln -s /Applications "$work/image/Applications"
/bin/cp "$here/Install.zh-Hans.txt" "$work/image/安装与快速开始.txt"
/usr/bin/hdiutil create -srcfolder "$work/image" -volname "Praxis Workbench" \
  -fs HFS+ -format UDZO "$work/$name"
/usr/bin/hdiutil verify "$work/$name"
(cd "$work" && /usr/bin/shasum -a 256 "$name" > "$name.sha256")
/bin/mv "$work/$name" "$work/$name.sha256" "$here/Release/"
print -r -- "$here/Release/$name"
