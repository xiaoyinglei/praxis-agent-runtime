#!/bin/zsh
# Shared by build.sh, Xcode and the opt-in acceptance app.
set -euo pipefail
here=${0:A:h}
resources=${1:A}
runtime=${2:-"$here/../dist/native/praxis-darwin-$(uname -m).tar.gz"}
companion=${3:-}
verify() {
  local file=${1:A}
  [[ -f "$file" && -f "$file.sha256" ]] || { print -u2 "Missing archive or checksum: $file"; exit 1; }
  local expected="$(awk 'NR == 1 { print $1 }' "$file.sha256")"
  local actual="$(shasum -a 256 "$file" | awk '{ print $1 }')"
  [[ -n "$expected" && "$actual" == "$expected" ]] || { print -u2 "Invalid checksum: $file"; exit 1; }
}
verify "$runtime"
if [[ -n "$companion" ]]; then verify "$companion"; fi
[[ "$resources" == */Contents/Resources ]] || exit 2
mkdir -p "$resources"
staging="$(mktemp -d "$resources/stage.XXXXXXXX")"
trap '/bin/rm -rf "$staging"' EXIT
/usr/bin/tar -xzf "$runtime" -C "$staging"
test -x "$staging/praxis/bin/agent"
mkdir "$staging/companion"
if [[ -n "$companion" ]]; then cp "$companion" "$staging/companion/"; fi
for name in praxis companion; do
  if [[ -e "$resources/$name" ]]; then mv "$resources/$name" "$staging/old-$name"; fi
  mv "$staging/$name" "$resources/"
done
cp "$here"/runtime/{bridge,settings,attachment_import,workspace_actions}.py "$resources/"
