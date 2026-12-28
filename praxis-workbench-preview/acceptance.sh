#!/bin/zsh
# Requires an active graphical macOS session. Uses a real, potentially billable API.
set -euo pipefail
cd "${0:A:h}"
bundle="$PWD/.build/QA.app/Contents"
mkdir -p "$bundle/MacOS"
zsh stage-runtime.sh "$bundle/Resources" "${1:-}"
sed 's/local.praxis.workbench/local.praxis.workbench.test/' Info.plist > "$bundle/Info.plist"
swiftc -target "$(uname -m)-apple-macosx13.0" -module-cache-path .build/SwiftModuleCache \
  -O -D ACCEPTANCE App.swift RuntimeProcess.swift Native/*.swift Tests/Acceptance.swift -o "$bundle/MacOS/PraxisWorkbench"
python3 Tests/acceptance.py
