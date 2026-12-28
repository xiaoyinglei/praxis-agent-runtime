#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
mkdir -p .build
swiftc -target "$(uname -m)-apple-macosx13.0" -module-cache-path .build/SwiftModuleCache \
  RuntimeProcess.swift Native/*.swift Tests/NativeTests.swift Tests/PreferencesTests.swift -o .build/NativeTests
.build/NativeTests
