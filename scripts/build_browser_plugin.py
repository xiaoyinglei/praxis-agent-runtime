#!/usr/bin/env python3
"""Build the optional macOS browser companion using UV and npm lockfiles."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

_ROOT = Path(__file__).resolve().parents[1]
_NODE_INPUTS = _ROOT / "scripts" / "browser_companion"


def _write_requirements(output: Path) -> None:
    locked = tomllib.loads((_ROOT / "uv.lock").read_text(encoding="utf-8"))
    requirements: dict[str, str] = {}
    pending = ["playwright"]
    while pending:
        name = pending.pop()
        if name in requirements:
            continue
        matches = [package for package in locked["package"] if package["name"] == name]
        if len(matches) != 1 or not matches[0].get("wheels"):
            raise ValueError(f"Browser companion requires one locked binary distribution for {name}")
        package = matches[0]
        hashes = " ".join(f"--hash={wheel['hash']}" for wheel in package["wheels"])
        requirements[name] = f"{name}=={package['version']} {hashes}"
        pending.extend(dependency["name"] for dependency in package.get("dependencies", ()))
    output.write_text("\n".join(requirements.values()) + "\n", encoding="utf-8")


def _stage_dependencies(work: Path, *, offline: bool) -> Path:
    requirements = work / "requirements.txt"
    _write_requirements(requirements)
    site_packages = work / "site-packages"
    python_install = [
        "uv", "pip", "install", "--python", sys.executable, "--target", str(site_packages),
        "--no-deps", "--only-binary", ":all:", "--require-hashes", "--link-mode", "copy",
        "--requirements", str(requirements),
    ]
    if offline:
        python_install.append("--offline")
    subprocess.run(python_install, cwd=_ROOT, check=True)
    # The upstream Python Playwright command has an absolute build-time shebang.
    shutil.rmtree(site_packages / "bin", ignore_errors=True)
    for hidden in site_packages.glob(".*"):
        if hidden.is_file():
            hidden.unlink()

    npm_work = work / "npm"
    shutil.copytree(_NODE_INPUTS, npm_work)
    npm_install = ["npm", "ci", "--omit=dev", "--ignore-scripts", "--no-audit", "--no-fund", "--no-bin-links"]
    if offline:
        npm_install.append("--offline")
    subprocess.run(npm_install, cwd=npm_work, check=True)
    node_modules = site_packages / "node_modules"
    (npm_work / "node_modules").rename(node_modules)
    (node_modules / ".package-lock.json").unlink(missing_ok=True)

    subprocess.run(
        [sys.executable, "-I", "-B", "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); import greenlet, pyee, playwright.async_api",
         str(site_packages)],
        check=True,
    )
    subprocess.run(
        [str(site_packages / "playwright/driver/node"), str(node_modules / "@playwright/mcp/cli.js"), "--version"],
        check=True,
    )
    return site_packages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--expected-platform", help="Fail if the runner differs from the requested release target")
    parser.add_argument("--offline", action="store_true", help="Use only cached, hash-locked Python and npm artifacts")
    args = parser.parse_args()
    arch = platform.machine()
    target = f"{sys.platform}-{arch}"
    if target not in {"darwin-arm64", "darwin-x86_64"} or sys.implementation.name != "cpython":
        parser.error("Browser companion builds require macOS with an arm64 or x86_64 CPython")
    if args.expected_platform and args.expected_platform != target:
        parser.error(f"Expected {args.expected_platform}, got {target}")

    python_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    manifest = {
        "schema": 1, "name": "browser", "version": project["version"], "platform": target, "python": python_tag,
    }
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    name = f"praxis-browser-{target}-{python_tag}.zip"
    with tempfile.TemporaryDirectory(prefix=".build-browser-", dir=output) as directory:
        work = Path(directory)
        site_packages = _stage_dependencies(work, offline=args.offline)
        artifact = work / name
        with ZipFile(artifact, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", json.dumps(manifest) + "\n")
            for path in sorted(site_packages.rglob("*")):
                if path.is_symlink():
                    raise ValueError(f"Browser companion contains a symbolic link: {path.relative_to(work)}")
                if path.is_file():
                    archive.write(path, path.relative_to(work).as_posix())
        with artifact.open("rb") as handle:
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        sidecar = work / f"{name}.sha256"
        sidecar.write_text(f"{checksum}  {name}\n", encoding="ascii")
        artifact.replace(output / name)
        sidecar.replace(output / sidecar.name)
    print(f"Built {output / name}")


if __name__ == "__main__":
    main()
