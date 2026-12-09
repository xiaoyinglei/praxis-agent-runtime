"""Inspect a local Git target and publish only its pinned commit to GitHub."""

from __future__ import annotations

import asyncio
import os
import re
import select
import subprocess
import sys
import tempfile
import time
from base64 import b64encode
from collections.abc import Awaitable, Callable
from pathlib import Path

from praxis.protocol.channel_delivery import GitTarget, PublicationIntent
from praxis.protocol.channels import ProviderError
from praxis.protocol.sandbox import EnvBuilder

_REMOTE = re.compile(r"https://github\.com/([A-Za-z0-9_-]+/[A-Za-z0-9_.-]+?)(?:\.git)?\Z")
_DELIVERY_REF_PREFIX = "refs/heads/praxis/"
_GIT_OWNER = Path(__file__).with_name("_git_owner.py").resolve()
_COMMIT_OID = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?\Z")
_DIFF_HUNK = re.compile(rb"^@@ -([0-9]+)(?:,([0-9]+))? \+([0-9]+)(?:,([0-9]+))? @@(?: |$)")
_MAX_REVIEW_DIFF_BYTES = 1024 * 1024
_GIT_READ_TIMEOUT = 5


class GitPublication:
    """Scratch Git configuration prevents workspace helpers and URL rewrites from redirecting a push."""

    def __init__(self, env_builder: EnvBuilder) -> None:
        self._env_builder = env_builder

    def _env(self, scratch: Path, workspace: Path) -> dict[str, str]:
        env = self._env_builder(scratch, workspace)
        # The publication token must never enter a workspace executable or Git helper.
        env.update(PATH=os.defpath, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")
        env["GIT_OPTIONAL_LOCKS"] = "0"
        env["GIT_NO_REPLACE_OBJECTS"] = "1"
        return env

    def _inspection_env(self, scratch: Path, workspace: Path) -> dict[str, str]:
        env = self._env(scratch, workspace)
        env.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="")
        return env

    @staticmethod
    def _read(workspace: Path, env: dict[str, str], *args: str) -> str:
        try:
            result = subprocess.run(
                ["git", "-C", str(workspace), *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                timeout=_GIT_READ_TIMEOUT, check=False,
            )
            output = result.stdout.decode("utf-8")
        except (OSError, UnicodeError, subprocess.TimeoutExpired):
            raise ValueError("cannot inspect the publication Git target") from None
        if result.returncode != 0 or len(result.stdout) > 4096:
            raise ValueError("cannot inspect the publication Git target")
        return output.removesuffix("\n")

    def _delivery_sha(self, workspace: Path, env: dict[str, str], ref: str) -> str:
        if not isinstance(ref, str) or not ref.startswith(_DELIVERY_REF_PREFIX) or "\0" in ref:
            raise ValueError("publication requires a full refs/heads/praxis/ ref")
        try:
            self._read(workspace, env, "check-ref-format", ref)
            record = self._read(
                workspace, env, "for-each-ref", "--count=1",
                "--format=%(refname)%00%(objectname)%00%(objecttype)%00%(symref)", "--", ref,
            ).split("\0")
        except ValueError:
            raise ValueError("cannot resolve the requested local publication ref") from None
        # Git treats the supplied pattern as a possible directory prefix. Both
        # the ref name and kind come from the same enumeration as the object ID.
        if len(record) != 4 or record[0] != ref or record[2] != "commit" or record[3]:
            raise ValueError("publication ref must identify an existing direct commit ref")
        return record[1]

    def target(self, workspace: Path, *, ref: str | None = None) -> GitTarget:
        """Read a publication target from the checkout or a full managed ref."""
        with tempfile.TemporaryDirectory(prefix="praxis-git-target-") as directory:
            env = self._inspection_env(Path(directory), workspace)
            if Path(self._read(workspace, env, "rev-parse", "--show-toplevel")).resolve() != workspace:
                raise ValueError("publication workspace must be the Git repository root")
            raw = self._read(workspace, env, "config", "--local", "--get-all", "remote.origin.url")
            fetch = self._read(workspace, env, "remote", "get-url", "--all", "origin")
            push = self._read(workspace, env, "remote", "get-url", "--push", "--all", "origin")
            match = _REMOTE.fullmatch(raw)
            if match is None or ".." in match[1] or match[1].endswith("/.") or raw != fetch or raw != push:
                raise ValueError("publication origin must identify one literal GitHub HTTPS repository")
            if ref is None:
                branch = self._read(workspace, env, "symbolic-ref", "HEAD").removeprefix("refs/heads/")
                head = self._read(workspace, env, "rev-parse", "--verify", "HEAD^{commit}")
            else:
                head = self._delivery_sha(workspace, env, ref)
                branch = ref.removeprefix("refs/heads/")
        return GitTarget(repository=match[1], remote=raw, branch=branch, head_sha=head)

    def validate_branch(self, workspace: Path, branch: str) -> None:
        """Validate literal branch syntax without requiring a local branch."""
        if not isinstance(branch, str) or "\0" in branch:
            raise ValueError("invalid publication base branch")
        with tempfile.TemporaryDirectory(prefix="praxis-git-target-") as directory:
            env = self._inspection_env(Path(directory), workspace)
            try:
                self._read(workspace, env, "check-ref-format", "refs/heads/" + branch)
            except ValueError:
                raise ValueError("invalid publication base branch") from None

    def _review_blob(self, workspace: Path, env: dict[str, str], commit: str, path: str) -> str | None:
        raw = self._read(workspace, env, "--literal-pathspecs", "ls-tree", "-z", "--full-tree", commit, "--", path)
        if not raw:
            return None
        description, _, name = raw.removesuffix("\0").partition("\t")
        mode, kind, oid = description.split()
        if name != path or mode not in ("100644", "100755") or kind != "blob":
            raise ValueError("review target is not a regular file")
        return oid

    @staticmethod
    def _review_hunks(
        workspace: Path, env: dict[str, str], before: str, after: str, path: str, *, context: int,
    ) -> list[tuple[int, int, int, int]]:
        command = [
            "git", "--no-pager", "-C", str(workspace), "--literal-pathspecs", "diff", "--patch",
            "--no-ext-diff", "--no-textconv", "--no-renames", "--no-color", "--no-relative",
            "--diff-algorithm=myers", "--indent-heuristic", "--inter-hunk-context=0", f"--unified={context}",
            "-O/dev/null", before, after, "--", path,
        ]
        deadline = time.monotonic() + _GIT_READ_TIMEOUT
        output = bytearray()
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
            try:
                assert process.stdout is not None
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not select.select([process.stdout], [], [], remaining)[0]:
                        raise ValueError("timed out reading review patch")
                    limit = _MAX_REVIEW_DIFF_BYTES + 1 - len(output)
                    chunk = os.read(process.stdout.fileno(), min(65536, limit))
                    if not chunk:
                        break
                    output.extend(chunk)
                    if len(output) > _MAX_REVIEW_DIFF_BYTES:
                        raise ValueError("review patch exceeds size limit")
                if process.wait(timeout=max(0, deadline - time.monotonic())):
                    raise ValueError("cannot compute review patch")
            finally:
                if process.poll() is None:
                    process.kill()
        hunks = []
        for row in output.split(b"\n"):
            match = _DIFF_HUNK.match(row)
            if match is not None:
                hunks.append((int(match[1]), int(match[2] or b"1"), int(match[3]), int(match[4] or b"1")))
        return hunks

    def review_position(
        self, workspace: Path, *, base_sha: str, head_sha: str, path: str, old_sha: str, line: int,
    ) -> int | None:
        """Find a retained line on the right side of the PR's merge-base diff."""
        commits = (base_sha, head_sha, old_sha)
        if (
            type(line) is not int or line < 1
            or not isinstance(path, str) or len(path) > 4096 or "\0" in path
            or any(part in ("", ".", "..") for part in path.split("/"))
            or not all(isinstance(sha, str) and _COMMIT_OID.fullmatch(sha) for sha in commits)
        ):
            return None
        try:
            with tempfile.TemporaryDirectory(prefix="praxis-git-review-") as directory:
                env = self._inspection_env(Path(directory), workspace)
                # Review ancestry must come from commit objects. Missing history
                # makes proof unavailable, even when a local shallow file masks it.
                env.update(GIT_GRAFT_FILE=os.devnull, GIT_SHALLOW_FILE=os.devnull)
                if Path(self._read(workspace, env, "rev-parse", "--show-toplevel")).resolve() != workspace.resolve():
                    return None
                for sha in dict.fromkeys(commits):
                    resolved = self._read(
                        workspace, env, "rev-parse", "--verify", "--end-of-options", f"{sha}^{{commit}}",
                    )
                    if resolved != sha:
                        return None
                merge_bases = self._read(workspace, env, "merge-base", "--all", base_sha, head_sha).splitlines()
                if len(merge_bases) != 1 or not _COMMIT_OID.fullmatch(merge_bases[0]):
                    return None
                merge_base = merge_bases[0]
                # The base tip can differ from the PR's comparison tree.
                self._review_blob(workspace, env, merge_base, path)
                head_blob = self._review_blob(workspace, env, head_sha, path)
                old_blob = head_blob if old_sha == head_sha else self._review_blob(workspace, env, old_sha, path)
                if old_blob is None or head_blob is None:
                    return None
                mapped = line
                if old_blob != head_blob:
                    changes = self._review_hunks(workspace, env, old_sha, head_sha, path, context=0)
                    if not changes:
                        return None
                    for start, old_count, _, new_count in changes:
                        if line < start or (line == start and not old_count):
                            break
                        if line < start + old_count:
                            return None
                        mapped += new_count - old_count
                current = self._review_hunks(workspace, env, merge_base, head_sha, path, context=3)
                return mapped if any(start <= mapped < start + count for _, _, start, count in current) else None
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
            return None

    async def push(
        self, intent: PublicationIntent, token: str, authorize: Callable[[bool], Awaitable[None]],
    ) -> bool:
        workspace = Path(intent.workspace)
        with tempfile.TemporaryDirectory(prefix="praxis-git-publish-") as directory:
            scratch = Path(directory)
            env = self._env(scratch, workspace)
            repository = scratch / "publish.git"
            args = ("rev-parse", "--path-format=absolute", "--git-path", "objects")
            try:
                objects = Path(await asyncio.to_thread(self._read, workspace, env, *args)).resolve(strict=True)
            except (OSError, RuntimeError):
                raise ProviderError("publication_target_mismatch") from None
            if "\n" in str(objects) or not objects.is_dir():
                raise ValueError("cannot inspect the publication Git objects")
            if not await self._git(scratch, env, "init", "--bare", "--template=", str(repository)):
                raise ProviderError("publication_target_mismatch")
            (repository / "objects" / "info" / "alternates").write_text(str(objects) + "\n", encoding="utf-8")
            # GitHub Smart HTTP expects the verified token as the Basic password.
            basic = b64encode(f"x-access-token:{token}".encode()).decode("ascii")
            settings = {
                "credential.helper": "", "core.hooksPath": os.devnull, "http.followRedirects": "false",
                "protocol.allow": "never", "protocol.https.allow": "always",
                "http.lowSpeedLimit": "1", "http.lowSpeedTime": "15",
                "http.https://github.com/.extraHeader": f"Authorization: Basic {basic}",
            }
            env["GIT_CONFIG_COUNT"] = str(len(settings))
            for index, (key, value) in enumerate(settings.items()):
                env[f"GIT_CONFIG_KEY_{index}"] = key
                env[f"GIT_CONFIG_VALUE_{index}"] = value
            await authorize(True)
            refspec = f"{intent.target.head_sha}:refs/heads/{intent.target.branch}"
            return await self._git(repository, env, "push", "--no-verify", "--", intent.target.remote, refspec)

    @staticmethod
    async def _git(cwd: Path, env: dict[str, str], *args: str) -> bool:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-S", "-B", str(_GIT_OWNER), env["HOME"], "git", *args,
            cwd=cwd, env=env, start_new_session=True,
            stdin=asyncio.subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        owner_pipe = process.stdin
        assert owner_pipe is not None
        try:
            return await process.wait() == 0
        except asyncio.CancelledError:
            owner_pipe.close()
            await process.wait()
            raise
        finally:
            owner_pipe.close()
