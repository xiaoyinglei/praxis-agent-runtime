"""阶段4 T7:子工作区 provisioner——detach 快照 / diff bundle / preimage apply。

覆盖面(逐条对应 brief 与控制器裁决):
- prepare:真 git repo 的 ``git worktree add --detach HEAD`` 快照,父脏文件与
  untracked 都不入快照;落点 = ``host_worktrees_dir()/<sha256>/<child>``
  (R-T8-1 重裁:宿主私有、非地板、父工作区外;根 0o700);
- diff/apply round-trip:tracked 修改 + untracked 新文件(含二进制)可重建;
- preimage 逐文件 sha256 复检:不一致 → conflicts 且**整组不写**(双方字节都在);
- ``git apply --check`` 失败 → ``patch_failed`` 整组拒(untracked 也不写);
- 安全面:diff bundle 与 apply 路径集都排除 ``.praxis``/``.git``(嵌套也排除),
  子 ``.praxis/permissions.json`` 改动不出现在 parent;
- discard 幂等且 ``git worktree list`` 干净;
- 非 git 工作区 → ``ChildWorkspaceRequiresGit``(Q5);
- argv 探针:固定 argv 数组、无 shell 拼接;env 只含 child_env 白名单 + 最小
  GIT_* 注入,宿主键零泄漏;
- composition 绑定 ``GitWorktreeProvisioner(env_builder=child_env)``。
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import stat
import subprocess
from contextlib import nullcontext
from pathlib import Path

import pytest

from praxis.adapters.workspaces.git import GitWorktreeProvisioner, _encode_bundle
from praxis.composition import build_session
from praxis.interfaces.sdk import ScriptedAdapter
from praxis.protocol.floor import host_config_dir, host_worktrees_dir
from praxis.protocol.workspaces import ChildWorkspaceRequiresGit
from praxis.tools.builtins.child_env import child_env


def _git(cwd: Path, *args: str, input: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        input=input,
        capture_output=True,
        check=True,
    )


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """真 git repo(非 mock):一个 commit + 文本/二进制 tracked 文件。"""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "praxis-test@example.com")
    _git(root, "config", "user.name", "Praxis Test")
    (root / "a.txt").write_text("base\n", encoding="utf-8")
    (root / "bin.dat").write_bytes(b"\x00base-bytes")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "init")
    return root


@pytest.fixture
def provisioner() -> GitWorktreeProvisioner:
    return GitWorktreeProvisioner(child_env)


def _expected_workspace(repo: Path, child_id: str) -> Path:
    digest = hashlib.sha256(os.fsencode(str(repo.resolve()))).hexdigest()[:16]
    return host_worktrees_dir() / digest / child_id


# ---------------------------------------------------------------------------
# prepare:detach 快照 + 落点
# ---------------------------------------------------------------------------


def test_prepare_detached_snapshot_hides_parent_dirty_bytes(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    # 父工作区脏:修改 tracked + 新增 untracked——都不得进入快照。
    (repo / "a.txt").write_text("parent-dirty\n", encoding="utf-8")
    (repo / "dirty-only.txt").write_text("dirty\n", encoding="utf-8")

    ws = provisioner.prepare(repo, "child-1", "write")

    assert ws == _expected_workspace(repo, "child-1")
    assert ws.is_dir()
    # R-T8-1:迁出 host_config_dir(地板私有集 S-3 不变,子可写自身工作区)。
    assert ws.is_relative_to(host_worktrees_dir())
    assert not ws.is_relative_to(host_config_dir())
    assert not ws.is_relative_to(repo)
    # 宿主私有:快照根 0o700(command_jobs_dir 同惯例)。
    assert stat.S_IMODE(ws.parent.parent.stat().st_mode) == 0o700
    # 快照 = HEAD 字节,不含父脏修改/untracked。
    assert (ws / "a.txt").read_text(encoding="utf-8") == "base\n"
    assert not (ws / "dirty-only.txt").exists()
    # detach:无分支 symbolic ref。
    detached = subprocess.run(
        ["git", "-C", str(ws), "symbolic-ref", "-q", "HEAD"], capture_output=True
    )
    assert detached.returncode != 0
    assert str(ws) in _git(repo, "worktree", "list").stdout.decode()


@pytest.mark.parametrize("managed", [False, True])
def test_child_checkout_uses_an_independent_git_configuration(
    repo: Path, provisioner: GitWorktreeProvisioner, managed: bool,
) -> None:
    # Use a built-in conversion to observe checkout configuration without running any helper.
    _git(repo, "config", "--local", "core.autocrlf", "true")
    db = repo.parent / "allocation.sqlite"
    db.touch()
    child = (
        provisioner.prepare_for_allocation(
            repo, "child-no-config", parent_db=db, child_root_turn_id="turn", allocation_id="allocation",
        )
        if managed else nullcontext(provisioner.prepare(repo, "child-no-config", "write"))
    )
    with child as workspace:
        assert (workspace / "a.txt").read_bytes() == b"base\n"
        assert _git(workspace, "diff", "--cached", "--name-only").stdout == b""
    assert _git(repo, "config", "--local", "core.autocrlf").stdout == b"true\n"


# ---------------------------------------------------------------------------
# diff/apply round-trip
# ---------------------------------------------------------------------------


def test_diff_apply_roundtrip_includes_untracked_and_binary(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / "a.txt").write_text("child\n", encoding="utf-8")
    (ws / "bin.dat").write_bytes(b"\x00child-bytes")
    (ws / "sub").mkdir()
    (ws / "sub" / "new.txt").write_text("new\n", encoding="utf-8")

    bundle = provisioner.diff(ws)
    assert isinstance(bundle, bytes)
    # 未 apply 前 parent 不变。
    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"
    assert not (repo / "sub" / "new.txt").exists()

    result = provisioner.apply(
        repo,
        bundle,
        preimages={
            "a.txt": _sha(b"base\n"),
            "bin.dat": _sha(b"\x00base-bytes"),
            "sub/new.txt": None,
        },
    )
    assert result.conflicts == []
    assert result.applied == ["a.txt", "bin.dat", "sub/new.txt"]
    assert (repo / "a.txt").read_text(encoding="utf-8") == "child\n"
    assert (repo / "bin.dat").read_bytes() == b"\x00child-bytes"
    assert (repo / "sub" / "new.txt").read_text(encoding="utf-8") == "new\n"


# ---------------------------------------------------------------------------
# preimage 复检:conflicts → 整组不写(双方字节都在)
# ---------------------------------------------------------------------------


def test_apply_preimage_mismatch_keeps_both_sides_and_writes_nothing(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / "a.txt").write_text("child\n", encoding="utf-8")
    (ws / "new.txt").write_text("new\n", encoding="utf-8")
    bundle = provisioner.diff(ws)

    # parent 在快照后被并发修改。
    (repo / "a.txt").write_text("parent-moved\n", encoding="utf-8")
    result = provisioner.apply(
        repo,
        bundle,
        preimages={"a.txt": _sha(b"base\n"), "new.txt": None},
    )

    assert result.applied == []
    assert result.conflicts == ["a.txt"]
    # 双方字节都在:parent 保留自己的新字节,child 快照保留 child 字节。
    assert (repo / "a.txt").read_text(encoding="utf-8") == "parent-moved\n"
    assert (ws / "a.txt").read_text(encoding="utf-8") == "child\n"
    # 不半写:非冲突的 untracked 也不落 parent。
    assert not (repo / "new.txt").exists()


@pytest.mark.parametrize("late_create", [False, True])
def test_apply_preserves_concurrent_parent_edit_at_install(
    repo: Path, provisioner: GitWorktreeProvisioner, monkeypatch: pytest.MonkeyPatch, late_create: bool,
) -> None:
    from praxis.adapters.workspaces import git as adapter
    from praxis.atomic_fs import rename_noreplace

    base = "".join(f"line {index}\n" for index in range(12))
    (repo / "a.txt").write_text(base)
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-m", "integration base")
    child = provisioner.prepare(repo, "install-race", "write")
    changed = base.replace("line 0", "child version")
    (child / "a.txt").write_text(changed)
    (child / "z-new.txt").write_text("child addition\n")
    inspection = provisioner.inspect(child)
    bundle = provisioner.diff(child)
    target = repo / ("z-new.txt" if late_create else "a.txt")
    external = "independent addition\n" if late_create else base.replace("line 11", "editor save")
    save = Path.write_bytes
    git = provisioner._git
    fired = False

    def editor_save() -> None:
        nonlocal fired
        if not fired:
            temp = repo / "editor-save"
            save(temp, external.encode())
            temp.replace(target)
            fired = True

    def git_with_editor(cwd, workspace, args, **kwargs):
        if not late_create and cwd == repo and tuple(args) == ("apply", "--binary"):
            editor_save()
        return git(cwd, workspace, args, **kwargs)

    def write_with_editor(path: Path, data: bytes) -> int:
        if late_create and path == target:
            editor_save()
        return save(path, data)

    def rename_with_editor(src_fd: int, src: str, dst_fd: int, dst: str) -> None:
        if (late_create and dst == target.name) or (not late_create and src == target.name):
            editor_save()
        rename_noreplace(src_fd, src, dst_fd, dst)

    monkeypatch.setattr(provisioner, "_git", git_with_editor)
    monkeypatch.setattr(Path, "write_bytes", write_with_editor)
    monkeypatch.setattr(adapter, "rename_noreplace", rename_with_editor, raising=False)
    result = provisioner.apply(repo, bundle, preimages=inspection.preimages)
    assert fired
    assert result.conflicts == [target.name]
    assert result.applied == (["a.txt"] if late_create else [])
    assert target.read_text() == external
    assert (child / "a.txt").read_text() == changed
    assert (child / "z-new.txt").read_text() == "child addition\n"


def test_apply_refuses_bundle_paths_missing_from_authorized_preimages(
    repo: Path, provisioner: GitWorktreeProvisioner,
) -> None:
    child = provisioner.prepare(repo, "selection", "write")
    (child / "allowed.txt").write_bytes(b"allowed")
    (child / "unselected.txt").write_bytes(b"unselected")
    bundle = provisioner.diff(child)
    with pytest.raises(ValueError, match="preimage"):
        provisioner.apply(repo, bundle, preimages={"allowed.txt": None})
    assert not (repo / "allowed.txt").exists()
    assert not (repo / "unselected.txt").exists()


def test_inspection_bundle_identifies_only_the_selected_raw_postimages(
    repo: Path, provisioner: GitWorktreeProvisioner,
) -> None:
    child = provisioner.prepare(repo, "frozen-child", "write")
    (child / "a.txt").write_bytes(b"exact bytes\x00\r\n")
    (child / "outside-selection").write_bytes(b"other child change")
    inspection = provisioner.inspect(child, paths=["a.txt"])
    assert inspection.bundle is not None
    assert inspection.bundle_id == _sha(inspection.bundle)
    assert provisioner.diff(child, paths=["a.txt"]) == inspection.bundle
    (child / "a.txt").write_bytes(b"later child change")
    assert provisioner.inspect(child, paths=["a.txt"]).bundle_id != inspection.bundle_id
    result = provisioner.apply(repo, inspection.bundle, preimages=inspection.preimages)
    assert result.applied == ["a.txt"]
    assert result.bundle_id == inspection.bundle_id
    assert (repo / "a.txt").read_bytes() == b"exact bytes\x00\r\n"
    assert not (repo / "outside-selection").exists()


def test_exact_bundle_target_refuses_a_repointed_parent_directory(
    tmp_path: Path, provisioner: GitWorktreeProvisioner,
) -> None:
    baseline, candidate, live = (tmp_path / name for name in ("baseline", "candidate", "live"))
    for root, data in ((baseline, "before"), (candidate, "after"), (live, "before")):
        folder = root / "selected"
        folder.mkdir(parents=True)
        (folder / "note.txt").write_text(data)
    bundle = provisioner.capture_bundle(baseline, candidate, read_allowed=lambda _: True)
    assert bundle.bundle is not None
    (live / "selected").rename(live / "unrelated")
    (live / "selected").symlink_to(live / "unrelated", target_is_directory=True)
    result = provisioner.apply(live, bundle.bundle, preimages=bundle.preimages, exact_targets=True)
    assert result.applied == []
    assert result.conflicts == ["selected/note.txt"]
    assert (live / "unrelated" / "note.txt").read_text() == "before"


def test_apply_conflicts_when_untracked_target_is_existing_directory(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    """R-T7-2:父仓在该路径已有目录 → conflict 先于任何写入(不派生半写)。"""
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / "a.txt").write_text("child\n", encoding="utf-8")
    (ws / "new.txt").write_text("new\n", encoding="utf-8")
    bundle = provisioner.diff(ws)

    (repo / "new.txt").mkdir()  # 与子 untracked 同名的父目录
    result = provisioner.apply(
        repo,
        bundle,
        preimages={"a.txt": _sha(b"base\n"), "new.txt": None},
    )

    assert result.applied == []
    assert result.conflicts == ["new.txt"]
    # tracked 与 untracked 都未写:parent 字节与目录原样。
    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"
    assert (repo / "new.txt").is_dir()


# ---------------------------------------------------------------------------
# R-T7-1:apply 校验 tracked diff 载荷本身(header 自报之外)
# ---------------------------------------------------------------------------


def test_tracked_praxis_addition_is_excluded_from_bundle(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    """子侧 git add 的 .praxis 文件会进 tracked diff——diff bundle 必须排除。"""
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / ".praxis").mkdir()
    (ws / ".praxis" / "permissions.json").write_text('{"always": []}\n', encoding="utf-8")
    _git(ws, "add", ".praxis/permissions.json")
    # 反证:无排除 pathspec 时它确实出现在 tracked diff。
    raw_diff = _git(
        ws, "diff", "--no-renames", "HEAD", "--", ".praxis/permissions.json"
    ).stdout
    assert b"permissions.json" in raw_diff

    bundle = provisioner.diff(ws)
    assert b".praxis" not in bundle

    result = provisioner.apply(repo, bundle, preimages={})
    assert result.applied == []
    assert result.conflicts == []
    assert not (repo / ".praxis").exists()


def test_apply_rejects_tracked_payload_outside_header_paths(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    """header 自报 a.txt,载荷实际改 bin.dat → 整组拒零写入。"""
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / "bin.dat").write_bytes(b"\x00child-bytes")
    payload = _git(ws, "diff", "--binary", "--no-renames", "HEAD", "--", "bin.dat").stdout
    assert payload
    forged = _encode_bundle(payload, ["a.txt"], [])

    with pytest.raises(ValueError, match="header"):
        provisioner.apply(
            repo,
            forged,
            preimages={"a.txt": _sha(b"base\n"), "bin.dat": _sha(b"\x00base-bytes")},
        )

    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"
    assert (repo / "bin.dat").read_bytes() == b"\x00base-bytes"


def test_apply_rejects_excluded_paths_in_tracked_payload(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    """header 合法、载荷改 .praxis → 载荷级排除拒绝,父 .praxis 不落盘。"""
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / ".praxis").mkdir()
    (ws / ".praxis" / "permissions.json").write_text('{"always": ["*"]}\n', encoding="utf-8")
    _git(ws, "add", ".praxis/permissions.json")
    payload = _git(
        ws, "diff", "--binary", "--no-renames", "HEAD", "--", ".praxis/permissions.json"
    ).stdout
    assert payload
    forged = _encode_bundle(payload, ["a.txt"], [])

    with pytest.raises(ValueError, match="excluded path"):
        provisioner.apply(repo, forged, preimages={"a.txt": _sha(b"base\n")})

    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"
    assert not (repo / ".praxis").exists()


def test_apply_rejects_differing_name_patch_deletion_vector(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    """R-T7-1 残余:``---`` 旧路径 ≠ ``+++`` 新路径的段会删旧路径。

    复审者向量:numstat 只报 a.txt、summary 为空,但 git apply 会删除
    ``.praxis/permissions.json``。apply 必须在任何写入前整组拒。
    """
    (repo / ".praxis").mkdir()
    victim = repo / ".praxis" / "permissions.json"
    victim.write_text('{"always":[]}\n', encoding="utf-8")
    forged_diff = (
        b"diff --git a/.praxis/permissions.json b/a.txt\n"
        b"--- a/.praxis/permissions.json\n"
        b"+++ b/a.txt\n"
        b"@@ -1 +1 @@\n"
        b'-{"always":[]}\n'
        b"+new\n"
    )
    # 向量有效性反证:git apply 本身接受该 patch(我们的守卫是唯一拦截)。
    check = subprocess.run(
        ["git", "-C", str(repo), "apply", "--check", "-"],
        input=forged_diff,
        capture_output=True,
    )
    assert check.returncode == 0, check.stderr
    forged = _encode_bundle(forged_diff, ["a.txt"], [])

    with pytest.raises(ValueError, match="differing"):
        provisioner.apply(repo, forged, preimages={"a.txt": _sha(b"base\n")})

    # 旧路径字节不动,新路径也未写。
    assert victim.read_text(encoding="utf-8") == '{"always":[]}\n'
    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"


# ---------------------------------------------------------------------------
# R-T8-2:tracked symlink preimage 口径(HEAD 120000 blob = 链接目标字节)
# ---------------------------------------------------------------------------


def _commit_tracked_symlink(repo: Path) -> None:
    (repo / "link.txt").symlink_to("a.txt")
    _git(repo, "add", "link.txt")
    _git(repo, "commit", "-qm", "tracked symlink")


def test_apply_tracked_symlink_retarget_delivers_when_parent_untouched(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    """子改 tracked symlink 目标、父未漂移 → applied(修前 ""!=sha 永久假冲突)。"""
    _commit_tracked_symlink(repo)
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / "link.txt").unlink()
    (ws / "link.txt").symlink_to("bin.dat")
    inspection = provisioner.inspect(ws)
    assert inspection.preimages["link.txt"] == _sha(b"a.txt")

    result = provisioner.apply(repo, provisioner.diff(ws), preimages=inspection.preimages)

    assert result.conflicts == []
    assert "link.txt" in result.applied
    assert os.readlink(repo / "link.txt") == "bin.dat"


def test_apply_tracked_symlink_deletion_delivers_when_parent_untouched(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    """子删 tracked symlink、父未漂移 → applied(删除向量同口径)。"""
    _commit_tracked_symlink(repo)
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / "link.txt").unlink()
    inspection = provisioner.inspect(ws)

    result = provisioner.apply(repo, provisioner.diff(ws), preimages=inspection.preimages)

    assert result.conflicts == []
    assert "link.txt" in result.applied
    assert not os.path.lexists(repo / "link.txt")


def test_apply_tracked_symlink_parent_drift_still_conflicts(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    """父漂移(retarget)仍 conflict:双方字节保留,整组零写。"""
    _commit_tracked_symlink(repo)
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / "link.txt").unlink()
    (ws / "link.txt").symlink_to("bin.dat")
    inspection = provisioner.inspect(ws)
    (repo / "link.txt").unlink()
    (repo / "link.txt").symlink_to("bin.dat")  # 父也改了(不同目标漂移同理)
    (repo / "link.txt").unlink()
    (repo / "link.txt").symlink_to("a.txt")
    (repo / "link.txt").unlink()
    (repo / "link.txt").symlink_to("drifted-target")

    result = provisioner.apply(repo, provisioner.diff(ws), preimages=inspection.preimages)

    assert result.applied == []
    assert result.conflicts == ["link.txt"]
    assert os.readlink(repo / "link.txt") == "drifted-target"
    assert os.readlink(ws / "link.txt") == "bin.dat"


def test_apply_untracked_target_symlink_still_rejected(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    """既有承重保留:untracked 写目标本身是 symlink(非普通文件)→ conflict。"""
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / "new.txt").write_text("new\n", encoding="utf-8")
    bundle = provisioner.diff(ws)
    (repo / "new.txt").symlink_to("a.txt")  # 父侧同名 symlink(非 HEAD 条目)

    result = provisioner.apply(repo, bundle, preimages={"new.txt": None})

    assert result.applied == []
    assert result.conflicts == ["new.txt"]
    assert os.readlink(repo / "new.txt") == "a.txt"


# ---------------------------------------------------------------------------
# R-T7-3:untracked 写入段的祖先 symlink confinement(T8 接通 integrate 前收口)
# ---------------------------------------------------------------------------


def test_apply_conflicts_when_ancestor_symlink_escapes_parent(
    repo: Path, provisioner: GitWorktreeProvisioner, tmp_path: Path
) -> None:
    """父仓祖先 symlink 指仓外:preimage ENOENT→None 会假匹配,必须计 conflict。

    不修则 untracked 写入经 symlink 祖先写出 parent_root(跨两次 integrate
    可达任意宿主路径)。承重:outside 目录零写入,子快照字节保留。
    """
    outside = tmp_path / "outside"
    outside.mkdir()
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / "link").mkdir()
    (ws / "link" / "pwned.txt").write_text("pwned\n", encoding="utf-8")
    bundle = provisioner.diff(ws)
    # 快照之后父仓出现指仓外的 symlink 祖先(与子 untracked 路径同名)。
    (repo / "link").symlink_to(outside, target_is_directory=True)

    result = provisioner.apply(repo, bundle, preimages={"link/pwned.txt": None})

    assert result.applied == []
    assert result.conflicts == ["link/pwned.txt"]
    assert not (outside / "pwned.txt").exists()  # 绝不写出 parent_root
    assert (ws / "link" / "pwned.txt").read_text(encoding="utf-8") == "pwned\n"


def test_apply_conflicts_when_ancestor_symlink_dangling(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    """悬空 symlink 祖先:lstat ENOENT→None 假匹配 + mkdir 炸出半写,必须前置 conflict。"""
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / "a.txt").write_text("child\n", encoding="utf-8")
    (ws / "dang").mkdir()
    (ws / "dang" / "f.txt").write_text("x\n", encoding="utf-8")
    bundle = provisioner.diff(ws)
    (repo / "dang").symlink_to(repo / "no-such-dir")  # 悬空

    result = provisioner.apply(
        repo, bundle, preimages={"a.txt": _sha(b"base\n"), "dang/f.txt": None}
    )

    assert result.applied == []
    assert result.conflicts == ["dang/f.txt"]
    # 整组零写:tracked 同伴文件也不得先落(半写病灶)。
    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"
    assert not (repo / "no-such-dir").exists()


def test_apply_allows_ancestor_symlink_resolving_inside_parent(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    """祖先 symlink 解析后仍在 parent_root 内:放行(controller 裁决口径)。"""
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / "inner").mkdir()
    (ws / "inner" / "f.txt").write_text("x\n", encoding="utf-8")
    bundle = provisioner.diff(ws)
    (repo / "realdir").mkdir()
    (repo / "inner").symlink_to(repo / "realdir", target_is_directory=True)

    result = provisioner.apply(repo, bundle, preimages={"inner/f.txt": None})

    assert result.conflicts == []
    assert result.applied == ["inner/f.txt"]
    assert (repo / "realdir" / "f.txt").read_text(encoding="utf-8") == "x\n"


# ---------------------------------------------------------------------------
# patch_failed:git apply 失败整组拒
# ---------------------------------------------------------------------------


def test_apply_patch_failure_rejects_whole_group(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / "a.txt").write_text("child\n", encoding="utf-8")
    (ws / "new.txt").write_text("new\n", encoding="utf-8")
    bundle = provisioner.diff(ws)

    # 等长破坏 hunk 头:尺寸/untracked 完好,只有 patch 解析失败。
    corrupted = bundle.replace(b"@@ -1 +1 @@", b"@@ X1 +1 @@")
    assert corrupted != bundle
    with pytest.raises(RuntimeError, match="patch_failed"):
        provisioner.apply(
            repo,
            corrupted,
            preimages={"a.txt": _sha(b"base\n"), "new.txt": None},
        )

    assert (repo / "a.txt").read_text(encoding="utf-8") == "base\n"
    assert not (repo / "new.txt").exists()


# ---------------------------------------------------------------------------
# 安全面:diff/apply 路径集排除 .praxis(与 .git)
# ---------------------------------------------------------------------------


def test_praxis_and_git_are_excluded_from_bundle_and_apply(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / "a.txt").write_text("child\n", encoding="utf-8")
    # 顶层与嵌套 .praxis(floor:任意路径成分命中)。
    (ws / ".praxis").mkdir()
    (ws / ".praxis" / "permissions.json").write_text('{"always": []}\n', encoding="utf-8")
    nested = ws / "nested" / "proj" / ".praxis"
    nested.mkdir(parents=True)
    (nested / "permissions.json").write_text("{}\n", encoding="utf-8")

    bundle = provisioner.diff(ws)
    assert b".praxis" not in bundle

    result = provisioner.apply(repo, bundle, preimages={"a.txt": _sha(b"base\n")})
    assert result.applied == ["a.txt"]
    assert result.conflicts == []
    assert not (repo / ".praxis" / "permissions.json").exists()
    assert not (repo / "nested" / "proj" / ".praxis" / "permissions.json").exists()


# ---------------------------------------------------------------------------
# discard:幂等 + worktree list 干净
# ---------------------------------------------------------------------------


def test_discard_removes_worktree_and_is_idempotent(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    ws = provisioner.prepare(repo, "child-1", "write")
    assert ws.is_dir()

    provisioner.discard(ws)
    assert not ws.exists()
    assert str(ws) not in _git(repo, "worktree", "list").stdout.decode()
    # 第二次 discard 是幂等 no-op。
    provisioner.discard(ws)


# ---------------------------------------------------------------------------
# Q5:非 git 工作区明确拒绝
# ---------------------------------------------------------------------------


def test_prepare_non_git_workspace_raises(
    tmp_path: Path, provisioner: GitWorktreeProvisioner
) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(ChildWorkspaceRequiresGit, match="git"):
        provisioner.prepare(plain, "child-1", "write")


def test_prepare_rejects_repository_subdirectory(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    """快照以 HEAD 检出整仓;子目录工作区会让快照根 ≠ Session 工作区,拒绝。"""
    subdir = repo / "pkg"
    subdir.mkdir()
    with pytest.raises(RuntimeError, match="repository root"):
        provisioner.prepare(subdir, "child-1", "write")


# ---------------------------------------------------------------------------
# argv/env 探针:固定数组、无 shell、宿主 env 零泄漏
# ---------------------------------------------------------------------------


def test_git_subprocess_uses_argv_array_and_isolated_env(
    repo: Path, provisioner: GitWorktreeProvisioner, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_run = subprocess.run
    records: list[tuple[object, dict[str, object]]] = []

    def spy(argv: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        records.append((argv, kwargs))
        return real_run(argv, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setenv("PRAXIS_HOST_SECRET_PROBE", "must-not-leak")
    monkeypatch.setattr("praxis.adapters.workspaces.git.subprocess.run", spy)

    provisioner.prepare(repo, "child-1", "write")

    assert records
    allowed = set(child_env(Path("/tmp"), repo)) | {
        "GIT_TERMINAL_PROMPT",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_NOSYSTEM",
        "GIT_NO_LAZY_FETCH",
        "GIT_ALLOW_PROTOCOL",
        "GIT_NO_REPLACE_OBJECTS",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
    }
    for argv, kwargs in records:
        # The host resolves Git using a system-only PATH.
        assert isinstance(argv, list)
        assert argv and argv[0] == shutil.which("git", path=os.defpath)
        assert all(isinstance(part, str) for part in argv)
        assert all(" " not in part for part in argv)
        assert kwargs.get("shell") is not True
        env = kwargs["env"]
        assert isinstance(env, dict)
        assert set(env) <= allowed
        assert "PRAXIS_HOST_SECRET_PROBE" not in env
        assert env["PATH"] == os.defpath
        assert env["GIT_CONFIG_GLOBAL"] == "/dev/null"
        assert env["GIT_CONFIG_NOSYSTEM"] == "1"
        assert env["GIT_NO_LAZY_FETCH"] == "1"
        assert env["GIT_ALLOW_PROTOCOL"] == ""
        assert env["HOME"] != str(Path.home())


# ---------------------------------------------------------------------------
# composition:provisioner 由组合根绑定(child_env 唯一实现注入)
# ---------------------------------------------------------------------------


def test_composition_binds_git_provisioner_with_child_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    created: list[object] = []

    class SpyProvisioner(GitWorktreeProvisioner):
        def __init__(self, env_builder: object) -> None:
            created.append(env_builder)
            super().__init__(env_builder)  # type: ignore[arg-type]

    monkeypatch.setattr("praxis.composition.GitWorktreeProvisioner", SpyProvisioner)

    async def scenario() -> None:
        session = build_session(
            workspace,
            ScriptedAdapter([]),
            thread_id="host",
            enable_subagents=True,
        )
        await session.aclose()

    asyncio.run(scenario())

    assert created == [child_env]


# ---------------------------------------------------------------------------
# M1:inspect 对 symlink 条目披露 readlink 目标(审批人可见指向)
# ---------------------------------------------------------------------------


def test_inspect_discloses_untracked_symlink_target(
    repo: Path, provisioner: GitWorktreeProvisioner, tmp_path: Path
) -> None:
    """untracked symlink 不进 diff 预览——其指向(尤其越出父仓)经
    inspection.symlink_targets 披露给审批人。"""
    ws = provisioner.prepare(repo, "child-1", "write")
    outside = tmp_path / "outside-secret"
    outside.write_text("secret\n", encoding="utf-8")
    (ws / "escape.txt").symlink_to(outside)  # untracked symlink 指仓外
    (ws / "inner.txt").symlink_to("a.txt")  # untracked symlink 指仓内

    inspection = provisioner.inspect(ws)
    assert "escape.txt" in inspection.paths
    assert inspection.symlink_targets["escape.txt"] == str(outside)
    assert inspection.symlink_targets["inner.txt"] == "a.txt"
    # untracked symlink 不在 tracked diff 预览里(披露 gap 正是 M1 要补的)。
    assert "escape.txt" not in inspection.diff_preview


def test_inspect_discloses_tracked_symlink_retarget(
    repo: Path, provisioner: GitWorktreeProvisioner
) -> None:
    _commit_tracked_symlink(repo)
    ws = provisioner.prepare(repo, "child-1", "write")
    (ws / "link.txt").unlink()
    (ws / "link.txt").symlink_to("bin.dat")
    inspection = provisioner.inspect(ws)
    assert inspection.symlink_targets["link.txt"] == "bin.dat"

@pytest.mark.parametrize("directory", [".venv", "pkg/NODE_MODULES"])
def test_child_integration_excludes_dependency_tree(
    repo: Path, provisioner: GitWorktreeProvisioner, directory: str,
) -> None:
    parent_tree = repo / directory
    parent_tree.mkdir(parents=True)
    (parent_tree / "tracked.txt").write_text("original\n")
    subprocess.run(["git", "-C", str(repo), "add", "--", directory], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "track dependency fixture"], check=True, capture_output=True,
    )
    child = provisioner.prepare(repo, "dependencies", "write")
    (child / directory / "tracked.txt").write_text("replacement\n")
    (child / directory / "new.txt").write_text("new\n")
    (child / "a.txt").write_text("edited\n")

    with pytest.raises(ValueError, match="excluded path"):
        provisioner.diff(child, paths=[directory])
    result = provisioner.apply(repo, provisioner.diff(child), preimages={"a.txt": _sha(b"base\n")})
    assert result.applied == ["a.txt"]
    assert (parent_tree / "tracked.txt").read_text() == "original\n"
    assert not (parent_tree / "new.txt").exists()
