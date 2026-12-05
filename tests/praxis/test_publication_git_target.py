"""Exact managed-ref publication targets in real temporary Git repositories."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from praxis.adapters.channels import git_publication
from praxis.adapters.channels.git_publication import GitPublication
from praxis.tools.builtins.child_env import child_env

_REF = "refs/heads/praxis/release"
_REMOTE = "https://github.com/team/app.git"


def _git(workspace: Path, *args: str) -> str:
    result = subprocess.run(
        [
            "git", "-C", str(workspace), "-c", "user.name=Test",
            "-c", "user.email=test@example.invalid", *args,
        ],
        check=True, capture_output=True, text=True,
    )
    return result.stdout.strip()


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path.resolve()
    _git(root, "init", "-b", "feature")
    (root / "base.txt").write_text("base\n")
    _git(root, "add", "base.txt")
    _git(root, "commit", "-m", "Base")
    _git(root, "remote", "add", "origin", _REMOTE)
    tree = _git(root, "rev-parse", "HEAD^{tree}")
    delivery = _git(root, "commit-tree", tree, "-p", "HEAD", "-m", "Deliver an exact version")
    _git(root, "update-ref", _REF, delivery)
    return root


def test_managed_ref_is_resolved_without_switching_checkout_or_touching_index(workspace: Path) -> None:
    head = _git(workspace, "rev-parse", "HEAD")
    approved = _git(workspace, "rev-parse", _REF)
    assert head != approved
    _git(workspace, "pack-refs", "--all", "--prune")
    (workspace / "base.txt").write_text("staged\n")
    _git(workspace, "add", "base.txt")
    index = workspace / ".git/index"
    before = index.read_bytes(), index.stat().st_mtime_ns
    adapter = GitPublication(child_env)

    legacy = adapter.target(workspace)
    target = adapter.target(workspace, ref=_REF)

    assert (target.repository, target.remote, target.branch, target.head_sha) == (
        "team/app", _REMOTE, "praxis/release", approved,
    )
    assert (legacy.branch, legacy.head_sha) == ("feature", head)
    assert _git(workspace, "symbolic-ref", "HEAD") == "refs/heads/feature"
    assert _git(workspace, "rev-parse", "HEAD") == head
    assert (index.read_bytes(), index.stat().st_mtime_ns) == before


@pytest.mark.parametrize("ref", [
    "HEAD",
    "praxis/release",
    "refs/heads/feature",
    "refs/tags/praxis/release",
    "refs/heads/Praxis/release",
    "refs/heads/praxis",
    "refs/heads/praxis/",
    "refs/heads/praxis/missing",
    _REF + "^{commit}",
    _REF + "~0",
])
def test_exact_managed_ref_refuses_alias_and_revision_selectors(workspace: Path, ref: str) -> None:
    with pytest.raises(ValueError, match="ref"):
        GitPublication(child_env).target(workspace, ref=ref)


def test_exact_managed_ref_refuses_symbolic_refs_and_noncommits(workspace: Path) -> None:
    symbolic = "refs/heads/praxis/alias"
    _git(workspace, "symbolic-ref", symbolic, _REF)
    _git(workspace, "update-ref", "refs/heads/praxis/nested/child", "HEAD")
    blob = _git(workspace, "rev-parse", "HEAD:base.txt")
    noncommit = "refs/heads/praxis/blob"
    (workspace / ".git" / noncommit).write_text(blob + "\n")

    adapter = GitPublication(child_env)
    for ref in (symbolic, noncommit, "refs/heads/praxis/nested"):
        with pytest.raises(ValueError, match="ref"):
            adapter.target(workspace, ref=ref)


def test_managed_ref_with_unavailable_promisor_object_is_rejected(workspace: Path) -> None:
    ref = "refs/heads/praxis/missing-object"
    (workspace / ".git" / ref).write_text("0a" * 20 + "\n")
    _git(workspace, "config", "remote.origin.promisor", "true")
    _git(workspace, "config", "remote.origin.partialclonefilter", "blob:none")

    with pytest.raises(ValueError, match="ref"):
        GitPublication(child_env).target(workspace, ref=ref)


@pytest.mark.parametrize("key,value,replace", [
    ("remote.origin.url", "https://github.com.example/team/app.git", True),
    ("remote.origin.url", "https://git@github.com/team/app.git", True),
    ("remote.origin.url", "https://github.com:443/team/app.git", True),
    ("remote.origin.url", "https://github.com/team/.", True),
    ("remote.origin.url", "https://github.com/team/another.git", False),
    ("remote.origin.pushurl", "https://github.com/team/another.git", False),
    ("url.https://example.invalid/.insteadOf", "https://github.com/", False),
    ("url.https://example.invalid/.pushInsteadOf", "https://github.com/", False),
])
def test_managed_ref_uses_the_same_strict_origin_resolver(
    workspace: Path, key: str, value: str, replace: bool,
) -> None:
    _git(workspace, "config", "--replace-all" if replace else "--add", key, value)
    adapter = GitPublication(child_env)

    with pytest.raises(ValueError, match="origin"):
        adapter.target(workspace, ref=_REF)


def test_pr_base_branch_uses_git_ref_format_without_requiring_a_managed_ref(workspace: Path) -> None:
    adapter = GitPublication(child_env)
    for valid in ("main", "release/v1.2", "team/feature_7"):
        assert adapter.validate_branch(workspace, valid) is None
    for invalid in ("main..bad", "main//bad", "release/", "main.lock", "foo.lock/bar", "main\x00"):
        with pytest.raises(ValueError, match="branch"):
            adapter.validate_branch(workspace, invalid)


def _commit_lines(workspace: Path, path: str, lines: list[str]) -> str:
    (workspace / path).write_text("".join(line + "\n" for line in lines))
    _git(workspace, "add", "--", path)
    _git(workspace, "commit", "-m", "Commit review fixture")
    return _git(workspace, "rev-parse", "HEAD")


@pytest.fixture
def review_history(workspace: Path) -> tuple[str, str, str, str]:
    path = "source.txt"
    lines = [f"line {number}" for number in range(1, 25)]
    base = _commit_lines(workspace, path, lines)
    lines[9] = "reviewed line"
    old = _commit_lines(workspace, path, lines)
    lines.insert(8, "inserted before review")
    head = _commit_lines(workspace, path, lines)
    return base, old, head, path


def test_review_positions_track_retained_lines_and_current_right_hunks(
    workspace: Path, review_history: tuple[str, str, str, str],
) -> None:
    base, old, head, path = review_history
    git = GitPublication(child_env)
    assert git.review_position(workspace, base_sha=base, head_sha=head, old_sha=old, path=path, line=10) == 11
    assert git.review_position(workspace, base_sha=base, head_sha=head, old_sha=old, path=path, line=8) == 8
    assert git.review_position(workspace, base_sha=base, head_sha=head, old_sha=head, path=path, line=11) == 11
    assert git.review_position(workspace, base_sha=base, head_sha=head, old_sha=old, path=path, line=20) is None


def test_review_position_can_shift_backwards_in_a_new_file(workspace: Path) -> None:
    base = _git(workspace, "rev-parse", "HEAD")
    path = "added.txt"
    old = _commit_lines(workspace, path, ["later removed", "retained", "after review"])
    head = _commit_lines(workspace, path, ["retained", "after review"])
    git = GitPublication(child_env)
    assert git.review_position(workspace, base_sha=base, head_sha=head, old_sha=old, path=path, line=2) == 1


def test_review_uses_merge_base_when_the_pr_base_advanced(workspace: Path) -> None:
    path = "source.txt"
    lines = [f"line {number}" for number in range(1, 25)]
    ancestor = _commit_lines(workspace, path, lines)
    feature = list(lines)
    feature[19] = "feature change"
    head = _commit_lines(workspace, path, feature)
    _git(workspace, "switch", "--create", "pr-base", ancestor)
    lines[2] = "base-only change"
    base = _commit_lines(workspace, path, lines)
    assert _git(workspace, "merge-base", "--all", base, head) == ancestor

    git = GitPublication(child_env)
    assert git.review_position(workspace, base_sha=base, head_sha=head, old_sha=head, path=path, line=3) is None
    assert git.review_position(workspace, base_sha=base, head_sha=head, old_sha=head, path=path, line=20) == 20
    (workspace / ".git/info/grafts").write_text(f"{head} {base}\n")
    assert git.review_position(workspace, base_sha=base, head_sha=head, old_sha=head, path=path, line=3) is None


def test_review_refuses_nonunique_merge_bases(workspace: Path) -> None:
    path = "source.txt"
    ancestor = _commit_lines(workspace, path, ["old"])
    first = _commit_lines(workspace, path, ["new"])
    old_tree = _git(workspace, "rev-parse", f"{ancestor}^{{tree}}")
    new_tree = _git(workspace, "rev-parse", f"{first}^{{tree}}")
    second = _git(workspace, "commit-tree", old_tree, "-p", ancestor, "-m", "Second")
    base = _git(workspace, "commit-tree", old_tree, "-p", first, "-p", second, "-m", "Base")
    head = _git(workspace, "commit-tree", new_tree, "-p", second, "-p", first, "-m", "Head")
    assert set(_git(workspace, "merge-base", "--all", base, head).splitlines()) == {first, second}

    git = GitPublication(child_env)
    assert git.review_position(workspace, base_sha=base, head_sha=head, old_sha=head, path=path, line=1) is None


def test_review_positions_refuse_edited_removed_and_renamed_locations(
    workspace: Path, review_history: tuple[str, str, str, str],
) -> None:
    base, old, _, path = review_history
    git = GitPublication(child_env)

    lines = (workspace / path).read_text().splitlines()
    lines[10] = "manually changed after review"
    changed = _commit_lines(workspace, path, lines)
    assert git.review_position(workspace, base_sha=base, head_sha=changed, old_sha=old, path=path, line=10) is None
    del lines[10]
    removed = _commit_lines(workspace, path, lines)
    assert git.review_position(workspace, base_sha=base, head_sha=removed, old_sha=old, path=path, line=10) is None
    _git(workspace, "mv", path, "moved.txt")
    _git(workspace, "commit", "-m", "Move reviewed file")
    moved = _git(workspace, "rev-parse", "HEAD")
    assert git.review_position(workspace, base_sha=base, head_sha=moved, old_sha=old, path=path, line=9) is None


def test_review_positions_require_literal_paths_and_exact_commit_oids(
    workspace: Path, review_history: tuple[str, str, str, str],
) -> None:
    base, old, head, path = review_history
    git = GitPublication(child_env)
    for invalid in ("../source.txt", "/source.txt", "x/../source.txt", ":(glob)*.txt", "source.txt\x00"):
        assert git.review_position(workspace, base_sha=base, head_sha=head, old_sha=old, path=invalid, line=10) is None
    blob = _git(workspace, "rev-parse", f"HEAD:{path}")
    for invalid in ("HEAD", f"{old}^{{commit}}", old[:12], blob):
        assert git.review_position(workspace, base_sha=base, head_sha=head, old_sha=invalid, path=path, line=10) is None


def test_review_positions_ignore_diff_helpers_and_bound_patch_output(
    workspace: Path, review_history: tuple[str, str, str, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    base, old, head, path = review_history
    marker = workspace / "helper-ran"
    helper = workspace / "diff-helper"
    helper.write_text(f"#!/bin/sh\nprintf ran > {marker}\n")
    helper.chmod(0o755)
    (workspace / ".gitattributes").write_text(f"{path} diff=review\n")
    _git(workspace, "config", "diff.review.command", str(helper))
    _git(workspace, "config", "diff.review.textconv", str(helper))

    git = GitPublication(child_env)
    assert git.review_position(workspace, base_sha=base, head_sha=head, old_sha=old, path=path, line=10) == 11
    assert not marker.exists()
    monkeypatch.setattr(git_publication, "_MAX_REVIEW_DIFF_BYTES", 128)
    assert git.review_position(workspace, base_sha=base, head_sha=head, old_sha=old, path=path, line=10) is None
    assert not marker.exists()
