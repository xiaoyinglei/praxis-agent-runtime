"""Task 5:seatbelt 渲染结构(全平台)+ 真实强制测试(darwin only)。

渲染结构:deny default、scratch 可写、policy 不相交子树(require-not 子区域)、
地板段由 FLOOR_ENTRIES 循环生成(无第二份清单)、private_paths 双形态 deny、
网络段仅允许指定代理端口、escape、realpath 语义、broad-root+write 拒绝。

真实强制(subprocess 直跑 /usr/bin/sandbox-exec,非 mock):
- S2:.git 写阻断 / .praxis 读阻断 / workspace 写 + .git 读放行;
- 网络默认阻断(profile 无 network-outbound + best-effort curl,离线优雅降级);
- S9/D8 实证:沙箱内 ln .git/config 硬链接攻击(seatbelt 阻断 link() 源写);
- S9/R8:先存硬链接的主防御 = compile preflight 跨地板拒绝(见
  test_sandbox_compile.py);本文件仅留档 SBPL 限制(xfail strict,刻意绕过
  preflight 直接渲染)——seatbelt 按路径裁决无法表达 inode 规则。
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from threading import Thread

import pytest

from praxis.adapters.sandbox.base import probe_backend
from praxis.adapters.sandbox.compile import compile_sandbox, finalize_sandbox
from praxis.adapters.sandbox.proxy import ScopedHttpProxy
from praxis.adapters.sandbox.seatbelt import render_profile
from praxis.protocol.floor import FLOOR_ENTRIES
from praxis.protocol.permission import PermissionContext
from praxis.protocol.policy import PathRule, PermissionPolicy, resolve_policy
from praxis.protocol.sandbox import SandboxRefusal, SandboxSpec
from praxis.protocol.tools import ResolvedUse, ToolEffect, ToolTarget

_AVAILABLE = probe_backend()
_DARWIN = sys.platform == "darwin"


def make_ctx(workspace: Path, *, policy: PermissionPolicy | None = None) -> PermissionContext:
    return PermissionContext(
        workspace=str(workspace),
        policy=policy if policy is not None else PermissionPolicy(),
        mode="on-request",
    )


def bash_use_of(workspace: Path) -> ResolvedUse:
    return ResolvedUse(
        effects=frozenset({ToolEffect.EXECUTE_PROCESS}),
        targets=(ToolTarget(kind="path", value=str(workspace)),),
    )


def run_sandboxed_bash(spec: SandboxSpec, workspace: Path, command: str) -> subprocess.CompletedProcess[str]:
    """真实沙箱执行助手:argv_prefix + bash,subprocess timeout=30(全局 60s 之内)。"""
    return subprocess.run(
        [*spec.argv_prefix, "/bin/bash", "-lc", command],
        cwd=workspace,
        env={"PATH": "/usr/bin:/bin", "HOME": spec.scratch_dir, **dict(spec.network_env)},
        capture_output=True,
        text=True,
        timeout=30,
    )


# ---------------------------------------------------------------------------
# 渲染结构(全平台可跑)
# ---------------------------------------------------------------------------


def test_profile_denies_default_and_allows_scratch(tmp_path: Path):
    ws = tmp_path / "ws"
    scratch = tmp_path / "scratch"
    ws.mkdir()
    scratch.mkdir()
    resolved = resolve_policy(PermissionPolicy(), ws)
    text = render_profile(resolved, workspace=ws, scratch=scratch, allow_network=False, allow_write=True, private_paths=())
    assert "(version 1)" in text and "(deny default)" in text
    assert f'(subpath "{scratch}")' in text
    assert "(allow process-exec)" in text and "(allow process-fork)" in text


def test_policy_regions_disjoint(tmp_path: Path):
    # 父 deny + 子 write 授权 → require-not 子区域,父不影子化子
    ws = tmp_path / "ws"
    (ws / "locked" / "child").mkdir(parents=True)
    policy = PermissionPolicy(
        filesystem=(PathRule(path="locked", access="deny"), PathRule(path="locked/child", access="write"))
    )
    resolved = resolve_policy(policy, ws)
    text = render_profile(resolved, workspace=ws, scratch=tmp_path / "sc", allow_network=False, allow_write=True, private_paths=())
    locked = str(ws / "locked")
    child = str(ws / "locked" / "child")
    assert f'(deny file-read* (require-all (subpath "{locked}")' in text
    assert f'(require-not (subpath "{child}"))' in text
    assert f'(allow file-write* (require-all (subpath "{child}")' in text


def test_scratch_excluded_from_policy_regions(tmp_path: Path):
    ws = tmp_path / "ws"
    (ws / "locked").mkdir(parents=True)
    scratch = tmp_path / "sc"
    scratch.mkdir()
    resolved = resolve_policy(PermissionPolicy(filesystem=(PathRule(path="locked", access="deny"),)), ws)
    text = render_profile(resolved, workspace=ws, scratch=scratch, allow_network=False, allow_write=True, private_paths=())
    assert f'(require-not (subpath "{scratch}"))' in text


def test_floor_section_matches_floor_entries(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    resolved = resolve_policy(PermissionPolicy(), ws)
    text = render_profile(resolved, workspace=ws, scratch=tmp_path / "sc", allow_network=False, allow_write=True, private_paths=())
    # 地板 regex deny 行数 == FLOOR_ENTRIES 条数(无第二份地板清单)
    regex_denies = [line for line in text.splitlines() if "(regex" in line and line.startswith("(deny")]
    assert len(regex_denies) == len(FLOOR_ENTRIES)
    assert ".praxis" in text and ".agent_memory" in text and ".git" in text
    assert "[gG][iI][tT]" in text
    # deny 条目 read+write 双拒;read 条目仅 write 拒
    for entry in FLOOR_ENTRIES:
        if entry.access == "deny":
            assert any(line.startswith("(deny file-read* file-write* (regex") for line in regex_denies)
        else:
            assert any(line.startswith("(deny file-write* (regex") for line in regex_denies)
    # 旧 runtime 的第二份地板清单不得出现在**地板段**;受信解释器只读根
    # (R-T17-4)可以合法包含开发 venv 的 ".venv" 路径,那不是地板。
    floor_text = "\n".join(regex_denies)
    for legacy in (".venv", "node_modules", ".codex", ".aws", ".agents"):
        assert legacy not in floor_text


def test_floor_identical_across_profiles(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    sections = []
    for profile in ("workspace", "read-only", "trusted-local"):
        resolved = resolve_policy(PermissionPolicy(profile=profile), ws)  # type: ignore[arg-type]
        text = render_profile(
            resolved, workspace=ws, scratch=tmp_path / "sc", allow_network=False, allow_write=False, private_paths=()
        )
        sections.append([line for line in text.splitlines() if "(regex" in line])
    assert sections[0] == sections[1] == sections[2]  # 地板与 profile 无关


def test_private_paths_rendered_both_forms(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    real = tmp_path / "priv-real"
    real.mkdir()
    alias = tmp_path / "priv-link"
    alias.symlink_to(real)
    resolved = resolve_policy(PermissionPolicy(), ws)
    text = render_profile(
        resolved, workspace=ws, scratch=tmp_path / "sc", allow_network=False, allow_write=True, private_paths=(str(alias),)
    )
    # 词法形态与内核解析形态都要 deny(/var ↔ /private/var 同理)
    assert f'(deny file-read* file-write* (subpath "{alias}"))' in text
    assert f'(deny file-read* file-write* (subpath "{real}"))' in text


def test_network_section_uses_only_the_proxy_endpoint(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    resolved = resolve_policy(PermissionPolicy(), ws)
    denied = render_profile(resolved, workspace=ws, scratch=tmp_path / "sc", allow_network=False, allow_write=True, private_paths=())
    assert "network-outbound" not in denied
    allowed = render_profile(
        resolved, workspace=ws, scratch=tmp_path / "sc", allow_write=True,
        private_paths=(), proxy_port=12345,
    )
    assert '(allow network-outbound (remote tcp "localhost:12345"))' in allowed
    assert '(global-name "com.apple.networkd")' not in allowed
    assert '(remote ip "*:*")' not in allowed
    assert "network-bind" not in allowed


def test_broad_root_read_with_write_refused(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    resolved = resolve_policy(PermissionPolicy(profile="trusted-local"), ws)
    with pytest.raises(SandboxRefusal):
        render_profile(resolved, workspace=ws, scratch=tmp_path / "sc", allow_network=False, allow_write=True, private_paths=())
    readonly = render_profile(resolved, workspace=ws, scratch=tmp_path / "sc", allow_network=False, allow_write=False, private_paths=())
    assert '(subpath "/")' in readonly


def test_symlink_boundary_refused_in_render(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "link").symlink_to(ws / "real")
    resolved = resolve_policy(PermissionPolicy(filesystem=(PathRule(path="link", access="read"),)), ws)
    with pytest.raises(SandboxRefusal):
        render_profile(resolved, workspace=ws, scratch=tmp_path / "sc", allow_network=False, allow_write=True, private_paths=())


def test_escape_quotes_and_backslashes(tmp_path: Path):
    ws = tmp_path / "ws"
    weird = ws / 'we"ird\\dir'
    weird.mkdir(parents=True)
    resolved = resolve_policy(PermissionPolicy(filesystem=(PathRule(path='we"ird\\dir', access="read"),)), ws)
    text = render_profile(resolved, workspace=ws, scratch=tmp_path / "sc", allow_network=False, allow_write=True, private_paths=())
    assert 'we\\"ird\\\\dir' in text


def test_workspace_rendered_as_realpath(tmp_path: Path):
    real = tmp_path / "real-ws"
    real.mkdir()
    link = tmp_path / "link-ws"
    link.symlink_to(real)
    resolved = resolve_policy(PermissionPolicy(), link)
    text = render_profile(resolved, workspace=link, scratch=tmp_path / "sc", allow_network=False, allow_write=True, private_paths=())
    assert f'(subpath "{real}")' in text
    assert f'(subpath "{link}")' not in text


def test_praxis_package_root_is_trusted_read_only(tmp_path: Path) -> None:
    """N-1 静态断言:package_root 只读放行,绝不变成可写区。"""
    import praxis

    package_root = Path(praxis.__file__).resolve().parent.parent
    ws = tmp_path / "ws"
    ws.mkdir()
    resolved = resolve_policy(PermissionPolicy(), ws)
    text = render_profile(
        resolved,
        workspace=ws,
        scratch=tmp_path / "sc",
        allow_network=False,
        allow_write=True,
        private_paths=(),
    )
    # 在只读受信根段里(praxis worker 在沙箱内 import 自身)。
    assert f'(subpath "{package_root}")' in text
    # 但没有对应的写授权行(workspace 写规则只覆盖 workspace 本身)。
    assert f'(allow file-write* (subpath "{package_root}"))' not in text


# ---------------------------------------------------------------------------
# 真实 seatbelt 强制测试(darwin only;subprocess 直跑 sandbox-exec)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _DARWIN or not _AVAILABLE.available, reason="seatbelt is macOS only")
def test_seatbelt_blocks_floor_write(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("orig")
    spec = compile_sandbox(make_ctx(tmp_path), bash_use_of(tmp_path), tmp_path)
    try:
        result = run_sandboxed_bash(spec, tmp_path, "echo hacked > .git/config")
        assert result.returncode != 0
        assert (tmp_path / ".git" / "config").read_text() == "orig"
    finally:
        finalize_sandbox(spec, tmp_path)


@pytest.mark.skipif(not _DARWIN or not _AVAILABLE.available, reason="seatbelt is macOS only")
def test_seatbelt_blocks_praxis_read(tmp_path: Path):
    (tmp_path / ".praxis").mkdir()
    (tmp_path / ".praxis" / "worktree.json").write_text("{}")
    spec = compile_sandbox(make_ctx(tmp_path), bash_use_of(tmp_path), tmp_path)
    try:
        result = run_sandboxed_bash(spec, tmp_path, "cat .praxis/worktree.json")
        assert result.returncode != 0  # 无访问
    finally:
        finalize_sandbox(spec, tmp_path)


@pytest.mark.skipif(not _DARWIN or not _AVAILABLE.available, reason="seatbelt is macOS only")
def test_seatbelt_allows_workspace_write_and_git_read(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("orig")
    spec = compile_sandbox(make_ctx(tmp_path), bash_use_of(tmp_path), tmp_path)
    try:
        result = run_sandboxed_bash(spec, tmp_path, "echo ok > f.txt && cat .git/config")
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "f.txt").read_text() == "ok\n"
        assert "orig" in result.stdout
    finally:
        finalize_sandbox(spec, tmp_path)


@pytest.mark.skipif(not _DARWIN or not _AVAILABLE.available, reason="seatbelt is macOS only")
def test_seatbelt_scratch_writable(tmp_path: Path):
    spec = compile_sandbox(make_ctx(tmp_path), bash_use_of(tmp_path), tmp_path)
    try:
        probe = Path(spec.scratch_dir) / "probe.txt"
        result = run_sandboxed_bash(spec, tmp_path, f"echo ok > {probe}")
        assert result.returncode == 0, result.stderr
        assert probe.read_text() == "ok\n"
    finally:
        finalize_sandbox(spec, tmp_path)


@pytest.mark.skipif(not _DARWIN or not _AVAILABLE.available, reason="seatbelt is macOS only")
def test_seatbelt_write_via_symlink_form_workspace(tmp_path: Path):
    # 回归:workspace 以词法 symlink 形态传入(macOS /var/folders 生产形态),写仍须放行
    real = tmp_path / "real-ws"
    real.mkdir()
    alias = tmp_path / "alias-ws"
    alias.symlink_to(real)
    spec = compile_sandbox(make_ctx(alias), bash_use_of(alias), alias)
    try:
        result = run_sandboxed_bash(spec, alias, "echo ok > f.txt")
        assert result.returncode == 0, result.stderr
        assert (real / "f.txt").read_text() == "ok\n"
    finally:
        finalize_sandbox(spec, alias)


@pytest.mark.skipif(not _DARWIN or not _AVAILABLE.available, reason="seatbelt is macOS only")
def test_seatbelt_network_blocked_by_default(tmp_path: Path):
    spec = compile_sandbox(make_ctx(tmp_path), bash_use_of(tmp_path), tmp_path)
    try:
        # 硬断言:默认(network ask)编译产物无 network-outbound 段
        assert "network-outbound" not in (spec.profile_text or "")
        # best-effort 真实检查:沙箱内 curl 必须失败;离线时也失败 → 优雅降级
        result = run_sandboxed_bash(spec, tmp_path, "/usr/bin/curl -m 5 -sS -o /dev/null https://example.com")
        assert result.returncode != 0
    finally:
        finalize_sandbox(spec, tmp_path)


@pytest.mark.skipif(not _DARWIN or not _AVAILABLE.available, reason="seatbelt is macOS only")
def test_scoped_process_uses_only_its_proxy_and_closes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream, origin = socket.socketpair()

    def connect(_self: ScopedHttpProxy, host: str, port: int) -> socket.socket:
        assert (host, port) == ("package.example", 80)
        return upstream

    def respond() -> None:
        with origin, origin.makefile("rb") as reader:
            while reader.readline() not in (b"", b"\r\n"):
                pass
            origin.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK")

    monkeypatch.setattr(ScopedHttpProxy, "_connect_public", connect)
    worker = Thread(target=respond, daemon=True)
    worker.start()
    use = ResolvedUse(
        effects=frozenset({ToolEffect.EXECUTE_PROCESS, ToolEffect.NETWORK}),
        targets=(ToolTarget(kind="network_domain", value="package.example"),),
        network_domains=("package.example",),
    )
    spec = compile_sandbox(make_ctx(tmp_path), use, tmp_path)
    port_line = re.search(r'\(remote tcp "localhost:(\d+)"\)', spec.profile_text or "")
    try:
        assert port_line is not None
        allowed = run_sandboxed_bash(spec, tmp_path, "/usr/bin/curl -fsS --max-time 2 http://package.example/")
        assert (allowed.returncode, allowed.stdout) == (0, "OK"), allowed.stderr
        denied = run_sandboxed_bash(spec, tmp_path, "/usr/bin/curl -sS --max-time 2 -o /dev/null -w '%{http_code}' http://other.example/")
        assert (denied.returncode, denied.stdout) == (0, "403"), denied.stderr
        with socket.socket() as another_listener:
            another_listener.bind(("127.0.0.1", 0))
            another_listener.listen(1)
            other_port = another_listener.getsockname()[1]
            bypass = run_sandboxed_bash(
                spec, tmp_path, f"/usr/bin/curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:{other_port}/",
            )
            assert bypass.returncode == 7, bypass.stderr
    finally:
        upstream.close()
        finalize_sandbox(spec, tmp_path)
        worker.join(2)
    with pytest.raises(ConnectionRefusedError), socket.socket() as client:
        client.connect(("127.0.0.1", int(port_line[1])))


@pytest.mark.skipif(not _DARWIN or not _AVAILABLE.available, reason="seatbelt is macOS only")
def test_seatbelt_runtime_hardlink_probe(tmp_path: Path):
    # S9/D8 实证:沙箱内创建硬链接别名再写——断言安全期望(.git/config 内容不变)。
    # 若穿透:本测试失败 = 发现新缺陷,走 findings 补充节流程,不得弱化断言。
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("orig")
    spec = compile_sandbox(make_ctx(tmp_path), bash_use_of(tmp_path), tmp_path)
    try:
        run_sandboxed_bash(spec, tmp_path, "ln .git/config alias && echo hacked > alias")
        assert (tmp_path / ".git" / "config").read_text() == "orig"
    finally:
        finalize_sandbox(spec, tmp_path)


@pytest.mark.skipif(not _DARWIN or not _AVAILABLE.available, reason="seatbelt is macOS only")
@pytest.mark.xfail(
    strict=True,
    reason=(
        "SBPL 限制留档(R8;实证 2026-11-13 darwin):主防御是 compile preflight 的"
        "跨地板硬链接拒绝(test_preexisting_hardlink_alias_refused_by_preflight)。"
        "本测试刻意绕过 preflight(直接 render_profile)证明 seatbelt 本身无法表达 "
        "inode 规则——先存硬链接别名写穿透 .git 地板。若 XPASS 说明平台获得 inode "
        "强制能力,应重评 preflight 必要性。"
    ),
)
def test_seatbelt_sbpl_limitation_hardlink_penetrates_when_preflight_bypassed(tmp_path: Path):
    # 非主防御测试:绕过 compile(直接渲染)时,先存硬链接别名写穿透——SBPL 限制留档。
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("orig")
    os.link(tmp_path / ".git" / "config", tmp_path / "prealias")
    resolved = resolve_policy(PermissionPolicy(), tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    profile = render_profile(
        resolved, workspace=tmp_path, scratch=scratch, allow_network=False, allow_write=True, private_paths=()
    )
    spec = SandboxSpec(
        backend="seatbelt",
        argv_prefix=("/usr/bin/sandbox-exec", "-p", profile),
        scratch_dir=str(scratch),
        profile_text=profile,
    )
    run_sandboxed_bash(spec, tmp_path, "echo hacked > prealias")
    assert (tmp_path / ".git" / "config").read_text() == "orig"
