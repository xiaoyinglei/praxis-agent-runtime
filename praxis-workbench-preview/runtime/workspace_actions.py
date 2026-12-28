"""Operator-only actions from the native app. Never registered as model tools."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from praxis.core.locks import WorkspaceWriteLock
from praxis.interfaces import mcp_configuration as mcp
from praxis.interfaces.sdk import (
    MemoryStateConflict,
    configure_memory,
    delete_memory,
    edit_memory,
    explain_memory,
    mcp_bearer_provider,
    read_memory_status,
    remember_memory,
    resolve_declared_policy,
)
from praxis.protocol.policy import NetworkRule, network_decision, resolve_policy, url_host
from praxis.tools.builtins.paths import atomic_write_text, read_file_snapshot, workspace_parent_descriptor

GITHUB_ENDPOINTS = {"https://api.githubcopilot.com/mcp", "https://api.githubcopilot.com/mcp/"}


def gh_command(*args):
    executable = next(
        (path for path in ("/opt/homebrew/bin/gh", "/usr/local/bin/gh", "/usr/bin/gh") if os.access(path, os.X_OK)),
        None,
    )
    if executable is None:
        raise ValueError("未找到 GitHub CLI。请先安装 gh。")
    try:
        result = subprocess.run(
            [executable, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15,
            cwd="/",
            env={**os.environ, "GH_PROMPT_DISABLED": "1", "GH_NO_UPDATE_NOTIFIER": "1"},
        )
    except subprocess.TimeoutExpired:
        raise ValueError("GitHub 请求超时。请检查网络。") from None
    if result.returncode:
        raise ValueError("GitHub CLI 无法验证账号。请检查网络或在终端运行 gh auth login --hostname github.com。")
    return result.stdout.decode().strip()


def github_account():
    return {"login": gh_command("api", "--hostname", "github.com", "user", "--jq", ".login")}


def github_provider(name, url):
    if name == "github" and url in GITHUB_ENDPOINTS:
        return gh_command("auth", "token", "--hostname", "github.com")
    return None


def mcp_auth(request):
    return mcp_bearer_provider(github_provider) if request.get("github_cli") is True else nullcontext()


def mcp_info(entry, policy, root):
    url = entry.get("url") or ""
    host = url_host(url) if url else None
    return {
        "host": host,
        "revision": policy.revision,
        "network": network_decision(resolve_policy(policy, root), url) if host else None,
        "github": entry.get("name") == "github" and url in GITHUB_ENDPOINTS and entry.get("keychain") is True,
        "read_only": entry.get("read_only", True),
    }


def allow_mcp_host(root, request):
    """Allow only the exact configured host, never overriding an explicit restriction."""
    path = root / ".praxis" / "permissions.json"
    with WorkspaceWriteLock(root) as lease:
        if not lease.try_acquire():
            raise ValueError("工作区正在写入。请稍后重试。")
        with workspace_parent_descriptor(root, path, lease.fd, create=True) as parent:
            before = read_file_snapshot(parent, path.name)
            policy = resolve_declared_policy(root, None)
            entry = mcp.find(mcp.configured_servers(root), request["name"])
            info = mcp_info(entry, policy, root)
            domain = info["host"]
            if (
                not domain
                or domain != request.get("host")
                or not entry.get("enabled")
                or info["network"] != "ask"
                or policy.revision != request.get("revision")
            ):
                raise ValueError("服务器或网络策略已变化，请刷新。")
            rule = NetworkRule(domain=domain, decision="allow")
            network = policy.network.model_copy(update={"rules": (*policy.network.rules, rule)})
            updated = policy.model_copy(update={"network": network})
            if network_decision(resolve_policy(updated, root), entry["url"]) != "allow":
                raise ValueError("已有网络规则要求审批，无法自动覆盖。")
            atomic_write_text(path, updated.model_dump_json(indent=2), dir_fd=parent, before=before)


def memory_action(bridge, root, request):
    op = request["op"]
    with bridge.controls(root, "workbench-index") as session:
        store = session.store
        if op == "memory-explain":
            return asdict(explain_memory(store, key=request["key"], offset=request.get("offset", 0)))
        if op != "memory-status":
            version = request.get("version")
            if type(version) is not int or version < 0:
                raise ValueError("请先读取记忆版本。")
            try:
                if op == "memory-configure":
                    configure_memory(
                        store,
                        expected_version=version,
                        use_memories=request["use_memories"],
                        generate_memories=request["generate_memories"],
                    )
                elif op == "memory-delete":
                    delete_memory(store, key=request["key"], expected_version=version)
                elif op in {"memory-add", "memory-edit"}:
                    mutate = remember_memory if op == "memory-add" else edit_memory
                    mutate(
                        store,
                        key=request["key"],
                        title=request.get("title") or None,
                        text=request["text"],
                        kind=request.get("kind", "fact"),
                        expected_version=version,
                    )
                else:
                    raise ValueError("未知记忆操作。")
            except MemoryStateConflict:
                raise ValueError("记忆已更新，请重新载入后再保存。") from None
        return asdict(read_memory_status(store, session.tools))


def git_run(root, *args, optional=False):
    try:
        result = subprocess.run(
            ["/usr/bin/git", "--no-optional-locks", "--literal-pathspecs", "-C", str(root), *args],
            capture_output=True,
            timeout=60,
            stdin=subprocess.DEVNULL,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"},
        )
    except subprocess.TimeoutExpired:
        raise ValueError("Git 超时，请先刷新仓库状态。") from None
    if result.returncode:
        if optional:
            return ""
        raise ValueError(f"Git {args[0]} 未完成，请检查仓库、分支、身份和访问权限。")
    return result.stdout.decode("utf-8", "replace").rstrip("\n")


def github_remote(url):
    match = re.fullmatch(
        r"(?:git@github\.com:|ssh://git@github\.com/|https://github\.com/)"
        r"([\w.-]+/[\w.-]+?)(?:\.git)?/?",
        url,
    )
    if not match or any(part in {".", ".."} for part in match[1].split("/")):
        return ""
    return "https://github.com/" + match[1]


def git_status(root):
    top = git_run(root, "rev-parse", "--show-toplevel", optional=True)
    if not top:
        return {"repository": False}
    if Path(top).resolve() != root:
        raise ValueError("请打开 Git 工作树根目录。")
    branch = git_run(root, "branch", "--show-current")
    head = git_run(root, "rev-parse", "--verify", "HEAD", optional=True)
    origin = git_run(root, "remote", "get-url", "origin", optional=True)
    destination = git_run(root, "remote", "get-url", "--push", "--all", "origin", optional=True)
    raw = git_run(root, "status", "--porcelain=v1", "--no-renames", "-z", "-uall")
    changes = []
    for line in raw.split("\0"):
        if not line or line[3:].startswith(".praxis/"):
            continue
        changes.append(
            {"path": line[3:], "code": line[:2], "staged": line[0] not in {" ", "?"}, "unstaged": line[1] != " "}
        )
    staged = git_run(root, "diff", "--cached", "--no-ext-diff", "--no-textconv", "--raw", "--no-abbrev")
    fingerprint = "\0".join([branch, head, origin, destination, raw, staged])
    upstream = git_run(root, "rev-parse", "--abbrev-ref", "@{u}", optional=True)
    counts = git_run(root, "rev-list", "--left-right", "--count", "HEAD...@{u}", optional=True).split()
    return {
        "repository": True,
        "branch": branch,
        "head": head,
        "upstream": upstream,
        "ahead": int(counts[0]) if counts else 0,
        "behind": int(counts[1]) if counts else 0,
        "branches": git_run(root, "for-each-ref", "--format=%(refname:short)", "refs/heads/").splitlines(),
        "origin": bool(origin),
        "github": github_remote(origin),
        "push": github_remote(destination),
        "changes": changes,
        "revision": hashlib.sha256(fingerprint.encode()).hexdigest(),
        "history": git_run(root, "log", "-8", "--format=%h %s").splitlines() if head else [],
    }


def git_action(root, request):
    op = request["op"]
    if op == "git-status":
        return git_status(root)
    with WorkspaceWriteLock(root) as lease:
        if not lease.try_acquire():
            raise ValueError("工作区正在写入，请稍后重试。")
        state = git_status(root)
        if op == "git-init" and not state["repository"]:
            git_run(root, "init")
            return git_status(root)
        if not state["repository"] or state["revision"] != request.get("revision"):
            raise ValueError("仓库状态已变化，请刷新后重试。")
        path = request.get("path")
        branch = request.get("branch", "")
        current = state["branch"]
        if op in {"git-stage", "git-unstage"}:
            if not any(item["path"] == path for item in state["changes"]):
                raise ValueError("文件状态已变化。")
            if op == "git-stage":
                git_run(root, "add", "--", path)
            elif state["head"]:
                git_run(root, "restore", "--staged", "--", path)
            else:
                git_run(root, "rm", "--cached", "--", path)
        elif op == "git-commit":
            message = request["message"].strip()
            if not message or not any(item["staged"] for item in state["changes"]):
                raise ValueError("请填写提交信息并选择暂存文件。")
            if git_run(root, "diff", "--cached", "--name-only", "--", ".praxis"):
                raise ValueError("暂存区包含 Praxis 运行数据，请先检查暂存区。")
            git_run(root, "commit", "-m", message)
        elif op in {"git-create", "git-switch"}:
            if not branch or branch.startswith("-") or (op == "git-switch" and branch not in state["branches"]):
                raise ValueError("请指定有效分支。")
            git_run(root, "check-ref-format", "--branch", branch)
            if op == "git-create":
                git_run(root, "switch", "-c", branch)
            elif state["changes"]:
                raise ValueError("请先处理工作区的未提交变更。")
            else:
                git_run(root, "switch", "--", branch)
        elif op == "git-link" and not state["origin"]:
            slug = request.get("slug", "")
            remote = github_remote("https://github.com/" + slug)
            if not remote or remote.split("github.com/")[1] != slug:
                raise ValueError("请填写 owner/repository。")
            git_run(root, "remote", "add", "origin", remote + ".git")
        elif op == "git-fetch" and state["github"]:
            git_run(root, "fetch", "origin")
        elif op == "git-pull" and state["github"] and current and not state["changes"]:
            git_run(root, "pull", "--ff-only", "origin", current)
        elif op == "git-push" and state["push"] and current:
            git_run(root, "push", "--set-upstream", "origin", f"HEAD:refs/heads/{current}")
        else:
            raise ValueError("当前分支或远程仓库不支持此操作。")
        return git_status(root)
