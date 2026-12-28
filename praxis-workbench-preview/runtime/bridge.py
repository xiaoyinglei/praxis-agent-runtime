"""Private newline-delimited JSON transport for the desktop application."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import stat
import subprocess
import sys
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from difflib import unified_diff
from functools import partial
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from attachment_import import desktop_attachments
from dotenv import dotenv_values
from markdown_it import MarkdownIt
from settings import (
    browser_setting,
    mcp_setting,
    model_dotenv_directory,
    model_dotenv_setting,
    model_setting,
    model_speed_choices,
    project_path,
    search_setting,
    skill_setting,
    skills,
)
from workspace_actions import git_action, github_account, mcp_auth, memory_action

from praxis.interfaces.chat import Chat
from praxis.interfaces.host_process import HostPaths, host_status, launch_host
from praxis.interfaces.sdk import (
    ArtifactStore,
    HostJobs,
    ModelApprovalReviewer,
    ModelConfigStore,
    ModelEntry,
    ModelOutputPreview,
    ScriptedAdapter,
    Session,
    available_catalog,
    bundled_catalog,
    catalog_entry,
    connect_mcp_servers,
    default_compact_limit,
    latest_plan,
    load_scripted_responses,
    model_adapter_for,
    open_session,
    open_session_controls,
    operator_tool_result,
    resolve_declared_policy,
    resolve_mcp_config_path,
    resolve_model_credential,
    verification_check,
    verification_checks,
)
from praxis.interfaces.workspace import task_permissions, workspace_usage
from praxis.protocol.attachments import MAX_ATTACHMENTS
from praxis.protocol.delivery import DeliveryConflictError, DeliveryUnavailableError
from praxis.protocol.floor import host_config_dir
from praxis.protocol.json import thaw_json
from praxis.protocol.models import REASONING_EFFORTS
from praxis.protocol.workspaces import CheckpointError

MODEL = "deepseek-flash"
DIRECT_MODELS = {MODEL: "DeepSeek Flash", "deepseek-v4-pro": "DeepSeek V4 Pro"}
ENDPOINT = "https://api.deepseek.com/v1"
MODES = {"ask", "on-request", "never", "bypass"}
RESUME_PAUSES = {"completion_waiting", "completion_blocked", "budget_contention"}
DIRECT_CREDENTIAL = "DEEPSEEK_API_KEY"
MAX_DOTENV_BYTES = 1024 * 1024
MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable(("table", "strikethrough")).disable("image")


@dataclass(frozen=True)
class PausedSession:
    turn_id: str
    review_model: str
    session: Session
    external_read_dirs: tuple[str, ...] = ()
    desktop_approval: bool = False


def effective_review_model(selection):
    if selection is None:
        selection = os.environ.get("PRAXIS_APPROVAL_MODEL", "").strip()
    return MODEL if selection == MODEL else ""


@dataclass(frozen=True)
class WorkbenchModel:
    model_id: str
    provider: str
    source: str
    entry: ModelEntry | None = None
    problem: str | None = None
    installation_credentials: bool = False
    legacy_default: bool = False

    @property
    def is_direct(self):
        if self.source == "direct":
            return True
        spec = self.entry.spec if self.entry else None
        return bool(
            spec
            and spec.wire_model_id in DIRECT_MODELS
            and spec.provider == "openai-compatible"
            and (spec.base_url or "").rstrip("/") in {ENDPOINT, "https://api.deepseek.com"}
        )

    @property
    def efforts(self):
        return REASONING_EFFORTS if self.is_direct else ()

    @property
    def credential_identity(self):
        if self.source == "direct":
            return DIRECT_CREDENTIAL, ENDPOINT
        spec = self.entry.spec if self.entry else None
        if spec and spec.provider == "openai-compatible" and spec.api_key_env and spec.base_url:
            return spec.api_key_env, spec.base_url.rstrip("/")
        return None


def credentials_from_file(root, names):
    if not names or os.environ.get("PRAXIS_DISABLE_DOTENV") == "1":
        return {}
    try:
        fd = os.open(root / ".env", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            metadata = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1
                or metadata.st_uid != os.getuid()
                or metadata.st_size > MAX_DOTENV_BYTES
            ):
                return {}
            raw = stream.read(MAX_DOTENV_BYTES + 1)
        if len(raw) > MAX_DOTENV_BYTES:
            return {}
        values = dotenv_values(stream=StringIO(raw.decode("utf-8")), interpolate=False)
    except (OSError, UnicodeError):
        return {}
    return {
        name: value.strip()
        for name in names
        if (value := values.get(name)) and value.strip() and all(ord(char) >= 32 for char in value)
    }


def markdown_blocks(text):
    """Send display data only. The native client never evaluates HTML or scripts."""
    blocks = []
    lists = []
    marker = ""
    heading = quote = 0
    table = None
    for token in MARKDOWN.parse(text):
        kind = token.type
        if kind in {"ordered_list_open", "bullet_list_open"}:
            lists.append(int(token.attrGet("start") or 1) if kind == "ordered_list_open" else None)
        elif kind in {"ordered_list_close", "bullet_list_close"}:
            lists.pop()
        elif kind == "list_item_open":
            marker = "• " if lists[-1] is None else f"{lists[-1]}. "
            if lists[-1] is not None:
                lists[-1] += 1
        elif kind == "heading_open":
            heading = int(token.tag[1:])
        elif kind == "heading_close":
            heading = 0
        elif kind == "blockquote_open":
            quote += 1
        elif kind == "blockquote_close":
            quote -= 1
        elif kind == "table_open":
            table = []
            blocks.append({"kind": "table", "rows": table})
        elif kind == "tr_open":
            table.append([])
        elif kind == "table_close":
            table = None
        elif kind == "inline" and table is not None:
            table[-1].append(token.content)
        elif kind == "inline":
            blocks.append({"kind": "text", "heading": heading, "quote": quote, "indent": len(lists),
                           "marker": marker, "text": token.content})
            marker = ""
        elif kind in {"code_block", "fence"}:
            blocks.append({"kind": "code", "text": token.content, "language": token.info.strip()})
        elif kind == "hr":
            blocks.append({"kind": "divider"})
    return blocks


def wire_item(item, redact, *, workspace=None):
    payload = thaw_json(item.payload)
    if item.kind == "model_response":
        payload["reasoning_present"] = bool(payload.pop("reasoning", None) or payload.get("reasoning_content"))
        payload.pop("reasoning_content", None)
        payload["has_text"] = bool(payload.get("content"))
        payload["tool_call_count"] = len(payload.get("tool_calls") or ())
    if workspace and item.kind == "approval_request" and payload.get("name") == "verify_changes":
        name = payload.get("input", {}).get("check")
        try:
            command, _, revision = verification_check(workspace, name)
        except DeliveryUnavailableError:
            pass
        else:
            if {"kind": "verification_check", "value": f"{name}:{revision}"} in payload.get("targets", []):
                payload["command_preview"] = command
    payload = json.loads(redact(json.dumps(payload)))
    if item.kind == "model_response" and isinstance(content := payload.get("content"), str) and content:
        payload["blocks"] = markdown_blocks(redact(content))
    return {
        "seq": item.seq,
        "id": item.item_id,
        "turn": item.turn_id,
        "kind": item.kind,
        "at": item.created_at,
        "payload": payload,
    }


def review_patch(path, before, after, old_mode, new_mode):
    if before is None or after is None or b"\0" in before or b"\0" in after:
        return None
    try:
        left = StringIO(before.decode("utf-8"), newline="\n").readlines()
        right = StringIO(after.decode("utf-8"), newline="\n").readlines()
    except UnicodeDecodeError:
        return None
    label = path if path.isprintable() else json.dumps(path, ensure_ascii=True)
    lines = unified_diff(left, right, f"a/{label}" if old_mode is not None else "/dev/null",
                         f"b/{label}" if new_mode is not None else "/dev/null")
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines)


def git(root, *args, allowed=(0,)):
    proc = subprocess.run(
        ["/usr/bin/git", "--no-optional-locks", "-C", str(root), *args],
        capture_output=True,
        timeout=8,
        check=False,
    )
    if proc.returncode not in allowed:
        raise ValueError("当前目录不是有初始提交的 Git 工作树，或 Git 读取失败。")
    return proc.stdout


def workspace_diff(root):
    if Path(git(root, "rev-parse", "--show-toplevel").decode().strip()).resolve() != root:
        raise ValueError("请选择 Git 工作树的根目录查看变更。")
    tracked = git(root, "diff", "--name-only", "--no-renames", "-z", "HEAD").split(b"\0")
    new = git(root, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0")
    paths = dict.fromkeys(
        path.decode(errors="surrogateescape")
        for path in tracked + new
        if path and not path.startswith(b".praxis/")
    )
    files = []
    for name in list(paths)[:80]:
        path = root / name
        if name.encode(errors="surrogateescape") in new:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 500_000:
                files.append({"path": name, "patch": "", "limited": True})
                continue
            patch = git(
                root,
                "diff",
                "--no-index",
                "--no-ext-diff",
                "--no-textconv",
                "--",
                "/dev/null",
                name,
                allowed=(0, 1),
            )
        else:
            patch = git(
                root,
                "--literal-pathspecs",
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--no-renames",
                "HEAD",
                "--",
                name,
            )
        files.append(
            {"path": name, "patch": patch[:500_000].decode(errors="replace"), "limited": len(patch) > 500_000}
        )
    return {"files": files, "total": len(paths), "head": git(root, "rev-parse", "HEAD").decode().strip()}


def send(packet):
    try:
        sys.stdout.write(json.dumps(packet, separators=(",", ":")) + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        pass


def require_int(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} 无效。")
    return value


class Bridge:
    def __init__(self, script, script_delay=0.0):
        self.script = script
        self.script_delay = script_delay
        self.tasks = {}
        self.running_sessions = {}
        self.paused_sessions = {}
        self.starting_modes = {}
        self.recovered = set()
        self.secrets = set()
        self.mcp_statuses = {}
        self.mcp_names = {}
        self.mcp_lock = asyncio.Lock()
        self.settings_tasks = set()
        self.temporary_config = TemporaryDirectory(prefix="praxis-workbench-config-")

    @contextmanager
    def controls(self, root, thread, mode=None):
        session = open_session_controls(root, thread_id=thread, mode=mode)
        try:
            if root not in self.recovered:
                session.recover_interrupted()
                self.recovered.add(root)
            yield session
        finally:
            session.close()

    def record_mcp(self, root, bundle):
        self.mcp_statuses[root] = bundle.statuses
        self.mcp_names[root] = [tool.definition.name for tool in bundle.tools] if bundle.statuses else []

    def redact(self, value):
        for secret in tuple(self.secrets):
            value = value.replace(secret, "[已隐藏凭据]")
        return value

    def turn_view(self, session, turn, *, locally_running=False):
        result = session.result(turn.turn_id)
        status_seq = session.status_seq(turn.turn_id)
        requested_mode = None
        reviewing = None
        if result.status.value == "paused" and result.reason == "approval_required" and status_seq:
            pause = session.items(after_seq=status_seq - 1, limit=1)
            request_seq = pause[0].payload.get("approval_request_seq") if pause else None
            if type(request_seq) is int and request_seq > 0:
                requests = session.items(after_seq=request_seq - 1, limit=1)
                if requests and requests[0].seq == request_seq:
                    requested_mode = requests[0].payload.get("approval_mode")
                if locally_running and any(item.request_seq == request_seq for item in result.pending_approvals):
                    review = next(
                        (
                            item
                            for item in reversed(session.items(after_seq=status_seq))
                            if item.kind == "approval_review"
                            and item.turn_id == turn.turn_id
                            and item.payload.get("request_seq") == request_seq
                            and item.payload.get("pause_seq") == status_seq
                        ),
                        None,
                    )
                    if review and review.payload.get("phase") == "started":
                        reviewing = request_seq
        host_owned = (
            result.status.value == "paused"
            and status_seq is not None
            and HostJobs(session).owns_pause(turn.turn_id, status_seq)
        )
        return {
            "id": turn.turn_id,
            "status": result.status.value,
            "model": turn.binding.get("model_alias") or turn.binding.get("model"),
            "effort": turn.binding.get("reasoning_effort"),
            "reason": self.redact(result.reason or ""),
            "verification": result.verification,
            "verification_version": self.redact(result.verification_version or ""),
            "verification_checks": [self.redact(name) for name in result.verification_checks],
            "verification_proof_ids": result.verification_proof_ids,
            "status_seq": status_seq,
            "started_at": turn.created_at,
            "updated_at": turn.updated_at,
            "finished_at": turn.updated_at
            if result.status.value in {"completed", "failed", "cancelled"}
            else None,
            "requested_mode": requested_mode,
            "full_access": turn.binding.get("workbench_full_access") is True,
            "reviewing": reviewing,
            "host_owned": host_owned,
            "pending": [
                {
                    "seq": item.request_seq,
                    "call": item.call_id,
                    "tool": item.tool_name,
                    "effects": item.effects,
                    "digest": item.args_digest,
                }
                for item in result.pending_approvals
            ],
            "unknown": result.unknown_calls,
            "resolutions": [
                {"state": item.state, "id": item.resolution_id, "call": item.call_id, "window": item.window_seq,
                 "tool": item.tool_name, "actions": item.actions, "path": self.redact(item.path or "")}
                for item in result.pending_resolutions
            ],
            "ready": [item.request_seq for item in session.ready_approvals() if item.turn_id == turn.turn_id],
            "can_resume": result.status.value == "interrupted"
            or (result.status.value == "paused" and result.reason in RESUME_PAUSES),
        }

    def view(self, req, root, thread, mode):
        limit = min(require_int(req.get("limit", 80), "页大小", 1), 200)
        with self.controls(root, thread, mode) as session:
            if "after" in req:
                items = session.items(after_seq=require_int(req["after"], "历史序号"), limit=limit)
                edge = "after"
                has_more = len(items) == limit
            elif "around" in req:
                seq = require_int(req["around"], "历史锚点", 1)
                before = session.recent_items(limit=limit, before_seq=seq)
                items = before + session.items(after_seq=seq - 1, limit=limit)
                edge = "around"
                has_more = len(before) == limit
            else:
                before = req.get("before")
                if before is not None:
                    require_int(before, "历史序号", 1)
                items = session.recent_items(limit=limit, before_seq=before)
                edge = "before"
                has_more = len(items) == limit
            turn = next(iter(session.recent_turns(limit=1)), None)
            turn_info = (
                self.turn_view(
                    session,
                    turn,
                    locally_running=(root, thread) in self.running_sessions,
                )
                if turn
                else None
            )
            review = []
            plan = None
            review_turn = (
                turn.turn_id
                if turn and turn.status in {"completed", "failed", "cancelled"}
                and turn.binding.get("operator_tool") is None
                else None
            )
            if turn and ("after" not in req or items):
                facts = session.store.read_turn_items(turn.turn_id)
                if turn.binding.get("operator_tool") == "verify_changes":
                    command = next((item for item in facts if item.kind == "operator_request"), None)
                    declared = command.payload.get("tool_calls", ()) if command else ()
                    args = declared[0].get("input", {}) if declared else {}
                    source = args.get("source_turn_id")
                    if checkpoint := args.get("checkpoint_id"):
                        source = next((
                            item.turn_id for item in reversed(session.items())
                            if item.kind == "turn_review"
                            and item.payload.get("checkpoint", {}).get("checkpoint_id") == checkpoint
                        ), None)
                    if isinstance(source, str):
                        try:
                            primary = session.status(source)
                        except ValueError:
                            primary = None
                        if primary and primary.thread_id == thread:
                            facts = session.store.read_turn_items(source) + facts
                            review_turn = source
                            turn_info["model"] = primary.binding.get("model_alias") or primary.binding.get("model")
                plan = latest_plan(facts)
                for item in facts:
                    if item.kind in {
                        "tool_dispatch",
                        "tool_result",
                        "model_attempt",
                        "model_response",
                        "approval_request",
                        "approval_decision",
                        "approval_review",
                        "summary",
                    }:
                        record = wire_item(item, self.redact, workspace=root)
                        if item.kind in {"model_response", "summary"}:
                            estimate = (record["payload"].get("context") or {}).get("input_estimate")
                            record["payload"] = {
                                key: value
                                for key, value in record["payload"].items()
                                if key in {"usage", "reasoning_present", "has_text", "tool_call_count"}
                            }
                            if type(estimate) is int and estimate >= 0:
                                record["payload"]["input_estimate"] = estimate
                        review.append(record)
            draft_revision, draft = session.draft_snapshot()
            return {
                "items": [wire_item(item, self.redact, workspace=root) for item in items],
                "has_more": has_more,
                "edge": edge,
                "busy": (root, thread) in self.tasks,
                "turn": turn_info,
                "plan": asdict(plan) if plan else None,
                "review": review,
                "review_turn": review_turn,
                "draft_revision": draft_revision,
                "draft": self.draft_view(draft),
            }

    def turn_diff(self, root, thread, mode, turn_id):
        with self.controls(root, thread, mode) as session:
            snapshot, changes, partial_coverage = session.review_turn(turn_id)
            attempts = []
            matches = None
            if snapshot:
                for item in session.items():
                    if item.kind != "operator_request" or item.turn_id is None:
                        continue
                    calls = item.payload.get("tool_calls", ())
                    args = calls[0].get("input", {}) if calls else {}
                    if args.get("checkpoint_id") != snapshot.checkpoint_id:
                        continue
                    result = operator_tool_result(session.store.read_turn_items(item.turn_id), "verify_changes")
                    if result:
                        verdict = session.result(item.turn_id, compare_workspace=matches is None)
                        if verdict.workspace_matches_verification is not None:
                            matches = verdict.workspace_matches_verification
                        attempts.append({
                            **wire_item(result, self.redact), "check": self.redact(args["check"]),
                            "verification": verdict.verification,
                        })
            files = []
            remaining = 1_000_000
            for file in changes:
                patch = review_patch(file.path, file.before, file.after, file.before_mode, file.after_mode)
                if patch is not None:
                    patch = self.redact(patch)
                    size = len(patch.encode("utf-8"))
                    if size > remaining:
                        patch = None
                    else:
                        remaining -= size
                files.append({
                    "path": self.redact(file.path), "patch": patch, "limited": patch is None,
                    "before_mode": file.before_mode, "after_mode": file.after_mode,
                })
            try:
                configured = [self.redact(name) for name in verification_checks(root)]
            except DeliveryUnavailableError:
                configured = []
            return {
                "turn": turn_id, "files": files, "checks": attempts, "partial": partial_coverage,
                "workspace_matches_verification": matches,
                "configured_checks": configured,
                "snapshot": snapshot.checkpoint_id if snapshot else None,
                "unsupported": len(snapshot.unsupported) if snapshot else 0,
            }

    @staticmethod
    def draft_view(draft):
        return (
            None
            if draft is None
            else {
                "text": draft.text,
                "revision": draft.revision,
                "editable": draft.editable,
                "turn": draft.turn_id,
                "attachments": [attachment.payload() for attachment in draft.attachments],
                "skill": draft.skill,
                "share_browser": draft.share_browser,
            }
        )

    def model_catalog(self, root):
        entries = {}
        default = None
        if (host_config_dir() / "config.sqlite").is_file():
            with closing(ModelConfigStore()) as store:
                entries = {
                    item.spec.model_id: WorkbenchModel(item.spec.model_id, item.connection.name, "praxis", item)
                    for item in store.list_models()
                }
                default = store.default_model()
        for name in DIRECT_MODELS:
            if name not in entries:
                entries[name] = WorkbenchModel(
                    name, "deepseek", "direct", self.direct_entry(name), installation_credentials=True
                )
        try:
            previous, origins = available_catalog(root or Path.cwd())
        except (ValueError, OSError, KeyError, TypeError, RuntimeError):
            previous = bundled_catalog()
            origins = dict.fromkeys(previous.models, "builtin")
        for name, origin in origins.items():
            if name in entries:
                continue
            model = previous.models[name]
            source = "personal" if origin == "user" else "catalog"
            try:
                entry = catalog_entry(previous, name)
                entries[name] = WorkbenchModel(
                    name, model.provider_name or model.provider.value, source, entry,
                    installation_credentials=origin in {"builtin", "user"},
                )
            except (ValueError, TypeError):
                entries[name] = WorkbenchModel(name, "", source, problem="此模型配置与当前内核不兼容。")
        if previous.default_model in entries:
            name = previous.default_model
            entries[name] = replace(entries[name], legacy_default=True)
        return entries, default or previous.default_model

    def workspace_credentials(self, root, entries):
        endpoints = {}
        installed_names = set()
        for choice in entries:
            if identity := choice.credential_identity:
                name, endpoint = identity
                endpoints.setdefault(name, set()).add(endpoint)
                if choice.installation_credentials:
                    installed_names.add(name)
        # The flat dotenv format cannot disambiguate one environment name assigned to two endpoints.
        unique = {name for name, targets in endpoints.items() if len(targets) == 1}
        installation = Path(os.environ.get("PRAXIS_WORKBENCH_MODEL_CONFIG_ROOT", ""))
        selected = model_dotenv_directory()
        workspace = credentials_from_file(selected, unique) if selected is not None else {}
        if root is not None and root != selected:
            workspace.update(credentials_from_file(root, unique))
        bundled = (
            credentials_from_file(installation, unique & installed_names) if installation.is_absolute() else {}
        )
        return workspace, bundled

    def model_access(self, choice, resolved, workspace, bundled):
        if choice.problem:
            return choice.problem, None
        if choice.source != "direct":
            spec = choice.entry.spec
            if spec.provider == "ollama":
                return None, None
            if spec.provider != "openai-compatible":
                return "当前内核没有此连接的运行适配器。", None
        identity = choice.credential_identity
        if identity is None:
            return "此连接缺少凭据或端点设置。", None
        if identity not in resolved:
            try:
                credential = (
                    self.direct_credential()
                    if identity == (DIRECT_CREDENTIAL, ENDPOINT)
                    else resolve_model_credential(*identity)
                )
            except (OSError, ValueError, subprocess.SubprocessError):
                resolved[identity] = "暂时无法读取此连接的凭据。", None
            else:
                resolved[identity] = None, credential
        problem, credential = resolved[identity]
        if not credential:
            credential = workspace.get(identity[0]) or (
                bundled.get(identity[0]) if choice.installation_credentials else None
            )
        return (None, credential) if credential else (problem or "未找到此连接的凭据。", None)

    def model_rows(self, root):
        entries, default = self.model_catalog(root)
        workspace, bundled = self.workspace_credentials(root, entries.values())
        resolved = {}
        rows = []
        for choice in entries.values():
            problem, _ = self.model_access(choice, resolved, workspace, bundled)
            spec = choice.entry.spec if choice.entry else None
            rows.append(
                {
                    "id": choice.model_id,
                    "label": DIRECT_MODELS.get(choice.model_id, choice.model_id)
                    if choice.is_direct
                    else choice.model_id,
                    "provider": choice.provider,
                    "source": choice.source,
                    "efforts": choice.efforts,
                    "is_default": choice.model_id == default,
                    "available": problem is None,
                    "reason": problem,
                    "legacy_default": choice.legacy_default,
                    "context_tokens": spec.context_window_tokens if spec else None,
                    "output_tokens": spec.max_output_tokens if spec else None,
                    "compact_tokens": spec.auto_compact_token_limit if spec else None,
                    "default_compact_tokens": default_compact_limit(spec) if spec else None,
                    "speed_choices": model_speed_choices(spec),
                    "speed": spec.provider_options.get("service_tier") if spec else None,
                }
            )
        return rows

    def select_model(self, root, model, *, require_direct=False):
        entries, default = self.model_catalog(root)
        if model is None:
            model = default
        if not isinstance(model, str) or model not in entries:
            raise ValueError("这个模型不在当前目录中，请重新选择已配置的模型。")
        choice = entries[model]
        if require_direct and not choice.is_direct:
            choice = WorkbenchModel(model, "deepseek", "direct", installation_credentials=True)
        workspace, bundled = self.workspace_credentials(root, (*entries.values(), choice))
        problem, credential = self.model_access(choice, {}, workspace, bundled)
        if problem:
            raise ValueError(problem)
        return choice, credential

    def model_config(self, choice):
        if choice.source == "direct":
            return self.direct_config(choice.model_id)
        return self.model_store(choice.entry)

    @staticmethod
    def model_store(entry):
        store = ModelConfigStore(Path(":memory:"))
        try:
            store.import_model(entry, expected_revision=store.revision)
        except BaseException:
            store.close()
            raise
        return store

    def model_session(
        self, root, thread, mode, turn, model, effort, *, review_model=None, bundle=None, external_read_dirs=(),
        desktop_approval=False, enable_memory=False,
    ):
        if turn:
            with self.controls(root, thread, mode) as controls:
                binding = controls.status(turn).binding
            if binding.get("operator_tool"):
                return open_session_controls(root, thread_id=thread, mode=mode)
        else:
            binding = {}
        integration = {"extra_tools": bundle.tools, "integrations": (bundle,)} if bundle else {}
        if enable_memory:
            integration["enable_memory"] = True
        if self.script:
            with self.controls(root, thread, mode) as controls:
                progress = controls.model_response_count(turn) if turn else 0
            adapter = ScriptedAdapter(
                load_scripted_responses(self.script)[progress:], delay_seconds=self.script_delay
            )
            return open_session(
                root,
                adapter,
                thread_id=thread,
                mode=mode,
                resume_turn_id=turn,
                reasoning_effort=effort,
                approval_review_model="",
                external_read_dirs=external_read_dirs,
                desktop_approval=desktop_approval,
                **integration,
            )
        if turn:
            model = binding.get("model_alias") or binding.get("model")
            effort = binding.get("reasoning_effort")
            if not isinstance(model, str) or not model:
                raise ValueError("当前轮次没有可用的历史模型绑定。")
        choice, credential = self.select_model(root, model)
        model = choice.model_id
        store = self.model_config(choice)
        review_store = None
        try:
            spec = store.resolve_spec(model)
            if turn and binding.get("model_alias") and spec.wire_model_id != binding.get("model"):
                raise ValueError("历史轮次绑定的供应商模型已变更，请恢复原配置后重试。")
            if credential:
                self.secrets.add(credential)
            reviewer = None
            if effective_review_model(review_model) == MODEL:
                try:
                    if model == MODEL and choice.is_direct:
                        review_store, review_credential = store, credential
                    else:
                        review_choice, review_credential = self.select_model(root, MODEL, require_direct=True)
                        review_store = self.model_config(review_choice)
                    if review_credential:
                        self.secrets.add(review_credential)
                        review_spec = review_store.resolve_spec(MODEL)
                        reviewer = ModelApprovalReviewer(
                            model_adapter_for(review_spec, review_credential), unit_costs=review_spec.cost,
                        )
                except (ValueError, OSError, subprocess.SubprocessError):
                    # A missing optional review credential leaves human approval available.
                    pass
            return open_session(
                root,
                model=model,
                config_store=store,
                mode=mode,
                thread_id=thread,
                resume_turn_id=turn,
                reasoning_effort=effort,
                approval_reviewer=reviewer,
                approval_review_model="",
                model_api_key=credential,
                external_read_dirs=external_read_dirs,
                desktop_approval=desktop_approval,
                **integration,
            )
        finally:
            if review_store is not None and review_store is not store:
                review_store.close()
            store.close()

    def direct_config(self, model):
        return self.model_store(self.direct_entry(model))

    @staticmethod
    def direct_entry(model):
        entry = catalog_entry(bundled_catalog(), model)
        if model not in DIRECT_MODELS or (entry.spec.api_key_env, entry.spec.base_url) != (DIRECT_CREDENTIAL, ENDPOINT):
            raise ValueError("直连模型与凭据端点不匹配。")
        return entry

    def direct_credential(self):
        credential = resolve_model_credential(DIRECT_CREDENTIAL, ENDPOINT)
        if not credential:
            config = Path(os.environ.get("PRAXIS_CONFIG_DIR", Path.home() / ".config" / "praxis"))
            for path in (config / "deepseek.key", config / "credentials" / "deepseek.key"):
                if path.is_file():
                    credential = path.read_text(encoding="utf-8").strip()
                    if credential:
                        break
        return credential

    async def observe(self, operation, session, root, thread):
        subscription = session.subscribe(model_preview=True)
        try:
            async with asyncio.TaskGroup() as group:
                task = group.create_task(operation())
                while not task.done() or not subscription.queue.empty():
                    try:
                        notice = await asyncio.wait_for(subscription.queue.get(), timeout=0.06)
                    except TimeoutError:
                        continue
                    if isinstance(notice, ModelOutputPreview):
                        send(
                            {
                                "event": "stream",
                                "workspace": str(root),
                                "thread": thread,
                                "turn": notice.turn_id,
                                "attempt": notice.attempt,
                                "phase": notice.phase,
                                "text": self.redact(notice.text),
                                "seq": notice.response_seq,
                                "activity": notice.activity,
                                "usage": asdict(notice.usage) if notice.usage is not None else None,
                            }
                        )
            result = task.result()
            if isinstance(result, str) and result.startswith(("error:", "busy:")):
                raise ValueError(result)
            return result
        finally:
            session.unsubscribe(subscription)

    async def drive(self, op, req, root, thread, mode, turn):
        with mcp_auth(req):
            await self._drive(op, req, root, thread, mode, turn)

    async def _drive(self, op, req, root, thread, mode, turn):
        session = None
        bundle = None
        key = (root, thread)
        try:
            background = req.get("background") is True and op not in {"verify", "mode"}
            desktop_approval = req.get("desktop_approval") is True and not background and op != "verify"
            directories = req.get("external_read_dirs", [])
            if not isinstance(directories, list) or not all(
                isinstance(path, str) and Path(path).is_absolute() and "\0" not in path for path in directories
            ):
                raise ValueError("外部目录授权无效。")
            external_read_dirs = tuple(directories) if not background and op != "verify" else ()
            review_model = effective_review_model((req["review_model"] or "") if "review_model" in req else None)
            cached = self.paused_sessions.pop(key, None) if op != "verify" else None
            if cached is not None:
                if (not background and cached.turn_id == turn and cached.review_model == review_model
                        and cached.external_read_dirs == external_read_dirs
                        and cached.desktop_approval == desktop_approval):
                    session = cached.session
                    session.set_permission_mode(mode)
                else:
                    await cached.session.aclose()
            if session is None and (op == "verify" or background):
                session = await asyncio.to_thread(open_session_controls, root, thread_id=thread, mode=mode)
            elif session is None:
                mcp_options = {}
                if req.get("enable_memory") is True and not turn:
                    mcp_options["enable_memory"] = True
                if external_read_dirs:
                    mcp_options["external_read_dirs"] = external_read_dirs
                if desktop_approval:
                    mcp_options["desktop_approval"] = True
                if resolve_mcp_config_path(root) is not None:
                    policy = resolve_declared_policy(root, None)
                    bundle = await connect_mcp_servers(root, policy=policy)
                    self.record_mcp(root, bundle)
                    mcp_options["bundle"] = bundle
                session = await asyncio.to_thread(
                    self.model_session,
                    root,
                    thread,
                    mode,
                    turn,
                    req.get("model"),
                    req.get("effort"),
                    review_model=review_model,
                    **mcp_options,
                )
            self.running_sessions[(root, thread)] = session
            starting_mode = self.starting_modes.pop((root, thread), None)
            if starting_mode and mode != "bypass" and session.active_turn_id is None and not turn:
                session.set_permission_mode(starting_mode, at_next_dispatch=True)
            chat = Chat(session, background=background)
            if op == "submit":
                revision, draft = session.draft_snapshot()
                if revision != req["revision"]:
                    raise ValueError("草稿已更新，请重新核对后发送。")
                attachments = draft.attachments if draft and draft.editable else ()
                skill = draft.skill if draft and draft.editable else None
                share_browser = bool(draft and draft.editable and draft.share_browser)
                operation = partial(
                    chat.submit_editor,
                    req["text"],
                    attachments,
                    revision,
                    skill=skill,
                    share_browser=share_browser,
                )
            elif op == "decide":
                if session.status_seq(turn) != req["pause"]:
                    raise ValueError("审批暂停位置已变化，请重新核对原请求。")
                operation = partial(chat.respond_to_approval, turn, req["request"], req["verdict"])
            elif op == "resume":
                operation = partial(
                    chat.perform,
                    partial(
                        chat.resume, turn, confirm=req.get("confirm") is True,
                        reconcile=req.get("reconcile"), resolutions=req.get("resolutions"),
                    ),
                )
            elif op == "mode":
                if session.status_seq(turn) != req["pause"]:
                    raise ValueError("审批暂停位置已变化，请重新核对原请求。")
                operation = partial(chat.perform, partial(session.resume, turn))
            else:
                checkpoint = req.get("checkpoint")
                operation = (
                    partial(session.verify_changes, req["check"], checkpoint_id=checkpoint)
                    if checkpoint else partial(session.verify_changes, req["check"], current=True, source_turn_id=turn)
                )
            result = await self.observe(operation, session, root, thread)
            if not background and op != "verify" and getattr(result, "status", None) == "paused":
                self.paused_sessions[key] = PausedSession(
                    result.turn_id, review_model, session, external_read_dirs, desktop_approval,
                )
                session = None
                bundle = None  # The paused Session still owns its MCP connections.
        except Exception as exc:
            send(
                {
                    "event": "operation_error",
                    "workspace": str(root),
                    "thread": thread,
                    "message": self.redact(str(exc) if isinstance(exc, ValueError) else type(exc).__name__),
                }
            )
        finally:
            try:
                if session:
                    await session.aclose()
                if bundle:
                    await bundle.aclose()
            finally:
                self.running_sessions.pop((root, thread), None)
                self.starting_modes.pop((root, thread), None)
                self.tasks.pop((root, thread), None)
                send({"event": "settled", "workspace": str(root), "thread": thread})

    async def handle(self, req):
        op = req["op"]
        if op == "github-account":
            return await asyncio.to_thread(github_account)
        if op in {"plugin-status", "plugin-install", "plugin-enable", "plugin-disable"}:
            return await asyncio.to_thread(browser_setting, op)
        if op in {"model-check", "model-check-existing", "model-save", "model-default", "model-task-save"}:
            return await model_setting(self, req, project_path(req["workspace"]) if req.get("workspace") else None)
        if op == "approval-review-status":
            enabled = req.get("review_model") == MODEL
            if not enabled:
                return {"enabled": False, "has_credential": False}
            root = project_path(req["workspace"]) if req.get("workspace") else None
            try:
                _, credential = await asyncio.to_thread(self.select_model, root, MODEL, require_direct=True)
            except (ValueError, OSError, subprocess.SubprocessError):
                credential = None
            return {"enabled": True, "has_credential": bool(credential)}
        if op in {"search-status", "search-check", "search-save", "search-import"}:
            return await search_setting(self, req)
        if op in {"model-dotenv-status", "model-dotenv-select", "model-dotenv-clear"}:
            root = project_path(req["workspace"]) if req.get("workspace") else None
            return await asyncio.to_thread(model_dotenv_setting, req, root)
        if op in {"skill-sources", "skill-source-add", "skill-source-remove"}:
            root = project_path(req["workspace"]) if req.get("workspace") else None
            return await asyncio.to_thread(skill_setting, req, root)
        if op == "models":
            if self.script:
                return [
                    {
                        "id": model,
                        "label": label,
                        "efforts": REASONING_EFFORTS,
                        "provider": "scripted",
                        "source": "scripted",
                        "is_default": model == MODEL,
                        "available": True,
                        "reason": None,
                    }
                    for model, label in DIRECT_MODELS.items()
                ]
            root = project_path(req["workspace"]) if req.get("workspace") else None
            return await asyncio.to_thread(self.model_rows, root)
        root = project_path(req["workspace"])
        if op.startswith(("git-", "memory-")):
            if op not in {"git-status","memory-status","memory-explain"} and any(key[0] == root for key in self.tasks):
                raise ValueError("请先等待工作区任务结束。")
            if op.startswith("git-"):
                return await asyncio.to_thread(git_action, root, req)
            return await asyncio.to_thread(memory_action, self, root, req)
        if op in {"task-permissions", "task-permissions-save"}:
            if op == "task-permissions-save" and any(location == root for location, _ in self.tasks):
                raise ValueError("请在当前任务结束后再保存工作区权限。")
            return await asyncio.to_thread(task_permissions, root, req)
        if op == "workspace-usage":
            return await asyncio.to_thread(workspace_usage, root)
        if op == "skills":
            return await asyncio.to_thread(skills, root)
        if op in {
            "mcp-list",
            "mcp-allow-host",
            "mcp-add",
            "mcp-enable",
            "mcp-disable",
            "mcp-remove",
            "mcp-token",
            "mcp-login",
            "mcp-reconnect",
        }:
            with mcp_auth(req):
                return await mcp_setting(self, req, root)
        if op in {"host-status", "host-start"}:
            paths = HostPaths.resolve(root, None)
            if op == "host-start":
                with self.controls(root, "workbench-index"):
                    pass
                if (await asyncio.to_thread(host_status, paths))["state"] != "running":
                    status = await asyncio.to_thread(
                        launch_host, paths, root, model=None, scripted=None, scripted_delay=0
                    )
                    if status["outcome"] not in {"ready", "already-running"}:
                        raise ValueError("无法启动后台宿主。请先在设置中配置 Praxis 默认模型。")
            return await asyncio.to_thread(host_status, paths)
        thread = req.get("thread", "workbench-index")
        mode = req.get("mode", "ask")
        if mode not in MODES or (mode == "bypass" and req.get("desktop_approval") is not True):
            raise ValueError("不支持此审批模式。")
        if req.get("review_model") not in (None, "", MODEL):
            raise ValueError("不支持此审查模型。")
        if op == "workspace":
            with self.controls(root, thread, mode) as session:
                names = session.store.list_threads()
            try:
                branch = git(root, "rev-parse", "--abbrev-ref", "HEAD").decode().strip()
            except ValueError:
                branch = ""
            return {"name": root.name, "path": str(root), "branch": branch, "threads": names}
        if op == "view":
            return await asyncio.to_thread(self.view, req, root, thread, mode)
        if op == "diff":
            return await asyncio.to_thread(workspace_diff, root)
        if op == "turn_diff":
            return await asyncio.to_thread(self.turn_diff, root, thread, mode, req["turn"])
        if op == "artifact":
            with self.controls(root, thread, mode) as session:
                seq = require_int(req["seq"], "证据序号", 1)
                items = session.items(after_seq=seq - 1, limit=1)
                item = items[0] if items and items[0].seq == seq and items[0].kind == "tool_result" else None
                if item is None:
                    raise ValueError("证据条目不存在。")
                metadata = item.payload.get("evidence") or {}
                digest = metadata.get("artifact_digest")
                if item.payload.get("name") == "verify_changes":
                    digest = metadata.get("log_digest")
                if not isinstance(digest, str):
                    raise ValueError("这条证据没有独立工件。")
                data = ArtifactStore(root / ".praxis" / "artifacts").get(digest, max_bytes=2_000_000)
                if data is None:
                    raise ValueError("工件不可用。")
                return {"text": self.redact(data.decode(errors="replace"))}
        if op in {"draft", "attach", "detach"}:
            with self.controls(root, thread, mode) as session:
                revision = require_int(req.get("revision"), "草稿版本")
                prior = session.draft()
                attachments = prior.attachments if prior and prior.editable else ()
                if op == "attach":
                    files = req.get("files", [req])
                    if not isinstance(files, list) or not files or not all(isinstance(file, dict) for file in files):
                        raise ValueError("请选择有效的附件。")
                    if len(files) + len(attachments) > MAX_ATTACHMENTS:
                        raise ValueError("每轮最多添加 4 个附件。")
                    prepared = await asyncio.to_thread(desktop_attachments, files)
                    attachments = (
                        *attachments,
                        *(session.add_attachment(name, data) for name, data in prepared),
                    )
                elif op == "detach":
                    index = require_int(req.get("index"), "附件序号")
                    attachments = attachments[:index] + attachments[index + 1 :]
                skill = req.get("skill", prior.skill if prior and prior.editable else None)
                if (
                    "skill" in req
                    and skill is not None
                    and not any(row["enabled"] and row["name"] == skill for row in skills(root))
                ):
                    raise ValueError("所选 Skill 已不可用，请刷新后选择。")
                share_browser = (
                    req.get("share_browser", bool(prior and prior.editable and prior.share_browser)) is True
                )
                return self.draft_view(
                    session.save_draft(
                        req["text"],
                        attachments,
                        expected_revision=revision,
                        skill=skill,
                        share_browser=share_browser,
                    )
                )
        if op == "cancel":
            running = self.running_sessions.get((root, thread))
            if running and running.active_turn_id == req["turn"]:
                return {"outcome": running.request_cancel(req["turn"])}
            with self.controls(root, thread, mode) as session:
                outcome = session.request_cancel(req["turn"])
            cached = self.paused_sessions.get((root, thread))
            if cached is not None and cached.turn_id == req["turn"]:
                self.paused_sessions.pop((root, thread))
                await cached.session.aclose()
            return {"outcome": outcome}
        if op == "mode":
            if mode in {"never", "bypass"}:
                raise ValueError("完全访问权限可在下一轮开始前切换。")
            if not req.get("pause"):
                running = self.running_sessions.get((root, thread))
                if running and running.active_turn_id:
                    running.set_permission_mode(mode, at_next_dispatch=True)
                    return {"outcome": "next_dispatch"}
                if (root, thread) in self.tasks:
                    self.starting_modes[(root, thread)] = mode
                    return {"outcome": "starting"}
                return {"outcome": "next_turn"}
        if op not in {"submit", "decide", "resume", "verify", "mode"}:
            raise ValueError("未知工作台操作。")
        if op in {"decide", "resume", "mode"} and req.get("turn"):
            with self.controls(root, thread, mode) as controls:
                paused = self.turn_view(controls, controls.status(req["turn"]))
            if paused["host_owned"]:
                if op == "mode":
                    raise ValueError("后台任务沿用工作区的审批设置。")
                req = {**req, "background": True}
        background = req.get("background") is True and op not in {"verify", "mode"}
        if background and mode == "bypass":
            raise ValueError("完全访问权限仅适用于本机前台会话。")
        if background:
            status = await asyncio.to_thread(host_status, HostPaths.resolve(root, None))
            if status["state"] != "running":
                raise ValueError("请先启动工作区的后台宿主。")
        busy = (root, thread) in self.tasks
        running = self.running_sessions.get((root, thread)) if busy else None
        if busy and (running is None or op not in {"decide", "mode"}):
            raise ValueError("本会话已有操作正在进行。")
        if op == "submit" and not background:
            if self.script:
                if req.get("model", MODEL) not in DIRECT_MODELS:
                    raise ValueError("请选择列表中的模型。")
                efforts = REASONING_EFFORTS
            else:
                selected, _ = await asyncio.to_thread(self.select_model, root, req.get("model"))
                efforts = selected.efforts
            if req.get("effort") is not None and req["effort"] not in efforts:
                raise ValueError("当前模型不支持这个思考强度。")
        turn = None
        with nullcontext(running) if busy else self.controls(root, thread, mode) as session:
            if op == "submit":
                revision = require_int(req.get("revision"), "草稿版本")
                previous_revision, prior = session.draft_snapshot()
                if revision != previous_revision:
                    raise ValueError("草稿版本已变化，请重新载入。")
                if not isinstance(req.get("text"), str) or (
                    not req["text"].strip() and not (prior and prior.editable and prior.attachments)
                ):
                    raise ValueError("请输入任务或添加附件。")
                if any(
                    session.recent_turns(limit=1, status=status) for status in ("running", "paused", "interrupted")
                ):
                    raise ValueError("请先处理当前轮次。")
            else:
                turn = req["turn"]
                active = self.turn_view(session, session.status(turn), locally_running=busy)
                if op in {"mode", "resume", "decide"} and (mode == "bypass") != active["full_access"]:
                    raise ValueError("请在当前轮次结束后再切换完全访问权限。")
                if op == "verify" and "checkpoint" in req:
                    checkpoint = session.review_checkpoint(turn)
                    if checkpoint is None or checkpoint.checkpoint_id != req["checkpoint"]:
                        raise ValueError("审阅快照已变化，请重新打开本轮变更。")
                    if checkpoint.unsupported:
                        raise ValueError("审阅快照有无法保存的文件，不能用于验证。")
                if op == "decide":
                    request = require_int(req.get("request"), "审批请求", 1)
                    pause = require_int(req.get("pause"), "审批暂停点", 1)
                    if (
                        active["status"] != "paused"
                        or pause != active["status_seq"]
                        or request not in {item["seq"] for item in active["pending"]}
                        or req.get("verdict") not in {"allow", "deny"}
                    ):
                        raise ValueError("审批已失效，请核对当前暂停位置和原请求。")
                if op == "resume" and (
                    active["status"] not in {"paused", "interrupted"}
                    or require_int(req.get("pause"), "轮次序号", 1) != active["status_seq"]
                ):
                    raise ValueError("轮次状态已变化，请重新查看。")
                if op == "mode" and (
                    active["status"] != "paused"
                    or active["reason"] != "approval_required"
                    or require_int(req.get("pause"), "暂停序号", 1) != active["status_seq"]
                    or mode == active["requested_mode"]
                ):
                    raise ValueError("审批请求已变化，请核对当前暂停位置。")
                if busy:
                    reviewing = active["reviewing"]
                    if reviewing is None or (op == "decide" and reviewing != request):
                        raise ValueError("审批已变化，请核对当前暂停位置和原请求。")
                    if op == "decide":
                        session.record_approval(turn, request, req["verdict"])
                    else:
                        session.set_permission_mode(mode, at_next_dispatch=True)
                    return {"accepted": True}
        self.tasks[(root, thread)] = asyncio.create_task(self.drive(op, req, root, thread, mode, turn))
        return {"accepted": True}

    async def respond(self, req):
        try:
            result = await self.handle(req)
            send({"id": req["id"], "result": result})
        except (CheckpointError, DeliveryConflictError, KeyError, TypeError, ValueError, OSError) as exc:
            send({"id": req["id"], "error": self.redact(str(exc))})
        except Exception as exc:
            send({"id": req["id"], "error": type(exc).__name__})

    async def serve(self):
        while line := await asyncio.to_thread(sys.stdin.readline):
            try:
                req = json.loads(line)
            except ValueError:
                continue
            if not isinstance(req, dict) or type(req.get("id")) is not int:
                continue
            if req.get("op") in {
                "mcp-login", "mcp-reconnect", "model-check", "model-check-existing", "plugin-install", "host-start",
                "search-check", "github-account", "git-fetch", "git-push", "git-pull",
            }:
                task = asyncio.create_task(self.respond(req))
                self.settings_tasks.add(task)
                task.add_done_callback(self.settings_tasks.discard)
            else:
                await self.respond(req)
        for task in self.settings_tasks:
            task.cancel()
        await asyncio.gather(*self.settings_tasks, return_exceptions=True)
        if self.tasks:
            await asyncio.gather(*self.tasks.values(), return_exceptions=True)
        await asyncio.gather(
            *(paused.session.aclose() for paused in self.paused_sessions.values()), return_exceptions=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scripted", type=Path, help="local test fixture only")
    parser.add_argument("--scripted-delay", type=float, default=0.0, help=argparse.SUPPRESS)
    options = parser.parse_args()
    asyncio.run(Bridge(options.scripted, options.scripted_delay).serve())
