"""Decide whether the current tool call may run.

Tool-wide denials also hide definitions during discovery. At execution
time the ordered PIPELINE considers resolved targets, hooks, the tool's
own restrictions, protected paths, approval mode and the sandbox. Policy
ceilings can restrict access, never grant it. A pending approval cannot
override a later denial.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path

from praxis.protocol.floor import floor_reason, host_private_paths
from praxis.protocol.permission import (
    Decision,
    HookDecision,
    PermissionContext,
    PermissionUpdate,
)
from praxis.protocol.policy import (
    NetworkRule,
    PathRule,
    PermissionPolicy,
    PolicyRule,
    PolicyVerdict,
    ResolvedPolicy,
    ToolRule,
    network_decision,
    network_rule_requires_approval,
    path_reason,
    resolve_policy,
    tool_decision,
    url_host,
)
from praxis.protocol.tools import ResolvedUse, Tool, ToolEffect

type Step = Callable[[Tool, ResolvedUse, PermissionContext], Decision | None]

# 裁决合成序(非规则匹配):deny>ask>allow,None=无意见。规则匹配本身只在 protocol/policy.py。
_VERDICT_ORDER: dict[PolicyVerdict | None, int] = {None: -1, "allow": 0, "ask": 1, "deny": 2}
_COVERABLE_EFFECTS = frozenset({ToolEffect.READ_WORKSPACE, ToolEffect.WRITE_WORKSPACE, ToolEffect.NETWORK})


# ---------------------------------------------------------------------------
# 策略解析与裁决合成(公开代数之上的组合层,无第二套匹配)
# ---------------------------------------------------------------------------


def _most_restrictive(verdicts: Iterable[PolicyVerdict | None]) -> PolicyVerdict | None:
    opinions = [verdict for verdict in verdicts if verdict is not None]
    return max(opinions, key=_VERDICT_ORDER.__getitem__) if opinions else None


def _policy_sources(ctx: PermissionContext) -> tuple[ResolvedPolicy, ...]:
    """[policy] + ceilings,逐一 resolve(ceiling 组合 = 各自解析,决策时取最严)。"""
    workspace = Path(ctx.workspace)
    return tuple(resolve_policy(policy, workspace) for policy in (ctx.policy, *ctx.ceilings))


def _rule_layers(ctx: PermissionContext) -> tuple[ResolvedPolicy, ...]:
    """session/once 规则层:只收紧、不放宽(交集语义的一个来源)。

    声明构造委托 ``protocol.policy.overlay_policy``(基线与折叠规则的唯一实现);
    core 只负责逐层 resolve。ToolRule 无基线问题:无命中 tool_decision 返回 None。
    """
    return tuple(resolve_policy(policy, Path(ctx.workspace)) for policy in ctx.policy_overlays())


def _all_sources(ctx: PermissionContext) -> tuple[ResolvedPolicy, ...]:
    return (*_policy_sources(ctx), *_rule_layers(ctx))


def _path_targets(use: ResolvedUse) -> tuple[str, ...]:
    return tuple(value for target in use.targets for value in target.policy_paths())


def _url_targets(use: ResolvedUse) -> tuple[str, ...]:
    return (
        *(target.value for target in use.targets if target.kind == "url"),
        *(f"https://{domain}" for domain in use.network_domains),
    )


def _tool_verdict(tool: Tool, ctx: PermissionContext) -> PolicyVerdict | None:
    """tool 裁决跨 [policy]+ceilings+session/once 取最严(第 1/2 步用)。"""
    name = tool.definition.name
    return _most_restrictive(tool_decision(source, name) for source in _all_sources(ctx))


def visible_tools(tools: Mapping[str, Tool], ctx: PermissionContext) -> list[Tool]:
    sources = _all_sources(ctx)
    return [tool for name, tool in tools.items() if all(tool_decision(src, name) != "deny" for src in sources)]


def tool_denial(tool: Tool, ctx: PermissionContext) -> Decision | None:
    """A tool rule can reject a name before validation or target resolution."""
    if _tool_verdict(tool, ctx) == "deny":
        return Decision.deny(f"rule: tool '{tool.definition.name}' denied")
    return None


def tool_visible(tool: Tool, ctx: PermissionContext) -> bool:
    """A tool-wide denial hides its schema. Target checks still run in decide()."""
    return tool_denial(tool, ctx) is None


def _tool_grant(tool: Tool, ctx: PermissionContext) -> PolicyVerdict | None:
    """第 6 步授权来源 = policy + session/once;ceiling 只否决、永不授权。"""
    name = tool.definition.name
    sources = (_policy_sources(ctx)[0], *_rule_layers(ctx))
    return _most_restrictive(tool_decision(source, name) for source in sources)


def _path_denial(use: ResolvedUse, ctx: PermissionContext, *, write: bool) -> str:
    """任一 path target 在任一来源不过 → 返回 path_reason;""=全部通过。"""
    targets = _path_targets(use)
    if not targets:
        return ""
    sources = _all_sources(ctx)
    if ctx.external_read_dirs and use.effects == {ToolEffect.READ_WORKSPACE}:
        sources = (replace(sources[0], external_read_dirs=ctx.external_read_dirs), *sources[1:])
    external_write = ctx.desktop_approval and use.effects == {ToolEffect.WRITE_WORKSPACE}
    for value in targets:
        for index, source in enumerate(sources):
            reason = path_reason(source, value, write=write, allow_external_write=external_write and index == 0)
            if reason:
                return reason
    return ""


def network_verdict(ctx: PermissionContext, url: str) -> PolicyVerdict:
    """一个 URL 的最终网络裁决(公开唯一 fold;decide 步骤与 web authorizer 共用)。

    与 decide 第 1/2/6 步**同一**来源折叠:policy + ceilings + session/once
    规则层逐一 resolve、决策时最严者胜;八步皆无意见时按 deny(fail-closed)。
    主机归一化完全委托 ``protocol.policy.network_decision``(urlsplit.hostname
    小写去尾点)——调用方不得在闭包里再写第二套归一化。
    """
    sources = _all_sources(ctx)
    if ctx.desktop_approval and ctx.mode == "bypass":
        network = sources[0].network.model_copy(update={"decision": "allow"})
        sources = (replace(sources[0], network=network), *sources[1:])
    verdict = _most_restrictive(network_decision(source, url) for source in sources) or "deny"
    return "ask" if ctx.desktop_approval and ctx.mode == "ask" and verdict == "allow" else verdict


_web_approval: ContextVar[Callable[[str], bool] | None] = ContextVar("web_approval", default=None)


@contextmanager
def web_approval_scope(targets: frozenset[str]) -> Iterator[None]:
    """Carry the approved URLs for one tool dispatch into its HTTP callbacks."""
    active = True
    token = _web_approval.set(lambda url: active and url in targets)
    try:
        yield
    finally:
        # A callback task can inherit the context, so invalidate even copied contexts.
        active = False
        _web_approval.reset(token)


def web_execution_verdict(ctx: PermissionContext, url: str) -> PolicyVerdict:
    """Check live network policy and honor a tool approval for the same URL."""
    verdict = network_verdict(ctx, url)
    approval = _web_approval.get()
    if verdict == "ask" and approval is not None and approval(url):
        return "allow"
    return verdict


def _hook_decision(ctx: PermissionContext, verdict: PolicyVerdict) -> HookDecision | None:
    for hook in ctx.hook_decisions:
        if hook.verdict == verdict:
            return hook
    return None


def _hook_reason(hook: HookDecision) -> str:
    """hook deny/ask 的 reason:``hook:<source>``,有 feedback 时带尾段(R-PF-1)。

    feedback 在 ``HookOutcome`` 构造期已截断到 2048 字节;管道最终还会
    经 ``_bounded(512)`` 归一——这里只负责拼装,不做第二套截断。
    """
    if hook.feedback:
        return f"hook:{hook.source}: {hook.feedback}"
    return f"hook:{hook.source}"


def _tool_ask(
    tool: Tool, reason: str, *, leading: tuple[PermissionUpdate, ...] = ()
) -> Decision:
    """ask 附 ToolRule allow 建议(session/always 两条);deny 不建议放宽。

    ``leading`` 只给 URL ask 用:域级建议排在工具级之前(推荐更窄的授权);
    其余 ask 来源(工具规则/hook/地板/沙箱/命令网络/fallback)零改动。
    """
    rule = ToolRule(pattern=tool.definition.name, decision="allow")
    return replace(
        Decision.ask(reason),
        suggestions=(
            *leading,
            PermissionUpdate(rule=rule, destination="session"),
            PermissionUpdate(rule=rule, destination="always"),
        ),
    )


def _host_suggestions(url: str) -> tuple[PermissionUpdate, ...]:
    """Offer a narrow grant only for a host representable by NetworkRule.

    Use the same URL normalization as network_decision. A malformed suggestion
    must not prevent the operator from reviewing the tool itself.
    """
    host = url_host(url)
    if host is None:
        return ()
    try:
        rule = NetworkRule(domain=host, decision="allow")
    except ValueError:
        return ()
    return (
        PermissionUpdate(rule=rule, destination="session"),
        PermissionUpdate(rule=rule, destination="always"),
    )


def _url_ask(tool: Tool, reason: str, url: str, *, reviewable: bool) -> Decision:
    """Offer narrower host grants before tool-wide grants."""
    return replace(_tool_ask(tool, reason, leading=_host_suggestions(url)), reviewable=reviewable)


# ---------------------------------------------------------------------------
# 八步(每步独立公开函数;None = 无意见,交下一步)
# ---------------------------------------------------------------------------


def deny_rules(tool: Tool, use: ResolvedUse, ctx: PermissionContext) -> Decision | None:
    """第 1 步:全部 deny 来源——tool 最严、path/network 交集、hook。"""
    if denied := tool_denial(tool, ctx):
        return denied
    reason = _path_denial(use, ctx, write=ToolEffect.WRITE_WORKSPACE in use.effects)
    if reason:
        return Decision.deny(f"rule: {reason}")
    for url in _url_targets(use):
        if network_verdict(ctx, url) == "deny":
            return Decision.deny(f"rule: network denied: {url}")
    if use.network_domains and not ctx.sandbox.available:
        return Decision.deny("sandbox_unavailable")
    hook = _hook_decision(ctx, "deny")
    if hook is not None:
        return Decision.deny(_hook_reason(hook))
    return None


def ask_rules(tool: Tool, use: ResolvedUse, ctx: PermissionContext) -> Decision | None:
    """Require approval before considering bypass, explicit grants or sandbox execution."""
    if _tool_verdict(tool, ctx) == "ask":
        return _tool_ask(tool, f"rule: tool '{tool.definition.name}' requires approval")
    hook = _hook_decision(ctx, "ask")
    if hook is not None:
        return _tool_ask(tool, _hook_reason(hook))
    if ctx.desktop_approval and ctx.mode != "bypass":
        if use.effects == {ToolEffect.WRITE_WORKSPACE} and any(
            not Path(path).is_relative_to(ctx.workspace) for path in _path_targets(use)
        ):
            return Decision.ask("writing a file outside the workspace requires approval")
        if ctx.mode == "ask" and ToolEffect.NETWORK in use.effects:
            return Decision.ask("using the internet requires approval")
    sources = _all_sources(ctx)
    pending = [url for url in _url_targets(use) if network_verdict(ctx, url) == "ask"]
    for url in pending:
        if ToolEffect.DESTRUCTIVE in use.effects or any(
            network_rule_requires_approval(source, url) for source in sources
        ) or any(network_decision(ceiling, url) == "ask" for ceiling in _policy_sources(ctx)[1:]):
            return _url_ask(tool, f"rule: network requires approval: {url}", url, reviewable=False)
    if pending:
        url = pending[0]
        return _url_ask(tool, f"rule: network requires approval: {url}", url, reviewable=True)
    return None


def tool_callback(tool: Tool, use: ResolvedUse, ctx: PermissionContext) -> Decision | None:
    """A tool may further restrict access or request approval."""
    if tool.check_permission is None:
        return None
    decision = tool.check_permission(use, ctx)
    if decision is None or decision.is_allow:
        return None
    return decision


def safety_floor(tool: Tool, use: ResolvedUse, ctx: PermissionContext) -> Decision | None:
    """Check both the lexical path and the resolved target, even in bypass mode.

    The dispatch pipeline repeats this check after approval and before execution.
    """
    write = ToolEffect.WRITE_WORKSPACE in use.effects or ToolEffect.DESTRUCTIVE in use.effects
    private_paths = host_private_paths()
    for value in _path_targets(use):
        candidates = [Path(value)]
        try:
            candidates.append(Path(value).expanduser().resolve())
        except (OSError, RuntimeError, ValueError):
            pass  # 词法候选仍裁决;不可解析路径在第 1 步已被 path_reason 拒绝
        for candidate in candidates:
            reason = floor_reason(candidate, write=write, private_paths=private_paths)
            if reason:
                return Decision.deny(f"floor: {reason}")
    return None


def mode_bypass(tool: Tool, use: ResolvedUse, ctx: PermissionContext) -> Decision | None:
    """Honor bypass only after checking denials, approvals and protected paths."""
    if ctx.mode == "bypass":
        return Decision.allow("mode:bypass")
    return None


def allow_rules(tool: Tool, use: ResolvedUse, ctx: PermissionContext) -> Decision | None:
    """Check explicit tool grants or complete coverage of the requested effects."""
    if ToolEffect.DESTRUCTIVE in use.effects:
        return None  # Destructive operations require a separate decision.
    if ToolEffect.EXECUTE_PROCESS in use.effects:
        return None  # Process admission depends on the sandbox.
    if _tool_grant(tool, ctx) == "allow":
        return Decision.allow("rule")
    if not use.effects <= _COVERABLE_EFFECTS:
        return None
    write = ToolEffect.WRITE_WORKSPACE in use.effects
    if _path_denial(use, ctx, write=write):
        return None
    if ToolEffect.NETWORK in use.effects:
        urls = _url_targets(use)
        if not urls:
            return None  # NETWORK 无 url target ⇒ 覆盖不成立 ⇒ fallback ask(正常可达路径)
        if any(network_verdict(ctx, url) != "allow" for url in urls):
            return None
    return Decision.allow("policy-grant")


def sandbox_auto(tool: Tool, use: ResolvedUse, ctx: PermissionContext) -> Decision | None:
    """Allow a process at this stage only if a sandbox is available."""
    if ToolEffect.EXECUTE_PROCESS not in use.effects:
        return None
    if ctx.sandbox.available:
        return Decision.allow("sandbox")
    return Decision.deny("sandbox_unavailable")


def dontask_guard(tool: Tool, use: ResolvedUse, ctx: PermissionContext) -> Decision | None:
    """Deny unresolved requests when approval is disabled."""
    if ctx.mode == "never":
        return Decision.deny("approval disabled (never mode)")
    return None


PIPELINE: tuple[Step, ...] = (
    deny_rules,
    ask_rules,
    tool_callback,
    safety_floor,
    mode_bypass,
    allow_rules,
    sandbox_auto,
    dontask_guard,
)


# ---------------------------------------------------------------------------
# 合并器与 update 代数
# ---------------------------------------------------------------------------


def decide(tool: Tool, use: ResolvedUse, ctx: PermissionContext) -> Decision:
    """Use the first decisive rule, preserving any stricter request for review.

    A later denial overrides pending review. An explicit manual review takes
    priority over an automatic one. If no step decides, ask the operator.
    In never mode no request may pause for approval. Evaluation errors deny.
    """
    try:
        decision: Decision | None = None
        pending: Decision | None = None
        for step in PIPELINE:
            current = step(tool, use, ctx)
            if current is None:
                continue
            if current.is_ask:
                if pending is None or (pending.reviewable and not current.reviewable):
                    pending = current
                continue
            decision = current if current.is_deny else pending or current
            break
        if decision is None:
            decision = pending
        if decision is None:
            decision = _tool_ask(tool, "default")
    except Exception:  # Invalid inputs and callback errors must never grant access.
        return Decision.deny("rule: permission evaluation failed (fail closed)")
    if ctx.mode == "never" and decision.is_ask:
        return Decision.deny("approval disabled (never mode)")
    if ctx.mode == "ask":
        if decision.is_allow and not ctx.desktop_approval and use.effects - {ToolEffect.READ_WORKSPACE}:
            return _tool_ask(tool, "approval required by manual mode")
        return replace(decision, reviewable=False)
    return decision


def extend_policy(policy: PermissionPolicy, rule: PolicyRule) -> PermissionPolicy:
    """Apply one rule and revalidate the entire policy before it can be saved.

    Pydantic model_copy does not validate updates. For example, a write grant
    must still be rejected under a read-only profile.
    """
    if isinstance(rule, PathRule):
        extended = policy.model_copy(update={"filesystem": (*policy.filesystem, rule)})
    elif isinstance(rule, ToolRule):
        extended = policy.model_copy(update={"tools": (*policy.tools, rule)})
    elif isinstance(rule, NetworkRule):
        network = policy.network.model_copy(update={"rules": (*policy.network.rules, rule)})
        extended = policy.model_copy(update={"network": network})
    else:
        raise ValueError(f"unknown policy rule type: {rule!r}")
    return type(policy).model_validate(extended.model_dump())


def apply_update(ctx: PermissionContext, update: PermissionUpdate) -> PermissionContext:
    """Return a new context with the requested lifetime for this rule.

    One-shot rules expire after the next batch. Session and permanent rules also
    extend the live policy. Only the Session persists the permanent rules.
    """
    rule = update.rule
    if update.destination == "once":
        return replace(ctx, once_rules=(*ctx.once_rules, rule))
    if update.destination == "session":
        return replace(ctx, policy=extend_policy(ctx.policy, rule), session_rules=(*ctx.session_rules, rule))
    if update.destination == "always":
        return replace(
            ctx,
            policy=extend_policy(ctx.policy, rule),
            always_rules=(*ctx.always_rules, rule),
            session_rules=(*ctx.session_rules, rule),
        )
    raise ValueError(f"unknown update destination: {update.destination!r}")
