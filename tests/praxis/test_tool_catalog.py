"""Session registration, lookup and the next real request must agree."""

import asyncio
from contextlib import closing
from dataclasses import replace

import pytest

from praxis.interfaces import sdk
from praxis.tools.builtins.filesystem import create_read_tool
from tests.praxis.test_tool_discovery import RESP_DONE, Capture, extra, find, names


def test_explicit_duplicate_name_is_rejected_before_opening_session(tmp_path):
    first = create_read_tool(tmp_path)
    second = replace(first, definition=replace(first.definition, description="other read"))
    with pytest.raises(ValueError, match="tool name 'read'"):
        with closing(sdk.open_session(tmp_path, Capture(RESP_DONE), tools=(first, second))):
            pass


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("读取PDF", "inspect_data_file"),
        ("查询CSV文件", "inspect_data_file"),
        ("web-search", "web_search"),
        ("搜索网页", "web_search"),
        ("读取网页", "web_fetch"),
        ("+web +search", "web_search"),
        ("查找仓库Issues", "mcp__code_host__list_issues"),
        ("+build-log +archives", "mcp__ci__build_log"),
        ("合并记录", "mcp__code_host__merges"),
    ],
)
def test_ranked_lookup_publishes_first_match(tmp_path, query, expected):
    def service(name, description):
        tool = extra(tmp_path, name)
        return replace(tool, definition=replace(tool.definition, description=description))

    tools = (
        service("mcp__code_host__list_issues", "Find Issues in a repository"),
        service("mcp__code_host__merges", "查询仓库中的合并记录"),
        service("mcp__ci__build_log", "Retrieve job archives"),
        service("mcp__ci__archive", "Retrieve unrelated archives"),
    )
    model = Capture(find(query, limit=1), RESP_DONE)
    with closing(sdk.open_session(tmp_path, model, extra_tools=tools)) as session:
        asyncio.run(session.submit("lookup"))
        initial, followup = model.sent
        assert names(followup) - names(initial) == {expected}


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"limit": 1.0, "offset": 0.0}, None),
        ({"offset": 1.0}, None),
        ({"limit": 1.5}, "invalid_input"),
        ({"limit": True}, "invalid_input"),
        ({"limit": 6}, "invalid_input"),
        ({"offset": -1}, "invalid_input"),
    ],
)
def test_paging_obeys_integer_schema(tmp_path, options, error):
    model = Capture(find("web", **options), RESP_DONE)
    with closing(sdk.open_session(tmp_path, model)) as session:
        asyncio.run(session.submit("lookup"))
        (receipt,) = [i.payload for i in session.items() if i.kind == "tool_result"]
        assert receipt.get("error", {}).get("code") == error
        if error is None:
            assert len(names(model.sent[-1]) - names(model.sent[0])) == 1


def test_exact_selection_is_idempotent_and_filters_private_names(tmp_path):
    policy = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="web_search", decision="deny"),))
    model = Capture(find("select:read,web_fetch,web_search,missing"), RESP_DONE)
    with closing(sdk.open_session(tmp_path, model, policy=policy)) as session:
        asyncio.run(session.submit("lookup"))
        (receipt,) = [i.payload for i in session.items() if i.kind == "tool_result"]
        body = list(receipt["output"])
        assert body == ["read", "web_fetch"]
        assert set(receipt["evidence"]["tool_versions"]) == {"read", "web_fetch"}
        assert names(model.sent[1]) - names(model.sent[0]) == {"web_fetch"}
        first, second = [i.payload["context"] for i in session.items() if i.kind == "model_response"]
        assert first["deferred_count"] == second["deferred_count"] + 1
        assert first["discoverable_count"] == second["discoverable_count"]


def test_same_name_new_definition_replaces_search_index(tmp_path):
    def remote(description):
        tool = extra(tmp_path, "mcp__server__operation")
        return replace(tool, definition=replace(tool.definition, description=description))

    old, new = remote("inventory"), remote("invoices")
    model = Capture(find("inventory"), RESP_DONE, find("inventory"), find("invoices"), RESP_DONE)
    with closing(sdk.open_session(tmp_path, model, extra_tools=[old])) as session:
        asyncio.run(session.submit("first"))
        session.replace_capability_tools([old], [new])
        asyncio.run(session.submit("second"))
        assert [old.definition.name in names(req) for req in model.sent] == [False, True, False, False, True]


def test_omissions_are_attached_to_only_the_request_that_needed_them(tmp_path):
    first, second = extra(tmp_path, "alpha"), extra(tmp_path, "beta")
    model = Capture(find("alpha"), find("beta"), RESP_DONE)
    client = replace(
        sdk.bind_model(model), compact_limit_tokens=50,
        measure_tokens=lambda req: 90 if {"alpha", "beta"} <= names(req) else 30,
    )
    with closing(sdk.open_session(tmp_path, client, extra_tools=[first, second])) as session:
        asyncio.run(session.submit("discover"))
        bases = [
            {**i.payload["request"], **i.payload["context"]} for i in session.items() if i.kind == "model_response"
        ]
        assert [tuple(entry["name"] for entry in basis.get("omitted", ())) for basis in bases] == [(), (), ("alpha",)]
        for basis, req in zip(bases, model.sent, strict=True):
            assert set(basis["tool_versions"]) == names(req)
            assert basis["input_estimate"] == 30
        assert bases[-1]["deferred_count"] == bases[-2]["deferred_count"]


def test_active_or_denied_changes_replace_the_cached_catalog(tmp_path):
    from praxis.core.tool_discovery import ToolSearchCache, step_tools

    active = False
    alpha = replace(extra(tmp_path, "alpha"), active=lambda: active)
    beta = extra(tmp_path, "beta")
    registry = {"alpha": alpha, "beta": beta}
    cache = ToolSearchCache()
    with closing(sdk.open_session(tmp_path, Capture(RESP_DONE))) as session:
        permissions = session.permissions
        first = step_tools(registry, permissions, "auto", cache=cache)
        second = step_tools(registry.copy(), permissions, "auto", cache=cache)
        assert first.tools_by_name["discover_tools"] is second.tools_by_name["discover_tools"]
        active = True
        live = step_tools(registry, permissions, "auto", cache=cache)
        assert live.discoverable_names == {"beta"} and alpha in live.candidate_tools
        denied = replace(
            permissions,
            policy=sdk.PermissionPolicy(
                tools=(sdk.ToolRule(pattern="alpha", decision="deny"),),
            ),
        )
        filtered = step_tools(registry, denied, "auto", cache=cache)
        assert alpha not in filtered.candidate_tools
        assert live.tools_by_name["discover_tools"] is not filtered.tools_by_name["discover_tools"]
        updated = replace(beta, approval_binding="new service")
        changed = step_tools({"beta": updated}, denied, "auto", cache=cache)
        assert changed.tools_by_name["discover_tools"] is not filtered.tools_by_name["discover_tools"]


def test_child_rejects_duplicate_subset_instead_of_silently_selecting_last(tmp_path):
    from praxis.composition import build_child_session

    first = create_read_tool(tmp_path)
    with closing(sdk.open_session(tmp_path, Capture(RESP_DONE), tools=[first])) as parent:
        with pytest.raises(ValueError, match="tool name 'read'"):
            with closing(
                build_child_session(
                    parent=parent,
                    workspace=tmp_path,
                    thread_id="child",
                    limits=sdk.Limits(),
                    tool_subset=[first, first],
                )
            ):
                pass


def test_child_preserves_remote_tool_even_if_name_matches_builtin(tmp_path):
    from praxis.composition import build_child_session

    remote = extra(tmp_path, "read")
    with closing(sdk.open_session(tmp_path, Capture(RESP_DONE), tools=[remote])) as parent:
        with closing(
            build_child_session(
                parent=parent,
                workspace=tmp_path,
                thread_id="child",
                limits=sdk.Limits(),
                tool_subset=[remote],
            )
        ) as child:
            assert tuple(child.tools) == ("read",)
            assert child.tools["read"] is remote


def test_read_only_subset_constructs_only_requested_factories(tmp_path, monkeypatch):
    from praxis import composition

    original = create_read_tool(tmp_path)

    def unrequested(*args, **kwargs):
        pytest.fail("built a tool outside the read-only subset")

    for dependency in ("load_web_limits", "create_write_tool", "create_inspect_data_file_tool", "create_bash_tool"):
        monkeypatch.setattr(composition, dependency, unrequested)
    with closing(sdk.open_session(tmp_path, Capture(RESP_DONE), tools=[original])) as parent:
        with closing(
            composition.build_child_session(
                parent=parent,
                workspace=tmp_path,
                thread_id="child",
                limits=sdk.Limits(),
                tool_subset=[original],
            )
        ) as child:
            assert tuple(child.tools) == ("read",)
            assert child.tools["read"] is not original


@pytest.mark.parametrize(
    "name,unrequested", [("web_fetch", "create_web_search_tools"), ("web_search", "create_web_fetch_tools")]
)
def test_child_binds_only_the_inherited_web_tool(tmp_path, monkeypatch, name, unrequested):
    from praxis import composition

    with closing(sdk.open_session(tmp_path, Capture(RESP_DONE))) as parent:
        original = parent.tools[name]
        monkeypatch.setattr(composition, unrequested, lambda *a, **k: pytest.fail("unrequested web tool"))
        with closing(
            composition.build_child_session(
                parent=parent,
                workspace=tmp_path,
                thread_id="child",
                limits=sdk.Limits(),
                tool_subset=[original],
            )
        ) as child:
            assert tuple(child.tools) == (name,)
            assert child.tools[name] is not original
            assert child.tools[name].definition == original.definition


def test_discovery_binding_tracks_direct_names_without_revealing_denials(tmp_path):
    from praxis.core.tool_discovery import step_tools, tool_revision

    optional = extra(tmp_path, "mcp__example__lookup")
    direct = create_read_tool(tmp_path)
    registry = {"read": direct, optional.definition.name: optional}
    with closing(sdk.open_session(tmp_path, Capture(RESP_DONE))) as session:
        denied = replace(
            session.permissions,
            policy=sdk.PermissionPolicy(
                tools=(sdk.ToolRule(pattern="read", decision="deny"),),
            ),
        )

        def fingerprint(tools, context):
            return tool_revision(step_tools(tools, context, "auto").tools_by_name["discover_tools"])

        hidden = fingerprint(registry, denied)
        assert hidden == fingerprint({optional.definition.name: optional}, session.permissions)
        assert hidden != fingerprint(registry, session.permissions)


@pytest.mark.parametrize(
    ("identifier", "hint", "unrelated"),
    [
        ("XML", "导出清单", "reports"),
        ("DNS", "查询状态", "status"),
        ("SQLite", "读取链接", "links"),
    ],
)
def test_complete_identifier_outweighs_one_overlapping_fragment(tmp_path, identifier, hint, unrelated):
    from praxis.core.tool_search import ToolSearch

    def service(name, purpose, label):
        tool = extra(tmp_path, name)
        return replace(tool, definition=replace(tool.definition, description=purpose), search_hint=label)

    registry = {
        "target": service("target", f"Open and inspect a {identifier} document", "资源"),
        "other": service("other", f"List current {unrelated}", hint),
        "catalog": service("catalog", "Display sizes of several builds", "构建记录"),
    }
    for ordered in (registry, dict(reversed(registry.items()))):
        search = ToolSearch(ordered, ())
        assert search.search(hint[:2] + identifier).names[0] == "target"
        assert search.search(hint).names[0] == "other"
        assert search.search(f"+{identifier} +missing").names == ()


@pytest.mark.parametrize(
    "declared,query",
    [("SQLite", "sqlite"), ("WebSocket", "websocket"), ("postgresql", "+PostgreSQL"), ("GitHub", "访问github")],
)
def test_compound_word_survives_case_insensitive_lookup(tmp_path, declared, query):
    from praxis.core.tool_search import ToolSearch

    base = extra(tmp_path, "service")
    tool = replace(base, definition=replace(base.definition, description=declared))
    assert ToolSearch({"service": tool}, ()).search(query).names == ("service",)


def test_required_compound_accepts_whole_word_or_all_components(tmp_path):
    from praxis.core.tool_search import ToolSearch

    pool = {}
    for name, usage in [("a", "websocket"), ("b", "web_socket"), ("c", "web only"), ("d", "socket only")]:
        tool = extra(tmp_path, name)
        pool[name] = replace(tool, definition=replace(tool.definition, description=usage))
    search = ToolSearch(pool, ())
    assert set(search.search("+WebSocket").names) == {"a", "b"}
    assert search.search("+web +socket").names == ("b",)
    assert search.search("+WebSocket +missing").names == ()


def test_withdrawing_definition_updates_the_remaining_eviction_order(tmp_path):
    from praxis.core.tool_discovery import Discoveries, step_tools, tool_revision

    pool = {name: extra(tmp_path, name) for name in ("first", "second")}
    known = Discoveries("turn", ())
    for order, (name, tool) in enumerate(pool.items()):
        known.loaded[name] = tool_revision(tool)
        known.last_use[name] = order
    with closing(sdk.open_session(tmp_path, Capture(RESP_DONE))) as session:
        step = step_tools(pool, session.permissions, "auto", known)
        assert step.eviction_order == ("first", "second")
        reduced = step.without("first")
        assert reduced.eviction_order == ("second",)
        assert reduced.omitted == ("first",)
        assert reduced.tools_by_name == step.tools_by_name
        assert reduced.discoverable_names == step.discoverable_names
        assert reduced.without("second").eviction_order == ()
