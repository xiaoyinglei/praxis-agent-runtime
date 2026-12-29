"""Public model dispatch and the low-level batch executor share the same preparation path."""

import asyncio
from contextlib import closing
from dataclasses import replace

import pytest

from praxis.core import pipeline, turn
from praxis.core.events import EventBus
from praxis.core.pipeline import execute_batch
from praxis.interfaces import sdk
from praxis.protocol.channels import ChannelForbiddenError
from praxis.protocol.items import ItemKind
from praxis.protocol.messages import ToolCall
from praxis.protocol.policy import PermissionPolicy, ToolRule
from praxis.protocol.session import SessionOptions
from praxis.tools.builtins.filesystem import create_read_tool
from tests.praxis.test_pipeline import make_ctx
from tests.praxis.test_request_basis import RESP_DONE, Capture, _tool_resp
from tests.praxis.test_web_budget_tree import _web_toy
from tests.praxis.tool_facts import declare


def test_declarations_keep_the_publication_and_window_that_authorized_them():
    identity = turn.TurnIdentity("turn", "thread")
    assert turn.TurnState is turn.TurnIdentity
    assert pipeline.ExecCtx is pipeline.DispatchContext
    assert (identity.thread_id, identity.turn_id) == ("thread", "turn")
    basis = {"through_seq": 4, "tool_versions": {"read": "1"}}
    declaration = ToolCall("r", "read", {"path": "a.txt"})
    bound = turn.bind_tool_call(declaration, 5, basis)
    assert bound.declaration_seq == 5 and bound.request == basis
    assert bound.input == declaration.input


def test_dispatch_revision_always_describes_its_current_permissions(store, workspace):
    ctx = make_ctx(store, EventBus(), workspace, {})
    initial = ctx.policy_revision
    policy = PermissionPolicy(tools=(ToolRule(pattern="read", decision="deny"),))
    updated = replace(ctx, permissions=replace(ctx.permissions, policy=policy))
    assert initial != policy.revision
    assert updated.policy_revision == policy.revision
    assert ctx.policy_revision == initial


def test_batch_checks_its_own_authority_before_preparing_a_call(store, workspace):
    read = create_read_tool(workspace)
    ctx = make_ctx(store, EventBus(), workspace, {"read": read})
    call = declare(ToolCall("r", "read", {"path": "f.txt"}), ctx)
    before = store.read_turn_items(ctx.turn_id)

    def revoked(conn):
        raise ChannelForbiddenError

    with pytest.raises(ChannelForbiddenError):
        asyncio.run(execute_batch([call], replace(ctx, authorize_dispatch=revoked)))
    assert store.read_turn_items(ctx.turn_id) == before


def test_detecting_a_stale_publication_does_not_record_a_receipt(store, workspace):
    read = create_read_tool(workspace)
    ctx = make_ctx(store, EventBus(), workspace, {"read": read})
    call = declare(ToolCall("r", "read", {"path": "f.txt"}), ctx)
    changed = replace(read, definition=replace(read.definition, description="New read contract"))
    ctx = replace(ctx, tools={"read": changed})
    before = store.read_turn_items(ctx.turn_id)
    assert pipeline.stale_request_scopes(ctx, call, changed, changed.resolve_use(call.input)) == ()
    assert store.read_turn_items(ctx.turn_id) == before
    result, = asyncio.run(execute_batch([call], ctx))
    assert result.error.code == "request_changed"
    assert len([i for i in store.read_turn_items(ctx.turn_id) if i.kind == ItemKind.TOOL_RESULT]) == 1


def test_reconciliation_prepares_read_once(store, workspace):
    (workspace / "f.txt").write_text("hello pipeline")
    read = create_read_tool(workspace)
    ctx = make_ctx(store, EventBus(), workspace, {"read": read})
    calls = []

    def validate(args):
        calls.append("validate")
        return read.validate_input(args)

    def resolve(args):
        calls.append("resolve")
        return read.resolve_use(args)

    checked = replace(read, validate_input=validate, resolve_use=resolve)
    results = asyncio.run(
        execute_batch(
            [declare(ToolCall("r", "read", {"path": "f.txt"}), ctx)],
            replace(ctx, tools={"read": checked}),
            reconciliation_pending=True,
        )
    )
    assert [r.output["text"] for r in results] == ["hello pipeline"]
    assert calls == ["validate", "resolve"]


def test_hidden_definition_never_enters_extension_validation(tmp_path):
    read = create_read_tool(tmp_path)
    attempts = []

    def validate(args):
        attempts.append(args)
        return read.validate_input(args)

    tool = replace(read, validate_input=validate, definition=replace(read.definition, name="hidden"))
    model = Capture(_tool_resp("blocked", "hidden", {}), RESP_DONE)
    policy = sdk.PermissionPolicy(tools=(sdk.ToolRule(pattern="hidden", decision="deny"),))
    with closing(sdk.open_session(tmp_path, model, tools=[tool], policy=policy)) as session:
        asyncio.run(session.submit("inspect"))
        (receipt,) = [i.payload for i in session.items() if i.kind == ItemKind.TOOL_RESULT]
        assert not attempts
        assert receipt["error"]["code"] == "permission_denied"
        assert not any(i.kind == ItemKind.TOOL_DISPATCH for i in session.items())


@pytest.mark.parametrize(
    ("arguments", "path", "expected"),
    [
        ({"query": "web", "offset": "sensitive-input"}, "$.offset", "integer"),
        ({"query": "web", "limit": 6}, "$.limit", "5"),
        ({"query": "web", "unknown": "sensitive-input"}, "$.unknown", "unexpected"),
        ({}, "$.query", "required"),
    ],
)
def test_validation_error_identifies_field_and_constraint_without_echoing_values(tmp_path, arguments, path, expected):
    model = Capture(_tool_resp("bad", "discover_tools", arguments), RESP_DONE)
    with closing(sdk.open_session(tmp_path, model)) as session:
        asyncio.run(session.submit("lookup"))
        (receipt,) = [i.payload for i in session.items() if i.kind == ItemKind.TOOL_RESULT]
        assert receipt["error"]["code"] == "invalid_input"
        message = receipt["error"]["message"]
        assert path in message and expected in message
        assert "sensitive-input" not in message
        assert not any(i.kind == ItemKind.TOOL_DISPATCH for i in session.items())


def test_web_receipts_are_linked_to_their_committed_dispatch_even_with_reused_ids(tmp_path):
    base = _web_toy()
    ids = []

    async def run(arguments, context):
        ids.append(context.dispatch_id)
        return await base.run(arguments, context)

    tool = replace(base, run=run)
    call = _tool_resp("same", "web_fetch", {})
    model = Capture(call, call, RESP_DONE)
    with closing(sdk.open_session(tmp_path, model, tools=[tool])) as session:
        asyncio.run(session.submit("fetch"))
        dispatched = [i.item_id for i in session.items() if i.kind == ItemKind.TOOL_DISPATCH]
        receipts = [i.payload for i in session.items() if i.kind == ItemKind.TOOL_RESULT]
        assert len(set(dispatched)) == 2
        assert ids == dispatched
        assert [r["dispatch_id"] for r in receipts] == dispatched
        declarations = [i.seq for i in session.items() if i.kind == ItemKind.MODEL_RESPONSE and i.payload["tool_calls"]]
        assert [r["declaration_seq"] for r in receipts] == declarations


def test_inspection_receives_the_targets_and_identity_of_its_dispatch(store, workspace):
    from praxis.tools.builtins.data import create_inspect_data_file_tool
    from tests.praxis.tool_facts import dispatch

    path = workspace / "rows.csv"
    path.write_text("name,amount\nx,12\n")
    inspect = create_inspect_data_file_tool(workspace)
    calls = []

    async def capture(value, context):
        calls.append(context)
        return await inspect.run(value, context)

    ctx = make_ctx(store, EventBus(), workspace, {"inspect_data_file": replace(inspect, run=capture)})
    result = asyncio.run(dispatch(ToolCall("c", "inspect_data_file", {"path": path.name}), ctx))
    assert result.status == "ok"
    (context,) = calls
    (item,) = [i for i in store.read_turn_items(ctx.turn_id) if i.kind == ItemKind.TOOL_DISPATCH]
    assert context.dispatch_id == item.item_id and context.turn_id == item.turn_id
    assert context.workspace == workspace and context.timeout_seconds == inspect.timeout_seconds
    assert [target.value for target in context.targets] == [str(path)]
    assert item.payload["targets"][0]["value"] == str(path)


@pytest.mark.parametrize("action", ["merge", "", None])
def test_unknown_child_operation_cannot_discard_even_when_called_directly(action):
    from praxis.protocol.sandbox import ToolExecContext
    from tests.praxis.test_integrate import _IntegrateStub, _stub_tools

    surface = _IntegrateStub()
    tool = _stub_tools(surface)["integrate_child_workspace"]
    arguments = {"child_thread_id": "c", "action": action}
    result = asyncio.run(tool.run(arguments, ToolExecContext()))
    assert result.error.code == "invalid_input"
    assert surface.calls == []


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("inspect_data_file", {"path": "items.json", "max_characters": 100.0}),
        ("read_memory", {"offset": 0.0, "limit": 1.0}),
    ],
)
def test_integer_pagination_reaches_real_runner_and_dispatch_as_integers(tmp_path, name, arguments):
    from praxis.tools.builtins.data import create_inspect_data_file_tool
    from praxis.tools.builtins.memory_tools import create_read_memory_tool

    (tmp_path / "items.json").write_text('["target", "' + "x" * 240 + '"]')
    memory = {"entries": [{"title": "target", "key": "first"}, {"title": "other", "key": "second"}]}
    tools = (create_inspect_data_file_tool(tmp_path), create_read_memory_tool(lambda: memory))
    model = Capture(_tool_resp("page", name, arguments), RESP_DONE)
    with closing(sdk.open_session(tmp_path, model, tools=tools, options=SessionOptions(tool_mode="full"))) as session:
        assert asyncio.run(session.submit("read a page")).status == "completed"
        (receipt,) = [i.payload for i in session.items() if i.kind == ItemKind.TOOL_RESULT]
        assert receipt["status"] == "ok", receipt.get("error_message")
        assert "target" in str(receipt["output"])
        (dispatch,) = [i.payload for i in session.items() if i.kind == ItemKind.TOOL_DISPATCH]
        assert all(type(dispatch["input"][key]) is int for key, value in arguments.items() if type(value) is float)


def test_local_schema_normalizes_only_declared_integer_fields_before_approval():
    from praxis.protocol.tools import ToolValidationError, args_digest, json_schema_input

    schema = {"type": "object", "properties": {"count": {"type": "integer"}, "ratio": {"type": "number"}}}
    validate = json_schema_input(schema)
    args = validate({"count": 2.0, "ratio": 3.0, "opaque": 4.0})
    assert type(args["count"]) is int
    assert type(args["ratio"]) is type(args["opaque"]) is float
    assert args_digest(args) == args_digest(validate({"count": 2, "ratio": 3.0, "opaque": 4.0}))
    for invalid in (True, 2.5, "2"):
        with pytest.raises(ToolValidationError):
            validate({"count": invalid})


def test_mcp_adapter_preserves_the_original_numeric_representation():
    from praxis.adapters.mcp.descriptors import mcp_tools_for_connection
    from tests.praxis.test_mcp_tools import _connection, _mcp_tool, _stdio_config

    schema = {"type": "object", "properties": {"count": {"type": "integer"}}}
    connection = _connection(tools=(_mcp_tool("query", schema=schema),))
    (tool,) = mcp_tools_for_connection(connection, _stdio_config(), config_sha_provider=lambda: "digest")
    assert type(tool.validate_input({"count": 2.0})["count"]) is float


def test_closed_declaration_cannot_enter_validation_again(store, workspace):
    from praxis.core.pipeline import execute

    read = create_read_tool(workspace)
    validations = []

    def validate(value):
        validations.append(value)
        return read.validate_input(value)

    ctx = make_ctx(store, EventBus(), workspace, {"read": replace(read, validate_input=validate)})
    call = declare(ToolCall("unique", "read", {}), ctx)
    refused = asyncio.run(execute(call, ctx))
    assert refused.error.code == "invalid_input"
    with pytest.raises(ValueError, match="open declaration"):
        asyncio.run(execute(call, ctx))
    assert len(validations) == 1
    assert [item.kind for item in store.read_turn_items(ctx.turn_id)] == [
        ItemKind.OPERATOR_REQUEST,
        ItemKind.TOOL_RESULT,
    ]


@pytest.mark.parametrize("changed", [{"input": {"path": "another.txt"}}, {"name": "bash"}, {"call_id": "other"}])
def test_dispatch_must_match_committed_declaration(store, workspace, changed):
    from praxis.core.pipeline import execute

    ctx = make_ctx(store, EventBus(), workspace, {"read": create_read_tool(workspace)})
    call = declare(ToolCall("c", "read", {"path": "original.txt"}), ctx)
    with pytest.raises(ValueError, match="declaration"):
        asyncio.run(execute(replace(call, **changed), ctx))
    assert [item.kind for item in store.read_turn_items(ctx.turn_id)] == [ItemKind.OPERATOR_REQUEST]
