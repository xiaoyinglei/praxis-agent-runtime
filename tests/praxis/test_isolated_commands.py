"""Strict delivery commands use the existing worker journal and an isolated copy."""

from __future__ import annotations

import asyncio
import multiprocessing
import shlex
import signal
import time
from pathlib import Path

import pytest

from praxis.adapters.sandbox.base import probe_backend
from praxis.adapters.sandbox.compile import compile_sandbox, finalize_sandbox
from praxis.protocol.permission import PermissionContext
from praxis.protocol.policy import PermissionPolicy
from praxis.protocol.sandbox import SandboxSpec, ToolExecContext
from praxis.protocol.tools import ResultStatus
from praxis.tools.builtins import command_sessions as command_session_module
from praxis.tools.builtins.command import create_bash_tool
from praxis.tools.builtins.command_sessions import CommandSessionError, CommandSessions
from praxis.tools.builtins.python_tool import create_run_python_tool

_PARTIAL_COMMAND = {
    "command": "printf partial > draft.txt; while [ ! -f release ]; do /bin/sleep .05; done; exit 7",
    "yield_time_seconds": 0.01,
    "timeout_seconds": 20,
}


def _start_background_candidate(parent: Path, candidate: Path, sandbox: SandboxSpec, receipt: Path) -> None:
    sessions = CommandSessions(parent, jobs_dir=parent.parent / "jobs")
    tool = create_bash_tool(parent, sessions=sessions, isolated=True)
    context = ToolExecContext(
        sandbox=sandbox, resolved_use=tool.resolve_use(_PARTIAL_COMMAND), process_workspace=candidate,
        process_checkpoint_id="b" * 40, dispatch_item_id="e" * 32, handoff_sandbox=lambda: None,
    )
    result = asyncio.run(tool.run(_PARTIAL_COMMAND, context))
    assert result.status is ResultStatus.OK and result.metadata["state"] == "running", result
    temporary = receipt.with_suffix(".tmp")
    temporary.write_text(str(result.metadata["session_id"]), encoding="utf-8")
    temporary.rename(receipt)
    while True:
        time.sleep(1)


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
@pytest.mark.parametrize("kind", ["bash", "bash_background", "python"])
def test_isolated_commands_retain_only_the_candidate_after_a_real_sandbox_run(
    tmp_path: Path, kind: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    original = parent / "original.txt"
    original.write_text("parent", encoding="utf-8")
    (parent / "pkg").mkdir()
    script = parent / "pkg" / "build.py"
    code = (
        "from pathlib import Path\n"
        "assert Path(__file__).name == 'build.py'\n"
        f"parent = Path({str(original)!r})\n"
        "try:\n"
        "    parent.read_bytes()\n"
        "except PermissionError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('parent read permitted')\n"
        "try:\n"
        "    parent.write_text('wrong')\n"
        "except PermissionError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('parent write permitted')\n"
        "Path('out.txt').write_text('candidate')\n"
    )
    script.write_text(code, encoding="utf-8")
    owner = CommandSessions(parent, jobs_dir=tmp_path / "jobs")
    if kind == "python":
        tool = create_run_python_tool(parent, sessions=owner, isolated=True)
        arguments = {"script_path": str(script), "working_dir": "pkg"}
    else:
        tool = create_bash_tool(parent, sessions=owner, isolated=True)
        quoted = shlex.quote(str(original))
        arguments = {
            "command": (
                ("/bin/sleep 0.5; " if kind == "bash_background" else "")
                + f"if /bin/cat {quoted} > /dev/null 2>&1; then exit 90; fi; "
                + f"if (printf bad > {quoted}) 2>/dev/null; then exit 91; fi; printf candidate > out.txt"
            )
        }
        if kind == "bash_background":
            arguments["yield_time_seconds"] = 0.01
    use = tool.resolve_use(arguments)
    assert use.process_isolated
    policy = PermissionContext(workspace=str(parent), policy=PermissionPolicy(), mode="on-request")
    sandbox = compile_sandbox(policy, use, parent)
    candidate = Path(sandbox.scratch_dir) / "candidate"
    candidate.mkdir(mode=0o700)
    (candidate / "pkg").mkdir()
    (candidate / "pkg" / "build.py").write_text(code, encoding="utf-8")
    handed_off: list[bool] = []
    context = ToolExecContext(
        sandbox=sandbox, resolved_use=use, process_workspace=candidate, process_checkpoint_id="a" * 40,
        dispatch_item_id="d" * 32, handoff_sandbox=lambda: handed_off.append(True),
    )

    async def run() -> None:
        result = await tool.run(arguments, context)
        assert result.status is ResultStatus.OK, result
        session_id = result.metadata["session_id"]
        assert isinstance(session_id, str)
        reopened = CommandSessions(parent, jobs_dir=tmp_path / "jobs")
        try:
            if kind == "bash_background":
                assert result.metadata["state"] == "running"
                assert reopened.retained_workspace(session_id) is None
            else:
                assert result.metadata["exit_code"] == 0
            view = await reopened.wait(session_id, 5)
            assert view.status == "completed" and view.exit_code == 0
            assert reopened.retained_workspace(session_id) == candidate
            assert reopened.retained_checkpoint_id(session_id) == "a" * 40
            assert handed_off == [True]
            output = candidate / ("pkg/out.txt" if kind == "python" else "out.txt")
            assert output.read_text(encoding="utf-8") == "candidate"
            assert original.read_text(encoding="utf-8") == "parent"
            assert not (parent / "out.txt").exists() and not (parent / "pkg" / "out.txt").exists()
            if kind == "bash":
                moved = candidate.rename(candidate.with_name("moved"))
                candidate.mkdir(mode=0o700)
                try:
                    with pytest.raises(CommandSessionError, match="candidate ownership"):
                        reopened.retained_workspace(session_id)
                finally:
                    candidate.rmdir()
                    moved.rename(candidate)
            if kind == "python":
                reclaim = command_session_module.reclaim_scratch

                def interrupt_after_reclaim(identity: object) -> bool:
                    assert reclaim(identity)
                    raise OSError("cleanup interrupted after removing scratch")

                with monkeypatch.context() as fault:
                    fault.setattr(command_session_module, "reclaim_scratch", interrupt_after_reclaim)
                    with pytest.raises(OSError, match="cleanup interrupted"):
                        reopened.release_workspace(session_id)
                assert not Path(sandbox.scratch_dir).exists()
            reopened.release_workspace(session_id)
            assert reopened.retained_workspace(session_id) is None
            assert not Path(sandbox.scratch_dir).exists()
        finally:
            await reopened.aclose()

    try:
        asyncio.run(run())
    finally:
        finalize_sandbox(sandbox, parent)


@pytest.mark.skipif(not probe_backend().available, reason="no sandbox backend")
def test_background_candidate_survives_controller_sigkill_and_nonzero_exit(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    policy = PermissionContext(workspace=str(parent), policy=PermissionPolicy(), mode="on-request")
    tool = create_bash_tool(parent, isolated=True)
    sandbox = compile_sandbox(policy, tool.resolve_use(_PARTIAL_COMMAND), parent)
    candidate = Path(sandbox.scratch_dir) / "candidate"
    candidate.mkdir(mode=0o700)
    receipt = tmp_path / "session"
    process = multiprocessing.get_context("spawn").Process(
        target=_start_background_candidate, args=(parent, candidate, sandbox, receipt),
    )
    process.start()
    try:
        deadline = time.monotonic() + 10
        while not (receipt.exists() and (candidate / "draft.txt").exists()):
            assert process.is_alive() and time.monotonic() < deadline, "fixture did not start the candidate"
            time.sleep(0.02)
        process.kill()
        process.join(timeout=5)
        assert process.exitcode == -signal.SIGKILL
        session_id = receipt.read_text(encoding="utf-8")

        async def recover() -> None:
            sessions = CommandSessions(parent, jobs_dir=tmp_path / "jobs")
            try:
                assert sessions.retained_workspace(session_id) is None
                (candidate / "release").touch()
                view = await sessions.wait(session_id, 5)
                assert view.status == "completed" and view.exit_code == 7
                assert sessions.retained_workspace(session_id) == candidate
                assert sessions.retained_checkpoint_id(session_id) == "b" * 40
                assert (candidate / "draft.txt").read_text(encoding="utf-8") == "partial"
                assert not (parent / "draft.txt").exists()
                sessions.release_workspace(session_id)
                assert not Path(sandbox.scratch_dir).exists()
            finally:
                await sessions.aclose()

        asyncio.run(recover())
    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        if candidate.is_dir():
            (candidate / "release").touch()
        finalize_sandbox(sandbox, parent)
