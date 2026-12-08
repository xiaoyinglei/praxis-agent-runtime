#!/usr/bin/env python3
"""Run the public Praxis CLI against three small, inspectable coding tasks."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit

from praxis import open_controls

BUDGET = ("--max-steps", "12", "--max-tokens", "60000")
TIMEOUT = 180
THREAD = "review"
DISCOUNT_FIX = 'discount_cents() { printf "%s\\n" "$(($1 - $1 * $2 / 100))"; }\n'


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str
    files: dict[str, str]
    changed: frozenset[str]
    acceptance: str
    interrupt: bool = False


TASKS = (
    Task(
        "discount-rounding",
        "Fix discount.sh. Compute the discount in whole cents by rounding the discount down, then "
        "subtract it from the original amount. Keep the discount_cents shell function. Run smoke.sh.",
        {
            "discount.sh": 'discount_cents() { printf "%s\\n" "$(($1 * (100 - $2) / 100))"; }\n',
            "smoke.sh": '. ./discount.sh\n[ "$(discount_cents 101 50)" = 51 ]\n',
        },
        frozenset({"discount.sh"}),
        '. ./discount.sh; [ "$(discount_cents 101 50)" = 51 ] && '
        '[ "$(discount_cents 999 25)" = 750 ] && [ "$(discount_cents 17 0)" = 17 ]',
    ),
    Task(
        "slug-contract",
        'Update slug.sh and render.sh. slug.sh defines slug(), which lowercases ASCII text, converts runs '
        'of spaces and hyphens to a single hyphen, and trims leading and trailing hyphens. render.sh takes '
        'one title argument, calls slug(), and prints exactly one line of the form /articles/<slug>. '
        'Keep smoke.sh unchanged and run it.',
        {
            "slug.sh": 'slug() { printf "%s\\n" "$1" | tr " " "-"; }\n',
            "render.sh": '. ./slug.sh\nprintf "/posts/%s\\n" "$(slug "$1")"\n',
            "smoke.sh": '[ "$(sh render.sh "New  Post")" = /articles/new-post ]\n',
        },
        frozenset({"slug.sh", "render.sh"}),
        '. ./slug.sh; [ "$(slug " -New--  POST- ")" = new-post ] && '
        '[ "$(sh render.sh " -New--  POST- ")" = /articles/new-post ] && '
        '[ "$(sh render.sh "Another Title")" = /articles/another-title ]',
    ),
    Task(
        "receipt-restart",
        "Fix receipt.sh: the first argument is a quantity, the second is cents per unit. Print total=<cents> "
        "on one line, multiplying quantity by unit price. Keep smoke.sh unchanged. Make the edit, "
        "then run smoke.sh and report the result.",
        {
            "receipt.sh": 'printf "total=%s\\n" "$(($1 + $2))"\n',
            "smoke.sh": '[ "$(sh receipt.sh 3 250)" = total=750 ]\n',
        },
        frozenset({"receipt.sh"}),
        '[ "$(sh receipt.sh 3 250)" = total=750 ] && [ "$(sh receipt.sh 0 170)" = total=0 ] && '
        '[ "$(sh receipt.sh 7 11)" = total=77 ]',
        interrupt=True,
    ),
)


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=dict) + "\n", encoding="utf-8")


def tool_frame(name: str, call_id: str, **arguments: object) -> dict:
    return {"content": "", "tool_calls": [{"call_id": call_id, "name": name, "arguments": arguments}]}


def fixture_server() -> tuple[ThreadingHTTPServer, threading.Event]:
    frames = iter([
        tool_frame(
            "update_plan", "plan",
            plan=[{"step": "Reproduce, fix, and verify whole-cent rounding", "status": "in_progress"}],
        ),
        tool_frame("bash", "before-fix", command="sh smoke.sh"),
        tool_frame("write", "edit", path="discount.sh", content=DISCOUNT_FIX),
        None,
        tool_frame("bash", "after-resume", command="sh smoke.sh"),
        tool_frame(
            "update_plan", "done-plan",
            plan=[{"step": "Reproduce, fix, and verify whole-cent rounding", "status": "completed"}],
        ),
        {"content": "Fixed whole-cent rounding. The smoke test passed after resuming."},
    ])
    blocking = threading.Event()
    resumed = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            frame = next(frames)
            if frame is None:
                blocking.set()
                resumed.wait(TIMEOUT)
                return  # The original CLI process was terminated while this response was pending.
            if blocking.is_set():
                resumed.set()
            calls = frame.get("tool_calls", [])
            delta = {"content": frame["content"]}
            if calls:
                call, = calls
                delta["tool_calls"] = [{
                    "index": 0, "id": call["call_id"], "type": "function",
                    "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
                }]
            base = {"id": "offline-review", "object": "chat.completion.chunk", "created": 0, "model": "offline"}
            payload = [
                {**base, "choices": [{
                    "index": 0, "delta": delta, "finish_reason": "tool_calls" if calls else "stop",
                }]},
                {**base, "choices": [], "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}},
            ]
            data = ("".join("data: " + json.dumps(event) + "\n\n" for event in payload) + "data: [DONE]\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, blocking


def git(workspace: Path, *args: str) -> str:
    return subprocess.check_output(
        ["/usr/bin/git", "-C", str(workspace), *args], timeout=15, text=True,
    ).rstrip("\n")


def agent(launcher: Path, *args: str, workspace: Path) -> list[str]:
    return [str(launcher), *args, "--workspace", str(workspace)]


def capture(argv: list[str], logfile: Path, *, timeout: float = TIMEOUT) -> int:
    with logfile.open("w", encoding="utf-8") as out:
        return subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT, timeout=timeout).returncode


def verify(launcher: Path, workspace: Path, evidence: Path, task: Task, phase: str) -> int:
    scenario = evidence / f"{phase}-verification.json"
    write_json(scenario, [tool_frame("bash", phase, command=task.acceptance), {"content": "Check recorded."}])
    assert capture(agent(
        launcher, "run", "Run the independent acceptance check.", "--scripted", str(scenario),
        "--thread", phase, workspace=workspace,
    ), evidence / f"{phase}-verification.txt") == 0
    with open_controls(workspace, thread_id=phase) as controls:
        receipt, = (item for item in controls.items() if item.kind == "tool_result")
        write_json(evidence / f"{phase}-receipt.json", dict(receipt.payload))
        return int(receipt.payload["metadata"]["exit_code"])


def run_until_edit(
    argv: list[str], workspace: Path, task: Task, evidence: Path, blocking: threading.Event | None,
) -> str:
    deadline = time.monotonic() + TIMEOUT
    with (evidence / "run.txt").open("w", encoding="utf-8") as out, subprocess.Popen(
        argv, stdout=out, stderr=subprocess.STDOUT,
    ) as process:
        try:
            while time.monotonic() < deadline and process.poll() is None:
                changed = any(
                    (workspace / name).is_file()
                    and (workspace / name).read_text(encoding="utf-8") != task.files[name]
                    for name in task.changed
                )
                if changed and (blocking is None or blocking.is_set()):
                    with open_controls(workspace, thread_id=THREAD) as controls:
                        turns = controls.turns()
                        edit_exists = any(
                            item.kind == "tool_result" and item.payload.get("status") == "ok"
                            and item.payload.get("tool_name") in {"write", "apply_patch", "bash", "run_python"}
                            for item in controls.items()
                        )
                    if len(turns) == 1 and turns[0].status == "running" and edit_exists:
                        process.kill()
                        process.wait(timeout=10)
                        (evidence / "before-interruption.patch").write_text(
                            git(workspace, "diff", "HEAD", "--") + "\n", encoding="utf-8",
                        )
                        return turns[0].turn_id
                time.sleep(0.05)
            raise RuntimeError("CLI did not reach a durable edit in a running Turn before exit or deadline")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)


def run_task(
    launcher: Path, root: Path, task: Task, model: str, blocking: threading.Event | None,
) -> dict:
    evidence = root / task.name
    workspace = evidence / "workspace"
    workspace.mkdir(parents=True)
    for name, source in task.files.items():
        (workspace / name).write_text(source, encoding="utf-8")
    (workspace / ".gitignore").write_text(".praxis/\n", encoding="utf-8")
    git(workspace, "init", "--quiet", "--initial-branch=main")
    git(workspace, "add", "--", ".")
    git(workspace, "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "Review starting files")
    start_commit = git(workspace, "rev-parse", "HEAD")
    (evidence / "prompt.txt").write_text(task.prompt + "\n", encoding="utf-8")
    policy = evidence / "policy.json"
    write_json(policy, {"network": {"decision": "deny"}})
    argv = agent(launcher, "run", task.prompt, "--thread", THREAD, "--model", model, "--policy", str(policy),
                 *BUDGET, workspace=workspace)
    started = time.monotonic()
    outcome = {"task": task.name, "start_commit": start_commit, "passed": False, "recovery": "not_requested"}
    target = None
    try:
        before = verify(launcher, workspace, evidence, task, "before")
        outcome["baseline_exit"] = before
        assert before == 1, f"Expected failing regression test on the fixture, got {before}"
        if task.interrupt:
            target = run_until_edit(argv, workspace, task, evidence, blocking)
            outcome["recovery"] = "killed"
            assert capture(agent(
                launcher, "status", target, workspace=workspace,
            ), evidence / "interrupted-status.txt") == 0
            with open_controls(workspace, thread_id=THREAD) as controls:
                assert controls.status(target).status == "interrupted", "relaunch did not recover an interrupted Turn"
            outcome["recovery"] = "interrupted"
            code = capture(agent(
                launcher, "resume", target, "--confirm", "--policy", str(policy), workspace=workspace,
            ), evidence / "resume.txt")
        else:
            code = capture(argv, evidence / "run.txt")
        outcome["agent_exit"] = code
        outcome["acceptance_exit"] = verify(launcher, workspace, evidence, task, "after")
        actual = set(git(workspace, "diff", "HEAD", "--name-only", "--").splitlines())
        untracked = git(workspace, "ls-files", "--others", "--exclude-standard")
        outcome["changed_paths"] = sorted(actual)
        assert code == 0, f"agent exited with {code}"
        assert outcome["acceptance_exit"] == 0, "independent acceptance failed"
        assert actual == task.changed and not untracked, f"unexpected Git change scope: {actual}, {untracked}"
        outcome["passed"] = True
    except (AssertionError, KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        outcome["failure"] = str(exc) or type(exc).__name__
    outcome["seconds"] = round(time.monotonic() - started, 2)
    (evidence / "diff.patch").write_text(git(workspace, "diff", "HEAD", "--") + "\n", encoding="utf-8")
    if (workspace / ".praxis" / "praxis.sqlite").is_file():
        with open_controls(workspace, thread_id=THREAD) as controls:
            items = controls.items()
            turns = controls.turns()
        write_json(evidence / "items.json", [
            {"seq": item.seq, "kind": item.kind, "turn": item.turn_id, "payload": dict(item.payload)}
            for item in items
        ])
        usage = [item.payload["usage"] for item in items if item.kind == "model_response"]
        outcome["provider_input_tokens"] = sum(u["input_tokens"] for u in usage if u["source"] == "provider")
        outcome["provider_output_tokens"] = sum(u["output_tokens"] for u in usage if u["source"] == "provider")
        outcome["estimated_calls"] = sum(u["source"] != "provider" for u in usage)
        outcome["turns"] = [{"id": turn.turn_id, "status": turn.status} for turn in turns]
        if len(turns) == 1:
            transitions = [item for item in items if item.kind == "turn_status"]
            if transitions:
                outcome["final_reason"] = transitions[-1].payload["reason"]
            if target and turns[0].turn_id == target and any(
                item.turn_id == target and item.payload.get("reason") == "resume_confirmed" for item in transitions
            ):
                outcome["recovery"] = (
                    "same_turn_completed" if turns[0].status == "completed" else "same_turn_resumed"
                )
        if len(turns) != 1 or turns[0].status != "completed" or (task.interrupt and target is None):
            outcome["passed"] = False
            outcome.setdefault("failure", "Turn identity or final state did not match")
        if model != "offline" and not outcome["provider_output_tokens"]:
            outcome["passed"] = False
            outcome.setdefault("failure", "Missing model usage evidence")
    print(json.dumps(outcome, ensure_ascii=False), flush=True)
    return outcome


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("offline", "live"))
    parser.add_argument("evidence", type=Path, help="New directory for the complete execution evidence")
    parser.add_argument("--agent", type=Path, default=Path(sys.executable).with_name("agent"))
    parser.add_argument("--source", help="Git SHA of the installed build under test")
    parser.add_argument("--endpoint", help="OpenAI-compatible base URL for live evaluation")
    parser.add_argument("--model", help="Exact remote model identifier for live evaluation")
    parser.add_argument("--api-key-env", help="Name of the credential environment variable for live evaluation")
    args = parser.parse_args()
    if platform.system() != "Darwin":
        parser.error("This review exercises actual process isolation with macOS Seatbelt")
    if args.source and not re.fullmatch(r"[0-9a-f]{40}", args.source):
        parser.error("--source must be the full Git SHA")
    if args.mode == "live" and not (args.endpoint and args.model):
        parser.error("Live runs require --endpoint and --model")
    loopback = args.mode == "offline" or urlsplit(args.endpoint).hostname in {"127.0.0.1", "::1", "localhost"}
    if not loopback and not (args.api_key_env and os.environ.get(args.api_key_env)):
        parser.error("A remote endpoint requires --api-key-env naming a populated environment variable")
    key_name = args.api_key_env or "PRAXIS_REVIEW_LOOPBACK_KEY"
    root = args.evidence.resolve()
    root.mkdir()
    env = {name: os.environ[name] for name in ("PATH", "TMPDIR", "HTTPS_PROXY", "HTTP_PROXY") if name in os.environ}
    env[key_name] = os.environ[key_name] if args.api_key_env else "loopback-no-credential"
    os.environ.clear()
    os.environ.update(env | {
        "HOME": str(root), "PRAXIS_CONFIG_DIR": str(root / "host"), "PRAXIS_STATE_DIR": str(root / "state"),
        "PRAXIS_DISABLE_DOTENV": "1", "NO_PROXY": "localhost,127.0.0.1",
        "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "Praxis Review", "GIT_COMMITTER_NAME": "Praxis Review",
        "GIT_AUTHOR_EMAIL": "review@example.invalid", "GIT_COMMITTER_EMAIL": "review@example.invalid",
        "GIT_AUTHOR_DATE": "2000-01-01T00:00:00Z", "GIT_COMMITTER_DATE": "2000-01-01T00:00:00Z",
    })
    server, blocking = fixture_server() if args.mode == "offline" else (None, None)
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1" if server else args.endpoint
        alias = "offline" if server else "review-model"
        register = [str(args.agent.resolve()), "models", "add", alias, "--provider", "openai-compatible",
                    "--base-url", endpoint, "--remote-model-id", args.model or "offline",
                    "--context-window", "32768", "--max-output", "2048", "--api-key-env", key_name]
        subprocess.run(register, check=True, timeout=15, stdout=subprocess.DEVNULL)
        tasks = (Task(
            TASKS[0].name, TASKS[0].prompt, TASKS[0].files, TASKS[0].changed, TASKS[0].acceptance,
            interrupt=True,
        ),) if server else TASKS
        outcomes = [run_task(args.agent.resolve(), root, task, alias, blocking) for task in tasks]
        report = {
            "mode": "scripted-http-fixture" if server else "real-model",
            "model": args.model if server is None else None,
            "praxis_version": version("praxis-agent"), "source": args.source,
            "platform": platform.platform(),
            "budget": {"steps": 12, "tokens": 60000, "seconds_per_invocation": TIMEOUT},
            "passed": sum(o["passed"] for o in outcomes), "total": len(outcomes), "tasks": outcomes,
        }
        write_json(root / "summary.json", report)
        print(f'{report["mode"]}: {report["passed"]}/{report["total"]}. Evidence: {root}', flush=True)
        return int(report["passed"] != report["total"])
    finally:
        if server:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
