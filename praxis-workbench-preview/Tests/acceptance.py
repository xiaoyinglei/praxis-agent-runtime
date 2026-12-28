"""Exercise the isolated acceptance build against a live model, then reopen it."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
BINARY = HERE / ".build/QA.app/Contents/MacOS/PraxisWorkbench"


def main():
    model = os.environ.get("PRAXIS_TEST_MODEL", "deepseek-flash")
    key_name = {
        "kimi-k3": "MOONSHOT_API_KEY",
        "openai/gpt-oss-120b": "GROQ_API_KEY",
        "deepseek-flash": "DEEPSEEK_API_KEY",
    }[model]
    key = os.environ[key_name]
    if not key:
        raise ValueError("Missing " + key_name)
    root = Path(tempfile.mkdtemp(prefix="native-acceptance-", dir=HERE / ".build"))
    print(root, flush=True)
    repo = root / "Studio"
    repo.mkdir()
    home = root / "home"
    home.mkdir()
    env = dict(
        PATH="/usr/bin:/bin:/usr/sbin:/sbin",
        HOME=str(home),
        PRAXIS_CONFIG_DIR=str(home / ".config/praxis"),
        PRAXIS_DISABLE_DOTENV="1",
        PRAXIS_TEST_ROOT=str(root),
        PYTHONDONTWRITEBYTECODE="1",
    )

    def run(*args, check=True):
        return subprocess.run(args, cwd=repo, env=env, check=check, text=True, capture_output=True)

    (repo / "stats.py").write_text("def median(values):\n    return values[len(values) // 2]\n")
    (repo / "test_stats.py").write_text("""import unittest
from stats import median

class Tests(unittest.TestCase):
    def test_empty(self):
        with self.assertRaises(ValueError):
            median([])

    def test_odd(self):
        a = [9, 1, 3]
        self.assertEqual(median(a), 3)
        self.assertEqual(a, [9, 1, 3])

    def test_even(self):
        self.assertEqual(median([9, 1, 4, 5]), 4.5)
""")
    run("git", "init", "-q")
    run("git", "add", "stats.py", "test_stats.py")
    run("git", "-c", "user.name=Acceptance", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture")
    baseline = run("python3", "-m", "unittest", check=False)
    assert baseline.returncode != 0 and "Ran 3 tests" in baseline.stderr
    (root / "before.log").write_text(baseline.stderr)
    original_head = run("git", "rev-parse", "HEAD").stdout
    for stage in ("result", "restored"):
        subprocess.run(
            [BINARY, "--state", root / "state.json"],
            cwd=root,
            env={**env, key_name: key, "PRAXIS_TEST_MODEL": model},
            timeout=380,
            check=True,
        )
        data = json.loads((root / f"{stage}.json").read_text())
        assert data["status"] == "completed" and data["providerCalls"] > 0
        if stage == "restored":
            assert data == json.loads((root / "result.json").read_text())
        assert {"apply_patch", "bash"} <= {row["tool"] for row in data["results"] if row["status"] == "ok"}
        assert run("git", "rev-parse", "HEAD").stdout == original_head
        assert not run("git", "diff", "--cached", "--name-only").stdout
        assert run("git", "diff", "--name-only").stdout.strip() == "stats.py"
        run("git", "diff", "--check")
        log = run("python3", "-m", "unittest", "-v").stderr
        print(log, flush=True)
        run(
            "python3",
            "-c",
            """
from stats import median
import statistics, random
rng = random.Random(5987)
for n in range(1, 101):
    values = [rng.randint(-90, 90) for _ in range(n)]
    before = values.copy()
    assert median(values) == statistics.median(before)
    assert values == before
""",
        )
        (root / f"{stage}.log").write_text(log + "100 additional cases passed. Only stats.py changed.\n")
    (root / "change.patch").write_text(run("git", "diff").stdout)
    print("PASS: native submission, checkpoint, independent tests, 100 additional cases, restart")


if __name__ == "__main__":
    main()
