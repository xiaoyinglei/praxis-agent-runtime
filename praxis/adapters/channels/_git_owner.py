"""Keep a native Git process group tied to the outbox owner's pipe."""

from __future__ import annotations

import os
import select
import shutil
import signal
import stat
import subprocess
import sys
from contextlib import suppress
from pathlib import Path


def main() -> int:
    scratch = Path(sys.argv[1])
    cwd = Path.cwd()
    if not scratch.name.startswith("praxis-git-publish-") or scratch not in (cwd, cwd.parent):
        return 1
    identity = scratch.stat(follow_symlinks=False)
    if not stat.S_ISDIR(identity.st_mode) or identity.st_uid != os.getuid() or identity.st_mode & 0o077:
        return 1

    # The parent is the sole writer, and it sends no data. Readability means EOF.
    owner_pipe = sys.stdin.fileno()
    if not select.select([owner_pipe], [], [], 0)[0]:
        with subprocess.Popen(sys.argv[2:], stdin=subprocess.DEVNULL, start_new_session=True) as child:
            while child.poll() is None:
                if select.select([owner_pipe], [], [], 0.05)[0]:
                    with suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
                    break
            else:
                return child.returncode

    with suppress(OSError):
        current = scratch.stat(follow_symlinks=False)
        if (identity.st_dev, identity.st_ino) == (current.st_dev, current.st_ino):
            shutil.rmtree(scratch)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
