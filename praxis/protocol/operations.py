"""Public cancellation and results for local delivery observations."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Literal

from praxis.protocol.channel_delivery import CheckState

CheckObservationStatus = Literal["pending", "passed", "failed", "stale", "not_observed", "cancelled", "timed_out"]


class CancellationToken:
    """A one-shot request to stop waiting, scoped to the observer's event loop."""

    def __init__(self) -> None:
        self._cancelled = asyncio.Event()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self) -> None:
        self._cancelled.set()

    async def wait(self) -> None:
        await self._cancelled.wait()


@dataclass(frozen=True, slots=True)
class CheckObservation:
    """Evidence scoped to one repository, pull request, head SHA, and check selection."""

    repository: str
    pull_request: int
    expected_sha: str
    status: CheckObservationStatus
    observed_sha: str | None = None
    checks: tuple[tuple[str, CheckState], ...] = ()

    def public(self) -> dict[str, object]:
        return {
            "repository": self.repository, "pull_request": self.pull_request,
            "expected_sha": self.expected_sha, "observed_sha": self.observed_sha, "status": self.status,
            "checks": dict(self.checks),
        }
