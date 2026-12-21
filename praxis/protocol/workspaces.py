"""协议层子工作区 provisioner 类型(设计 §5.13;阶段4 T5 定义,T7 实装)。

``ChildWorkspaceProvisioner`` 是 write 模式子代理的工作区供给面:prepare 建
独立快照目录、diff/apply/discard 服务 T8 的 integrate 交付管道。仿
``protocol/sandbox.py`` 的 EnvBuilder 注入先例——core 只认识这个结构签名,
git worktree 实现(``adapters/workspaces/git.py``)由 composition 绑定。

T5 阶段 write 模式 provisioner=None 时 spawn 明确拒绝(read_only 不需要
provisioner:共享父工作区,权限收窄在构造期完成)。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

# 子工作区模式的唯一类型别名(spawn/build_child_session 共用)。
type WorkspaceMode = Literal["read_only", "write"]

# inspect 预览的字节上限(旧 child_workspaces.py:184 diff_limit ≤200_000 parity)。
DIFF_PREVIEW_LIMIT_BYTES = 200_000
REWIND_TOOL = "rewind_workspace"


class ChildWorkspaceRequiresGit(RuntimeError):  # noqa: N818 — T7 brief 钉死的名字
    """非 git 工作区无法供给 write 子工作区快照(Q5:明确拒绝,不静默降级)。"""


@dataclass(frozen=True, slots=True)
class ApplyResult:
    """一次 apply 的逐文件结局:preimage 复检不一致的文件进 conflicts 保留不写。"""

    applied: list[str]
    conflicts: list[str]
    bundle_id: str | None = None
    bundle_artifact: str | None = None
    retained: Mapping[str, str] = field(default_factory=dict)
    file_changes: tuple[WorkspaceAppliedFile, ...] = ()


@dataclass(frozen=True, slots=True)
class WorkspaceAppliedFile:
    path: str
    before: tuple[str, int] | None
    after: tuple[str, int] | None


@dataclass(frozen=True, slots=True)
class WorkspaceInspection:
    """T8 inspect 的读形:变更路径集 + 双方 sha256 表 + 有界 diff 预览。

    - ``preimages``:分配时的快照基线侧逐路径 sha256;基线不存在 = None。
      apply 的 preimage 复检以此为期望值(父仓快照后漂移 → conflict)。
    - ``postimages``:子工作区当前侧逐路径 sha256(删除 = None;非普通文件 = "")。
    - ``diff_preview``:差异的 ≤200_000 字节预览(UTF-8 边界安全);
      ``diff_truncated``/``diff_bytes`` 如实披露截断与全文尺寸。
    - ``symlink_targets``(M1):变更路径中 symlink 的 readlink 目标文本
      (path → 目标)。untracked symlink 不进 diff 预览,审批人经此披露看见
      链接指向(尤其指向父仓外的目标);缺省空映射,既有构造零破坏。
    """

    paths: tuple[str, ...]
    preimages: Mapping[str, str | None]
    postimages: Mapping[str, str | None]
    diff_preview: str
    diff_truncated: bool
    diff_bytes: int
    symlink_targets: Mapping[str, str] = field(default_factory=dict)
    bundle_id: str | None = None
    bundle: bytes | None = field(default=None, repr=False)
    bundle_artifact: str | None = None
    base_commit: str | None = None
    # Stable across selections, including mode-only edits and symlink replacements.
    entry_ids: Mapping[str, str] = field(default_factory=dict)
    # Advisory only. Live parent observations never change the immutable bundle.
    parent_conflicts: tuple[str, ...] = ()


class ChildWorkspaceProvisioner(Protocol):
    """write 子工作区的供给/交付面(T7 GitWorktreeProvisioner 结构匹配)。

    - ``prepare``:在库外宿主目录建 detach 快照,返回子工作区路径;
      非 git 工作区抛 ``ChildWorkspaceRequiresGit``。
    - ``diff``:子工作区相对分配基线 的变更 bundle(含 untracked;格式常量唯一
      在 T7 实现侧);``paths`` 给定 = 只含该子集(精确文件或目录前缀)。
    - ``inspect``:T8 交付管道的读面(路径集/双方 sha 表/有界预览);
      bundle 格式对 core/tools 保持不透明。
    - ``apply``:逐文件 preimage sha256 复检后整组应用;不一致 → conflicts,
      失败整组拒(旧事务性 patch_failed 语义 parity)。
    - ``discard``:移除子工作区快照。
    """

    def prepare(self, parent_root: Path, child_thread_id: str, mode: str) -> Path: ...

    def diff(self, ws: Path, *, paths: Sequence[str] | None = None) -> bytes: ...

    def inspect(
        self, ws: Path, *, paths: Sequence[str] | None = None,
        read_allowed: Callable[[Path], bool] | None = None,
    ) -> WorkspaceInspection:
        """Filter workspace-relative paths before reading or rendering their changes."""
        ...

    def apply(
        self, parent_root: Path, patch: bytes, *, preimages: Mapping[str, str | None],
        workspace_fd: int | None = None, write_allowed: Callable[[Path], bool] | None = None,
        exact_targets: bool = False,
    ) -> ApplyResult: ...

    def discard(self, ws: Path) -> None: ...


@dataclass(frozen=True, slots=True)
class ManagedChildWorkspace:
    """An owned checkout and the directory to lock before cleanup."""

    workspace: Path
    child_thread_id: str
    child_root_turn_id: str
    allocation_id: str
    discard_requested: bool
    workspace_identity: tuple[int, int] | None
    lock_path: Path | None


@runtime_checkable
class ManagedChildWorkspaceProvisioner(ChildWorkspaceProvisioner, Protocol):
    """Durable ownership around the parent database's allocation transaction."""

    def inspect(
        self, ws: Path, *, paths: Sequence[str] | None = None,
        read_allowed: Callable[[Path], bool] | None = None, allocation_id: str | None = None,
        compare_parent: Path | None = None,
    ) -> WorkspaceInspection: ...

    def prepare_for_allocation(
        self, parent_root: Path, child_thread_id: str, *, parent_db: Path,
        child_root_turn_id: str, allocation_id: str,
    ) -> AbstractContextManager[Path]: ...

    def cleanup_candidates(self, parent_root: Path, parent_db: Path) -> tuple[ManagedChildWorkspace, ...]: ...

    def cleanup(
        self, candidate: ManagedChildWorkspace, *, workspace_fd: int | None,
        has_allocation: Callable[[ManagedChildWorkspace], bool],
    ) -> bool: ...

    def discard_managed(
        self, parent_root: Path, workspace: Path, *, parent_db: Path,
        allocation_id: str, workspace_fd: int | None,
    ) -> None: ...


class CheckpointError(RuntimeError):
    """The shadow Git checkpoint or rewind evidence is unavailable."""


class CheckpointConflictError(CheckpointError):
    """The approved workspace view no longer matches the observed state."""


@dataclass(frozen=True, slots=True)
class WorkspaceFileVersion:
    mode: Literal["100644", "100755", "120000"]
    blob_id: str
    permissions: int


@dataclass(frozen=True, slots=True)
class WorkspaceCheckpoint:
    checkpoint_id: str
    tree: str
    trigger: Literal["pre_write", "rewind_anchor", "verification", "turn_review"]
    origin_id: str
    protected: tuple[str, ...]
    unsupported: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TurnReviewFile:
    path: str
    before: bytes | None
    after: bytes | None
    before_mode: int | None
    after_mode: int | None


@dataclass(frozen=True, slots=True)
class CheckpointChange:
    path: str
    before: WorkspaceFileVersion | None
    after: WorkspaceFileVersion | None


@dataclass(frozen=True, slots=True)
class CheckpointPreview:
    preview_id: str
    checkpoint_id: str
    target_tree: str
    current_tree: str
    changes: tuple[CheckpointChange, ...]
    protected: tuple[str, ...]
    unsupported: tuple[str, ...]
    conflicts: tuple[str, ...]
    directories_created: tuple[str, ...] = ()
    directories_removed: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RewindIntent:
    operation_id: str
    anchor_checkpoint_id: str
    preview: CheckpointPreview


@dataclass(frozen=True, slots=True)
class RewindPathResult:
    path: str
    status: Literal["applied", "not_applied", "conflict", "unknown"]
    retained_path: str | None = None


@dataclass(frozen=True, slots=True)
class RewindResult:
    intent: RewindIntent | None
    paths: tuple[RewindPathResult, ...]
    reason: str | None = None


class WorkspaceCheckpoints(Protocol):
    """Private Git storage for one workspace. Mutations receive its write lease."""

    def snapshot(
        self, workspace_fd: int, *, trigger: Literal["pre_write", "rewind_anchor", "verification", "turn_review"],
        origin_id: str,
    ) -> WorkspaceCheckpoint: ...

    def get(self, checkpoint_id: str) -> WorkspaceCheckpoint: ...

    def matches_verification(self, tree: str, *, checkpoint_id: str | None) -> bool: ...

    def file_contents(
        self, checkpoint_id: str, files: Mapping[str, tuple[str, int] | None], *, max_bytes: int,
    ) -> dict[str, bytes | None]: ...

    def materialize(self, checkpoint_id: str, *, scratch: Path | None = None) -> AbstractContextManager[Path]: ...

    def preview(self, checkpoint_id: str) -> CheckpointPreview: ...

    def restore(
        self, workspace_fd: int, checkpoint_id: str, expected_preview_id: str, *,
        operation_id: str, record_intent: Callable[[RewindIntent], None],
        authorize: Callable[[tuple[Path, ...]], None] | None = None,
    ) -> RewindResult: ...

    def reconcile(self, intent: RewindIntent) -> tuple[RewindPathResult, ...]: ...
