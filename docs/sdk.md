# Praxis CLI 与 Python SDK

SDK 的公开入口位于 `praxis`。带执行能力的 Session 需要异步生命周期。只读状态和控制请求可通过同步入口完成。[公开接口](../praxis/sdk.py)

| 操作 | CLI | Python |
| --- | --- | --- |
| 提交新请求 | `agent run "任务" --thread csv` | `await session.submit("任务")` |
| 查看 Turn | `agent status TURN_ID` | `controls.result(turn_id)` |
| 回放条目 | `agent log --thread csv --after-seq 0` | `controls.items(after_seq=0)` |
| 恢复中断 | `agent resume TURN_ID --confirm` | `await session.resume(turn_id, confirm=True)` |
| 写入取消请求 | `agent cancel TURN_ID` | `controls.request_cancel(turn_id)` |

## 提交任务

在应用所在的 Python 环境中安装当前 wheel。先用 CLI 配置模型，下面的脚本复用默认模型。保存为本地 Python 文件后运行，并把项目路径替换成你的目录。

```python
import asyncio
from pathlib import Path

from praxis import TurnStatus, open_session


async def main() -> None:
    workspace = Path("/absolute/project")
    async with open_session(workspace, thread_id="csv") as session:
        result = await session.submit("找到 CSV 解析入口并列出相关测试")
        print(result.turn_id, result.status, result.reason)
        if result.status is TurnStatus.COMPLETED:
            print(result.output)
        else:
            print("恢复动作", result.resume_actions)


asyncio.run(main())
```

`open_session` 可显式传入 `model`、`policy` 或自定义 `db_path`。同一 Thread 的多次 `submit` 生成不同 Turn；Session 退出时会收尾当前进程的模型、MCP 和命令资源。

## 恢复与异常

```python
from pathlib import Path

from praxis import open_session


async def recover(workspace: Path, turn_id: str) -> None:
    async with open_session(workspace, resume_turn_id=turn_id) as session:
        result = await session.resume(turn_id, confirm=True)
        print(result.status, result.reason, result.resume_actions)
```

| 情况 | 调用方处理 |
| --- | --- |
| 等待审批 | 根据 `pending_approvals` 核对调用后传 `approval={"CALL_ID": "allow"}` 或 `"deny"` |
| 等待对账 | 根据 `unknown_calls` 核对真实结果后传 `reconcile={"CALL_ID": "ok"}` 或 `"failed"` |
| 预算耗尽 | 按 `budget_dimension` 增加对应预算 |
| 执行争用 | 捕获 `ConversationBusy`，读取当前 Turn 状态 |
| 中断待确认 | 捕获 `ResumeNotConfirmed`，经操作者确认后续跑 |
| 无效 Turn、决策或模型选择 | 处理 `ValueError` 或 `KeyError` 并在应用中显示具体错误 |

恢复使用原 Turn 所在的工作区和数据库。若创建时用了独立 `db_path`，恢复和读取时也传相同路径。[Turn 结果定义](../praxis/core/turn.py)

## 回放和实时事件

```python
from pathlib import Path

from praxis import open_controls


def inspect(workspace: Path, turn_id: str, after_seq: int = 0) -> None:
    with open_controls(workspace, turn_id=turn_id) as controls:
        result = controls.result(turn_id)
        print(result.status, result.reason)
        for item in controls.items(after_seq=after_seq, limit=100):
            print(item.seq, item.turn_id, item.kind)
```

`open_controls` 可用于独立进程读取已提交状态或发取消请求，无需初始化模型或 MCP。上例回放该 Thread 的条目，消费方可保存最后一次读取的序号。执行 Session 的 `subscribe()` 返回带 `asyncio.Queue` 的订阅对象，用于本进程界面刷新。队列满时会丢提示事件，重新连接时从 SQLite 序号补读。[订阅实现](../praxis/core/events.py)
