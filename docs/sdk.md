# Praxis CLI 和 Python SDK

进入工作区后可以使用已配置的默认模型。

```bash
agent run "修复 CSV 解析并运行测试" --thread csv
agent status TURN_ID
agent log --thread csv --after-seq 0
agent resume TURN_ID --confirm
agent chat --thread csv
agent cancel TURN_ID
```

`run` 创建 Turn。`chat` 在同一个 Thread 中继续对话，每次提交创建新的 Turn。`resume` 继续已有 Turn，保留 Turn ID 和已提交的执行记录。`status` 显示状态，`log` 按持久序号回放，`cancel` 写入取消请求。审批使用 `agent resume TURN_ID --allow CALL_ID` 或 `--deny CALL_ID`，对账使用 `--reconcile CALL_ID=ok|failed`。

```python
import asyncio
from pathlib import Path

from praxis import TurnStatus, open_session


async def main() -> None:
    workspace = Path("/absolute/project")
    async with open_session(workspace, thread_id="csv") as session:
        result = await session.submit("修复 CSV 解析并运行测试")
        print(result.turn_id, result.status)
        if result.status is TurnStatus.COMPLETED:
            review = await session.submit("总结修改和测试结果")
            print(review.output)


asyncio.run(main())
```

稍后重新打开原 Turn。

```python
from pathlib import Path

from praxis import open_session


async def resume(turn_id: str) -> None:
    async with open_session(Path("/absolute/project"), resume_turn_id=turn_id) as session:
        result = await session.resume(turn_id, confirm=True)
        print(result.status, result.reason)
```

`submit` 和 `resume` 等待执行结果。对审批传 `approval={"CALL_ID": "allow"}` 或 `"deny"`，对账传 `reconcile={"CALL_ID": "ok"}` 或 `"failed"`。模型在运行中断时返回 `TurnResult`，其中 `status`、`reason`、`pending_approvals` 和 `unknown_calls` 为调用方提供状态。`resume_actions` 返回可用的恢复操作。并发执行争用抛出 `ConversationBusy`，中断恢复缺少确认抛出 `ResumeNotConfirmed`，无效 Turn 或决策抛出 `ValueError`，未知模型选择抛出 `KeyError`。

`result(turn_id)` 读 Turn 状态，`items(after_seq=...)` 回放 SQLite 已提交事件，`subscribe()` 提供本进程实时事件。状态读取和取消可以用 `with open_controls(workspace, thread_id="csv") as session`，无需初始化模型或 MCP。用 `request_cancel(turn_id)` 从另一个任务或进程请求取消。异步会话退出时会收尾本进程的命令、模型与 MCP 资源。
