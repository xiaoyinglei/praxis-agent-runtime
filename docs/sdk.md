# Praxis CLI 与 Python SDK

SDK 的公开入口位于 `praxis`。带执行能力的 Session 需要异步生命周期。只读状态和控制请求可通过同步入口完成。[公开接口](../praxis/sdk.py)

| 操作 | CLI | Python |
| --- | --- | --- |
| 提交新请求 | `agent run "任务" --thread csv` | `await session.submit("任务")` |
| 查看 Turn 并比较已验收版本 | `agent status TURN_ID` | `controls.result(turn_id, compare_workspace=True)` |
| 回放条目 | `agent log --thread csv --after-seq 0` | `controls.items(after_seq=0)` |
| 导出单次执行历史 | `agent log --markdown TURN_ID` | `with open_reader(".") as reader: text = reader.markdown(turn_id)` |
| 恢复中断 | `agent resume TURN_ID --confirm` | `await session.resume(turn_id, confirm=True)` |
| 解决一次文件冲突 | `agent resume TURN_ID --resolve ID=keep_current` | `await session.resume(turn_id, resolutions={key: "keep_current"})` |
| 只读检查执行日志 | `agent verify --db-path DB` | `with open_reader(db_path=path) as reader: report = reader.verify()` |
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

`open_session` 可显式传入 `model`、`policy` 或自定义 `db_path`。同一 Thread 的多次 `submit` 生成不同 Turn。Session 退出时会收尾当前进程的模型、MCP 和命令资源。

默认没有固定步数上限。创建会话时可用 `SessionOptions(budget=Limits(tokens=500000))` 单独限制模型用量。若指定 `Limits(steps=20)`，步数耗尽时 Turn 暂停，可用 `await session.resume(turn_id, extend={"steps": 10})` 追加预算。重开后继续使用同一份预算。

下面的例子还要求工作区已在 `.praxis/delivery_checks.json` 登记名为 `test` 的检查。完成策略自动启用交付工具。[检查配置示例](guide.md#核对变更与交付)

```python
from pathlib import Path
from praxis import CompletionPolicy, Limits, SessionOptions, open_session


async def repair(workspace: Path) -> None:
    options = SessionOptions(
        budget=Limits(steps=20),
        completion_policy=CompletionPolicy(local_checks=("test",)),
        tool_mode="auto",
    )
    async with open_session(workspace, options=options) as session:
        result = await session.submit("修复 CSV 解析并运行 test 检查")
        print(result.turn_id, result.status, result.reason, result.verification)
        print(result.verification_checks, result.verification_version, result.verification_proof_ids)
```

标准 `praxis.open_session` 主会话默认支持[多代理协作与独立交付](guide.md#多代理协作与独立交付)。模型按需分工。用 `result.children_summary` 查看各子线程的 ID、根 Turn、运行状态和写工作树的 `integration`。子任务完成、父仓已应用、父仓已验证是三个独立事实。子任务需要审批或恢复时，用它自己的根 Turn ID 另开恢复会话。

诊断模型有没有收到分工指引时，可在 `session.items()` 中读取 `model_response` 的 `payload.get("context", {}).get("collaboration")`。标准主会话的 `role` 区分主动协作 `proactive`、只建议审查 `review_only` 和没有空位 `full`。子会话显示 `read_only` 或 `write`。`slots` 是当时可用的名额上限，`assigned` 是本轮已分配的模型子任务数，`planning` 表示本次发送了分工提示。历史事件可能没有这些字段。实际授权、预算和工作区可用性在执行时检查。

要强制处理全部写子任务并验证最终版本，把上例的策略换成 `CompletionPolicy(integrate_write_children=True, local_checks=("test",))`。普通协作模式也可记录主动执行的当前版本检查。用父 Turn 的 `result.verification` 和 `result.verification_proof_ids` 查看回执，调用 `session.result(result.turn_id, compare_workspace=True)` 查看 `workspace_matches_verification`。只有明确为 `True` 时才确认工作区仍匹配。

`SessionOptions(tool_mode="auto")` 是默认值，对应 CLI 的 `--tool-mode auto`。模型直接使用核心工具，按需发现网页、浏览器、数据检查和 MCP 工具。若可延迟目录比发现入口还小，或策略禁用了发现入口，直接展示获准的工具。`tool_mode="full"` 直接发布所有获准的定义，不注册发现入口。

发现本身占用工具步骤。只有后续请求收到完整定义后才能调用。恢复同一 Turn 时使用原模式并重新校验工具版本和权限。新 Turn 不沿用上一个 Turn 的发现记录。详见[工具按需发现](guide.md#工具按需发现)。

用 [`await praxis.preview_tools(workspace, query="查询CSV文件", limit=1)`](tool-use.md) 离线检查本地工具。它返回 `ToolPreview`，不打开会话数据库或连接模型。预览发生在模型容量计算和 MCP 发现之前。审计实际请求时，读取 `model_response.payload["request"]["tool_versions"]` 中的名称和版本。

## 工具消息

`ToolDefinition` 描述名称、用途、输入 Schema 和可选示例。`ToolCall` 用 `call_id`、`name`、`input` 声明一次调用。`ToolResult` 用同一声明内的 `call_id` 配对，可能包含 `output`、`ToolError(code, message)` 或两者。`.to_dict()` 产生可直接编码的 JSON 对象。用 `result.has_output` 或 `"output" in block` 判断有无输出，保留 `null`、`false`、`0` 和空字符串等合法值。

`session.messages()` 返回按声明顺序配对的公共消息。纯文本的 `content` 是字符串，混合消息和工具结果使用块数组。`session.items()` 供本机排障，含审批、分派和内部证据。程序内部的文件调用只出现在执行记录里。

以下示例使用本地脚本驱动真实工具。运行时无需模型密钥。

```python
import asyncio
import json
import tempfile
from pathlib import Path

from praxis import ToolCall, open_session


async def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "sales.csv").write_text("name,count\npear,3\n", encoding="utf-8")
        calls = [
            ToolCall("c1", "discover_tools", {"query": "inspect_data_file"}),
            ToolCall("c2", "inspect_data_file", {"path": "sales.csv"}),
        ]
        responses = [{"content": "", "tool_calls": [call.to_dict()]} for call in calls]
        script = root / "responses.json"
        script.write_text(json.dumps([*responses, {"content": "done"}]), encoding="utf-8")
        async with open_session(root, scripted=script) as session:
            await session.submit("预览销售记录")
            results = [m["content"][0] for m in session.messages() if m["role"] == "tool"]
            assert results[0]["output"] == ["inspect_data_file"]
            assert results[1]["output"]["tables"][0]["rows"][1] == ["pear", "3"]
            print(results)


asyncio.run(main())
```

要让模型在隔离进程里处理文件，给 `open_session` 传入 `options=SessionOptions(enable_program=True)`。程序中调用 `await inspect_data_file(...)` 可直接取得 JSON 值。捕获 `ToolFailure` 后，`exc.result` 保留完整错误和已取得的部分输出。示例和系统要求见[隔离运行 Python](guide.md#隔离运行-python)。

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
| 等待对账 | 查看 `pending_resolutions` 中每项的 `resolution_id`、`path`、`state` 与 `actions`，核实后用 `resolutions` 提交对应动作 |
| 预算耗尽 | 按 `budget_dimension` 指明的维度增加预算，例如 `await session.resume(turn_id, extend={"steps": 5})` |
| 缺少计价信息 | 为原模型配置价格，重开会话后用 `await session.resume(turn_id)` 重试。仍然缺价时会继续暂停，不会发送模型请求 |
| 执行争用 | 捕获 `ConversationBusy`，读取当前 Turn 状态 |
| 中断待确认 | 捕获 `ResumeNotConfirmed`，经操作者确认后续跑 |
| 无效 Turn、决策或模型选择 | 处理 `ValueError` 或 `KeyError` 并在应用中显示具体错误 |

传入 `resume_turn_id` 时省略 `options`。会话会恢复原 Turn 的工具模式、程序执行等设置，并重新核对当前权限和工具版本。若创建时用了独立 `db_path`，恢复和读取时也传相同路径。

省略 `model` 时优先使用原 Turn 的模型别名。旧记录没有别名时才使用当前默认模型。显式传入 `model` 也要通过身份校验。模型别名、实际模型名、服务商或服务地址与原记录不符时，恢复会在发送历史前失败。旧记录只能核对当时保存的身份字段。

提交返回和 `result(turn_id)` 从同一份日志读取结果。`unknown_tool_calls` 记录工具名错误，这些调用没有派发。`unknown_calls` 表示结果待确认的调用或结束钩子。同一调用 ID 可以在不同回复中重复，对账时请用当前 `pending_resolutions` 的 `resolution_id` 和允许的动作。没有可选动作时只检查证据。票据过期时重新读取 `result`。[Turn 结果定义](../praxis/core/results.py) · [对账动作](guide.md#执行查看和恢复)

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

`open_controls` 返回 `SessionControls`，打开时会尝试回收已中断的执行。它可以读取历史、记录审批决定、发送取消请求和执行受权限约束的人工操作。这里的 `resume` 只用于继续人工操作，例如确认一次提交。提交新输入或继续模型任务请使用 `open_session`。

默认 `result` 只读取历史验收结论。传入 `compare_workspace=True` 会额外读取文件。此时 `workspace_matches_verification` 为 `True` 表示一致，`False` 表示有差异，`None` 表示尚未比较或缺少可比较的本地版本。

只需查已有库时，使用 `open_reader`。它以只读方式打开现有 SQLite 库，找不到库会抛出 `FileNotFoundError`。

```python
from praxis import open_reader

with open_reader(".") as reader:
    print(reader.verify())
    for item in reader.items("csv", after_seq=0):
        print(item.seq, item.turn_id, item.kind)
```

导出单次执行的可读历史时，传入已有的 Turn ID。内容和 `agent log --markdown TURN_ID` 一致，包含压缩前的原始对话与公开工具观察。请按工作区敏感数据保管。

```python
from praxis import open_reader

def export_journal(workspace: str, turn_id: str) -> str:
    with open_reader(workspace) as reader:
        return reader.markdown(turn_id)
```

执行 Session 的 `subscribe()` 返回带 `asyncio.Queue` 的订阅对象，用于本进程界面刷新。队列满时会丢提示事件，重新连接时从 SQLite 序号补读。[订阅实现](../praxis/core/events.py)
