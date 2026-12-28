# 跟踪一次工具调用

想知道为什么模型没有调用某个工具，先检查本地装配，再对照该步的请求和回执。一个工具可以已注册、可搜索，但尚未出现在模型收到的定义里。即使模型收到了定义，具体参数和目标仍需通过授权。

## 查表前先看工具

下面的命令可以在项目根目录直接运行。`agent` 和 `praxis` 共用同一个 CLI。

```bash
uv run --no-sync praxis tools preview --query '查询CSV文件' --limit 1
uv run --no-sync praxis tools preview --query 'select:read,inspect_data_file' --json
uv run --no-sync praxis tools preview --tool-mode full --json
```

Python SDK 可以在打开会话之前做同样的检查。

```python
import asyncio
from pathlib import Path

import praxis


async def main() -> None:
    preview = await praxis.preview_tools(
        Path.cwd(),
        options=praxis.SessionOptions(tool_mode="auto"),
        query="查询CSV文件",
        limit=1,
    )
    print(preview.published)
    if preview.search is not None:
        print(preview.search.next_request)
    for server in preview.mcp_servers:
        print(server.name, server.transport, server.state)


if __name__ == "__main__":
    asyncio.run(main())
```

无额外策略的标准安装中，第一条查询会选中 `inspect_data_file`。第二条会在 `already_available` 中列出直接提供的 `read`。第三条把可见的本地工具全部展开，`search` 为 `null`。

`scope=offline_initial` 表示新会话的本地预览。它读取工作区策略、已配置的本地能力和受信 MCP 配置中的名称、传输类型与启用状态。它不会建会话库、读取模型密钥、展开 MCP 凭据、启动命令或访问模型和 MCP 服务。MCP 的 `not_probed` 仅表示已启用但本次未探测，`disabled` 表示已关闭。预览不推断连接是否可用，也不计入远程工具。

| 预览字段 | 如何使用 |
| --- | --- |
| `published` | 未计模型容量前，预计直接提供的工具名称，按声明顺序排列 |
| `tools[].reason` | `direct` 为常规工具，`on_demand` 为按需提供，`discovery` 为发现入口，`active` 为活动操作所需工具 |
| `policy_denied` | 本地操作者可见拒绝原因，对应定义从模型目录和搜索中移除，预览不返回该版本 |
| `full`、`smaller_inline`、`discovery_denied` | 分别表示显式全量、直接展开更小、策略禁用发现入口。此时直接提供获准的定义 |
| `openai_tool_bytes` | 将这一组 OpenAI 格式的工具定义序列化为紧凑 UTF-8 JSON 后的字节数。消息和模型模板另计，不能直接换算费用 |

## 模型如何拿到定义

1. 首步通常已有 `read` 和 `discover_tools`。模型调用 `discover_tools({"query":"查询CSV文件","limit":1})`。
2. 发现工具检索获准的目录，`output` 只返回名称数组，例如 `["inspect_data_file"]`。若在同一条模型回复中尝试调用刚选中的隐藏工具，会收到 `tool_not_loaded`。该次尝试没有派发记录。
3. 下一次请求装入完整定义，模型可以调用 `inspect_data_file({"path":"inventory.csv","max_rows":50})`。目标文件和当前权限还会在执行时检查。
4. 查看 `output.tables` 中的表名、行、行列总数和 `truncated_cells`。若 `truncated` 为真，根据已返回的行数和列数调整 `start_row` 或 `start_column`。行列从 1 开始，`sheet_offset` 从 0 开始，不能同时提供 `sheet_name`。直接读取短文本可以从第一步使用 `read`，无需经过发现。

`query` 需要 1 到 512 个字符且包含非空白字符。支持精确名称、`select:name1,name2`、分组、MCP 名称前缀和 `*`。这些路径无需建立全文索引。自由文本按名称、分组、用途提示和工具描述检索，识别驼峰、下划线、连字符及中英文边界。`+word` 要求命中该词，复合标识符的分量也要共同匹配。按权限筛选后才排名和分页。每页 1 到 5 个，下一页的 `offset` 为当前偏移加上本页名称个数。

精确选择只返回获准的匹配名称。被拒绝的名称和不存在的名称表现相同。没有匹配或超出页尾时返回 `[]`。重复查询可以再次找到已加载的工具。离线预览可另外显示 `next_request`、`already_available` 等诊断信息。

## 从源码和日志核实

| 要核对的事实 | 入口 | 关键约束 |
| --- | --- | --- |
| 注册了什么 | [工作区工厂](../praxis/composition.py) → [index_tools](../praxis/core/tool_discovery.py) | 同名冲突及保留名在装配时拒绝。子会话只为继承的内置工具重建工作区绑定 |
| 哪些可搜索 | [step_tools](../praxis/core/tool_discovery.py) → [ToolSearch](../praxis/core/tool_search.py) | 每步先计算工具权限和活动状态。稳定目录复用本轮索引，换定义或换可见集合后重新构建 |
| 实际发布了什么 | [RequestCapacity](../praxis/core/request_capacity.py) → [RequestBuilder](../praxis/core/request.py) | 按同组工具生成指引、定义及版本，逐次送适配器测量。模型只拿到完整定义 |
| 调用能否执行 | [execute_batch](../praxis/core/pipeline.py) → [decide](../praxis/core/permission.py) | 准备规范化参数与目标，检查版本、权限、审批和预算。允许并发的读取可重叠，独占操作等待前一组结束。写入拿锁和保存检查点后复核目标 |
| 是否真正派发 | [工具管道](../praxis/core/pipeline.py) → [观察记录](../praxis/core/observations.py) | 对照同一个声明窗口中的 `tool_dispatch`、`tool_result` 和 `dispatch_id`。不同回复可以复用 `call_id` |
| 结果怎样进入下一步 | [结果投影](../praxis/core/tool_output.py) → [工作状态](../praxis/core/working_state.py) | 用原始回执恢复已发现工具、近期读取与进程状态。压缩摘要只作参考。新 Turn 从初始工具开始 |

查看 SDK 的 `session.items()` 时，`model_response.payload["request"]` 保存原始请求依据。`payload["context"]` 中的诊断字段按需记录。

- `request.tool_versions` 保存最终请求中的工具名与版本。版本覆盖来源、名称、发送给模型的描述及示例、参数 schema、静态副作用、幂等性和审批绑定。它不校验任意 Python 函数的源代码。
- `discoverable_count` 是可按需加载的总数，包含已加载者。`deferred_count` 只计算本次没有发布的那些。
- `input_estimate` 是适配器对本次输入的估算。实际用量应查看模型回执。容量调整只撤下整个定义，`request.omitted` 记录本次撤下的名称与原因。
- `auto` 先尝试移出近期未使用的已选定义。输入加预留输出仍超过硬窗口时，系统尝试让目录搜索、协作等额外工具按需加载，实测更小时才采用并标记 `compact_tools=true`。必要时再处理历史和剩余定义。默认输出额度保持不变。容量依旧不足时查看 `context_diagnostic`。
- `full` 不做工具裁剪。恢复原 Turn 时按原声明重建发现目录，复核当前策略与版本。目录变化导致旧审批失效时，查看 `request_changed`。

## 正确读取结果

- `output` 是工具返回的 JSON 值。`error` 含 `code` 和 `message`。两者同时出现时先处理错误，再核对已取得的数据或已经发生的修改。两者都缺失的返回会被拒绝。
- `inspect_data_file` 的 PDF 输出包含 `page_count`、`text` 和 `truncated`。若第 2 页读取失败，第 1 页的正文仍可与错误一起返回。文件摘要和大小保留在本机 `evidence` 中。
- `code_execution` 中用 `try` 和 `except ToolFailure as exc` 处理失败，可以用 `"output" in exc.result` 判断是否有部分数据。程序只能读取获准的工作区文件，工具授权由宿主管理。程序结束后只把外层结果交给模型。
- 本地工具的顶层参数若声明为 `integer`，通过校验后会把 `2.0` 这样的整数值规范为 `2`，再用于审批和执行。`2.5`、布尔值和字符串不能作为整数传入。`number` 字段和 MCP 远程参数保留原来的数值表示。
- 参数不合法时查看 `error.code` 是否为 `invalid_input` 和具体字段路径。用 `read` 时选行号或字节偏移其中一套。分批修改文件时，先核对 `apply_patch` 记录的已应用文件，只重试未完成部分。
- 后台命令的 `state`、命令的 `exit_code` 与工具调用本身的 `status` 表示三件事。缺少可靠终态的 `lost` 按错误处理，不能当作取消成功。
- `web_fetch` 有 `next_start_line` 才能翻页。最后一页仍可能带 `source_truncated` 或 `render_incomplete`。最终地址在投给模型时去掉用户信息、查询串和片段。
- 大结果的原始回执保留制品指针。模型只有在这一步拿到 `read_artifact` 时才会收到回读指引。

## 核对执行记录

在工作区运行 `agent verify`，或通过 SDK 调用 `open_reader` 返回的 `reader.verify()`。两者只读检查同一份数据库。需要定位单次调用时，用 `session.items()` 查阅原始记录。

1. 用 `turn_id`、`declaration_seq` 和 `call_id` 定位声明。工具钩子的 `name` 和 `input` 对应本次工具和校验后的输入。
2. 审批暂停时只有请求。决定的 `request_seq` 指向该请求。用户允许后，分派的 `permission.approval_seq` 指向决定。用户拒绝后，拒绝回执携带该引用，且没有 `dispatch_id`。
3. 程序子请求的 `parent_dispatch_id` 必须指向同一轮仍在执行的外层程序。子请求的工具版本必须与外层授权一致。即使授权版本匹配，宿主仍会检查本次访问的文件和当前策略。

## 本地回归

```bash
uv run --no-sync pytest -q tests/praxis/test_tool_protocol_v2.py tests/praxis/test_tool_{catalog,discovery,preview,capacity,execution,examples,projection}.py tests/praxis/test_command_receipts.py
uv run --no-sync pytest -q tests/praxis/acceptance/test_tool_use_flow.py tests/praxis/acceptance/test_provider_interruption.py
uv run --no-sync pytest -q tests/praxis/acceptance/test_program_recovery.py tests/praxis/acceptance/test_compaction_recovery.py
```

[检索与注册](../tests/praxis/test_tool_catalog.py)覆盖混合语言、名称冲突、权限变化及子会话重绑。[容量测试](../tests/praxis/test_tool_capacity.py)覆盖小窗口、重开审批和全量模式。[可执行示例](../tests/praxis/test_tool_examples.py)从送往适配器的描述取出参数，在临时文件上执行。

[CLI 到 SDK 的验收](../tests/praxis/acceptance/test_tool_use_flow.py)在本机启动 HTTP 服务，用预设响应驱动真实 CLI 读文件，再用 SDK 重开日志，核对请求里的工具列表、结果内容和派发记录。[中断恢复测试](../tests/praxis/acceptance/test_provider_interruption.py)检查断连和服务错误后能否恢复同一轮且只执行一次写入。这两组测试需要允许绑定本机回环端口，不使用付费 API。
