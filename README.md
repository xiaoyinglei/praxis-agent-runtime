# Praxis

Praxis 是面向本机项目的编码代理。它通过明确的工具与权限操作工作区，并把用户输入、计划、审批、工具回执和原始证据写入同一份运行记录。

[使用指南](docs/guide.md) · [Python SDK](docs/sdk.md) · [后台执行](docs/background-execution.md)

## macOS 工作台

从 Finder 打开本机 DMG 中的 Praxis Workbench，再选择要操作的项目文件夹。在模型设置中可以配置模型、测试连接并设置默认模型。已有本地凭据文件时，可选择 `.env` 所在目录。Praxis 按模型连接配置里的变量名查找凭据。

## 命令行安装和运行

需要 Python 3.12 或 3.13。构建并安装当前候选 wheel 后，在目标项目里配置模型。

```bash
uv build --wheel
uv tool install ./dist/praxis_agent-0.1.1-py3-none-any.whl

cd /path/to/project
agent models add work --provider openai-compatible \
  --base-url https://your-provider.example/v1 --remote-model-id YOUR_MODEL \
  --api-key-env WORK_MODEL_API_KEY --context-window 65536 --max-output 4096
agent models login work
agent models set-default work
agent chat
```

也可以用现有进程环境中的 `WORK_MODEL_API_KEY`，或在注册模型前通过本机安全的凭据加载方式设置它。连接验证用 `agent models check work`，会发送真实请求。

```bash
agent run "修复配置加载失败并运行相关测试" --thread config-fix
agent status TURN_ID
agent resume TURN_ID --confirm
agent chat --thread config-fix
```

运行记录默认保存在工作区 `.praxis/praxis.sqlite`。意外中断后可用原 Turn ID 续跑。需要审批或对账时，状态会显示相应调用 ID。命令工具在 macOS 上使用 Seatbelt。模型、MCP 和凭据使用宿主配置，工具运行在当前工作区的权限策略下。

在 macOS 上可选装浏览器插件，使用本机 Google Chrome 读取动态网页或验证本地应用。

```bash
agent plugin install browser
agent plugin status browser
```

本机构建的候选用 `agent plugin install browser --from PATH` 安装配套制品。 [浏览器使用指南](docs/guide.md#可选浏览器插件)

## Python SDK

```python
import asyncio
from praxis import open_session


async def main() -> None:
    async with open_session("/path/to/project", thread_id="config-fix") as session:
        result = await session.submit("修复配置加载失败并运行相关测试")
        print(result.turn_id, result.status, result.output)


asyncio.run(main())
```

SDK、CLI 和后台宿主共用 Praxis Session/Turn 执行链。用 `open_session(..., resume_turn_id=turn_id)` 重开执行上下文，再调用 `resume`。用 `open_controls` 查看已提交事件和请求取消。 [SDK 方法和退出状态](docs/sdk.md)

## 开发验证

```bash
uv sync --locked
uv run pytest tests/praxis -q
uv run ruff check praxis
uv run lint-imports
```

用 `scripts/build_native_bundle.py` 构建独立 macOS 候选。许可证见 [MIT](LICENSE)。
