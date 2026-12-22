# Praxis

**面向本机项目的编码代理。** 在项目目录里交代目标、让代理操作工作区，再用计划、改动和测试回执核对结果。需要审批、预算或故障恢复时，可以从原来的执行记录继续。

[快速上手](#快速上手) · [使用指南](docs/guide.md) · [系统架构](docs/architecture.md) · [Python SDK](docs/sdk.md) · [开发与构建](docs/development.md)

## 快速上手

使用 Python 3.12 或 3.13 和 uv。从本仓库构建 wheel，再到你的项目目录配置模型并启动终端会话。

```bash
uv build --wheel
uv tool install ./dist/praxis_agent-0.1.2-py3-none-any.whl

cd /path/to/project
agent models add work --provider openai-compatible \
  --base-url https://your-provider.example/v1 --remote-model-id YOUR_MODEL \
  --api-key-env WORK_MODEL_API_KEY --context-window 65536 --max-output 4096
agent models login work
agent models set-default work
agent chat --thread first-task
```

将 URL、模型 ID、上下文与输出上限替换为你的服务配置。有进程环境变量时，也可以直接提供 `WORK_MODEL_API_KEY`。连接检查用 `agent models check work`，会发送真实请求。可先给代理一个能查验结果的小任务，例如“找出负责 CSV 解析的入口，列出相关测试和文件位置”。[使用流程与离线演练](docs/guide.md)

已有个人模型配置时，可用 `agent models catalog` 查看目录，再用 `agent models import <别名>` 注册单个模型。[模型迁移与凭据](docs/guide.md#模型和凭据)

## 选择入口

| 入口 | 适合场景 | 从这里开始 |
| --- | --- | --- |
| 终端 CLI | 对话、一次性任务、脚本与故障恢复 | `agent chat`、`agent run`、`agent status` |
| macOS Workbench | 在桌面上选项目、配置模型、查看计划与结果 | 从当前源码构建本机 DMG，打开后选择项目文件夹。[构建方法](docs/development.md#构建独立包和-workbench) |
| Python SDK | 把代理嵌入自己的异步程序 | `from praxis import open_session, open_controls`。[调用示例](docs/sdk.md) |
| 后台宿主 | 让任务在终端关闭后继续，由另一个进程查看 | `agent host start` 与 `agent run --background`。[后台指南](docs/background-execution.md) |

## 从任务到交付

- **Thread 和 Turn**。Thread 串起多轮工作，每次提交创建一个 Turn。状态、模型回复、工具调用、审批和回执写入工作区的 SQLite 记录；用 Turn ID 定位与续跑。[状态与恢复](docs/guide.md#执行查看和恢复)
- **工具与上下文**。默认模式按需发现扩展工具。长任务压缩时保留当前要求、后续纠正和最新计划，工具证据可按原序号查阅。用 `agent log --markdown TURN_ID` 导出一次执行的可读历史。[工具发现](docs/guide.md#工具按需发现) · [日志回读](docs/guide.md#长任务日志与按需回读)
- **权限与执行**。单独审查文件、网络和工具权限。需要子进程隔离的工具使用 macOS Seatbelt。Ubuntu 可以运行 CLI 和可用的工具，依赖子进程沙箱的操作会拒绝派发。[Ubuntu 使用说明](DEPLOY_UBUNTU.md)
- **验证与发布**。可按原 Turn 预览变更，用配置好的检查验证指定快照，再审阅提交或发布动作。[交付流程](docs/guide.md#核对变更与交付)
- **扩展与协作**。在聊天中用 F10 浏览 MCP、Skills 和可选插件。后台可接收已配置来源的 GitHub 或飞书事件，并观察指定提交的 CI。[扩展指南](docs/guide.md#聊天里的能力面板) · [渠道配置](docs/channels.md)

许可证见 [MIT](LICENSE)。
