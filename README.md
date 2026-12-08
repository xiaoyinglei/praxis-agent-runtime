# Praxis

**面向本机项目的编码代理。** 在项目目录里交代目标、让代理操作工作区，再用计划、改动和测试回执核对结果。需要审批、预算或故障恢复时，可以从原来的执行记录继续。

[安装与演示](#安装并试跑) · [快速上手](#快速上手) · [使用指南](docs/guide.md) · [系统架构](docs/architecture.md) · [Python SDK](docs/sdk.md) · [开发与构建](docs/development.md)

## 安装并试跑

[Praxis v0.1.2](https://github.com/xiaoyinglei/praxis-agent-runtime/releases/tag/v0.1.2) 提供 wheel、源码包和独立安装包。Release 记录构建所用提交和各文件的 SHA-256。下面在 **macOS** 用 uv 下载、校验并安装 wheel，然后在临时 Git 工作区跑一遍约 75 秒的演示流程。演示用回环脚本模型驱动真实 Seatbelt、CLI 和回执，运行时无需模型账号、API Key 或外网。

~~~bash
review=$(mktemp -d)
release=https://github.com/xiaoyinglei/praxis-agent-runtime/releases/download/v0.1.2
wheel=praxis_agent-0.1.2-py3-none-any.whl
(
  set -e
  cd "$review"
  for file in "$wheel" praxis_review.py SHA256SUMS; do
    curl -fLsS "$release/$file" -o "$file"
  done
  awk -v wheel="./$wheel" '$2 == wheel || $2 == "praxis_review.py"' SHA256SUMS > review.sha256
  test "$(wc -l < review.sha256 | tr -d ' ')" -eq 2
  shasum -a 256 -c review.sha256
  uv venv --python 3.12 venv
  uv pip install --python venv/bin/python "./$wheel"
  venv/bin/python -I praxis_review.py offline "$review/evidence"
)
~~~

打开 `$review/evidence/discount-rounding`，依次看 `before-receipt.json`、`before-interruption.patch`、`interrupted-status.txt`、`resume.txt` 和 `after-receipt.json`。前后两份回执的退出码应分别为 1 和 0，中断与恢复输出应带同一个 Turn ID。[演示步骤与实跑证据](docs/review.md#75-秒现场演示) · [真实模型评测及失败样本](docs/review.md#真实模型评测)

没有 uv 时，可从同一 Release 取独立安装包，或运行该标签的 [安装脚本](https://github.com/xiaoyinglei/praxis-agent-runtime/blob/v0.1.2/install.sh)。Ubuntu 的 CLI 和工具范围见 [Ubuntu 使用说明](DEPLOY_UBUNTU.md)。

## 快速上手

用上述 wheel 安装的会话可以先执行 `source "$review/venv/bin/activate"`。从你的项目目录连接自己的模型。

~~~bash
cd /path/to/project
agent models add work --provider openai-compatible \
  --base-url https://your-provider.example/v1 --remote-model-id YOUR_MODEL \
  --api-key-env WORK_MODEL_API_KEY --context-window 65536 --max-output 4096
agent models login work
agent models set-default work
agent chat --thread first-task
~~~

将 URL、模型 ID、上下文与输出上限替换为你的服务配置。也可以通过当前进程提供 `WORK_MODEL_API_KEY`。`agent models check work` 会发送真实连接检查请求。[使用流程与离线练习](docs/guide.md)

## 选择入口

| 入口 | 适合场景 | 从这里开始 |
| --- | --- | --- |
| 终端 CLI | 对话、一次性任务、脚本与故障恢复 | `agent chat`、`agent run`、`agent status` |
| macOS Workbench | 在桌面上选项目、配置模型、查看计划与结果 | 从当前源码构建本机 DMG，打开后选择项目文件夹。[构建方法](docs/development.md#构建独立包和-workbench) |
| Python SDK | 把代理嵌入自己的异步程序 | `from praxis import open_session, open_controls`。[调用示例](docs/sdk.md) |
| 后台宿主 | 让任务在终端关闭后继续，由另一个进程查看 | `agent host start` 与 `agent run --background`。[后台指南](docs/background-execution.md) |

## 从任务到交付

- **Thread 和 Turn**。Thread 串起多轮工作，每次提交创建一个 Turn。状态、模型回复、工具调用、审批和回执写入工作区的 SQLite 记录；用 Turn ID 定位与续跑。[状态与恢复](docs/guide.md#执行查看和恢复)
- **权限与执行**。单独审查文件、网络和工具权限。需要子进程隔离的工具使用 macOS Seatbelt。Ubuntu 可以运行 CLI 和可用的工具，依赖子进程沙箱的操作会拒绝派发。[Ubuntu 使用说明](DEPLOY_UBUNTU.md)
- **验证与发布**。可按原 Turn 预览变更，用配置好的检查验证指定快照，再审阅提交或发布动作。[交付流程](docs/guide.md#核对变更与交付)
- **扩展与协作**。在聊天中用 F10 浏览 MCP、Skills 和可选插件。后台可接收已配置来源的 GitHub 或飞书事件，并观察指定提交的 CI。[扩展指南](docs/guide.md#聊天里的能力面板) · [渠道配置](docs/channels.md)

许可证见 [MIT](LICENSE)。
