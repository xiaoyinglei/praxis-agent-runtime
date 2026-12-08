# 在 Ubuntu 上使用 Praxis

Ubuntu 可以运行 Praxis CLI、连接模型、查看 Turn 日志和使用当前平台可执行的工具。**需要子进程隔离的调用会返回 `sandbox_unavailable`**。当前沙箱选择器只启用 macOS Seatbelt，安装 Bubblewrap 不会改变这个结果。[沙箱选择器](praxis/adapters/sandbox/base.py)

## 从当前源码安装

准备 Git、uv 和 Python 3.12 或 3.13。使用普通用户，登入后在自己的账号下配置模型。

```bash
git clone https://github.com/xiaoyinglei/praxis-agent-runtime.git
cd praxis-agent-runtime
uv build --wheel
uv tool install ./dist/praxis_agent-0.1.1-py3-none-any.whl
agent --help
```

把项目目录作为工作区，再按 [模型配置步骤](README.md#快速上手) 登记凭据。也可以把工作区路径显式传给 CLI。

```bash
agent models list
agent chat --workspace /absolute/project --thread server
agent status --workspace /absolute/project --thread server
```

CLI 的模型凭据可由当前用户的进程环境提供，或用 `agent models login` 存入该用户的私有配置。SSH 连接时使用 `ssh -t USER@SERVER` 保留交互式 TTY。之后重新连入，仍可用同一工作区和 Thread 回看结果。

## 运行能力与限制

| 操作 | Ubuntu 上的行为 |
| --- | --- |
| 模型连接、聊天、状态与日志 | 使用上述 CLI 命令。模型连接由宿主配置控制。 |
| 文件工具与可用的 HTTP 工具 | 由工作区策略及工具本身的能力决定。 |
| 隔离命令、Python 子进程、需要隔离的本地 Stdio MCP | 需要可用的子进程沙箱，当前平台返回拒绝。 |
| Workbench 与 Browser 伴随插件 | 当前构建目标为 macOS。 |
| 后台任务 | 用 `agent host start` 启动本机宿主，所用工具仍受平台限制。 |

看到 `sandbox_unavailable` 时，从 `agent status TURN_ID` 和 `agent log` 检查失败工具。需要代理真实运行命令、测试或验证交付时，在支持 Seatbelt 的 macOS 上执行对应流程。 [后台执行](docs/background-execution.md) · [工作区权限](docs/guide.md#工作区与权限)

## 源码开发与原生包

在仓库开发使用 `uv sync --locked` 和 `uv run agent --help`。项目设置 `link-mode = "copy"`；如果切换系统，在目标机器重建 Python 环境。原生包可在同架构的 glibc Linux 主机上构建，例如 x86-64。

```bash
uv run python scripts/build_native_bundle.py \
  --out-dir dist/native --expected-platform linux-x86_64
```

解包后用包内 `bin/agent` 启动，运行能力适用上面的平台边界。发布标签的产物以当时源码为准。[构建与测试](docs/development.md)
