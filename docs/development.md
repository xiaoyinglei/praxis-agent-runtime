# Praxis 开发与构建

## 从入口追到执行层

| 要改的行为 | 从这里开始 | 优先验证 |
| --- | --- | --- |
| 命令、TUI 与退出码 | [CLI](../praxis/interfaces/cli/main.py)、[聊天命令](../praxis/interfaces/chat.py)、[TUI](../praxis/interfaces/tui/app.py) | `tests/praxis/test_cli.py` 与交互验收 |
| SDK、后台与终端的一致性 | [SDK](../praxis/sdk.py)、[宿主](../praxis/interfaces/host.py)、[装配](../praxis/composition.py) | `tests/praxis/test_three_entry_consistency.py` |
| 工具权限与派发 | [工具管道](../praxis/core/pipeline.py)、[权限](../praxis/core/permission.py)、[沙箱编译](../praxis/adapters/sandbox/compile.py) | `tests/praxis/test_permission_pipeline.py` 与沙箱验收 |
| 状态、恢复与证据 | [Session](../praxis/core/session.py)、[Turn](../praxis/core/turn.py)、[Store](../praxis/store/log.py) | `tests/praxis/test_session_resume.py` 与故障注入 |
| 桌面工作台 | [Python bridge](../praxis-workbench-preview/runtime/bridge.py)、[Swift 宿主](../praxis-workbench-preview/App.swift) | `praxis-workbench-preview/runtime` 和 [原生测试](../praxis-workbench-preview/README.md) |
| 渠道与 CI | [channels_cli.py](../praxis/interfaces/cli/channels_cli.py)、[channel_delivery.py](../praxis/core/channel_delivery.py) | `tests/praxis/test_channel_ingress.py` 与 `test_channel_publication_ci.py` |

完整的系统图和责任边界见 [系统架构](architecture.md)。

## 旧 Python 包迁移

Agent 执行循环从 `praxis/` 进入。[导入合同](../.importlinter)约束 Praxis 与 RAG 互相独立。旧的 `agent_runtime` 包已移除。已有 Thread、Turn、审批和摘要继续从工作区日志读取，无需转换。外部脚本需要更新导入路径。

| 用途 | 当前入口 |
| --- | --- |
| Agent 会话与操作 | `from praxis import open_session, open_controls` |
| RAG 文本和结构化生成 | `rag.providers.llm_gateway.LLMGateway` |
| RAG 模型配置与用量类型 | `rag.models.config`、`rag.schema.llm` |
| RAG 分词和文本处理 | `rag.assembly.tokenizer`、`rag.utils.text` |
| RAG 预算和提供方配额 | `rag.providers.budget`、`rag.providers.quota` |

旧 Agent 的请求对象、工具清单和流式工具桥接没有保留。历史实现可从 Git 的 `887ec89a` 查看。

## 本机检查

```bash
uv sync --locked
uv run ruff check praxis
uv run lint-imports
uv run pytest -q tests/praxis
uv run python scripts/check_anti_patterns.py --praxis-only
```

如需验证 Workbench，再运行 Python bridge 测试、前端脚本和 Swift 类型检查，其中 Swift 命令在 macOS 上执行。

```bash
uv run pytest -q praxis-workbench-preview/runtime
zsh praxis-workbench-preview/test-native.sh
swiftc -typecheck -target "$(uname -m)-apple-macosx13.0" -framework AppKit -framework SwiftUI \
  praxis-workbench-preview/App.swift praxis-workbench-preview/RuntimeProcess.swift praxis-workbench-preview/Native/*.swift
```

脚本模型、回环模拟服务和真实模型分别用于不同层次的验证。用独立工作区、数据库和已授权模型做真实模型任务。安装检查和全量 CI 的入口见 [CI 配置](../.github/workflows/ci.yml) 与 [安装验收脚本](../scripts/agent_install_smoke.sh)。

## 构建独立包和 Workbench

下面以 Apple Silicon Mac 为例。Intel Mac 将平台参数和制品名改为 `darwin-x86_64`。独立包内含 Python 3.12，构建需要 uv 和可用的依赖来源；构建 Workbench 需要 macOS 工具链。

```bash
uv run python scripts/build_native_bundle.py \
  --out-dir dist/native --expected-platform darwin-arm64
zsh praxis-workbench-preview/build.sh dist/native/praxis-darwin-arm64.tar.gz
zsh praxis-workbench-preview/package-dmg.sh
```

原生构建会写入 tarball 和 SHA-256 校验文件，包内 `BUILD.json` 记录源码提交、构建时的工作树状态和 wheel 摘要。Workbench 构建校验输入包，生成 `praxis-workbench-preview/Release/Praxis Workbench.app`，打包脚本在同目录生成 DMG 和校验文件。解开独立包后可直接执行包内的 `bin/agent --help`。

已有 GitHub 发布标签的制品以该标签的源码为准。当前架构的验收应使用从相应提交构建的制品。 [独立包脚本](../scripts/build_native_bundle.py) · [发布流程](../.github/workflows/native-release.yml)
