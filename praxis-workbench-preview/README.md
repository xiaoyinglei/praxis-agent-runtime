# Praxis Workbench for macOS

需要 macOS 13 或更新版本。SwiftUI 负责工作区、会话、检查台、首启引导和设置，AppKit 负责窗口、菜单、工具栏、文本输入、拖放和文件选择。应用使用独立 Python 进程运行 Praxis。安装后不需要用户另外安装 Python。

## 开始使用

在欢迎页连接模型，选择一个项目文件夹。按 ⌘N 新建会话，⌘↩ 发送，⌘1 查看计划，⌘2 审阅快照或工作区，⌘3 查看用量。按 ⌘, 打开设置。在“帮助”菜单可重新打开引导。

窗口状态保存在 `~/Library/Application Support/Praxis Workbench/window-state.json`，沿用 v1 格式、原应用标识和外部目录授权键。草稿版本、任务和快照由工作区的 Python 内核维护。若状态格式无法识别，客户端会提示并保护原文件。测试其他状态文件时可使用 `--state <路径>`。指定 `--capture <路径.png>` 会在启动后导出窗口内容并退出，`--capture-delay <秒>` 可调整等待时间。使用临时状态文件可避免导出私人会话。

## 项目操作

- 输入框里的模型菜单同时选择推理强度。不支持调整的模型会标明默认行为。圆环显示正在请求或最近一次请求的输入量占所选模型上下文窗口的比例，点击可查来源、容量和压缩阈值。草稿和后续工具输出尚未计入。
- “工具 → 工作区记忆”管理条目与历史。启用记忆只影响新建的前台任务。自动提取可能产生模型费用。
- ⌥⌘G 打开 Git 与 GitHub，可检查账号、关联缺失的 origin、创建或切换分支、暂存、取消暂存、提交、获取、快进拉取和推送。提交包含所有已暂存文件。关联 origin 不会创建 GitHub 仓库或上传代码。
- Git 远程地址、GitHub CLI 账号和 GitHub MCP 独立验证。在“设置 → MCP 连接”选择官方 github 服务，再选择“使用 GitHub CLI”。可仅对当前进程启用，也可明确选择在此项目记住认证方式。不会把 gh 令牌存入设置。其他客户端和后台任务仍使用各自的认证配置。
- 远程 MCP 发现工具需要工作区网络规则允许对应域名。“允许此域名”会为该工作区新增域名规则，适用于该域名的所有访问。Notion 需要单独完成 OAuth。重连会重新拉取目录。发现工具不代表获得执行权限。

## 构建

先按[开发指南](../docs/development.md)构建当前机器架构的独立内核。以下命令在本目录运行，要求归档旁边的同名 .sha256 文件。

```sh
zsh build.sh "../dist/native/praxis-darwin-$(uname -m).tar.gz"
zsh package-dmg.sh
```

可将浏览器 companion ZIP 作为 build.sh 的第二个参数。输出位于 Release，签名为本机临时签名，没有 Apple 公证。替换安装前请退出旧版本。磁盘映像包含应用、Applications 快捷方式和中文安装说明。

也可在 Xcode 打开 PraxisWorkbench.xcodeproj，选择 PraxisWorkbench 应用目标。构建阶段会运行 stage-runtime.sh 和 make-icon.sh。自定义归档使用构建设置 PRAXIS_RUNTIME_ARCHIVE 和 PRAXIS_BROWSER_ARCHIVE，值为绝对路径。项目编译本机架构，新增 Native 下的 Swift 文件也要加入 Xcode 目标。

## 验证

```sh
zsh test-native.sh
cd ..
uv run pytest -q praxis-workbench-preview/runtime tests/repo/test_distribution_contract.py
```

可在有图形会话的 Mac 上单独运行真实模型验收。从本目录执行以下命令，事先通过环境变量提供相应 API 密钥。验收会产生模型费用。

```sh
PRAXIS_TEST_MODEL=kimi-k3 zsh acceptance.sh "../dist/native/praxis-darwin-$(uname -m).tar.gz"
```

可选 kimi-k3（MOONSHOT_API_KEY）、deepseek-flash（DEEPSEEK_API_KEY，默认）或 openai/gpt-oss-120b（GROQ_API_KEY）。验收使用独立 QA.app 和临时 Git 项目，从真实窗口的 Workbench 状态层发起请求。检查修复前的失败、供应商用量、工具执行记录、轮次快照、Git 差异、独立单元测试、100 组对照结果及重启记录。产物位于 .build/native-acceptance-*。测试入口 Tests/Acceptance.swift 仅在 QA 构建中链接，发布包不带验收驱动。该检查不模拟鼠标键盘，也不覆盖所有第三方账号或授权。

## 代码入口

- App.swift 启动应用并绑定菜单、快捷键和窗口。
- Native/Workbench.swift、Conversation.swift 和 Tasks.swift 维护状态、收发任务、草稿版本、审批与历史记录。
- Native/Protocol.swift、RuntimeProcess.swift 通过标准输入输出与 runtime/bridge.py 交换逐行 JSON。请求按 id 匹配，流事件按工作区、会话和请求尝试匹配。
- Native/Workspace.swift、Composer.swift、Transcript.swift、Review.swift 和 Approvals.swift 提供任务界面。Markdown 内容按块解析，使用系统文本、表格和代码视图展示。
- Native/Preferences*.swift 和 runtime/settings.py 对接模型、工作区策略、宿主及扩展管理。
