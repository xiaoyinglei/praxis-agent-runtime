# Praxis 使用指南

## 安装与模型

使用项目生成的 wheel 和 Python 3.12 或 3.13。macOS 独立候选包含 Python 和依赖。

```bash
uv build --wheel
uv tool install ./dist/praxis_agent-0.1.1-py3-none-any.whl
agent models list
agent models add work --provider openai-compatible \
  --base-url https://your-provider.example/v1 --remote-model-id YOUR_MODEL \
  --api-key-env WORK_MODEL_API_KEY --context-window 65536 --max-output 4096
agent models login work
agent models set-default work
agent models check work
```

模型的上下文容量与输出上限按服务规格配置。 `models login` 用隐藏输入将凭据写入本机凭据存储。也可在环境中提供注册时指定的变量。`models check` 会发真实请求。全局注册库默认在 `~/.config/praxis/config.sqlite`。模型别名用于选择模型，`--remote-model-id` 是发给供应商的模型 ID。

## 执行、继续聊天和恢复

```bash
cd /absolute/project
agent run "修复解析器并运行相关测试" --thread parser
agent chat --thread parser
agent status TURN_ID
agent log --thread parser --after-seq 0
agent cancel TURN_ID
```

Thread 保存同一组对话。每条新请求创建一个 Turn。Turn 的用户输入、计划、权限决策与工具结果会持续写入工作区的 `.praxis/praxis.sqlite`。在聊天里输入 `/help` 查看命令。 `agent status TURN_ID --after-seq N` 可以回放该 Turn 在序号 N 后的记录。

| 状态 | 后续操作 |
| --- | --- |
| `interrupted` | 排除欠费、网络或执行器故障后运行 `agent resume TURN_ID --confirm` |
| `paused`，等待审批 | 检查调用，使用 `agent resume TURN_ID --allow CALL_ID` 或 `--deny CALL_ID` |
| `paused`，等待对账 | 检查外部实际结果，再用 `agent resume TURN_ID --reconcile CALL_ID=ok\|failed` |
| `paused`，预算不足 | 按状态显示的维度增加预算，再续跑同一 Turn |
| `completed`、`cancelled`、`failed` | 查阅本轮记录 |

重启后，已提交的应用结果会留在原 Turn；有持久回执的工具可以补收回执。仍待派发的调用重新走工具管道和当前权限。已开始且结果不明的非幂等调用进入对账。只读工具可以在其结果未确认时继续，其他新派发和模型续作等待对账。上下文压缩会保留原始任务、近期调用和证据索引，原始持久记录仍可回放。用 `read_artifact` 的 `find` 按原工具参数的完整值查找当前 Turn 的压缩回执，例如原文件名。

CLI 执行退出码为 `0` 完成、`1` 终态失败或运行配置错误、`2` 暂停或中断、`3` 用法或选择错误、`130` 取消。`agent cancel` 自身在请求成功写入时返回 `0`。

## 聊天里的能力面板

运行 `agent chat`，按 **F10** 或输入 `/extensions` 打开面板。左右键切换页签，上下键选择条目，Enter 查看详情，Esc 返回输入框。有鼠标时也可以点击页签和操作。

| 页签 | 可以做什么 |
| --- | --- |
| **MCP** | 查看已配置的服务、发现状态和工具范围。添加 HTTP 或 Stdio 服务，启用、禁用、移除、重连，或打开浏览器做 OAuth 登录。 |
| **Skills** | 查看当前目录、来源和说明。按 **U** 把选中的 Skill 加到本轮，原有输入和附件会保留。新建或编辑 `.agents/skills/<名称>/SKILL.md` 后按 **R** 刷新。 |
| **插件** | 查看 Browser 插件的安装和启用状态。按 **I** 从相应版本的发布制品安装，按 **Z** 选择本机 ZIP，也可以从面板启用或禁用。 |

前台聊天在下一次执行时使用更新后的工具。后台聊天保存同一份配置，宿主在装配任务时加载它。明确选中的 Skill 由该任务通过 `invoke_skill` 加载，回执随 Turn 保存。工具和网络仍按当前工作区策略执行。

管道输入同样可以使用这些命令。

```text
/mcp add http example --url https://provider.example/mcp --oauth --tool read_example
/mcp login example
/mcp disable example
/skill use project-review 检查这次改动
/plugin install browser --from /absolute/path/browser.zip
```

## 工作区与权限

权限声明位于项目 `.praxis/permissions.json`。它支持工具、路径和网络规则。默认命令执行由 macOS Seatbelt 约束。工具准入、审批复用、调用日志和检查点由同一管道管理。可以用 `agent checkpoint --help` 查看检查点操作，用 `agent delivery --help` 查看交付命令。工具扩展通过 `agent mcp --help` 配置和检查。

## 可选浏览器插件

在装有 Google Chrome 的 Mac 上，按需安装由 Praxis 分发的浏览器插件。终端、Python SDK 和后台宿主共用同一份安装状态。安装插件后，任务需要浏览器时才会启动 Chrome。

```bash
agent plugin install browser
agent plugin status browser
agent chat
```

在聊天里直接说“读一下这个动态网页”或“用 Chrome 打开 http://127.0.0.1:3000，点保存，再检查页面结果”。公开网页渲染和本地交互都使用系统 Chrome。本地页面工具限定到当前开发地址的端口，并按当前会话的工具与网络权限执行。截图写入工作区的工件目录，路径和摘要随工具回执保存。

要让代理使用你已登录的页面，在 Chrome 中安装官方 Playwright Extension，再在聊天里请它连接现有标签页。Chrome 会打开选择页，你选择一个要共享的标签。关闭标签或更换站点后需要重新共享。 [Chrome 扩展说明](https://playwright.dev/mcp/configuration/browser-extension)

用 `agent plugin disable browser` 停用插件，用 `agent plugin enable browser` 重新启用。验证本机发布候选时，可用 `agent plugin install browser --from /absolute/path/praxis-browser-PLATFORM-PYTHON.zip` 安装配套制品。

## 外部 MCP OAuth

连接支持浏览器 OAuth 的远程 MCP 服务时，添加服务并选择要开放给代理的工具，然后手动登录。

```bash
agent mcp add http example --url https://provider.example/mcp --oauth --tool read_example
agent mcp login example
```

在服务商页面核对账号和授权范围，授权完成后回到 Praxis。登录与后续调用共用工作区的网络权限。服务商需要预注册应用时，使用由该服务商为你的应用颁发的客户端配置。

远程 MCP 默认直连并校验公共地址。如果你在受信代理环境中运行，可仅在启动 Praxis 的宿主环境中显式设置 `PRAXIS_MCP_PROXY`。代理负责最终目的地址的路由和校验。Praxis 仍逐请求检查公开 HTTPS 地址与 OAuth 授权域名。浏览器登录后的凭据由本机凭据设施保存。

## 后台与嵌入程序

用 `agent host start` 启动当前工作区数据库的执行宿主，`agent run ... --background` 提交任务。`agent host status` 查看宿主状态，`agent host stop` 停止执行进程。 [后台执行](background-execution.md)

应用按需用 `async with open_session(...)` 打开执行会话，用 `open_controls(...)` 查看状态、回放或请求取消。 [CLI 与 SDK 对照](sdk.md)
