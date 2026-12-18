# Praxis 使用指南

## 第一次运行

先在项目目录选择一个具体、可查验的任务。CLI 适合在任何编辑器旁工作。macOS Workbench 提供项目选择、模型设置和运行界面。两个入口都能用 Thread 组织多轮任务。

```mermaid
flowchart TD
    A["选择项目目录"] --> B["配置模型与凭据"]
    B --> C["提交目标 · agent chat / run 或 Workbench"]
    C --> D["查看计划、状态与工具回执"]
    D --> E{"需要处理的状态"}
    E -->|"等待审批"| F["核对调用范围 · 批准或拒绝"]
    E -->|"中断或预算耗尽"| G["排除阻塞或调整预算"]
    E -->|"结果未知"| H["核对实际结果 · 提交对账"]
    F --> I["用原 Turn ID 恢复"]
    G --> I
    H --> I
    I --> D
    E -->|"本轮完成"| J["检查 diff 和验证回执"]
    J --> K["在同一 Thread 提交下一轮"]

    classDef action fill:#eaf2fe,stroke:#6c95c6,color:#162941
    classDef recovery fill:#fff3df,stroke:#c09c61,color:#412c0f
    classDef verified fill:#e6f4ec,stroke:#64947a,color:#17382b
    class A,B,C,D action
    class E,F,G,H,I recovery
    class J,K verified
```

### 工具按需发现

`agent run`、`agent chat` 和 `agent host start` 均支持 `--tool-mode auto|full`。默认 `auto` 保留文件、命令、计划和证据读取等基础工具。网页、浏览器、数据检查和已配置的 MCP 服务可通过 `discover_tools` 发现。使用 `full` 可直接发布全部获准的定义。后台任务使用启动宿主时的配置，恢复会话使用原 Turn 的配置。

| discover_tools 参数 | 用法 |
|---|---|
| `query` | 必填。输入能力关键词、分组（如 `web`、`browser`、`data`、`mcp`）、完整名称或 `select:web_fetch,web_search`。用 `+词` 指定必需项，用 `*` 分页浏览 |
| `limit` | 每次返回 1 到 5 个匹配项，默认 5 个 |
| `offset` | 从 0 起，继续时使用上一条结果中的 `next_offset` |

发现入口只检索当前会话已获准的目录，不发起额外的模型查询。工具发现和实际执行是两次独立操作。发现结果记录在当前 Turn，下一次模型请求才会收到工具定义，调用时仍须通过权限和审批。活动页面的后续操作保持可用。历史压缩或重启后，系统用本轮已提交的发现回执和当前工具版本恢复可用定义。窗口不足时可以暂时移出较早加载的定义，按名称重新发现即可。

### 模型和凭据

按 [安装步骤](../README.md#快速上手) 构建并安装当前源码。已有模型时可直接使用以下命令。

```bash
agent models list
agent models show work
agent models check work
agent chat --model work --thread parser
```

`work` 是本地别名，`--remote-model-id` 是模型服务识别的 ID。模型容量和输出上限按服务配置。环境变量优先于保存的凭据；`agent models login` 用隐藏输入保存凭据，macOS 使用 Keychain，POSIX 文件后端使用私有文件。Workbench 中也可以选择本机 `.env` 文件，运行时按连接配置中的变量名查找凭据。连接检查会发真实请求。

Praxis 将 `.env` 作为凭据文件保护。代理文件工具、受限子进程和工作区快照都排除该文件。新建的会话数据库使用私有权限，已有数据库在写入入口打开时收紧权限。

自动审批的模型请求计入当前轮次的 token 预算。费用预算使用审查模型自己的单价。审查模型未配置单价时，设置了费用预算的请求会转交人工审批。

### 无凭据的离线演练

这个例子用一次固定模型回复验证 CLI、Turn 创建与持久回放。安装 `agent` 后，在临时工作区运行。

```bash
demo_dir="$(mktemp -d)"
cat > "$demo_dir/responses.json" <<'JSON'
[{"content":"离线运行成功。"}]
JSON
agent run "检查运行入口" --workspace "$demo_dir" \
  --scripted "$demo_dir/responses.json" --thread demo
agent status --workspace "$demo_dir" --thread demo
agent log --workspace "$demo_dir" --thread demo --after-seq 0
```

## 执行、查看和恢复

```bash
cd /absolute/project
agent run "修复 CSV 解析并运行相关测试" --thread parser
agent status --thread parser
agent status TURN_ID
agent status TURN_ID --after-seq 0
agent log --thread parser --after-seq 0
agent chat --thread parser
```

将 `TURN_ID` 替换为 `run` 或 `status` 显示的实际 ID。每条新请求创建 Turn。使用同一 `--thread` 可以接着聊，使用 `resume` 则继续原 Turn。自定义数据库时，在执行、查看和恢复命令中使用相同的 `--db-path`。

| 观察到的状态 | 操作 |
| --- | --- |
| `paused`，等待审批 | 查看目标和工具，选择 `agent resume TURN_ID --allow CALL_ID` 或 `agent resume TURN_ID --deny CALL_ID` |
| `paused`，结果未知 | 用 `agent status TURN_ID` 查看每项的工具、窗口、路径和可用动作，再按具体票据对账 |
| `paused`，预算耗尽 | 按状态显示的维度增加预算，例如 `agent resume TURN_ID --extend-steps 5` |
| `interrupted` | 排除进程、模型或网络故障后，执行 `agent resume TURN_ID --confirm` |
| `completed`、`cancelled`、`failed` | 回看本轮原因、事件和验证记录，按需在原 Thread 中提交新任务 |

默认不限制工具轮数。需要控制步数时用 `--max-steps` 或 SDK 的 `Limits(steps=...)` 设置同一份预算。额度用尽后可用 `agent resume TURN_ID --extend-steps 10` 追加 10 轮。重开后按原记录继续计数。长任务建议单独设置 `--max-tokens`。一次请求在派发前会预留输入和最大输出额度，因此可能在实际用量达到上限前暂停。

若你确认要保留当前文件，且状态列出了 `keep_current`，执行 `agent resume TURN_ID --resolve ID=keep_current`。把 `ID` 替换成对应操作的完整编号。它会关闭旧写入并要求后续覆盖前重新读取。若程序在替换文件过程中退出、目标缺失且备份和临时文件均可核验，状态会列出 `restore_original`，用于单独恢复原文件。

其他未知结果按实际情况选 `confirm_ok` 或 `confirm_failed`。可以重复传入 `--resolve` 处理多项。文件或暂停状态发生变化时重新查看票据。旧形式 `--reconcile CALL_ID=ok` 和 `CALL_ID=failed` 适用于能唯一定位的普通结果核实。

`agent verify --db-path /absolute/path/praxis.sqlite` 只读检查日志序号、调用与回执配对及状态投影。代码检查的命令和版本见下方交付流程。

`agent cancel TURN_ID` 持久化取消请求。CLI 执行退出码为 `0` 完成、`1` 失败或运行配置错误、`2` 暂停或中断、`3` 用法或选择错误、`130` 取消。日志按持久序号回放。

在任务运行或暂停时，可用 `agent steer "补充要求" --expected-turn-id TURN_ID` 追加纠正。恢复时继续使用同一 Turn。压缩不会清除当前任务原文、定向纠正或最新计划。活动命令的状态来自工作区记录，可以用 `manage_command` 查询原会话。不要仅根据旧摘要重启命令。

遇到 `context_window_exceeded` 或 `context_overflow_no_progress` 时，原始执行记录仍保留。前者表示本地容量不足，后者表示模型服务报告超限后无法进一步缩小请求。增加步骤预算不能扩大上下文窗口。

自动压缩由模型窗口与输出预算决定。未配置软阈值时，一般从上下文容量扣掉最大输出和 8,192 tokens 的预留量。如果扣完预留量已没有空间，就在达到硬容量时处理。显式设置 `auto_compact_token_limit=0` 会关闭主动压缩。无需为了测试恢复而修改日常模型配置。

模型可以用 `read_artifact` 的 `{"find":"receipts:"}` 查看当前 Turn 最近的工具回执编号，用 `{"find":"before:123 receipts:"}` 继续向前翻页。用 `{"find":"seq:123"}` 读取指定的有效原始结果。也可按已归档工具的精确字符串参数查找，多个匹配时按提示提供序号。参数查询不搜索输出正文。归档缺失时，系统会尝试从原始记录重建并校验归档。历史回执反映当时的执行结果，确认当前文件仍须重新读取。[执行记录与恢复设计](architecture.md#暂停恢复与上下文)

### 长任务日志与按需回读

压缩后可以从工作区的 SQLite 日志还原单次执行的公开时间线。把下面的 `TURN_ID` 换成实际编号。导出的 Markdown 可能含源码、路径、命令输出和用户输入，建议保存到私人目录，分享前检查内容。

```bash
agent log --markdown TURN_ID --workspace . > "$HOME/praxis-task.md"
```

模型在当前 Turn 内可以用 `read_artifact` 按需读取，下表列出 `find` 参数。所有页面都支持 `offset` 和 `max_bytes` 字节分页，下一页沿用返回的 `next_offset`。任务页由原始记录即时生成，改动导出文件不会改变运行状态。

| 查询 | 读取内容 |
| --- | --- |
| `task.md` | 本轮任务原文、逐次纠正和最新计划 |
| `history:` 或 `before:123 history:` | 最近 24 条或指定序号之前的对话和工具索引 |
| `event:12` | 本轮用户输入、纠正或模型公开回复，工具调用只列名称 |
| `seq:123` | 可查的有效工具回执，外部化正文按其 digest 另取 |
| `arg:task.md` | 归档工具参数中真正名为 task.md 的文件，其他保留字同理 |

达到阈值后，采样使用压缩过的历史和必要状态。完整日志留在本地，Markdown 不会自动整篇注入。恢复同一次任务请使用原 Turn ID。新 Turn 无法按上述编号读取上一轮私有日志。普通模式下模型可以在计划仍有待办时结束，`completed` 只表示本次执行已结束，交付还需要核实最后改动后的测试和回执。

## 聊天里的能力面板

在 `agent chat` 里按 **F10** 或输入 `/extensions`。用方向键切换页签和条目，Enter 查看详情，Esc 返回。输入 `/help` 可查看当前聊天命令。

| 页签 | 适合的操作 |
| --- | --- |
| **MCP** | 查看已注册服务和发现的工具范围，管理 HTTP、Stdio 和 OAuth 连接。 |
| **Skills** | 查看来源和说明。按 **U** 把选中的 Skill 加到本轮。编辑 `.agents/skills/<名称>/SKILL.md` 后按 **R** 刷新。 |
| **插件** | 查看 Browser 插件状态，选择发布制品或本机 ZIP 安装，按需启用和停用。 |

远程 MCP 示例。用服务商提供的地址和实际工具名替换示例值。

```bash
agent mcp add http example --url https://provider.example/mcp --oauth --tool read_example
agent mcp login example
```

授权时核对服务商、账号和权限范围。HTTP MCP 登录和后续调用均受网络策略约束。宿主可通过显式 `PRAXIS_MCP_PROXY` 配置受信代理；代理负责目的地址路由和校验，Praxis 继续检查公开 HTTPS 地址和 OAuth 授权域名。

## 工作区与权限

Praxis 在选定项目目录运行。项目可通过 `.praxis/permissions.json` 声明工具、路径和网络规则。CLI、SDK 和 Workbench 使用这套权限管道；选用某个工具、MCP 服务或 Skill 后，实际调用仍会接受权限检查。

下面的示例声明工作区外的一处只读资料和一个需要询问的网络域名。相对文件路径以当前工作区为基准。使用前替换示例绝对路径。

```json
{
  "profile": "workspace",
  "approval": "on-request",
  "filesystem": [
    {"path": "/absolute/shared/reference", "access": "read"}
  ],
  "network": {
    "rules": [{"domain": "docs.example.com", "decision": "ask"}]
  }
}
```

文件工具与子进程沙箱分别检查权限。隔离环境当前由 macOS Seatbelt 提供，Ubuntu 的可用范围见 [部署说明](../DEPLOY_UBUNTU.md)。

### 普通任务如何推进

CLI 和 SDK 每轮按当时的权限和实际发布的工具生成默认指令。模型可以先说明进展、调用工具、检查回执，再决定下一步。直接问答可以零次调用结束。普通模式没有额外的模型裁判。需要强制运行指定检查时，使用下文的完成策略。

| 场景 | 工具和回执 |
|---|---|
| 项目构建与测试 | `bash` 在工作区以非登录模式执行，使用精简环境，不加载登录配置。按项目约定显式选择解释器。即使没有输出也检查整个命令的 `exit_code`。 |
| 运行脚本 | 通过 `bash` 调用项目解释器，例如 `python3 script.py`。命令环境优先搜索工作区的 `.venv/bin` 和 `node_modules/.bin`。超长输出的终态预览保留首尾，省略中间部分。 |
| 后台命令 | `state=running` 只表示已经启动。用 `manage_command` 和原 `session_id` 等待或读日志。`wait_seconds` 只控制本次等待，`timed_out=true` 表示命令自身超时。 |
| 列目录、搜文本 | 将 `list_files` 的 `next_cursor` 传回 `cursor`。将 `search_text` 的 `next_offset` 传回 `offset`，单位是匹配行，`total_matches` 只计本页。保持查询范围不变，文件发生变化时重新开始。`source_truncated=true` 表示原始观察不完整，需要缩小范围或直接读取。 |
| 文件、归档和日志 | 按 `next_offset` 续读字节页，用 `next_start_line` 续读行页。字节预算小于首个 UTF-8 字符时，工具可多取最多 3 字节以返回完整字符。 |

后台命令的 `read` 按字节读取每路日志最先保留的 16,000 字节。命令结束后，`wait` 和 `status` 提供首尾预览。输出过长时，中间省略的部分无法通过分页找回。

例如，执行成功的工具可以返回 `[state=completed exit_code=7 timed_out=false]`。这表示命令已执行，进程返回 7。工具调用状态和被调用程序的退出码各自独立。模型看到的头部由[回执投影](../praxis/core/tool_output.py)生成，持久化正文仍保留原始输出。压缩摘要只保留有限条简要事实，可通过原始回执核实细节。

## 可选浏览器插件

在装有 Google Chrome 的 Mac 上，用同版本、同平台及适配 Python ABI 的插件制品。源码构建与已安装制品的版本来源不同或需要验证本机候选时，直接指定配套 ZIP。

```bash
agent plugin install browser --from /absolute/path/praxis-browser-darwin-arm64-cp312.zip
agent plugin status browser
agent chat
```

任务需要时启动 Chrome，公开页面可渲染读取，本地交互按当前会话的网络和工具权限执行。要共享已登录的页面，可以安装官方 Playwright 扩展，在 Chrome 的选择页中选定标签。截图的路径和摘要随工具回执保存。[Playwright 扩展说明](https://playwright.dev/mcp/configuration/browser-extension)

请求和浏览器流量上限可在宿主配置目录的 `web.json` 中设置。默认目录是 `~/.config/praxis`，也可以通过 `PRAXIS_CONFIG_DIR` 指定。已有配置时合并示例中的 `limits` 和 `browser` 两块。设置了 `PRAXIS_WEB_LIMITS` 时，运行时优先读取该变量指定的扁平请求上限文件。[请求和流量上限示例](../configs/web-limits.example.json)

## 核对变更与交付

交付模式中的 `bash` 在没有 `.git` 的隔离副本中运行。查询实际 Git 候选请用 `agent delivery preview`。仅当命令已结束且派发、检查点、隔离副本的空差异记录和工具回执完全匹配时，该命令才不会阻止原生文件改动进入交付。非空候选或证据不全时仍需审查。命令退出码与文件差异分别判断，空差异不能证明测试通过。

在 Git 工作区中先核对 `git diff`，再选择对应 Turn 和交付分支。预览会显示目标、选中的改动路径和冲突。

需要交付工具时在前台创建任务时加 `--enable-delivery`。若必须通过指定检查才能完成，可将 `{"version": 1, "local_checks": ["test"]}` 保存为 `completion.json`，执行 `agent run "修复 CSV 解析" --thread parser --completion-policy completion.json`。检查名称对应下方配置。

在 `.praxis/delivery_checks.json` 中配置可复用的验证命令。下面的例子适用于测试位于 `tests/` 的 Pytest 项目，可按项目已经配置好的解释器和测试入口调整。

```json
{
  "checks": {
    "test": {"command": "python -m pytest -q tests", "timeout_seconds": 120}
  }
}
```

```bash
git diff --stat
agent delivery preview TURN_ID --thread parser \
  --branch praxis/parser-fix --message "Fix CSV parsing"
agent delivery verify --thread parser --check test --preview-id PREVIEW_ID
```

使用预览返回的 `PREVIEW_ID` 验证对应快照。核对预览和验证结果后，可通过 `agent delivery commit --help` 查看如何申请提交对应预览。提交、推送和建 PR 各有单独的动作。需要还原工作区改动时，可以先用 `agent checkpoint preview --help` 查看影响范围。 [检查配置读取](../praxis/core/verification.py) · [远端观测](channels.md#观察-ci-与准备发布)

要在关闭终端后继续运行，使用 [后台宿主](background-execution.md)。应用内嵌和恢复使用 [Python SDK](sdk.md)。
