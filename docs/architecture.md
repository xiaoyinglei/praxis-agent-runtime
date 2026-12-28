# Praxis 系统架构

Praxis 用 **Thread** 组织对话，用 **Turn** 持有一次请求的执行身份。运行层负责推进步骤、验证工具调用和保存回执。终端、桌面、SDK 和宿主分别提供交互或调度入口。

## 组件与依赖

```mermaid
flowchart TD
    CLI["终端 CLI / TUI"]
    GUI["macOS Workbench"]
    SDK["Python SDK"]
    HOST["后台宿主"]
    BRIDGE["Python bridge · JSONL"]
    BUILD["composition.py · 装配依赖"]
    SESSION["Session · Thread 与执行锁"]
    TURN["Turn · 模型步骤与恢复"]
    PIPE["工具管道 · 权限与派发"]
    MODEL["模型适配器"]
    TOOLS["文件、Git、沙箱、Web、MCP"]
    DB[("SQLite · 事件、状态、任务")]
    ART[("Artifacts · 内容摘要和原始证据")]

    CLI --> BUILD
    GUI --> BRIDGE --> BUILD
    SDK --> BUILD
    HOST --> BUILD
    BUILD --> SESSION --> TURN
    TURN --> MODEL
    TURN --> PIPE --> TOOLS
    SESSION --> DB
    TURN --> DB
    PIPE --> DB
    PIPE --> ART

    classDef entry fill:#eaf2fe,stroke:#6c95c6,color:#162941
    classDef runtime fill:#e6f4ec,stroke:#64947a,color:#17382b
    classDef boundary fill:#fff3df,stroke:#c09c61,color:#412c0f
    classDef record fill:#f1eafb,stroke:#967db0,color:#34234d
    class CLI,GUI,SDK,HOST,BRIDGE entry
    class BUILD,SESSION,TURN,PIPE runtime
    class MODEL,TOOLS boundary
    class DB,ART record
```

| 组件 | 负责的决策与状态 | 源码 |
| --- | --- | --- |
| 产品入口 | 解析命令，等待或排队，呈现计划、审批和结果 | [CLI](../praxis/interfaces/cli/main.py)、[SDK](../praxis/sdk.py)、[Workbench bridge](../praxis-workbench-preview/runtime/bridge.py)、[宿主](../praxis/interfaces/host.py) |
| 装配 | 绑定工作区、数据库、模型、已发现的工具和权限配置 | [composition.py](../praxis/composition.py) |
| Session | 处理 Thread、执行锁、外部取消和续跑 | [session.py](../praxis/core/session.py) |
| Turn | 推进模型和工具步骤，管理预算，产出结果与终止原因 | [turn.py](../praxis/core/turn.py)、[状态机](../praxis/core/statemachine.py) |
| 工具管道 | 解析调用范围，核对权限、审批与沙箱条件，记录派发及回执 | [pipeline.py](../praxis/core/pipeline.py)、[permission.py](../praxis/core/permission.py) |
| 持久化 | 追加条目、更新状态投影，存放超限输出和其他证据 | [log.py](../praxis/store/log.py)、[artifacts.py](../praxis/store/artifacts.py) |

## 读代码时跟踪一次写入

从 `agent run` 发出“修改 entry.sh 并保留执行权限”，沿着同一个 Turn ID 读下面这条链。每行最后一列给出遇到故障时最先查的证据。

| 顺序 | 从哪个对象开始读 | 它做的决定 | 去哪里核对 |
| --- | --- | --- | --- |
| 1 | [Session.submit](../praxis/core/session.py) | 取得 Thread 执行权，绑定工作区身份、模型、预算和完成条件 | Turn 的 `binding` 和 `user_message` |
| 2 | [run_turn](../praxis/core/turn.py) → [RequestCapacity.prepare](../praxis/core/request_capacity.py) → [RequestBuilder.build](../praxis/core/request.py) | 用同一份工具集合生成系统提示、请求和发布记录，按实际请求检查容量 | `model_response.request` 中的输入序号、指令摘要和已发布工具版本 |
| 3 | [模型采样](../praxis/core/sampling.py) → [response_termination](../praxis/protocol/models.py) | 区分正常回答、工具请求、截断和损坏的声明。截断保留部分输出并中断，过滤或非法参数会失败 | `model_attempt`、`model_response` 与 `turn_status.reason` |
| 4 | [execute_batch → execute → _dispatch](../praxis/core/pipeline.py) | 核实权限、审批、预算和写锁。排队期间若收到新约束，旧调用会得到 `not_executed`，模型重新决策 | 同一声明窗口的 `approval_request`、`tool_dispatch`、`tool_result` |
| 5 | [read / write](../praxis/tools/builtins/filesystem.py) → [文件安装](../praxis/atomic_fs.py) | 覆盖文件前核对读过的内容和权限。缺少基线返回 `baseline_required`，读取后变更返回 `write_conflict` | 文件前后摘要、权限位、开始标记和临时文件身份 |
| 6 | [evaluate_completion](../praxis/core/completion.py) → [TurnResult](../praxis/core/results.py) | 根据本轮要求核对本地检查、整合、交付或 CI 的版本。证据齐备后复查新输入和取消请求 | `completion_candidate`、回执 ID、`verification_version` 和终态 |

想追踪一个工具为什么能被发现、发布或拒绝，可以从[工具调用链](tool-use.md)中的查表示例开始。下面的用例则使用临时 Git 仓库、本机确定性模型服务和真实 CLI、SDK、文件及 Git 操作，包含压缩、用户改动、重开、旧审批失效和版本验收。隔离执行部分需要可用的沙箱后端。

```bash
uv run pytest -q tests/praxis/acceptance/test_phase6_compaction_flow.py -k cli_to_public_sdk
```

## 一次 Turn 如何执行

```mermaid
sequenceDiagram
    participant E as CLI / SDK / Workbench / 宿主
    participant S as Session / Turn
    participant D as SQLite
    participant M as 模型
    participant T as 工具管道
    E->>S: 提交请求
    S->>D: 记录输入、Turn 与执行身份
    loop 直到返回、暂停或中断
        S->>M: 发送上下文与本次可用工具
        M-->>S: 回复或工具调用
        S->>D: 保存模型回复
        opt 模型请求调用工具
            S->>T: 检查参数、资源与策略
            alt 需要用户批准
                T->>D: 保存审批请求
                S-->>E: 返回 paused
                E->>S: 带原 Turn ID 恢复并提交决策
            else 获准执行
                T->>D: 保存派发身份与适用检查点
                T->>T: 执行工具
                T->>D: 保存回执与证据引用
            end
        end
    end
    S-->>E: 返回状态、原因与可用操作
```

计划步骤随 Turn 展示，模型可以更新计划。工具准入依据解析后的调用、当前权限和执行边界。界面上的计划、模型文字和持久工具回执分别表达意图、输出与执行事实。

## 暂停、恢复与上下文

- **执行身份**。一次提交获得 Turn ID，同一执行从暂停或中断恢复时沿用该 ID。后台任务在领取时复核原目录身份。根目录丢失或同名替换会使任务拒收。[执行位置](../praxis/core/execution.py) · [队列](../praxis/core/host_jobs.py)
- **调用身份**。模型可以在不同回复中复用 `call_id`。同一 Thread 内用 `(turn_id, declaration_seq, call_id)` 找到声明，`declaration_seq` 是声明所在条目的序号。回执携带的 `dispatch_id` 必须指向该声明的对应派发，防止迟到结果结清新尝试。[配对规则](../praxis/protocol/call_history.py) · [SQLite 投影](../praxis/store/tool_state.py)
- **声明和分派**。`model_response.tool_calls` 保存模型提出的 `tool_call` 块。审批暂停时不写结果。未执行的中断调用以 `not_executed` 结束。已经分派却缺少可信回执时先暂停核实，对账结果用 `resolves_seq` 引用 `outcome_unknown`。安全重试用 `retry_of` 指向原分派。幂等性本身不授权重试。
- **存储**。`turns.binding.tool_protocol` 为 2。`items`、`tool_runtime` 与 `tool_windows` 在同一事务内更新。`tool_snapshots` 按内容摘要保存定义、配置和策略。物理索引列 `window_seq`、`dispatch_item_id` 分别对应声明序号和分派 ID。
- **写入与对账**。原生单文件写入可在派发时保存条件。恢复时若有证据证明尚未开始且条件仍然匹配，才可续写。出现 `write_started` 后缺少回执时，先核对目标和备份。多文件补丁会记录已完成的部分，审查页提示覆盖范围。[恢复动作](../praxis/core/resolutions.py) · [进程中断用例](../tests/praxis/acceptance/test_write_safety.py)
- **上下文与原始记录**。压缩选择已闭合的工具组。生成摘要期间若选中的回执或当前边界改变，提交事务放弃过期摘要并结算用量。后续独立输入按序号回放。工具证据查询遇到同名候选时可用原序号定位。[上下文读取](../praxis/core/context_window.py) · [压缩实现](../praxis/core/compaction.py)
- **连续压缩**。按原事件位置组织声明和有效结果。按完整组切分摘要输入，单组过大时分页。每个分片只接受本片有效结果的引用。旧摘要不再反复提交给模型，保留有上限的历史片段及最近六条纯对话索引。软压缩优先保留刚返回的工具组，连续压缩时预算允许则保留最近三组。新积累不足时推迟下一次软压缩，硬容量仍单独检查。[连续压缩用例](../tests/praxis/test_compaction.py) · [引用与分片](../tests/praxis/test_focus_summary.py)
- **检查点**。摘要与边界共享 `window_id`，`previous_window_id` 指向上一窗口。`covered_seqs` 和 `retained_seqs` 记录替换与保留的原件。v3 用 SHA-256 校验摘要和清单，v4 追加对保留原行的内容校验。冷启动检查祖先依赖链，遇到失效摘要时回放到可信前缀，再应用尾部原始事件。v4 保留原行丢失或被改写时停止恢复，避免用合成结果掩盖损坏。校验范围不覆盖全库，也不能认证数据库来源。旧版历史沿用原保障。[恢复用例](../tests/praxis/test_continuity_journal.py)
- **日志与回读**。[Markdown 视图](../praxis/core/journal.py) 从原始事件按 Turn 生成，CLI 和 SDK 使用同一个投影。工具只按当前执行取页，跳过隐藏推理、审批内部字段和递归日志正文。回读的日志页只对当前任务可见，跨轮保留工具配对并移除页正文。SQLite 和单独存储的制品仍需一起保留。Markdown 适合查阅，不足以恢复执行权限、在途副作用和预算。
- **模型看到的进度**。当前任务原文和定向追加指令独立保留。空间足够时，摘要请求会带上原始目标作为背景，定向追加指令的原始事件只投给当前 Turn。后续工具和摘要仍可能反映执行这些要求的结果。计划按原回执位置恢复。开启归档时，每份摘要最多携带 12 条读取、改动或进程等回执提示，每条最多 320 字符，可按序号查回完整回执。仅当变更覆盖精确且前后版本明确时才标注创建、修改或删除。后续摘要在预算允许时使用最近三条历史变更提示，不能用读取文件的行为推断文件来源或修改权限。[消息顺序](../praxis/core/context.py) · [计划投影](../praxis/core/planning.py)
- **重复读取**。每次读取都要经过权限检查和实际执行。对同一 Turn 中成功、完整的内置幂等工作区读取，目标、参数、结果及元数据一致时，可把模型请求中的旧正文缩成指向新回执的提示。最近一批的匹配序号记录在 `context.repeated_reads` 中，键为新序号，值为上次的序号。原始工具记录不变。[读取比对](../praxis/core/observations.py) · [请求组装](../praxis/core/request.py)
- **工作状态**。普通 Turn 在进入循环时从本轮原始事件恢复已发现工具、重复读取关系、目录指令范围、后台命令和关键回执。如果在两个快照间压缩了尚未观察的事件，就从原日志补读。失败按工具和原始参数关联，同一操作成功重试会标明原失败序号。模型请求按当前权限重读目录指令，技能正文仅在目录版本指纹一致时从历史调用恢复。后台命令只观察状态，查询不会收取日志或标记已读。旧失败只是历史观察，当前验证结果仍须核对具体回执。[工作状态](../praxis/core/working_state.py) · [请求组装](../praxis/core/request.py)
- **压缩准入**。先移出冷工具，再用主请求组装器测量移除不同完整组后的剩余输入。软压缩在派发前用旧摘要、计划和回执预估收益，生成后再核算。最低节省量为软线的五分之一与摘要输出上限中较小的值，且请求必须缩小。硬容量救援只要求严格缩小，失败时可以换一个覆盖范围。边界分别记录 `input_tokens_before`、`input_tokens_after` 和分片摘要用量。前两项是同一快照的估算，不包含后续输入。核算所有尝试的消耗应检查预算结算记录，不能只统计成功边界。
- **超限恢复**。服务端明确报告上下文超限且尚未产生输出时，最多两次尝试用更小的请求继续。不会自动重放已经执行的工具。压缩没有收益或失败时保留原历史，软阈值允许继续采样。受保护内容仍然超出硬容量时中断。记录摘要失败指纹及容量诊断。恢复时重建连续失败计数和未消费的续作机会，连续三次自动压缩失败后停止主动摘要。手动指定尾部的内部归档调用没有完整的请求组装器，不提供出站容量证明。
- **异常历史**。恢复时检查新窗口的摘要身份和保留条目。缺失引用或摘要不匹配会触发原始日志回放。模型协议层单独处理孤立回执和重复调用 ID，保持原始日志可查。精确查询 `seq:N` 优先使用与摘要同步写入的归档索引，旧库回退到历史摘要查找。

- **执行预算**。默认没有固定轮数上限。显式步数预算按持久化事件核算，同一回复声明多个工具计一轮。已声明的调用在恢复时不会再计一轮。需要继续检查的完成反馈也占用步数。预算耗尽会暂停，可追加额度后恢复。[预算核算](../praxis/core/budget.py)
- **回放与实时订阅**。持久序号适合跨进程断线重连和审计。本进程订阅适合实时刷新界面。[SDK 读取示例](sdk.md#回放和实时事件)

### 看懂执行结果

`status` 说明 Turn 的执行状态，`verification` 说明明确要求的检查。问答正常结束通常是 `completed` 和 `not_requested`。等待证据显示 `pending`，命令在同一版本上实际运行并返回失败码显示 `failed`，无法建立快照或确认运行结果显示 `unknown`。通过时可按 `verification_proof_ids` 回查证据。

`agent status TURN_ID` 会对已通过的本地检查比较当前工作区。快照按记录的内容和权限比较，Git 树按文件内容和 Git 模式比较。若 Git 交付只选取了本轮文件，工作区其他用户修改也会造成差异。查看状态只读取版本和记录，检查命令由显式验证动作触发。

## 工作区、宿主与远端

| 边界 | 数据与动作 |
| --- | --- |
| 工作区 | 源码、项目权限、默认 `.praxis/praxis.sqlite` 与工作区工件。部分部署用 `--db-path` 指定独立数据库。 |
| 宿主 | 模型与连接注册、凭据、插件安装。默认全局注册库为 `~/.config/praxis/config.sqlite`，配置目录可由 `PRAXIS_CONFIG_DIR` 指定。 |
| 子进程 | 需要进程隔离的工具经过沙箱编译。当前运行时支持 macOS Seatbelt；其他平台的相关调用按权限管道拒绝执行。 |
| 子代理 | 标准主会话默认装配协作工具。[请求组装](../praxis/core/request.py) 根据当步实际发布的工具、权限及子工作区模式提供角色指引。名额和本轮已派工数量从同一快照的分配记录与子 Turn 状态计算，压缩后仍然可查。分工决定由模型作出，只有工具调用能发起分配，执行时重新检查名额及预算。子任务在同库独立 Thread/Turn 执行，复用工具管道、权限和预算，借用父模型连接。状态转换与父通知在同一事务记录，等待和恢复从日志读取。写工作树独立，主代理审阅并按版本集成。完成策略可强制核对处置与最终验证。[子代理执行](../praxis/core/agents.py) · [状态通知](../praxis/core/statemachine.py) · [工作树实现](../praxis/adapters/workspaces/git.py) · [交付核对](../praxis/core/completion.py) |
| 验证与发布 | Turn 终态、对快照执行的验证结果、Git 操作和远端 CI 各有自己的记录。Git 发布面向特定预览与目标。[本地交付](guide.md#核对变更与交付) · [远端观测](channels.md#观察-ci-与准备发布) |

独立的 `rag` 命令由 `rag.cli` 提供。发行包同时包含 Praxis、RAG 及仍用于建模与配置的共享模块，入口声明见 [pyproject.toml](../pyproject.toml)。
