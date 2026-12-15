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
| 2 | [run_turn](../praxis/core/turn.py) → [request_inputs](../praxis/core/request.py) | 合并当前输入、计划、适用目录的项目指令和本步可以调用的工具 | `model_response.request_basis` 中的输入序号、指令摘要和已发布工具版本 |
| 3 | [模型采样](../praxis/core/sampling.py) → [response_termination](../praxis/protocol/models.py) | 区分正常回答、工具请求、截断和损坏的声明。截断保留部分输出并中断，过滤或非法参数会失败 | `model_attempt`、`model_response` 与 `turn_status.reason` |
| 4 | [execute_batch → execute → _dispatch](../praxis/core/pipeline.py) | 核实权限、审批、预算和写锁。排队期间若收到新约束，旧调用会得到 `not_executed`，模型重新决策 | 同一声明窗口的 `approval_request`、`tool_call`、`tool_result` |
| 5 | [read / write](../praxis/tools/builtins/filesystem.py) → [文件安装](../praxis/atomic_fs.py) | 覆盖文件前核对读过的内容和权限。缺少基线返回 `baseline_required`，读取后变更返回 `write_conflict` | 文件前后摘要、权限位、开始标记和临时文件身份 |
| 6 | [evaluate_completion](../praxis/core/completion.py) → [TurnResult](../praxis/core/results.py) | 根据本轮要求核对本地检查、整合、交付或 CI 的版本。证据齐备后复查新输入和取消请求 | `completion_candidate`、回执 ID、`verification_version` 和终态 |

想直接看这条链怎样协作，可以单跑下面的用例。它使用临时 Git 仓库、本机确定性模型服务和真实 CLI、SDK、文件及 Git 操作，包含压缩、用户改动、重开、旧审批失效和版本验收。隔离执行部分需要可用的沙箱后端。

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
- **调用身份**。模型可以在不同回复中复用 `call_id`。同一 Thread 内用 `(turn_id, window_seq, call_id)` 找到声明，`window_seq` 是声明所在条目的序号。回执携带的 `dispatch_item_id` 必须指向该声明的对应派发，防止迟到结果结清新尝试。[配对规则](../praxis/protocol/call_history.py) · [SQLite 投影](../praxis/store/tool_state.py)
- **写入与对账**。原生单文件写入可在派发时保存条件。恢复时若有证据证明尚未开始且条件仍然匹配，才可续写。出现 `write_started` 后缺少回执时，先核对目标和备份。多文件补丁会记录已完成的部分，审查页提示覆盖范围。[恢复动作](../praxis/core/resolutions.py) · [进程中断用例](../tests/praxis/acceptance/test_write_safety.py)
- **上下文与原始记录**。压缩选择已闭合的工具组。生成摘要期间若选中的回执或当前边界改变，提交事务放弃过期摘要并结算用量。后续独立输入按序号回放。工具证据查询遇到同名候选时可用原序号定位。[上下文读取](../praxis/core/context_window.py) · [压缩实现](../praxis/core/compaction.py)
- **连续压缩**。新摘要会在日志末尾追加，但它描述的工作可能早于刚保留的工具组。选择下一次压缩内容时，先按落盘序号确定保留尾部的截止点，再按事件所处的历史位置排列。检查点用 `covered_seqs` 记录实际替换的条目，`covered_from` 和 `covered_to` 表示这些内容描述的历史范围。[连续压缩用例](../tests/praxis/test_compaction.py#L1154)
- **模型看到的进度**。当前任务原文和定向追加指令独立保留。空间足够时，摘要请求会带上原始目标作为背景，定向追加指令仅供当前 Turn 使用。计划按原回执位置恢复。开启归档时，每份摘要最多携带 12 条文件改动或进程退出记录，每条最多 320 字符，可按序号查回完整回执。[消息顺序](../praxis/core/context.py) · [计划投影](../praxis/core/planning.py)
- **重复读取**。每次读取都要经过权限检查和实际执行。对同一 Turn 中成功、完整的内置幂等工作区读取，目标、参数、结果及元数据一致时，可把模型请求中的旧正文缩成指向新回执的提示。最近一批的匹配序号记录在 `request_basis.repeated_reads` 中，键为新序号，值为上次的序号。原始工具记录不变。[读取比对](../praxis/core/observations.py) · [请求组装](../praxis/core/request.py)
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
| 子代理 | 子任务分配与结果随父任务记录。受托写入的子任务可在隔离工作树工作，父任务检查候选改动与冲突后才集成。[子代理执行](../praxis/core/agents.py) · [工作树实现](../praxis/adapters/workspaces/git.py) |
| 验证与发布 | Turn 终态、对快照执行的验证结果、Git 操作和远端 CI 各有自己的记录。Git 发布面向特定预览与目标。[本地交付](guide.md#核对变更与交付) · [远端观测](channels.md#观察-ci-与准备发布) |

独立的 `rag` 命令由 `rag.cli` 提供。发行包同时包含 Praxis、RAG 及仍用于建模与配置的共享模块，入口声明见 [pyproject.toml](../pyproject.toml)。
