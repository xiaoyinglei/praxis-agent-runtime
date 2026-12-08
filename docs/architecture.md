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

- **执行身份**。一个工作区数据库可有多个 Thread。一次提交获得 Turn ID；同一执行从暂停或中断恢复时沿用该 ID。新的用户请求创建新的 Turn。
- **派发与对账**。恢复时按持久记录区分待派发调用、已有回执和结果未知的调用。待派发项仍经过当前权限。遇到可能已产生副作用的未知调用，操作者核对真实结果后记录 `ok` 或 `failed`。[恢复入口](guide.md#执行查看和恢复)
- **上下文与原始记录**。模型请求使用运行时构建的上下文。压缩保留任务、近期工具交互与证据索引，原始记录仍可从 SQLite 回放；超限输出通过摘要定位原文。[上下文读取](../praxis/core/context_window.py) · [压缩实现](../praxis/core/compaction.py)
- **回放与实时订阅**。持久序号适合跨进程断线重连和审计。本进程订阅适合实时刷新界面。[SDK 读取示例](sdk.md#回放和实时事件)

## 工作区、宿主与远端

| 边界 | 数据与动作 |
| --- | --- |
| 工作区 | 源码、项目权限、默认 `.praxis/praxis.sqlite` 与工作区工件。部分部署用 `--db-path` 指定独立数据库。 |
| 宿主 | 模型与连接注册、凭据、插件安装。默认全局注册库为 `~/.config/praxis/config.sqlite`，配置目录可由 `PRAXIS_CONFIG_DIR` 指定。 |
| 子进程 | 需要进程隔离的工具经过沙箱编译。当前运行时支持 macOS Seatbelt；其他平台的相关调用按权限管道拒绝执行。 |
| 子代理 | 子任务分配与结果随父任务记录。受托写入的子任务可在隔离工作树工作，父任务检查候选改动与冲突后才集成。[子代理执行](../praxis/core/agents.py) · [工作树实现](../praxis/adapters/workspaces/git.py) |
| 验证与发布 | Turn 终态、对快照执行的验证结果、Git 操作和远端 CI 各有自己的记录。Git 发布面向特定预览与目标。[本地交付](guide.md#核对变更与交付) · [远端观测](channels.md#观察-ci-与准备发布) |

独立的 `rag` 命令由 `rag.cli` 提供。发行包同时包含 Praxis、RAG 及仍用于建模与配置的共享模块，入口声明见 [pyproject.toml](../pyproject.toml)。
