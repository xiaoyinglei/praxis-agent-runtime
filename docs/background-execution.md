# 后台执行

后台宿主在独立进程中领取工作区任务，终端关闭后仍可以查看结果。CLI 提交后台任务时先获得队列回执。宿主运行后，可用 Thread 查到对应 Turn。

```mermaid
sequenceDiagram
    participant C as CLI 操作者
    participant D as 工作区 SQLite
    participant H as 后台宿主
    C->>H: host start
    C->>D: run --background 写入任务
    D-->>C: 队列回执
    H->>D: 领取任务并记录 Turn
    H->>D: 保存进度、工具回执和状态
    C->>D: status / log
    opt 等待审批
        C->>D: approve TURN_ID REQUEST_SEQ allow
        H->>D: 消费已记录的决策
    end
```

## 启动和查看

```bash
cd /absolute/project
agent host start --model work
agent run "修复测试失败并验证" --thread repair --background
agent host status
agent status --thread repair
agent log --thread repair --after-seq 0
```

`work` 是已配置的模型别名。队列回执包含 `job_id`、`thread_id`、`turn_id` 和 `state`；新任务的 `turn_id` 可在领取前为空。宿主、提交、状态、控制和恢复都使用相同工作区和数据库。使用独立库时，给这些命令传同一绝对 `--db-path`。

## 审批、停止与恢复

```bash
agent status TURN_ID
agent approve TURN_ID REQUEST_SEQ allow
agent status TURN_ID --after-seq 0
```

`REQUEST_SEQ` 是审批请求记录的序号。该命令写入决策，已启动的宿主可以消费就绪审批。用 `agent cancel TURN_ID` 请求取消某一轮。需要关闭后台进程时使用 `agent host stop`，宿主会停止领取任务并收尾运行中的工作。

```bash
agent host start --model work
agent status TURN_ID
agent resume TURN_ID --confirm --background
```

上例用于已中断的 Turn。等待对账时先核实外部结果，再用 `agent resume TURN_ID --reconcile CALL_ID=ok --background`，或将结果记为 `failed`。后台恢复使用宿主的执行配置和工作区权限。宿主由本机命令启动，跨重启的自动启动由部署环境负责。[SDK 状态查看](sdk.md#回放和实时事件) · [宿主实现](../praxis/interfaces/host.py)
