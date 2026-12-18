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
agent host start --model work --tool-mode auto
agent run "修复测试失败并验证" --thread repair --background
agent host status
agent status --thread repair
agent log --thread repair --after-seq 0
```

`work` 是已配置的模型别名。队列回执包含 `job_id`、`thread_id`、`turn_id` 和 `state`，新任务的 `turn_id` 可在领取前为空。宿主、提交、状态、控制和恢复都使用相同工作区和数据库。使用独立库时，给这些命令传同一绝对 `--db-path`。

工具模式在宿主启动时指定。默认 `auto` 按需发现工具，需要预先发布全部获准工具时，在 `agent host start` 上设置 `--tool-mode full`。向队列提交的 `agent run --background` 不接受单独的 `--tool-mode full`。旧 Turn 恢复时使用它的原始绑定。

拿到 Turn ID 后，可用 `agent log --markdown TURN_ID` 导出该任务的公开时间线。后台宿主的队列任务和模型用 `bash` 启动的后台命令各有自己的标识。后者用 `manage_command` 和原 `session_id` 收取结果。[长任务日志与按需回读](guide.md#长任务日志与按需回读)

入队事务记录工作区和数据库文件的设备号与 inode。领取时会在创建锁文件之前核实打开的目录，并在接纳任务时再核对身份。工作区被同名目录替换、队列从副本打开时，该副本或新目录上的旧任务会显示 `rejected`。原库里的任务可能仍在等待，重新提交前先查看原队列。

升级前应让旧宿主处理完队列再停机，CLI、宿主和桌面端一起切换。旧版尚未领取、尚无 Turn 的启动请求缺少身份记录，升级后会被拒收。确认原执行情况后重新提交即可。已有 Turn 的旧恢复请求仍按原 Turn 的绑定核对。[队列准入](../praxis/core/host_jobs.py) · [持久身份](../praxis/store/host.py)

## 审批、停止与恢复

```bash
agent status TURN_ID
agent approve TURN_ID REQUEST_SEQ allow
agent status TURN_ID --after-seq 0
```

`REQUEST_SEQ` 是审批请求记录的序号。该命令写入决策，已启动的宿主可以消费就绪审批。用 `agent cancel TURN_ID` 请求取消某一轮。需要关闭后台进程时使用 `agent host stop`，宿主会停止领取任务并收尾运行中的工作。

```bash
agent host start --model work --tool-mode auto
agent status TURN_ID
agent resume TURN_ID --confirm --background
```

上例用于已中断的 Turn。等待对账时先用 `agent status TURN_ID` 核实具体调用和可用动作。若确认保留当前文件，且状态给出了该选项，可执行 `agent resume TURN_ID --resolve ID=keep_current --background`。后台恢复使用宿主的执行配置和工作区权限。宿主由本机命令启动，跨重启的自动启动由部署环境负责。[对账与恢复](guide.md#执行查看和恢复) · [宿主实现](../praxis/interfaces/host.py)
