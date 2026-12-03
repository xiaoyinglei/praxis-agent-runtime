# 后台执行

```bash
cd /absolute/project
agent host start --model work
agent run "修复测试失败并验证" --thread repair --background
agent host status
agent status --thread repair
agent status TURN_ID --after-seq 0
```

后台宿主持有该工作区 SQLite 的一组执行任务。提交命令返回队列回执。宿主把 Turn ID、计划、审批和工具结果写入与前台 CLI 和 Python SDK 共享的数据库。独立数据库可用 `--db-path`，启动宿主、提交和查看时都传同一路径。

```bash
agent approve TURN_ID REQUEST_SEQ allow
agent cancel TURN_ID
agent host stop
agent host start --model work
agent resume TURN_ID --confirm --background
```

`approve` 写入针对请求序号的决策，宿主消费该决策后在原 Turn 继续。`cancel` 持久化用户取消。宿主关闭、进程崩溃或模型调用失败时，中断的 Turn 保持可恢复。重启后使用原 Turn ID 确认重新派发。未知外部结果用 `agent resume TURN_ID --reconcile CALL_ID=ok|failed` 提交经过核对的结果。

[查看状态、审批和控制的 Python 示例](sdk.md)
