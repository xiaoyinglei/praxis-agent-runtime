# 外部渠道、通知与 CI

Praxis 支持将经过认证的 GitHub 或飞书事件路由到本机 Thread。渠道服务接收请求，后台宿主消费已写入数据库的任务。通知、CI 观测和发布各自具有明确的来源、受众和授权。

```mermaid
flowchart LR
    P["GitHub / 飞书"]
    W["本机 Webhook · 签名校验"]
    R["来源版本、讨论、账号与操作授权"]
    D[("工作区 SQLite · 事件收据和队列")]
    H["后台宿主 · Thread / Turn"]
    O["Outbox · 当前授权与结果核对"]
    P --> W --> R --> D
    D --> H
    H --> D
    D --> O --> P
```

## 连接一个 GitHub 讨论

先在目标工作区创建 Thread，例如 `agent run "准备渠道测试" --thread support`。准备一个专用 Issue，将下面 JSON 保存成 `source.json`。替换仓库、Issue 编号、账号数字 ID 和 Thread 名称。环境变量的值由宿主配置提供，JSON 只引用变量名。

```json
{
  "source": {
    "source_id": "github-personal",
    "kind": "github",
    "repository": "owner/repository",
    "webhook_secret_env": "PRAXIS_GITHUB_WEBHOOK"
  },
  "routes": [
    {
      "destination": "github:owner/repository:17",
      "thread_id": "support",
      "grants": [
        {"principal": "123456", "operations": ["input", "status", "steer"]}
      ]
    }
  ],
  "ceiling": {
    "profile": "read-only",
    "network": {"decision": "deny"}
  }
}
```

```bash
agent channels source register source.json
agent channels source list
agent host start --model work
agent channels serve --port 8766
```

以上命令在同一项目目录运行，或传入一致的 `--workspace` 和 `--db-path`。Webhook 接收地址为 `POST /events/github-personal`，服务监听 `127.0.0.1`。远端回调需要部署方提供 HTTPS 转发，宿主和接收服务分别启动。[来源与权限字段](../praxis/protocol/channels.py)

授权用户可发送普通任务文本、完整命令 `/status`，或 `/steer TURN_ID TEXT`。转向需绑定来自该讨论的当前 Turn。飞书按 chat 和根消息绑定。接收侧检查来源、主体、讨论和当前授权，原生事件身份用于重复投递去重。用 `agent channels source revoke SOURCE_ID` 撤销来源版本。

## 通知与未知结果

GitHub 出站还需要 `outbound_token_env`、与真实发信账号对应的 `outbound_principal` 和该受众的 `notify` 授权。飞书出站使用相应应用凭据。每条通知有持久状态，可以用以下命令查看。

```bash
agent channels outbox list
agent channels outbox list --state uncertain
```

实际出站结果未知时，先到目标讨论核对发信身份与远端记录，再用 `agent channels outbox confirm OPERATION_ID sent --remote-id REMOTE_ID` 记录已发送，或者以 `unsent` 记录已经独立确认的未发送结果。对账本身只记录核验结果。

## 观察 CI 与准备发布

| 操作 | 命令与记录 |
| --- | --- |
| 按提交观察 CI | `agent channels ci watch ci.json`。配置包含 `source_id`、`destination`、`principal`、完整 `head_sha`、`checks`，以及可选的 `max_polls`、`ttl_seconds`。检查用 `APP_ID:CHECK_NAME` 标识。 |
| 查看已收集结果 | `agent channels ci list`。读本机记录，可与同一提交的工作树验证、Review 和 Turn 结果分别对照。 |
| 准备远端操作 | `agent channels publication prepare publication.json` 创建精确的待批准操作。可选动作包括推送、创建 PR 和 Review 回复。 |
| 批准与查看 | `agent channels publication approve OPERATION_ID` 允许后台宿主处理对应操作，再用 `agent channels publication list` 核对结果。 |

示例来源只给了读模式的输入、查询和转向权限。需要观测或发布时，按实际受众和动作配置相应授权。发布绑定明确的提交与目标，审批前可通过 `agent delivery publication-preview --help` 查看工作区交付入口。Turn 结束、本地验证和远端检查均从各自的持久记录读取。[CI 和发布协议](../praxis/protocol/channel_delivery.py) · [渠道 CLI](../praxis/interfaces/cli/channels_cli.py)
