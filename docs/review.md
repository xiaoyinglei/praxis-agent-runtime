# Praxis 作品复验

## 75 秒现场演示

先完成 [README 安装](../README.md#安装并试跑) 的下载和虚拟环境准备，再用以下顺序展示。下载时间取决于本机缓存和网络，实际代理执行时间由 `summary.json` 记录。

| 时间 | 打开终端或证据 | 可核查的结果 |
| --- | --- | --- |
| 0–15 秒 | 执行 `venv/bin/python -I praxis_review.py offline "$review/evidence"`，查看 `before-receipt.json` | 修复前独立检查退出码为 1 |
| 15–35 秒 | 查看 `before-interruption.patch` 和 `interrupted-status.txt` | 折扣舍入改动已经落盘，杀掉 CLI 后原 Turn 被标记为 `interrupted` |
| 35–55 秒 | 查看 `resume.txt` 和 `items.json` 的状态事件 | `agent resume TURN_ID --confirm` 继续同一个 Turn |
| 55–75 秒 | 查看 `after-receipt.json` 和 `summary.json` | 同一 Turn 完成，独立检查退出码为 0 |

[脚本模型实跑记录](review-evidence/offline.json) 包含独立验证退出码、持久化事件序号和修复 diff。可用自己的输出目录复核完整工具回执。演示中的 HTTP 响应由回环夹具提供，修改、进程中断、回放和检查均通过实际运行时。

## 真实模型评测

固定三个独立的 Git 起点，每题给模型一次初始任务。恢复题在文件修改已持久化后杀掉前台 CLI，再确认恢复原 Turn。通过条件为原 Turn 完成、独立检查通过、Git 改动范围正确。初始工作区和公开验收规则都在 [评测脚本](../scripts/praxis_review.py) 内。独立验收命令由脚本在另一个 Thread 中调用真实 Seatbelt，与模型报告分开记录。

下表取自本地 MLX 的 Qwen3.5-9B-4bit，快照 `8b2b98c00a6b4d291155e4890773ca8f769aee53`，MLX LM 0.31.3，采样温度 0，关闭思考模板。每题预算 12 步、60,000 总 tokens、每次 CLI 调用 180 秒。模型用量来自已完成响应的 provider 回执，恢复题还可能有一个被杀进程内未结算的请求。

| 任务 | 用时 | 输入 / 输出 tokens | 独立检查 | 最终结果 |
| --- | ---: | ---: | --- | --- |
| 修复折扣舍入 | 67.10 秒 | 47,175 / 540 | 退出 1 | 耗尽预算，计算并返回了折扣额 |
| 跨文件修复链接格式 | 72.53 秒 | 48,177 / 503 | 退出 0 | 耗尽预算，且额外修改了测试文件 |
| 中断恢复收据修复 | 52.31 秒 | 40,285 / 268 | 退出 0 | 原 Turn 已恢复，随后耗尽预算 |

**真实模型通过 0/3。** [机器可读记录](review-evidence/qwen3.5-9b-4bit.json) 保留了三个失败样本的 diff、工具错误和终态；恢复案例还记录了同一 Turn 的状态序列。脚本模型演示单独计数。

如果本机已缓存该快照，可用现有 MLX LM 环境在 `127.0.0.1` 启动服务，再从 README 的虚拟环境运行评测。在独立目录保留每次输出，方便核对模型、预算和结果。

~~~bash
model="$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.5-9B-4bit/snapshots/8b2b98c00a6b4d291155e4890773ca8f769aee53"
HF_HUB_OFFLINE=1 mlx_lm.server --host 127.0.0.1 --port 39482 --model "$model" \
  --temp 0 --chat-template-args '{"enable_thinking":false}'
~~~

在另一个终端设置同一 `model` 路径，在 README 的临时目录 `$review` 中运行。

~~~bash
venv/bin/python -I praxis_review.py live "$PWD/live-evidence" \
  --endpoint http://127.0.0.1:39482/v1 --model "$model"
~~~
