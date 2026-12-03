# Praxis 开发指南

## 执行入口与组件

| 路径 | 职责 |
| --- | --- |
| `praxis/interfaces/cli/` | 默认 `agent` 命令和终端入口 |
| `praxis/sdk.py` | Python 会话入口和生命周期 |
| `praxis/interfaces/host.py` | 独立进程消费后台任务 |
| `praxis/composition.py` | 组装 Session、模型、工具、权限和资源 |
| `praxis/core/session.py`、`turn.py` | Thread 执行锁、Turn 推进、恢复和结果 |
| `praxis/core/pipeline.py` | 工具准入、审批、并发和派发 |
| `praxis/core/context_window.py`、`compaction.py` | 上下文增量读取、压缩和原始证据索引 |
| `praxis/store/` | SQLite 事件持久化、状态投影和 artifact 存储 |
| `tests/praxis/` | 工具和模型契约、故障注入、真实进程与沙箱验收 |

三个产品入口通过 composition 组装同一 Session。创建 Turn 时，用户输入和执行身份在同一事务提交。工具派发前持久化调用身份，回执按声明窗口配对。暂停、恢复、预算和权限围绕同一个 Turn。运行状态和恢复操作见[后台执行](background-execution.md)。

## 本机检查

```bash
uv sync --locked
uv run ruff check praxis
uv run lint-imports
uv run pytest -q tests/praxis
uv run python scripts/check_anti_patterns.py --praxis-only
```

本机 CLI、SDK、后台宿主和 Seatbelt 通过实际启动验证。可控供应商验收在回环地址上运行，真实模型验收使用独立目录、数据库和获准模型。

```bash
bash scripts/agent_install_smoke.sh /absolute/new-evidence-dir --base-only
uv run python scripts/build_native_bundle.py \
  --out-dir /absolute/native-candidate --expected-platform darwin-arm64
```

安装检查从 wheel 和 sdist 分别创建新环境。独立包的 `BUILD.json` 记录基础提交、构建时工作树状态和 wheel 摘要。解包到仓库外的位置后，通过候选的 `bin/agent` 启动验证。
