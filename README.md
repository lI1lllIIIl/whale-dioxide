# AIMC · Minecraft 分层生存智能体（Thinking / Task / Interrupt）

面向 AIMC Model 赛道的 Minecraft 生存智能体。系统由三个按决策时间尺度解耦的模式组成，在单张 48 GiB GPU 上同卡运行：

| 模式 | 模型 | 职责 |
| --- | --- | --- |
| **Thinking**（战略规划） | `Qwen3.5-9B` + LoRA | 无环境写权限，按全局进度下发带成功条件与预算的任务契约 |
| **Task**（战术执行） | `Qwen3.5-9B` + LoRA | 在契约内用 8 个复合技能与 21 个原子工具推进子目标，由外部控制器评估并托管返回 |
| **Interrupt**（实时中断） | `Qwen3.5-0.8B` + PPO | 5 Hz 单次前向，输出 81 个专用 Action Token（如 `<攻击01>`），按装备热切换 `base` / `combat` 两套权重 |

三个模式共享同一个游戏角色，但各自维护独立的上下文，只通过显式交接载荷通信。死亡或契约失效时清空 Task 历史并交回 Thinking 重新规划。


## 训练流程

1. **Gemini 蒸馏 + SFT**：以 Gemini 为教师采集真实环境轨迹，按物品注册表、坐标和阶段一致性清洗，再对 9B 做同构 LoRA SFT（含只监督坐标 token 的坐标 SFT）。
2. **PPO**：Thinking 与 Task 交替训练；Interrupt 在多目标、多装备遭遇战上做在线 PPO，按最差装备档位的生存率选模。
3. **DPO + NLL**：针对 bot 在固定位置反复出现的同类失误构造偏好对；NLL 项用来防止灾难性遗忘。
4. **KL-SFT + WiSE-FT**：用纯 on-policy 轨迹做小比例定向修补，再做权重插值。
5. **世界存档池**：在进度节点和瓶颈节点保存存档，分支恢复后继续采样；造门等长链阶段把存档前缀轨迹与后段成功片段拼成完整流程做 SFT。

相关代码：

- `training/`：PPO、交替训练、存档池、Interrupt 训练与评估
- `scripts/build_*_dataset.py`：各版本 SFT / DPO 数据构造
- `scripts/experiments/tick_interrupt/`：0.8B 实时中断模型的训练与服务
- `docs/rl-algorithms.md`、`docs/rl-foundation.md`：算法与训练设施说明

## 运行时代码

- `harness/`：Python 三模式状态机、复合技能、任务控制器、观察与上下文裁剪、官方接口桥接
  - `hybrid_agent.py`、`hybrid_skills.py`：Task 的复合技能与原子工具
  - `task_controller.py`、`task_conditions.py`：任务契约与三值成功条件评估
  - `official_interrupt.py`：把 0.8B 的 Action Token 转成官方 `mc-agent-api` 调用
  - `section_cache.py`、`game.py`：`/get_section` 区块缓存与并行只读观察
- `src/`、`mc-agent-api/`：TypeScript 游戏工具层（Mineflayer 与官方 HTTP 接口）
- `scripts/competition/run_competition.py`：正式比赛连续运行入口

观察只来自客户端已加载区块，没有全图或种子查询。所有坐标统一使用绝对世界坐标，并绑定 `(维度, 死亡计数)`。

## 比赛配置与复现

最终参赛配置、三个服务的启动命令和环境变量见 [`docs/competition_20261205_deployment.md`](docs/competition_20261205_deployment.md)：

1. 在 GPU 0 启动 `Qwen3.5-9B` vLLM（`--gpu-memory-utilization 0.72`，挂载 `hybrid-thinking` / `hybrid-task` 两个 LoRA）。
2. 在同一张卡启动 0.8B 双权重 PPO 服务（`scripts/experiments/tick_interrupt/serve.py`）。
3. 运行 `scripts/competition/run_competition.py`。

2026-12-05 官方 8 小时正式赛实测：锁定 **11 项计分成就**（共 15 项）；0.8B 实时抢占 14 场遭遇战存活 13 场；`observe()` 中位延迟 12 ms。模型权重、API 令牌和主机地址不在仓库中。

## 测试

需要 Node.js 24+ 和 Python 3.10+。这些测试不连接真实游戏，只能验证代码逻辑，不能证明真实服务器、寻路或模型能力。

```bash
python3 scripts/workspace.py check        # 配置与 TypeScript 语法检查
python3 -m unittest tests/test_*.py       # Python 核心测试（256 项）
npm test                                  # TypeScript 测试（120 项）
```

完整类型检查需要先执行 `npm ci --ignore-scripts`，再运行 `npm run typecheck`。

## 文档索引

- 架构：[`docs/planner-actor.md`](docs/planner-actor.md)、[`docs/harness/design.md`](docs/harness/design.md)、[`docs/harness/world-coordinates.md`](docs/harness/world-coordinates.md)、[`docs/harness/trained-task.md`](docs/harness/trained-task.md)
- 战斗与交接：[`docs/combat.md`](docs/combat.md)、[`docs/ranged.md`](docs/ranged.md)、[`docs/interrupt-scenarios.md`](docs/interrupt-scenarios.md)、[`docs/inventory-handoff.md`](docs/inventory-handoff.md)
- 评测与早期实验（历史记录，设置以各文档为准）：[`docs/local-baseline.md`](docs/local-baseline.md)、[`docs/function-call-evaluation-20261101.md`](docs/function-call-evaluation-20261101.md)、[`docs/prototype-evaluation-20261101.md`](docs/prototype-evaluation-20261101.md)、[`docs/stage1/`](docs/stage1/)
- 环境与远程运行：[`docs/remote-environment.md`](docs/remote-environment.md)、[`docs/remote-experiments.md`](docs/remote-experiments.md)、[`docs/amd-environment.md`](docs/amd-environment.md)
- 其他：[`docs/research-plan.md`](docs/research-plan.md)、[`docs/validation.md`](docs/validation.md)、[`docs/sources.md`](docs/sources.md)；旧视觉键鼠方案保存在 [`legacy/visual-v1/`](legacy/visual-v1/README.md)
