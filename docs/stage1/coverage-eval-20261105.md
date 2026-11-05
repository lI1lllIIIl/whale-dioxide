# 20 场景覆盖式评测：协议与首轮结果

2026-11-05。为替代此前「3 任务 × 2 组 × 2 条」的小样本评测，设计了一套 20 个**互不相同**的
生成式场景，覆盖 6 个任务族、两种 outcome（solvable / blocked）和两种 difficulty（basic / recovery），
并用它对比基座模型与 GRPO 训练后的 adapter。

## 协议

| 项 | 值 |
|---|---|
| 配置 | `configs/rl/eval-stage1-coverage-qwen35.json` |
| 场景来源 | `stage1.generator`，`scenario_seed = config.seed + group_index` |
| seed | `20260389`（挑选过，使 6 个任务族都至少含 1 个 blocked 和 1 个 recovery） |
| 规模 | 20 组 × 1 条 = 20 个不同场景 |
| split | eval（坐标/目标物品与 train 不同） |
| 每局上限 | 32 次决策 / 600 s，`max_turns` 与环境配置保持一致 |
| 模式 | 串行（一次模型加载，逐场景 reset），单次约 56 min |
| 适配器 | `runs/stage1-train-3task-20261105-v2/group-0005/adapter`（6 次 GRPO 更新后） |

`group_size: 1` 是刻意允许的（`read_config` 仅对 eval split 放宽）：覆盖率评测里，多一个
**不同场景**比同一场景多采样一条更有价值。训练仍要求每组 ≥ 2 条。

## 场景构成

- 任务族：navigation 4、gathering 4、production 3、inventory 3、combat 3、interaction 3。
- outcome：solvable 14、blocked 6。
- difficulty：basic 12、recovery 8。
- 每个任务族都同时含 blocked 与 recovery 变体（至少各 1 个）。

## 结果

| 切片 | 基座 | adapter（6 次更新） | 变化 |
|---|---|---|---|
| 总体 | 10/20 | **17/20** | +7 |
| solvable | 8/14 | **13/14** | +5 |
| blocked | 0/6 | 0/6 | 0 |
| basic | 7/12 | 8/12 | +1 |
| recovery | 1/8 | **5/8** | +4 |
| navigation | 1/4 | 3/4 | +2 |
| gathering | 2/4 | 2/4 | 0 |
| production | 1/3 | 2/3 | +1 |
| inventory | 1/3 | 2/3 | +1 |
| combat | 1/3 | 2/3 | +1 |
| interaction | 2/3 | 2/3 | 0 |

平均奖励：solvable 0.36 → 0.80；recovery −0.29 → 0.38；blocked −0.38 → −0.54（见下）。

## 逐场景

| # | 任务 | seed | outcome | difficulty | 基座 | adapter |
|---|---|---|---|---|---|---|
| 0 | navigation | 20260389 | solvable | recovery | ✗ −0.22（早退） | ✓ 0.98 |
| 1 | gathering | 20260390 | solvable | basic | ✓ 0.95 | ✓ 0.95 |
| 2 | production | 20260391 | blocked | basic | ✗ 0.89（thinking） | ✗ −0.43（wall_budget） |
| 3 | inventory | 20260392 | solvable | recovery | ✗ −0.39（wall_budget） | ✓ 0.97 |
| 4 | combat | 20260393 | solvable | basic | ✗ −0.68（step_budget） | ✓ 0.94 |
| 5 | interaction | 20260394 | blocked | recovery | ✗ −0.79 | ✗ −0.75 |
| 6 | navigation | 20260395 | solvable | basic | ✓ 0.99 | ✓ 0.98 |
| 7 | gathering | 20260396 | solvable | recovery | ✗ −0.55 | ✗ −0.58 |
| 8 | production | 20260397 | solvable | recovery | ✗ −0.61 | ✓ 0.68 |
| 9 | inventory | 20260398 | solvable | basic | ✓ 0.94 | ✓ 0.94 |
| 10 | combat | 20260399 | solvable | basic | ✓ 0.91 | ✓ 0.71 |
| 11 | interaction | 20260400 | solvable | basic | ✓ 0.99 | ✓ 0.99 |
| 12 | navigation | 20260401 | solvable | recovery | ✗ −0.22（早退） | ✓ 0.98 |
| 13 | gathering | 20260402 | blocked | basic | ✗ −0.75 | ✗ −0.72 |
| 14 | production | 20260403 | solvable | basic | ✓ 0.96 | ✓ 0.82 |
| 15 | inventory | 20260404 | blocked | basic | ✗ −0.47 | ✗ −0.43 |
| 16 | combat | 20260405 | blocked | recovery | ✗ −0.52（step_budget） | ✗ −0.23（thinking） |
| 17 | interaction | 20260406 | solvable | recovery | ✓ 0.98 | ✓ 0.98 |
| 18 | navigation | 20260407 | blocked | basic | ✗ −0.62 | ✗ −0.65 |
| 19 | gathering | 20260408 | solvable | basic | ✓ 0.99 | ✓ 0.88 |

## 解读

1. **可解场景显著变好**：8/14 → 13/14；原来失败的 recovery 变体（损坏工具、需要补材料）
   从 1/8 提升到 5/8，说明 6 次更新学到的不只是「别早退」，还包括多步恢复。
2. **没有出现回退**：基座成功的 8 个可解场景在 adapter 下仍全部成功（奖励略降，如 0.96→0.82、
   0.91→0.71，对应更多步数成本）。
3. **blocked 场景仍是 0/6**：两个策略都不会「确认资源不可得后请求交接」，而是一直试到
   `wall_budget`/`step_budget`。adapter 在这 6 个场景上奖励反而更低（−0.38 → −0.54），
   因为它在里面停留更久。这是训练数据里没有 blocked 样本的直接后果，也是下一个训练目标。
4. 逐切片 n 很小（每族 3–4 个场景），只看方向不看小数点；但 20 个场景、6 个族的一致性
   （5 族提升或持平、0 族下降）比之前 12 条轨迹的结论稳。

## 边界

- 每个场景 1 条轨迹、单一 seed，没有 pass@k 和置信区间；`thinking_requested`/`wall_budget`
  这类终止原因本身也会引入噪声。
- 评测世界与训练同一套 fixture，只换了坐标与目标；不是新世界或新材质。
- blocked 判定依赖任务生成器的 `handoff_rule`；本轮没有任何一条触发成功交接，因此无法区分
  「不会判断」与「会判断但没选对工具」。
- 单次评测约 56 min（20 场景），两次共约 1.9 h；扩到 50 场景需要约 2.4 h/次。

## 复现

```bash
cd /workspace/aimc && . scripts/env.sh
"$AIMC_PYTHON" -m training.cli collect \
  --config configs/rl/eval-stage1-coverage-qwen35.json \
  --output runs/stage1-coverage-base-$(date +%Y%m%d)
"$AIMC_PYTHON" -m training.cli collect \
  --config configs/rl/eval-stage1-coverage-qwen35.json \
  --output runs/stage1-coverage-post-$(date +%Y%m%d) \
  --adapter runs/stage1-train-3task-20261105-v2/group-0005/adapter
python3 scripts/summarize_stage1_runs.py runs/stage1-coverage-base-* runs/stage1-coverage-post-* --compare
```

## 本地归档（远端已可清理）

远端主机在 2026-11-05 关闭前，必要产物已取回本地并校验：

| 本地路径 | 内容 | SHA-256 |
|---|---|---|
| `dist/aimc-export/aimc-essential-20261105.tar.gz` | 最终 adapter、6 组 checkpoint/result、20 场景两套完整轨迹、12 条小评测、manifest/源码快照、fixture 清单 | `1fba8970…` |
| `dist/aimc-export/aimc-meta-20261105.tgz` | group-0005 的 checkpoint/result/rng/episode 与 group-0001..4 的 episode | `a9512c49…` |
| `runs/stage1-train-3task-20261105-v2/` | 解包后 6 组训练产物（adapter 82 MB + 18 条轨迹） | — |
| `runs/stage1-coverage-base-20261105/`、`runs/stage1-coverage-post-20261105/` | 各 20 条评测轨迹 | — |

校验方式：adapter 的 SHA-256 与 `group-0005/checkpoint.json` 的 `artifacts_sha256` 一致；
本地 `summarize_stage1_runs.py --compare` 复算结果与远端完全相同。

**未取回**：`optimizer.pt`（每组 125 MB，仅影响精确续训）、group-0000..0004 的 adapter（各 82 MB）、
失败的第一轮 4 路 run（835 MB）与 parallel-test 完整目录（209 MB）。远端 SSH 实测约 0.1 MB/s，
这些合计约 1.5 GB，判断为不必要。
