# Interrupt 随机场景与并发采样

`training/interrupt_scenarios.py` 提供版本为 `interrupt-scenes-v2` 的生成器，
参数保存在 `configs/interrupt/scenarios-v2.json`。旧 12 局初评的源码快照和
结果仍独立保留；新场景采用内容摘要生成唯一 ID。

## 场景与信息边界

- 怪物：zombie、husk、skeleton、stray、spider、cave_spider、creeper、pillager、vindicator、witch。
- 地形：开阔地、障碍柱、树林、走廊、废墟、水边。这些是人工构造的战术场地，不是六种自然世界生物群系。
- 可混合怪物种类。数量支持固定值、均匀分布、加权离散分布；当前支持每场 1～16 只，默认 1～8 只。
- 出生距离、装备、弓箭数量、生命值、饥饿值可配置；允许弓无箭等不利条件。
- 强制任务可以只要求击杀部分种类、部分数量，不要求覆盖实际总数。

模型入口只允许 `overall_goal`、`required_kills` 和 `requirement` 三个字段。
实际刷怪数量、种类编组、位置、环境名、场景 ID、生成 seed 和私有核验结果均不
主动放进模型 prompt。模型从现有观测 API 的实体列表和工具结果获取信息。
该观测 API 目前按半径查询实体，并不提供视觉遮挡过滤；任务配额属于任务条件，
不能解读成实际怪物总数。

## 数量配置

均匀采样：`{"mode":"uniform","min":1,"max":8}`。
固定数量：`{"mode":"fixed","value":6}`。
加权采样：`{"mode":"weighted","weights":{"1":4,"4":2,"8":1,"16":1}}`。
以上对象替换配置中的 `mob_count`。每个场景保存精确 `spawn_counts` 和逐个实体的
出生坐标，并在真实服务器上核验，不能只把期望数量当成实际数量。

生成器检查出生占用、连通区域和可通行撤退区域；这不证明所有武器/任务组合
都存在必胜解，也不证明模型能够执行逃跑。训练/评估使用独立命名空间和抽样
随机流；这不等于预留了未见物种或未见地形的泛化测试。

## 初始化与奖励

每个 worker 使用自己新建的世界。每局先确认玩家离线，再重置其独立玩家 NBT：
背包、生命、食物、饱和度、经验、选中栏位、位置、朝向、效果及受伤状态。
连接后核验实际初态；不匹配时使该场景失败，不给训练器伪造奖励。

清场期间关闭怪物掉落，并清除旧物品/经验球，避免清场产生新掉落污染下一局。
准备期间暂停自然回血。怪物以临时 NoAI/Invulnerable 状态生成并核验种类、数量、
位置，激活前恢复正常掉落和自然回血，再统一解除这些临时标志。

沿用已确认的死亡、掉血、击杀与退出后 30 秒奖励。混合物种的击杀配额按种类
分别核对，不允许用其他怪物击杀数抵扣。伤害来源未知、连接丢失或观察不完整时
不认证成功逃离；中毒等延迟伤害的因果来源仍需保守处理。完整采样入口保留
逐局请求、原始生成、工具结果、私有设置核验和奖励分项。

## 批量与并发入口

在实验主机先执行 `source scripts/env.sh`：

```bash
"$AIMC_PYTHON" -m scripts.experiments.interrupt_collect prepare \
  --settings configs/interrupt/scenarios-v2.json \
  --output runs/interrupt-plan-NEW --seed 20261110 --count 10000 --split train

# 仅真实场景/初态验证，不加载模型。
"$AIMC_PYTHON" -m scripts.experiments.interrupt_collect run \
  --plan runs/interrupt-plan-NEW --output runs/interrupt-fixtures-NEW \
  --workers 2 --max-seconds 600 --fixture-check

# 冻结 0.8B 并发采样；须另行确定并授权实际运行预算。
"$AIMC_PYTHON" -m scripts.experiments.interrupt_collect run \
  --plan runs/interrupt-plan-NEW --output runs/interrupt-rollouts-NEW \
  --workers 2 --max-seconds 600 --episode-seconds 180 --max-turns 32
```

必须使用新的输出目录。一次计划最多生成 100,000 个场景；运行受显式时间预算
约束，剩余预算不足时停止，并保留 incomplete 状态，不自动增加预算或重试场景。

当前支持 1～4 个独立进程 worker。每个 worker 都有独立的世界、Minecraft
端口、模型端口、玩家、随机状态与日志；端口同时检查文件锁和实际监听冲突。
默认 Minecraft 端口从 25620 开始，模型端口从 18120 开始，可显式修改。
每个 worker 单独加载一份冻结 0.8B 权重，避免共享可变 seed 控制接口；显存随
worker 数量增长。当前不是共享权重的批量推理服务，需以实测判断吞吐收益。

本入口负责场景生成与冻结策略采样，不执行 9B、不更新权重，也没有接入 PPO
优化器。要用于正式 PPO，还需要对接对应策略版本、token/logprob 和价值头的
采集与更新契约，不能直接把普通 Chat Completions 记录当成完整 PPO 训练数据。

## 当前验收记录（2026-11-10）

本地 10,000 个场景配置生成约 0.476 秒，10,000 个 ID 全部唯一；这只是
配置生成速度，不代表游戏轨迹吞吐。12 项 Python 场景/评分测试、NBT 真实
序列化往返测试、完整 Node 测试集及 TypeScript 类型检查通过。

两个真实 Minecraft worker 的 24/24 场景初态验收通过，覆盖全部 10 种怪物
和 6 类环境，实际生成数量/位置与配置一致，玩家生命、食物、饱和度、经验、
背包等核验通过，两个服务端正常保存退出。两实例运行重叠约 92.876 秒。
本轮不加载模型、不训练；并发模型推理须以另行运行的验收结果为准。

首次验收发现清场时怪物掉落的新物品污染下一局背包，校验拒绝了这些初态。
失败记录保存在 `runs/interrupt-scenes-v2-fixtures-20261110-v1/`，修复后完整
24 场景记录保存在同名前缀的 `v2/`。汇总为
`.runtime/interrupt-scenes-v2-20261110/fixture-summary.json`。

## Interrupt GRPO pilot

`training.interrupt_grpo` connects the scene generator and the existing real
GRPO objective. It trains only the pinned Qwen3.5-0.8B text LoRA in BF16; the
base model and vision tower stay frozen, there is no value head, and no 9B
controller executes. Collection uses temperature 1, top-p 1, top-k 0 so saved
behavior likelihoods and the optimized distribution agree.

```bash
source scripts/env.sh
"$AIMC_PYTHON" -m training.interrupt_grpo run \
  --config configs/interrupt/grpo-08b.json \
  --output runs/<fresh-name> --max-groups 8 --max-seconds 3600
```

The approved pilot budget is eight groups or one hour, whichever comes first.
Each group samples four trajectories from one identical private scene with
independent sampling seeds, in two isolated real Minecraft workers. Each
trajectory permits 16 decisions and 120 seconds, followed by the existing
30-second passive check if the model exits interrupt. Every group gets a new
random scene. Scene metadata stays in private evaluator artifacts; the model
receives its mission quota and its own observations/tools only.

The coordinator writes an immutable adapter checkpoint before collection;
workers load and verify that snapshot. It validates live initial states, full
scene identity, group completeness, sampling policy version and behavior
logprobs before optimization. Infrastructure failures stop the run and discard
the incomplete group. Equal-reward groups have zero GRPO advantage and skip the
optimizer; their loss is missing rather than fabricated as zero. Automatic
resume/retry is deliberately absent from this pilot entrypoint.

Outputs in the run directory:

- `manifest.json`, `interface.json`, `workspace-source.zip`: configuration,
  deadline, model/source provenance and reward/tool contract.
- `metrics.jsonl`, `metrics.csv`: per-group actual actor loss, reward distribution,
  success, deaths, damage, kills, policy versions, KL, clipping and gradient norm.
- `reward.svg`, `loss.svg`, `curves.html`: curves updated after every complete
  group, with missing optimizer losses left as gaps; HTML refreshes every 30 s.
- `loss-steps.svg`, `optimizer-steps.csv`: every actual optimizer update,
  retaining positive and negative losses instead of averaging each pair.
  The dashboard uses this view for loss.
- `reward-progress.svg`, `reward-progress.csv`: group rewards aligned to the
  policy version that generated them (0, 2, ..., 14 in the eight-group pilot).
  The final policy at step 16 has no measured reward until separately evaluated.
  Historical timestamps exist only at group boundaries; no per-step timings
  are inferred.
- `group-*/worker-*/member-*`: raw model requests, prompt/completion IDs, old and
  reference logprobs, tool actions, game damage events, authoritative kill
  counters, reset evidence and scored episodes.
- `group-*/update.json`, `behavior-check.json`: individual optimizer steps and
  pre-update collector/coordinator likelihood agreement.
- `checkpoint-initial`, `checkpoint-*`: adapter, optimizer and RNG state, with
  checksums. Checkpoints represent complete group boundaries.

These are training curves across changing random scenes. They do not establish
improvement or a held-out win rate; that requires a separate fixed evaluation.

### Controller death-race correction

`interrupt-control-v2-death-guard` re-reads game events after each model generation
and after stopping an accepted exit request. A death observed before dispatch
ends the rollout without executing the late reply or starting a post-exit
window in a respawned life. The generated tokens remain recorded as policy
evidence, with `execution_skipped` explaining why no action followed. The
controller version and source hash are part of the experiment interface.
Reward weights and the passive 30-second check after a valid live exit are
unchanged. Comparisons with the first pilot therefore include both the tool
interface correction and this controller correction.

### Action dispatch before likelihood scoring

`interrupt-sampling-v3-group-scoring-barrier` returns a parsed model response
without re-running the behavior/reference likelihood passes during play. Each
worker first collects every assigned episode, including passive exit checks and
GameClient cleanup, and saves pending prompt/completion IDs. A group barrier
checks every collector's scene, policy version and interface identity before
any worker scores those tokens with its unchanged policy. A failed peer or an
expired deadline aborts the group and preserves pending samples.
Pending samples are marked explicitly and cannot enter training; scoring errors
or budget exhaustion stop collection and preserve partial evidence.

Samples record `generation_seconds`, action-ready `inference_seconds`, and the
separate post-episode `scoring_seconds`. Older records only contain the combined
inference duration; their generation/scoring breakdown cannot be reconstructed.
The previous v2 path only waited for the acting worker's own episode; its scoring
could overlap another worker's gameplay. A fixed-prompt GPU replay on 2026-11-11
found 1.60x and 1.62x generation latency under sustained policy/reference scoring,
with identical completion tokens in each seed pair. This is a contention stress
measurement, not the average slowdown of a training run. The v3 group barrier
prevents that overlap; simultaneous generation by collectors can still contend.
Reward weights, prompts, sampling
distribution and the existing 256-token output limit are unchanged. There is no
new length/time penalty or hard restriction on explanatory text.

## PPO/GAE and first-life reward boundary

The current controller is `interrupt-control-v3-first-life` and the reward
contract is `interrupt-reward-v2-first-life`. Death ends play and also ends an
in-progress passive exit check. Raw events remain intact, but scoring excludes
respawn damage/deaths and events after the finite scoring horizon. Vanilla
server tick functions latch authoritative kill statistics on the first death
tick, so delayed model replies cannot collect kills from a subsequent life.
`score_case` retains its legacy default for reproducing archived runs; new
collection explicitly requests the first-life rule. Old result files are not
rewritten and must not be treated as matched baselines for this new contract.

Both GRPO and PPO save the same observed decision reward ledger: cumulative
damage and server-confirmed kill deltas at the next decision boundary, with
quota penalties and the passive exit outcome assigned to the final decision.
Initial damage before the first request belongs to the first decision. Event
cursors, boundary times and counter snapshots are private training evidence;
they never add hidden population information to the prompt. Every decision's
reward sums exactly to the episode return. The model sees its remaining time
and decision budget, alongside its own observation.

`configs/interrupt/ppo-08b.json` selects the existing decision-level PPO/GAE
implementation. It shares the actor, seeds, scene settings, four-episode group,
two workers, optimizer and reward weights with the GRPO profile. The existing
PPO defaults are gamma 1, lambda .95, value coefficient .5, value clip .2 and
no advantage normalization. The 120-second/16-decision task is explicitly a
finite horizon: death, exit completion and either task budget end have zero
bootstrap. Infrastructure deadlines abort incomplete groups rather than
fabricating a terminal training sample. Gamma 1 introduces no preference for
decision count or wall time; response delay remains penalized through observed
game outcomes, without adding a token/time cost.

The actor's text LoRA and a small float32 value head share the frozen base
backbone. Actor and critic losses can update LoRA; the critic loss also updates
the value head. Collector heads are frozen and loaded from the same complete
checkpoint as the actor, including checksum/credit-version validation. Values
are taken at the final prompt hidden state, before any completion token, during
post-collection scoring. The coordinator rechecks every saved logprob and value
against its unchanged snapshot before optimizing. This does not add a critic
forward pass to the action dispatch path and never loads a 9B model.

Use `--config configs/interrupt/ppo-08b.json` with the existing bounded `run`
command to select PPO. The dashboard additionally exports per-update value
loss (`value-loss-steps.svg`, `optimizer-steps.csv`) and group-level old-value
explained variance. Actor loss, critic loss and reward remain separate metrics.

The bounded `evaluate` command runs fixed scenes from the `eval` split using
the same seed/index and sampling seeds for each actor. Omit `--checkpoint` for
fresh base weights, or pass a complete GRPO/PPO checkpoint directory. Only the
actor is loaded, all weights are frozen, and no optimizer is created:

```bash
"$AIMC_PYTHON" -m training.interrupt_grpo evaluate \
  --config configs/interrupt/grpo-08b.json \
  --checkpoint runs/<approved-run>/checkpoint-0008 \
  --output runs/<fresh-evaluation> --max-scenes 8 --max-seconds 3600
```

Training and evaluation runs still require an explicitly approved GPU budget.
Implementation/CPU fixtures do not establish PPO improvement or a game win rate.
