# PPO / GRPO 算法后端

当前后端提供 GRPO 与工具决策级 PPO。2026-11-02 修正了 PPO 的价值与 GAE 粒度；相关上下文与动作成本更改见 [核心修复](core-context-reward-ppo.md)。本次修复不恢复已暂停的模型／游戏实验。三模式 harness 尚未接入完整 RL 模式循环，原子采样器与 harness 共用上下文事实管理。

## 文件与配置

- `training/algorithms.py`：统一的 `update_group`、GRPO 优势与 PPO 目标、分 minibatch 更新及统计。
- `training/objective.py`：completion 概率／价值对齐、GAE、clipped actor/value loss。
- `training/policy.py`：原有 QLoRA actor，可选共享隐藏状态上的 float32 线性价值头。
- `training/checkpoint.py`：保存／恢复适配器、价值头、优化器、RNG 和下一组编号。
- `training/trainer.py` / `cli.py`：保持原有场景采样调用，选择算法、记录更新、导出检查点。
- `configs/rl/train-actor-ppo-qwen35.json` / `train-actor-grpo-qwen35.json`：各自独立的 v2 示例，不覆盖原配置。

v1 配置继续按历史 GRPO 设置解析：组内归一化、整组一次更新。v2 显式填写 `algorithm`，允许每个新分组 1–8 个优化 epoch，`minibatch_episodes` 控制每次 optimizer.step 使用多少条完整轨迹。每个 minibatch 内轨迹等权。GRPO 在轨迹内平均生成 token；PPO 在轨迹内平均工具决策，再对各决策的生成 token 取均值。

PPO 也支持按决策分 minibatch：用 `minibatch_decisions` 和 `microbatch_decisions` 替换 `minibatch_episodes`。9B alternating 配置采用 16 和 2：先在每条完整轨迹内计算 GAE，再在每个 epoch 将全部决策打乱，每 16 条决策更新一次；每次模型前向／反向最多并行 2 条，累积到整个 minibatch 后统一裁剪梯度、执行 optimizer.step。最后不足 16 条的批次按实际决策数归一化，不丢弃。219 条决策对应每个 epoch 14 次更新。

在这一模式中，不同 Task 的决策等权；每条 completion 内仍对 token 求均值。长 completion 的分块共享该决策的权重，critic 只在首块计算一次。旧概率、旧价值和 GAE 目标在所有 epoch 间固定；更新统计记录每批的原始 episode／decision 索引。`microbatch_decisions` 只控制一次前向的行数（长 completion 按输出块占一行），不改变 minibatch 划分或梯度权重。批处理使用左 padding、独立 attention mask／position IDs，padding 不参与 actor 或 critic 损失。旧 `minibatch_episodes` 配置继续保留原轨迹权重与更新顺序。

16／2 是配置起点；随机小模型的数值及梯度测试不能证明真实 9B 长上下文在 microbatch=2 时的显存和吞吐。切换 minibatch 配置需要记录为新实验，不能直接恢复配置不同的旧 checkpoint。

两个新示例均选择 `inventory-sort`、`replace-worn-tool`，2 组 × 每组 4 条轨迹，2 个 epoch，每个 minibatch 2 条轨迹，运行上限 7200 秒。它们是联调配置，不是已批准的正式实验预算。不要把旧的 1 组导航烟测配置当作这两个任务的训练入口。

## 统一概率与损失边界

模型固定 revision、NF4/BF16、LoRA rank 和采样设置继续来自公共 policy profile，提示词、工具、上下文版本由公共接口摘要固定。两种算法都保存采样时的精确 prompt/completion token、旧策略概率及 policy_version；组内完成全部采样后才开始更新。prompt、system 和 tool 返回均没有训练标签。

每次成功的 optimizer.step 将 policy_version 加一。多个 epoch 使用同一批冻结的旧概率，不重新采样、不重算“旧概率”。下一批轨迹必须来自更新后的策略版本，旧轨迹不能重新送入一次新的 update_group。

训练只允许 LoRA 和（PPO 时的）价值头更新；基座、视觉塔和游戏工具不训练。模型里的 dropout 禁用。actor 和价值头共享最后一层隐藏状态，不额外加载一个 4B critic 模型。

## GRPO

每个分组按整条 episode 的实际累计 reward 计算组内标准化优势，同一优势应用到该 episode 的所有 completion token。clipped surrogate 和可选参考 KL 沿用原实现。组内 reward 没有差异时记录 `zero_group_variance`，不调用 optimizer.step。

这保留现有奖励语义：全部任务失败时，惩罚差异仍可产生非零优势。算法层不把该情况伪装成任务进步，也不偷偷改变奖励。正式实验应结合任务完成、合理交接、失败原因和零方差组比例审查训练信号。

## PPO 的工具决策与价值对齐

生存 Thinking 使用 `thinking_reward_source=minecraft_advancements` 时，每个世界在相邻两次 Thinking 边界间首次完成的每项原版游戏进度计 +1。最后一次决策使用保留轨迹的终止边界。初始已有进度、重复完成和 `minecraft:recipes/*` 配方解锁均计 0。程序从进度分中扣除原有预算、无效决策和死亡成本，GAE 使用所得的逐决策净奖励。

一次完整模型回复及其执行反馈构成一个决策步，包括被拒绝的调用或主动结束：

1. 价值头只读取 prompt 最后一个位置的隐藏状态，在生成任何调用 token 之前预测一个标量 V(s)。采样记录为 `old_value`。
2. 环境给出的该次 transition reward 直接作为该决策步奖励，不再放到回复末尾 token。
3. 按实际工具决策顺序，用冻结的采样价值计算 GAE 和 return。gamma、lambda 的单位是一次决策，不是生成 token 或游戏秒数；默认 gamma=1、lambda=0.95。
4. 同一决策优势用于该回复的全部生成 token。actor 仍使用逐 token 概率比的 clipped surrogate，先对回复 token 求均值，再对决策求均值，不使用完整字符串概率乘积的裁剪。
5. critic 每次决策只拟合一个 return，使用相对冻结 `old_value` 的 clipped value loss，不重复按回复长度计算价值损失。

回复更长不会额外增加 GAE 时间步，也不会增大该决策在 actor/critic 损失中的权重。观察、提示词和工具反馈没有预测标签，但它们作为输入可以影响可训练 LoRA 的梯度。

价值头使用输出 embedding 的可移除 forward pre-hook，只计算末尾 prompt 位置，不请求所有层隐藏状态。正常及异常路径都会移除 hook。优势／return 和旧概率、旧价值在同一组全部 epoch 中固定。没有额外 entropy bonus 或自适应 KL 控制器；KL 默认仍为 0。

旧 `old_values` token 数组不能送入新 PPO 更新；新记录要求有限标量 `old_value`。检查点写入 `credit_assignment=tool-decision-ppo-v2`，旧 token 级 PPO 检查点在恢复前拒绝，不能静默混用 critic 语义。

## 终局与截断

现有环境的 `wall_budget`、`step_budget` 是任务定义中的失败结局，尽管 API 标记 truncated，学习上仍是终局，bootstrap=0。完成、死亡、主动结束和终止式交接同样结束 return。

采样器会显式记录 `terminal_for_learning` 和 `bootstrap_value`。未来如果引入仅用于采样分片的外部截断，必须标记非终局，并提供真实下一个策略状态的有限 bootstrap value；PPO 拒绝没有该值的截断轨迹，不默认为零。当前采样器只收完整 episode，不自动实现这种分片。

外部服务器／传输失败仍使分组无效，不伪造成策略失败奖励。

## 检查点与恢复

每个成功完成的训练分组均保存边界检查点，包括零方差的 GRPO 组。文件有：

- `adapter/`：actor 适配器和 tokenizer 文件；PPO 额外有 `value_head.pt`。
- `optimizer.pt`：actor／critic 优化器状态。
- `rng.pt`：Python、Torch CPU、CUDA（如有）、NumPy（如有）RNG 状态。
- `checkpoint.json`：schema v2、配置、policy_version、next_group、策略接口摘要、任务目录摘要及上述文件的 SHA-256。

`checkpoint.json` 最后写入；缺少它的目录不能恢复。恢复只允许改变总组数和本次运行时间上限，拒绝算法、优化器、策略、任务选择、接口或任务目录变化。恢复时必须使用新输出目录；max_groups 是绝对总组数，从 next_group 继续，不是额外新增的组数。

```bash
source scripts/env.sh
python3 -m training.cli validate --config configs/rl/train-actor-ppo-qwen35.json

# 以下是未来明确启动训练时的示例，本次没有执行。
"$AIMC_PYTHON" -m training.cli train \
  --config configs/rl/train-actor-ppo-qwen35.json --output runs/ppo-smoke

# 用增大 max_groups 的同策略／同任务／同算法配置恢复到新目录。
"$AIMC_PYTHON" -m training.cli train --config CONFIG_WITH_LARGER_GROUP_BUDGET \
  --resume runs/ppo-smoke/group-0000 --output runs/ppo-resumed
```

PPO 训练后 actor 仍通过 collect 的 `--adapter GROUP/adapter` 评估，不要求评估时加载价值头。新检查点的 actor 权重校验和会被核对；旧的 actor-only 评估路径继续兼容。

分组内失败不自动重试、不从半组恢复。若已完成部分 minibatch 更新后出错，会记录实际 applied_optimizer_steps 和当前 policy_version；若 optimizer.step 本身异常，另记 update_state_uncertain。进程终止后只能显式恢复最近一个完整边界。梯度／更新验收与完整组结果分开，不把半组算成有效实验数据。

## 统计与比较

每个 minibatch 记录 actor loss、value loss、gradient norm、相对旧策略的 sampled approximate KL、参考 KL（启用时）和越过 clipping 范围的比例。PPO 另记录采样时价值预测的 explained variance。组结果保留 reward、任务完成数、交接和被接受交接数、实际更新次数及策略版本。

比较 PPO／GRPO 应固定基座、prompt、工具、场景实例分布、采样与评估预算；同时报告环境交互次数、生成 token 和运行时间。两算法的优势估计及额外 critic 成本不同，不以相同 optimizer.step 次数冒充相同采样成本。

## 与任务生成器工作区的合并契约

本次不改 `scripts/actor_scenarios.py`、`scripts/actor_control.py`、`configs/rl/tasks-actor.json`、`training/environment.py` 或 `src/rl/` 的任务及奖励代码。

训练器继续依赖：

- `reset(task_id, split)` 返回 task.goal、observation、tools、episode_id、fixture_id、fixture_sha256，场景可附 scenario_sha256。
- `step/reject/finish` 返回 observation、reward、terminated、truncated、reason、tool_result；交接评分字段继续分开保留。
- 同一分组采样使用同一个任务实例／初始物理状态；只有模型采样 seed 改变。当前 validate_group 会拒绝混合实例。生成器增加 scene seed 后，应在组开始时选一次实例，在组内重复该实例，不要每次 reset 无条件换题。
- 工具／prompt 的公共编码不变，PPO 值预测不向模型输入注入私有评分条件。

合并后若改变任务目录或接口，应开新实验和新基线，不能继续从旧目录摘要不匹配的检查点恢复。

## 验证范围

`tests/test_rl_algorithms.py` 覆盖手算 GAE／bootstrap、奖励对齐、PPO 真实 CPU actor／critic 更新、冻结参数不变、价值 clipping、GRPO 零方差、固定旧概率、多 minibatch、越界与离策略拒绝、部分更新错误、检查点／优化器／RNG 恢复和损坏检查。

另有极小随机 Qwen3 + 真实 PEFT 的 CPU 集成测试，验证生产评分 hook、反向传播及生产适配器恢复路径；该测试不加载官方模型权重，tokenizer 保存用明确的测试占位标记，不能替代真实推理验收。

CPU 测试显式禁用 CUDA。本次没有验证 Qwen3.5 NF4 的真实 GPU 反向、训练峰值显存、训练后的实际任务收益，也没有启动 Minecraft。正式实验前仍须做一次获得明确预算授权的真实小分组更新验收。
