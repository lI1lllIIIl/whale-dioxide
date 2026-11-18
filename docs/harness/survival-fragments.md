# 持续世界中的 PPO 片段与逻辑任务

Thinking/Task 可用的可选运行时知识与阶段提示、选择协议、开关、完整 advancement 进度及验证边界见 [运行时提示库](runtime-hints.md)。它与本文原有 Task→Thinking 精简交接共用 `TaskLifecycle`。

`python -m training.survival validate --config ...` 只检查配置和已保存身份，不加载模型或连接游戏。`train` 是显式实验入口；本次实现和离线验证不授权启动它。原有 Interrupt 实验继续保持暂停。

## 死亡、重连和掉落恢复

Agent HTTP 保持自动重生；短时间内多次死亡只记录 `death_loop`，不再断连或强制等待。`last_death` 包含死亡维度、位置、时间；死亡事件仍能读到物品时才附带数量。现代服务端可能在死亡包前清空客户端背包，因此缺少数量表示未知，不能当成没有掉落物。重生等待结束后才能形成下一次决策观察，旧生命绑定的动作仍会被拒绝。

Python 客户端在已经连接过的 Minecraft 会话返回 `not_connected` 时尝试重连，不重置奖励/事件游标。只读操作可以重新读取；正在执行的动作以 `connection_lost` 返回，明确 `action_replayed=false`，避免重复合成或挖掘。HTTP 服务本身退出等基础设施故障仍会报错。取消只读观察或进度轮询会保留服务，允许截止后的最终状态读取。

`recover_drops` 是模型可调用的有界动作，默认最多 60 秒，最多尝试 16 个已观察到的掉落实体。使用死亡地点的 xz 导航，再追踪实体，只有背包增量才能确认拾取；丢失总数未知时仍逐个拾取已观察掉落物，`missing`、`complete` 保持 null；没有观察到掉落物或跨维度时不会虚构恢复。遇到受伤/死亡立即交回控制。恢复提示建议尝试一次，遇到危险或无法到达时放弃取回并重建能力；控制器不自动替模型完成这个子任务。现有生存奖励仍按实际 advancement/拾取事件核算，不重奖死亡前已有的里程碑。

## 三个独立边界

- **逻辑 Task**：Thinking 分配时由控制器创建唯一 `task_id`，保存原契约、累计决策数、时间预算、实际观察到的进度及近期工具结果。Task 主动交回或实际预算到期才结束；模型报告 success 不等于程序已验收成功。
- **训练片段**：`fragment_decisions` 按正在训练的角色实际采样的决策计数。一个长工具调用只占一次决策。切分不会调用 `switch_mode`，不会重新分配任务或重置世界。
- **世界运行**：`episode_seconds`、`max_turns` 和总运行截止控制整个世界，不在每次片段更新后重置。`max_groups` 在 Task 阶段限制片段更新次数，在 Thinking 阶段限制完成评分后的采集段更新次数；`max_worlds` 独立限制新世界数。所有限制仍以最先到达者为准。

旧 `task_turn_budget` 仅作为 `fragment_decisions` 的兼容别名，不能同时设置二者。真正的 Task 配置上限为 `task_max_decisions`、`task_max_seconds`。Thinking 应在 JSON 契约中显式提供 `"budget":{"max_decisions":15,"max_seconds":120}` 这样的正整数预算，按子目标选择数值并为后续规划留出余量；控制器取其与配置上限的较小者。兼容已有模型交接使用的 `resources_limit`；两种字段同时存在时，各项取所有有效限制的最小值。`failure_condition` 中的决策/时间限制应与 `budget` 一致，控制器不解析自然语言期限。实际剩余限制通过 `logical_task.decisions_remaining`、`seconds_remaining` 提供，任一耗尽后在下一决策边界强制返回 Thinking。没有有效结构化预算时仍使用配置上限；默认 64 次决策/600 秒是明确的初版规则，不是实测耗时分位数。世界截止仍优先结束整局，不能保证缺省预算的 Task 在世界截止前返回。

## 回报、bootstrap 与行为版本

Task 跨片段继续时，当前片段标记 `truncated=true`、`terminal_for_learning=false`，在保留了目标、进度、剩余预算和历史的下一次 Task 请求上计算 value。该请求随 harness 状态保留，更新后第一条采样使用相同输入及新的行为版本。Task 正常交回或被控制器按真正预算交回时，低层片段终止，bootstrap 为 0。

Thinking 采集期间冻结行为版本，可以在真实的下一次 Thinking 请求处分片保存并补齐行为概率/value，分片处不更新。采集预算、世界时限/回合上限或游戏基础设施故障结束采集后，保留最后一个完整结束 Task 之前的前缀；主动返回（包括 blocked）、Task 自身预算耗尽、死亡和环境确认完成均有独立结束记录。受影响 Task、下发它的 Thinking 决策及后续尾部留在原始记录，不进入评审输入。保留前缀本身是奖励单元，末端 bootstrap 为 0；所有保留 Thinking 决策合并一次计算现有 GAE，不按保存分片截断 credit。没有进行中或受截断影响的 Task 时，保留全部已接受的纯 Thinking 决策，包括从未启动 Task 的段，以及最后一个完整 Task 之后的纯 Thinking 尾段；其证据在关闭世界前冻结，末端 bootstrap 同样为 0。Task 即使已被 `finish(world_truncated/infrastructure_failure)` 标成 returned，也仍属于受影响任务，必须退回最后一个完整 Task。只有没有任何合格的已接受决策时才明确报无可训练数据。

普通战斗交接保留 Task ID；Interrupt 期间的实际环境回报与活跃时长计入跨越它的原决策区间。显式启用事件管理器后，自动交接采用相同语义，参见 `docs/harness/design.md`。

每个 Task 更新片段或 Thinking 采集段只含同一行为版本的数据；Thinking 同段保存分片合并后才统一评分和更新，之后的新段不带入旧段样本。固定角色的版本也随数据记录。控制器预算交回通过独立控制路径执行，不生成假的 assistant 采样，不进入 actor loss。

当前折扣按模型决策计算。`game_seconds` 是扣除训练暂停的活跃墙钟秒数，包含生成和工具执行时间；它不是服务器 tick 数。尚未实现按 tick/SMDP 时间折扣。

## 更新调度与状态恢复

同一 `SurvivalWorld` 在多个片段之间保留服务器、HTTP 游戏连接、奖励游标和 harness 私有会话。更新边界先停止旧动作，等待专用服务器对 `tick freeze`、`save-all flush` 的新确认，取得最后观察/奖励并计算 bootstrap，再更新和保存。

恢复执行前重新核对位置、维度、背包/装备、血量、饥饿值、效果、氧气、世界时间和事件流。不能假设 tick freeze 阻止了所有玩家侧变化；发现漂移即停止续采。暂停时间单独记录，Task 活跃时钟和死亡掉落回收计时不消耗优化器等待时间。任务预算在决策边界检查，长动作的即时取消/抢占仍属后续工作。这些服务器行为仍需在获准预算下做真实验收，离线测试不证明暂停的实时效果。

完整模型 checkpoint 额外包含有校验和的 `continuation.json`，记录 Task、所有模式的私有历史/事实缓存、已见调用 ID、下一次请求、角色版本、片段索引、游戏奖励状态和世界身份。`load_continuation` 拒绝哈希、接口或训练角色版本不匹配；`FragmentCollector.restore` 再核对角色组合及实际世界状态；`SurvivalWorld.restore` 还要求同一暂停世界和 HTTP 事件流。

这里的状态恢复接口不等于通用跨进程 `--resume`：入口尚未自动重建旧 HTTP 事件流，也没有把独立世界快照复制进每个 checkpoint。不可把新 seed 世界冒充中途状态。进程异常时的 `interrupted-state.json` 只供诊断，明确不是可续训 checkpoint。

## 角色配置与验证范围

主线训练（含交替训练）及 HF/vLLM 冻结评估对 Thinking、Task 均开启推理模式，Interrupt 保持关闭。Task 提示要求先用 1–3 句简短判断进展、最新反馈和下一步动作理由，再完成一次工具调用；句数是提示约束，不做硬截断，仍使用既有生成 token/时间上限。推理内容保存在原始生成记录，解析后的工具消息不重复携带它；训练保留完整生成 token。`role_reasoning` 进入接口身份，旧 PPO 接口不能静默续训为新模式。旧单角色入口的推理开关不变；历史名称的 local_map_sft 诊断脚本已改为世界坐标样本，仍保持 enable_thinking=False。

现有 `role=survival-thinking` 加载独立可训练 Thinking 和冻结 Task；`task_adapter=null` 显式使用冻结底座。`role=survival-task` 将 `policy` 解释为可训练 Task，要求显式的 `thinking_policy`、`interrupt_policy`；可选的 `thinking_adapter`、`interrupt_adapter` 按配置直接加载。未指定初始化来源时两个角色从新 LoRA/critic 开始；`initial_checkpoint` 指定同一角色上一阶段的完整 checkpoint，接续 actor、critic、optimizer 和策略版本，重新采集本阶段轨迹。阶段初始化不恢复旧世界、pending request 或 RNG 流；采样使用本阶段 seed。

Task 的 SFT 来源使用独立的 `initial_actor_checkpoint`；交替入口对应 `roles.task.initial_actor_checkpoint`，默认 null，允许通过既有 `--set` 指定。它与同一角色的 PPO `initial_checkpoint` / `roles.task.checkpoint` 互斥。读取 SFT 来源记录并直接加载所选 actor，不增加接口、身份、哈希或张量预检。上下文、生成上限等采样设置使用明确配置的本阶段值，来源和目标完整 policy 配置均写入 provenance，不自动改训练窗口。

SFT 只导入 actor，PPO critic 重新置零，optimizer 保持新建空状态，PPO policy version 从 0 开始；不恢复 SFT optimizer、RNG 或 SFT 的更新计数。`manifest.initialization`、policy metadata 和新 PPO `checkpoint.json.initialization` 记录来源路径、manifest/actor 哈希、SFT 源版本、源 credit assignment / supervision、源接口与双方配置。后续轮次使用该角色自身的完整 PPO checkpoint，恢复 actor、critic、optimizer 与 PPO version，保留 `actor_origin`，无需再读取旧 SFT 文件。一次性来源字段不进入 role interface；SFT→PPO 初始化协议、PPO credit assignment、条件及奖励协议源码身份进入接口哈希，Thinking 另外记录采集/评分/证据协议源码身份。旧协议 checkpoint 不会被静默视为兼容。

`scripts/experiments/local_map_sft.py` 现使用 `supervised-coordinate-tokens-v1`。合成任务改为复制 find_blocks 返回的世界 xyz，保留原生 Qwen3.5 工具编码、`enable_thinking=False` 与训练预算；仅对工具 arguments 顶层受支持的位置字段（`position`、`reference_position`、`furnace_position`）中完整有限数值 `x/y/z` 的数值 token 计算 loss。完整原生模板先以 `tokenize=False` 渲染，再用 fast tokenizer 的 offset mapping 定位，并要求 token IDs 与原生模板编码完全相同；负号、多位数字、小数均按 JSON 数值跨度处理。监督范围包含每个数值前紧邻的全部 JSON 空白，包括独立空白 token，避免 Qwen 的负数前缀 `" -"` 受监督而非负数前缀 `" "` 被屏蔽；token 仍可带尾部纯空白。跨逗号、引号、字段或其他值的 token 明确报错，不扩大监督范围。函数名、字段名、其他参数、prompt 与 padding 均不作为 loss 目标。共享参数仍可能改变动作分布，屏蔽这些目标不构成分布保持保证。

训练过滤没有坐标目标的样本，并在 `training.json.coverage` 按 family 报告总数、监督样本数、排除数与 `coordinate_tokens`；空监督训练集或验证集明确拒绝。`registry`、`feedback`、`uncertainty` 的无位置答案继续保留在数据与生成诊断中；不回退成完整回答监督。训练步 loss 和 teacher-forced eval loss 均以实际监督的 `coordinate_tokens` 归一化，标识为 `coordinate_token_mean`。eval loss 的无坐标 family 分母为零时显示 `null`。新 checkpoint 的 manifest 与 interface hash 均记录 supervision；旧 checkpoint 保持原含义；actor 导入记录原始监督来源。

生成评估保留原完整工具合法性、正确性与截断检查，另报 `coordinates`（总体及按 family）。坐标以完整 `(x,y,z)` 为单位，按工具调用序号与位置字段名匹配，函数名不参与坐标匹配。accuracy 的分母为应输出坐标的样本数，分子为该样本全部坐标完全相符且无多余坐标的样本数。precision=`TP/(TP+FP)`，recall=`TP/(TP+FN)`；错误坐标同时计 FP 和 FN，缺失、非法/不完整 xyz 或解析失败计遗漏；额外调用或字段的完整坐标计 FP。无坐标样本不进入 accuracy 分母，其意外完整坐标仍计 FP。报告 TP/FP/FN、期望/预测坐标数、样本数、非法字段/解析失败数与各指标分母；所有零分母指标为 `null`。合成指标不构成真实游戏能力证明。

SFT 数据及 checkpoint 需记录 `world-xyz-v6` 和当前共享模型接口指纹；历史局部坐标数据/权重不能直接继续训练或初始化新 PPO。旧运行的归档源码与产物保持原解释。冻结评估入口拒绝仍带一次性 `initial_actor_checkpoint` 的配置，要求明确选择 `roles.task.checkpoint`；调度器生成每轮评估配置时清除该一次性字段，选择刚完成的 PPO checkpoint。

阶段初始化要求相同角色、模型/训练接口、奖励和 optimizer/algorithm 配置，并校验状态文件哈希。完整接口仍包含冻结 peer 的身份；另存 `role_interface_sha256`，允许另一角色在阶段之间更新。旧 checkpoint 没有该角色接口记录时明确拒绝初始化，不把旧格式静默声明兼容。原 `restore_checkpoint()` 的完整配置、接口与 RNG 恢复检查保持原样。

离线回归使用明确的游戏/策略替身，验证跨段持续、正常终止、累计预算、显式战斗恢复、真实决策计数、高低层 bootstrap、更新后的版本隔离、序列化恢复、恢复拒绝条件和奖励回收计时。它们不证明 Minecraft 执行正确、9B 容量足够或已经产生学习改善。

## 自动交替训练配置

`training.alternating` 读取固定 JSON 预设 `configs/rl/survival-alternating-9b.json`，支持重复的 `--set path.to.field=value` 覆盖。沿用现有 JSON 依赖，不额外引入 Hydra。覆盖值支持 JSON 数值、布尔、`null` 和对象；未加引号的普通字符串作为路径/文本。拼错的字段拒绝接受。

预设将 Task 和 Thinking 接到固定 revision 的 9B BF16，分别维护 LoRA、critic 和 optimizer。Thinking 使用 `configs/policy/qwen35-9b-thinking-bf16.json`，生成上限为 2048 token，训练和冻结评估共用；Task 生成上限为 512 token，总上下文预算均为 8192 token。Interrupt 使用已训练 32 组的冻结 4B BF16：`runs/interrupt-simple-ppo-4b-20261112-finish-v1/checkpoint-0032`，policy version 为 64。`roles.<role>.checkpoint=null` 表示不接续 PPO checkpoint，Task 可另选 SFT actor 来源；两者均未指定时从底座开始。`checkpoint` 填写的是完整 group checkpoint 目录，程序自动定位其中的 `adapter/`。初始 Task/Thinking PPO checkpoint 必须满足上述角色接口要求；Task SFT actor 使用上述独立字段，不填入 `checkpoint`；Interrupt 直接加载所选 adapter，记录其来源，不自动换权重。

以下是离线展开与校验，不加载模型、不连接游戏：

```sh
python -B -m training.alternating validate \
  --config configs/rl/survival-alternating-9b.json \
  --set rounds=3 \
  --set stages.task.max_groups=4 \
  --set stages.thinking.max_groups=2 \
  --set max_run_seconds=14400
```

`rounds`、两个阶段各自的 `max_groups`/`max_worlds`/`max_run_seconds`、角色策略和 checkpoint、世界 seed、任务预算、optimizer 与算法设置都可在运行前指定。`training.world_concurrency` 和 `evaluation.world_concurrency` 分别指定训练/评估同时活动的独立世界数，默认 1；没有额外的 4 或 8 路上限，实际容量由端口、CPU、内存和模型 KV cache 决定。`max_worlds` 始终限制阶段累计创建的世界数，评估累计数量则是 `world_seeds` 的长度。选择训练过的 Interrupt 时，同时指定匹配的 `roles.interrupt.policy` 和 `roles.interrupt.checkpoint`。

显式 `train --output runs/<新的目录>` 才执行训练。调度顺序固定为每轮 Task → Thinking → 冻结评估；每个阶段使用独立子进程，结束后释放该阶段模型，再启动下一阶段。下一阶段自动使用另一角色刚完成的 checkpoint；某角色再次训练时从它自身上次的 checkpoint 接续。阶段之间采集新的自然世界轨迹；Task 同阶段保留跨片段更新后继续机制，Thinking 同段所有分片完成和裁剪、评分后才更新一次。各训练阶段按配置的 `max_worlds` 分配不重叠的世界 seed 区间；重复实验需指定新的训练 seed 区间，已有世界不会被替换。

父目录保存源码快照、`resolved-config.json` 和总 manifest；每阶段保存最终配置、所用冻结 checkpoint、初始化来源、结果和新 checkpoint。子进程失败、没有完成配置数量的片段或没有完整 checkpoint 时停止调度，不自动重试或跳到下一角色。全局剩余时间限制下个阶段的可用时间；生成取消、保存和服务清理仍需正常收尾，不能保证不可打断计算立即退出。

HF 训练后端仍按三个角色分别加载模型。冻结评估另有可选的 [vLLM 后端](vllm.md)，Task/Thinking 共用一份 9B。真实训练及学习效果需独立验收。Thinking 使用下述可配置冻结 scorer；未提供明确服务地址及必要身份，或明确选择本地 tokenizer 却未提供其路径时，Thinking train 与交替 train 在加载策略或创建游戏世界之前明确停止。validate 仍只读展开配置，不访问评审服务、不读取 API 密钥、不加载 tokenizer。本入口不包含通用跨进程世界恢复。

## 冻结组合评估

`training.survival_eval` 与训练复用 `SurvivalWorld` 的环境、三模式提示/工具、中断管理器、Task 生命周期和预算上下文。三个策略均以 `trainable=False` 加载，不创建 optimizer、critic 或训练片段，也不计算 likelihood/value；生成与结果日志明确标记 `eligible_for_update=false`。评估使用本轮更新后的 Task/Thinking 和固定 Interrupt；它不修改后续阶段的 checkpoint 选择，也不增加根据分数自动停止训练的规则。

共享配置中的 `evaluation` 提供采样 `seed`、`world_seeds` 列表、单局 `episode_seconds`/`max_turns` 和每轮评估的 `max_run_seconds`。列表长度就是评估局数。默认评估 seed 与训练 seed 分开，并在各轮保持相同；每次用新的 level 目录生成相同 seed 的自然世界，保留以前的世界。全局剩余时间仍限制评估阶段的可用时间。

以下命令仅展开并校验冻结评估配置；显式 `evaluate --output runs/<新的目录>` 才启动评估。独立评估时，`roles.<role>.checkpoint` 选择待评估组合，`null` 使用底座。冻结评估只加载 actor，因此不要求训练初始化所用的 critic/optimizer 状态；模型配置、角色和 adapter 哈希检查仍然有效。

```sh
python -B -m training.survival_eval validate \
  --config configs/rl/survival-alternating-9b.json \
  --set evaluation.world_seeds='[2026112200,2026112201]' \
  --set evaluation.episode_seconds=600 \
  --set evaluation.max_turns=60
```

每局保存实际结束原因、角色生成次数、工具结果/失败、Task 交回和 Interrupt 进入/退出记录、最后观察，以及最终环境 reward、死亡与里程碑。Task 返回次数不代表环境验证的子目标成功；`success` 仅表示环境报告 `kill_dragon`。总 manifest 保存角色版本、checkpoint/接口身份、各局结果和汇总。

单局达到配置时限时记录 `world_time_budget`，视为完成该局评估；整轮剩余预算先到期时记录 `evaluation_time_budget`，该局与整轮均为 `incomplete`，包括最后一局已经启动的情况。汇总的 `worlds` 包含部分局，`completed_worlds` 只统计完整结束的局。部分结果与本轮训练 checkpoint 保留，调度在此停止。评估 CLI 对 `incomplete` 仍返回非零退出码；父调度器读取已保存的 manifest 后保留该状态。真实进程或基础设施异常记录失败，不自动重试。

离线检查使用显式 CPU 策略/游戏替身验证冻结执行、Task 预算与生成期自动抢占，以及每轮组合的文件交接。它们不代表真实 9B/GPU/Minecraft 执行或学习效果验收。

## 可选事件管理

生存配置可增加 `interrupts`，字段与 `configs/harness/interrupt-events.json` 一致。启用时两个训练角色都要求显式 `interrupt_policy`，可选 `interrupt_adapter`，使用独立冻结的战斗策略；不再把冻结 Task 隐式当成战斗策略。接口升级为 `survival-role-fragments-interrupt-v4`，记录触发/时限配置和策略身份，不能将旧接口 checkpoint 静默标成兼容。

HF 采样在受管理的线程中运行，取消信号在生成迭代边界检查，并等待实际工作线程退出。正在运行的 GPU 运算及 prefill 仍可能延迟取消；超出清理预算会拒绝继续运行，并等待旧生成收尾，外层超时或再次取消也不能跳过等待。未完成生成不进入 actor 数据；目前实现会撤销完成但未派发的正常候选，该撤销规则不是用户额外提出的训练要求。用户已决定跳过无效输出与事件同时到达时的候选处理差异，不再作为前置阻塞。已经执行的决策保留实际结果和回报。取消尝试仍消耗运行时间及采样种子，不虚增 Task 有效决策数。

世界冻结、监测停驻后才对接受的样本补齐 likelihood/value，并在行为版本未改变时完成评分；冻结角色的样本不进入当前 actor loss。被撤销的候选会恢复前一真实决策尚未闭合的回报区间，避免丢掉随后战斗的环境回报。管理器状态并入 harness continuation；失败状态只供诊断，不能直接续采。

## 结构化成功条件与奖励核算准备

训练与冻结评估的 `TaskLifecycle` 接受 `success_conditions`：省略、`null` 或 `[]` 表示没有机器可验证条件，保持 unknown；非空条件数组要求所有条件同时满足。位置条件为 `{"kind":"position","position":{"x":10,"y":64,"z":20},"dimension":"overworld","radius":1}`，使用三维距离；位置省略 y、仅含 `{x,z}` 时只计算水平距离，高度未指定。普通物品条件为 `{"kind":"item","item":"oak_log","count":3}`。附魔和耐久要求可省略，`enchantments:null/[]`、`durability:null/{}` 以及全为 null 的耐久谓词按无额外要求处理；非空谓词需在同一槽位的物品上一起成立后才累计数量；held、库存与装备的同槽位别名只计一次。

Thinking→Task 使用结构化 payload 对象和完整嵌套 schema，见 [世界坐标交接规则](world-coordinates.md#维度和交接)。只要求 `overall_goal` 和 `subgoal`，其他字段允许省略或对应空值；空维度使用本次观察，空预算沿用控制器配置，给定上限仍会收紧到配置范围。旧 JSON 字符串合同继续接受。非空字段按明确类型校验；文本指导不携带执行位置。水平目标不补 y，可直接用于 navigate；导航接受整数世界 xz 或 xyz，省略 y 不限制最终高度，固定 range=1，不受字符地图半径或高度层限制。其他位置工具仍要求完整 xyz。`task-conditions-v6` 与坐标契约版本进入接口身份，旧记录不会被自动改写。

`logical_task.condition_assessment.state` 仅为 `satisfied`、`unsatisfied` 或 `unknown`，描述当前状态。缺失附魔/耐久数据不能当成成功；新 API 明确输出未附魔 `enchantments:[]`、不可损耗 `durability:null`，旧数据中缺字段仍为未知。无条件探索保持 `unknown`，找村庄等模型自报不成为验证结果。主动返回、时间/决策预算耗尽、死亡、世界结束和基础设施故障各自留痕，不从 `unsatisfied` 推导失败，也不按模型自报 exploration 分类免罚。普通 harness CLI 仅校验创建条件及世界位置格式，未接入该生命周期自动判定。

训练与冻结评估使用 `current-state-task-return-v2`。Task 主动返回 Thinking 时，`switch_mode` 的 payload 可以是 null，也可以包含一条简短的 `note`，只传递当前观察中没有的事实。预算耗尽或停滞等控制器结束也允许 Task 从私有历史和最终观察生成一次无工具备注。这次生成不计为 Task 决策。死亡和 Interrupt 恢复优先。世界结束与 Task 暂挂不生成备注。Thinking 接收 `kind=task_return` 报告和新观察。报告中的 `end_reason` 由控制器提供，`condition_state` 按新观察重新计算。工具结果与原始执行记录保留在 Task 私有历史及日志中。

## 从冻结采样训练 Task PPO

使用 `python -m training.survival_eval evaluate --config CONFIG --record-task-ppo --output runs/ROLLOUT` 采集训练数据。Task 使用带 actor 和 critic 的同一个 PPO checkpoint。完整结束的世界各写一份 `task-ppo-rollout.json`，其中包含采样开始边界、已接纳的 Task 决策、原始提示与完成 token、Task 结束和世界结束时的原生成就集合。vLLM 采集另外记录行为 log probability。恢复已有世界时，PPO 只保留从该次采样边界开始接纳的决策。

`python -m training.task_ppo prepare --checkpoint CHECKPOINT --output runs/PREPARED runs/ROLLOUT/world-*/task-ppo-rollout.json` 在 CPU 上生成每个 Task 的本地奖励和延续奖励。将 `prepare` 改为 `train` 并使用新的输出目录，按原 checkpoint 计算 critic 值，再执行 PPO。这个实验使用 γ=1 和 λ=.95。每个 Task 的本地奖励口径保留，结束后到世界终点期间取得的唯一原版非配方成就进入该 Task 的终点目标一次。正常到达世界时间上限时，最后一个 Task 已接纳的决策按照观察到的本地奖励进入 PPO，终点后的延续奖励为零。缺少行为快照、采样起点或原生成就边界的旧产物需要重新采集。

Thinking、Task 和 Interrupt 的观察、历史、工具参数/返回及结构化目标统一为世界坐标，移动不改变目标。位置必须使用结构化字段与所属维度；距离、位移、朝向不是位置。导航复用现有 range=1 寻路行为，靠近不等于满足挖掘/交互或拾取条件。接口为 survival-role-fragments-world-v7（自动中断为 survival-role-fragments-interrupt-world-v7），权重加载不按该指纹拦截；旧轨迹按其记录的原始接口解释。

环境正里程碑按原比例放大 50 倍，最小值为 1；末影珍珠独立正奖励同步从 0.1 变为 5，死亡与资源损失处理保持原数值。可在生存配置 `progress_rewards` 中设置完整 `milestone_rewards` 表与 `pearl_reward`，实际配置写入接口、tracker snapshot 和进度记录。

`training/task_rewards.py` 与 `training/thinking_segments.py` 使用 `thinking-boundary-rewards-v3`。程序保留原 decision ID、直接 Task 预算与死亡事件归属；评分模型只收到目标、奖励池、边界状态和相邻区间索引。N 条保留决策对应 N+1 个状态，终态取有效前缀冻结时的观察。缺字段或未就绪为 null，整份观察缺失为 unknown；早先边界不从最终进度回填。

每个区间必须有一份非负有限的里程碑/过程分配，编号不能缺失、重复或越界。里程碑池仅对边界累计事实确认的本段新增成果开放；初始已有成果及初始事实未知的成果不开放。全段共享这些已取得里程碑池和默认 `0.5 * min(正里程碑奖励)` 的过程池，不使用 evidence/contribution 引用或贡献归一化。程序记录 Thinking 接受时间，并使用死亡发生时间归属 `kind=death, component=base`。HTTP 事件用服务端读取时间和本地请求往返时间界定发生区间，只有区间两端归属一致才确认 owner；缺时间、无效时间或跨接受边界直接报错并停止采集。恢复快照必须包含 Thinking 接受时间账本；计分时缺少 owner 字段或 owner 不属于保留决策也直接报错。仅明确发生于首个已接受决策之前的死亡允许 owner=null。以 death 编号去重，每次确认死亡扣 0.05；前置事件、有效前缀外事件不算。预算、死亡及每条决策最多一次的无效输出成本单列，环境正奖励不再相加。

未来同一成果分数 `v_j` 可作为 Task 末尾一次奖励；对应下发 Thinking 的奖励为 `v_j - 0.01*b_j_minutes - 0.01*u_j_minutes`。`b_j` 是 harness 接受的时间预算，正常主动返回才计算 `u_j=max(b_j-t_j,0)`；固定每分钟系数不随采集预算或正式 8 小时上限改变。`t_j` 沿用现有已扣优化暂停的 GameClock，包含现有 Interrupt 预算消耗；本轮不另建一套计时或增加 Thinking 生成罚分。预算耗尽、死亡等无未使用预算项，也没有固定超时罚分。世界预算截断与基础设施故障两项成本都免除。两个每分钟系数为 `task_reward_accounting.allocated_budget_per_minute` 和 `unused_budget_per_minute`，默认均为 0.01，并随核算记录保留。

结束 Task 记录在结束观察后冻结，后续 Thinking 观察不能改写归因。训练 fragment/snapshot、partial-fragment/interrupted-state 和冻结评估 metrics（含异常路径）保存 `logical_tasks`、`raw_progress_events`；任务记录含 assignment_id、下发 turn、起止观察、有效预算、结束原因、条件状态及完整工具结果。Thinking 的接受样本额外记录 issued_task_id/assignment_id，便于离线映射。原始环境进度、模型分配和预算成本分开保存，核算结果不重复叠加原始环境奖励。原始采集记录合并 `close(finalize=True)` 的 `final_progress` 末批事件（训练世界目录 `events.jsonl` 的 `natural_world_finished` 事件、评估 `global_progress` 中保留）；Thinking 评审只使用保留前缀冻结时已观察的证据，不能把关闭时取得的排除尾部事件补进该前缀。

Thinking 的外部输出必须按每个区间 `interval_index` 显式提供 milestone/process 分配，程序映射回保留 `decision_id`，可以明确为零；合法 Thinking→Interrupt 等无 Task 决策也共享原有奖励池，不增加额度。直接 Thinking→Task 才记录下发预算并承担成本；Interrupt 自行创建 Task 记录实际来源，可保留原 Thinking 来源用于成果归因，但不伪造 Thinking 的预算决定。已接受的无效输出/无效交接仍保留 PPO，每个 decision 最多扣一次 `invalid_decision_penalty=0.1`；程序/游戏故障、采集截断及被撤销生成不触发此惩罚。Task 条件错误使用 `invalid_task_conditions`，与 entry formatter 的程序错误区分。

冻结 scorer 提供受信 `identity` 和异步 `score(request)`，返回 `thinking-boundary-rewards-v3` 的显式区间分配；`train_fragments(..., scorer=...)` 接受该接口。世界已关闭、行为概率/value 已按未更新的原策略补齐后才调用 scorer，传入边界状态副本。缺 scorer、缺区间分数、错误身份、重复区间或超池分配均硬失败。Thinking PPO targets 也拒绝未评分数据，不先用旧环境奖励更新。

每个世界保留 `fragment-*.json`、完整 `raw-segment.json`（含 `close(finalize=True)` 末批进度）和 `behavior-samples.json`；排除尾部不混入 `reward-input.json`。每个更新目录保存保留的 `episode.json`、`reward-input.json`、成功时的 `reward-output.json`、`reward-accounting.json` 以及 checkpoint。真实后端另保存 `reward-scorer-audit.json`：去重后的完整输入、实际 prompt/请求参数、每次原始响应、返回 model/request ID/usage、计数边界和校验错误；评分失败另写 `reward-error.json`，停止更新。Thinking 世界结束后更新，不保存虚假的世界 continuation。游戏故障可先对已有有效前缀评分更新，再保留故障状态停止阶段；普通可恢复的工具失败不触发回退。程序、评分或 PPO 错误独立失败，不重标为游戏故障。

Task PPO 保留既有环境进度奖励和片段更新时机，标记 `legacy_environment_progress` / `external_reward_status=not_connected`，本步未接入 Task 整局终奖。SFT actor 初始化已提供离线接口；训练模型窗口和实际评审/游戏/梯度更新验收仍未完成，离线明确标注的 scorer/policy/game fixtures 不代表真实评审能力或生产训练闭环可用。

## 冻结 Thinking scorer 配置与证据边界

`training/reward_scorer.py` 的本地推理服务与外部 API 共用 Chat Completions HTTP JSON 协议。配置位于独立 survival 配置的 `thinking_reward_model`，或交替配置的 `training.thinking_reward_model`；`validate` 展开完整默认字段，交替入口可以用既有 `--set` 覆盖。默认候选是 `Qwen/Qwen3.5-35B-A3B`，未提供部署地址、checkpoint 或 tokenizer 路径时不猜测位置。以下字段需由实际部署补齐：

```json
{
  "thinking_reward_model": {
    "id": "frozen-thinking-reward",
    "kind": "local_service",
    "provider": "local",
    "model": "Qwen/Qwen3.5-35B-A3B",
    "model_version": null,
    "checkpoint_sha256": null,
    "endpoint": null,
    "api_key_env": null,
    "max_context_tokens": 131072,
    "max_output_tokens": 8192,
    "token_counting": {
      "mode": "local_tokenizer",
      "tokenizer_path": null,
      "extra_input_tokens": 1024
    }
  }
}
```

`endpoint` 是用户提供的完整 Chat Completions URL，不从 provider 名称推断。`local_service` 要求配置 checkpoint SHA-256；该哈希是受信部署配置的声明，本实现未对运行中服务的权重做远程证明或实际校验。外部 API（例如 DeepSeek）使用 `kind=api`、明确的 `provider` 和 `model`，`checkpoint_sha256` 保持 null，不伪造本地 checkpoint。已知的精确版本填入 `model_version`；未给出就保留 null，并记录服务实际返回的 model、request ID 等元数据。`frozen=true` 表示本项目不会更新评审参数，不保证供应商可变别名永不变化。受信身份同时记录参数、prompt 哈希、协议和计数方法身份，服务响应不能设置或替换这些本地信任字段。

API 密钥从 `api_key_env` 指定的环境变量或 `api_key_file` 指定的文件读取，两者互斥。文件仅在运行时读取并去除首尾空白，`~` 指执行主机用户的主目录；配置验证不读取密钥。配置、产物和错误日志不保存密钥，响应中意外回显同一密钥也会脱敏。DeepSeek 可用 `provider: "deepseek"`、`model: "deepseek-flash"`、`api_key_file: "~/.dsapi"`、`thinking: "disabled"`。连接禁用环境代理和重定向，不自动重试网络/HTTP/provider 协议错误。请求使用 `response_format={"type":"json_object"}`，模型只输出 `schema_version`、`episode_id`、`allocations`，由客户端添加受信 scorer 身份后调用同一严格核算器。JSON/分配校验失败可携带原输出与校验错误修正一次；第二次仍不合规就保留全部证据并停止，无选最高分、零分或启发式 fallback。

### vLLM 采样与 HF PPO 分阶段运行

`python3 -m training.vllm_thinking train --config configs/rl/survival-thinking-vllm-deepseek.json --output runs/<new-run>` 运行多轮 Thinking PPO。每轮先启动 vLLM 采集固定行为版本的多个完整自然世界，保留既有 completed-Task prefix；诊断 fragment 不计算或伪造 critic，也不能直接进入 PPO。所有世界关闭、推理进程退出后，下一进程调用外部奖励服务，加载同一版本的 HF actor/critic，补齐价值估计并更新 Thinking LoRA。Task 和 Interrupt 始终冻结，不在更新进程重复加载。

PPO 使用 vLLM 实际返回的 sampled-token raw logprobs，HF 重算结果仅用来记录跨引擎数值差异。温度 1、top-p 1、top-k 0 保证未经过采样截断。每轮检查点供下一轮采样，保存优化器与 critic。单个世界失败会保留错误并明确排除，其他完整世界仍可更新；奖励评分失败会停止整批更新。`train --collection <finished-collection>` 可复用首轮已完成轨迹，保留源 manifest 的失败状态、哈希和排除记录，不改写历史。采样、评分和优化预算分别记录。示例使用 8 世界并行、每世界 900 秒、3 轮、`enforce_eager: false`；15 分钟指游戏采集窗口，不包含编译、评分和优化耗时。

分阶段 vLLM 采集中的诊断 fragment 只用于保存记录，不冻结服务器、不暂停游戏计时，也不复用分片前的观察；下一请求重新观察正在运行的世界。900 秒为新模型动作的启动截止点：到点后不再启动新的生成，截止前已开始的 Thinking、Task 或 Interrupt 生成及其工具调用允许完成，末次状态和真实超出时长照常记录。Thinking 的末次交接会完成，但不会因此在截止后启动一轮新的 Task 生成；尚未正常结束的逻辑 Task 仍按既有规则排除出训练前缀。冻结评估采用同样的动作收尾语义。单次生成原有 110 秒上限、工具超时、外部取消及独立运行总期限仍然有效。

模型可见的结构化观察、工具反馈与任务预算最多保留两位小数，整数值省略小数部分。等价的 `pos`/`position`、手持字段别名和已在实体汇总中出现的 `nearest_hostile` 回执只保留一份；实体按原始距离排序后才量化显示，重复实体记录不会增加计数，不同实体 ID 仍保持独立。当前状态已完整覆盖的 Task progress，以及已经出现在模式入口中的同一 Task contract，不重复发送。原始观察、控制器计时、条件核算、已生成的动作和原生 assistant 历史仍保留原值。

模型输入不再显示任务、决策、证据的 UUID 或事实哈希，统一使用 `t1`、`a1`、`d1`、`e1`、`c1`、`f1`、`w1` 等短引用。实时 Task/Thinking/Interrupt 在同一世界内共用映射，裁剪历史或恢复 harness 快照不会重新编号；奖励请求只使用区间整数编号，不复用这些引用。嵌套契约、工具调用及其反馈引用同步替换，模型回复先还原原始 ID，再进入工具派发检查。实体整数 `entity_id` 和实际工具参数 `item_key` 保留；原生 assistant 的文本、推理和数值动作参数不改写。

评分输入版本为 `thinking-boundary-states-v2`，协议为 `frozen-thinking-boundary-chat-json-v3`。最终 API messages 的数据字段严格为 `goal`、`available_milestones`、`process_pool`、`states` 和 `intervals`。每个状态只出现一次；状态使用固定观察字段、游戏活跃秒数及同边界的死亡数、奖励里程碑、实际 advancement 集合和 ready 标记。墙钟字段去除，数值最多两位小数，实体使用原有压缩规则。Task 合同、动作、工具结果、错误、中间观察、差分、摘要和日志引用不进入请求。历史评分产物保留原协议。

本地评审服务保持 131072 token 窗口；API 使用明确配置的 `max_context_tokens`，DeepSeek 试验配置为 1048576。默认预留 8192 输出；初始评分和一次修正分别计入完整 prompt 与输出预留，不继承训练策略的总窗口。`token_counting.mode=local_tokenizer` 读取明确提供的本地 tokenizer/chat template（`local_files_only=true`，不下载），记录词表/模板文件哈希，精确计算该本地模板的 token 数并额外留出 `extra_input_tokens`；它不宣称知道供应商隐藏包装。

用户已允许没有匹配 tokenizer 的 API 使用保守估算。API 可显式配置 `token_counting={"mode":"utf8_bytes_estimate","tokenizer_path":null,"extra_input_tokens":1024}`；当 `kind=api` 且未指定计数模式及 tokenizer 路径时，展开后的默认模式也是 `utf8_bytes_estimate`。规则为完整 messages 规范 JSON 的每个 UTF-8 字节计作一个估算输入 token，再加额外预留；中文等多字节内容也按实际字节计。该方法是保守规划估算，不是准确 tokenizer 计数或严格上界，服务端包装和分词可能使实际值不同。身份与每次审计明确记录模式、估算规则、字节数、预留和 `is_estimate=true`。选择本地 tokenizer 后若缺文件/路径，仍明确失败，不暗中换计数方法或下载文件；`local_service` 继续要求本地 tokenizer。

若返回 usage，会保存其与本地模板计数或估算值的差异，并检查实际总量、prompt 加输出预留及实际输出上限。估算或本地计数加输出预留超过窗口、服务端 HTTP 上下文超限或实际 usage 越界，都会保留完整轨迹/输入/响应并停止评分；provider 错误不触发模型输出修正。初始请求与一次合法输出修正请求分别计数，不丢早期决策、不分段、不自动删证据或扩大窗口。

当前只做 CPU 策略/游戏/计数 fixtures 和 loopback 假 HTTP 的协议、归因、128K 边界及失败产物验证。没有加载真实 reward model、连接外部模型 API、运行游戏或执行梯度更新；尚未验收 Qwen 或 DeepSeek 的实际评分质量与服务兼容性。

`optimizer.completion_chunk_tokens` 控制 PPO 输出分块，默认 128，当前 9B 试验设为 1024。每块都重新计算完整因果前缀；增大分块减少重复计算，不改变 completion 归一化、决策 advantage 或首次分块上的 critic 对齐。它影响显存需求及 BF16 数值舍入，应按实际样本验证。

2026-11-16 的独立 Minecraft 1.21.11 受控验收覆盖全部 21 个模型工具，以及死亡掉落拾取、断线重连、连续死亡与取消只读观察。测试通过管理员布置的隔离夹具验证工具行为，不作为模型自然生存能力证据；记录在 `runs/harness-audit-20261116/`。实测还修复了掉落实体移动后追旧位置、低矮开口取物、放置与机器人碰撞箱相交、燃料立即燃烧引起的槽位误报，以及无碰撞箱可交互方块的可见性判断。

2026-11-17 离线修复：`scripts.experiments.thinking_experiment` 串联分阶段训练与最终 checkpoint 的冻结评估，分别记录状态和退出码；旧的 `training.vllm_thinking collect` 遇到 `split=eval` 也路由到冻结入口。下一次 `survival-thinking-vllm-deepseek.json` 暂设未使用预算系数为 0，申请预算系数仍为 0.01，全局默认值未改。生成限制只在未形成完整调用时产生 generation-limit 反馈，正常非法输出仍按一次决策惩罚；保存原始引擎和规范化结束原因。

物品条件保留旧精确 ID、附魔/剩余耐久字段，支持显式 `#namespace:tag` 与 Minecraft 1.21.11 原生 JSON `predicate`。`harness/native_item_predicates.py` 使用现有 Java/JDK 与已安装的 1.21.11 JAR 编译并复用数据 codec 进程，调用原版 ItemPredicate、DataComponentGetter 及各组件匹配器；不创建 MinecraftServer 或世界。组件类型、非空子谓词、整数范围、可空可选值和资源 ID 由原版 codec 校验；无命令形式动作接口。连接注册表未就绪时不猜标签；就绪后无效标签在交接处返回 `invalid_task_conditions`，晚就绪发现错误时经控制器返回 Thinking 并报告校验错误。

机器侧 `_predicate` 保留完整默认组件、补丁、已知存在性与未解码列表，不再给每栈复制全类型名称；标签保持完整机器视图。模型投影排除机器元数据和标签表，只展示物品名称、数量、槽位、已验证附魔/耐久等紧凑字段。Thinking/Task/Interrupt、工具历史与最终 RM messages 使用同一排除规则，原始观察和条件核算不改写。原版 codec 仅按实际读取的组件解码；已标记未解码的组件或缺少连接注册表时保持 unknown。原生 codec 是必需依赖，复用共享安装路径和固定 Java 21；缺少文件、编译失败、进程故障和已声明完整组件的解码错误直接向上传播并保留诊断，不改为 unknown、正则校验或接受未验证的条件。当前离线检查覆盖原版 JSON codec 行为，不能证明所有客户端组件补丁均已正确解码，亦未做真实游戏或训练验收。

2026-11-17 审核修正：此前 J 项的高精度死亡坐标测试没有经过生产序列化路径；真实 `AgentEvents` 已先通过 `pos()` 保留一位小数，因此该舍入根因未复现。时间戳专用比较和旧测试已撤销，保留原有完整生命/维度变化撤销检查。战斗诊断按同一 Interrupt ID、接纳标记、生成模式和退出/下次进入边界归属，缺证据为 null，不再跨 encounter 借用动作。

Task 条件结构在接纳交接前统一校验、规范化一次；生命周期只读取规范化合同，并按新观察重新判断条件和动态标签成员。harness 仅把显式 `HarnessError` 返回为模型反馈，`TransportError` 和内部编程异常向上传播。

原生 codec 在训练/冻结评估创建世界之前、CLI 连接机器人之前完成异步预热；同一进程的并发世界复用一份 Java 进程。运行时的交接校验和条件判断在线程中计算，事件循环继续轮询 Interrupt 和调度其他世界。生命周期状态及会话交接只在等待结果返回后由事件循环更新；取消后的计算结果不提交。新 Task 交接在后台校验后重新检查 Interrupt，检查到交接提交之间不让出执行权。
