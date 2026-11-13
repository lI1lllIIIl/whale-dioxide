# 持续世界中的 PPO 片段与逻辑任务

`python -m training.survival validate --config ...` 只检查配置和已保存身份，不加载模型或连接游戏。`train` 是显式实验入口；本次实现和离线验证不授权启动它。原有 Interrupt 实验继续保持暂停。

## 三个独立边界

- **逻辑 Task**：Thinking 分配时由控制器创建唯一 `task_id`，保存原契约、累计决策数、时间预算、实际观察到的进度及近期工具结果。Task 主动交回或实际预算到期才结束；模型报告 success 不等于程序已验收成功。
- **训练片段**：`fragment_decisions` 按正在训练的角色实际采样的决策计数。一个长工具调用只占一次决策。切分不会调用 `switch_mode`，不会重新分配任务或重置世界。
- **世界运行**：`episode_seconds`、`max_turns` 和总运行截止控制整个世界，不在每次片段更新后重置。`max_groups` 限制最多更新的片段数；`max_worlds` 独立限制新世界数。所有限制仍以最先到达者为准。

旧 `task_turn_budget` 仅作为 `fragment_decisions` 的兼容别名，不能同时设置二者。真正的 Task 上限为 `task_max_decisions`、`task_max_seconds`。JSON 契约可在 `budget` 中提出这两个正整数上限；控制器取其与配置上限的较小者。默认 64 次决策/600 秒是明确的初版规则，不是实测耗时分位数。

## 回报、bootstrap 与行为版本

Task 跨片段继续时，当前片段标记 `truncated=true`、`terminal_for_learning=false`，在保留了目标、进度、剩余预算和历史的下一次 Task 请求上计算 value。该请求随 harness 状态保留，更新后第一条采样使用相同输入及新的行为版本。Task 正常交回或被控制器按真正预算交回时，低层片段终止，bootstrap 为 0。

Thinking 只在真实的下一次 Thinking 请求处闭合区间和 bootstrap。世界截止恰好落在 Task/Interrupt 中间、没有合法高层下一状态时，保存 `partial-fragment.json` 并标记不可用于更新，不伪造一次返回 Thinking。环境确认整体目标完成才作为全局真正终止。

普通战斗交接保留 Task ID；Interrupt 期间的实际环境回报与活跃时长计入跨越它的原决策区间。显式启用事件管理器后，自动交接采用相同语义，参见 `docs/harness/design.md`。

每段只含同一行为版本的数据；更新后的新片段不带入旧片段的样本。固定角色的版本也随数据记录。控制器预算交回通过独立控制路径执行，不生成假的 assistant 采样，不进入 actor loss。

当前折扣按模型决策计算。`game_seconds` 是扣除训练暂停的活跃墙钟秒数，包含生成和工具执行时间；它不是服务器 tick 数。尚未实现按 tick/SMDP 时间折扣。

## 更新调度与状态恢复

同一 `SurvivalWorld` 在多个片段之间保留服务器、HTTP 游戏连接、奖励游标和 harness 私有会话。更新边界先停止旧动作，等待专用服务器对 `tick freeze`、`save-all flush` 的新确认，取得最后观察/奖励并计算 bootstrap，再更新和保存。

恢复执行前重新核对位置、维度、背包/装备、血量、饥饿值、效果、氧气、世界时间和事件流。不能假设 tick freeze 阻止了所有玩家侧变化；发现漂移即停止续采。暂停时间单独记录，Task 活跃时钟和死亡掉落回收计时不消耗优化器等待时间。任务预算在决策边界检查，长动作的即时取消/抢占仍属后续工作。这些服务器行为仍需在获准预算下做真实验收，离线测试不证明暂停的实时效果。

完整模型 checkpoint 额外包含有校验和的 `continuation.json`，记录 Task、所有模式的私有历史/事实缓存、已见调用 ID、下一次请求、角色版本、片段索引、游戏奖励状态和世界身份。`load_continuation` 拒绝哈希、接口或训练角色版本不匹配；`FragmentCollector.restore` 再核对角色组合及实际世界状态；`SurvivalWorld.restore` 还要求同一暂停世界和 HTTP 事件流。

这里的状态恢复接口不等于通用跨进程 `--resume`：入口尚未自动重建旧 HTTP 事件流，也没有把独立世界快照复制进每个 checkpoint。不可把新 seed 世界冒充中途状态。进程异常时的 `interrupted-state.json` 只供诊断，明确不是可续训 checkpoint。

## 角色配置与验证范围

现有 `role=survival-thinking` 加载独立可训练 Thinking 和冻结 Task；`task_adapter=null` 显式使用冻结底座。`role=survival-task` 将 `policy` 解释为可训练 Task，要求显式的 `thinking_policy`、`interrupt_policy`；可选的 `thinking_adapter`、`interrupt_adapter` 仍走严格身份校验。两个角色首次从新 LoRA/critic 开始；`initial_checkpoint` 指定同一角色上一阶段的完整 checkpoint，接续 actor、critic、optimizer 和策略版本，重新采集本阶段轨迹。阶段初始化不恢复旧世界、pending request 或 RNG 流；采样使用本阶段 seed。

阶段初始化要求相同角色、模型/训练接口、奖励和 optimizer/algorithm 配置，并校验状态文件哈希。完整接口仍包含冻结 peer 的身份；另存 `role_interface_sha256`，允许另一角色在阶段之间更新。旧 checkpoint 没有该角色接口记录时明确拒绝初始化，不把旧格式静默声明兼容。原 `restore_checkpoint()` 的完整配置、接口与 RNG 恢复检查保持原样。

离线回归使用明确的游戏/策略替身，验证跨段持续、正常终止、累计预算、显式战斗恢复、真实决策计数、高低层 bootstrap、更新后的版本隔离、序列化恢复、恢复拒绝条件和奖励回收计时。它们不证明 Minecraft 执行正确、9B 容量足够或已经产生学习改善。

## 自动交替训练配置

`training.alternating` 读取固定 JSON 预设 `configs/rl/survival-alternating-9b.json`，支持重复的 `--set path.to.field=value` 覆盖。沿用现有 JSON 依赖，不额外引入 Hydra。覆盖值支持 JSON 数值、布尔、`null` 和对象；未加引号的普通字符串作为路径/文本。拼错的字段拒绝接受。

预设将 Task 和 Thinking 接到固定 revision 的 9B BF16，分别维护 LoRA、critic 和 optimizer。Thinking 使用 `configs/policy/qwen35-9b-thinking-bf16.json`，生成上限为 2048 token，训练和冻结评估共用；Task 生成上限为 512 token，总上下文预算均为 8192 token。Interrupt 使用已训练 32 组的冻结 4B BF16：`runs/interrupt-simple-ppo-4b-20261112-finish-v1/checkpoint-0032`，policy version 为 64。`roles.<role>.checkpoint=null` 表示首次从底座开始；填写的是完整 group checkpoint 目录，程序自动定位其中的 `adapter/`。初始 Task/Thinking checkpoint 必须满足上述角色接口要求；Interrupt 仍使用既有冻结 adapter 身份检查。

以下是离线展开与校验，不加载模型、不连接游戏：

```sh
python -B -m training.alternating validate \
  --config configs/rl/survival-alternating-9b.json \
  --set rounds=3 \
  --set stages.task.max_groups=4 \
  --set stages.thinking.max_groups=2 \
  --set max_run_seconds=14400
```

`rounds`、两个阶段各自的 `max_groups`/`max_worlds`/`max_run_seconds`、角色策略和 checkpoint、世界 seed、任务预算、optimizer 与算法设置都可在运行前指定。预设中的数值是可覆盖的示例配置，不构成实验启动授权或已调优参数。选择训练过的 Interrupt 时，同时指定匹配的 `roles.interrupt.policy` 和 `roles.interrupt.checkpoint`。

显式 `train --output runs/<新的目录>` 才执行训练。调度顺序固定为每轮 Task → Thinking → 冻结评估；每个阶段使用独立子进程，结束后释放该阶段模型，再启动下一阶段。下一阶段自动使用另一角色刚完成的 checkpoint；某角色再次训练时从它自身上次的 checkpoint 接续。阶段之间采集新的自然世界轨迹，同阶段内保留原有跨片段继续机制。各训练阶段按配置的 `max_worlds` 分配不重叠的世界 seed 区间；重复实验需指定新的训练 seed 区间，已有世界不会被替换。

父目录保存源码快照、`resolved-config.json` 和总 manifest；每阶段保存最终配置、所用冻结 checkpoint、初始化来源、结果和新 checkpoint。子进程失败、没有完成配置数量的片段或没有完整 checkpoint 时停止调度，不自动重试或跳到下一角色。全局剩余时间限制下个阶段的可用时间；生成取消、保存和服务清理仍需正常收尾，不能保证不可打断计算立即退出。

当前沿用三个角色分别加载模型的方式，双 9B 同时驻留的容量、真实训练及游戏接管仍未验收。本入口不包含外部 API credit 或通用跨进程世界恢复。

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
