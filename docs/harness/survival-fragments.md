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

现有 `role=survival-thinking` 继续加载独立可训练 Thinking 和冻结 Task。`role=survival-task` 将 `policy` 解释为可训练 Task，要求显式的 `thinking_policy`、`interrupt_policy`；可选的 `thinking_adapter`、`interrupt_adapter` 仍走严格身份校验。后者从新 Task LoRA/critic 开始，不静默载入旧 actor checkpoint。该入口提供单角色阶段，不自动执行角色交替或外部 API credit。

离线回归使用明确的游戏/策略替身，验证跨段持续、正常终止、累计预算、显式战斗恢复、真实决策计数、高低层 bootstrap、更新后的版本隔离、序列化恢复、恢复拒绝条件和奖励回收计时。它们不证明 Minecraft 执行正确、9B 容量足够或已经产生学习改善。

## 可选事件管理

生存配置可增加 `interrupts`，字段与 `configs/harness/interrupt-events.json` 一致。启用时两个训练角色都要求显式 `interrupt_policy`，可选 `interrupt_adapter`，使用独立冻结的战斗策略；不再把冻结 Task 隐式当成战斗策略。接口升级为 `survival-role-fragments-interrupt-v4`，记录触发/时限配置和策略身份，不能将旧接口 checkpoint 静默标成兼容。

HF 采样在受管理的线程中运行，取消信号在生成迭代边界检查，并等待实际工作线程退出。正在运行的 GPU 运算及 prefill 仍可能延迟取消；超出清理预算会拒绝继续运行，并等待旧生成收尾，外层超时或再次取消也不能跳过等待。未完成生成不进入 actor 数据；完成但未派发的正常候选会撤销，当前无效输出与事件同时到达时的异常分支仍待修复。已经执行的决策保留实际结果和回报。取消尝试仍消耗运行时间及采样种子，不虚增 Task 有效决策数。

世界冻结、监测停驻后才对接受的样本补齐 likelihood/value，并在行为版本未改变时完成评分；冻结角色的样本不进入当前 actor loss。被撤销的候选会恢复前一真实决策尚未闭合的回报区间，避免丢掉随后战斗的环境回报。管理器状态并入 harness continuation；失败状态只供诊断，不能直接续采。
