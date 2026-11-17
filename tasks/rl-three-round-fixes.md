# 三轮 RL 修复 checklist

状态：A–H 已完成当前离线验收及本轮审核修复；I–K 已诊断，但原场景证据不足，保留未勾选。只有 A、B 的集成验证存在依赖，其余项目可单独执行。本文件不启动真实评分、游戏、训练或部署。

审计依据：[三轮数据](../runs/early-strategy-rl-fresh-20261116T185301Z-continued-20261116T202320Z/evidence/three-round-audit.json)。

## 已确定的修复

- [x] **A. reward 只读取 Thinking 边界状态。**

  入口：`training/reward_evidence.py`、`training/reward_scorer.py`、`training/thinking_segments.py`、`training/task_rewards.py`。

  逻辑：
  1. 按现有有效前缀选择 N 条已接受的 Thinking 决策。S_i 取第 i 条决策的 `observation_before`；S_N 取前缀冻结时的 `final_observation`。被撤销生成、被排除尾部和关闭世界后的记录不参与评分。
  2. 状态字段取现有 `OBSERVATION_FIELDS`，去掉墙钟时间，使用已记录的游戏活跃秒数。附加同一边界记录的累计死亡数、已完成奖励里程碑、实际 advancement 集合及其 ready 状态；不复制 `global_progress` 的 events、reward、recovery 或配置。数值展示最多两位小数，实体沿用现有压缩规则。
  3. 缺少整份观察时状态为 unknown；缺少字段或数据源未就绪时字段为 null。零和空集合只能来自实际记录。历史最终值不得回填早先边界；新采集同步保存边界状态和累计字段。
  4. 请求只含总目标、既有评分规则和池上限、`states=[S_0,…,S_N]`、`intervals`。区间 i 只含编号 i 和状态索引 i、i+1。每个状态只发送一次，原始 decision ID 映射留在程序内。
  5. 不发送 Task 内容、动作、工具结果、错误诊断、成功条件报告、中间观察、事件、差分、摘要、evidence/contribution ID 或原始日志引用。删除旧输入路径及对应评分指令，不增加贡献归一化机制。
  6. 模型为每个区间返回一条非负成果分配，映射到同编号 Thinking 决策；缺失或重复编号报评分错误。保留既有里程碑/过程奖励尺度与池上限。原始日志继续保存，评分协议记录新版本。

  验收：直接检查最终 API messages；N 条决策对应 N 个区间和 N+1 个状态。固定边界状态及评分配置，改变 Task 文本、工具日志或中间观察，请求必须完全相同。覆盖终止状态、未知字段和无效评分；不覆盖历史评分产物。

  执行结果：本轮协议为 `thinking-boundary-states-v2` / `frozen-thinking-boundary-chat-json-v3`。最终 API messages 仍只含目标、池、N+1 状态和 N 区间；机器组件/标签元数据不进入请求。新增已取得池约束：仅边界累计事实证明的本段新增里程碑开放，初始已有或初始未知不得重奖；空进展分配 kill_dragon=15 被拒绝。Task/事件/中间轨迹不回流模型。

- [x] **B. 将死亡扣分接入 Thinking 的 PPO 奖励。**

  入口：`training/task_rewards.py`、`training/thinking_segments.py`。

  逻辑：对有效前缀中每条 `kind=death, component=base` 事件扣 0.05，按采集顺序归属当时已接受的 Thinking 决策，每条事件只计一次。没有对应决策的前置事件不归给后续决策；被排除尾部不计分。只接入该死亡项，不相加原环境总奖励。模型分配非负成果分，程序另算死亡、预算和无效决策成本。

  验收：两次死亡扣 0.10；重复处理同一事件不多扣；里程碑不重复相加；最终 PPO transition 与 accounting 一致。与 A 集成后，死亡事件详情仍不进入模型请求。

  执行结果：按接受时间 ledger 与事件发生时间归属死亡，去重和 -0.05 不变；HTTP 时钟用请求往返界定偏移区间，缺时间、无效时间或跨接受边界直接报错，禁止静默漏扣。覆盖生成期间死亡、延迟轮询、远端时钟、撤销、快照恢复和世界截止；前置死亡不归给后来决策。快照恢复必须含接受时间账本；计分记录必须含 owner 字段，非空 owner 必须属于保留决策。只有明确发生在首个已接受决策之前的事件可用 owner=null。

- [x] **C. 仅调整未使用预算的系数。**

  在下一次实验配置中设置 `allocated_budget_per_minute=0.01`、`unused_budget_per_minute=0`。保留原公式、配置字段、豁免条件、未使用秒数及成本记录；不修改全局默认值。

  验收：零系数时只扣申请成本；恢复非零系数后仍按原公式计费。正常早返、预算耗尽、死亡、世界截止和故障的豁免行为保持不变。

  执行结果：仅把下一次 `configs/rl/survival-thinking-vllm-deepseek.json` 的 unused 系数设为 0，allocated 仍为 0.01；全局默认仍均为 0.01。测试覆盖恢复非零公式、unused 秒数和 returned/budget/death/world/infrastructure 成本豁免。该配置中的 attention/GEMM 变动来自并行推理优化，非本任务。

- [x] **D. 区分生成限制与模型输出错误。**

  入口：`training/fragments.py`、`training/vllm_policy.py`、`training/survival_eval.py`。

  逻辑：按 finish reason 区分正常结束、生成超时、token 截断、世界截止、故障和生成撤销。超时/截断导致的不完整调用记为 generation limit，不执行、不扣无效决策分；正常结束的非法输出仍扣分，每条决策最多一次。输出已完整合法且未被撤销时，按正常调用处理。15 分钟后不接纳新动作，截止前已接纳的 Thinking/Task 动作允许执行完毕。保存 normalized 与 engine finish reason。

  验收：覆盖完整调用、正常结束的非法输出、超时不完整、token 截断、撤销和世界截止；训练与冻结评估的分类相同。

  执行结果：训练/冻结评估共享 `training/generation.py`。不完整超时/截断无 invalid 扣分，完整调用继续处理，撤销/故障不派发；零 token 的限制记录保留在原始生成日志，不构造不可训练的空 token 决策。保存 normalized 与 engine finish reason。原生采集与冻结评估均在世界截止后停止接纳新动作、允许已开始动作收尾，独立总期限仍生效。覆盖错误分类、撤销、完整调用、110 秒超时、900 秒边界及冻结评估故障传播。

- [x] **E. 成功条件支持 Minecraft 物品谓词。**

  入口：`harness/task_conditions.py`、服务端物品状态接口、Thinking/Task schema 与提示词。

  逻辑：按 Minecraft Java 1.21.11 的原生物品谓词定义实现物品/标签和组件匹配，不把 `log` 等文本猜测为标签。数量条件统计所有匹配物品栈的总数；同栈约束联合判定，物理槽位只计一次。兼容现有精确 ID 条件。无效谓词返回校验错误；数据完整且不匹配为 unsatisfied；数据不足为 unknown；省略条件仍为 unknown。保留其他可空字段和省略 y 的契约。

  验收：对照原生语义检查 ID、标签、组件、多栈计数、未知数据及旧条件兼容；测试行为，不测试提示词字句。

  执行结果：改用已安装 1.21.11 JAR 的原生 JSON codec 和组件匹配器，移除非空子谓词白名单/手写近似；原生可空字段、范围、资源 ID、书本、药水、附魔、trim、同栈/多栈均有离线行为检查。机器数据与展示分开，真实序列化 36 栈观察由复现时 136011 字符降至 3773；三角色及最终 API messages 无机器元数据，原始判定仍完整。无效标签交接反馈，晚就绪错误返回 Thinking；已标记未解码数据、未绑定注册表保持 unknown。codec 缺失、编译/运行失败和已声明完整组件的解码错误直接报错并保留诊断；不再使用正则、未校验条件或 unknown 降级。条件结构在交接入口统一校验一次，后续只按观察重算条件和标签成员。未增加命令动作接口；未证明所有网络组件补丁解码或真实游戏效果。

- [x] **F. 删除强制偏向短预算的提示。**

  入口：`configs/harness/prompts/thinking.txt`。删除要求选择 short budget 的指令；保留模型填写预算、未填写使用默认值、控制器限制上限的规则。不给动作示例，不修改预算默认值或上限。

  验收：提示与 schema 一致；预算接受和省略行为不变。

  执行结果：已移除强制 short budget 的指令，保留正整数预算、缺省和控制器 clamping。未增加动作示例；预算行为由现有契约测试验证，没有新增检查提示词字句的测试。

- [x] **G. 修复训练后的冻结评估入口。**

  入口：实际实验启动脚本、`training/vllm_thinking.py`、`training/survival_eval.py`。

  逻辑：`split=eval` 使用冻结评估入口并加载最后保存的 checkpoint，不进入 PPO 更新。运行结果分别记录训练和评估状态；评估失败不得标为成功。

  验收：从启动脚本生成的配置执行到评估入口的离线集成检查，验证 checkpoint 路径、角色冻结和失败状态传播。

  执行结果：新增可复用 `scripts.experiments.thinking_experiment` 启动器；旧 `training.vllm_thinking collect` 接收 eval split 时也转入冻结入口。使用最后已保存 checkpoint 的 Thinking actor，所有角色冻结，不进入 PPO。离线集成从实际配置/启动器到冻结入口检查路径与模式，并覆盖评估失败、训练启动失败及状态传播。历史 launch/evaluation 配置保持原样。未运行真实评估。

## 指标汇总

- [x] **H. 从现有记录导出每世界、每轮 metrics。**

  字段：行为策略版本、更新后版本、seed；各里程碑是否到达及首次到达时间；死亡数；奖励分项；Task 结束原因及条件状态；各角色生成耗时 p50/p95、超时/截断/格式错误数；工具失败原因；原始/保留决策数；评分输入 tokens；采集、评分、更新、评估状态。

  逻辑：复用现有事件与导出代码。比例同时输出分子、分母；没有数据用 null。原始错误标签和修正后的分类分别保留。累计获得与最终持有分别统计，不用奖励总分代替游戏进度。

  验收：回填三轮可从记录计算的字段，核对 24 世界、148/171 条决策、53 次死亡、73/84 次任务预算截止、22/66 次生成限制误分类及 v24 评估失败。缺失字段保持 null，不重跑实验补数。

  执行结果：已重导出并断言核对 24 世界、148/171 决策、53 死亡、73/84 Task 预算截止、22/66 误分类、v24 评估失败。缺失字段仍为 null，历史评分未重跑。

## 故障诊断（选择对应故障后执行）

- [ ] **I. 采集与寻路。** 从失败轨迹复现接近目标、挖掘、拾取三个阶段；定位到代码错误后修复。验收实际库存增量、部分成功只计一次及失败阶段；不能用到达目标代替拾取成功。未复现则记录结论，不修改实现。

  执行结果：已检查 33 个 collect_blocks 保存案例并导出阶段/部分拾取记录；现有 CPU 测试覆盖接近失败、已挖未拾取、部分获得只计一次。原始世界/完整空间轨迹不在保存投影中，无法重放原场景接近→挖掘→拾取，所以完整验收不勾选。本项未修改采集/寻路实现。

- [ ] **J. 死亡与恢复。** 复现死亡/断线后复活或重连、刷新观察、撤销旧动作及恢复模式；修复复现出的状态错误。分别记录恢复任务是否发起、是否执行、实际拿回多少物品，不能把复活成功记成物品恢复成功。

  执行结果：更正：经真实 `AgentEvents→pos()→GameClient→clean` 路径，高精度注入所称舍入问题未复现，旧修复/测试已撤销；真实生命变化撤销测试通过。历史 stale_coordinate_frame 根因仍未定位，恢复任务/取回数量证据不足，不把复活当作回收成功。

- [ ] **K. 战斗响应。** 对齐首次受伤、取消旧生成、Interrupt 开始生成、首个动作执行及其结果的时间。分别计算排队、生成、工具执行耗时；修复重复等待或撤销失效。观察调用不计为防御动作，模型生成耗时不归类为 harness 错误。

  执行结果：按同一 Interrupt ID、接纳标记、生成模式和退出/下次进入边界绑定动作/生成；R1/world6 在 19:27:43.362 的攻击仅归 Interrupt 3，Interrupt 2 首动作/成功动作均为 null。18 段重导出，首次受伤缺证据仍为 null；未复现额外等待/撤销错误，不声称原场景战斗验收。


## 本轮验证与产物（2026-11-17，离线）

- 基线：HEAD `cf56652`，工作区副本 `/tmp/aimc-rl-fixes-followup-baseline-cjgubbuk/`。本轮未更改推理优化、非 eager 设置、预算系数或权重加载规则。
- 先复现：`tests.test_rl_followup` 的初次运行得到 3 failures / 1 error，覆盖观察膨胀、无效标签崩溃、未取得奖励及死亡 owner 时序；保存复现日志。真实审计另复现跨 Interrupt 归属。
- Python：`/tmp/aimc-harness-venv/bin/python -B -m unittest -v tests.test_rl_followup tests.test_reward_scorer tests.test_task_conditions_rewards tests.test_thinking_segments tests.test_survival_eval tests.test_survival_fragments tests.test_vllm_thinking tests.test_model_coordinates tests.test_presentation tests.test_world_contract tests.test_game_tool_interface tests.test_interrupt_manager tests.test_game_recovery tests.test_generation_outcomes tests.test_three_round_metrics tests.test_vllm_performance`：184 项，183 通过、1 因缺少训练运行时跳过。
- TypeScript：`npm test` 87 项通过；`node tests/item-predicates.test.ts` 通过；`node node_modules/typescript/bin/tsc --noEmit`、Python compileall、`git diff --check` 通过。Java codec 在这些离线测试中实际编译/执行；只初始化数据注册表。
- 重导出：`python3 -B -m scripts.experiments.rl_three_round_metrics --audit runs/early-strategy-rl-fresh-20261116T185301Z-continued-20261116T202320Z/evidence/three-round-audit.json --output runs/offline-three-round-fixes-20261117/metrics.json --diagnostics runs/offline-three-round-fixes-20261117/diagnostics.json`，所有原验收总数不变。
- [本轮改动清单、复现及测试记录](../runs/offline-three-round-followup-20261117/review.json)；[观察大小](../runs/offline-three-round-followup-20261117/observation-sizes.json)；[metrics](../runs/offline-three-round-fixes-20261117/metrics.json)；[diagnostics](../runs/offline-three-round-fixes-20261117/diagnostics.json)。前轮 review.json 为旧快照，最新改动归属以本轮记录为准。

- 2026-11-17 防御式编程清理：删除 codec 静默降级、组件解码吞异常、死亡归属丢失时漏扣、harness 通用异常转模型反馈，以及重复的条件结构校验。两批离线回归分别通过 143、89 项，去重为 193 项；覆盖原生编译/组件解码故障传播、一次交接只校验一次、输入纠错、死亡账本、Task 返回、Interrupt 恢复、冻结评估和奖励请求。日志：`/tmp/aimc-remove-defensive-final-tests.log`、`/tmp/aimc-remove-defensive-integration-tests.log`。Python 语法检查和 `git diff --check` 通过；未启动真实模型、API、游戏或训练，未提交。I–K 仍未完成。

- 2026-11-17 P2 修复：沿用共享资产定位，并覆盖显式 `AIMC_MINECRAFT_ASSETS` 与共享 Java 路径两种安装。世界启动前异步预热 codec；运行时交接校验、观察和 Thinking 返回状态判断移出事件循环。实测冷启动 3.472 秒期间，20ms 定时器在 20.8ms 触发。两批离线回归 160 + 58 = 218 项通过，覆盖 8 个并发初始化仅编译一次、Interrupt 轮询与交接顺序、取消不写入迟到结果及既有协议。日志：`/tmp/aimc-p2-first-tests.log`、`/tmp/aimc-p2-contract-tests.log`。未启动真实模型、API、游戏或训练，未提交。
- 未读取密钥，未创建环境，未提交/推送/部署或启动真实模型、外部评分、Minecraft 世界、rollout、RL。I–K 的缺失证据未通过重跑游戏补齐。
