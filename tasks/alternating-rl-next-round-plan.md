# 下一轮 Task / Thinking 交替训练实施计划

记录日期：2026-11-14（UTC）。本文件保留此前七步计划的编号，并合并后续用户已确认的修订。来源为会话“分析 frozen-vllm rollout 问题 (2)”中“如果要开始下一轮交替训练，还需要做哪些工作？”的答复，以及当前会话的后续决定。

执行顺序：Step 1、2 之后先做 Step 4，再做 Step 3、5；这五步均已完成代码及对应离线检查。实现授权不包含启动训练、真实游戏 rollout、加载评审模型、远程部署、提交或推送。存在设计决策缺口时先询问，不补充未要求的需求或技能 curriculum。

最新评分目标：按实际进度给分，正式运行上限为 8 小时。训练采集不要求每段跑满 8 小时，运行预算耗尽本身不算策略失败。Step 4 已完成离线接口实现及针对性检查，包含用户确认的纯 Thinking 尾段规则；真实 reward model 及训练链路验收仍待后续步骤。

## Step 1：结构化成功条件与 state 判定器

状态：已实现；自动判定接在训练与冻结评估的 TaskLifecycle。普通 CLI 只支持创建条件校验及角色坐标转换。

- 创建 Task 时可附加 `success_conditions`：位置条件，或物品 ID、数量及可选附魔/耐久谓词；全部条件同时满足。
- Thinking、Task、Interrupt 统一使用世界坐标，目标创建时固定；导航不受字符地图半径和高度层限制，保留 range=1 及实际交互/拾取证据边界。
- 同一物品上的谓词需联合成立，物理槽位去重。已有物品也可以满足状态条件；是否创造新价值由评审决定。
- 判定为 `satisfied`、`unsatisfied`、`unknown`。未满足不等于任务失败。开放探索可省略条件或设为 null，不假设 API 提供结构/群系的实际位置。
- 任务结束原因与条件判定分开记录，结束记录冻结，后续观察不能改写归因。

实现入口：`harness/task_conditions.py`、`training/fragments.py`、`harness/model_coordinates.py`。

## Step 2：角色奖励定义及核算接口

状态：已实现核算与记录；Thinking 已有评分后接入 PPO 的路径，真实 reward model 尚待 Step 3。Task 仍使用原有训练奖励路径。

- 冻结 reward model 根据实际世界进度分配成果分数 `v_j`。同一分数可作为 Task 最终奖励，以及下发该任务的 Thinking 决策的成果奖励。
- 已实现新预算成本 `0.01*b_j_minutes + 0.01*u_j_minutes`，固定每分钟系数，保持此前 600 秒分母时的力度；不随运行上限改变。`b_j` 是 harness 接受的时间预算；正常主动返回时 `u_j=max(b_j-t_j,0)`，其他结束不扣未使用预算项。
- 沿用现有 GameClock：扣除优化暂停，包含现有 Interrupt 消耗。不新增固定超时罚分，不把 Thinking 的预算成本施加给 Task。
- 世界时限截断、基础设施故障均免除全部预算成本。
- 正里程碑奖励按原比例乘 50，最小为 1；末影珍珠由 0.1 改为 5。死亡及资源损失的既有数值未一并放大。
- 未完成进展可获过程奖励，所有 Task 共享整局上限 `0.5 * min(实际配置的正里程碑奖励)`，当前为 0.5；可少发或不发。无需绑定一个“对应的未来里程碑”。
- 用户已澄清：“下一个里程碑的一半”仍指所有正里程碑中最小奖励的一半，上限规则不变。
- 程序校验任务/证据映射、数值、池上限及重复贡献；不重复叠加原始进度奖励。无评审或缺分数须明确失败，不能静默用零奖励或启发式代替。
- 自动贡献证据目前覆盖库存历史最高数量的新增单位；原始起止观察和工具结果一并保存。这不等于探索价值只能由库存衡量。

实现入口：`training/task_rewards.py`、`harness/game_progress.py`。详细语义见 `docs/harness/survival-fragments.md` 的“结构化成功条件与奖励核算准备”。

## Step 3：接入冻结 reward model

状态：GPT-6.1 Sol / xhigh 已完成本步代码和针对性离线检查，包括用户确认的 API 保守估算路径；本步没有剩余设计决策。真实服务配置、兼容性和评分能力仍需运行前核验及后续验收。未授权真实模型/API 调用、游戏、训练或部署。

- 按此前讨论，以 Qwen3.5-35B-A3B 为待接入选择，固定具体版本、prompt、输入格式与奖励尺度；尚未加载或验收其评分能力。
- 每局整理原始目标、Thinking 决策、Task 执行证据、state 判定及原始进度，输出可映射到原始 Thinking 决策的分配。
- 接入 Step 2 的严格核算接口，钉住评审身份；评分失败不能静默成为零奖励。
- 先用已有轨迹检查真实贡献、无效重复与证据归因，无须设计技能 curriculum。
- 评审后端保留替换能力：本地模型服务和外部模型 API（例如 DeepSeek）使用统一证据、分配协议与校验。具体服务地址、checkpoint 和密钥不猜测；API 身份不伪装成本地 checkpoint 哈希，记录实际可得的供应商、模型/版本与配置来源。
- 评审暂不读取 agent 推理文本。仅投影实际决策、任务契约、条件、环境观察、工具结果、程序判定的无效原因和进度事件；原始训练轨迹完整保存。
- 探索首版不新增覆盖率、路径去重或兜圈检测。同一有效采集段内找到成果后，评审可以回溯分配给此前有贡献的 Thinking 决策；未找到成果的探索不给探索过程奖励，其他有证据的未完成进展仍遵循既有过程池。暂不跨采集段回溯。
- 评审窗口先用 128K，输入和预留输出合计受限。简单去重：固定字段投影；相同事实内容只存一次并引用，保留时间、顺序及 Task/decision 归属；连续相同事件可以合并次数及起止时间。不同内容保留，不做状态差分、地图增量、相似度合并或模型摘要。处理后仍超限则保存记录并明确停止评分，暂不分段。
- 模型输出格式/分配校验失败允许一次携带错误的修正请求，仍失败则保存输入输出并停止更新；不能反复采样挑高分，也不能以零或启发式替代评分。网络/服务错误与模型输出错误分开记录。

实现入口：`training/reward_scorer.py`（本地服务/API Chat Completions 后端）、`training/reward_evidence.py`（固定投影及相同事实引用）、`training/thinking_segments.py`（接入）。输出由客户端补入受信身份后交给原核算器。完整输入、prompt、请求、响应、usage 与校验失败写入 `reward-scorer-audit.json`，失败另写 `reward-error.json`，不更新参数。

计数方案：有匹配 tokenizer/chat template 时按本地模板计数；用户已允许无匹配 tokenizer 的 API 使用明确标注的保守估算。默认 131072 总窗口、8192 输出预留和 1024 输入余量；真实服务若返回 usage 则核对并记录偏差。本地模板计数不代表服务端隐藏包装的精确计数，估算也不宣称为准确值或严格上界。服务端超限时保存轨迹并停止评分，不分段、不自动删证据或扩大窗口。local_service checkpoint 哈希目前为部署配置声明，未核验运行中权重；API frozen 表示本项目不更新评审，供应商可变别名的版本并非由本项目保证。

已实现 `token_counting.mode=utf8_bytes_estimate`：按完整 messages 规范 JSON 的 UTF-8 字节数估算 token，再加 `extra_input_tokens`。API 未指定模式及 tokenizer 路径时默认使用它；显式选择 `local_tokenizer` 后缺少文件仍失败，不暗中更换计数方法。初始与修正请求分别计数；审计保留估算方法、字节数、`is_estimate=true` 和实际 usage 偏差。

验证记录：本步定向 64 项中 63 通过、1 因缺 torch 跳过；最终修改后 12 项 scorer CPU/loopback HTTP 检查全部通过。survival/alternating `validate` 与 `git diff --check` 通过。失败集成检查确认保留两次响应及错误并阻止更新。未调用真实模型/API，未验收实际评分能力或本地 tokenizer 与服务的兼容性；未运行真实游戏或梯度更新。

补齐估算路径后，必要定向检查 20 项中 19 通过、1 因缺 torch 跳过，其中 14 项 scorer 检查全部通过；API 配置只读展开及 `git diff --check` 通过。未新增真实 API、模型或游戏运行。

## Step 4：修改 Thinking 的采集与更新边界

状态：GPT-6.1 Sol / xhigh 已完成实现和定向离线检查。真实 reward model 接入属于 Step 3，真实游戏及梯度更新验收属于 Step 7。

当前确认的实现边界：

- 外部评审按 Thinking decision_id 分配成果奖励，合法的 Thinking→Interrupt 等无 Task 决策也可按贡献分配，共享原有奖励池，不增加额度；无 Task 就没有 Task 预算成本。无效输出与无效交接受程序判定的惩罚并保留 PPO 样本，不直接丢弃。已确认每次扣 0.1，每次已接受的 Thinking 决策最多扣一次；游戏故障、采集预算截断、被撤销生成不因此受罚。
- 用户已否定“运行预算耗尽或故障便整段不更新”。预算耗尽或游戏故障时记录受影响 Task，训练数据退回上一个 Task，使用此前有效轨迹；不是回滚游戏世界。受影响任务及尾部原始日志仍保留。
- 用户认为 reward model 分配的进度/过程奖励已代表该段采集奖励，不要求补足未观察到的 8 小时回报。以保留前缀为评分单元，末端 bootstrap 为零；沿用现有 PPO critic 和 GAE，不更换优化算法。

奖励数值及裁剪边界已确认并实现；没有新增训练或真实评审运行授权。采集结束时没有进行中的 Task，保留已接受的纯 Thinking 决策段（包含从未完成 Task、或最后完整 Task 后的无效输出），统一评分后训练，末端 bootstrap 为零。无 Task 就没有 Task 预算成本。有未完成、被预算或游戏故障截断的 Task 时仍退回上一个完整 Task，不能因为已写入截断结束记录而将其当作纯 Thinking 尾段。评分前缀在关闭游戏前冻结，关闭时追加的事件只留在原始记录。

- 将 Thinking 阶段从“采满一个 fragment 即更新”改为“同一策略版本采完本次轨迹段 → 确定有效前缀（含符合上述规则的纯 Thinking 段）→ 统一评分 → 再更新 Thinking”；不要求每次采集完整 8 小时。
- 中途可以分片保存和补齐行为概率/value，但不改变行为策略版本，不先用旧环境奖励更新后补评分。
- 保存被接受的原始输出、token、行为概率/value、策略版本，以及决策与任务分配映射。末尾决策、尚未结束的任务、世界时限结束均须显式处理，不能悄悄丢弃。
- 外部核算结果在 PPO targets 计算前映射到正确的 Thinking transition，并同步轨迹总奖励。保留原始环境证据，不能把环境奖励再加一遍。
- 跨保存分片合并计算现有 GAE，不在每个保存分片处截断 credit；尾部按已确认的 Task 回退规则处理，保留前缀末端 bootstrap 为零，不伪造评分。
- 本轮提供与 Step 3 的调用/数据接口及缺失评分时的明确停止行为，不实现真实 reward model，不用测试替身声称训练闭环可用。
- Task 阶段保留已有分片更新路径。本步不擅自接入 Task 的整局终奖，不改变 Task/Interrupt 行为、窗口或 SFT 初始化；奖励核算仅按本次明确的固定预算系数和无效决策惩罚修订。
- 只做验证该边界所需的针对性离线检查；真实采集、评审、梯度更新验收属于 Step 7。

验证记录：主体实现的 `python -B -m unittest tests.test_thinking_segments tests.test_task_conditions_rewards tests.test_survival_fragments tests.test_alternating_training tests.test_harness` 共 69 项，66 通过、3 因缺 torch/httpx 跳过；survival/alternating `validate` 通过。补齐纯 Thinking 尾段后，定向运行 `tests.test_thinking_segments`、`tests.test_task_conditions_rewards`、`tests.test_survival_fragments`，46 项全部通过；`git diff --check` 通过。使用明确的 CPU fixtures，未运行真实评审、游戏或梯度更新。旧 `training/thinking.py` 保持原样，新段逻辑位于 `training/thinking_segments.py`。

## Step 5：SFT checkpoint 到 RL 的初始化

状态：GPT-6.1 Sol / xhigh 已完成代码及针对性离线检查；真实远程 checkpoint 身份、权重加载和梯度更新仍待 Step 6/7。

- Task 使用独立的 `initial_actor_checkpoint`，交替配置对应 `roles.task.initial_actor_checkpoint`；与 PPO `initial_checkpoint` / `roles.task.checkpoint` 互斥。仅导入 SFT actor，新建零初始化 PPO critic 与空 optimizer，PPO 策略版本从 0 开始，不恢复 SFT optimizer、RNG 或更新计数。
- 按用户后续要求，移除权重加载的格式、接口、身份、文件哈希及重复 tensor keys/shape 预检，直接加载指定 actor 并记录来源。允许 SFT 与 RL 的采样配置不同，保留双方配置，不擅自调整训练窗口。
- manifest、policy metadata 和 PPO checkpoint 记录来源路径、manifest/actor 哈希、SFT 源版本和接口；后续轮次从各角色自身 PPO checkpoint 接续 actor、critic、optimizer 和策略版本，并保留 `actor_origin`，不再读取旧 SFT 文件。
- 初始化协议和当前奖励/成功条件/Thinking 采集与评审协议进入接口身份；一次性 SFT 来源不进入角色接口哈希，避免阻断下一轮自身 PPO 续训。冻结评估拒绝仍携带一次性 SFT 初始化字段的配置，调度器生成评估配置时清除该字段并使用刚完成的 PPO checkpoint。
- 此前 Task checkpoint 为远程 `/workspace/aimc/runs/local-map-sft-20261114T093100Z/workspace/runs/diagnostic/sft/checkpoint-0034`；使用前重新核验实际文件与身份。

实现入口：`training/checkpoint.py`、`training/policy.py`、`training/survival.py`、`training/alternating.py`。配置示例及边界见 `docs/harness/survival-fragments.md`。

最终定向检查 `tests.test_sft_ppo_initialization`、`tests.test_alternating_training`、`tests.test_survival_fragments`、`tests.test_survival_eval` 共 43 项：42 通过、1 因缺 torch 跳过；新增 7 项全部通过。survival/alternating `validate` 与 `git diff --check` 通过。导入路径检查使用明确的 torch/PEFT/safetensors 依赖替身，不代表真实模型权重加载或训练验收。未启动模型、游戏、训练或远程操作。

## Step 6：固定下一轮配置与部署方式

状态：配置与资源安排仍在核验；用户已单独授权一次手动游戏采集、并行下载 35B-A3B、采集后手动评审，尚未启动正式交替训练。

- 用户已确认训练上下文以 128K（131072 token）为目标，评审先使用 Qwen3.5-35B-A3B；实际长序列前向、行为评分和反向显存可行性仍需验证，不能静默降低窗口。
- 用户已确认先试游戏采集 10 分钟（600 秒）；模型加载、外部评审和 PPO 更新另计，不把总进程墙钟上限设为 600 秒。沿用现有 GameClock 的采集活跃时间语义，包含采集中的模型推理和工具执行，扣除优化暂停。各角色采集安排及进程总时限需在具体试跑配置中明确。
- 固定起始 checkpoint、轮数、各阶段采集量和时间、奖励配置，以及评审模型与训练模型的 GPU 调度。
- 检查预设 checkpoint 是否仍为 null，防止意外从底座开始。
- 按用户偏好通过 Git 同步确定版本；实际执行前核验远程模型、checkpoint、GPU 与端口状态。

本次只读预检（2026-11-14）：通过已有端口 `36575` 和先前保存的主机密钥连接成功。容器仅开放 `/dev/dri/card1`、`renderD128`；该卡显存约 48 GiB，检查时 GPU busy 为 0。sysfs 可见其他宿主机卡不代表容器可以使用它们。项目模型目录仅有 Qwen3.5 的 0.8B/2B/4B/9B，所查常用模型缓存中未找到 35B-A3B；SFT checkpoint-0034 的 adapter 目录存在，但本次未完成文件哈希核验。Qwen 评审的独立服务或同卡量化与换入换出安排仍待决定；未下载模型、启动评审或训练。

用户随后选择手动分时执行：先跑一次 600 秒真实游戏采集，同时下载 `Qwen/Qwen3.5-35B-A3B`；采集后释放策略模型，再手动评审。记录目录 `runs/manual-rollout-reward-20261114T180729Z`，源码以独立 Git 快照同步。此次全部策略冻结，不执行 PPO 更新，不将冻结采集声称为 128K 训练验收。已核验 Task SFT adapter SHA-256 `fd2f541d022ac76c3abfac219ac5f4eafaf542d44a067176c77e0e18216a99cd`、版本 34，以及 Interrupt adapter SHA-256 `8e68c69bf60341afb1fa0e49ec642abe365ba959ebf4f4819ac0905292227d9c`、版本 64。评审固定官方 BF16 revision `59d61f3ce65a6d9863b86d2e96597125219dc754`，权重超过单卡容量，拟采用现有 vLLM CPU offload；实际运行结果以该记录目录为准。

本次手动试跑未完成：首条 rollout 在活跃游戏时间 475.31 秒发生游戏 HTTP 服务关闭，保留了原始轨迹，未满 600 秒。用户确认未手动停止进程并授权恢复；续传与第二次采集随后明确报 `OSError: [Errno 122] Disk quota exceeded` / curl 写入失败。底层 `df` 的空余容量不能代表容器可写配额。35B 已保存约 39.38 GB，6/14 权重分片校验完成，尚未完成下载或运行真实评审；没有 PPO 更新。故障后核验本次自有作业均已退出，GPU 显存约 51 MB。证据见 `runs/manual-rollout-reward-20261114T180729Z/evidence-at-failure`、`quota-failure` 和 `run-status.json`。等待用户增加配额、提供新存储或指定可清理范围；未删除已有模型、checkpoint 或实验。

## Step 7：验证最小完整训练链路，再进入正式交替

状态：待前述准备完成及运行授权。

- 验证成功判定、评审分配到原始 Thinking 决策的映射，以及一次真实采集、评分、PPO 更新和 checkpoint 保存。
- 确认只更新当前角色，另一角色、Interrupt 和 reward model 保持冻结。
- 之后沿用 Task → Thinking → 冻结评估的交替顺序。
- 以真实任务完成与资源进展验收，裁判分数仅作为诊断；离线替身测试不等于真实游戏能力或学习效果。
