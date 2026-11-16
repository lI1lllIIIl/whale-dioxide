# 世界坐标工具契约

当前契约为 `world-xyz-v6`。HTTP harness、主线 Task/Thinking 训练及冻结评估（HF、vLLM、API）共用 `harness/model_coordinates.py`。Thinking、Task、Interrupt 的观察、位置工具参数/返回、历史、记忆和结构化交接均使用绝对世界坐标；模型边界不再平移位置。`state.position` 是 `state.dimension` 中报告的自身位置，保留原精度，不再额外提供另一套 `global_position`。

## 查找和操作

先用准确 registry 名称调用 `find_blocks`，复制返回的方块 `position` 到 `inspect_block`、`dig_block` 或交互工具。`dig_block`、`collect_blocks` 和方块交互工具自行处理接近；方块坐标不能当作玩家脚下站位传给 `navigate`。例如玩家在 `(48,100,0)`，查询返回 `(50,100,-2)`，工具直接执行 `(50,100,-2)`，不能再加玩家原点。附近名称来自 `nearby_blocks.names`；字符 `木`、`石` 等只是类别，不能当作 registry 名称。

导航允许整数 xz 或 xyz；挖掘、方块检查、放置和交互等工具仍要求完整整数 xyz，瞄准工具要求完整 xyz 并允许有限小数。继承的规划目标和位置条件可使用 xz（高度未知）或 `target_position=null`（无固定目的地）；xz 目标可直接用于水平导航，其他位置工具仍需补充实际观察到的高度。`place_block.reference_position` 是世界位置，`face` 是方向；距离、位移、速度向量、朝向和地图 `dy` 是非位置字段，不做平移。实体 ID 仍按工具原有方式使用。

字符 `local_map` 保留作环境参考，其 `origin` 是绝对世界方块位置，`dy` 是相对层偏移。模型不依赖字符行列计算操作目标。图例、未知/未加载语义保持原样；字符和附近查询都不证明通行性、安全性或可采掘性。

## 导航与失败证据

`navigate` 接受世界 `position:{x,z}` 或 `position:{x,y,z}`，各轴仍为整数。目标描述玩家脚下站位；提供 y 时使用三维站位目标；省略 y 时使用底层已有的 `GoalNearXZ`，最终高度不受约束，也不保证地表或特定楼层。缺省 y 原样传给 API，不补当前高度，不能传 y=null。路线由现有寻路器处理，固定 `range=1`，模型不能提供 range。目标可以在字符地图半径之外、未列出的高度层，或在没有字符地图的观察中；不再产生地图限制型 `target_outside_map` / `navigation_map_unavailable`。坐标有效性和既有执行时间预算仍检查。

返回保留实际位置、`already_within_range`、实际起终点位移 `moved_distance`、`distance_to_target`；步行目标距离使用寻路器对应的取整格点，省略 y 时只计算水平距离；实际位移仍是三维起终点距离。水平目标失败证据保留 xz 并标明高度不限，不补造目标高度或声称已检查目标地形。移动失败也保留起终点、维度和这些测量值，换维度时不可比较的距离为 null。原失败代码/消息保留，超时不等于已证明无路。路径失败采样只是失败后的环境证据，不是完整可达性判断。

到达 range=1 不证明已满足挖掘/交互条件，也不证明采集成功；省略 y 的水平到达同样不能证明高处或低处方块可达。实际挖掘、交互和库存增量分别提供证据。`collect_blocks` 在既有时间预算及至多 32 个候选内逐一尝试，跳过可恢复的候选路径、距离、目标状态或拾取失败；成功和候选耗尽的 `insufficient_drops` 均以 `candidate_failures` 保留每个原始错误代码、详情及未完成阶段。取消、死亡、超时和传输故障立即传播。采集保留已确认的 `gained`、`blocks_dug`，每次部分成功只合并一次，不回溯补造迟到收益。接近方块从实际眼睛位置检查 4 格内可见面；寻路候选以脚下格点中心加眼高进行同样检查。此阶段没有新增 `goal=dig/interact`、可达性分类器或探索工具。

## 维度和交接

每次决策在生成前复制当前 `dimension` 和 `last_death`，工具派发前核对当前维度、死亡记录、alive/ready。换维度、死亡或尚未就绪返回 `stale_coordinate_frame`，不执行旧动作；旧契约的决策绑定同样拒绝。同维度移动不改变目标，不依赖地图原点或地图配置。

位置保留所属维度，其他维度的位置仍显示原始数值及原维度，供规划和历史使用；不能作为当前维度的操作目标。工具位置隐含绑定本次观察维度。Thinking→Task 使用完整 JSON Schema 描述的 `payload` 对象，只要求非空的 `overall_goal` 和 `subgoal`。其余字段可省略：空 `target_position`（null 或 {}）表示无固定目标；空 `dimension`（null 或空串）从本次观察补齐；空成功条件（null 或 []）保持 unknown；空附魔和耐久条件不增加约束；空预算沿用控制器上限，部分预算仅覆盖对应上限。字符串列表字段接受 null 或 []，指导文本接受 null 或空串。非空条件、坐标、未知字段及正整数预算仍按类型和语义校验。派发时转换为既有内部字符串信封，兼容旧 JSON 字符串交接。移动和跨模式交接均不重新投影目标。旧的 `position_ref` 引用不进入新契约。

## 版本、训练与历史证据

主线接口为 `survival-role-fragments-world-v7`，自动中断版本为 `survival-role-fragments-interrupt-world-v7`；Thinking 另有其既有 prefix 后缀。checkpoint 和运行记录保存坐标契约、模型接口指纹、角色提示词与工具 schema，作为来源信息。权重按配置直接交给 HF/PEFT 或 vLLM 加载，不按接口版本、模型身份、文件哈希或重复的张量检查拒绝加载。完整 PPO 训练状态恢复仍使用其独立的配置、optimizer 和轨迹协议。

冻结评估可以在当前世界坐标接口下运行已有 adapter；训练来源和当前运行接口分别记录，不改写旧 checkpoint。

历史名称 `scripts/experiments/local_map_sft.py` 保留，但新合成样本训练直接复制查询返回的世界位置，含负坐标、移动后固定目标、超出字符地图的目标和多候选反馈；不再训练字符索引到局部工具参数。数据逐条记录 `coordinate_version`，SFT interface/checkpoint 同样记录世界契约，旧数据仍按其原始坐标契约解释。损失仍只监督完整 xyz 数值 token，推理开关、生成限制、指标含义和预算保持原设置。合成诊断不代表真实游戏能力。

新日志使用 `harness_model_request_world` / `harness_model_response_world`，标记 `coordinate_space=world` 和 `coordinate_version=world-xyz-v6`。训练/评估原始采样保存在 `generation.sample`，派发副本仅增加私有生命/维度绑定。奖励证据传递采集时记录的坐标契约；旧证据未记录契约时标记 unrecorded，不套用当前版本。

旧 rollout 只能按其归档配置、源码及当时的坐标版本解释：v4 的 Thinking 是 world，Task/Interrupt 是 observation-local，而内部派发记录是 world。`CoordinateFrame` 仅保留为历史局部坐标算术辅助，不被当前模型/训练接线使用。不要用新边界重新解释或重放旧模型输出。此前 world-xyz-v5 仍要求导航提供 y；v6 放开导航 y 为可选，改变坐标契约和共享模型接口指纹，已有权重加载后按当前运行接口执行。

离线验收覆盖全位置工具、模型历史/容器记忆、三角色交接、自动中断、维度/死亡保护、查询结果原样派发、非地图内导航、失败测量、历史证据保留与 bootstrap 请求一致性。未启动真实 Minecraft、模型推理、训练或 rollout；离线通过不证明真实采集或游戏任务成功。
