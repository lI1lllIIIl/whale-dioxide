# 世界坐标工具契约

当前契约为 `world-xyz-v6`。HTTP harness、主线 Task/Thinking 训练及冻结评估（HF、vLLM、API）共用 `harness/model_coordinates.py`。Thinking、Task、Interrupt 的观察、位置工具参数/返回、历史、记忆和结构化交接均使用绝对世界坐标；模型边界不再平移位置。`state.position` 是 `state.dimension` 中报告的自身位置，保留原精度，不再额外提供另一套 `global_position`。

## 查找和操作

先用准确 registry 名称调用 `find_blocks`，复制返回的 `position` 到 `navigate`、`inspect_block`、`dig_block` 或交互工具。例如玩家在 `(48,100,0)`，查询返回 `(50,100,-2)`，工具直接执行 `(50,100,-2)`，不能再加玩家原点。附近名称来自 `nearby_blocks.names`；字符 `木`、`石` 等只是类别，不能当作 registry 名称。

导航允许整数 xz 或 xyz；挖掘、方块检查、放置和交互等工具仍要求完整整数 xyz，瞄准工具要求完整 xyz 并允许有限小数。继承的规划目标和位置条件可使用 xz（高度未知）或 `target_position=null`（无固定目的地）；xz 目标可直接用于水平导航，其他位置工具仍需补充实际观察到的高度。`place_block.reference_position` 是世界位置，`face` 是方向；距离、位移、速度向量、朝向和地图 `dy` 是非位置字段，不做平移。实体 ID 仍按工具原有方式使用。

字符 `local_map` 保留作环境参考，其 `origin` 是绝对世界方块位置，`dy` 是相对层偏移。模型不依赖字符行列计算操作目标。图例、未知/未加载语义保持原样；字符和附近查询都不证明通行性、安全性或可采掘性。

## 导航与失败证据

`navigate` 接受世界 `position:{x,z}` 或 `position:{x,y,z}`，各轴仍为整数。提供 y 时使用三维目标；省略 y 时使用底层已有的 `GoalNearXZ`，最终高度不受约束，也不保证地表或特定楼层。缺省 y 原样传给 API，不补当前高度，不能传 y=null。路线由现有寻路器处理，固定 `range=1`，模型不能提供 range。目标可以在字符地图半径之外、未列出的高度层，或在没有字符地图的观察中；不再产生地图限制型 `target_outside_map` / `navigation_map_unavailable`。坐标有效性和既有执行时间预算仍检查。

返回保留实际位置、`already_within_range`、实际起终点位移 `moved_distance`、`distance_to_target`；步行目标距离使用寻路器对应的取整格点，省略 y 时只计算水平距离；实际位移仍是三维起终点距离。水平目标失败证据保留 xz 并标明高度不限，不补造目标高度或声称已检查目标地形。移动失败也保留起终点、维度和这些测量值，换维度时不可比较的距离为 null。原失败代码/消息保留，超时不等于已证明无路。路径失败采样只是失败后的环境证据，不是完整可达性判断。

到达 range=1 不证明已满足挖掘/交互条件，也不证明采集成功。实际挖掘、交互和库存增量分别提供证据。采集失败保留已确认的 `gained`、`blocks_dug` 和未完成阶段，不补造迟到收益。此阶段没有新增 `goal=dig/interact`、可达性分类器或探索工具。

## 维度和交接

每次决策在生成前复制当前 `dimension` 和 `last_death`，工具派发前核对当前维度、死亡记录、alive/ready。换维度、死亡或尚未就绪返回 `stale_coordinate_frame`，不执行旧动作；旧契约的决策绑定同样拒绝。同维度移动不改变目标，不依赖地图原点或地图配置。

位置保留所属维度，其他维度的位置仍显示原始数值及原维度，供规划和历史使用；不能作为当前维度的操作目标。工具位置隐含绑定本次观察维度。Thinking→Task 的严格 JSON 契约仍要求 `overall_goal`、`subgoal`、`target_position`、`dimension`、`success_conditions`、`return_conditions`、`confirmed_facts`、`next_action`、`fallback`、`budget`。移动和跨模式交接均不重新投影目标。旧的 `position_ref` 引用不进入新契约。

## 版本、训练与历史证据

主线接口升级为 `survival-role-fragments-world-v7`，自动中断版本为 `survival-role-fragments-interrupt-world-v7`；Thinking 另有其既有 prefix 后缀。坐标契约、共享模型接口指纹、角色提示词与工具 schema 都参与接口身份。新 checkpoint 记录 `coordinates` 和 `model_interface_sha256`。续训、阶段初始化、冻结 peer、SFT actor 导入以及 HF/vLLM 评估均核对接口；旧记录缺失或不匹配时拒绝，不能仅凭模型权重身份相同跳过检查。原有完整 PPO 配置、角色接口、状态文件及 optimizer 校验继续生效。

现有预设若仍选择旧契约的 Interrupt adapter，会在预检时报错。此次不替换预设所选权重，不启动或调整已有实验。需要新运行时应明确选择已验证兼容的 checkpoint，或显式选择基础模型。

历史名称 `scripts/experiments/local_map_sft.py` 保留，但新合成样本训练直接复制查询返回的世界位置，含负坐标、移动后固定目标、超出字符地图的目标和多候选反馈；不再训练字符索引到局部工具参数。数据逐条记录 `coordinate_version`，SFT interface/checkpoint 同样记录世界契约，旧数据和 checkpoint 不能直接继续训练。损失仍只监督完整 xyz 数值 token，推理开关、生成限制、指标含义和预算保持原设置。合成诊断不代表真实游戏能力。

新日志使用 `harness_model_request_world` / `harness_model_response_world`，标记 `coordinate_space=world` 和 `coordinate_version=world-xyz-v6`。训练/评估原始采样保存在 `generation.sample`，派发副本仅增加私有生命/维度绑定。奖励证据传递采集时记录的坐标契约；旧证据未记录契约时标记 unrecorded，不套用当前版本。

旧 rollout 只能按其归档配置、源码及当时的坐标版本解释：v4 的 Thinking 是 world，Task/Interrupt 是 observation-local，而内部派发记录是 world。`CoordinateFrame` 仅保留为历史局部坐标算术辅助，不被当前模型/训练接线使用。不要用新边界重新解释或重放旧模型输出。此前 world-xyz-v5 仍要求导航提供 y；v6 放开导航 y 为可选，改变坐标契约和共享模型接口指纹，旧 checkpoint 仍按原契约核验。

离线验收覆盖全位置工具、模型历史/容器记忆、三角色交接、自动中断、维度/死亡保护、查询结果原样派发、非地图内导航、失败测量、checkpoint 拒绝与 bootstrap 请求一致性。未启动真实 Minecraft、模型推理、训练或 rollout；离线通过不证明真实采集或游戏任务成功。
