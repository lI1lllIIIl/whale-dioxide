# 局部坐标契约与导航、方块工具（第 1–4 项）

契约版本为 `role-world-local-xyz-v4`，定义和转换基础位于 `harness/coordinates.py`，模型边界转换位于 `harness/local_coordinates.py`。三模式 HTTP harness、主线训练和冻结评估（HF/vLLM）已启用；底层 Agent API 和内部记录继续使用世界坐标。Thinking 的观察、历史及结构化目标使用世界坐标，Task 和 Interrupt 使用当前观察的局部坐标。Task 额外保留 `state.global_position`，表示该条观察在 `state.dimension` 中报告的自身全局 xyz，保留原始精度，用于全局定位；工具目标仍使用局部坐标。历史观察各自保留当时的全局位置与维度。Thinking 创建的 Task 目标固定为世界位置，展示给 Task 时才按当次原点转换，原点变化不能移动目标。以下局部原点和跨维度引用规则适用于 Task/Interrupt；Thinking 可直接看到带维度的世界位置与绝对地图原点。

## 原点、轴与精度

- 一次决策的原点为该次原始观察 `position` 各轴向下取整后的世界坐标，并绑定该观察的 `dimension`。`CoordinateFrame.from_observation()` 复制这些值，生成不可变坐标基准；若观察含 `local_map`，其原点必须一致。
- 使用观察实际报告的精度，不额外读取实时位置。当前 `/status` 会舍入位置，因此不能把这个原点宣称为更精确的物理脚部位置；地图和动作必须使用同一次报告得到的原点。
- `+X` 向东、`+Y` 向上、`−Z` 向北。坐标轴与 yaw、pitch 无关，不做视角旋转。
- 方块位置使用整数 `(x,y,z)`；实体和瞄准位置保留有限小数，不取整。布尔、非数字、NaN 和无穷值不是合法坐标。
- 地图第 `j` 行、第 `i` 列、`dy` 层的局部坐标为 `(i-radius,dy,j-radius)`。`dy` 是坐标，不是层的数组索引。半径和高度层设置沿用现有地图配置。
- 保留规则字符地图，不逐格添加坐标或附加坐标清单。距离、位移向量、朝向和实体 ID 不参与位置平移。

## 决策与目标绑定

`CoordinateFrame.to_world(position, block=True)` 用于方块位置，默认的 `block=False` 用于实体／瞄准点。`to_local()` 执行逆转换。转换函数只处理明确传入的位置，不递归猜测任意 JSON 字段的含义，也不负责导航、安全检查或限制地图范围。

工具接线遵守以下顺序：

1. 从模型收到的那次原始观察捕获基准；已有待决策观察时使用它，不能用后续观察替代。
2. 接收动作后，使用该基准将局部目标解析为绝对位置，并保留对应维度，再提交底层执行。
3. 生成期间或执行期间的跨格移动不重新解释已解析目标。换维度、死亡、重生及中断返回后重新观察；旧基准不能直接用于下一次决策。
4. 内部执行、容器身份、历史存储和原始审计继续保留绝对位置及维度；将历史位置展示给模型时，按新的当前基准重新投影。转换在完整模型输入组装之后执行，包含训练／评估追加的 Task 上下文；bootstrap 和恢复后的下一次采样复用相同转换。

例如，本次 rollout 的地图原点为 `(25,87,9)`，半径为 4。`dy=-1` 层第 0 行、第 2 列的局部位置为 `(-2,-1,-4)`，解析后的世界目标为 `(23,86,5)`。目标一经解析，即使角色移动两格，也仍指向同一世界位置。

## 跨维度位置与模式交接

其他维度的位置不显示数值坐标，改为原维度与不包含坐标数值的引用，例如 `{"dimension":"overworld","position_ref":"location_…"}`。引用由内部世界位置和维度确定，模型可以复制到结构化交接字段。内部仍保存完整位置；重新观察对应维度时，同一位置会重新显示为局部坐标。引用只从本次输入中恢复，不接受模型编造的引用。

`switch_mode.payload` 保持字符串／null 类型，非 null 时内容必须是 JSON 对象。位置写入结构化 `position` 等位置字段或对应的 `position_ref` 字段，不能依赖对自然语言数字的猜测或改写。控制器生成的中断进入／返回仍保留原始世界位置，展示给目标角色时一并转换。距离、朝向、位移和实体 ID 不做位置平移。

Thinking→Task 不接受自由文本、null payload 或任意扩展字段。JSON 对象必须恰好包含 `overall_goal`、`subgoal`、`target_position`、`dimension`、`success_conditions`、`return_conditions`、`confirmed_facts`、`next_action`、`fallback`、`budget`。`target_position` 只能是世界 `{x,z}`、`{x,y,z}` 或显式 `null`；`dimension` 必须为非空字符串。探索使用 `target_position=null`，无可验证成功条件时使用 `success_conditions=null`。`confirmed_facts` 为文本列表，`return_conditions` 为文本列表或 null，`next_action` 和 `fallback` 为文本或 null；这些文本不能作为坐标或地图行列的执行来源。`budget` 恰好包含正整数 `max_decisions` 和 `max_seconds`。错误交接不切换模式，按真实无效输出反馈，不猜测或修复其目标。

结构化目标及位置条件允许省略 y，表示高度未指定；世界／局部投影和跨维度引用恢复均保留该缺省。位置条件的 `{x,z}` 按水平距离判定，`{x,y,z}` 按三维距离判定。实际工具仍要求完整 xyz：Task 应从当前观察确定可用高度，不能把省略高度补成 y=0。当前 `mode_entry` 在重入时替换，原入口标记为 `historical_mode_entry`，只保留为有限历史证据；控制器中断返回继续恢复原任务。

派发到 `GameClient` 前会核对决策绑定的维度和死亡记录；已经换维度、死亡或尚未就绪时返回 `stale_coordinate_frame`，不执行旧目标。相同维度内的位置变化不重新计算目标。

## 三角色提示词与接口身份

Thinking 使用独立的 `configs/harness/prompts/world-coordinates.txt`，只说明自身世界坐标、地图及目标契约，不介绍 Task 的坐标机制。其 Task 能力摘要也不包含局部坐标工具说明。Task、Interrupt 使用 `local-coordinates.txt`；Task 提示额外解释自身 `global_position` 与局部操作坐标的区别。三模式 HTTP 配置要求三个角色都有自动观察，以建立各自决策的基准。底层游戏客户端仍提供世界坐标接口，不自动根据数值猜测坐标语义；旧单角色训练入口保留其独立的旧接口。

训练／冻结评估接口包含 `coordinate_contract()`，版本分别为 `survival-role-fragments-local-v6` 和启用中断时的 `survival-role-fragments-interrupt-local-v6`，参与现有接口哈希及续训一致性检查。字符映射的 `LOCAL_MAP_VERSION` 保持不变。旧 rollout 按其记录的旧版本解释，不能按新局部坐标重放；旧训练接口的 checkpoint 不能绕过接口身份检查。冻结权重在新接口下重新评估不表示其旧训练接口兼容。

`harness_model_request`／`harness_model_response` 保留内部世界坐标并标注 `coordinate_space=world`。模型边界日志沿用 `harness_model_request_local`／`harness_model_response_local` 名称，并以 `coordinate_space` 区分 Thinking 的 world 与 Task/Interrupt 的 local；训练／冻结策略的原始响应保留在 `generation.sample` 中。采样样本和训练消息保持角色原始表示，派发副本转换为内部世界表示。

## 本步验证范围

`tests/test_coordinates.py` 检查坐标基础。`tests/test_local_coordinates.py` 使用明确的 CPU 模型／工具替身及现有游戏客户端执行链，检查位置工具覆盖、观察／反馈转换、历史及容器重投影、三角色交接、事件中断、跨维度引用和过期决策拒绝。现有片段测试检查启用转换后的 bootstrap／下一次请求一致性。这些检查不启动游戏、模型服务或 GPU，不作为真实游戏验收。

## 导航与方块工具

模型侧导航目标为整数局部 `xyz` 格，不能省略高度或指定 `range`；harness 固定传入 `range=1`。派发前使用该次决策绑定的地图半径和实际 `dy` 层进行校验，不使用执行时的新地图扩大范围。越界返回 `target_outside_map`，缺地图返回 `navigation_map_unavailable`，均不发送移动请求。导航结果包含 `already_within_range`、实际起终点距离 `moved_distance`、最终局部 `position` 和到目标的 `distance_to_target`；后者步行时使用与寻路目标一致的取整格点。

范围限制只约束目标格，不保证整条路径或最终容差停点在图内。显式导航和方块／实体操作的隐式接近共用 bot 的 pathfinder。当前安装的 `mineflayer-pathfinder` 2.4.5 在 `Movements` 中默认将岩浆、火加入避让集合；项目还关闭寻路挖掘、跑酷、搭柱及无限液体落差，并将落差限制为 2。这是源码和依赖配置核查，不是实服安全验收。

`inspect_block` 接受一个局部整数格，读取实际 registry 名称和属性；不会给每次观察附加逐格名称／坐标清单。`find_blocks` 和 `collect_blocks` 仅接受准确 registry 名称，不将 `木`、`石`、显示名或其他别名转换为具体方块。未知名称返回 `unknown_block`；合法搜索可以为空，采集无候选返回 `no_candidates`，候选耗尽但匹配掉落不足返回 `insufficient_drops`。原有 `path_not_found`、`undiggable`、`nothing_to_dig` 等具体错误保留，采集错误保留累计 `gained`、`blocks_dug`。

相关离线回归检查导航目标边界／非连续高度层、固定容差、零位移与实际位移反馈、单格查询的局部坐标接线、错误名称及采集失败分类。任务预算和停滞控制仍为后续步骤。
