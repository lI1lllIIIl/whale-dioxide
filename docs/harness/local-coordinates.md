# 历史局部坐标契约

本页原描述的 `role-world-local-xyz-v4` 已被 [世界坐标工具契约](world-coordinates.md) 替代。当前三角色只使用世界坐标，旧局部投影入口已移除。

解释旧 rollout 时应读取该次运行归档的配置和源码：v4 中 Thinking 的观察/交接使用世界位置；Task/Interrupt 使用决策观察的局部坐标，原点为报告自身位置向下取整。方块目标通过 `world = origin + local` 解析，历史位置重投影到当次原点，其他维度的位置使用 opaque references。v4 的 Task 额外提供世界 `global_position`，但工具参数仍是局部坐标。内部 API 与派发事件使用世界位置，不能再次平移。

旧导航受决策字符地图半径和高度层约束，可能返回 `target_outside_map` 或 `navigation_map_unavailable`。这些历史错误保留原含义；当前导航不再应用这种限制。旧 `harness_model_request_local` / `harness_model_response_local` 应结合归档的 `coordinate_space` 和版本解释，不按新日志名称或当前源码推断。

`harness/coordinates.py` 的 `CoordinateFrame` 仅保留历史算术及其离线回归。旧 checkpoint 不得通过复制版本标签声明兼容；主线入口按实际保存的模型/训练接口检查并拒绝不匹配记录。
