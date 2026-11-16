# 生存运行时提示库

此机制用于自然生存的 Thinking/Task harness，不增加选阶段的模型调用。提示是知识，完成与奖励仍来自环境事实；目录不是必须依次执行的通关脚本。

## 结构与选择

`configs/harness/runtime-hints.json` 保存 Minecraft Java **1.21.11** 的 15 个短条目。每项有稳定 `id`、整数 `version`、适用情况 `when`、操作知识 `knowledge`、完成依据 `completion` 和受阻备选 `fallback`。覆盖基础/铜工具、食物、庇护、铁器、下界、烈焰棒、珍珠、要塞、末地、修复、死亡恢复和受阻探索。条目修改时递增其版本，库版本和内容 SHA-256 一并记录。配方数量已对照工作区 `minecraft-data('1.21.11')` 的注册数据；不假设结构或资源坐标。

`harness/runtime_hints.py` 从新鲜观察提取背包、装备/物理工具栈及剩余耐久、健康饥饿、维度、附近实际观察到的方块名称和真实进度。缺失的观测保留 `null`。背包里有镐但没有耐久观测时，可推荐采石并要求先检查，不能认定工具已经可用。已有更好工具或足够材料可以跳过较低制作。铜镐按石级采掘能力处理：能采铁，不能按铁镐对待；已有铜镐不会被要求重新采木造镐。铜工具是可跳过的分支，已有铜锭/粗铜也可用于恢复工具。历史成就不能提供当前丢失的镐。

Thinking 的新鲜 `observation.runtime_hints` 含 1–3 个候选的完整条目，以及只有 ID 和标题的短目录。Thinking 自主选择下一子目标；通过原有 `switch_mode(mode="task", payload=...)` 的严格 JSON 合同添加唯一的可选扩展：

```json
"hint_ids": ["stone", "repair"]
```

这是原有完整 Task 合同的一个字段，不是独立 payload。可以选择任何目录中的条目，包括未推荐的条目；对应操作知识在 Task 进入时加载。最多 3 个、不可重复，未知 ID 或自定义 `stage` 字段不合法。省略该字段采用第一候选；显式 `[]` 不加载条目。原有目标、位置、成功条件及预算字段均仍必需。提示完成描述不会变成成功条件；仍由 `success_conditions` 和实际观察进行三值判断。

`TaskLifecycle` 是训练 `FragmentCollector` 和冻结 `FrozenRollout` 的共用接入点。Task 只收到当前选择的条目，不收到全局目录，普通执行及 Interrupt 恢复保持选择。Thinking 同次进入中的无效输出重试保持候选；工具能力、维度、死亡或低健康/饥饿阈值变化允许刷新。完整提示只放在本次新鲜观察，历史观察沿用既有压缩；重新构建上下文会替换现有提示，不叠加副本。每次提示保留 4800 字符的上下文空间，历史/缓存事实按原有预算裁剪。

Task 返回后按新观察重选。死亡由既有控制路径返回，恢复候选不假设死亡坐标或回收成功。选中采石/铜器/铁器提示时，已知采掘能力丢失或不足，或当前维度改变，控制器以 `task_prerequisite_changed` 返回 Thinking；未知观测不触发工具丢失判定。连续默认 6 次已接受 Task 决策没有背包、工具能力、位置、维度或已观察资源变化时，以 `task_stagnation` 返回。无效生成重试不计数，耐久/血量/饥饿的单纯消耗不算进展。该计数是保守的无进展启发式，不能证明所有探索、挖掘或放置动作无价值。急性战斗仍走既有 Interrupt。主动返回只传最后错误代码和条件状态的短摘要供提示筛选，原始工具证据留在原有记录。

## 开关与身份

独立 survival 配置使用 `runtime_hints`，交替配置使用 `training.runtime_hints`：

```json
{
  "runtime_hints": {
    "enabled": true,
    "max_candidates": 3,
    "stagnation_decisions": 6
  }
}
```

缺省开启；`max_candidates` 可设 1–3，`stagnation_decisions` 可设 3–64。交替入口支持既有 `--set training.runtime_hints.enabled=false`。冻结评估继承同一训练配置；如在 `evaluation.runtime_hints` 显式提供对象则以该对象覆盖。独立冻结配置也沿用 `runtime_hints`。这只是配置用法，不授权启动训练或评估。

`enabled=false` 关闭提示注入、选择日志、上下文预留以及新增的停滞/前提重选；保留既有 Task 返回、死亡、预算、Interrupt 与条件判断。共享系统提示中的使用说明仅在 `runtime_hints` 出现时适用，可选 `hint_ids` 字段被忽略。协议扩展和完整进度元数据仍存在，关闭开关不是对旧版本所有文本的逐字复原。

库版本、每项版本、SHA-256、Minecraft 版本及开关配置进入接口/运行记录；可续训 snapshot 保存当前选择、选择时事实、候选及停滞计数，保留 bootstrap 请求。没有新增权重加载前置校验。库/协议改变后的新采集与旧轨迹需按各自记录身份解释。

## 真实进度与审计

`GameClient` 继续读取已有 `/advancements(status="completed", include_recipes=false)`。`GameProgress` 除原奖励字段外，增加独立 `actual_progress`：

- `completed_advancements`：已观察到的完整非配方 advancement ID 的累积历史，含不在奖励表中的 `minecraft:story/mine_stone`；未有 ready 读取时为 `null`。
- `ready`：本次 advancement 读取是否就绪；暂时未就绪不抹去之前已观察的历史。

`completed` 仍是原有**奖励**里程碑列表，奖励映射、权重和增量计算不变。提示选择和切换无独立奖励；新增控制器返回沿用 `returned` 结束类，但不伪装成模型主动返回，不收取主动提前返回才有的 unused-budget 成本。世界预算和原有终止优先级保留。

日志 `runtime_hint_context` 记录实际展示的 ID/版本、当前选择、库身份与筛选事实；`runtime_hint_selection` 和逻辑 Task 的 `runtime_hints` 记录实际选择、子目标、选择理由和当时事实。训练和评估都记录，Task 原始结果、环境证据、真实模型请求继续留在原位置。选择事实不把大段原始结果重新塞给 Thinking。

## 验证边界

离线行为测试在 `tests/test_runtime_hints.py`，另运行原有交接、持续片段、冻结评估、条件/奖励、模型坐标、Thinking 归因与交替配置回归。它们使用明确的 CPU 策略/游戏替身，验证程序筛选、模型选择协议和两条路径的行为一致性，不验证真实模型会如何选择。

本次没有启动 RL、GPU rollout 或新的实机游戏。此前 `runs/stone-rollout-20261115T191401Z/analysis.json` 的单次基线测试并未使用此机制；不能作为提示库改进效果或通关成功率的证据。后续需在相同模型、seed、预算下对比开启/关闭，并核对真实请求中的提示选择、背包/耐久变化、返回原因与实际环境完成证据。

## 目标版本与现有环境

提示库目标已修正为 **1.21.11**；基础木石铁工具、熔炉、桶、盾、床、打火石、烈焰粉及末影之眼的提示配方已按该版本注册数据复核。新增铜镐识别、石级采掘能力和可选铜工具分支。官方变更来源：[1.21.9 铜装备](https://www.minecraft.net/en-us/article/minecraft-java-edition-1-21-9)、[1.21.11](https://www.minecraft.net/en-us/article/minecraft-java-edition-1-21-11)。

本次版本检查时，`configs/harness/survival-thinking-training.json` 的客户端版本、`environments/runtime-components.json` 的已安装服务器记录、`scripts/baseline_fixture.py` / `training/survival.py` 的实例路径以及实例 10 最近服务器日志仍指向 1.20.4。提示库适配不等于运行环境已迁移；本次未更换 JAR、修改连接配置、升级存档或重启服务。后续实机 1.21.11 验收需先完成独立环境迁移，并验证 HTTP 观察、装备耐久、进度和动作协议。
