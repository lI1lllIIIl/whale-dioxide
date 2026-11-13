# 背包、箱子与 actor 交接接口（2026-11-01）

当前工具总数为 19，新增 `inspect_inventory`、`move_inventory_item`、`swap_inventory_slots`、`equip_inventory_item`、`inspect_container`、`transfer_container_item`、`handoff`。参数以 `node src/cli.ts tools` 为准，普通 agent 与 GRPO 共用注册表和提示词。

## 观察与耐久度

`observe` 保留按名称统计的 inventory 和 held_item，新增 inventory_slots（所有非空玩家/装备槽）、hotbar_slots（完整 9 格快捷栏）、empty_inventory_slots、held_slot 和 cursor_item。`inspect_inventory` 也可单独读取这些字段。空格为 item=null。

每个物品包含 name、count、item_key、enchants 和 durability。铁镐示例：`{maximum:250,used:249,remaining:1}`；不可损耗物品为 durability=null。若客户端未知已用耐久，used/remaining 为 null，不假造完整耐久。

Minecraft Java 1.20.4 玩家槽号：主背包 9–35、快捷栏 36–44、头/胸/腿/脚 5–8、副手 45。held_slot 指向当前主手格，背包和快捷栏使用同一物品表示。item_key 是类型、metadata、完整 NBT 的稳定摘要，不包含数量；不同耐久或附魔的同名工具可区分，同 NBT 物品仍需槽号区分。

## 背包与装备

- `move_inventory_item(source_slot,target_slot,count,expected_item_key)` 精确移动或分堆；目标必须空或物品完全匹配。
- `swap_inventory_slots(source_slot,target_slot,source_item_key,target_item_key)` 交换整堆，可交换同名而耐久不同的工具；空目标 key 为 null。
- `equip_inventory_item(source_slot,destination,expected_item_key)` 按具体槽位选择工具/护甲。destination 为 hand/off-hand/head/torso/legs/feet。

这些工具的玩家源槽/移动目标限 9–44，防止误操作合成输出格与盔甲格；装备目标由装备工具处理。原有按名称 equip 继续兼容。操作前检查窗口、光标、数量、物品标识和容量，执行后请求服务端重新同步并验证精确槽位结果，不把客户端点击预测当作成功证据。不提供丢弃、维修、创造物品或执行命令的接口。

## 箱子

`inspect_container(position)` 打开可达的普通箱子、双箱、陷阱箱或木桶，读取全部容器槽（含耐久/key），随后关闭窗口。

`transfer_container_item(position,direction,source_slot,count,expected_item_key)` 自动打开/关闭容器：withdraw 的源槽为容器槽（单箱/木桶 0–26、双箱 0–53）；deposit 的源槽为玩家槽 9–44。目标先合并完全匹配的物品，再选空格；不同耐久工具不会按名称合并。

需要已在 4.5 格交互距离内，不自动导航。key 过期、物品不足、容量不足在转移前拒绝。若分多个目标槽转移，在已确认部分进展后遇到错误，返回 partial_transfer 和 moved/requested；失败不表示回滚。取消、服务端否决或点击结果无法确认都会返回具体错误，结束时关闭其打开的窗口；模型应重新检查背包或容器后再决定下一步。只有底层操作在取消宽限期内仍未结束时才会断开会话。

当前不提供持续窗口、任意 GUI 点击、潜影盒/末影箱、容器实体或熔炉槽的手动操作；现有 craft/smelt 继续负责合成和熔炼。

## 交接

`handoff(reason,progress,attempts,blocker,requested_help)` 返回 actor 自述，四个文本字段各限 1000 字符。reason 为 missing_resources/path_blocked/tool_unusable/inventory_blocked/unsafe/unsupported/budget/other。

运行时将自述置于 actor_report，自动附加当前 observation 和最多 12 条实际 recent_tool_results；模型不能通过参数伪造这些字段。普通 agent 和脚本计划立即停止后续动作；CLI 在目标未独立完成时记录 handed_off。RL 返回 terminated=true、reason=handoff_requested 及交接包，Python 保留到完整轨迹，分组另统计 handoffs。重复 call id 不重复执行，终止后新动作被拒绝。

这是向调用者请求交接的接口，不自动调用或假定 planner 已接受。交接不等于成功。现有资源任务仍将未完成的交接按失败奖励处理；合理交接评分需要后续任务级 evaluator，不能无条件奖励放弃。

后续新增的 [Actor 场景 v2 任务评分](actor-scenarios.md)已为缺燃料、路径封死和缺工具三类任务定义证据规则，返回 handoff_accepted；其余场景的无条件交接仍失败，旧资源任务规则不变。

## 验收

58 项 TypeScript 测试通过，含 11 项背包/耐久/转移测试、4 项交接测试；严格类型检查通过。覆盖错误 key/数量/容量的前置拒绝、服务端否决不计成功、动作失败返回后继续、去重与交接终止。

真实受控验收在 `runs/inventory-skill-smoke-20261101-v2/`，共 16 次工具调用：提供耐久分别为 1/250 和 250/250 的铁镐，验证背包与快捷栏耐久一致、箱内耐久可读、分堆、整堆交换、准确装备完整铁镐、存入 4 个木板、取出 2 个煤和一把完整铁镐。最终煤 2、木板 6、圆石 2、铁镐 3，手持槽 37，光标为空。错误 key 被拒绝但会话可继续；交接携带该失败记录，交接后动作被拒绝。没有加载模型或训练，结束后正常停服。随后独立读取服务端玩家存档，确认实际选中快捷栏索引 1（玩家槽 37），手持铁镐 Damage=0；证据在同目录 saved-player-verification.json。

v1 诊断保留：验收包装任务误用“获得铁镐”，控制器发放铁镐即触发成功，导致提前终止。v2 改用不会被这些物品满足的木镐任务，没有把旧诊断改记成功。

复测会恢复专用测试世界，需新输出目录，结束时正常停服：

```bash
source scripts/env.sh
"$AIMC_PYTHON" scripts/inventory_skill_smoke.py --output runs/inventory-skill-repeat
```

这是执行器验收，不证明模型会自主整理、处理干扰或合理交接。新增工具/观察改变了公共接口摘要，旧基线不能直接作为当前版本训练前对照。

使用实际 tokenizer 和本次真实最终观察检查，19 个工具的输入分别为 Qwen3 5857 tokens、Qwen3.5 6014 tokens，加 512 输出预留均低于 8192。此为该观察的预算检查，不是模型推理成绩。
