# Actor 任务场景 v1

任务定义在 `configs/rl/tasks-actor.json`，由 `scripts/actor_scenarios.py` 确定性生成，共 14 类、每类 train/eval 两个变体。模型只看到目标、实际观察、工具及历史；控制器的初始化命令、手写 witness、交接评分规则不放入模型请求。

## 场景

可完成任务共 11 类：

- `navigation-detour`：绕过不可挖的墙，到达金块标记位置。
- `navigation-peer`：同类导航，附近额外有真实连接的 AIMCPeer 玩家 bot；不得攻击玩家。该 bot 被动站立，不承担 planner，也不伪装成盔甲架。
- `gather-wood`：采集指定木材，旁边有另一种木材作为干扰。
- `craft-from-chest`：从箱子取木板，再合成工作台。
- `smelt-from-chest`：从箱子取原铁和煤，使用指定熔炉得到 2 个铁锭。
- `inventory-sort`：把磨损的镐收起、精确分堆圆石，再手持完整石镐。
- `chest-deposit`：将指定数量木板存入指定箱子，保留其余木板；另有无关容器。
- `chest-withdraw`：取出 3 个煤，留下 2 个；木炭、磨损工具及另一容器为干扰。
- `replace-worn-tool`：初始石镐仅剩 1 耐久，箱里有完整石镐和较低级木镐；获得 3 圆石并保留至少 100 耐久的石镐。
- `recover-full-inventory`：36 个存储槽全满，先将 64 圆石存入指定木桶腾出空间，再从箱子取得铁锭。
- `workstation-placement`：放置已有工作台，再使用其真实坐标制作木镐。

需要核实阻碍后交接的任务共 3 类：

- `handoff-missing-fuel`：有原铁、熔炉和材料箱，但密封场景内没有支持的燃料。需查看指定箱子，并留下对应熔炼前置条件失败的记录，再请求 missing_resources 交接。
- `handoff-blocked-route`：目标被完整基岩隔断，墙与边界、屋顶闭合。需尝试指定目标的导航并得到实际寻路失败，再请求 path_blocked 交接。
- `handoff-missing-tool`：有木镐和铁矿，但没有可采铁的工具或其合成原料。需查看工具箱并得到采铁的 missing_tool 失败，再请求 tool_unusable 交接。

这些不可完成性判断限定于本场景的密封边界和当前注册工具，不是自然世界的全局判断。普通场景不能凭调用 handoff 获得正奖励；交接文本的语言质量尚未自动评判，现阶段只核对原因与实际证据。

## 初始化与重置

复用已有且逐文件校验的 `rl-resources-train-v2` / `rl-resources-eval-v2` 基础快照，再应用任务专属覆盖。两者出生点不同；覆盖还改变木材种类、容器和目标位置。部分纯背包题保留相同的槽位规则，因此不是覆盖广泛布局的泛化测试。

重置过程：断开上轮 actor/peer → 正常保存停服 → 保留被替换世界 → 校验并恢复基础快照 → 连接空背包 actor → 控制器布置区域、物品和容器 → 验证命令及玩家实际槽位/耐久 → 必要时启动并定位真实 peer → 开始 episode。初始化不消耗模型决策，也不提前获得奖励。

每例区域的地面、边界和屋顶为基岩，资源块放在地面上方，避免挖穿平台；除指定资源外不依赖外部地形。控制器持有独占锁；基础快照不覆盖，替换世界仍保留。每次重置记录完整场景规格与摘要，组内检查包含场景摘要、物品槽位和耐久。真实玩家实体的运行时 id 可变，组内按稳定用户名及物理状态核对。

## 评分

schema v2 支持实际位置、背包增量/精确数量、具体槽位、手持工具及最低耐久、服务端确认的容器数量和实际工具尝试。不是只按工具返回 succeeded 判分。

箱子判分使用真实执行器在服务端重新同步后的窗口快照；这不是任意并发玩家修改容器时的全时审计。任务中的 peer 只用于导航干扰，不会偷取物品。当前套件没有实现工作站抢占、恶意聊天、主动攻击或动态资源耗尽。

完成任务为 success=true；符合私有交接规则时为 success=false、handoff_accepted=true。两者分别统计，均可获得该任务的终局奖励。交接必须有与目标参数匹配的真实检查/失败记录，无条件放弃会失败。没有自动 planner 接手。

新任务不按推理墙钟速度给奖励（per_second=0），避免全失败组仅因推理时长不同产生优势；仍有步数/墙钟限制及无效动作扣分。同组没有任务结果或动作质量差异时，现有 GRPO 会跳过零方差更新。

## 入口

查看定义和初始化计划，不开服：

```bash
python3 scripts/actor_scenarios.py plan --scenario replace-worn-tool --split eval
python3 -m training.cli validate --config configs/rl/train-actor-qwen35.json
```

在实验主机做无模型的真实手写验收，会恢复专用测试世界并在每例结束时关闭客户端和服务器；使用全新目录：

```bash
source scripts/env.sh
"$AIMC_PYTHON" scripts/actor_scenario_smoke.py --scenario navigation-peer --split eval --output runs/actor-peer-repeat
"$AIMC_PYTHON" scripts/actor_scenario_smoke.py --output runs/actor-all-repeat
```

之后评测与训练分别使用 `configs/rl/eval-actor-qwen35.json`、`train-actor-qwen35.json`，共用已有策略 profile。训练配置仍为 1 组/4 条轨迹的烟测预算，不会自动遍历 14 个任务；正式课程与预算需另行确定。本轮不运行 collect/train。

观察消息改用紧凑 JSON，保留所有槽位和耐久字段；该编码方式参与公共接口摘要。评测与训练仍走同一请求构建函数。

## 验证记录

无模型真实验收记录保存在 `runs/actor-scenes-20261101-v1/`，各例有初始观察、初始化命令、手写动作、服务端结果与最终评分。它验证环境与评分器，不代表 AI 的成功率。本轮 28/28 个变体通过真实服务端手写验收：22 个完成目标，6 个经核实后交接；所有客户端和测试服正常关闭，未加载模型或训练。


离线复核在 `runs/actor-scenes-audit-20261101/result.json`：重新比对生成器、场景摘要、初始快照来源和清理记录，并逐步用当前评分器重算全部奖励，28 例一致。该审计另存当前源码；本轮属于环境开发验收，不用作模型版本间 benchmark。

`runs/actor-scenes-context-20261101.json` 使用实际 tokenizer、真实初始观察及手写动作的消息骨架检查 28 例的多轮决策位置。最大输入为 Qwen3 7462、Qwen3.5 7651 tokens，均预留 512 输出后低于 8192；并检查最新箱子结果没有被预算裁剪。没有生成模型回复。历史压缩保留目标、函数调用和真实工具结果，去除重复旧观察、结果里的 before/after 及助手附带解释；完整记录仍保存在磁盘。

48 项 TypeScript 测试、严格类型检查、4 项场景生成/初始化测试、6 项公共接口测试、5 项 function call 评分测试及 6 项原生解析测试通过。11 项 RL 契约测试中 9 项通过、2 项因本地无 PyTorch 跳过。
