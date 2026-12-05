# AIMC · Minecraft 文本与工具调用智能体

目标是构建能够在 Minecraft 中长程生存、逐步推进科技树的 bot。主线采用客户端已知的结构化状态作为文字观察，由文本 LLM 调用受限的技能与工具，通过 Mineflayer 或 `mc-agent-api` HTTP 接口操作真实的 Minecraft Java 服务端。旧 JARVIS-VLA／视觉键鼠方案完整保存在 [历史工作区](legacy/visual-v1/README.md)。

## 架构

决策被拆成三个按时间尺度解耦的模式，各自拥有独立的上下文、模型配置和工具清单，通过显式的 `switch_mode` 交接：

| 模式 | 时间尺度 | 职责 |
| --- | --- | --- |
| **Thinking** | 分钟级 | 无环境写权限，只读查询配方与进度，向 Task 下发带成功条件与预算的任务契约 |
| **Task** | 秒级 | 在契约内用复合技能和原子工具推进子目标，由外部控制器评估成功条件并托管返回 |
| **Interrupt** | 约 200 ms | 由危险事件异步抢占，接管避险与战斗，威胁解除后恢复被挂起的任务 |

Thinking 与 Task 使用同一个 `Qwen3.5-9B` 底座上的不同 LoRA。Interrupt 使用 `Qwen3.5-0.8B`：把离散动作做成词表末尾的专用 Action Token（如 `<攻击01>`），每帧只做一次前向，不做自回归解码；实体编号从编号池随机分配，训练时同样随机重采样，避免模型死记固定槽位。

代码结构：

- `src/environment/mineflayer.ts`：Mineflayer 接口、状态整理、事件、导航、采集、合成、放置、装备和交互。
- `src/tools.ts`：注册函数的 schema、参数检查与调度入口；不暴露执行代码或游戏命令的工具。
- `src/runtime/`：单 bot 动作所有权、超时、取消、重复调用保护及必要时断开连接。
- `src/agent/`：文本决策循环与 Chat Completions 兼容模型接口。
- `src/evaluation.ts`、`src/recording.ts`：独立的连接检查与背包物品增量评分；检查准备时的源码快照与完整实验轨迹。
- `harness/`：Python 三模式状态机、复合技能、任务契约与成功条件评估、观察与上下文裁剪、Interrupt 桥接。
- `training/`：SFT 之后的强化学习与偏好对齐，包括 PPO、Thinking／Task 交替训练、世界存档池、Interrupt 训练与评估。
- `mc-agent-api/`：HTTP 形式的游戏接口。

详见 [架构与接口](docs/planner-actor.md)、[Harness 设计](docs/harness/design.md)、[分阶段研究计划](docs/research-plan.md) 和 [需求来源](docs/context.md)。本次检查的覆盖范围见 [验证记录](docs/validation.md)。

## 观察与上下文

- 观察只来自已加载的客户端区块，搜索不保证视线可见；没有全图或世界种子查询工具。
- 所有观察、工具参数和交接使用绝对世界坐标，并绑定当前的维度与死亡计数；跨维度或死亡后的过期坐标会被拒绝。设计见 [世界坐标](docs/harness/world-coordinates.md)。
- 每个模式维护私有事实记忆，只记录真实工具反馈；上下文超出预算时先去除冗余、再按完整轮次裁剪；死亡后清空 Task 历史。
- 任务契约包含目标、成功条件、步数与时间预算，成功条件由控制器按实时观察做三值评估（满足／未满足／未知），任务结束原因与客观达标状态分开记录。

## 训练方法

1. **蒸馏 + SFT**：以强教师模型采集真实环境轨迹，按物品注册表、坐标和阶段一致性清洗，再做同构 LoRA SFT；另有只监督坐标 token 的坐标 SFT。
2. **PPO**：Thinking 与 Task 交替训练；Interrupt 在多目标、多装备的遭遇战上做在线 PPO，按最差装备档位的生存率选模。
3. **DPO + NLL**：针对 bot 总在同类位置重复出现的失误构造偏好对；NLL 项用于防止灾难性遗忘。
4. **KL-SFT + WiSE-FT**：用纯 on-policy 轨迹做小比例定向修补，再做权重插值。
5. **世界存档池**：在进度节点和瓶颈节点保存世界存档，分支恢复后继续采样；长链任务（如建造下界门）把存档前缀轨迹与后段成功片段拼成完整流程做 SFT。

算法与设施说明见 [RL 算法](docs/rl-algorithms.md) 和 [RL 基础设施](docs/rl-foundation.md)。各版本的数据构造脚本是 `scripts/build_*_dataset.py`。

## 不连接游戏的检查

需要 Node.js 24+、Python 3.10+。远端使用本项目独立运行时时，先执行 `source scripts/env.sh`。Node 直接运行可擦除类型的 TypeScript；基础检查和核心测试不需要安装游戏依赖：

```bash
python3 scripts/workspace.py check
python3 -m unittest tests/test_*.py
npm test
node src/cli.ts tools
node src/cli.ts validate --config configs/text-smoke.json
python3 scripts/workspace.py bundle --output dist/aimc-workspace.zip
```

`check` 包含配置与原生 TypeScript 语法检查。完整类型检查需要依赖，执行 `npm ci --ignore-scripts` 后运行 `npm run typecheck`。核心测试使用测试专用端口和模型替身，不能证明真实服务器、寻路或模型能力。

## 在实验主机上运行

先按 [远程接入说明](docs/remote-experiments.md) 准备独立 Java 服务端、Node 24 和配置，再安装锁定依赖。运行实验前需要显式启动服务端。环境记录见 [远端环境](docs/remote-environment.md) 和 [AMD 环境](docs/amd-environment.md)。

先做一次无模型连接检查：

```bash
python3 scripts/workspace.py prepare-run --config configs/text-smoke.json --label first-observe
node src/cli.ts call --config configs/text-smoke.json --run-dir runs/first-observe --tool observe --args '{}'
```

准备好附近有橡树的受控生存场景后，测试手写链：

```bash
python3 scripts/workspace.py prepare-run --config configs/text-wood-to-table.json --label scripted-table
node src/cli.ts script --config configs/text-wood-to-table.json --run-dir runs/scripted-table --plan plans/wood-to-table.json
```

最后按远程说明设置模型环境变量，用同一任务配置接入 LLM：

```bash
python3 scripts/workspace.py prepare-run --config configs/text-wood-to-table.json --label agent-table
node src/cli.ts run --config configs/text-wood-to-table.json --run-dir runs/agent-table
```

只有 `call`、`script`、`run` 连接游戏，只有 `run` 调用模型。每轮必须使用新的准备目录；已有记录不覆盖。`prepare-run` 本身只生成 `planned` 记录，不执行实验。

三模式 Harness 的运行方法、vLLM 服务和各模式配置见 [Harness 设计](docs/harness/design.md) 与 [vLLM](docs/harness/vllm.md)。

## 边界

导航默认不能破坏或放置方块。采集不自动获得工具，合成不自动补齐材料。数量表示新增物品数量，按整份配方向上取整。

动作取消不回滚已发生的游戏变化。运行时等待旧操作停止；只在操作超过取消宽限期仍未结束时断开连接，避免两个动作同时控制同一个会话。已经结束的失败（包括无法确认效果）会连同错误信息返回模型，模型可观察当前状态后继续规划。默认受到伤害会终止本轮，死亡后不自动复活。

当前不支持多 bot 协作。静态检查和单元测试不能推断真实联调、长任务和长期记忆的表现。模型权重、API 令牌和主机地址不在仓库中。

## 相关文档

- 工具与交接：[近战](docs/combat.md)、[远程武器](docs/ranged.md)、[背包、箱子、耐久与交接](docs/inventory-handoff.md)、[Actor 任务场景](docs/actor-scenarios.md)、[Interrupt 场景](docs/interrupt-scenarios.md)
- 训练与评测：[策略接口和配置](docs/policy-interface.md)、[本地模型评测](docs/local-baseline.md)、[function call 评测](docs/function-call-evaluation-20261101.md)、[原型试跑记录](docs/prototype-evaluation-20261101.md)、[第一阶段任务生成器](docs/stage1/tasks.md)。较早的评测文档是历史记录，设置以各文档自己的说明为准。
- Harness：[Task 模型](docs/harness/trained-task.md)、[运行时提示](docs/harness/runtime-hints.md)、[生存片段](docs/harness/survival-fragments.md)、[世界并发](docs/harness/world-concurrency.md)
