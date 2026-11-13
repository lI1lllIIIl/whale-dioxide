# AIMC · Minecraft 文本与工具调用智能体

目标是逐步构建能够通关 Minecraft 的 bot。当前主线采用客户端已知的结构化状态作为文字观察，由文本 LLM 调用限定技能，通过 Mineflayer 操作真实 Minecraft Java 服务端。

**真实本地模型基线已完成：固定原木平台任务中，Qwen3-4B-Instruct-2507 为 0/3，Qwen3.5-4B 为 3/3。** 两者均为 BF16、未做本项目专项训练；这只是单一简化场景的小样本。复现入口与验收范围见 [本地模型评测](docs/local-baseline.md)。 用户同意 EULA 后，独立 Minecraft 1.20.4 测试服务端已启动。远端 Node、Java、GPU 和连接验收见 [环境记录](docs/remote-environment.md)。旧 JARVIS-VLA/视觉键鼠方案完整保存在 [历史工作区](legacy/visual-v1/README.md)。

## 架构

- `src/environment/mineflayer.ts`：真实 Mineflayer 接口、状态整理、事件、导航、采集、合成、放置、装备和交互。
- `src/tools.ts`：19 个注册函数的 schema、参数检查与调度入口；不暴露执行代码或游戏命令的工具。
- `src/runtime/`：单 bot 动作所有权、超时、取消、重复调用保护及必要时断开连接。
- `src/agent/`：文本决策循环与 Chat Completions 兼容模型接口。
- `src/evaluation.ts`：独立的连接检查和背包物品增量评分。
- `src/recording.ts`：检查准备时的源码快照并保存完整实验轨迹。

详见 [架构与接口](docs/planner-actor.md)、[分阶段研究计划](docs/research-plan.md) 和 [需求来源](docs/context.md)。

本次检查的覆盖范围见 [验证记录](docs/validation.md)。

## 不连接游戏的检查

需要 Node.js 24+、Python 3.10+。远端使用本项目独立运行时时，先执行 `source scripts/env.sh`。Node 直接运行可擦除类型的 TypeScript；基础检查和核心测试不需要安装游戏依赖：

```bash
python3 scripts/workspace.py check
npm test
node src/cli.ts tools
node src/cli.ts validate --config configs/text-smoke.json
python3 scripts/workspace.py bundle --output dist/aimc-workspace.zip
```

`check` 包含配置与原生 TypeScript 语法检查。完整类型检查需要依赖，执行 `npm ci --ignore-scripts` 后运行 `npm run typecheck`。核心测试使用测试专用端口和模型替身，不能证明真实服务器、寻路或模型能力。

## 在实验主机上运行

先按 [远程接入说明](docs/remote-experiments.md) 准备独立 Java 服务端、Node 24 和配置，再安装锁定依赖。初始配置指向 `127.0.0.1:25565`、Minecraft `1.20.4`，授权主机已通过连接与状态读取测试，测试服目前按要求保持关闭；运行实验前需要显式启动。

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

## 边界

观察来自已加载的客户端区块，搜索不保证视线可见；没有全图或世界种子查询工具。导航默认不能破坏或放置方块。采集不自动获得工具，合成不自动补齐材料。数量表示新增物品数量，按整份配方向上取整。

动作取消不回滚已发生的游戏变化。运行时等待旧操作停止；只在操作超过取消宽限期仍未结束时断开连接，避免两个动作同时控制同一个会话。已经结束的失败（包括无法确认效果）会连同错误信息返回模型，模型可观察当前状态后继续规划。默认受到伤害会终止本轮，死亡后不自动复活。

通用推理入口一个记录对应一个 episode；新增 RL 入口负责独立测试服快照恢复、分组采样和 LoRA 更新，并补充真实熔炼技能。已增加有界近战工具；当前不支持多 bot 协作或完整通关。真实联调、长任务和长期记忆需要后续验证，不能由静态检查或单元测试推断。

## RL 基础代码

已新增四种资源进展任务、可重置环境、一次性里程碑奖励和分组 LoRA/GRPO 入口。使用方式、训练边界及尚未验证的运行环节见 [RL 基础设施](docs/rl-foundation.md)。已完成真实手写铁镐链和冻结模型初测；没有进行真实训练。结果与已知限制见 [原型试跑记录](docs/prototype-evaluation-20261101.md)。

战斗调用、受伤规则和验收入口见 [近战工具](docs/combat.md)。

已支持普通弓和弩，调用参数、限制与真实验收见 [远程武器](docs/ranged.md)。

冻结模型的工具调用与真实单步任务初测见 [function call 评测](docs/function-call-evaluation-20261101.md)，包含调用合法性、工具及参数选择、不支持请求和独立任务评分。

新的评测与 GRPO 已共用[策略接口和配置](docs/policy-interface.md)，默认 NF4/BF16、temperature=1、同一提示词及 token 预算；旧实验记录保留历史设置。

已添加[背包、箱子、耐久度与交接接口](docs/inventory-handoff.md)，可按具体槽位选择同名工具，并返回带真实观察和工具记录的交接包。

Actor 场景集包含 14 类任务及 train/eval 变体，覆盖导航、材料、合成熔炼、背包箱子、真实 bot/低耐久干扰和有证据的交接；定义、重置与验收入口见 [Actor 任务场景](docs/actor-scenarios.md)。

## 三模式 Harness

Python 实现独立的任务／思考／中断状态机，各模式拥有独立上下文、模型配置和工具清单，通过 `switch_mode` 显式切换；Python 通过本地 HTTP 服务调用 TypeScript 游戏工具。提示词和切换参数的领域设计留待后续；原有单 actor 与 GRPO 入口继续独立使用。设计、隔离规则及运行方法见 [Harness 设计](docs/harness/design.md)。

第一阶段的[六类参数化任务生成器](docs/stage1/tasks.md)按组固定实例 seed，支持可完成、恢复与有证据的受阻转入思考模式；紧急中断避险留待后续阶段。
