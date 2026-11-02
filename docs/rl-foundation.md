# 文本工具策略的 RL 基础设施

当前新增 PPO／GRPO 可切换后端及完整分组边界恢复；新配置、token 价值对齐、终局规则和验证范围见 [RL 算法后端](rl-algorithms.md)。下文的“首版一次更新／不支持续训”描述保留为历史基础实现，不适用于新的 schema-v2 算法配置。

日期：2026-11-01。实现借鉴 DragonSlayer 的 Mineflayer＋里程碑奖励＋LoRA 分组优化思路，使用本项目的真实生存技能。它是基础代码，不是完整屠龙复现，也没有本轮真实训练结果。

评测与训练已改用[公共策略接口](policy-interface.md)：当前配置共用 NF4/BF16、temperature=1、8192 上下文、512 输出上限和同一提示词。原始试跑记录保持原样；新配置不是历史配置的逐字复现。接口已通过离线契约测试，未启动新的模型实验或训练。

## 已实现的接口

新增 [Actor 场景集](actor-scenarios.md)和 schema v2 任务评分，包含 14 类任务。原 schema v1 四种资源任务继续兼容；新入口为 `train-actor-qwen35.json` / `eval-actor-qwen35.json`。v2 场景在初始化完成并验证后才开始计分，支持初始非空背包和真实 peer。

`src/rl/worker.ts` 通过 JSONL 提供 `spec/connect/step/close`；Python 的 `MinecraftEnv.reset(task_id, split)` 负责先断开旧 bot，再正常停服、恢复并验证快照、启动独立服务端、连接新 bot。返回 observation、任务、工具 schema 和快照摘要。`step(tool, arguments, call_id)` 返回 observation、reward、奖励分解、terminated、truncated 和工具结果。重复 call_id 不重复执行或计分；参数改变则拒绝。

`configs/rl/tasks.json` 定义木镐、石镐、3 个铁锭和铁镐四种任务。奖励依据实际背包相对初始状态的增量，每个里程碑只记一次；另有最终成功、失败、无效动作和真实耗时项。失败包含死亡、主动结束和预算截断。时间成本含模型推理延迟。配置默认受伤也终止本轮，属于策略失败。外部连接故障使整个分组无效，不赋予模型失败奖励。

新增 `place_nearby` 和 `smelt`：前者在附近可达位置放置背包中的工作台/熔炉，并返回坐标；后者使用真实空熔炉、已有原矿和煤/木炭，等待产物并核实背包同步。初次试跑时工具总数由 8 增至 10；之后新增 `attack_entity`，随后增加弓/弩工具，当时共有 12 个工具，见 [近战工具](combat.md) 和 [远程武器](ranged.md)。没有给模型执行代码、管理员命令、直接发物品或自动补材料的入口。初始化控制器可以设置场景，模型执行阶段不能。

初始观察会对已加载区块执行固定资源预扫描，列出少量木材、石头、煤矿、铁矿和工作站。它受客户端加载范围限制。此预处理和新增工具改变了模型输入，不能把此前木板平台基线直接当成这套环境的训练前对照。

## 快照和运行所有权

`rl-resources-train-v2` 与 `rl-resources-eval-v2` 使用不同出生点和木材；这是受控平地资源任务，不代表自然世界探索或广泛泛化。场景包含木材、石头、煤矿和铁矿，无刷怪。创建快照前正常备份完整原世界；准备后清除控制器自己拥有的 AIMCRL 玩家存档。创建后保持停服。

恢复时验证快照文件 SHA-256，保留被替换的世界，复制后再次核验。连接后再核实实际出生位置、空背包和完整生命/饥饿。分组还会比较实际初始状态，差异将中止分组。管理员控制命令带 FIFO 完成标记和方块检查；这些检查仍需下一轮真实服务端验收。

控制器全程持有独占文件锁，旧版 baseline 重置脚本也遵守此锁。训练客户端退出时关闭 bot，并正常停服。`data/backups/` 和 `data/rl-worlds/` 保留恢复材料，长实验前应规划磁盘预算；本版本不会自动删除这些历史文件。控制器只允许本项目 `127.0.0.1:25565` 的独立服务端，不会自动安装 Minecraft。

## 优化边界与算法

首版只有一个可训练的工具决策模型，底层技能是确定性执行器；任务接口、逐步轨迹和策略版本可以供以后 planner/actor 分层使用，当前没有同时训练两级模型。

当前共有 19 个工具，新增背包/箱子操作和终止式 handoff，详见 [背包与交接](inventory-handoff.md)。耐久度和槽位参与组内初始状态比较。交接不自动调用 planner，现有资源奖励仍将未完成的交接按失败处理；合理交接评分尚需任务级 evaluator。

`training/` 是自定义同步、多轮轨迹分组 GRPO 实现，没有调用 TRL。每组 G 个完整 episode 使用同一任务、同一快照、同一策略版本，串行重置后采样。按最终累计奖励计算组内标准化 advantage；零方差分组跳过更新。每个回复保存精确 prompt/completion token、旧策略逐 token log probability、可选参考概率和解析结果。只给 completion token 分配损失，系统提示、观察、工具返回不作为预测标签。

损失使用逐 token 新旧概率比和 clipped surrogate；每条完整轨迹等权，轨迹内所有回复 token 取均值，累积整个分组后更新一次。第一版限定每个新分组一次优化步骤。KL 可选，默认 beta=0；启用后参考策略为关闭适配器的冻结基座，使用 k3 估计。组内采样和更新之间不改权重。采样固定 temperature=1、top_p=1、top_k=0，避免截断采样分布与训练概率不一致。不同于支持任意采样参数的通用推理入口。

默认 Qwen3.5-4B 固定官方 revision 和权重校验，NF4 双重量化、BF16 计算、LoRA rank=8，只更新文本 Linear 层的适配器，冻结基座和视觉塔。启用梯度检查点，关闭 dropout；根据实际模块名选择目标并记录。也支持将配置切换为模型目录中已校验的 Qwen3-4B-Instruct-2507，以及 `quantization=none`；不能假定 BF16 训练在 16GB 显存中能运行。配置检查不加载模型。PEFT、bitsandbytes 依赖单独锁定，现已安装并通过真实冻结模型的 NF4 推理；GPU 反向传播与更新仍未验证。

## 显式运行步骤

以下命令供之后联调用，不由导入或 validate 自动执行。在授权实验主机使用 `source scripts/env.sh` 后运行。先检查代码：

```bash
python3 -m training.cli validate --config configs/rl/train-qwen35.json
npm run typecheck
npm test
python3 tests/test_rl_training.py
```

GPU 主机安装阶段应先预览锁定依赖的变化，再显式安装；依赖锁针对 Linux x86_64 / Python 3.13 / CUDA 13.0：

```bash
uv pip install --python "$AIMC_PYTHON" --require-hashes --dry-run --index https://download.pytorch.org/whl/cu130 --index https://pypi.org/simple --index-strategy unsafe-best-match -r environments/rl-requirements.lock
uv pip install --python "$AIMC_PYTHON" --require-hashes --index https://download.pytorch.org/whl/cu130 --index https://pypi.org/simple --index-strategy unsafe-best-match -r environments/rl-requirements.lock
```

创建两个固定场景会控制独立服务端并修改测试世界，仅需首次执行；已有快照不覆盖。plan 只输出初始化指令，不连接服务器：

```bash
python3 scripts/rl_fixture.py plan --fixture rl-resources-train-v2
python3 scripts/rl_fixture.py create --fixture rl-resources-train-v2
python3 scripts/rl_fixture.py create --fixture rl-resources-eval-v2
```

先用相同量化、提示、工具、采样、预算和场景收集未训练对照：

```bash
"$AIMC_PYTHON" -m training.cli collect --config configs/rl/train-qwen35.json --output runs/rl-frozen-smoke
```

完成真实技能链、模型前后向和显存检查后，再显式启动首组更新：

```bash
"$AIMC_PYTHON" -m training.cli train --config configs/rl/train-qwen35.json --output runs/rl-train-smoke
```

默认 max_groups=1、group_size=4、总运行上限 3600 秒；因此只跑所选任务中的第一个任务，是烟测预算。max_groups 至少 4 才轮到四个任务，正式实验应另外审定预算。episode 默认最多 32 次工具决策、600 秒，单工具 120 秒。预算不是硬实时保证：正在进行的 GPU 算子及正常停服收尾可能超出截止时刻；积累梯度前和优化步骤前会再次检查，不在预算耗尽后开始新更新。

评估需另存配置，将 split 改成 eval，运行 collect；train 拒绝 eval。每次 output 必须是 runs/ 下全新目录，保留完整源码包/摘要、配置、模型版本、轨迹、分组结果、适配器和优化器状态。评估训练后模型时，在 collect 命令上追加 `--adapter runs/rl-train-smoke/group-0000/adapter`；读取同组 checkpoint.json 校验基座、量化和完整 policy 配置，并核对适配器键及形状。该加载路径尚未在真实 Qwen 适配器上验证。当前不提供断点续训或跨主机采样池。分组失败不自动重试，保留错误和已完成记录。训练前后必须使用相同评估配置和固定场景，分别保存结果。

## 验证范围

初版仅做静态检查、模拟端口测试与 CPU 玩具策略的损失/梯度验证。之后按用户请求完成了真实技能链和冻结模型试跑，详见 [首次原型试跑](prototype-evaluation-20261101.md)。没有进行真实模型训练。CPU 测试覆盖 clipping、KL、completion 对齐、真实 optimizer.step、冻结参数不变及组内一致性。真实熔炼、快照恢复和 Qwen3.5 NF4 冻结推理已通过对应运行样本；QLoRA GPU 梯度、优化更新和真实适配器评估仍待联调。

依赖/API 参考：[Mineflayer](https://github.com/PrismarineJS/mineflayer/blob/master/docs/api.md)、[PEFT 量化](https://huggingface.co/docs/peft/en/developer_guides/quantization)、[PEFT 0.21.0](https://pypi.org/project/peft/0.21.0/)、[bitsandbytes 0.50.0](https://pypi.org/project/bitsandbytes/0.50.0/)。
