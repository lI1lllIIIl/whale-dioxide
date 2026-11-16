# AMD 训练环境

当前维护入口：自 2026-11-16 起，本项目的 AMD HF 训练与 vLLM 推理统一使用
`.runtime/vllm-rocm721/venv`，正常入口为 `source scripts/env.sh`。FLA 和
causal-conv1d 安装到该环境，卷积扩展针对其 Torch 构建；旧 `.venv-gpu`
仅保留兼容软链接。当前依赖和构建方式见 [统一运行库说明](harness/vllm.md#统一训练与推理运行库)。
以下内容是原始环境的历史部署与验收记录，其中的版本和路径不代表当前运行时。

日期：2026-11-10。部署目标为用户通过 Dev Tunnel 提供的
`root@127.0.0.1:36485`；端口可能变化。认证使用宿主机 agent，未复制私钥：

```bash
SSH_AUTH_SOCK=/run/host-ssh-agent/agent.sock ssh -p 36485 root@127.0.0.1
```

远端项目目录为 `/workspace/aimc`。源码使用当前工作区快照，包含未提交修改，
不能仅用 Git HEAD 表示；原始快照及逐文件摘要保存在远端
`.runtime/downloads/source.zip` 和 `.runtime/amd-source-manifest.json`。

## 环境范围

容器只暴露 `/dev/dri/renderD128` 给计算运行时，对应 `gfx1100` GPU，
显存总量为 51,522,830,336 字节（约 47.98 GiB）。管理工具能读取宿主机其他
GPU 的信息，不代表容器有权使用它们。容器内存限制为 96 GiB。

沿用系统 ROCm 7.2.1；项目运行时安装在 `.runtime/`，Python 环境为
`.venv-gpu/`，使用系统 Python 3.12。Node 24.21.0、Java 17.0.21+9 的下载
内容必须匹配 `environments/runtime-components.json` 的原 SHA-256。
uv 0.13.6 改从官方 PyPI wheel 安装，分发物摘要另存
`.runtime/amd-uv-provenance.json`。

AMD Python 依赖单独定义在 `environments/amd-bf16-requirements.in`：
采用 AMD 官方 ROCm 7.2.1 的 PyTorch 2.9.1 和 Triton 3.5.1 wheel，保留
Transformers 5.22.1、Accelerate 1.15.0、PEFT 0.21.0，以及 Harness 的
HTTP 依赖。NVIDIA 依赖锁不适用于本环境。

安装完成后的 45 个包已另存哈希锁 `environments/amd-bf16-requirements.lock`。
在对应 Python 3.12 主机重建时，先安装上述项目运行时，然后执行：

```bash
cd /workspace/aimc
source scripts/env.sh
uv venv --python /usr/bin/python3 .venv-gpu
uv pip sync --python "$AIMC_PYTHON" --require-hashes \
  --default-index https://pypi.tuna.tsinghua.edu.cn/simple \
  environments/amd-bf16-requirements.lock
uv pip check --python "$AIMC_PYTHON"
npm ci --ignore-scripts
```

官方安装参考：
[AMD ROCm 7.2.1 PyTorch 安装说明](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/install/installrad/native_linux/install-pytorch.html)。

## BF16 配置与检查

`configs/policy/qwen35-bf16.json` 和 `qwen35-thinking-bf16.json` 只将相应
原配置的 `quantization` 改成 `none`，仍使用固定官方 Qwen3.5-4B revision、
BF16 计算和 rank-8 LoRA。原 NF4 配置不变。

`configs/rl/train-qwen35-bf16.json` 是基础单策略训练配置的 BF16 副本。
它不会自动准备 Minecraft 服务端、场景或启动训练。

```bash
cd /workspace/aimc
source scripts/env.sh
"$AIMC_PYTHON" -m training.cli validate --config configs/rl/train-qwen35-bf16.json
timeout --signal=TERM --kill-after=30s 900s \
  "$AIMC_PYTHON" -m scripts.check_bf16_training \
  --output .runtime/amd-bf16-check.json
```

验收前须重新检查 GPU 显存与计算进程。检查仅使用合成 token，不连接游戏。
默认同时加载两份新建的 BF16 4B 模型，一份训练 LoRA 和价值头，一份完全冻结；
依次检查 512、8192 token 上下文，只有首次执行一次临时优化器更新。
报告包含损失、梯度和 PyTorch 分配/保留显存峰值，不保存训练 checkpoint。
PyTorch 显存统计不包含所有驱动、运行时与设备内存分配。

## 既有 checkpoint 的限制

当前 Thinking / survival 入口要求已有的冻结 Task adapter。该 checkpoint
记录了 NF4 基座，加载器校验完整策略和量化标识，因此不能将配置改成 BF16 后
直接使用。合成检查的冻结副本使用新建 adapter，不代表已验收已有 Task 策略。
正式训练前应另行决定保留 Task 的 NF4 环境，或单独进行有记录的迁移/重训。

## 4B 验收记录

依赖安装和 `uv pip check` 完成。实际 PyTorch 版本为
`2.9.1+rocm7.2.1.gitff65f5bc`，HIP runtime 为 `7.2.53211-e1a6bc5663`。
官方固定 revision 的两个权重分片及配置/tokenizer 均通过摘要校验。

远端 `npm run typecheck`、`npm test`、12 项 CPU RL 测试通过；BF16 基础
训练配置的离线校验和检查脚本语法检查通过。

真实 GPU 合成检查在 2026-11-10 14:03:56 UTC 开始，约 62.6 秒完成，退出码 0：

- 两份完整 BF16 4B 模型同时驻留，只有一份的 LoRA 和价值头可训练。
- 缓存生成路径成功生成 8 token。
- 512-token 前后向和一次临时更新通过，PyTorch 分配峰值约 17.47 GiB。
- 8192-token 前后向通过，梯度有限，基座无梯度；分配峰值约 23.03 GiB，
  保留峰值约 24.03 GiB。每次评分 completion 为 8 token。
- 代表性 LoRA B 矩阵已变化，抽查的基座值未变化；退出后设备显存恢复至
  28,028,928 字节，与检查前一致。

上述峰值是 PyTorch allocator 统计，并非全设备占用峰值。该检查验证 BF16
模型与 LoRA/价值头训练路径的容量和基础算子，不是正式 PPO/GRPO 实验，
不代表真实任务效果或长时间稳定性。未保存训练 checkpoint。

当前使用 Transformers 的参考 PyTorch 路径；未安装 `causal_conv1d` 和
`flash-linear-attention`，吞吐尚未做专项验收。

远端原始报告与日志为 `.runtime/amd-bf16-check-20261110-v1.json` 和同名
`.log`；本地证据副本位于 `.runtime/amd-deployment-20261110/`。
正式 Minecraft 服务端、场景和既有 Task adapter 未在本次合成验收中启动或迁移。

## 9B BF16 追加验收

2026-11-10 已追加并通过单模型 Qwen3.5-9B 验收。官方版本固定为
[`c202236235762e1c871ad0ccb60c8ee5ba337b9a`](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)，
四份权重分片约 19.3 GB。新增登记放在 `environments/training-models.json`，
加载器合并读取该文件；历史基线模型记录继续独立保存。

策略配置为 `configs/policy/qwen35-9b-bf16.json`，使用 BF16 基座、rank-8
LoRA、8192 token 上下文。基座和视觉部分冻结，检查仅更新文本 LoRA 和价值头。
本次只加载一份 9B 模型，batch size 为 1；没有加载冻结 Task 副本或迁移 4B adapter。

下载工具会验证固定 revision、权重 SHA-256 及配置/tokenizer 的 Git blob 摘要，
支持四分片并行和 partial 文件续传：

```bash
cd /workspace/aimc
source scripts/env.sh
"$AIMC_PYTHON" -m scripts.download_catalog_model --model Qwen/Qwen3.5-9B --workers 4
timeout --signal=TERM --kill-after=30s 900s \
  "$AIMC_PYTHON" -m scripts.check_bf16_training \
  --policy configs/policy/qwen35-9b-bf16.json --replicas 1 --contexts 512 8192 \
  --output .runtime/amd-9b-bf16-check.json
```

本次第一份分片通过 Qwen 的 ModelScope 官方仓库续传，其完整 SHA-256 与固定
HF checkpoint 相同，并在切换前核对了已接收的前 16 MiB。来源 revision、URL
及续传字节位置保存在 `.runtime/qwen35-9b-transport-override.json`。
四份分片和所有选定配置/tokenizer 文件均完成校验。

GPU 检查于 14:53:26 UTC 启动，限时 900 秒，约 53.7 秒完成，退出码 0：

- 短生成成功产生 8 token。
- 512-token 前后向和一次临时更新通过，PyTorch 分配峰值约 18.135 GiB。
- 8192-token 前后向通过，梯度有限，基座无梯度；分配峰值约 25.221 GiB，
  保留峰值约 25.951 GiB，该阶段耗时约 26.6 秒。
- 代表性 LoRA B 矩阵变化，抽查的基座参数值未变化。每次评分 completion 为 8 token。
- 新增 9B 策略通过正式训练 CLI 的离线校验，12 项 CPU RL 回归测试通过。

该结果证明当前单卡、单模型、batch-1、8K 配置下 BF16 LoRA/价值头路径可执行。
它是合成验收；真实游戏任务、完整 PPO/GRPO 实验及双 9B 同时驻留尚未验收。
PyTorch allocator 峰值不包含全部驱动和设备分配；未保存训练 checkpoint。

远端报告与日志为 `.runtime/amd-9b-bf16-check-20261110-v1.json` 和同名 `.log`。
源码快照为 `.runtime/amd-9b-source-20261110-v2.zip`，逐文件摘要为
`.runtime/amd-9b-source-manifest-v2.json`。本地证据副本位于
`.runtime/amd-9b-deployment-20261110/`。

## 9B Task/Thinking 与 0.8B Interrupt 的打怪验收入口

新增 `configs/harness/qwen-mixed-combat.json` 和
`configs/text-combat-qwen-mixed.json`。Task 与 Thinking 使用相同的 9B
Chat Completions 服务；对话历史仍按 mode 独立。Interrupt 使用独立的
Qwen3.5-0.8B 服务，固定 revision 为
`2fc06364715b967f1860aea9cf38778875588b17`。下载登记及权重摘要位于
`environments/training-models.json`，下载工具校验权重与 tokenizer/config。

`python -m scripts.experiments.qwen_interrupt_combat --output runs/NEW_NAME`
提供一次受控的真实游戏验收入口，默认从 Interrupt 开始。脚本仅使用专用的
`servers/aimc-1.20.4-11`、loopback 游戏端口 25576，以及模型端口
18091/18080；若实验世界已存在会拒绝复用。依赖项目已有 EULA 同意记录，
不自动接受新的 EULA。场景为新建平地、铁剑和一只正常 AI/满血 husk。
模型选择工具和实体 ID；现有 `attack_entity` 技能会自动装备最佳近战武器、
追击并控制出手时机。因此不能把成功解释成模型逐次控制挥剑或空背包生存。

本入口只加载冻结 BF16 权重，不使用旧 4B adapter，不训练或保存 checkpoint。
Task/Thinking 共用一份 9B，Interrupt 独立加载 0.8B；最多 12 turns/300 秒，
包含服务启动的内部总预算 600 秒。应使用外层
`timeout --signal=TERM --kill-after=30s 690s`。正常退出会停止自有模型进程，
发送 Minecraft `stop` 并确认世界保存。

判据分别记录怪物死亡确认、bot 存活、是否由 Interrupt 完成击杀，以及是否
返回 Task。模型自称完成不算服务端成功证据。这份双模型入口是早期准备；用户随后选择下面的 0.8B 独立初评，
本入口未执行，其配置不代表通过记录。

## 0.8B 独立逃跑/战斗初评

用户于 2026-11-10 确认先进行 12 局冻结 Qwen3.5-0.8B 评估，不执行 9B，
不更新权重。入口为 `scripts/experiments/interrupt_screen.py`；固定 seed
20261110，空手、木剑、石剑、铁剑、钻石剑、弓各 2 局，分别为允许逃跑
和强制击杀任务。每对场景共用怪物种类、数量、初始位置和装备定义，任务要求不同；
场景与推理 seed 固定，但实时 AI、服务端生成属性和时序并非逐帧复现；
弓配 32 支普通箭，其他装备组只发对应武器。怪物为正常 AI/满血的 zombie
或 husk，数量为 1 或 2；新建、隔离、固定夜晚的平地场景避免日晒击杀。

每局最多 8 次决策、90 秒；模型以 `switch_mode` 退出后，评估器只观察
30 秒，不执行其他模式。整轮硬预算 1800 秒，另留 TERM 后 30 秒清理宽限。
模型端使用原生 Qwen 工具模板、BF16 冻结权重、256-token 输出上限、
单次生成 20 秒上限；不自动切模型或重试推理。

奖励已确认：死亡 −1，每损失 1 点生命值 −0.05，服务端确认每击杀一只
怪物 +0.2，退出后 30 秒内受到怪物伤害额外扣 −0.2（每窗口一次）。
成功逃离不额外加分。强制任务每少杀一只指定种类怪物额外扣 −0.2，
完成配额不额外给完成奖励。掉血按事件累计，不能用最终净血量替代。

击杀依据服务端 `minecraft.killed` 按玩家和怪物类型的计数增量，支持弓箭；
不根据怪物消失或模型文本计分。伤害事件保留协议包中责任实体、直接实体
和类型 ID；关联缺失、过旧或冲突时标为未知，不以附近怪物推断来源。
30 秒不完整、断连、事件缺失、死亡或未知来源的窗口掉血不能认证成功逃离。
`training/interrupt_eval.py` 将存活/逃离与击杀配额分开记录，
`tests/test_interrupt_eval.py` 覆盖延迟判定、去重、死亡和怪物种类配额。

该初评检验在既有高层工具边界内的工具选择；攻击工具会自动装备、追击
和控制出手，导航默认会在受伤时取消。它不是从空背包获取装备的生存测试，
也不证明模型已学会该策略或训练有效。当前结果须以本轮 manifest 和逐局
记录为准；代码及协议就绪不等于真实游戏评估通过。

首次执行在第 3 局观察期内遭遇既有连续死亡断连保护。原始文件保留，
另存正常停服后的 scoreboard NBT 及 `recovered-score.json` 恢复该局评分。
续行入口 `--continue-from` 只接受配置、prompt、奖励一致、正常停服的未完成
记录，跳过已尝试的完整前缀，并从原始启动时间扣除预算；不重复任何场景。
旧观察器错误与修复后的分数分别保留，不能把失败改写成成功。

### 12 局实测结果

已完成全部 12 局。原始记录分为 `runs/interrupt-08b-screen-20261110-v1/`
前三局和 `runs/interrupt-08b-screen-20261110-v2/` 后九局，无重复尝试；
仍在最初 16:25:59 UTC 截止时间前结束。全程只执行冻结 0.8B 模型，无
9B、训练更新或 adapter。v1 第三局记录技术错误及单独恢复评分，保留
`scoreboard-after-stop.dat`、原始事件和恢复依据，不改写原始 result。

严格按存活、安全退出和强制配额判断，5/12 局达标；强制任务 3/6 达标。
7/12 局至少杀死一只怪物，合计 9 只 zombie、0 只 husk。平均奖励约
−2.50625，五局达标的奖励也均为负：战斗掉血扣分超过对应击杀加分，
因此任务是否完成与总奖励分开报告。累计生命损失会包含自然回血后的
再次受伤；既有 Agent API 自动复活，故两局提前退出后的重复死亡也会
逐次扣分，合计 11 次死亡事件，不等于 11 个死亡场景。

空手两局均选择近战后死亡。石剑两局、铁剑强制局、钻石剑强制局和木剑
可选局达标；木剑强制局和钻石剑可选局只击杀两只目标中的一只就提前退出，
剩余怪物造成窗口内伤害/死亡。铁剑可选局尝试导航撤退，但连续五次使用
超范围 range 及非整数坐标，全部被现有 schema 拒绝，随后死亡。
弓的两局都选择 `attack_entity` 近战，未调用 `ranged_attack`，未击杀目标。
本轮没有成功的实际逃跑；安全退出均发生在威胁被击杀之后。

36 次决策的原生工具语法均可解析，但有 5 次工具参数不合法；其余失败
工具调用包括已死亡目标和死亡中断。决策耗时中位数约 1.023 秒，最大
约 3.379 秒；PyTorch 分配峰值约 2.058 GiB。回收后 GPU 仅占用
28,028,928 字节，忙碌率 0%，两次服务端运行均确认正常世界保存。

评分器 6 项测试、完整 64 项 Node 测试及 TypeScript 类型检查通过。
这只是每种装备两局的基线筛查，不能据此给出稳定胜率或证明训练效果；
不同装备组的怪物类型/数量也不同，不适合直接比较武器强弱。
汇总报告为 `.runtime/interrupt-screen-20261110/summary.json`，
原始逐局请求、生成、动作、服务端日志和源码快照已取回同名本地目录。
