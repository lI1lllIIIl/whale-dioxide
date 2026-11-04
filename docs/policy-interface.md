# 评测与 GRPO 的公共策略接口

2026-11-01：新 function call 评测、冻结轨迹采集和 GRPO 训练现在共用 `HFPolicy` 与 `training/interface.py`。只有训练入口打开 LoRA 梯度和优化器；评测入口加载同样结构的策略并冻结全部参数，可通过 `--adapter` 评测训练后的适配器。

## 公共设置

- 模型配置：`configs/policy/qwen35.json` 和 `qwen3.json`。当前训练及轨迹评估配置引用同一份 Qwen3.5 profile；配置读取后保存完整解析值，后续修改 profile 不会改写旧实验记录。
- 默认 NF4 双重量化、BF16 计算；LoRA rank 8、alpha 16。temperature=1、top_p=1、top_k=0，关闭思考和 dropout，无约束解码。
- 上下文上限 8192 tokens，输出上限 512 tokens，保留最多 3 个完整历史轮次；生成上限 110 秒，轨迹总预算不足时可缩短。
- 公共提示词：`configs/policy/system-prompt.txt`。Python 评测/采样与普通 TypeScript agent 均从该文件读取，不再分别维护提示词。一次决策与多步任务的区别由任务目标及 episode 预算表达。
- 工具只来自 `src/tools.ts`。评测和 GRPO 使用相同的 strict 工具包装、官方 chat template、EOS 集合、原生输出解析和 completion token 概率计算。

`sample_decision` 负责组织 system、历史和 `{goal,state,memory}`（没有记忆时省略 memory）。每条 episode 有独立事实缓存，先裁剪完整历史轮次，再按明确的预算省略标记压缩记忆视图；它不执行工具、不改奖励。原子任务评分与 RL 奖励仍保留各自职责。

后续 Actor 场景加入非空背包与任务级评分，参见 [场景集](actor-scenarios.md)。公共观察现在使用紧凑 JSON 编码，减少满背包时的空白开销，字段保持完整；编码版本参与接口摘要，旧摘要不能直接混用。

## 可比性与记录

评测结果、RL manifest 和 episode 保存公共接口摘要，包含解析后的 policy 配置、完整提示词、工具 schema 和生成限制。新 checkpoint 也保存摘要；重新加载时若提示词、工具或配置不匹配，在决策前拒绝继续。旧 checkpoint 没有摘要时仍兼容既有基座/配置检查，但不能据此声称已验证完整接口相同。

同一任务、同一观察、同一历史和种子会经过同一条请求构建路径。评测任务、真实轨迹预算、奖励函数及场景仍需要单独保持一致，不能仅凭接口摘要相同就把不同任务的成功率合并。

此前 BF16、temperature=0.7 和不同提示词下的结果保持原样，是接口统一前的历史证据；不能把其数值直接当作新 GRPO 的训练前对照。精确重现旧结果应使用各 run 内的源码归档与配置。`local_model_server.py` / `run_local_baseline.py` 保留为早期 HTTP 基线入口，当前研究评测不再依赖该服务。

## 离线检查与后续入口

以下操作不加载模型、不连接游戏、不创建实验目录：

```bash
python3 scripts/evaluate_function_calls.py --model qwen35 --validate
python3 scripts/run_function_call_baseline.py --tag offline-check --validate
python3 -m training.cli validate --config configs/rl/train-qwen35.json
python3 tests/test_policy_interface.py
```

之后运行新评测，仍须在已准备 GPU 环境的主机加载 `scripts/env.sh`，并使用全新输出目录：

```bash
"$AIMC_PYTHON" scripts/run_function_call_baseline.py --tag unified-baseline
```

该命令依次直接加载两个冻结模型，不启动 HTTP 模型服务。完整评测包含真实游戏任务，会恢复专用测试世界并在每题结束后关闭测试服。

也可只选一个模型、仅做固定输入评测，或添加 `--live` 运行真实任务：

```bash
"$AIMC_PYTHON" scripts/evaluate_function_calls.py --model qwen35 --output runs/unified-qwen35
```

训练后评测同一检查点可添加 `--adapter runs/TRAIN/group-0000/adapter`；profile 必须与该检查点完全一致。GRPO 的 `collect/train` 命令继续使用同一份训练配置，profile 不因模式自动切换。

## 本次验证边界

新增 5 项离线接口测试，检查评测与轨迹采样的实际请求参数、提示词、工具包装和样本一致；检查配置共用、历史裁剪、接口变动检测及离线校验不加载模型。测试策略为明确的测试替身，不代表真实 GPU 推理或反向传播验收。

30 项 TypeScript 测试、严格类型检查、5 项原子任务评分测试、6 项原生解析测试与工作区检查通过。RL 契约测试 8 项通过，2 项因本地无 PyTorch 跳过。本次没有启动模型、游戏服务器、评测实验或训练；NF4 下两个真实模型的统一入口运行仍需后续验证。

Actor 场景接入后，公共历史编码进一步压缩为目标、助手函数调用和工具实际结果，不再重复旧观察和每条工具结果的 before/after；助手随调用附带的解释不进入历史，完整轨迹仍保存。最新状态保留全部槽位/耐久。该历史编码版本也参与接口摘要，详见 [场景验收记录](actor-scenarios.md)。


2026-11-02：当前上下文版本为 `private-facts-v2`，观察编码为 `stable-json-v2`。固定保留目标、当前完整语义观察，结构化记忆最多缓存 8 个容器、8 条已确认操作和 8 类失败。只保存实际反馈，不引入私有场景答案；槽位、数量、耐久度和 item_key 不改写。历史为空时仍可提供先前的箱子结果。

模型输入去除 observed_at、tick、工具耗时等运行元数据，历史原生调用 ID 统一编号并保持调用／反馈匹配；原始轨迹日志保留原值。模式进入 payload 仍是显式数据，不由缓存暗中传递。内存裁剪会标明省略项，失效容器移除旧槽位／物品标识并要求重新检查。提示词和新编码版本都纳入接口摘要，因此旧适配器不能作为接口不变的续训基线。
