# 本地模型基线

2026-10-31，在用户授权的 5080 Laptop 实验主机执行。这里的“未训练”指未做本项目的专项微调或 RL；使用官方后训练检查点，不声称官方训练数据中没有 Minecraft 内容。

最终有效记录：

- Qwen3-4B-Instruct-2507：`baseline-qwen3-s101-v2`、`s102-v2`、`s103-v2`，成功 0/3，平均每局 52.7 秒。
- Qwen3.5-4B：`baseline-qwen35-s101-v4`、`s102-v4`、`s103-v4`，成功 3/3，平均每局 68.4 秒。

完整比较位于 `runs/local-baseline-comparison-20261031/report.md` 和 `results.json`。各局有初末状态、工具与模型轨迹、原始生成、实际依赖清单、模型提交和世界快照清单。耗时只描述本次部署：Qwen3.5 未安装线性注意力加速内核，两种架构不能据此公平比较推理速度。

任务是在平坦区域从空背包采原木、合成木板并新增至少 1 个工作台。附近预置 6 个原木，不考察树冠挖掘、自然地形探索或完整通关。每局正常保存并恢复同一份世界快照；初始位置、生命、食物、背包和时间均经过一致性检查。种子由实际 level.dat 核实为 0，但仅靠相同 seed 不足以替代世界快照。

两者使用 BF16、原生工具模板、单并发，关闭思考模式；temperature=0.7、top_p=0.8、top_k=20。每局 32 轮/600 秒，回复上限 1024 tokens，服务上下文上限 16384 tokens。详细设置与权重哈希见 `environments/local-baseline-models.json`。没有约束解码，参数仍由现有游戏工具校验。

手写链 `baseline-script-20261031-v4` 已独立完成原木→木板→工作台。联调修正了掉落物拾取位置、逐份合成与背包同步问题；这些执行层修正在两个模型的有效评测中完全相同。仍未验收全部技能或网络条件。

## 部署诊断记录

所有失败或中断记录均保留。Qwen3 的 v1 两局用于发现 8K 服务上下文与 agent 输入长度不匹配，随后统一 16K，并以 v2 重跑全部 3 局。Qwen3.5 的 v2/v3 全部作为部署诊断排除：

- 官方模板用 Jinja string 过滤器把空值写成 `None`，初版 XML 解析器仅接受 `null`。已兼容两种原生空值，并重放失败输出验证。
- 官方模型配置的 EOS 是 endoftext（248044），而 tokenizer 的 ChatML im_end 是 248046。直接使用模型默认值会跨轮生成。最终显式联合二者，并在进入游戏前验证首次 im_end 准确停止。

最终 Qwen3.5 为 v4 三局。Qwen3 的 JSON 解析分支没有改变，原官方 generation_config 已包含 [151645,151643]，其有效停止条件与最终设置相同。比较脚本检查公共 agent/工具/游戏源码及配置哈希，另存各局适配器哈希，并验证 Qwen3 JSON 分支 AST 一致。并未把不同适配器文件版本报告为同一文件。

这些是协议适配修正；提示词、任务、工具能力、采样设置和每局预算没有按模型表现调整。Qwen3.5 仍有命名、前置条件和过量制作问题，3/3 不能代表稳定的自然场景表现。

## 在实验主机复现

先进入 `/workspace/aimc` 并 `source scripts/env.sh`。当前模型文件和隔离环境已安装；更换主机时需要单独准备服务器与运行时。推理环境可按原 Python 3.13 / Linux x86_64 锁重建：

```bash
uv pip sync --python .venv-gpu/bin/python --require-hashes environments/inference-requirements.lock --index https://download.pytorch.org/whl/cu130 --default-index https://pypi.org/simple --index-strategy unsafe-best-match
python3 scripts/download_baseline_models.py
```

两个索引分别为 PyTorch 官方与 PyPI；锁中的哈希必须匹配。`gpu-requirements.lock` 只含 GPU 基础依赖，直接 sync 它会移除新增推理依赖。

每次仅启动一个模型，保持该前台进程运行；下例使用一个新的日志文件，已有日志不覆盖：

```bash
"$AIMC_PYTHON" scripts/local_model_server.py --model Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --family qwen35 --max-context 16384 --model-dir models/Qwen3.5-4B/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --log .runtime/new-qwen35-generations.jsonl
```

在另一个已加载 env.sh 的终端，使用新 tag 执行 3 局；此命令会正常停止、保存、备份并恢复**专用 aimc-server** 的世界，不要用于有其他用途的服务端：

```bash
python3 -u scripts/run_local_baseline.py --model qwen35 --tag repeat1 --generation-log .runtime/new-qwen35-generations.jsonl
```

Qwen3 对应参数为 `--model Qwen/Qwen3-4B-Instruct-2507`、`--family qwen3`、提交 `cdbee75f17c01a7cc42f958dc650907174af0554`，运行器选择 `--model qwen3`。每次先关闭另一个推理进程，日志与 tag 使用新名称。

固定场景由 `scripts/baseline_fixture.py create` 首次创建，并自动备份原有独立服务器世界；已有 fixture 不覆盖。当前 fixture 已存在，重复测试只用 restore。源码包不包含权重、世界快照和实验结果；跨主机精确复现还需要复制 `data/fixtures/log-platform-v1/`，不能只复制配置中的 seed。
