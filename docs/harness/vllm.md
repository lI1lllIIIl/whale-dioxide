# vLLM 冻结生存评估

`training.survival_eval` 可选择进程内 `AsyncLLM` 后端。Task 与 Thinking 共用一份固定 revision 的 9B 底座，按请求使用各自的原生 chat template、Thinking 开关和 LoRA；Interrupt 使用独立 4B 引擎。各角色的历史与任务上下文仍由现有 harness 管理。模型输出沿用现有工具解析，游戏 HTTP API 不变。

多世界采样使用 `evaluation.world_concurrency`，引擎连续批处理容量使用 `evaluation.inference.max_num_seqs`，两者默认 1。增加容量复用同一组 9B+4B 引擎；一个世界超时只中止其 request。配置、策略版本屏障和 HF 通路边界见 [世界并行说明](world-concurrency.md)。

这条评估入口只做冻结推理，不提供 optimizer、critic 或 reference likelihood。Thinking PPO 可用独立的 `training.vllm_thinking` 入口，先完成 vLLM 世界采样并退出推理进程，再用 HF/PEFT 评分和优化，见 [分阶段训练说明](survival-fragments.md#vllm-采样与-hf-ppo-分阶段运行)。共享配置保留 `hf` 默认值；独立评估时显式选择 `vllm`，使用项目的统一 Python 环境。

```sh
source scripts/env.sh
HIP_VISIBLE_DEVICES=0 VLLM_PLUGINS='' "$AIMC_VLLM_PYTHON" -B -m training.survival_eval evaluate \
  --config configs/rl/survival-alternating-9b.json \
  --set evaluation.inference.backend=vllm \
  --output runs/vllm-evaluation-unique-name
```

上面显式选择服务器容器暴露的 GPU 0。本机实测 PyTorch 的 AMD 管理库报告宿主机 8 卡，而 HIP 运行时只暴露 1 卡；不指定可见设备会在 `manual_seed` 处越界。其他主机应按实际设备选择。`VLLM_PLUGINS=''` 关闭第三方插件自动发现；本入口使用 BF16，不需要外部在线量化插件。

`evaluation.inference` 包含 `backend`、`gpu_memory_utilization.task`、`gpu_memory_utilization.interrupt`、`enforce_eager`、`enable_prefix_caching`、`max_context_tokens`、`max_num_seqs`、`attention_backend` 和 `gemm_tuning_file`，均可通过现有 `--set` 在运行前覆盖。显存比例按整张 GPU 计算；Task 的份额由 Task/Thinking 共用。当前 9B 评估配置分别为 0.55、0.35。两个引擎的比例之和需小于 1。

当前 9B 评估配置通过 `evaluation.inference.max_context_tokens=131072` 为三个角色指定 128K 总窗口（输入加预留输出），同时用于请求预算检查和 vLLM 的 `max_model_len`。省略该参数或设为 `null` 时沿用各角色 policy 的窗口。覆盖按当前评估配置应用，不改写 checkpoint 或训练配置；HF 评估也采用同一请求预算覆盖。vLLM 启动仍须通过模型长度与 KV 缓存容量检查。角色输出上限、历史保留规则不随窗口增大而改变。

Thinking 输出上限 2048，基础 Task policy 为 512，Interrupt 为 256；加载 checkpoint 时沿用其 policy 的输出上限。采样 seed、temperature/top_p/top_k、EOS、工具和原生 prompt 编码沿用现有实现。每次取消只 abort 对应请求并等待该请求生成器退出，之后向 harness 交接；不再全局暂停引擎，以免影响其他世界。原有 110 秒单次生成上限仍然有效；单局默认 600 秒，整轮默认 1800 秒。首次加载、编译与游戏运行耗时分别记录。

运行 manifest 保存所选后端与引擎设置、vLLM 版本、官方底座 revision、adapter 实际哈希/策略版本及引擎共享关系。每次生成保存 token IDs、解析结果、首 token 时间与完整生成耗时；这些冻结结果不参与更新。

## 统一训练与推理运行库

自 2026-11-16 起，HF/PEFT 训练和 vLLM 推理共用 `.runtime/vllm-rocm721/venv`。`source scripts/env.sh` 同时设置 `AIMC_PYTHON` 和 `AIMC_VLLM_PYTHON`，加载同一份运行库路径和编译器配置；旧 `.venv-gpu` 路径仅作为指向主环境的兼容软链接，不再保存第二份 Torch。

当前服务器使用 Python 3.12、ROCm 7.2.1，固定官方 vLLM 构建 `0.20.2rc1.dev15+g321fa2d6d.rocm721`，源码 commit `321fa2d6d1644629ac39d173f6393f37e14bf7b4`。Python 依赖及哈希保存在 `environments/vllm-rocm721-requirements.lock`；GPU 包需使用该 commit 的 `https://wheels.vllm.ai/rocm/321fa2d6d1644629ac39d173f6393f37e14bf7b4/rocm721` 索引，不能换成默认最新索引。

HF Qwen3.5 使用 FLA 0.6.0 和 causal-conv1d 1.7.0。它们直接安装到主环境，无需实验目录的 `PYTHONPATH`。`causal_conv1d_cuda` 必须针对主环境的 Torch 重新编译；旧 Torch 2.9.1 的二进制不能用于主环境的 Torch 2.10。编译使用主运行时 sysroot 下的 ROCm 开发头文件与 `hipcc`、系统 LLVM 和已有 `cc` 包装器。安装时禁止用依赖解析替换已固定的 Torch/Triton：

```sh
source scripts/env.sh
runtime="$AIMC_ROOT/.runtime/vllm-rocm721"
export ROCM_PATH="$runtime/sysroot/opt/rocm-7.2.1"
export ROCM_HOME="$ROCM_PATH" HIP_PATH="$ROCM_PATH"
export HIP_CLANG_PATH=/opt/rocm-7.2.1/llvm/bin
export HIP_ARCHITECTURES=gfx1100 PYTORCH_ROCM_ARCH=gfx1100
export CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=2 CXX="$CC"
export CPATH="$runtime/sysroot/usr/include/python3.12:$runtime/sysroot/usr/include/x86_64-linux-gnu/python3.12"
export PATH="$runtime/venv/bin:$ROCM_PATH/bin:$PATH"
uv pip install --python "$AIMC_PYTHON" --no-deps \
  flash-linear-attention==0.6.0 fla-core==0.6.0
uv pip install --python "$AIMC_PYTHON" --no-deps --no-build-isolation \
  --no-binary causal-conv1d causal-conv1d==1.7.0
```

这些命令应在训练、推理进程退出后执行。安装验收包括真实 HF 算子的前后向和同一环境的非 eager vLLM 推理；导入成功不能替代 GPU 执行验收。历史运行记录中的旧 Python 版本、路径和算子选择保留原样。

服务器所需 OpenMPI、hwloc、libevent pthreads、libdw、ROCm profiler SDK/AQLprofile 仅解包到 `.runtime/vllm-rocm721/sysroot`。Triton 编译使用现有 `/opt/rocm/llvm/bin/clang` 与 `ld.lld`；Python 3.12 开发头文件也仅解包到该 sysroot。激活脚本追加库路径并设置 `CC` 到包含这些头文件路径的编译器包装脚本，不安装或覆盖系统包。初始安装记录保存在 `runs/vllm-preparation-20261113T124628Z/`，后续真实运行及工具链补充记录在 `runs/vllm-runtime-check-20261113T133824Z/`。包导入和小矩阵计算通过仅证明运行库就绪，真实模型、LoRA、取消和游戏联调需分别检查运行结果。

## 真实推理检查

### gfx1100 上的 Triton attention 与 GEMM 调优

`configs/rl/survival-thinking-vllm-deepseek.json` 的顶层 `inference` 显式使用 `attention_backend="TRITON_ATTN"`，保留 BF16、LoRA、图编译及 prefix caching。`null` 沿用 vLLM 的自动选择。该硬件上的 9B attention 参数会使默认 ROCm 路径回退；显式选择 Triton 的收益须用相同输入的实际生成测量。

`gemm_tuning_file="environments/gemm/gfx1100-rocm721-bf16-%d.csv"` 让推理 worker 读取离线 TunableOp 表，`%d` 由 PyTorch 替换为设备序号。启动 worker 时启用 TunableOp、关闭在线调优和未调优尺寸记录；启动完成后恢复父进程环境，HF 更新阶段不继承这项设置。表中未覆盖的尺寸使用默认 BLAS 算法。`null` 不设置相关环境变量；配置选择及表来源记录在策略 metadata 和 `environments/gemm/gfx1100-rocm721-bf16.json` 中。

随仓库提供的表只针对 gfx1100、Torch 2.10.0、ROCm 7.2.1 及清单中列出的 rocBLAS/hipBLASLt 版本，覆盖真实 9B/4B 推理记录中的 45 种 BF16 GEMM 尺寸。换硬件或运行库后应重新采集并调优，或把 `gemm_tuning_file` 设为 `null`。调优脚本是 `scripts/experiments/inference_optimization_20261117/tune_gemm.py`；它用独立的 GPU 锁离线搜索，并逐尺寸比较所选算法与默认算法的随机输入输出。

`scripts/experiments/inference_optimization_20261117/benchmark.py` 用当前 `VLLMPolicies` 回放归档的三个角色 prompt token IDs，比较 1、4、8 个同时请求；加载、预热和 profiler 采集均不计入计时批次。`--config` 选择归档模型和 adapter，`--inference-config` 选择当前推理设置，`--inputs` 选择归档输入，`--output` 必须是新目录。加 `--gemm-tuning-file off` 可测仅 Triton 的对照。默认每组重复三次、每请求生成 128 tokens，同时记录单请求 decode token/s、含首 token 等待的总吞吐、TTFT 和 Thinking 的原生采样 logprobs。这是固定提示词的预热后推理测试；真实多世界混合请求及游戏进展需单独评估。

### 早期后端验收记录

2026-11-13 在上述 gfx1100 服务器上使用三个先前 HF 运行的最终请求验证。请求 token IDs 逐个一致，分别为 2024、5357、5483。Task 请求日志早于控制器注入 `logical_task`；对比输入从原始 token 记录恢复该字段，并重新编码确认一致。没有删减上下文或工具。

Thinking 输出 873 tokens，用时 33.77 秒；两个 Task 输出分别为 118/103 tokens，用时 7.21/5.78 秒，三次均解析到原生工具调用。此前 HF 的相同输入分别为 736/179/94 tokens、89.47/27.09/15.68 秒。输出长度不同；按“输出 tokens / 完整生成秒数”计算约快 2.5～3.1 倍，该比率包含 prefill，不能称为纯 decode 速度。

真实 Thinking 在首 token 后取消，等待调度确认和清理用时约 82 毫秒；随后 4B checkpoint-0032（策略版本 64，248 个目标模块、496 个权重张量）完成 164 tokens 的生成并解析到工具调用。这条 4B 请求是无战斗事件的后端探测，不证明实战或任务契约交接成功。

首次图编译/预热有额外成本；9B 和 4B 引擎初始化分别约 161/187 秒，缓存复用后约 9/11 秒。最终对比运行的双引擎完整加载约 103 秒，计入模型校验、加载与进程初始化。具体请求、输出、取消及失败尝试均保存在上述运行目录；游戏联调结果需单独读取该目录的冻结评估 manifest。

同日一局真实自然世界评估保留 600 秒/60 次决策上限，约 378 秒以 `world_turn_budget` 结束；全程含加载、启动和清理约 526 秒。60 次生成全部解析成功，完成 Thinking→Task 切换；18 次导航调用成功，18 次工具调用失败，背包最终为空，reward=0、死亡=0。模型反复将地图类别符号用于方块名称，采集未取得进展。该局没有触发战斗事件，因此不能把它当成自动战斗接管验收。世界已保存，游戏端口、控制锁、tmux、GPU 占用进程均已释放；原训练环境的完整包清单和原 4B adapter 哈希保持不变。
