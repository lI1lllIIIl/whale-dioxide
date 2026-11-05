---
name: aimc-remote-setup
description: 在一台空白的远程 GPU 主机上从源码包搭建 AIMC stage-one RL 实验环境（Node/Java/uv、GPU venv、Qwen3.5-4B、1.20.4 服务端与 4 个 fixture 实例、并行 rollout 冒烟）。当需要上传代码到 ssh root@localhost -p 2222、重建远端实验环境、或复现 parallel rollout 时使用。
---

# AIMC 远端实验环境初始化

把工作区源码包部署到远端 GPU 主机，装好运行时、Python/GPU 依赖、模型、Minecraft 服务端与多实例 fixture，
最后用 `train-stage1-parallel-test.json` 验证一次「4 条轨迹并行 + 单次组更新 + checkpoint」。

最近一次完整执行（新主机迁移 + 并行冒烟）的记录见
[`docs/stage1/rl-smoke-20261105.md`](../../../docs/stage1/rl-smoke-20261105.md)。

## 0. 约定

| 项 | 值 |
|---|---|
| 远端入口 | `ssh root@localhost -p 2222`（宿主机 ssh_config 有权限问题，命令都加 `-F /dev/null`） |
| 工作区 | `/workspace/aimc`（远端为空时新建 `/workspace`） |
| 环境入口 | `source scripts/env.sh`（导出 `JAVA_HOME`、`AIMC_PYTHON`、缓存目录，不改启动文件） |
| 实例 | 0 = 25565 + `servers/aimc-1.20.4` + `data/fixtures`；实例 N = 端口 `25565+N`、目录加 `-N` 后缀 |
| 并行 rollout | 1 组最多 4 条轨迹，用实例 1–4（25566–25569），主进程做单次组更新 |

远端操作建议统一写成一次 `ssh ... 'bash -s' <<'EOF' ... EOF`，避免多次往返。
所有 URL 与哈希以 `environments/runtime-components.json`、`environments/*.lock`、
`environments/local-baseline-models.json` 为准，不要临时改版本。

## 1. 打包与上传

本地（当前 checkout）执行：

```bash
python3 scripts/workspace.py bundle --output dist/aimc-workspace-$(date +%Y%m%d).zip
sha256sum dist/aimc-workspace-*.zip | tail -1
scp -F /dev/null -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -P 2222 \
  dist/aimc-workspace-<date>.zip root@localhost:/root/
```

远端：

```bash
sha256sum /root/aimc-workspace-<date>.zip          # 必须与本地一致
mkdir -p /workspace && cd /workspace && unzip -q -o /root/aimc-workspace-<date>.zip
```

源码包不含 `servers/`、`models/`、`data/`、`runs/`、`node_modules/`、`.runtime/`、`.venv-gpu/`，这些都要在远端重建。

## 2. 运行时：Node 24.21 / Temurin JRE17 / uv

下到 `.runtime/downloads/` 并逐个校验 SHA-256，再解压并建三个固定软链（`env.sh` 依赖它们）：

```bash
cd /workspace/aimc && mkdir -p .runtime/downloads
fetch() { url=$1; out=$2; sha=$3
  [ -f "$out" ] || curl -fLsS --retry 3 --connect-timeout 15 -o "$out" "$url"
  echo "$sha  $out" | sha256sum -c -; }
fetch https://nodejs.org/dist/v24.21.0/node-v24.21.0-linux-x64.tar.xz \
  .runtime/downloads/node-v24.21.0.tar.xz fd8e59d5a511510f6a298afb548f18c7d2b1be404d8b4a27d94fbe49f56cb2d6
fetch "https://github.com/adoptium/temurin17-binaries/releases/download/jdk-17.0.21%2B9/OpenJDK17U-jre_x64_linux_hotspot_17.0.21_9.tar.gz" \
  .runtime/downloads/temurin17.tar.gz 9f41bf88c7900c7097444a1bdeb84146ae692bc08842490ab098063c74bf9a8a
fetch https://github.com/astral-sh/uv/releases/download/0.13.6/uv-x86_64-unknown-linux-gnu.tar.gz \
  .runtime/downloads/uv-0.13.6.tar.gz f29c3e94ffabd7e6f3ba521dba169a9b7ec12100bf3257087f0f24f6123f3645

tar -xJf .runtime/downloads/node-v24.21.0.tar.xz -C .runtime
tar -xzf .runtime/downloads/temurin17.tar.gz   -C .runtime
tar -xzf .runtime/downloads/uv-0.13.6.tar.gz   -C .runtime
ln -sfn node-v24.21.0-linux-x64              .runtime/node
ln -sfn 'jdk-17.0.21+9-jre'                  .runtime/java17   # 解压名不是 java17
ln -sfn uv-x86_64-unknown-linux-gnu          .runtime/uv
. scripts/env.sh && node --version && java -version && uv --version
```

坑：Temurin 的 tarball 解压成 `jdk-17.0.21+9-jre`，写死 `java17` 软链会静默回落到系统 Java 21。
`uv` 二进制自报 0.13.4 但仍匹配锁里的 0.13.6 SHA-256，属正常。

## 3. Node 依赖与离线验收

```bash
cd /workspace/aimc && . scripts/env.sh
npm ci --ignore-scripts
npm run typecheck
npm test
python3 scripts/workspace.py check
```

三项必须全绿再往下走；`check` 只做静态校验，不连服务器。

## 4. GPU venv（PyTorch cu130 + RL 依赖）

```bash
cd /workspace/aimc && . scripts/env.sh
uv venv --python /usr/bin/python3 .venv-gpu
uv pip sync --python .venv-gpu/bin/python --require-hashes environments/gpu-requirements.lock \
  --index https://download.pytorch.org/whl/cu130 --default-index https://pypi.org/simple
uv pip sync --python .venv-gpu/bin/python --require-hashes environments/rl-requirements.lock \
  --index https://download.pytorch.org/whl/cu130 --default-index https://pypi.org/simple \
  --index-strategy unsafe-best-match          # 必须加，否则 idna==3.20 无解
uv pip check --python .venv-gpu/bin/python
.venv-gpu/bin/python -c "import torch,transformers,peft,bitsandbytes;print(torch.__version__,torch.version.cuda,torch.cuda.is_available(),transformers.__version__)"
```

期望 `2.14.1+cu130 13.0 True 5.22.1`，全部 57 个包兼容。
`causal-conv1d` / `flash-linear-attention` 是可选的加速内核；不装也能跑，只是 Qwen3.5 会走
PyTorch 参考实现并在日志里打印 fallback 警告。要装就用 `TORCH_CUDA_ARCH_LIST=8.0`（A100）
/ `12.0`（RTX 50 系）编译，否则会全架构编译十几分钟。

## 5. 模型（Qwen3.5-4B，固定 revision）

```bash
cd /workspace/aimc && . scripts/env.sh
setsid nohup .venv-gpu/bin/python scripts/download_baseline_models.py \
  > .runtime/model-download.log 2>&1 < /dev/null &
tail -f .runtime/model-download.log      # 直到 "All selected checkpoint files verified."
```

脚本走 `hf-mirror.com`，按 HF 元数据逐文件校验（权重用 LFS SHA-256）。
它会把 Qwen3-4B 和 Qwen3.5-4B 都下下来（合计约 17 GB）。
Qwen3.5 两个分片应与 `environments/local-baseline-models.json` 一致：

- `model.safetensors-00001-of-00002.safetensors` = `26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61`（约 5.33 GB）
- `model.safetensors-00002-of-00002.safetensors` = `cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188`（约 3.99 GB）

落盘路径：`models/Qwen3.5-4B/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/`，与 `configs/policy/qwen35.json` 的 `model_dir` 对应。

## 6. Minecraft 1.20.4 服务端（实例 0）

```bash
cd /workspace/aimc && mkdir -p servers/aimc-1.20.4 && cd servers/aimc-1.20.4
curl -fLsS --retry 3 -o server.jar \
  https://piston-data.mojang.com/v1/objects/8dd1a28015f51b1803213892b50b7b4fc76e594d/server.jar
echo "8dd1a28015f51b1803213892b50b7b4fc76e594d  server.jar" | sha1sum -c -
echo "c03fa6f39daa69ddf413c965a3a83084db746a7a138ce535a693293b5472d363  server.jar" | sha256sum -c -
```

还需要（可以从另一台已在用的机器 `scp` 过来，或按下面的关键字段手写）：

- `server.properties`：`server-ip=127.0.0.1`、`server-port=25565`、`online-mode=false`、
  `level-seed=0`、`max-players=2`、`view-distance=6`、`simulation-distance=4`、`spawn-protection=0`、
  `difficulty=normal`、`gamemode=survival`、`level-name=world`。
- `eula.txt`：`eula=true`（只有用户明确同意 Minecraft EULA 后才能写；本项目的同意记录在
  `docs/remote-environment.md`，2026-10-31）。
- 空 JSON：`ops.json` `{}`、`whitelist.json` `{}`、`banned-ips.json` `[]`、`banned-players.json` `[]`。

首次启动生成世界（`python3 scripts/baseline_fixture.py start`）：

```bash
cd /workspace/aimc && python3 scripts/baseline_fixture.py start
```

坑：脚本给首次启动的等待窗口只有 60 s，而空世界生成实测约 60.6 s，会误报
`Server startup timed out`。看到这个错误先 `tmux capture-pane -pt aimc-server | tail`
或看 `servers/aimc-1.20.4/logs/latest.log` 是否已有 `Done (...)`；有就说明服务端其实起来了，
继续下一步即可（`rl_fixture` 会按需 stop/start）。

## 7. 创建 fixture 并复制实例 1–4

```bash
cd /workspace/aimc
python3 scripts/rl_fixture.py create --fixture rl-resources-train-v2
python3 scripts/rl_fixture.py create --fixture rl-resources-eval-v2
```

每个 `create` 会：停服 → 备份 world → 起服 → 执行区块/方块脚本并做方块校验 → 停服 →
把世界与 manifest 存到 `data/fixtures/<fixture>/`。`create` 拒绝覆盖已存在的 fixture。

再复制出 4 个并行实例（端口 25566–25569）：

```bash
cd /workspace/aimc
for n in 1 2 3 4; do
  port=$((25565+n))
  cp -a servers/aimc-1.20.4 servers/aimc-1.20.4-$n
  rm -rf servers/aimc-1.20.4-$n/logs servers/aimc-1.20.4-$n/world/playerdata \
         servers/aimc-1.20.4-$n/world/stats servers/aimc-1.20.4-$n/world/advancements
  mkdir -p servers/aimc-1.20.4-$n/logs
  sed -i "s/^server-port=.*/server-port=$port/; s/^query.port=.*/query.port=$port/; s/^rcon.port=.*/rcon.port=$((25575+n))/" \
    servers/aimc-1.20.4-$n/server.properties
  cp -a data/fixtures data/fixtures-$n
done
```

每个实例都要能独立恢复同一份 fixture（这是 `validate_group` 的前提）：

```bash
for n in 1 2 3 4; do
  AIMC_INSTANCE=$n python3 scripts/rl_fixture.py restore --fixture rl-resources-train-v2 >/dev/null
done
ss -ltn | grep -E '2556[5-9]'        # 25565 是实例 0；训练只用 25566–25569
```

## 8. 跑通并行 rollout 冒烟

```bash
cd /workspace/aimc && . scripts/env.sh
"$AIMC_PYTHON" -m training.cli validate --config configs/rl/train-stage1-parallel-test.json
"$AIMC_PYTHON" -m training.cli train \
  --config configs/rl/train-stage1-parallel-test.json \
  --output runs/stage1-parallel-test-$(date +%Y%m%d)-v1
```

`--output` 必须是 `runs/` 下不存在的新目录。该配置：navigation 任务、seed 20261098、
1 组 × 4 条轨迹、`parallel_rollouts: true`、`max_run_seconds: 3600`。

成功判据（`runs/stage1-parallel-test-*/` 下）：

- `manifest.json` 的 `status` 为 `completed`，`optimizer_steps: 1`；
- `group-0000/parallel-000..003/episode.json` 四条完整轨迹；
- `group-0000/result.json`（`rewards` 四个值、`successes`、`policy_version_after: 1`）；
- `group-0000/checkpoint.json` 以及同目录 `adapter/`、`optimizer.pt`、`rng.pt`；
- 没有任何 `invalid-group.json`。

资源参考（A100-40G / 12 vCPU / 83 GB）：4 个 java 各约 1.5 GB RSS；每个冻结 worker 约 6.8 GB 显存，
协调进程在第一次优化器更新后约 12 GB（NF4 基座 + LoRA 梯度/优化器 + 残留激活缓存）。
因此 4 路并行 = 12 + 4×6.8 ≈ 39 GB，正好压在 40 GB 卡的边上：navigation 这类短任务能过，
gathering 这类长上下文会在第 4–5 组 OOM。40 GB 卡上把 `group_size` 降到 3（见
`configs/rl/train-stage1-3task-parallel-g3-qwen35.json`），并设
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`；trainer 每组 checkpoint 后会清 CUDA 缓存。
首次模型加载约 1 分钟，一个 navigation 组通常几分钟内结束。

## 8b. 训练前后对照评测（并行）

`parallel_rollouts: true` 的 `collect` 会为每组启动 `group_size` 个 worker，每个 worker 自己加载
`--adapter` 指定的 LoRA（`policy_version` 会写进 episode）。同一份评测配置在训练前后各跑一次，
seed 不变，才能配对比较：

```bash
cd /workspace/aimc && . scripts/env.sh
# 训练前：基座
"$AIMC_PYTHON" -m training.cli collect --config configs/rl/eval-stage1-3task-qwen35.json \
  --output runs/stage1-eval-base-$(date +%Y%m%d)
# 训练后：最后一组的 adapter
"$AIMC_PYTHON" -m training.cli collect --config configs/rl/eval-stage1-3task-qwen35.json \
  --output runs/stage1-eval-post-$(date +%Y%m%d) \
  --adapter runs/stage1-train-3task-$(date +%Y%m%d)/group-0005/adapter
python3 scripts/summarize_stage1_runs.py runs/stage1-eval-base-* runs/stage1-eval-post-* --compare
```

## 8c. 覆盖式评测（20+ 个不同场景）

小样本评测（3 任务 × 2 组 × 2 条）只能看方向。要评估能力，用**不同场景**而不是重复采样：

- 场景由 `stage1.generator` 从 `scenario_seed = config.seed + group_index` 生成；
  用 eval split 时可以把 `group_size` 设为 1（`read_config` 仅对 eval 放宽），一个场景一条轨迹。
- 先离线挑 seed：枚举 `base+0..N-1`，按 `(family, outcome, difficulty)` 统计覆盖，
  让 6 个任务族都至少包含 blocked 和 recovery 变体。参考 `configs/rl/eval-stage1-coverage-qwen35.json`
  （seed 20260389，20 场景：14 solvable / 6 blocked，12 basic / 8 recovery）。
- 串行跑（一个模型加载）约 56 min/20 场景；base 与 adapter 各一次，再用
  `summarize_stage1_runs.py --compare` 按 family/outcome/difficulty 对比。
- 阻塞型场景（blocked）现在两个策略都是 0 成功：训练集里没有 blocked 样本，模型不会
  在确认资源不可得后请求交接，而是一直试到预算上限。

注意 2026-11-05 之前 `collect` + `parallel_rollouts` 有 bug（组间错误接力 checkpoint、CLI adapter
不到 worker），现已修复并有 `tests/test_trainer_parallel.py` 覆盖；旧版本只能串行评测。

## 9. 常见故障

| 现象 | 处理 |
|---|---|
| `Permission denied (publickey)` | 目标机密钥下发有延迟；等 30–60 s 重试同一命令，不要改用户名或乱试密钥 |
| `Server startup timed out`（首次） | 世界生成略超 60 s 窗口；先看 tmux/最新日志里的 `Done (...)`，起来了就继续 |
| `idna==3.20` 无解 | `uv pip sync` 加 `--index-strategy unsafe-best-match` |
| `java -version` 仍是 21 | `.runtime/java17` 软链指错（应为 `jdk-17.0.21+9-jre`） |
| `Fixture ... already exists` | `rl_fixture.py create` 不覆盖；换新 fixture 名或先人工确认旧 fixture |
| `Group live initial states differ` / `Group mixed fixture_sha256` | 某个实例的 world 或 fixture 副本被改过；重新 `cp -a data/fixtures data/fixtures-N` 并 restore |
| `The isolated server is owned by another controller` | 有残留进程持有 `.runtime/minecraft-control-N.lock`；先 `rl_fixture.py stop` 或结束残留 worker |
| 训练中途 `CUDA out of memory` | 40 GB 卡上 4 路并行 + 12 GB 协调进程会超；把 `group_size` 降到 3、加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，别在同一卡上再叠加别的模型 |
| 端口占用 | 实例 N 固定 25565+N；先 `ss -ltnp` 确认旧服务端/tmux 会话已停 |
| `collect` 并行报 `group-*/checkpoint.json` 不存在 | 旧版 bug（2026-11-05 已修）；更新到含 `rollout_adapter` 的版本，或先退化为串行评测 |

## 10. 收尾与记录

- 远端 `runs/`、`data/fixtures*`、`servers/`、`models/`、`.runtime/`、`.venv-gpu/` **不进源码包**；
  需要复现证据时单独 `tar` 归档或 `scp` 回来。
- 不做超出授权范围的操作：只碰 `127.0.0.1:25565+N` 上的隔离服务端，不修改其他 Minecraft 实例，
  不把模型/密钥写进仓库。
- 环境重建后先跑第 3、8 节的验证，再谈正式的多组训练。
