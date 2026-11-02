# 远端环境安装与验收

记录日期：2026-10-31。用户授权的实验主机为 `art1st@10.88.0.1:19122`，工作区 `/workspace/aimc`。本会话通过 `/run/host-ssh-agent/agent.sock` 认证，没有写入私钥或修改 SSH 配置。

## 已安装

- Node.js 24.21.0 / npm 11.19.0，位于 `.runtime/node/`。
- Temurin JRE 17.0.21+9，位于 `.runtime/java17/`。
- uv 0.13.6，位于 `.runtime/uv/`。
- 锁定的 97 个 Node 依赖已安装，`npm run typecheck` 和 10 项核心测试通过。
- 隔离 Python 环境 `.venv-gpu/`，使用 Python 3.13.11、PyTorch 2.14.1+cu130、NumPy 和 CUDA 依赖，共 30 个包。`uv pip check` 通过。

运行时下载的官方 URL 和校验值保存在 `environments/runtime-components.json`；Node、Java、uv 使用 SHA-256 校验，Minecraft JAR 使用 Mojang 发布的 SHA-1 校验并另存 SHA-256。Python 依赖的版本及分发物哈希保存在 `environments/gpu-requirements.lock`。

没有安装新的 GPU 驱动，没有替换系统 Java 25，没有修改 shell 启动文件，也没有终止原有 Minecraft 客户端。二进制资产和依赖均放在本项目目录，源码包不包含它们。

## 使用

通过 SSH 进入实验主机后：

```bash
cd /workspace/aimc
source scripts/env.sh
node --version
java -version
"$AIMC_PYTHON" -c 'import torch; print(torch.__version__, torch.version.cuda)'
```

`env.sh` 只修改当前 shell 的 PATH、JAVA_HOME、缓存位置并提供 AIMC_PYTHON。退出该 shell 不影响其他应用。Python 包由 uv 管理，无需修改系统 Python。

GPU 环境重新安装命令（先有 uv 和系统 Python 3.13）：

```bash
uv venv --python /usr/bin/python3 .venv-gpu
uv pip sync --python .venv-gpu/bin/python --require-hashes environments/gpu-requirements.lock --index https://download.pytorch.org/whl/cu130 --default-index https://pypi.org/simple
```

该锁针对 Linux x86_64 / Python 3.13，不承诺可直接用于其他平台。该锁只提供 GPU 基础运行时。后续本地基线新增的推理依赖使用 `environments/inference-requirements.lock`，现有环境共 55 个包；没有安装 vLLM、TRL 或训练实现。

## GPU 验收

2026-10-31 09:38:25 UTC，在 RTX 5080 Laptop GPU 上完成一次 `64×64` FP32 矩阵乘法及反向传播，前向与梯度校验均通过。CUDA runtime 为 13.0，设备能力为 12.0，构建包含 sm_120，驱动为 615.78.08。

测试前剩余显存约 11.5 GiB，PyTorch 张量分配峰值约 64 MiB；该峰值不代表 CUDA 上下文和库占用的总显存。原始报告位于 `.runtime/gpu-check.json`。没有加载模型或执行优化器更新。

这证明该环境能执行这一小型 CUDA/自动求导检查，不是模型训练、性能或稳定性实验，也不证明任何模型能装入显存。需要时可使用以下命令重验；低于 2 GiB 空闲显存时脚本会在创建 CUDA 上下文前拒绝运行：

```bash
"$AIMC_PYTHON" scripts/check_gpu.py --output .runtime/gpu-check.json
```

## 独立测试服务端

Minecraft Java 1.20.4 官方 JAR 已准备在 `servers/aimc-1.20.4/`，配置为 `127.0.0.1:25565`、最多 2 个玩家、受控测试用 offline 登录。启动器使用独立 Java 17、最多 2 GiB 堆及 2 个逻辑处理器。

用户于 2026-10-31 在本对话明确回复“同意eula”，已记录同意 [Minecraft EULA](https://www.minecraft.net/en-us/eula) 并设置 `eula=true`。服务端已生成独立世界并启动，使用专用 tmux 会话 `aimc-server`。启动命令为：

```bash
bash scripts/start-server.sh
```

此命令前台运行；正常停止时在服务端控制台输入 `stop` 并等待保存完成。启动后才进行 README 中的 `call observe`，不连接或修改原有客户端世界。


## 真实连接验收

2026-10-31 15:03:26 UTC，执行一次无模型 `call observe`，记录为 `runs/live-observe-20261031/`，状态 completed，连接评分 true。服务器实际记录 AIMC 加入并断开，客户端读取到版本 1.20.4、overworld、位置 (-31.5, 72, 5.5)、生命值 20、饥饿值 20 和空背包。本轮工具调用 1 次，模型调用 0 次。初末状态均在主动断开前采样，connected=true 不表示 bot 在测试后继续在线。

完整证据见该目录的 result.json、events.jsonl、源码与配置快照。此检查只证明连接、初始区块/背包就绪和状态读取，尚未验收导航、采集、合成、模型决策或 RL。服务端独立运行且仅监听本机回环地址。

在实验主机正常停止该专用服务端：

```bash
tmux send-keys -t aimc-server:0 stop Enter
```

等待 `servers/aimc-1.20.4/logs/latest.log` 出现世界和维度保存完成日志，再进行快照或重新启动。不要用此命令操作其他 tmux 会话。


## 本地模型基线

已增加 Transformers 5.22.1、Accelerate 1.15.0，使用原有 PyTorch 2.14.1+cu130。完整 55 包版本见各局 inference-environment.txt，重建使用 environments/inference-requirements.lock。模型权重位于 models/，官方固定提交与权重 SHA-256 位于 environments/local-baseline-models.json。因实验主机无法直连 Hugging Face，下载使用 hf-mirror.com 传输并核对 Git blob / LFS 哈希，模型仍为固定的 Qwen 官方检查点。

Qwen3-4B-Instruct-2507 在固定平台任务中 0/3；Qwen3.5-4B 3/3。两个模型依次进行 BF16 推理，未进行本项目训练或调用外部模型 API。详见 [本地模型评测](local-baseline.md) 和 runs/local-baseline-comparison-20261031/report.md。

评测后推理进程已关闭，GPU 权重已释放；独立测试服保留运行并恢复到干净的 log-platform-v1 场景。测试前的独立服务器世界已备份在 data/backups/，各局世界保存于 data/baseline-worlds/。原有其他服务器与客户端未由本次评测操作。
