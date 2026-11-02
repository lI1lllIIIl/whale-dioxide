# 远程主机与 Colab 接入

本项目已在用户授权的 SSH 主机安装独立 Node、Java 及 PyTorch GPU 环境，具体版本和验收范围见 [远端环境记录](remote-environment.md)。在该主机先执行 `source scripts/env.sh`。用户明确同意 EULA 后，独立 Minecraft Java 1.20.4 服务端已启动，真实 bot 连接与 observe 状态读取已通过；已完成两个本地模型各 3 局有效评测，见 [本地模型记录](local-baseline.md)；未请求外部模型 API。其他实验主机仍需单独准备运行时。

## 迁移与依赖

运行 `python3 scripts/workspace.py bundle --output dist/aimc-workspace.zip`，上传后解压得到 `aimc/`。源码包包含锁文件、源码、测试、配置、手写计划、文档和视觉历史；不包含运行依赖、服务器世界、模型资产或实验结果。

在实验主机的工作区中运行：

```bash
npm ci --ignore-scripts
npm run typecheck
npm test
python3 scripts/workspace.py check
```

锁定依赖通过 npm 获取，不自动安装 Minecraft/Java，不启动服务。工作区工具使用 Python 标准库和 Node 原生 TypeScript。默认不需要渲染或 GPU；若模型自托管，其 GPU 需求由另一个部署方案决定。

## 服务端

使用专门的测试服务器，不修改已有 Minecraft 实例。自行准备服务端、世界和登录方式，将 configs 中的 host、port、username、version、auth 改为真实值。默认 offline 仅表达受控测试服务器的计划登录方式，不能据此假定其他服务器允许该方式。microsoft 登录由 Mineflayer/其协议库处理，认证缓存属于实验主机，不放入源码包。

agent 执行器连接已运行服务器，不接受 EULA 或重置世界。本次环境安装另行准备了独立服务端与启动脚本，启动脚本检查用户已同意 EULA 后才运行。记录 fixture_id、真实 seed（如果实验控制器知道）和世界快照来源。配置中 world_seed=null 表示未知，agent 没有查询它的工具。

## 手工验证

先用 README 中的 call observe，然后用 script 模式验证技能链。没有模型服务也能做这两步。只有完成实际技能测试后，才将模型实验结果用于比较规划能力。

## 模型服务

配置以下实验主机环境变量，不在文件中保存密钥：

- `AIMC_MODEL_ENDPOINT`：完整 HTTP(S) Chat Completions 地址，包括 `/chat/completions` 路径。
- `AIMC_MODEL`：服务实际提供的模型标识。
- `AIMC_MODEL_API_KEY`：需要认证时设置；本地无认证服务可以不设置。

服务需要支持 messages、function tools、tool_call_id、strict schema、parallel_tool_calls=false 与 max_completion_tokens。兼容范围需以实际服务验收；不支持时返回明确错误，不自动换模型或协议。没有默认付费模型，也不会自动重试请求。

按 README 准备新的记录目录后执行 run。SIGINT/SIGTERM 请求取消当前动作；超时无法收敛时会断开游戏连接并结束本轮。默认受伤就中断，可在实验设计中明确修改 stop_on_damage 后重新准备记录。

## Colab

上传整个源码包并打开 `notebooks/remote_preflight.ipynb`。它只检查 Node/Python、工作区和运行时信息，不安装依赖、不启动游戏。Colab 需要另外配置 Node 24；不能假设默认镜像已满足条件。

可以从 Colab 连接独立的测试服务器，或在具备条件的运行时另行准备服务器。当前没有 Colab 一键部署方案。运行记录和世界快照需另行持久化；源码 notebook 保存不代表运行时文件已保存。资源和存续时间并不保证。[Colab FAQ](https://research.google.com/colaboratory/faq.html)

## 记录与恢复

先 prepare-run，再执行一个 episode。启动时核对准备时的源码、配置、来源和压缩包哈希；源码有变动就重新准备目录，不覆盖旧记录。保存 events.jsonl、result.json、memory.json、episodes.csv、report.md 和 manifest.json。

首版不自动续跑 interrupted/running 记录，也不自动重连。进程被强制杀死时可能保留 running 状态，需作为中断证据归档，不能改写为 completed。下一轮重置世界并使用新目录。
