# AIMC · Minecraft 键鼠智能体研究

目标是逐步构建能够通关 Minecraft 的 bot，所有游戏操作通过键盘和鼠标动作完成。先复现已有 actor 的能力，再研究 planner 如何安排、检查和修正子任务；不要求方法创新。

**当前状态：研究工作区已准备，尚未部署游戏或模型环境，尚未运行游戏实验。** 这里的配置是实验设计，工具只负责检查文件、准备记录和打包，不会启动 Minecraft、下载权重或训练模型。

## 从哪里开始

1. 阅读 [研究背景](docs/context.md)，了解已确认的要求和对话读取的缺口。
2. 阅读 [研究计划](docs/research-plan.md) 与 [planner/actor 协作约定](docs/planner-actor.md)。
3. 实验主机确定后，按 [Colab 与远程主机说明](docs/remote-experiments.md) 接入环境。
4. 在该主机完成真实的环境和动作检查，再开始固定预算的实验。

按用户确认的原对话结论，**先做 JARVIS-VLA**：以 MineStudio 环境和现成 actor 完成短任务复现，再接入 planner。STEVE-1 仅保留为后续可选对照；官方入口见 [来源与版本记录](docs/sources.md)。

## 目录

```text
configs/                   实验设计；未接入运行器
docs/                      研究目标、评测与远程实验说明
notebooks/                 Colab/远程 Jupyter 的运行时检查入口
scripts/workspace.py       仅用 Python 标准库的工作区工具
sources.json               已核对的官方仓库和代码版本
templates/                 单次实验报告和逐 episode 记录表头
external/                  未来放上游检出目录，默认不打包
models/                    未来放权重，默认不打包
data/                      未来放数据/世界快照，默认不打包
runs/                      实验记录、视频和日志，默认不打包
dist/                      可迁移的工作区压缩包
```

## 不依赖游戏环境的工具

需要 Python 3.10 或更新版本，无需安装 Python 包。在工作区根目录运行：

```bash
python3 scripts/workspace.py check
python3 scripts/workspace.py prepare-run --config configs/jarvis-vla-smoke.json --label first-smoke
python3 scripts/workspace.py bundle --output dist/aimc-workspace.zip
```

`prepare-run` 创建 `runs/first-smoke/`，保存配置、来源、工作区源码快照、空的结果表和报告模板，状态为 `planned`。它**不执行实验**，也不会覆盖已有记录。没有指定 `--label` 时自动生成唯一名称。

压缩包只包含文档、配置、工具、模板和 notebook；解压后得到 `aimc/`。大型资产和实验产物需要另行迁移。可直接打开 [运行时检查 notebook](notebooks/remote_preflight.ipynb)，它不安装依赖或启动游戏。

## 实验结果的边界

- `check` 通过只说明工作区文件自洽。
- notebook 的运行时信息不代表 Minecraft 能渲染或 actor 能控制游戏。
- 冒烟视频不代表原子任务成功；原子任务成功不代表连续生存或通关。
- 目前没有 actor 适配器、planner 服务、评测执行器或训练实现；接入时应复用并核对真实上游接口。

每次实验保存实际软件版本、权重校验值、世界初始化方式、动作轨迹和完整视频。缺失证据用 `null` 或 `not_run` 表示，不填写推测结果。
