# Colab 与远程主机接入

本工作区在本机只生成文件；没有安装 Minecraft、Java、CUDA、PyTorch 或模型依赖，没有下载权重。以下是以后在实验机器上执行的步骤。

## 迁移工作区

在工作区根目录执行：

```bash
python3 scripts/workspace.py bundle --output dist/aimc-workspace.zip
```

将 ZIP 复制到实验主机并解压，得到 `aimc/`。工具和配置使用相对路径，工作区可以放在任意位置。`external/`、`models/`、`data/`、`runs/` 的实际内容不随源码包迁移；它们需要独立持久化，并记录来源与校验值。

本目录当前没有可用的 Git 仓库元数据。打包和工具不依赖 Git；未来建立代码仓库时应在实验记录中保留 commit 与未提交修改的源码快照。

## Colab

1. 上传并解压工作区，例如放到 `/content/aimc`。
2. 上传并打开 `notebooks/remote_preflight.ipynb`，选择 GPU 运行时。
3. 修改首个代码单元的 `WORKSPACE`，运行预检查单元。它只读取基础环境信息并保存 JSON，不会安装软件。
4. 按已确定的 JARVIS-VLA 路线配置 Python/Java、MineStudio、vLLM 与渲染依赖；默认 Colab Python 不一定兼容上游环境。
5. 完成真实 Minecraft 渲染和键鼠动作测试后，再接入实验配置。当前没有可直接运行游戏的 Colab notebook。

运行时生成的模型缓存、视频与日志应复制到持久存储。Colab notebook 本身被保存，不代表运行时文件已保存；实例中断后不能把缺失结果补为成功。资源类型与时长并不保证，先读取实际 GPU，再决定 episode 预算。[Colab 官方 FAQ](https://research.google.com/colaboratory/faq.html)

长时间运行优先考虑可持久化磁盘、可稳定保留显示环境和进程的 Linux GPU 主机。这是部署选择建议，尚未验证任何指定主机或 Colab 镜像。

## 独立 Linux 主机

先确认 GPU 当前占用，再为 actor 单独准备环境。planner 若走远程 API，记录服务、模型版本、调用参数与费用；凭据只从实验机器的受控配置读取，不写入 notebook、源码包或结果文件。

初期只开一个游戏环境与一个 actor 实例。先测实际吞吐、内存和显存，再决定是否并行。此处不承诺 T4、L4、A100 等任一型号一定可运行所选路线，也不把 7B 权重的理论大小作为完整运行时显存需求。

## 按已核对版本接入上游

完整代码修订记录在 `sources.json`，这些修订是参考代码快照，尚不是完整可复现的依赖锁。

主线 JARVIS-VLA 的官方 README 提供 Python 3.10、Java 8、MineStudio 与 vLLM 的操作入口；部分依赖没有锁定版本。先单独验证模型服务，再接入一个游戏评测 worker；显式设置模型位置、端口、并行数和任务初始化。[固定版本 README](https://github.com/CraftJarvis/JarvisVLA/blob/0aafd2ed0ba9270f40d710440ca70cdc3fa48a11/README.md)

STEVE-1 仅为可选对照，其 MineRL 环境与主线 MineStudio 环境分开准备。若后续启用，再按其 Python、Java、Gym 和无头渲染要求单独复现。[固定版本 README](https://github.com/Shalev-Lifshitz/STEVE-1/blob/903b244796322f4d0073a8f62c05f51eac3aed52/README.md)

不要把两个仓库的依赖合并安装到一个环境。完成首次可用运行后，导出该环境的确切包版本、系统依赖、驱动、Java 和渲染方式。

## 开始一轮实验时

```bash
python3 scripts/workspace.py check
python3 scripts/workspace.py prepare-run --config configs/jarvis-vla-smoke.json --label first-smoke
```

命令只创建记录目录。该配置指向 JARVIS-VLA 的受控僵尸任务，不是从空背包开始的生存挑战。随后需要人工或未来真实执行器完成：

- 填写 `manifest.json` 的实际 `runtime`、`weights`、`upstream_checkouts` 和开始时间；保留原始设计快照。
- 启动经过核对的上游推理入口，把日志和视频放入本轮目录。
- 为每个已分配 episode 填一行 `episodes.csv`，包括失败与未运行的原因。
- 填写 `report.md`，更新真实结束时间和状态，并备份整个目录。

`workspace-source.zip` 和文件 SHA-256 保存了准备记录时的工作区版本。若实际运行前又修改代码，应重新准备一轮或补充实际运行源码快照；原来的快照不能代表之后的修改。实验状态建议使用 `planned`、`running`、`completed`、`failed` 或 `interrupted`。
