# 实验文件保留机制重写准备

状态：本地实现与针对性验证已完成，尚未同步或部署到远程实验快照。原准备方案保留在下文，实际行为见 `docs/experiment-artifacts.md`。

## 用户要求

各轮实验最多保留世界文件，不保留重复的 Minecraft 服务端、Java 依赖等运行文件。原有模型、checkpoint、采样轨迹、奖励证据、配置与日志仍作为实验产物保留。本次不调整 checkpoint 或世界文件的保留数量。

## 已确认的原因

`training/interrupt_worker.py:ScenarioRuntime.start_server()` 在每个 worker 的 `server/` 中复制 `server.jar`，然后以此目录为 Java 的工作目录启动。Minecraft bundler 会在该目录解包 `libraries/` 和 `versions/`。`scripts/experiments/interrupt_screen.py:OwnedRuntime.close()` 负责停止进程和关闭日志，但没有移除这些运行文件，因此每个 group/worker 都留下相同 JAR。

`training/survival.py:prepare_server()` 和 `scripts/start-server.sh` 也将服务端安装目录与可变世界目录放在一起。隔离源码快照运行时，这些资产容易再次落入 `runs/<run>/workspace/servers/`。`scripts/workspace.py:source_files()` 已排除模型与结果目录，源码归档本身不是此次 JAR 堆积来源。

## 实现顺序

1. 统一服务端资产准备入口。每个 Minecraft 版本及已校验 JAR 哈希只准备一份共享安装，放在实验目录之外。Java 运行时继续使用项目共享 `.runtime/java17`。并发首次准备使用锁，校验完成后再发布安装；worker 不自行下载或解包。
2. 每个 worker 的可写目录只放世界、`server.properties`、已有 EULA/访问配置和运行日志。Java 启动使用共享安装中的服务端及依赖，确保 bundler 的 `libraries/versions` 也定位到共享安装；不能只把 `server.jar` 改成绝对路径而仍让依赖解包到每轮目录。
3. 在正常退出、启动失败、超时和游戏故障的收尾中，停止并等待本 worker 的进程，再删除自身临时运行文件。世界保存失败须记录，保留世界及故障日志。不能递归删除整个 `server/`，也不能删除共享安装。进程被强杀后遗留的运行文件，由下一次启动时显式回收已结束实验的运行目录。
4. 归档使用明确的保留范围：世界、配置、源码版本与共享资产哈希、轨迹、奖励证据、模型来源、checkpoint、训练结果和日志。服务端 JAR、Java 安装、解包依赖不进入实验归档；重放时从记录的共享安装身份重新挂载。
5. 接入现有入口：先处理 `ScenarioRuntime` 和 `OwnedRuntime`，再处理 `prepare_server()`、`start-server.sh` 及独立旧实验启动入口。避免出现新旧两套创建方式继续复制运行文件。

## 必要验收

- 两个 worker 使用同一共享安装，但世界、端口和日志各自隔离。
- 正常结束与启动失败/超时后，归档中没有服务端和依赖 JAR，世界及证据仍保留。
- 重放已有世界时可以重新连接共享安装；世界数据不被重新初始化。
- 首次解包只发生在共享安装中，后续 group 的运行文件占用不随轮数累积。

准备阶段未新增或执行游戏实验、训练或广泛测试。

## 2026-11-14 历史清理结果

远程范围 `/workspace/aimc/runs`，仅删除实验服务端目录中的常规 `.jar` 文件，共 13,580 个。删除最后一个硬链接时统计的文件分配块合计 45,117,784,064 字节（42.02 GiB）；Btrfs 配额实际回收量须以宿主机配额统计为准。其余 30,906 个文件的路径、大小、修改时间和类型摘要在删除前后相同。没有删除世界、checkpoint、模型或轨迹日志。

审计：`runs/disk-cleanup-20261114/deletion-report.json`，保存完整删除路径列表与保留文件元数据摘要；执行脚本为同目录 `remove-experiment-jars.py`。项目顶层 `servers/` 和 `.runtime/` 不属于此次删除范围。

## 实现与验证记录

新增共享入口 `scripts/minecraft_assets.py`，接入 `training/interrupt_worker.py`、`scripts/experiments/interrupt_screen.py`、`scripts/experiments/qwen_interrupt_combat.py` 和 `scripts/start-server.sh`；`training/survival.py` 创建实例时不再复制服务端。使用官方 bundler 的 `bundlerRepoDir` 固定共享依赖目录，实例目录仅保留可变数据和资产身份。支持持锁准备、哈希校验、原子发布、准备失败/强杀残留回收及旧实例二进制清理。没有增加整批实验自动删除策略。

新增 7 项存储/失败边界检查全部通过；现有 interrupt controller 检查 3 项通过，deferred policy 检查 6 项中 4 项通过、2 项因缺 torch 跳过。真实本地官方 Java/Minecraft `--help` 并发两次及重复启动一次通过，没有在 worker 生成 JAR，世界测试文件未变。真实入口证据：`runs/retention-verification-20261114/real-bundler-help.json`。Shell 语法及 `git diff --check` 通过。未运行模型、完整游戏或训练，未向远程同步代码。
