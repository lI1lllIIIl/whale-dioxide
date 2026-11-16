# 实验文件保留

所有当前 Minecraft 启动入口通过 `scripts/minecraft_assets.py` 使用按版本共享的安装。新的生存采样/评估使用 Minecraft **1.21.11 / Java 21**；历史固定场景显式选择 **1.20.4 / Java 17**，不原地升级其保存的世界。每轮 worker 独立保存世界、配置和日志；checkpoint、轨迹与奖励证据继续使用原有保存路径。实验目录不保存服务端 JAR、Java 运行时或解包后的依赖。

## 共享安装

默认位置是共享 Java 运行时所在 `.runtime` 目录下的 `minecraft/<version>/<server-sha256>/`。工作区快照中的 `.runtime/java21`（旧场景为 `java17`）链接会先解析，因此多个快照使用同一个宿主机安装；若 Java 链接到系统目录，则使用当前项目的 `.runtime`，不向系统安装目录写文件。也可用 `AIMC_MINECRAFT_ASSETS` 显式指定实验目录之外的路径；设置到 `runs/` 内会报错。

首次准备从 `.runtime/downloads/minecraft-<version>-server.jar` 或已有 `servers/aimc-<version>*/server.jar` 导入官方固定版本，并校验 SHA-256；不自动下载。准备过程持文件锁，在临时目录提取 JAR 内 `META-INF/versions.list` 和 `libraries.list` 所列文件并逐个验证 SHA-256，成功后原子发布。其他 worker 等待准备完成后复用。失败不发布，强杀残留的 `.prepare-*` 由下一次持锁准备回收。已发布安装损坏时停止并报告，不在其他 worker 使用时替换文件。

1.21.11 的[官方版本清单](https://piston-meta.mojang.com/v1/packages/812ee7fdfdf648bb872f7a1dca33718de4e786b4/1.21.11.json)指定 Java 21。固定[官方服务端](https://piston-data.mojang.com/v1/objects/64bb6d763bed0a9f1d632ec347938594144943ed/server.jar)大小为 56,327,581 字节，SHA-1 为 `64bb6d763bed0a9f1d632ec347938594144943ed`，下载后核实的 SHA-256 为 `f83b8e093865806f931c7e34aae41b177d4c076335263dd124c75d6d65dd1726`。把兼容 Java 21 运行时放在 `.runtime/java21`（可以是链接），把 JAR 放在上述下载缓存即可启动。旧版二进制和世界继续保留。

Java 以本 worker 的服务器目录为工作目录，但 `-jar` 指向共享安装，`-DbundlerRepoDir` 将官方 bundler 的版本文件和依赖也固定在共享安装。默认 JVM 参数仍为 `-XX:ActiveProcessorCount=2 -Xms512M -Xmx2G`；它们不构成并行服务器数量上限。

`server_command(..., version='1.20.4')` / CLI `--version 1.20.4` 明确保留旧固定场景。`start-server.sh` 默认 1.21.11，可通过 `AIMC_MINECRAFT_VERSION` 指定；历史 `baseline_fixture.py` 默认 1.20.4，而生存调度器总是传入 1.21.11。控制器支持 `AIMC_INSTANCE` 和 `AIMC_SERVER_PORT`，新服务器目录为 `servers/aimc-1.21.11[-N]`。固定场景的 1.21.11 快照也按版本存放，避免覆盖旧快照；其游戏规则使用新版命名。

## 实验目录与收尾

每个服务器目录写入 `runtime-assets.json`，记录保留协议、Minecraft 版本、官方服务端及依赖哈希、共享安装位置和 Java 路径。复现实验时，先在目标主机准备相同哈希的共享安装，再使用保留的世界和配置启动；无需在归档中携带二进制。

启动迁移仅清理当前已停止服务器中的旧 `server.jar`，以及 `libraries/`、`versions/` 下的 JAR。不会递归删除整个服务器目录，不跟随外部目录符号链接，也不清理被配置为世界目录的 `libraries` 或 `versions`。

`OwnedRuntime.close()` 等待本轮进程退出后再次清理旧运行文件，保留世界和日志。世界正常保存未获确认时记录已有保存错误；不能将强杀结果当作正常保存。新的实验从一开始就不创建本地二进制，因此 worker 被强杀也不会再次留下每轮依赖副本。此机制不扫描或回收其他实验的世界、checkpoint、模型、日志和训练数据。

源码归档继续通过 `scripts.workspace.source_files()` 的现有范围生成，不纳入 `servers/`、`.runtime/` 或 `runs/`。没有引入新的 checkpoint/世界过期删除策略。

## 验证边界

`tests.test_minecraft_assets` 使用小型 JAR fixture 验证并发共享、版本隔离、系统 Java 路径、下载缓存导入、失败准备、强杀残留回收、哈希损坏拒绝、路径限制和世界/证据保留。真实服务器验收应另外记录服务端版本、同时在线的客户端、不同端口/世界、状态隔离和独立关闭结果；通过单元测试或 Java `--help` 不等于通过真实游戏、模型 rollout 或训练验收。
