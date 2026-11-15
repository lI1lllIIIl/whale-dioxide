# 实验文件保留

所有当前 Minecraft 启动入口通过 `scripts/minecraft_assets.py` 使用一份共享安装。每轮 worker 独立保存世界、配置和日志；checkpoint、轨迹与奖励证据继续使用原有保存路径。实验目录不保存服务端 JAR、Java 运行时或解包后的依赖。

## 共享安装

默认位置是共享 Java 运行时所在 `.runtime` 目录下的 `minecraft/1.20.4/<server-sha256>/`。工作区快照中的 `.runtime/java17` 链接会先解析，因此多个快照使用同一个宿主机安装。也可用 `AIMC_MINECRAFT_ASSETS` 显式指定实验目录之外的路径；设置到 `runs/` 内会报错。

首次准备从已有 `servers/aimc-1.20.4*/server.jar` 导入官方固定版本，并校验 SHA-256；不自动下载。准备过程持文件锁，在临时目录提取 JAR 内 `META-INF/versions.list` 和 `libraries.list` 所列文件并逐个验证 SHA-256，成功后原子发布。其他 worker 等待准备完成后复用。失败不发布，强杀残留的 `.prepare-*` 由下一次持锁准备回收。已发布安装损坏时停止并报告，不在其他 worker 使用时替换文件。

Java 仍以本 worker 的服务器目录为工作目录，但 `-jar` 指向共享安装，`-DbundlerRepoDir` 将官方 bundler 的版本文件和依赖也固定在共享安装。Java、端口、JVM 内存参数和游戏配置沿用原值。

## 实验目录与收尾

每个服务器目录写入 `runtime-assets.json`，记录保留协议、Minecraft 版本、官方服务端及依赖哈希、共享安装位置和 Java 路径。复现实验时，先在目标主机准备相同哈希的共享安装，再使用保留的世界和配置启动；无需在归档中携带二进制。

启动迁移仅清理当前已停止服务器中的旧 `server.jar`，以及 `libraries/`、`versions/` 下的 JAR。不会递归删除整个服务器目录，不跟随外部目录符号链接，也不清理被配置为世界目录的 `libraries` 或 `versions`。

`OwnedRuntime.close()` 等待本轮进程退出后再次清理旧运行文件，保留世界和日志。世界正常保存未获确认时记录已有保存错误；不能将强杀结果当作正常保存。新的实验从一开始就不创建本地二进制，因此 worker 被强杀也不会再次留下每轮依赖副本。此机制不扫描或回收其他实验的世界、checkpoint、模型、日志和训练数据。

源码归档继续通过 `scripts.workspace.source_files()` 的现有范围生成，不纳入 `servers/`、`.runtime/` 或 `runs/`。没有引入新的 checkpoint/世界过期删除策略。

## 验证边界

`tests.test_minecraft_assets` 使用小型 JAR fixture 验证并发共享、失败准备、强杀残留回收、哈希损坏拒绝、路径限制和世界/证据保留。另使用本地固定官方 Minecraft 1.20.4 JAR 与 Java 17，实际并发执行两次 `--help` 并再次打开同一工作目录，确认主类和依赖成功加载、没有向 worker 写入 JAR、原世界测试文件不变。这不是完整游戏、rollout 或训练验收。
