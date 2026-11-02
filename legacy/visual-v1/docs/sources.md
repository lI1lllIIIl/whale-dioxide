# 来源、版本与未验证项

核对日期：2026-10-30。只核对了以下官方入口及列出的相关文件，没有进行完整上游代码审计或运行复现。`sources.json` 记录本次查询到的代码修订；模型权重版本和传递依赖尚未锁定。

## JARVIS-VLA（已确认起步路线）

- [官方仓库](https://github.com/CraftJarvis/JarvisVLA)，本次 `master` 指向 `0aafd2ed0ba9270f40d710440ca70cdc3fa48a11`。
- [论文](https://arxiv.org/abs/2503.16365) 与 [官方 7B 模型卡](https://huggingface.co/CraftJarvis/JarvisVLA-Qwen2-VL-7B)。模型仓库可见，不代表本工作区已下载、锁定或验证该权重。
- [评测入口](https://github.com/CraftJarvis/JarvisVLA/blob/0aafd2ed0ba9270f40d710440ca70cdc3fa48a11/jarvisvla/evaluate/evaluate.py) 与 [示例脚本](https://github.com/CraftJarvis/JarvisVLA/blob/0aafd2ed0ba9270f40d710440ca70cdc3fa48a11/scripts/evaluate/rollout-kill.sh)。读取了初始化 callbacks、GUI 准备、推理调用和输出位置等相关部分；没有审计全部辅助 worker。
- [僵尸任务配置](https://github.com/CraftJarvis/JarvisVLA/blob/0aafd2ed0ba9270f40d710440ca70cdc3fa48a11/jarvisvla/evaluate/config/kill/kill_zombie.yaml) 包含初始钻石剑与召唤僵尸等 fixture。此类受控任务成绩需要与从空背包新世界开始的结果分开。

本次未证明上游全部动作路径都满足本研究的键鼠约束，也未测量所需显存、游戏吞吐、Colab 兼容性或完整通关能力。

- [采石任务配置](https://github.com/CraftJarvis/JarvisVLA/blob/0aafd2ed0ba9270f40d710440ca70cdc3fa48a11/jarvisvla/evaluate/config/mine/mine_stone.yaml) 预置石铲和石镐，以 `mine_block:stone` 事件评分。已核对该任务和两个任务的 base 配置。
- [提示词 wrapper](https://github.com/CraftJarvis/JarvisVLA/blob/0aafd2ed0ba9270f40d710440ca70cdc3fa48a11/jarvisvla/evaluate/agent_wrapper.py) 将任务键映射为模型提示词；实验需记录实际渲染结果与采样种子。

## STEVE-1（可选对照）

- [官方仓库](https://github.com/Shalev-Lifshitz/STEVE-1)，本次 `main` 指向 `903b244796322f4d0073a8f62c05f51eac3aed52`。
- [论文](https://arxiv.org/abs/2306.00937)。用于短时程文本条件控制的背景，不视为本项目的复现结果。
- [推理入口](https://github.com/Shalev-Lifshitz/STEVE-1/blob/903b244796322f4d0073a8f62c05f51eac3aed52/steve1/run_agent/run_agent.py) 与 [文本演示脚本](https://github.com/Shalev-Lifshitz/STEVE-1/blob/903b244796322f4d0073a8f62c05f51eac3aed52/run_agent/2_gen_vid_for_text_prompt.sh)。入口提供提示词、权重和演示长度参数；它不读取本工作区的 JSON。
- [环境创建](https://github.com/Shalev-Lifshitz/STEVE-1/blob/903b244796322f4d0073a8f62c05f51eac3aed52/steve1/utils/mineclip_agent_env_utils.py)。可见 reset 与 seed 的调用顺序；正式 seeded 评测前需要验证实际世界是否符合指定 seed。视频编码 FPS 也不能直接当作环境 tick rate。

本次未下载权重，未验证文本条件模块、动作映射、渲染、逐 episode 重置或长期生存能力。

## 平台

[Google Colab 官方 FAQ](https://research.google.com/colaboratory/faq.html) 用于说明资源不保证和运行时文件的持久化边界。未测试某个 Colab 当前镜像，未建立 Colab 云任务。
