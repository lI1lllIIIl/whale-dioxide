# 训练策略任务 Harness（本地联调）

`harness.trained` 让阶段一训练使用的 `HFPolicy` 在现有主世界服务器上执行一个任务。它直接复用 `training.interface.sample_decision`：同一份系统提示词、工具定义、观察和历史编码、token 预算及原生函数调用解析。加载 LoRA checkpoint 时，`HFPolicy` 会校验基座权重和适配器；`policy_interface` 会校验 checkpoint 中记录的训练接口摘要。现有三模式 HTTP harness 保持独立。

阶段一只训练任务模式。单任务 `run` 中模型调用 `switch_mode(mode="thinking")` 时，本入口记录 `thinking_requested` 和显式 `payload`，结束这一轮任务。`explore` 中它只结束当前航点任务；外层记录请求并在剩余航点预算内确定性改向。两种入口都不会假装已运行思考模型。模型最终文本只表示它停止行动，`task_success_evaluated` 仍为 `false`，需独立检查世界状态。

`explore` 命令在任务模式外加一层有界主世界探索控制。Harness 按当前位置生成最多 24 格内的航点，把每个航点交给训练模型当作原子坐标任务。完成后用实际坐标验收，记录新的网格区域、请求与采用的方向、转向原因和未到达目标。方向可以改变；失败航点会被避开。连续两次失败且有已确认的旧位置时，先尝试沿原路回撤。四次以上在近处、不同方向失败且所有候选方向用尽时报告 `suspected_enclosed_trap`，不会从单个检查点推断深坑。

游戏执行进程另提供只给 harness 使用的 `navigation_probe`，读取各方向近处的水、岩浆、落差、双格阻挡与水平碰撞。它不进入模型观察，避免改变训练 checkpoint 的输入接口。已观测危险方向会被绕开；未知方向只有在没有已观测干燥方向时才尝试。探索期间模型只可调用观察与坐标导航工具，动作执行前还会重新探测；不会为了一个导航目标擅自挖掘、放置或战斗。

受控恢复通过游戏进程的 `recover` RPC 执行，走现有动作调度器的单动作所有权、超时和取消流程，不暴露给训练模型。入水后只扫描八格内已加载、可站立的干燥格子，使用现有 pathfinder 尝试上岸，并确认 Bot 已离水；找不到或走不到则返回 `water_escape_unavailable`。连续导航失败时可沿已确认的位置回撤，最多 24 格，实际到达后才记恢复成功。恢复不会挖掘、搭桥、强行渡海或在未知地形里盲游。

生命值不高于 8、饥饿值不高于 4、10 格内已知敌对生物、维度改变或关键观察缺失时停止新的探索任务；若同时已入水，先尝试一次受控上岸，再停止探索。模型输出后、执行工具前还会重新观察一次，以免推理期间状态已变。

## 配置与运行

示例为 `configs/harness/trained-task.json`。`policy` 指向当前 Qwen3.5 训练 profile；`environment` 指向已有主世界服务的游戏连接配置。校验不加载权重、不连接游戏：

```bash
python3 -m harness.trained validate --config configs/harness/trained-task.json
```

在具备 CUDA、完整锁定版训练依赖、已下载的基座权重和正在运行的 Minecraft 服务的机器上，从仓库根目录运行：

```bash
"$AIMC_PYTHON" -m harness.trained run \
  --config configs/harness/trained-task.json \
  --input '检查周围环境并收集一块原木' \
  --output runs/trained-task-first \
  --adapter runs/TRAIN/group-0000/adapter
```

有了模型和服务器后，可试短程探索：

```bash
"$AIMC_PYTHON" -m harness.trained explore \
  --config configs/harness/trained-task.json \
  --output runs/overworld-explore-first \
  --adapter runs/TRAIN/group-0000/adapter \
  --waypoints 6
```

不需模型权重即可运行离线行为检查：`python3 -m unittest discover -s tests -p 'test_overworld_harness.py' -v` 和 `node tests/recovery.test.ts`。测试用模拟模型、游戏观察及假方块地图验证转向、进展、回撤、上岸候选和停止条件；不代表实服成功率。

`--adapter` 为可选参数；省略时使用未训练的基座策略。每次使用新的 `runs/` 子目录。输出包括 `config.json`（模型元数据与接口摘要）、`events.jsonl`（每轮模型决定和工具结果）、`game-events.jsonl` 和 `result.json`。输出可能包含世界观察、模型原始文本和 token 级评分，仅供本地研究记录。

本入口连接既有服务器，不创建或恢复训练场景，不判定任务成功。示例环境的 `stop_on_damage` 及工具超时仍然生效。当前推理调用是同步的，生成时不能立即响应取消；生成本身有 110 秒上限，完成后才允许下一次游戏动作。真实权重/GPU 联调尚未在本地完成。

探索入口已按原工作区 `model/bot_bridge/server.js` 的自适应改向、遇水绕行、遇墙转向和回撤思路移植决策部分；执行仍使用团队仓库的 Mineflayer pathfinder。它不会自动挖掘、渡海、吃食物、逃怪或回家，也不能挖台阶脱离封闭坑。危险时先停，等待后续恢复能力。`portal_readiness` 只按背包物品报告“从零建一个最小门框”的材料缺口，不读取已有半成品门；即使材料齐全，仍需施工点、门框、点火和入界验证。团队游戏工具尚未提供完整的点火与入界操作，因此当前不会自动建门。
