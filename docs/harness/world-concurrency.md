# 自然世界并行采样

活动自然生存服务器使用 Minecraft Java **1.21.11 / Java 21**，客户端版本由 `configs/harness/survival-thinking-training.json` 固定。新世界写入 `servers/aimc-1.21.11[-实例号]/seed-<种子>-<唯一标识>/`；评估目录名以 `evaluation-` 开头。旧 1.20.4 世界与历史 runs 不会被原地升级。官方服务端及哈希来源见 [资产保留说明](../experiment-artifacts.md)。

`training.world_concurrency` 与 `evaluation.world_concurrency` 默认 1，可分别覆盖。每个 worker 从 `training.instance` 开始递增实例号，从环境配置的 `server.port` 开始递增 Minecraft 端口；客户端用户名增加后缀并限制在 16 个字符内。每个 worker 独立持有 server 目录、tmux session、控制锁、世界种子、客户端进程与 HTTP 服务。HTTP 使用系统分配的空闲端口。每个世界的 `environment.json`、`events.jsonl` 中的 `world_worker` / `natural_world_started` 事件，以及评估 `result.json` 记录实际资源和 HTTP 地址。

所有控制锁在模型加载前取得。已有控制器占用任何 slot 时本次启动失败并释放已取得的锁；已有运行中的 tmux 服务器会在更改配置前拒绝接管。采样退出只清理自身启动的游戏客户端及服务器。世界失败不取消其他世界的请求；整个运行取消时会等待自己的模型线程、服务端准备过程和清理任务结束。

累计数量和并行度独立：训练 `max_worlds=10, world_concurrency=3` 最多创建十个世界，同时最多三个活动世界；评估 `world_seeds` 决定总数。设置多于总数的 slot 不会增加世界数。各训练阶段用不重叠的 seed 区间，重复 seed 的评估也创建新的 level 目录。

冻结 vLLM 评估可直接使用已有预设和字段覆盖，例如：

```bash
python -m training.survival_eval validate \
  --config configs/rl/survival-alternating-9b.json \
  --set evaluation.world_concurrency=2 \
  --set evaluation.inference.backend=vllm \
  --set evaluation.inference.max_num_seqs=2
```

把 `validate` 换成 `evaluate --output runs/<新目录>` 才开始模型采样。`max_num_seqs` 是每个共享 vLLM 引擎的并发序列容量，不会复制模型：Thinking 与 Task 仍共用一份 9B 底座和各自 adapter，Interrupt 共用独立 4B 引擎。世界数增加时应同时检查 KV cache 和上下文预算；这里的两个参数示例不代表吞吐或显存调优结果。一个请求超时/取消只 `abort(request_id)`，不会全局暂停引擎或取消其他世界。

训练设置 `training.world_concurrency` 后使用同步采样轮：每个活动世界先采一个 Task fragment；Thinking 则采完一个完整行为段。整轮采样全部结束后才评分、构建一个包含多世界轨迹的 PPO batch，并执行一次 `update_group`。同轮使用固定 `policy_version`，更新期间所有待续 Task 世界冻结；下一轮才继续采样。`max_groups` 仍限制更新次数，但并行时一次更新可以包含多个轨迹，`group_size=1` 表示每个世界采一条轨迹。批次的 `episodes.json` 保留全部输入，Task 的 `continuations.json` 保存每个待续 slot 的状态；这些快照需要相同的现场 HTTP 事件流，不能当成跨进程自动恢复世界的功能。

HF 通路共享已有 policy 对象，不为每个世界加载模型。由于 Transformers 生成使用全局 Torch RNG，且 PEFT reference scoring 会暂时切换 adapter，所有 HF 生成、likelihood 和 critic 运算由进程锁串行执行；游戏和 HTTP 交互仍可并行。同步更新屏障保证优化器不会与采样交叠。HF 的训练角色与冻结 peer 仍各有原来的模型实例，不能把这条通路解释为 vLLM 的 9B+4B 连续批处理；也没有以 mock 测试证明 GPU 并行训练吞吐或显存可用。

`tests.test_world_concurrency` 验证资源隔离、总世界数、真正交叠的采样调度、共享策略版本屏障、HF 线程回收和 vLLM 单请求取消。它使用明确的离线 doubles，不代表真实游戏、模型吞吐或训练收敛验收。真实双服连通证据由本次运行目录单独记录。

## 跨世界恢复采样

分阶段 Thinking 采集和 `python -m training.survival_eval evaluate --record-task-ppo` 复用同一抽样接口。前者读取训练配置顶层的 `world_checkpoints`，后者在交替训练配置中读取 `training.world_checkpoints`。普通冻结评估默认从空背包开始。目录相对于工作区，在首次成功保存时创建。

```json
"world_checkpoints": {
  "directory": "runs/training-world-checkpoints",
  "sampler": "mixed"
}
```

每批先固定八个起点，再分配 worker。默认先安排四个 fresh 起点，然后安排两个按进度抽取的起点和两个按瓶颈抽取的起点。进度类别按非配方原版进度 ID 等概率抽取，再按原始世界等概率抽取。每个抽取类别内，优先覆盖两个不同的原始世界。缺额补 fresh。本批新写入的存档从下一批起可用。

已完成的一次游戏工具操作可以触发一次世界拷贝。同轮首次获得的多个原版进度共用存档。默认物品触发器在玩家背包首次拥有木镐，且尚未取得 `minecraft:story/mine_stone` 时触发。可用 `world_checkpoints.item_predicates` 覆盖，按触发器 ID 写入 `inventory_item` 原版物品谓词和可选的 `before_advancement` 原版进度 ID。

分支启动使用独立服务器世界目录和新的 Agent API 事件流，沿用原玩家身份以读取其原版数据。游戏内时钟、三种模式的历史和记忆、当前 Task 已用时间和决策次数随存档恢复。新启动的训练 rollout 获得自己的 900 秒世界额度和完整整局决策额度。新策略的采样和奖励从分支处开始，存档前的原版进度仅作为基线。每个采样记录包含起点类型、直接来源和原始世界。

评估默认使用 fresh 世界。要为留出世界生成独立存档，请给 fresh 评估配置 `held_out_world_checkpoint_output`，字段格式与 `world_checkpoints` 相同。之后可用 `held_out_world_checkpoints` 指定其存档目录列表，结果的评估类型标为 `frozen-held-out-checkpoint-evaluation`。训练池只读取训练分区。
