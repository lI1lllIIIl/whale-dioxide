# Rollout 可视化

实时服务只读取 `runs/`。它会索引 SFT、PPO、交替训练和冻结游戏评测，并自动发现 `events.jsonl`、训练片段及 `episode.json`。不会修改训练数据或训练进程。

```bash
cd /workspace/aimc
python3 rollout_viz/live_server.py --runs runs --host 0.0.0.0 --port 18766
```

通过 VS Code 转发 18766 端口。页面默认跟随最新实验；选择实验后可以切换该实验的世界日志或训练片段。训练开始但还没有事件时，面板显示实验状态和模型配置，不会沿用上一次世界的数据。页面每 3 秒刷新一次。

## 看三角色训练

- **实验总览**：显示真实 manifest 状态、失败原因、Thinking / Task / Interrupt 各自的模型、权重、版本和上下文长度。`natural_world_finished` 只代表世界日志结束，不会覆盖失败的实验状态。
- **训练曲线**：SFT 显示训练和验证损失、所选 checkpoint；PPO 显示每组平均奖励、策略损失和近似 KL。训练片段和游戏评测日志可分别点开。
- **三角色协作时间轴**：按模式显示回合、工具失败、切入次数、生成耗时和最大输入 token；点击色条跳到具体回合。详情包括模型输入、工具返回、局部地图、状态变化和生成元数据。
- **评测对比**：仅在双方都完成且世界种子、时长、回合上限、目标、局部地图和上下文配置一致时显示数值差；否则列出不能直接比较的原因。

对计划中的“9B Thinking + 两套独立权重的 4B Task / Interrupt”，页面按 manifest 中的实际角色配置展示，不把模型大小或权重路径写死。若日志没有记录某角色的权重或策略版本，页面显示未知，不能从文件名猜测。

拖入 `events.jsonl` 可以在浏览器离线查看；“导出 HTML”保存当前完整报告。离线生成单文件报告：

```bash
python3 rollout_viz/build.py runs/某运行/world-0000/events.jsonl --output report.html
python3 rollout_viz/build.py runs/某训练/group-0001/episode-000.json --output episode.html
```

`viewer.html` 是静态模板；修改后运行 `python3 rollout_viz/build_live.py` 更新 `live.html`。地图按局部观察中的 `origin`、`radius`、`dy` 绘制。目标叠加只适用于已转换成世界坐标的动作。服务在日志增长时重新解析该文件；非常长的日志还没有增量索引。
