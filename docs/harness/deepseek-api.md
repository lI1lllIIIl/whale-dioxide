# DeepSeek API 接入

`harness.model.ChatModel` 支持显式 `provider: "deepseek"`。现有 OpenAI 兼容本地服务保持默认协议。DeepSeek 使用原生 Chat Completions `tool_calls`、`max_tokens`、可选 `thinking` 与 `reasoning_effort`，不经过 Qwen 模板或 XML 工具解析。普通工具 schema 保留可选参数，不发送需要 beta endpoint 和受限 schema 的 `strict`，执行前仍由现有 harness 校验工具与参数。

## 复用当前冻结生存评估

配置为 `configs/rl/survival-deepseek-eval.json`，入口仍是 `training.survival_eval`。它沿用 `survival-alternating-9b.json` 的世界种子、时间／轮次预算、任务合同、TaskLifecycle、成功判定和自动事件 Interrupt。Thinking 与 Task 使用 API，Interrupt 继续使用原配置的本地冻结 HF 策略及 checkpoint。该配置只用于 `training.survival_eval`，API 策略不提供优化、参考策略或训练状态。

仅校验配置，不读取 API 密钥、不加载模型、不请求 API，也不连接／重置游戏：

```bash
python3 -m training.survival_eval validate --config configs/rl/survival-deepseek-eval.json
```

实际运行前设置环境变量。`DEEPSEEK_ENDPOINT` 是完整的 Chat Completions URL；两个模型变量可以分别选择供应商实际提供的模型。下例模型名按 [DeepSeek Chat Completions 文档](https://api-docs.deepseek.com/api/create-chat-completion/) 配置；不会在代码中固定模型别名。

```bash
export DEEPSEEK_ENDPOINT='https://api.deepseek.com/chat/completions'
export AIMC_THINKING_MODEL='deepseek-flash'
export AIMC_TASK_MODEL='deepseek-flash'
```

`api_key_file` 指向仅含密钥的 UTF-8 文本文件；运行时读取并去除首尾空白，`~` 按执行程序所在机器的用户主目录展开。因此在远端运行时会读取远端 `~/.dsapi`。配置校验不读取文件，配置快照只保存文件路径，不保存密钥内容。文件不可读或为空时，在发出请求前报错。也可改用 `api_key_env` 指定环境变量名；两者必须且只能配置一个。

需要手动启动真实评估时使用以下命令。`evaluate` 会调用付费 API，并按现有冻结评估生命周期操作专用 instance 10 的游戏服务器；不能与使用同一实例的训练同时运行。

```bash
python3 -m training.survival_eval evaluate \
  --config configs/rl/survival-deepseek-eval.json \
  --output runs/deepseek-evaluation-first
```

配置中的 `evaluation.inference.backend: "api"` 通过 `api_models` 按角色覆盖 HTTP 模型，未列入的角色仍用本地冻结 HF 策略。当前不将未覆盖角色切换到 vLLM。API 模型设置示例：

```json
{
  "provider": "deepseek",
  "endpoint_env": "DEEPSEEK_ENDPOINT",
  "model_env": "AIMC_THINKING_MODEL",
  "api_key_file": "~/.dsapi",
  "timeout_ms": 120000,
  "max_completion_tokens": 16384,
  "thinking": "enabled",
  "reasoning_effort": "high",
  "cancellation": "client"
}
```

`max_completion_tokens` 是 harness 配置字段，DeepSeek 请求中转换为 `max_tokens`。示例按明确指定的预算使用 Task 2048、Thinking 16384，推理内容也占供应商输出预算。DeepSeek 配置允许最多 16384 输出 token，其他 HTTP provider 保留 8192 上限。冻结评估默认使用包含工具 schema 的 24000 字符上下文预算；需要时通过 `evaluation.max_context_chars` 显式指定其他值（1 至 1000000），不会随输出预算自动增加。上下文按完整历史轮次裁剪，保留的推理字段不截断。API 使用量只记录供应商 `usage`，不产生 Qwen tokenizer IDs 或本地 token 估算。`inference.max_context_tokens` 仅作用于仍使用 HF 的角色，不代表 API 的上下文窗口。API 不设置随机种子，日志明确记录不支持此项，因此与本地采样不具有相同种子下逐 token 可复现的保证。

## 通用三角色 HTTP 入口

`configs/harness/deepseek.json` 同样让 Thinking／Task 使用 API，Interrupt 使用已有 `AIMC_INTERRUPT_ENDPOINT`、`AIMC_INTERRUPT_MODEL`、`AIMC_INTERRUPT_API_KEY` 本地服务。自动 Interrupt 保持启用；Interrupt 服务须支持现有确认式生成取消协议。此入口连接已存在的 Minecraft 服务器，适用于通用 harness 调用；生存对照使用上面的冻结评估入口。

```bash
python3 -m harness.cli validate --config configs/harness/deepseek.json
python3 -m harness.cli run --config configs/harness/deepseek.json \
  --input 'Survive and ultimately defeat the Ender Dragon using observed evidence.' \
  --output runs/deepseek-harness-first
```

## 历史、取消与错误边界

根据 [DeepSeek 推理模式文档](https://api-docs.deepseek.com/guides/thinking_mode/)，携带工具时，保留的 assistant 消息必须完整回传 `reasoning_content`，包括没有工具调用的轮次。harness 保存这些字段、原始内容和工具关联；Thinking／Task 的私有历史仍隔离，重新进入同一角色时保留自己的推理历史。被拒绝的原生工具调用会配对收到未执行的失败反馈，不能成为游戏动作；下一轮仍保留原生推理，畸形 JSON 不会被修补。

`cancellation` 缺省为 `"acknowledged"`，继续要求本地服务确认当前生成已经停止。DeepSeek 的 `"client"` 必须显式配置；它取消并等待本地 HTTP 请求退出、丢弃迟到响应，然后才允许 Interrupt 接管游戏。游戏动作仍受现有 `/stop`、清理等待和单 owner 调度保护。此模式不能确认 DeepSeek 服务器已停止生成，远端计算和计费可能继续；它不是可恢复 KV 状态的远端暂停。配置快照和 API 策略 metadata 保存这一边界。若 DeepSeek 仍配置为 `acknowledged` 且启用自动 Interrupt，预检明确拒绝运行，不会自动关闭 Interrupt。

HTTP 及采样时限映射为生成时间上限，`length` 映射为输出 token 上限；供应商 `aborted`、`content_filter`、`insufficient_system_resource` 分别保存错误分类并停止，不执行其中附带的部分工具调用，不自动重试。HTTP 错误只记录状态码和通用错误，不记录密钥、Authorization header 或供应商错误正文。已完成离线 HTTP/harness 验证及一次真实 API 会话；该会话因上下文预算提前结束，且场景配置有误，尚未完成 600 秒自然生存效果验收。
