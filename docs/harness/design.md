# 三模式 Harness 基础设计

首版提供任务（`task`）、思考（`thinking`）、中断（`interrupt`）三个状态。AI 通过 `switch_mode` 工具选择下一个状态；六种跨模式转换均允许，不允许切到当前模式。一次只运行一个模式、一轮只执行一个工具，所有模式共用整次运行的步数和时间预算。

**Python 负责编排，TypeScript 负责执行。** 状态机用 Python 标准库 `Enum` 和显式转换实现，三个状态不需要额外框架；模型 HTTP 传输复用锁定版本的 `httpx`。不再保留 TypeScript harness 或 XState 依赖。

- `harness/runner.py`：状态机、私有上下文、模式工具路由、全局预算和传参钩子。
- `harness/model.py`：各模式独立的异步模型 HTTP 客户端，可替换为实现同一 `complete(messages, tools)` 协议的其他 Python 后端。
- `harness/game.py`：异步 HTTP 客户端，负责启动本地 Agent API 服务、调用游戏接口并回收服务进程。
- `src/environment/http.ts`：本地 Agent API 服务，复用 Mineflayer 和调度器。Harness 只调用 v1.3 标准路由，在 Python 侧组合观察、采集、熔炼和奖励计算。
- `harness/cli.py`：配置、日志、连接及运行入口。

DeepSeek 原生 API、Thinking／Task API 与本地 Interrupt 的混合冻结评估，以及云端取消边界见 [DeepSeek API 接入](deepseek-api.md)。

默认在 `127.0.0.1` 启动免认证服务。使用现有服务时，将 `AIMC_GAME_API_URL` 设为完整的 API Base URL（含 `/api/v1`），需要认证时用 `AIMC_GAME_API_TOKEN` 提供 Bearer Token。

```mermaid
stateDiagram-v2
    [*] --> task
    task --> thinking: switch_mode
    thinking --> task: switch_mode
    task --> interrupt: switch_mode
    interrupt --> task: switch_mode
    thinking --> interrupt: switch_mode
    interrupt --> thinking: switch_mode
```

图中初态为示例配置的任务模式；可通过 `initial_mode` 更改。

## 上下文隔离

每个模式有自己的 system prompt、首次进入消息、最近若干轮历史和待处理的再次进入消息。这些数据保存在三个独立 session 中，状态机本身不保存共享聊天历史。

- 模式首次进入时，只收到本模式提示词和显式传入的进入消息。
- 切换来源的 assistant 文本、工具调用和工具返回留在来源模式，不复制到目标模式。
- 再次进入一个模式时，恢复该模式自己的历史，并加入本次显式传参。首次进入消息固定保留，历史按完整轮次裁剪，避免留下缺失反馈的工具调用。
- 每轮为当前模式读取新的游戏观察。三种模式操作的是同一个 bot 和世界，实时世界状态可见不意味着共享对话历史。世界坐标决策保护要求三个角色都启用自动观察；通用 runner 在无游戏场景下仍可省略观察钩子。
- 全局事件日志供程序和研究人员检查，不作为任何模式的模型输入。
- 同一模型服务地址也可以被多个模式使用；各模式分别发送完整的私有 messages，不共用服务端会话标识。

2026-11-02：每个 session 还拥有独立的 `ContextMemory`。实际检查／转移返回的容器快照、已确认操作、重复失败计数独立于最近轮次保存。返回某模式时，其旧容器内容会标记为需重新检查，避免其他模式操作世界后继续使用过期物品标识；不会把其他模式的操作记录复制进来。

历史压缩会去掉已有新观察替代的旧观察、重复 before/after 和工具调用前的解释。预算先裁旧轮次，再减少记忆中的旧操作／失败与较旧容器，并明确报告省略数量；不截断物品标识。通用 HTTP harness 继续使用包含工具定义的字符预算，HF 采样路径使用 tokenizer 的 8192-token 总预算并按角色配置预留输出空间，二者共享事实缓存逻辑，不把字符数当 token 数。主线 Thinking 预留 2048 token，通用 HTTP 示例和事件中断配置的 Thinking 输出上限同为 2048。

这里的隔离指不自动传递其他模式的历史。模型仍可主动把信息写进显式 `payload`；未来若要限制传递内容，可通过进入校验钩子实现。

## 实体观察

实体观察覆盖 bot 周围三维直线距离不超过 32 格、客户端当前追踪的所有有效实体。HTTP `/get_entities` 返回指定半径内的完整列表，取消原先最近 40 个的上限，并返回查询时的 `origin` 和 `radius`；实体坐标保留原始小数精度。Python 和旧 Mineflayer 观察入口取消最近 16 个的上限。范围受客户端实体追踪限制，不代表服务器中未发送给客户端的实体。

控制逻辑、评估和原始记录中的 `nearby_entities` 仍为完整列表。模型输入将其转换为 `compass-entities-32-v1`：`radius`、查询原点 `origin`、方向坐标 `axes=N=-Z,E=+X`、距离口径 `distance=3d`、来源 `scope=client_tracked`、总数 `count` 和 `sectors`。`sectors` 固定包含 N、NE、E、SE、S、SW、W、NW 八个方位，每个方位按实体名称分组，提供 `type`、该组完整 `count` 和最近两个实例的 `nearest`；实例保留 ID、精确坐标、距离及已有附加信息。没有额外的总数量或种类截断。三模式模型边界保留实体位置和查询原点的世界坐标；分组、距离和 ID 不变。

方位为世界坐标，与 bot 朝向无关：N 对应 −Z，E 对应 +X，各占 45°，以八个方向为中心。与 bot 位于同一水平坐标的实体归入 N，高度仍由坐标和三维距离表达。实体数量先完整统计，再选择两个最近实例；只缩减坐标明细，不缩减数量。普通决策、训练片段刷新及中断进入/返回的观察使用相同格式，当前实体摘要不会因历史裁剪而被截掉。新格式写入主线接口身份，已有接口指纹不能静默视为相同。

## 附近方块种类摘要

每次自动观察增加 `nearby_blocks`，固定 `radius=8`、`scope="client_loaded"`、`exposed_only=true`，`names` 为排序后的准确 registry 名称去重列表，没有候选时为 `[]`。三个模式共用该字段，使用 JSON 表达；模型可直接把名称用于资源任务或 `find_blocks`／`collect_blocks`，不必先从地图字符猜具体方块。

复用现有 `POST /find_blocks {"radius":8}`，省略 `types` 进入摘要模式；每份观察增加一次 HTTP 请求，不增加逐格 `/get_block` 查询。API 在已加载区块中搜索至少一面邻接透明方块的候选，返回的数量、最近位置和距离不加入该模型字段。存在不保证视线可见、可达或可采收；缺失不代表未加载或未暴露区域不存在该种方块。该观察版本和固定半径写入主线训练／冻结评估接口身份。

## 被动局部地图

[世界坐标契约](world-coordinates.md)已接入三模式模型输入输出、历史、交接和主线训练／冻结评估。模型与底层 API 均使用世界坐标，地图 origin 保留绝对位置；字符地图仅作环境参考。模型使用准确 registry 名称调用 find_blocks，再复制返回的世界位置到操作工具。

自动观察增加 `local_map`，仅含 `origin`、`radius`、`layers`；每层含 `dy` 和字符串列表 `rows`。默认配置为 `{"radius":4,"y_offsets":[-1,0,1]}`，逐层输出 9×9、共 243 格。通用 harness 的顶层 `local_map`、独立主线阶段配置的 `local_map` 和交替训练预设的 `training.local_map` 使用同一结构；缺省字段采用上述默认值。冻结评估沿用训练的地图设置，配置和 `local-map-chars-v1` 格式版本写入接口身份。

局部地图完全由 Python harness 使用文档已有的 API 组装，不新增接口。原点按 `/status` 返回的 `pos` 逐轴向下取整，再以只读 `POST /get_block {"pos":[x,y,z]}` 查询每一格；默认每份地图共 243 次内部请求，并行读取后统一组装，模型收到一份完整地图。`not_loaded` 显示为 `?`，其他错误沿用现有错误处理。第 j 行、第 i 列的坐标为 `(origin.x+i-radius, origin.y+dy, origin.z+j-radius)`。始终北朝上、东朝右，不随视角旋转，也不以自身或实体覆盖方块字符。不调用 `find_blocks`，不根据查询缺失推断空气。

保持 API 的现有语义与坐标精度，不修改 `/status` 或 `/get_block`。现有本地 API 的 `/status.pos` 四舍五入到一位小数；接受其在方块边界附近导致地图原点相对真实所在方块偏移一格的可能，三个轴均如此。原始记录中的世界坐标以其 `origin` 为准；地图原点绑定同一次观察，不能据此断言中心格就是玩家实际所在方块。

固定字符按精确名称和指定后缀匹配，矿石规则优先。`. 土 木 石 矿 叶 水 熔 火 ?` 分别表示空气、土、木、石、矿、叶、水、熔岩、火、未明确表达；其他方块和未加载位置均为 `?`。角色提示词各包含一次图例与坐标约定；字符不表示通行性、安全性或可采掘性。复用历史观察压缩保留当前地图，中断交接不重复携带地图，原始记录与私有快照仍保留读取结果。

离线模型 HTTP 请求中，默认地图在原点 `[-1,63,-2]` 时，紧凑 JSON 为 638 个 Unicode 字符；加入观察字段增加 651 个字符，角色提示词的说明增加 374 个字符，共增加 1025 个输入文本字符。此处为字符统计，不是 tokenizer token 数；原点数字长度会影响结果。验收覆盖负坐标、朝向和高度层、字符区分、方块变化后刷新、三个角色的实际模型 HTTP 请求以及配置接线；不代表实服或模型能力验收。

## 只读配方查询

Thinking 与 Task 可以调用 `query_recipe({"item":"stick","count":5})`，通过 `POST /query_recipe` 查询当前连接版本的客户端合成注册表。查询不合成、不移动、不打开窗口，也不消耗背包物品；不进入动作调度器。主线训练与冻结评估共用此工具接线，通用 harness 示例配置也已启用。Interrupt 保持现有战斗工具。

`count` 是请求的背包新增量，不是最终持有量。每个候选返回 `output_count`（单次配方产量）、`net_output_count`（扣除同种输入后的单次净新增量）、`repetitions`、`total_output`、`total_net_output`、`requires_table`、`materials_sufficient`，以及材料列表 `ingredients`。每种材料含 `item`、`metadata`、`per_recipe`、`required`、`available`、`missing`；`required` 计算重复制作所需的起始材料，允许复用配方返回的同种物品。例如新增 5 根木棍需要做 2 次，产出 8 根，消耗 4 块同种木板；已有木棍不抵扣这 5 根。模板复制保留首次制作必需的原模板，并按净新增量计算重复次数。

候选按当前材料缺口升序返回，替代材料配方分别列出。默认一页 8 项，可传 `limit`（1–32）及 `offset`；响应含 `total_recipes`、`next_offset`，后者为 `null` 表示结束。背包变化后需要重新查询。`materials_sufficient` 仅表示材料满足该候选，不保证工作台可达、背包空间足够或实际合成成功。

查询范围是 Mineflayer 当前注册表支持的工作台/背包合成配方，不包含熔炼、锻造台等其他工艺，也不补造缺失或服务器自定义配方。物品不存在时返回 `unknown_item`；已知物品没有注册合成配方时返回空 `recipes`，不能据此断言该物品无法通过采集、熔炼或其他方式获得。`source` 和 `minecraft_version` 标明数据来源。

相关离线验证使用真实 1.20.4/1.21.11 配方数据，覆盖产量取整、材料缺口、替代材料、模板复制、分页、HTTP 只读路由与模型工具接线；不代表实服查询或模型使用效果已经验收。

## 切换工具和预留接口

唯一的控制工具为 `switch_mode`，参数形状暂定为：

```json
{"mode":"thinking","payload":null}
```

`mode` 必须是另一种模式；Thinking 的 `payload` 直接传结构化对象，工具 schema 按目标模式描述 Task 合同或 Interrupt 上下文。Task 合同只要求非空的 `overall_goal` 和 `subgoal`，其他字段支持省略或对应的空值，完整规则见 [世界坐标交接](world-coordinates.md#维度和交接)。Task、Interrupt 和既有调用仍可传 JSON 字符串或 `null`；对象在派发时序列化为内部字符串信封，大小限制仍为 8192 字符。位置保留世界坐标与维度；不从自然语言中猜测坐标。

Python 钩子收到不可变的 `Entry(source, target, payload)`，序列化进入信封是 `{from, to, payload}`。初次运行的 `from` 是 `null`，命令行输入只交给配置的初始模式，其他模式不会自动得到它。

每个模式可注入以下钩子：

- `validate_entry(entry)`：定义以后真正的参数契约或转换准入规则；拒绝后保持原状态。
- `format_entry(entry)`：把已验证信封变成本模式 user 消息；不能注入 system、assistant 或 tool 消息。
- `async observe()`：提供本模式的实时观察。
- `async execute(call, args)`：接入本模式允许的业务工具。

进入消息先校验、格式化成功，才更新目标 session 和 Python 状态机。成功的工具确认留在来源上下文；目标只收到进入信封。切换失败的反馈也只回到来源上下文。

`configs/harness/prompts/` 的三个文件定义当前推理策略和上述短任务契约；这些提示尚未经过训练调优。

## 模型与工具配置

示例配置为 `configs/harness/example.json`，每种模式分别指定 `model`、`prompt_file`、`tools`、`observe`。相对路径以该配置文件所在目录为基准。

模型使用三组独立环境变量：

- 任务：`AIMC_TASK_ENDPOINT`、`AIMC_TASK_MODEL`、`AIMC_TASK_API_KEY`。
- 思考：`AIMC_THINKING_ENDPOINT`、`AIMC_THINKING_MODEL`、`AIMC_THINKING_API_KEY`。
- 中断：`AIMC_INTERRUPT_ENDPOINT`、`AIMC_INTERRUPT_MODEL`、`AIMC_INTERRUPT_API_KEY`。

各组 `ENDPOINT` 是完整的 Chat Completions URL。HTTP 请求异步执行，明确禁止自动重试及重定向，每个模式可独立设置请求超时和输出 token 预算。本地服务不需要密钥时可不设置对应 `API_KEY`；配置和事件中不保存密钥值。三个模式可以选不同服务、不同模型，也可以指向同一服务。配置本身不负责下载、加载或同时驻留这些模型。

示例中任务模式可用标准 HTTP 支持的游戏技能，思考模式只有切换工具，中断模式可观察、导航、装备、使用物品、近战与远程攻击。这些是可修改的工具清单，不是最终模式策略。每个模式都会额外获得 `switch_mode`。旧的终止型 `handoff` 没有自动映射成模式切换，示例配置拒绝加入它；具体的 planner/actor 交接桥接以后设计。

## 使用

需要 Node 24+ 和 Python 3.11+，建议沿用实验主机的 Python 3.13。先安装锁定依赖；不需要 PyTorch、Transformers 或 GPU。以下命令只安装依赖并检查配置，不连接游戏或调用模型：

```bash
source scripts/env.sh
npm ci --ignore-scripts
uv venv --python 3.13 .venv-harness
uv pip sync --python .venv-harness/bin/python environments/harness-requirements.lock
.venv-harness/bin/python -m harness.cli validate --config configs/harness/example.json
```

仅执行 `validate` 时甚至不需要安装 httpx；配置校验从生产工具注册表读取 schema，不建立游戏连接。

在已准备好的 Minecraft 服务和三组模型环境变量可用后，手动运行：

```bash
.venv-harness/bin/python -m harness.cli run --config configs/harness/example.json \
  --input '这里填写初始任务' --output runs/harness-first
```

必须使用新的输出目录。`events.jsonl` 记录模式、模型输入输出、工具结果及切换事件；`config.json` 保存配置与实际提示词；`result.json` 保存结束原因和最终观察。此入口连接已有游戏服务器，不启动、停止或重置服务器，不自动创建训练 fixture。

库入口为 `harness.runner.run_harness(options, payload=None)`，通过 `await` 调用。每次调用创建新的状态机和三个私有 session。`HarnessOptions.modes` 将 `Mode` 映射到 `ModeOptions`；具体 prompt、模型、工具和进入钩子均可在 Python 端注入。

初始文本只进入配置的初始模式；返回同一个模式时仍保留它第一次收到的输入及自己的最近历史。不会把最初任务暗中复制给所有模式。

## 模型工具与 Agent API 参数

模型侧 `navigate` 使用整数世界 `position: {x,z}` 或 `{x,y,z}`，harness 固定传入 `range=1`。省略 y 表示不限最终高度，不补成当前高度；提供 y 时使用三维目标。目标不受字符地图半径或 dy 层限制，缺地图也不阻止导航。每次决策绑定维度和死亡记录，派发前拒绝过期动作；同维度移动不改变目标。移动成功只表示满足原寻路目标，不证明能挖掘、交互或拾取。详见 [世界坐标契约](world-coordinates.md)。

导航反馈包含 `already_within_range`、`moved_distance`、最终 `position` 和 `distance_to_target`。前者按动作开始时的目标判定，位移是实际起终位置的欧氏距离；步行目标距离按寻路器的取整格点计算，省略 y 时为水平距离；实际位移始终为三维起终点距离。零位移成功仍明确显示为零，不能据此声称发生了移动。跨维度后的两种距离为 null。

`inspect_block(position)` 按需查询单格实际 registry 名称、属性及可挖掘信息，使用完整整数世界 xyz。`find_blocks`、`collect_blocks` 要求准确名称（如 `oak_log`）；地图类别符号、显示名和猜测的别名不会自动转换，返回 `unknown_block`。合法名称的搜索可以返回空列表；采集时无候选返回 `no_candidates`，挖掘／路径失败保留原错误码，候选耗尽但匹配掉落不足返回 `insufficient_drops`。采集失败保留 `gained` 和 `blocks_dug`，挖空气保留执行端的 `nothing_to_dig`。

`navigate`、`attack_entity`、`ranged_attack` 和 `ranged_attack_at` 均暴露可选的 `stop_on` 与 `timeout`（毫秒）。省略时保留 Agent API 默认行为：移动因受伤或死亡中断，攻击默认仅因死亡中断；近战默认上限 20 秒。模型可显式指定 `stop_on: ["hurt", "death"]`，使攻击在受伤时返回，再决定继续战斗或撤退，无须改变底层规范或自动替模型作决策。

工具参数校验按 JSON Schema 的 `required` 检查必填字段，允许省略已声明的可选字段，仍拒绝未知字段、非法事件、非有限数和越界值。带可选参数的 HTTP 模型请求不声明严格结构化输出，执行前仍经过上述校验。工具 schema 已变化，新旧训练记录的接口指纹不同，旧记录保留原协议，不能直接混作同协议评测结果。

`use_item` 接入原有 `POST /use_item`。仅 `item` 必填；可用 `entity_id` 或 `position: {x,y,z}` 指定瞄准目标，两者互斥，封装映射为 API 的 `target.entity_id` 或 `target.pos`。`source`（主手/副手）、`ms`、`stop_on`、`timeout` 均可省略，保留 API 默认值。API 自动装备并执行吃喝、举盾、投掷、钓鱼等已有行为；实际效果和失败原样返回，投掷成功不代表命中或传送成功。该工具进入主线训练/冻结评估及 `example.json`、`interrupt-events.json` 的 Task 和 Interrupt 清单；Thinking 仍不执行游戏动作。复用现有动作取消与上下文记录，不增加自动进食策略或服务端功能。历史实验配置保留原工具清单。

`dig_block` 接入原有 `POST /dig`，按 `position: {x,y,z}` 挖一个指定方块，坐标为整数；`collect`、`stop_on`、`timeout` 可省略。接近目标、选择工具和挖掘由 API 执行，`dug`、`gained`、工具信息和警告原样返回，不以挖掘成功推断已获得掉落物。该工具进入主线训练/冻结评估及两个通用配置的 Task 清单。

熔炉复用容器工具：`inspect_container` 返回 `input`、`fuel`、`output` 和 `info` 中的燃烧/进度信息；`transfer_container_item` 新增可选 `section`，省略仍为箱子/木桶的 `storage`，操作熔炉时指定 `input`、`fuel` 或 `output`。模型可检查已有炉料、投料、补燃料、取出产物，也能从输入或燃料区取回物品；输出区只允许取出，由原 API 校验。执行后返回原 API 的窗口快照和 `done`，错误保留已完成操作与失败细节。

`smelt` 仍是空熔炉的小批量快捷操作，`item`、`fuel` 改为物品名，不再只允许三种矿和煤/木炭；可指定 `fuel_count`，省略保持原来的 1 个燃料。轮询读取实际产物名称再取出，支持现有游戏配方中的烹饪、烧木炭与冶炼，不在 Python 中推测产物或自动选择燃料。非空熔炉通过上述分区工具接续。等待中断或超时保留已确认投料/燃料数量；熔炼或挖掉容器后，缓存的旧内容失效，需要重新检查。接口指纹随工具 schema 更新；这些离线接线检查不代表实服效果已验收。

## 结束、取消和当前边界

- 启用辅助时，Task 正常结束且没有工具调用会交回 Thinking。独立 CLI 关闭辅助时仍允许 Task 用最终回复结束整局。思考和中断模式的普通文本会作为 `mode_action_required` 反馈回原模式，要求用 `switch_mode` 修正；步数耗尽仍会结束运行，不自动判定任务成功。
- 一轮输出多个调用时整批拒绝，包括“切换 + 游戏动作”，避免先切状态又执行旧模式动作。
- 工具只能来自当前模式清单；重复调用 ID 在整次运行内不能再次执行。参数错误只返回当前模式，模型服务异常终止运行。
- 退出信号或全局时间预算通过 asyncio 取消执行；迟到的模型回复不能执行动作或切换。HTTP 使用原生异步取消，不在后台线程继续请求。游戏 HTTP 请求被取消、超时、响应与工具调用不匹配或通信失败时，Harness 会回收自己的服务进程。正常的游戏工具失败会作为工具结果返回模型。
- 未启用事件管理时，中断仍由模型显式交接。启用 `interrupts` 后，独立事件读取器可在生成和工具执行期间触发控制器交接，具体语义见下节。
- 三模式 harness 是新增推理入口，未接入现有 GRPO 轨迹和奖励流程，也不替换既有统一评测接口。它不是此前 18/22 结果所用的运行器；不能直接横向比较。
- 当前验证范围是 Python 单元测试、本地 HTTP 路由和客户端的注入测试、配置检查及 TypeScript 类型检查；没有启动 Minecraft 或三个真实模型联调。

## 验证与后续设计点

`tests/test_harness.py` 使用显式 Python 模型／工具替身和 httpx 注入响应，验证六种转换、三模式私有上下文及返回恢复、独立模型路由、进入钩子、完整工具对裁剪、重复调用保护、批量调用拒绝、取消后的迟到回复、时间和步数上限。游戏传输测试验证 HTTP 路由、工具结果透传及取消／超时后的进程回收。

```bash
.venv-harness/bin/python -m unittest discover -s tests -p 'test_harness.py' -v
npm test
npm run typecheck
python3 scripts/workspace.py check
```

Python 源码已纳入 `scripts/workspace.py` 的检查和打包范围。HTTP 测试需要安装锁定依赖；未安装时会显式跳过相应测试，不代表通过真实模型验收。

后续仍需验证真实模型的任务完成协议、战斗触发覆盖范围及反应延迟。控制器摘要来自实际事件和工具反馈，不使用隐藏共享历史或模型编写的事实摘要。

## 事件中断管理器

`harness/interrupts.py` 的 `InterruptManager` 支持注册命名事件谓词及优先级。一个原始事件只采用匹配的最高优先级规则，按 `seq` 去重；进入前按优先级排列触发证据。一次只保留一个被中断上下文，后续匹配事件并入当前 Interrupt，不递归压入恢复栈。同一触发器合并为最近事件和累计次数，原始触发事件仍写入日志。

可运行的配置入口为 `configs/harness/interrupt-events.json`，使用 `python -m harness.cli validate --config configs/harness/interrupt-events.json` 做离线配置检查；实际 `run` 仍需要明确配置三个模型端点和游戏环境。`interrupts` 配置包含 `enabled`、`poll_ms`、`drain_ms`、`quiet_ms`、`triggers`。缺省不启用，显式启用后要求 Interrupt 自动读取观察。

第一版提供两个可配置触发器：`entity_damage` 匹配有责任实体 ID 的 `damage_source`，`hostile_hurt` 匹配 `monster_damage=true` 的 `hurt`。未知来源掉血不自动归类战斗；也没有实现仅凭接近趋势的主动预警、通用风险脚本或后台战斗动作。其他事件可用 `register` 注册谓词，处理角色仍为 Interrupt。

读取器直接按自己的游标拉取 `/events`，不修改奖励统计器的游标；检查是否丢失事件。事件流丢失或监测失败按实际错误退出。管理器不额外定义死亡处理规则，死亡和重生继续遵循原有环境配置与动作协议。

接管时先取消旧生成或整条工具组合。发送一次原有 `POST /stop` 取消游戏动作，并等待旧调用和清理退出。GameClient 的工具执行上下文记录取消状态，旧组合不能继续发下一条请求。清理失败或超时拒绝交接；不修改 Agent API 或 Minecraft 服务端。

模型生成取消与游戏 `/stop` 分开处理。自有 `scripts/local_model_server.py` 在 `/health` 声明 `generation_cancellation=reserved-generation-v1`。客户端先用 `POST /control/generation` 注册唯一 `generation_id`，随后通过 `X-AIMC-Generation-ID` 关联 Chat Completions 请求；`POST /control/cancel` 取消该句柄，并在实际生成退出后确认。取消尚未开始的句柄会使后续请求失效。控制请求可并发处理，模型生成与采样种子操作仍串行。

启用管理器的 HTTP 模型会先核对上述能力；不支持该协议的服务明确报错。未启用管理器时保留普通 Chat Completions 调用。HF 与自有 HTTP 服务均在生成迭代边界检查取消信号，取消时等待 GPU 工作结束；再次取消或外层运行超时不能跳过收尾。超过抢占清理时限会拒绝交接，但完成收尾仍需等待不可立即打断的计算返回。真实 GPU 取消延迟尚未验收。

源模式保留自己的历史、事实记忆和最近的进入契约；Interrupt 每次使用新的私有会话，只接收事件证据、必要契约、当前观察和实际部分效果。返回包标记模型战斗报告未经验证，保留原 Task ID、预算和反馈。来源为 Thinking、维度变化或 Task 预算失效时不能恢复旧 Task。`quiet_ms` 检查的是注册事件的安静窗口，不证明附近不存在敌人；战斗策略仍需据观察判断退出。

状态快照包含事件游标、最后已读事件序号、被中断上下文和安静窗口剩余时间；保留模式一致性检查，失败诊断不能直接续跑。管理器不重复校验触发配置指纹；训练 checkpoint 仍使用原有接口身份校验。监测任务在运行结束、异常或采集边界退出时关闭。离线测试只验证控制与数据语义，不证明真实战斗效果或 GPU 取消延迟。

### 生存 rollout 的控制器辅助

日常生存 rollout、训练采集和冻结 rollout 默认启用 `controller_assistance`。纯模型对照可在冻结评估命令 `python -m training.survival_eval evaluate` 后加 `--pure-model`，或在 harness／生存配置设 `"controller_assistance": false`。事件触发 Interrupt、取消旧动作和原有 Task 预算在两种配置中都生效。

辅助模式下，Interrupt 使用本次观察决定进食、装备、近战或撤退。一次 Interrupt 最多执行 6 次反射，累计 2 次失败后由模型接管。周围没有近敌、战斗事件静默期已过时可交回；期间死亡会让 Thinking 重新规划。同一 Interrupt 已用满 12 个决策或 90 秒时，控制器在周边安全且静默后交给 Thinking。独立 CLI 与训练入口共用 Task 合同预算、成功条件评估和强制交回报告。Task 正常结束生成却未调用工具时，控制器将其交回 Thinking。轨迹中的控制器动作和交接标记为 `origin=controller`、`eligible_for_update=false`。Task 模型实际采样的空回复保留原样，交回本身不产生 PPO 样本。
