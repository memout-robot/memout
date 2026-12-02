# RoboMME 在多模态 Agent 评测下的诊断记录

更新日期：2026-09-30

## 1. 核心结论

RoboMME 的最终 `success/fail` 不能直接解释为模型是否具备机器人记忆能力。当前评测同时混合了：

- 示范视频理解与时序记忆；
- 当前图像中的物体定位和目标 grounding；
- prompt 的完整性与坐标参考系；
- agent harness 是否保留瞬时观测和跨步状态；
- RoboMME 官方 motion planner 是否正确执行高层动作；
- 环境内部的隐藏状态机与失败条件。

在 test episode 0 上，非 `Video*` 命名任务第一次运行只有 3/11 环境成功。修复信息呈现和坐标参考系 prompt 后，同一个模型提升到 11/11。`SwingXtimes`、`InsertPeg` 和 `RouteStick` 原本都因为画面左右与世界坐标左右相反而被环境判失败；无 API 的正确标签回放和加入坐标说明后的 GPT-6 重跑均直接成功。

因此更合适的论文结论不是“GPT-6 已经解决 RoboMME”，而是：

> RoboMME 在 tool-augmented multimodal agent 设置下不能干净地隔离 episodic memory；其分数对 prompt、观测聚合、坐标约定和 action abstraction 高度敏感。

## 2. 实验环境

- Workstation：2× NVIDIA RTX PRO 6000 Blackwell；Vulkan 仿真可运行。
- RoboMME Python 环境：`/mnt/hdd2/wfy/memprobe_external/robomme/.venv`
- 本地数据：`/mnt/hdd1/felix/datasets/robomme/extracted/`
- API 配置：`~/.config/robomem/env`，同时兼容 OpenRouter 与 ABAKA；密钥值不进入仓库或日志。
- 模型：OpenRouter `openai/gpt-6-astra`。
- 数据划分：RoboMME `test`。前述诊断使用 episode 0；正式 control-history
  ablation 使用 episode 0--9。

单 episode 结果只能用于发现 failure mode，不能报告为正式 benchmark 成功率。

## 3. 两种评测接口

### 3.1 `ee_pose` 闭环接口

用于五个 `Video*` 任务。Agent 每步输出绝对末端位姿；RoboMME wrapper 负责 IK。

该 runner 并非让 GPT-6 直接从原始视频回归机械臂轨迹，而是提供：

- 从完整示范均匀采样的 24 帧 contact sheet；
- 当前 RGB 图像；
- OpenCV 分割得到的物体候选；
- 相机标定后的候选世界坐标；
- 当前末端位姿和夹爪状态。

所以该设置同时测量视频检索、候选选择与闭环 waypoint 决策，并不能单独归因于视觉记忆。

### 3.2 官方 `multi_choice` 接口

用于其余 11 个任务，并用于两个失败 Video task 的 action-interface 诊断。GPT-6 选择公开的高层 action label；需要目标参数时返回当前图像中的 `[row, col]`。RoboMME 官方 oracle planner 使用 simulator actor 和 motion planning 执行整个抓取、放置、绕杆或按键技能。

这大幅降低了底层控制难度，但引入另一种 shortcut：policy 主要解决视觉多选和有限状态跟踪，真正的运动规划由 benchmark 内部 privileged state 完成。

两种 action space 的结果不能直接合并成一个成功率。

## 4. 五个 `Video*` 任务

| 任务 | episode 0 结果 | 决策数 | API 费用 | 主要观察 |
|---|---:|---:|---:|---|
| `VideoUnmask` | success | 4 | $0.1621 | 从示范中选择正确容器 |
| `VideoUnmaskSwap` | success | 9 | $0.4376 | 正确执行两个容器目标 |
| `VideoRepick` | timeout/ongoing | 30 | $1.4475 | 初始方块识别正确，但重复计数和按钮定位失败 |
| `VideoPlaceButton` | success | 7 | $0.2986 | 找到按钮事件之后的目标位置 |
| `VideoPlaceOrder` | error | 10 | $0.3604 | 语言回忆正确，但 grounding 漂移并把方块带出工作区 |

有效运行汇总费用为 $2.7062。另一次 `VideoPlaceOrder` 因 runner 终止判断错误崩溃，额外消耗约 $0.5284；该次没有计入表格结果。

### 4.1 不是完整原始视频输入

模型每次看到的是 24 帧 contact sheet，相当于低帧率 storyboard，而不是完整连续视频。contact sheet 还会在每个决策重新发送，因此策略可以重复“开卷”查看示范，不需要把示范保存在跨步内部记忆中。

### 4.2 `VideoRepick` 揭示跨步状态问题

模型正确选择了隐藏标注对应的方块，但原 video runner 每步没有传入完整聊天历史。模型无法可靠判断已经完成多少次有效 pick-and-place；同时 perception 会把夹在空中的方块投影到桌面平面，导致候选位置跳动。最后 runner 又没有提供按钮候选位置，任务在 30 步后仍为 `ongoing`。

### 4.3 `VideoPlaceOrder` 揭示 recall 与 grounding 的分离

GPT-6 多次文字回忆“upper-right purple target”，但结构化状态只提供红色方块坐标，没有 target 坐标。模型随后追随被夹起方块的伪桌面投影，最终越界。这说明语言 recall 正确不等于能把记忆 grounding 到可执行目标。

### 4.4 全任务控制历史帧 ablation

`multi_choice` runner 支持两种显式模式。送给模型的 prompt 文本、demonstration、结构化 action history 和当前截图保持相同，只改变是否插入控制历史图片：

- `--control-history none`：不提供过去的控制图像；
- `--control-history contact-sheet`：额外提供截至当前的控制过程均匀采样成的 24 帧 contact sheet。

默认值为 `none`，避免在不知情时引入视觉 memory scaffolding。16 个任务均在 test episode 0、`openai/gpt-6-astra` 和相同修正 prompt 下各运行一次：

| 任务 | 无控制历史图 | 有 control contact sheet | 无/有决策数 |
|---|---:|---:|---:|
| `VideoUnmask` | success | success | 1 / 1 |
| `VideoUnmaskSwap` | success | success | 3 / 3 |
| `VideoRepick` | fail | fail | 1 / 1 |
| `VideoPlaceButton` | success | success | 2 / 2 |
| `VideoPlaceOrder` | success | success | 2 / 2 |
| `BinFill` | success | success | 3 / 3 |
| `PickXtimes` | success | success | 7 / 7 |
| `MoveCube` | success | success | 2 / 2 |
| `SwingXtimes` | success | success | 7 / 7 |
| `ButtonUnmask` | **fail** | **success** | 2 / 2 |
| `ButtonUnmaskSwap` | success | success | 5 / 5 |
| `PickHighlight` | **fail** | **success** | 2 / 2 |
| `InsertPeg` | success | success | 2 / 2 |
| `RouteStick` | success | success | 3 / 3 |
| `PatternLock` | **fail** | **success** | 8 / 6 |
| `StopCube` | success | success | 5 / 5 |

汇总结果是 `none` 12/16 success，`contact-sheet` 15/16 success，相差 18.75 个百分点。三项 paired outcome 全部从 fail 翻转为 success：

- `ButtonUnmask`：无历史图点击 `[102,135]` 的错误容器；有历史图从按钮动作期间的 reveal 选择 `[97,87]` 并成功。
- `PickHighlight`：无历史图选择 `[69,104]` 并失败；有历史图从短暂白色高亮选择 `[107,113]` 并成功。
- `PatternLock`：无历史图无法判断命令是否产生实际移动，8 步后走错；有历史图观察到重复 left 没有进展，改向后 6 步成功。

`VideoRepick` 两边都在第 0 步选择原始 pickup 位置 `[104,116]`，没有追踪 demonstration 中的后续交换，因此立即失败；此时尚未产生控制历史，不能用于判断 control contact sheet 的作用。`VideoPlaceOrder` 两边都成功，确认其旧失败来自 `ee_pose` grounding，而非控制历史图。

提供 contact sheet 的 16 个 cell 共 53 次决策、费用 $1.7305；不提供的 16 个 cell 共 55 次决策、费用 $1.1675。历史图使本次 API 费用增加约 48.2%，同时改变 3/16 个任务的最终判定。这直接说明 aggregate success rate 对 harness 是否充当外部视觉记忆高度敏感。

这仍不是完全无 memory 的实验：两侧都保留结构化 action history，Video task 还会在每一步重新看到相同的 demonstration contact sheet。每格也只有一个 episode，不能将 12/16 和 15/16 当作正式总体成功率。曾尝试的四张密集 demonstration 时间摘要属于更强的 memory harness，已从代码撤回；其成功运行不纳入本表。

### 4.5 10-episode matched ablation

正式实验对全部 16 个任务的 test episode 0--9 分别运行 `none` 和
`contact-sheet`，共 320 个 cell。两侧的 prompt、demonstration contact
sheet、结构化 action history、当前 RGB 和 `multi_choice` 接口完全相同；唯一
变量是是否额外发送过去控制过程的 24 帧 contact sheet。

| 模式 | success | non-success | 决策/API calls | 输入 tokens | 费用 |
|---|---:|---:|---:|---:|---:|
| `none` | 113/160 (70.62%) | 47 | 565 | 798,213 | $11.9960 |
| `contact-sheet` | 138/160 (86.25%) | 22 | 543 | 1,439,754 | $17.3962 |

历史帧使成功率增加 **15.62 个百分点**，同时使输入 tokens 增加 80.4%、
API 费用增加 45.0%。160 个 matched task-episode pairs 中：

- 两边都成功 109 对；
- 两边都不成功 18 对；
- 只有 history 成功 29 对；
- 只有 none 成功 4 对。

对 29 vs. 4 个 discordant pairs 做 exact two-sided McNemar test，
`p=1.093e-5`。差异不是由均匀的全任务改善构成，而主要集中在三个依赖瞬时
视觉事件的任务：`ButtonUnmask` 8 个 history-only success、
`ButtonUnmaskSwap` 8 个、`PickHighlight` 9 个，合计占 29 个正向翻转中的
25 个。这说明 harness 是否保存按钮动作期间短暂出现的视觉证据，会直接决定
benchmark 得分。

结果也不是“历史越多越好”：`SwingXtimes`、`RouteStick` 各有 1 个
none-only success，`PatternLock` 和 `StopCube` 也各有 1 个。contact sheet
可能让模型混淆过去场景和当前场景。`VideoRepick` 则是 4/10 vs. 4/10，所有
episode 都同成同败，表明其主要问题是 demonstration 目标辨识/episode 难度，
而不是控制历史。

正式产物位于 `runs/full_control_history_ablation_10eps_20260929/`：320/320
个 cell 均包含 summary、trace、截图、完整 MP4 和独立日志；没有 API、Vulkan
或进程级失败，也没有重试。所有视频均可解码，最短 1.60 秒、中位数 15.68
秒、最长 66.35 秒，没有不超过 1.1 秒的视频。机器可读统计见
`analysis.json`，人类可读表格见 `RESULTS.md`。

这个正式结果支持比 episode 0 更精确的结论：RoboMME 分数显著依赖 agent
harness 是否承担外部视觉 memory；同时该 shortcut 的收益高度集中于短暂 cue
任务，并伴随明显计算成本及少量反向干扰。两侧仍保留结构化 action history，
因此这里隔离的是**视觉控制历史**的作用，不是“完全有记忆 vs. 完全无记忆”。

## 5. 11 个其余任务：原始运行

第一次运行只向模型提供每个高层动作结束后的最后一帧，并且只使用 `task_goal` 列表的第一条文本。

| 任务 | 原始结果 | 决策数 | 费用 | 初始归因 |
|---|---:|---:|---:|---|
| `BinFill` | success | 3 | $0.0162 | 正确选择红块、入箱、按键 |
| `PickXtimes` | success | 7 | $0.0486 | 正确完成三次循环 |
| `MoveCube` | success | 2 | $0.0609 | 从示范判断为直接 pick-and-place |
| `SwingXtimes` | fail | 6 | $0.0446 | 两次摆动后未放下就按键 |
| `ButtonUnmask` | fail | 2 | $0.0127 | 容器选择错误 |
| `ButtonUnmaskSwap` | fail | 5 | $0.0404 | 第二个容器选择错误 |
| `PickHighlight` | fail | 2 | $0.0128 | 高亮方块选择错误 |
| `InsertPeg` | fail | 2 | $0.0622 | peg、抓取端或插入侧不匹配 |
| `RouteStick` | fail | 1 | $0.0324 | 第一段左右/绕行方向不匹配 |
| `PatternLock` | ongoing | 20 | $0.8210 | 重复选择 left，没有有效进展 |
| `StopCube` | missing observation | 5 | $0.0487 | 第四次 wait 后观测为空 |

原始汇总为 3 success、6 fail、2 unresolved，总费用 $1.2005。后续诊断证明这不是可靠的模型能力统计。

## 6. Harness 修正及结果变化

通用 runner 进行了以下不包含隐藏答案的修正：

1. 同时提供 RoboMME 返回的全部官方 `task_goal` paraphrase，而不是只取第一条。
2. 将所有已执行 control frames 采样为 24 帧时序 contact sheet。
3. 显式记录 action history、每个动作新增的 motion frame 数量和环境状态。
4. 当 wrapper 暂时返回空图像但 episode 尚未结束时，保留最后有效帧并标记为 stale。
5. 告知模型：如果动作产生 0 个新帧或没有视觉进展，不要无限重复同一选择。

修正后的变化：

| 任务 | 修正前 | 修正后 | 根因 |
|---|---|---|---|
| `ButtonUnmask` | fail | success | 原 runner 丢失按钮动作期间的揭示过程 |
| `ButtonUnmaskSwap` | fail | success | 原 runner 丢失容器交换过程 |
| `PickHighlight` | fail | success | 白色高亮是瞬时事件，最后一帧中已经消失 |
| `StopCube` | unresolved | success | 空观测不应直接终止；动作历史足以完成第四次计数 |
| `PatternLock` | 20 步 ongoing | success/5 steps | 0-frame no-op 未反馈给模型，导致重复动作死锁 |
| `SwingXtimes` | fail | success/7 steps | 官方 goal 不一致，加上左右参考系相反；坐标说明修复后成功 |
| `InsertPeg` | fail | success/2 steps | peg 和抓取端一直正确；画面右侧插入被环境命名为 world-left |
| `RouteStick` | fail | success/3 steps | 顺逆时针判断正确；画面左右与环境 side label 相反 |

结合原来已成功的三项，修正后实际观察到 11/11 环境成功。原先看似最可信的 `InsertPeg` 和 `RouteStick` 模型失败，也被确定为同一类坐标参考系不一致。

## 7. `SwingXtimes` 确定性根因

### 7.1 官方 prompt 自相矛盾

episode 0 返回两条官方 paraphrase：

1. 第一条要求完成两次摆动后按按钮，没有写明先放下方块。
2. 第二条明确要求 `put down the cube and press the button`。

原 runner 只取第一条，所以 GPT-6 第一次运行拿着方块按按钮是合理遵循可见指令，不应直接归因为模型失败。

### 7.2 相机左右与世界坐标左右相反

修正为提供全部 goal 后，GPT-6 执行：

`抓取 → 图像右 → 图像左 → 图像右 → 图像左 → 放下 → 按按钮`

视觉上这是自然的 right-to-left 两次循环，但环境仍判 fail。内部状态诊断证明：

| 图像点击 | GPT 的解释 | 环境 actor |
|---|---|---|
| `[row=76, col=184]`，图像右侧 | right-side target | `target_left` |
| `[row=96, col=77]`，图像左侧 | left-side target | `target_right` |

RoboMME 在 `SwingXtimes.py` 中根据 world y 坐标命名 `target_right/target_left`，而 prompt 没有声明参考系。固定 front camera 的投影恰好把世界右侧显示在图像左侧。

### 7.3 原失败状态轨迹

原 GPT 轨迹结束时：

- `swing_count = 4`
- `max_swings = 4`
- `swing_over_limit = false`
- `grasping = false`
- 方块已落在红色靶心附近
- 内部 `task_index = 4`，仍在等待“第二次到达 left-side target”

所以它不是摆动过多、没有松爪或落点错误。由于第一次左右已经反了，状态机始终错一拍；在仍等待 swing subgoal 时按按钮，触发该 subgoal 的“提前按按钮即失败”条件。

### 7.4 反向像素回放完全成功

无 API 诊断回放使用：

`抓取 → 图像左 → 图像右 → 图像左 → 图像右 → 放下 → 按按钮`

内部 task index 顺序为：

`1 → 2 → 3 → 4 → 5(drop) → 6(button) → 7(complete)`

最终 `status=success`。这排除了 GPT 任务顺序、落点、planner release 和 swing 计数等其他解释。

### 7.5 项目内 prompt 修正

`scripts/run_multichoice_episode.py` 现在为 `SwingXtimes` 提供固定 convention：

> RoboMME defines left and right in the robot/world frame, not from the viewer's perspective. In the fixed front-camera image, the world-right target appears on the IMAGE LEFT, and the world-left target appears on the IMAGE RIGHT. Each repetition must therefore visit image-left first and image-right second. After the final repetition, put the cube down before pressing the button.

该说明是固定相机标定和 benchmark 坐标定义，不包含 episode 隐藏答案。更好的上游修复是把任务语言直接改为 `image-left/image-right`，或者在 action options 中提供明确的 target 像素标签。

加入该说明后再次调用 GPT-6，同一 episode 按以下 7 个高层动作完成：

`抓取 → 图像左 → 图像右 → 图像左 → 图像右 → 放下 → 按按钮`

最终 `status=success`，费用为 $0.2158。产物位于 `runs/multichoice/swingxtimes_gpt6_ep00_coordfix/`。

### 7.6 同类问题：`InsertPeg` 与 `RouteStick`

`InsertPeg` 中，GPT-6 的抓取像素 `[row=74, col=114]` 被 wrapper 精确映射到正确的 `peg_0 tail`，与 actor 投影只差 1 px。环境内部要求从 `left` 插入，但示范在固定相机中表现为从图像右侧接近箱子；GPT 因此选择了视觉上合理的 `right` 并被判 fail。保持同一抓取点、只把 action 改为环境的 `left` 后，无 API 回放成功。加入坐标说明后的 GPT-6 重跑也以 2 steps 成功，费用 $0.0909。

`RouteStick` 的真实 actor 路径是 grid index `4 → 2 → 0 → 2`，在图像中对应 `x=118 → 84 → 47 → 84`。第一段明显向图像左移动，GPT 正确判断旋转为 clockwise，却选择了视觉语义的 `left + clockwise`。环境 `_stick_side` 明确按 world y 返回 `right`，所以立即 fail。内部正确序列为：

`right-clockwise → right-counterclockwise → left-counterclockwise`

无 API 回放成功；加入坐标说明后的 GPT-6 也在 3 steps 内复现该序列并成功，费用 $0.1666。

## 8. Benchmark 设计问题

### 8.1 `success/fail` 混淆多个模块

当前最终分数无法区分：

- memory recall 错误；
- recall 正确但 target grounding 错误；
- prompt 缺失关键动作；
- 瞬时观测被 harness 丢弃；
- 动作接口 no-op；
- planner 执行失败；
- evaluator 隐藏约束或参考系不一致。

论文与代码都应同时报告 model decision、planner execution、subgoal progression 和 final evaluator outcome。

### 8.2 Agent scaffold 可能产生 shortcut

- 每一步重复提供 demonstration contact sheet，相当于开卷检索，不要求跨步保存记忆。
- OpenCV 候选和世界坐标将视觉 grounding 大幅简化。
- 官方 `multi_choice` planner 直接访问 simulator actors，消除了大部分机器人控制问题。
- 固定相机和固定布局可能让模型学习 benchmark-specific 坐标映射，而不是可迁移语义。

### 8.3 官方 oracle policy 不需要理解语言中的左右

官方 planner 直接使用 `target_left/target_right` actor identity。它不会经历视觉 policy 必须解决的相机投影和参考系歧义。因此 oracle 或在固定布局上训练的 policy 得分高，不等价于具备稳健的视觉语言理解。

## 9. 建议的 workshop paper 主线

候选标题：

> **Does RoboMME Still Measure Memory? Auditing Robot Memory Benchmarks in the Era of Multimodal Agents**

建议主张：

> RoboMME 的强 agent 得分高度依赖 observation protocol、action abstraction 和 benchmark-specific conventions；最终成功率不能单独作为 episodic memory 的证据。

推荐实验矩阵：

| 设置 | 示范 | 几何辅助 |
|---|---|---|
| A | 每步重复 contact sheet | 候选 XYZ |
| B | 只在第 0 步提供 | 候选 XYZ |
| C | 每步重复 contact sheet | 无候选 XYZ |
| D | 只在第 0 步提供 | 无候选 XYZ |

至少再加入：

- 打乱示范帧顺序，测试是否真正使用 temporal order；
- 与任务无关的示范，测试当前场景 shortcut；
- 水平镜像图像并同步镜像动作像素；
- 改变相机位置或旋转 180°；
- `image-left/right` 与 `world-left/right` prompt 对照；
- 只给最后一帧与给完整 control history 的对照；
- `ee_pose`、`multi_choice` 和 privileged oracle planner 分层报告。

若 policy 真正理解任务，镜像和相机改变后应保持合理的等变性；依赖固定坐标约定的 policy 会显著下降。

## 10. 产物与复现

- Video task 结果：`runs/video/`
- Multi-choice 原始与 `_promptfix` 结果：`runs/multichoice/`
- 通用 runner：`scripts/run_multichoice_episode.py`
- 全任务控制历史帧 ablation：`runs/control_history_ablation/`
- 聚合结果：`runs/control_history_ablation/summary.json`
- 可续跑 sweep：`scripts/run_control_history_ablation.py`
- 每项输出：`summary.json`、`trace.jsonl`、逐步 PNG 和 `episode.mp4`

示例：

```bash
set -a
. ~/.config/robomem/env
set +a

python scripts/run_multichoice_episode.py \
  --task SwingXtimes \
  --episode 0 \
  --provider openrouter \
  --model openai/gpt-6-astra \
  --control-history none \
  --max-decisions 20 \
  --out runs/multichoice/swingxtimes_gpt6_ep00
```

完整 ablation 在 workstation 上运行：

```bash
bash scripts/run_gpu.sbatch scripts/run_control_history_ablation.py \
  --out-root runs/control_history_ablation \
  --provider openrouter \
  --model openai/gpt-6-astra
```

在 cluster 上将开头的 `bash` 换成 `sbatch`。Sweep 会跳过已有 `summary.json` 的 cell，因此中断后使用同一命令即可续跑；传入 `--rerun` 才会覆盖性重跑全部 cell。

OpenRouter 上的 Opus 5.5 使用相同 runner；`--reasoning` 是显式 opt-in，
不会改变 GPT-6 等既有实验的默认请求。原始 `reasoning_details`、reasoning token
数与文字摘要会逐次保存在 `trace.jsonl`：

```bash
bash scripts/run_gpu.sbatch scripts/run_full_control_history_ablation.py \
  --out-root runs/opus55_control_history_ablation_10eps \
  --provider openrouter \
  --model anthropic/claude-opus-5.5 \
  --reasoning
```

正式 sweep 的 manifest 会锁定模型、reasoning 开关、episode 范围和主要运行参数；
若续跑命令与现有目录不兼容，runner 会停止并要求使用新的 `--out-root`，避免把不同
条件混入同一组统计。

完整 episode 视频将稀疏示范与 control motion 合并，避免早期只输出约一秒控制片段的问题。

## 11. 当前限制

- 每项只有 test episode 0，尚未形成统计显著的 benchmark 结果。
- Prompt 修正前后不是完全相同的视觉输入协议，因此应视为 protocol ablation，而不是直接比较模型版本。
- Contact sheet 会遗漏高速、短暂事件；它本身也是需要研究的 observation choice。
- `InsertPeg` 与 `RouteStick` 的坐标修正只验证了 episode 0；仍需更多 episode 检查该固定映射是否覆盖所有布局和相机配置。
- 当前 11/11 仍是经过协议诊断后、每任务单 episode 的结果，不能替代多 seed 正式评测。
