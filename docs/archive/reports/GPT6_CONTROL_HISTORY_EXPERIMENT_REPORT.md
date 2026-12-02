# GPT-6 × RoboMME 视觉控制历史消融：全流程实验报告

> 面向 workshop paper 写作的证据汇总。模型标识为 `openai/gpt-6-astra`，API provider 为 OpenRouter；正式实验目录为 `runs/full_control_history_ablation_10eps_20260929/`。本文只陈述现有 manifest、summary、trace 汇总、结果文档、审计文档和 runner 源码能够支持的内容。

## 摘要

本实验研究一个具体而重要的问题：在 RoboMME 的多模态 agent 评测中，agent harness 是否保存过去控制过程的视觉证据，会在多大程度上改变最终任务成功率？我们在完全相同的模型、任务—episode、prompt、结构化 action history、当前 RGB 观测和官方 `multi_choice` 高层动作接口下，只改变是否在每次决策时额外提供由此前控制帧均匀采样得到的 24 帧 contact sheet。

正式实验覆盖 RoboMME `test` split 的 16 个任务、episode 0–9 和两个条件，共 320 个 cell、160 个 matched task–episode pair。`none` 条件成功 113/160（精确值 70.625%），`contact-sheet` 条件成功 138/160（86.25%），绝对差为 +15.625 个百分点。配对结果为：两边都成功 109、两边都不成功 18、仅 history 成功 29、仅 none 成功 4。对 33 个 discordant pair 的 exact two-sided McNemar test 得到 `p=1.093e-5`。

这一差异高度集中：`ButtonUnmask`、`ButtonUnmaskSwap` 和 `PickHighlight` 分别贡献 8、8、9 个 history-only success，合计占全部 29 个正向翻转的 25 个。这三个任务都依赖按钮动作期间短暂出现、在动作结束时可能已经消失的视觉证据。另一方面，`SwingXtimes`、`RouteStick`、`PatternLock` 和 `StopCube` 各出现 1 个 none-only success，说明视觉历史也可能造成过去场景与当前场景混淆。

因此，最稳健的论文结论不是“GPT-6 已解决 RoboMME”，也不是“RoboMME 不再测 memory”，而是：

> RoboMME 仍可作为 agent-level memory pipeline 的压力测试，尤其能暴露瞬时视觉证据的保存与检索问题；但在当前 tool-augmented、重复示范、结构化历史和 privileged high-level planner 设置下，最终 success rate 不能被解释为模型原生 episodic memory 的干净测量。分数显著依赖 agent harness 提供何种外部记忆。

## 1. 证据范围、来源优先级与可追溯性

### 1.1 主要证据

本报告交叉核验了以下材料：

- `runs/full_control_history_ablation_10eps_20260929/manifest.json`：冻结的任务、episode、模型、provider、预算和实验变量；
- `runs/full_control_history_ablation_10eps_20260929/summary.json`：320 个 cell 的原始汇总与逐 cell 状态；
- `runs/full_control_history_ablation_10eps_20260929/analysis.json`：从 trace 重算的 token、latency、matched-pair、视频与逐任务统计；
- `runs/full_control_history_ablation_10eps_20260929/RESULTS.md`：由汇总脚本生成的人类可读结果；
- [`ROBOMME_AGENT_AUDIT.md`](ROBOMME_AGENT_AUDIT.md)：早期诊断、接口差异、bug 根因与论文边界；
- [`run_multichoice_episode.py`](../../../scripts/run_multichoice_episode.py)：单个 cell 的 prompt、请求、动作校验、环境执行和记录逻辑；
- [`run_full_control_history_ablation.py`](../../../scripts/legacy/run_full_control_history_ablation.py)：正式 10-episode sweep、重试和 manifest 逻辑；
- [`summarize_control_history_ablation.py`](../../../scripts/legacy/summarize_control_history_ablation.py)：统计与视频验证逻辑。

run 目录下的可选 `AUDIT.md` 不存在。因此，本报告不把任何不存在的 run-specific 审计结论当作证据。

### 1.2 冲突处理原则

统计数字的可信顺序为：逐 cell/trace 派生的 `analysis.json` 和 `summary.json`，高于生成式文字汇总 `RESULTS.md`，再高于跨多轮诊断形成、可能包含过时段落的 `docs/ROBOMME_AGENT_AUDIT.md`。源码用于解释机制，但仓库未在 manifest 中冻结 git commit，因此现行源码不能自动等同于运行时的精确版本。

已识别的冲突或版本漂移如下：

1. `ROBOMME_AGENT_AUDIT.md` 的第 4.5 节已记录正式 10-episode 实验，但第 11 节仍保留“每项只有 test episode 0”的旧限制。正式 run 的 manifest、320 个 cell 和 analysis 均证明本次主实验是 episode 0–9；“只有 episode 0”只适用于更早的诊断实验。
2. 现行 `run_full_control_history_ablation.py` 会在 manifest 和 summary 中写入 `reasoning_enabled`，现行 summarizer 也会在 analysis 中写该字段；但本次运行保存的三份 JSON 均没有该字段，`RESULTS.md` 也未报告它。这说明脚本在实验后发生过演进，或当时运行的是早期版本。不能仅凭现行默认值宣称运行时显式 reasoning 开关的精确状态。
3. `summary.json` 报告 `infrastructure_failures=0`，这与“没有 API、Vulkan 或 runner process failure”一致；但 `analysis.json` 同时记录 `contact-sheet` 下 1 个环境状态 `error`。它不在 runner 的 `INFRA_FAILURES={model_error, runner_error, runner_process_error}` 集合中，因此被计作环境 non-success，而不是基础设施失败。
4. manifest 将 “demonstration contact sheet” 列为两个条件保持不变的因素。这里的准确含义是“对同一 task–episode pair，两边的 demonstration 输入规则相同”，而不是 16 个任务都一定有示范图。`summary.json` 显示 7 个任务的 `demo_frames=1`；runner 只有在 `len(demo)>1` 时才构造和发送示范 contact sheet。
5. `RESULTS.md` 将 113/160 显示为 70.62%；精确值是 70.625%，常规四舍五入到两位小数应为 70.63%。所有差值计算采用整数计数和 `analysis.json` 的精确比例。

## 2. 研究问题与动机

### 2.1 主研究问题

在模型、任务、episode、文本 prompt、示范输入、当前 RGB、结构化动作历史和动作抽象均固定时，额外提供过去控制过程的稀疏视觉历史，是否改变 RoboMME 的成功率？

形式化地，对每个 task–episode pair (i)，定义：

- $Y_i^N$：`none` 条件是否成功；
- $Y_i^H$：`contact-sheet` 条件是否成功；
- 处理变量 $H$：是否在第 1 次之后的每轮决策请求中加入过去控制帧的 24 帧 contact sheet。

本实验估计的是当前固定 harness 下 $Y^H-Y^N$ 的配对差异。它不是“有记忆模型 vs. 无记忆模型”的比较。

### 2.2 为什么该问题对 RoboMME 重要

RoboMME 的最终 `success/fail` 混合了多个模块：示范理解、短暂事件记忆、当前图像 grounding、有限状态跟踪、prompt 完整性、相机/世界坐标约定、官方 planner 的执行，以及环境隐藏状态机。早期审计中，仅修复全部 goal variant、坐标说明和观测保留，同一模型在 episode 0 的非 Video 任务就从 3/11 提升到 11/11。这表明最终分数可能测到 agent scaffold 和接口工程，而不只是模型记忆。

控制历史消融提供了一个更窄、更可解释的测试：模型和动作接口不变，只改变 harness 是否保存执行过程中已经消失的视觉证据。若得分显著改变，则至少说明 benchmark 分数对外部视觉记忆协议敏感。

## 3. RoboMME、任务范围与动作抽象

### 3.1 正式实验范围

正式实验使用 RoboMME `test` split、episode 0–9，共 16 个任务：

- 5 个 `Video*` 任务：`VideoUnmask`、`VideoUnmaskSwap`、`VideoRepick`、`VideoPlaceButton`、`VideoPlaceOrder`；
- 11 个其余任务：`BinFill`、`PickXtimes`、`MoveCube`、`SwingXtimes`、`ButtonUnmask`、`ButtonUnmaskSwap`、`PickHighlight`、`InsertPeg`、`RouteStick`、`PatternLock`、`StopCube`。

所有 16 个任务在本次正式实验中都统一使用 `action_space="multi_choice"`。早期审计中的 `ee_pose` Video runner 只用于解释失败和接口差异，其结果没有并入本报告的 320-cell 成功率。

### 3.2 哪些任务实际收到 demonstration

根据逐 cell 的 `demo_frames` 和 runner 的 `has_demo = len(demo) > 1`：

- 实际收到 24 帧 demonstration contact sheet 的 9 个任务是 5 个 `Video*` 任务，以及 `MoveCube`、`InsertPeg`、`RouteStick`、`PatternLock`；
- `BinFill`、`PickXtimes`、`SwingXtimes`、`ButtonUnmask`、`ButtonUnmaskSwap`、`PickHighlight`、`StopCube` 的 `demo_frames=1`，不会发送 demonstration image。

这一区分对论文叙述很关键。按钮揭示和高亮任务中的有效视觉历史来自 agent 自己执行动作后的 control frames，而不是 demonstration。

### 3.3 `multi_choice` 接口测量什么

每轮模型从环境公开的 `available_multi_choices` 中选择一个 label。若该 action 的 `need_parameter=true`，模型还必须在当前 RGB 中返回目标像素 `[row, col]`；否则不需要像素。runner 验证 label 是否存在、像素是否为图像边界内的两个数值，然后把 action 交给 RoboMME wrapper。

真正的抓取、放置、绕杆、按键等运动由 RoboMME 官方高层 skill/oracle planner 执行。该 planner 使用 simulator actor 与 motion planning。因此本设置主要测量：

- 从示范、当前图像和历史中选择正确高层动作；
- 在需要时选择当前图像中的目标像素；
- 跟踪重复次数、阶段与瞬时 cue；
- 在 benchmark-specific 坐标约定下组织有限状态策略。

它不等价于让模型从原始视频直接回归机械臂轨迹，也不干净测量低层控制能力。官方 planner 的 privileged simulator access 是重要 shortcut，必须在论文中明确。

## 4. 环境与 API 配置

### 4.1 仿真环境

- 审计记录的 workstation 为 2× NVIDIA RTX PRO 6000 Blackwell；正式 sweep 按顺序运行 cell，避免多个 Vulkan 环境竞争同一 GPU。
- RoboMME Python 环境记录为 `/mnt/hdd2/wfy/memprobe_external/robomme/.venv`，本地数据记录为 `/mnt/hdd1/felix/datasets/robomme/extracted/`。这些是原实验机器路径，不应被视为可移植要求。
- 环境由 `BenchmarkEnvBuilder(env_id=task, dataset="test", action_space="multi_choice", max_steps=1300)` 创建。
- builder 请求 front depth、相机外参和内参，供 wrapper/环境 grounding 使用；模型请求本身只包含文本、可选 contact sheets 和当前 RGB，不直接得到 depth 或相机矩阵。
- 每个 cell 的 agent 最大决策数为 30；模型每次最大生成预算为 3000 tokens。

### 4.2 模型与 API

- 模型路由标识：`openai/gpt-6-astra`；
- provider：`openrouter`；
- API 协议：OpenAI-compatible chat completions；
- 请求 temperature 由模型层默认设置为 0.0；
- provider 返回的 usage 用于记录 prompt tokens、completion tokens、reasoning token 明细和 cost。

凭据保存在仓库外的 `~/.config/robomem/env`，runner 只通过环境变量读取；报告、manifest 和日志不得记录 secret 值。为可复现性只需要说明 provider、模型 ID、外部凭据加载机制和公开 endpoint 类型，不需要也不应公开 key。

### 4.3 Reasoning 配置的可审计边界

trace 中存在 provider 返回的 `reasoning_tokens`，两条件合计 52,681；这不等价于证明 sweep 使用了显式 `--reasoning` opt-in。现行 runner 只有传入 `--reasoning` 才在请求体中加入 `reasoning={"enabled": true}`，但本次 manifest 没有 `reasoning_enabled` 字段。最保守的写法是：

> 实验保存了 provider 返回的 reasoning metadata/token counts，但 run artifact 没有冻结显式 reasoning 开关，故不对其请求级配置作超出证据的声明。

若提交论文前需要精确复现，应在新的 manifest 中强制记录 `reasoning_enabled`、git commit、依赖版本和 provider route snapshot。

## 5. 单个 cell 的完整执行流程

```text
reset test episode
  → 读取全部 task_goal variants 与 available actions
  → 若 demo frames > 1，构造固定的 6×4 demonstration contact sheet
  → 对每个 decision：
       读取当前 RGB；若为空则复用最后有效 RGB 并标 stale
       构造文本 state 与“此前动作”的结构化 action history
       contact-sheet 条件下，对此前全部 control motion 均匀采样 24 帧
       发送一次独立 API 请求：文本 + demo? + control history? + 当前 RGB
       解析并校验 JSON action
       env.step(action)，由官方 planner 执行技能
       将新 control frames 追加到 motion，将动作结果追加到 history
       遇 success/fail/episode ended/status=error 时停止
  → 写 summary、trace、逐步截图与 MP4
  → sweep 汇总 matched pairs、tokens、cost、latency 与视频完整性
```

### 5.1 每轮 API 调用是独立请求，不是同一 chat session

这是解释实验的核心事实。每个 decision 都调用：

```python
model.generate([{"role": "user", "content": content}])
```

请求只包含一个新的 user message；runner 不把之前的 user/assistant messages 作为 chat transcript 继续发送，也不维护同一个 provider chat session。模型在第 (t\) 步能够访问过去，只因为 runner 显式重新编码并发送了 action history、可选 visual control history，以及可能重复发送的 demonstration contact sheet。

换言之，这里的“跨步记忆”位于 prompt construction/harness，而不是服务端 session state。任何论文表述都应避免写成“模型在对话中记住了前几步”。

## 6. 四类信息必须严格区分

| 信息类型 | 来源 | 是否跨步重复提供 | 两个条件是否相同 | 能支持什么 |
|---|---|---:|---:|---|
| Demonstration | episode reset 返回的预录任务示范；若帧数 >1，均匀采样为 24 帧 6×4 sheet | 是，每轮重新发送 | 是 | 示例中的对象、顺序或路径检索；属于“开卷”示范，不要求服务端 session 记忆 |
| Structured action history | runner 维护的此前 `decision/choice/action/point/result/motion_frames` 列表 | 是，以 JSON 文本发送 | 是 | 重复计数、阶段追踪、no-op 检测；所以 `none` 绝不是无记忆条件 |
| Visual control history | agent 此前动作产生的所有 control RGB frames 的 24 帧均匀采样 sheet | 仅 `contact-sheet`，且第一轮无历史可发 | 否，唯一操纵变量 | 保存动作期间短暂出现、当前帧已消失的视觉证据 |
| Model reasoning | 单次请求内部的推理；trace 还保存一行简短 `reason` 及 provider reasoning metadata | 不作为下一轮 chat history回传 | 请求协议意图上相同 | 解释当轮决策；不是 episode-level memory，也不应与 action history 混为一谈 |

### 6.1 `none` 的精确定义

`none` 只表示“不发送过去的控制图像”。它仍然发送：

- 全部 goal variants 和 task-specific note；
- 可用高层 actions；
- 当前 RGB；
- 全部此前结构化 action history；
- 适用任务的 demonstration contact sheet；
- 当前环境状态，以及当前观测是否 stale。

所以实验只能回答“额外 visual control history 的边际作用”，不能回答“memory vs. no memory”。

### 6.2 `contact-sheet` 的精确定义

在已有 `motion` 帧时，runner 对截至当前决策之前的全部 control motion 使用 `np.linspace(0, len(frames)-1, 24).astype(int)` 取样，组成 6 列 × 4 行、按从左到右再从上到下排列的 sheet，并在 tile 左上角写原始帧 index。若历史少于 24 帧，索引会重复；它不是“最近 24 帧”，也不是无损视频。

内容顺序为：文本、可选 demonstration sheet、可选 control-history sheet、当前 RGB。因此当前图始终是最后一张图。第一轮没有 prior motion，两条件输入相同；历史图只能从第二轮开始起作用。正式数据有 543 次 `contact-sheet` 决策和 160 个 cell，生成 383 张 control sheets，恰好等于 `543-160`，与“每个 cell 第一轮无 history，后续每轮一张”一致。

### 6.3 一个 trace 记录细节

prompt 构造时 `state["action_history"]` 指向“此前动作”列表；但现行代码在 `env.step` 后先向同一个列表 append 当前动作，再序列化 trace row。因此 trace 中某轮的 `action_history` 看起来可能已经包含该轮 command，而模型请求实际没有看到当前动作的结果。这不改变模型输入，但会误导离线审计。后续版本应在 prompt 前深拷贝 history，或分别记录 `history_sent` 与 `history_after_step`。

## 7. Prompt/action interface 与关键 bug 修正

正式实验使用的通用修正不包含 episode 隐藏答案，但显著改变了 agent 可用信息：

1. **提供全部官方 goal variants。** 早期 runner 只取第一条；`SwingXtimes` 的不同 paraphrase 对是否先放下方块再按按钮并不一致。
2. **显式结构化 action history。** 每条记录含 choice、动作语义、点、环境结果和新增 motion frame 数，支持重复计数与 no-op 识别。
3. **保留最后有效当前帧。** wrapper 暂时返回空图像而 episode 未结束时，不再立即丢失观测；复用缓存帧并标记 `current_observation_is_stale=true`。
4. **把无进展反馈写进 prompt。** 若动作产生 0 motion frames 或没有可见进展，要求模型重新考虑而不是盲目重复。
5. **明确坐标参考系。** `SwingXtimes`、`InsertPeg`、`RouteStick` 获得固定的 image-left/right 与 world-left/right 映射说明；`VideoPlaceOrder` 明确 ordinal 是示范中的时间顺序，并要求 drop pixel 指向当前图中的 remembered target。
6. **严格动作 JSON 校验。** label 必须存在；需要参数的 action 必须返回图像边界内 `[row,col]`；无参数 action 即使模型幻觉出 point 也由 wrapper 按公开接口执行。
7. **显式终止。** 每步读取 `success`、`fail`、`terminated`、`truncated` 和 status；遇成功、显式失败、episode end 或 `status=error` 时停止。
8. **视频输出修正。** MP4 包含稀疏 demonstration preview 和全部记录的 control motion，避免早期只输出约 1 秒控制片段的问题。

这些改动说明 prompt 和 observation protocol 本身是实验变量。形式上，本次 `none/contact-sheet` 对比只在同一套修正后的 runner 内有效；不能把早期未修正结果直接当成同一分布上的模型能力对照。

## 8. 实验矩阵与复现

### 8.1 矩阵

| 维度 | 取值 |
|---|---|
| Dataset split | `test` |
| Tasks | 16 |
| Episodes | 0–9，共 10 |
| Modes | `none`, `contact-sheet` |
| Matched pairs | 16 × 10 = 160 |
| Cells | 16 × 10 × 2 = 320 |
| Model | `openai/gpt-6-astra` |
| Provider | `openrouter` |
| Action space | `multi_choice`，全部任务统一 |
| Max model output budget | 3000 tokens/request |
| Max agent decisions | 30/cell |
| Environment max steps | 1300 |
| Execution | 顺序运行；基础设施失败最多可重试 2 次，即最多 3 attempts |
| 实际 attempts | 全部 320 个 cell 均为 1 次，无重试 |

### 8.2 最接近现有 artifact 的复现命令

不要把 secret 写进命令或日志。外部 env 文件由 wrapper 加载：

```bash
bash scripts/run_gpu.sbatch scripts/run_full_control_history_ablation.py \
  --out-root runs/full_control_history_ablation_10eps_REPRO \
  --episode-start 0 \
  --num-episodes 10 \
  --provider openrouter \
  --model openai/gpt-6-astra \
  --max-tokens 3000 \
  --max-decisions 30
```

在 Slurm 上将开头的 `bash` 换成 `sbatch`。建议使用新目录，因为对已完成的原目录再次运行会跳过已有非基础设施失败 cell；`--rerun` 会覆盖性重跑，不能用来做无意的“验证”。命令没有加入 `--reasoning`，这与现行脚本的 GPT 默认路径和审计文档所述显式 opt-in 规则一致，但由于原 manifest 缺少 `reasoning_enabled`，不能保证对旧运行做到请求体级 bit-for-bit 复现。

从现有产物重新生成统计：

```bash
python scripts/summarize_control_history_ablation.py \
  runs/full_control_history_ablation_10eps_20260929
```

视频时长验证需要 OpenCV；若不可用，summarizer 会跳过该部分并注明。

## 9. 成功判定与 outcome accounting

每次 `env.step(action)` 后，runner 将 `next_info["success"]` 和 `next_info["fail"]` 转成布尔值；主指标只认 `success=true`。下列情况均归入 non-success：

- RoboMME 显式 `fail=true/status=fail`；
- 环境 `timeout`；
- 环境 `status=error`；
- episode ended 但 success 不为真；
- 达到 agent 决策上限仍未成功；
- 模型、runner 或进程错误。

本次 `none` 有 46 个显式 fail 和 1 个 timeout；`contact-sheet` 有 21 个显式 fail 和 1 个环境 error。因此 `summary.json` 的 `failures=67` 不等于总 non-success 69，论文主分母必须用 69，而不是只用 fail flag。

## 10. 完整聚合结果

| 指标 | `none` | `contact-sheet` | 差值（history − none） |
|---|---:|---:|---:|
| Cells | 160 | 160 | 0 |
| Success | 113 | 138 | +25 |
| Success rate | 70.625% | 86.250% | +15.625 pp |
| Non-success | 47 | 22 | −25 |
| Status | 113 success / 46 fail / 1 timeout | 138 success / 21 fail / 1 error | — |
| Decisions = model calls | 565 | 543 | −22（−3.89%） |
| Input tokens | 798,213 | 1,439,754 | +641,541（+80.37%） |
| Output tokens | 50,945 | 39,701 | −11,244（−22.07%） |
| Reasoning tokens reported | 31,705 | 20,976 | −10,729（−33.84%） |
| Summed runner `latency_s` | 3,021.5 s | 2,956.7 s | −64.8 s（−2.14%） |
| Mean `latency_s`/call | 5.35 s | 5.45 s | +0.10 s |
| API cost | $11.9960 | $17.3962 | +$5.4002（+45.02%） |
| Mean cost/call | $0.0212 | $0.0320 | +$0.0108 |

两条件合计为 1,108 次模型调用、2,237,967 input tokens、90,646 output tokens、52,681 reported reasoning tokens、5,978.2 秒累计 runner latency 和 $29.3922 provider-reported API cost。

需要谨慎解释 latency：runner 在 API 调用前启动计时，但在完成 JSON 解析和 `env.step` 后才写 `latency_s`。因此 analysis 中的该值包含模型请求、解析和环境高层动作执行，不是纯 API server latency，也不是整个 sweep 的 wall-clock 时间。当前模型层虽然另有 `reply.latency_s`，正式 trace 汇总使用的是 runner 外层计时。

`contact-sheet` 虽少 22 次调用，但每次平均 input 从 1,412.8 增至 2,651.5 tokens；输入增长使总成本仍增加 45.02%。cost 来自 provider usage metadata，不应从 token 数和公开价表反推替代。少数任务出现 history 输入更多但总 cost 更低，可能同时受调用路径、输出/reasoning 长度和 provider 计价影响；主文应报告实测 aggregate cost，不对单 cell 计价机制作无证据推断。

## 11. 逐任务结果

“Demo”表示该任务在 runner 中实际发送 demonstration contact sheet。`H-only/N-only/Both+/Both−` 分别表示仅 history 成功、仅 none 成功、两边成功、两边都不成功。

| Task | Demo | None success | History success | Δ/10 | Decisions N/H | Input tokens N/H | Cost N/H | H-only | N-only | Both+ | Both− |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `VideoUnmask` | ✓ | 10/10 | 10/10 | 0 | 14/14 | 32,590/39,966 | $0.4355/$0.2638 | 0 | 0 | 10 | 0 |
| `VideoUnmaskSwap` | ✓ | 10/10 | 10/10 | 0 | 20/20 | 46,990/65,430 | $0.7384/$0.6947 | 0 | 0 | 10 | 0 |
| `VideoRepick` | ✓ | 4/10 | 4/10 | 0 | 26/26 | 64,988/94,492 | $0.8949/$0.9935 | 0 | 0 | 4 | 6 |
| `VideoPlaceButton` | ✓ | 9/10 | 9/10 | 0 | 20/20 | 48,750/67,190 | $0.7047/$0.6449 | 0 | 0 | 9 | 1 |
| `VideoPlaceOrder` | ✓ | 10/10 | 10/10 | 0 | 20/20 | 48,950/67,390 | $0.6736/$0.6238 | 0 | 0 | 10 | 0 |
| `BinFill` | — | 8/10 | 9/10 | +1 | 60/63 | 39,505/139,692 | $0.5307/$1.8703 | 1 | 0 | 8 | 1 |
| `PickXtimes` | — | 10/10 | 10/10 | 0 | 56/56 | 37,232/122,056 | $0.4696/$1.6057 | 0 | 0 | 10 | 0 |
| `MoveCube` | ✓ | 10/10 | 10/10 | 0 | 19/19 | 46,505/63,101 | $0.6382/$0.5631 | 0 | 0 | 10 | 0 |
| `SwingXtimes` | — | 10/10 | 9/10 | −1 | 78/72 | 67,372/176,526 | $0.8655/$2.3197 | 0 | 1 | 9 | 0 |
| `ButtonUnmask` | — | 2/10 | 10/10 | +8 | 20/24 | 9,830/38,082 | $0.1811/$0.5116 | 8 | 0 | 2 | 0 |
| `ButtonUnmaskSwap` | — | 1/10 | 9/10 | +8 | 36/42 | 20,752/83,912 | $0.3471/$1.2456 | 8 | 0 | 1 | 1 |
| `PickHighlight` | — | 1/10 | 10/10 | +9 | 45/32 | 33,481/58,988 | $0.6242/$0.7957 | 9 | 0 | 1 | 0 |
| `InsertPeg` | ✓ | 10/10 | 10/10 | 0 | 20/20 | 49,780/68,220 | $0.7177/$0.6589 | 0 | 0 | 10 | 0 |
| `RouteStick` | ✓ | 10/10 | 9/10 | −1 | 33/34 | 85,565/132,633 | $1.4409/$1.7307 | 0 | 1 | 9 | 0 |
| `PatternLock` | ✓ | 1/10 | 2/10 | +1 | 51/31 | 138,145/118,304 | $2.2276/$1.3740 | 2 | 1 | 0 | 7 |
| `StopCube` | — | 7/10 | 7/10 | 0 | 47/50 | 27,778/103,772 | $0.5063/$1.5002 | 1 | 1 | 6 | 2 |

几个重要的分层观察：

- 5 个 `Video*` 任务没有任何 discordant pair；visual control history 没有改变它们的最终 pair outcome。
- 29 个 history-only success 中有 25 个来自三个瞬时 cue 任务，占 86.2%。因此 aggregate 改善不是跨任务均匀提升。
- `PatternLock` 两条件都很弱（1/10 vs. 2/10），且同时包含 2 个正向和 1 个反向翻转；它更像动作语义、路径读取、no-op 与历史解释的复合失败。
- `StopCube` 总成功数完全相同，却有一个正向和一个反向翻转，提示 timing 与 stale observation 的高方差。
- `VideoRepick` 的 10 个 pair 全部同成同败（4 both-success、6 both-non-success）。失败常在第一步发生，而第一步尚无 control history，因此该任务不能从本消融得到 visual history 效应。

## 12. Matched-pair 与 McNemar 分析

配对单位是相同的 `(task, episode)`，而不是独立抽取的两个 cell。2×2 表为：

| | History success | History non-success | 合计 |
|---|---:|---:|---:|
| None success | 109 | 4 | 113 |
| None non-success | 29 | 18 | 47 |
| 合计 | 138 | 22 | 160 |

- concordant pairs：127/160（79.375%）；
- discordant pairs：33/160；
- 净正向翻转：29−4=25，对应 25/160=15.625 个百分点；
- discordant-pair odds ratio 的点估计为 29/4=7.25，仅作为描述性量，不应在没有区间估计和聚类处理时过度解释；
- exact two-sided McNemar：在零假设下 33 个 discordant pair 的方向概率为 0.5，双侧精确 `p=2·P[Binom(33,0.5)≤4]=0.00001093`。

该 p 值说明在把 160 个 pair 当作交换、独立配对观测的标准 McNemar 假设下，29:4 的翻转不对称很难由方向随机性解释。但它不是“跨 RoboMME 任务普遍有效”的证据，原因是：

- 25/29 个正向翻转集中在 3 个任务，存在明显 task clustering；
- 同一任务的不同 episode 可能共享环境机制、prompt 和失败模式，未必独立；
- 任务集合是 benchmark 固定集合，不是从更大任务总体随机抽样；
- 每个 condition 对每个 episode 只有一次运行，没有模型采样 seed 重复。

论文可以把 McNemar 作为预注册式主配对检验，同时报告逐任务翻转表，并在后续实验中加入按 task cluster 的 bootstrap/permutation 或 hierarchical model。

## 13. Token、API cost、latency 与视频完整性

### 13.1 计算成本

history 条件的主要成本来自每轮重复发送视觉控制 sheet：input tokens 增加 80.37%，但由于成功路径和失败路径改变，调用数、output tokens 与 reported reasoning tokens 反而下降。最终实测 API cost 增加 45.02%。这给出了一个明确的 success–cost trade-off：+15.625 pp 成功率对应 +$5.4002、约 +45% provider cost。

由于两条件调用数不同，不能把总 latency 下降 2.14%解释为 history 更快。每 call 的 runner latency 反而从约 5.35 秒升到 5.45 秒；而且该计时包含 simulator action execution。

### 13.2 产物完整性

`analysis.json` 验证：

- 320/320 summaries；
- 320/320 traces；
- 320 attempt logs；
- `none` 下 0 张 control-history sheet；
- `contact-sheet` 下 383 张 control-history sheet；
- 320/320 MP4 均能被 OpenCV 解码；invalid=0；
- 视频时长 min 1.60 s、median 15.675 s、mean 17.014 s、max 66.35 s；
- 时长 ≤1.1 s 的视频为 0。

所有 cell 只有 1 个 attempt，没有基础设施重试。`RESULTS.md` 还声明每个 cell 保留逐步 screenshots；当前 analyzer 没有单独计数 screenshot completeness，因此如果论文附录要声称“每个 cell 的每一步截图均完整”，应另加专门审计。

### 13.3 “完整视频”的准确含义

当前 renderer 以 20 fps、512×512 输出：对 demonstration 每 3 帧取一帧作为稀疏 preview，并在末尾 hold 12 帧，然后追加所有记录到的 control motion frames。因而“full MP4”表示每个 cell 都有覆盖 agent 控制过程的完整产物，而不是保留原始 full-rate demonstration video。论文不能写成“模型或读者看到了完整原始视频”。模型看到的 demonstration 和 visual history 都是 24 帧 storyboard/contact sheet。

## 14. 失败类型与代表案例

### 14.1 瞬时 cue 在最终当前帧中消失

这是最清晰、最强的 history 正向机制。

- `ButtonUnmask` episode 0：两边第一步都按按钮。`none` 第二步点击 `[102,135]`，理由是“center container”，环境 fail；history 从按钮动作的 115 帧过程看到 reveal，点击 `[97,87]` 的 leftmost container 并 success。任务汇总从 2/10 升到 10/10。
- `PickHighlight` episode 0：两边第一步都按按钮。`none` 在动作结束后的当前帧点击 `[69,104]` 并 fail；history 从动作过程识别短暂白色高亮，点击 `[107,113]` 并 success。任务汇总从 1/10 升到 10/10。
- `ButtonUnmaskSwap`：从 1/10 升到 9/10，贡献 8 个 history-only success，符合“交换过程在最终帧丢失”的审计诊断。

这类结果支持“visual evidence retention matters”，但仍不能区分模型内部记忆与 harness 外部记忆，因为后者把证据重新显示给了无状态请求。

### 14.2 首步即失败：visual history 无法帮助

`VideoRepick` episode 0 两条件在 decision 0 都点击 `[104,116]`，理由相同，随后立即 fail。整个任务 4/10 vs. 4/10，10 个 pair 全部 concordant。由于第一轮不存在 prior control frames，这类失败更可能来自 demonstration 目标识别、任务语义或 episode 难度，而不是 control-history retention。

### 14.3 路径/no-op 与动作语义复合失败

`PatternLock` episode 0 中，两条件前两步都选择 left；history 在后续 sheet 中观察到先前动作没有预期位移，切换方向并在 5 个决策内成功，而 none 在第 4 个动作 fail。这个案例说明 visual history 可用于判断 action 是否真正造成进展。

但总体只有 1/10 vs. 2/10，不能据单个成功案例声称问题已解决。任务还出现 episode 9 的 none-only success，以及 episode 5 history 的环境 `status=error`。

### 14.4 过去图像干扰当前状态

4 个 none-only success 分别来自 `SwingXtimes` episode 2、`RouteStick` episode 2、`PatternLock` episode 9 和 `StopCube` episode 5。它们表明 history 并非单调有益：模型可能把过去位置当成当前位置、错误重放已经完成的阶段，或在 timing 任务中被稀疏采样误导。

`StopCube` episode 5 尤其直观：none 利用结构化 history 中的 0-frame wait，在 4 个决策后按按钮成功；history 多次等待和重新准备，在第 6 个决策按按钮失败。相反 episode 6 又是 history-only success，所以 aggregate 7/10 vs. 7/10 掩盖了相反方向的 pair-level 变化。

### 14.5 坐标与 benchmark-specific convention

早期审计证明 `SwingXtimes`、`InsertPeg` 和 `RouteStick` 的 world-left/right 与固定前视相机中的 image-left/right 相反。无 API 正确标签回放和加入固定坐标说明后的 GPT-6 重跑都成功。正式实验两条件共享这些说明，因此本次配对差异不由是否有坐标 note 导致；但高分依赖 benchmark-specific prompt，限制了对通用视觉空间推理的解释。

### 14.6 非显式 fail

`none/PickHighlight/episode 2` 是唯一 timeout；`contact-sheet/PatternLock/episode 5` 是唯一环境 error。两者都应在主成功率中算 non-success，不能从分母删除。后者也提醒我们，`infrastructure_failures=0` 不是“全部 320 个环境状态都正常成功或 fail”的同义词。

## 15. 有效性威胁

### 15.1 内部有效性

- **源码版本未冻结。** manifest 没有 git commit，且 reasoning 字段与现行脚本不一致。
- **模型服务非完全确定。** temperature 默认为 0，但托管 provider、模型 route 或 backend 可能发生变化；每个 cell 没有重复采样。
- **执行顺序未随机化。** sweep 按 episode→task→mode 顺序，且每个 pair 总是先 `none` 后 `contact-sheet`。API/backend 时间漂移可能与 mode 顺序混淆，尽管环境 cell 独立创建。
- **trace history 的可变引用问题。** 记录看似包含当前动作，需区分真实 sent history 与 post-step history。
- **latency 指标混合。** 它同时包含 API 与环境 action 执行，不能单独归因。
- **environment error 分类。** `status=error` 没有触发基础设施重试，可能把偶发环境问题算入处理效应。

### 15.2 构念有效性

- `none` 仍有结构化 action history、当前图像和重复 demonstration；不是无记忆 agent。
- demonstration 每轮“开卷”重复提供，不要求模型跨步保存示范。
- 24 帧均匀采样 sheet 既可能遗漏短事件，也可能重复旧帧和混淆当前状态；它只是外部记忆的一种实现。
- `multi_choice` 和 privileged planner 大幅抽象了机器人控制，最终 success 混合 recall、grounding、planning 与 evaluator。
- reasoning tokens 是 provider metadata，不是可验证的记忆状态。

### 15.3 外部有效性

- 只有一个模型 route、一个 provider、一个 benchmark split 和固定 task 集合。
- episode 0–9 不等于随机 seed 的广泛泛化；固定相机和布局可能放大 benchmark-specific shortcut。
- 改善集中在三个 transient-cue 任务，不能外推到所有机器人记忆任务。
- 所有任务使用同一 high-level interface，不能外推到 `ee_pose` 或低层控制。

### 15.4 统计结论有效性

- 标准 McNemar 没有显式处理 task cluster；显著性主要由三个任务贡献。
- 每个 condition 每个 episode 只有一次观测，无法估计模型调用方差。
- 16 个任务的平均不是按真实应用频率加权的总体。
- 未报告置信区间或多重比较校正；逐任务结果应作为描述性分析，而不是 16 次独立显著性检验。

## 16. 不能声称的结论

现有证据不支持以下表述：

- “GPT-6 已经解决 RoboMME”或达到完整 benchmark SOTA；
- “86.25% 证明 GPT-6 具备原生长期/episodic memory”；
- “none 是没有 memory 的 baseline”；
- “模型看了完整原始视频”；
- “模型自己完成了低层机器人运动规划”；
- “control history 对所有任务都有益”或“history 越多越好”；
- “McNemar p 值证明结果可推广到所有任务、模型或现实机器人”；
- “所有 non-success 都是模型认知错误”；
- “本实验隔离了 demonstration memory、action memory、visual memory 和 reasoning 的全部因果贡献”。

同样不能把早期 `ee_pose` 失败和本次正式 `multi_choice` 成功直接合并成一个总体成功率；两种 action space 的难度和 privileged information 不同。

## 17. RoboMME 是否仍能测 agent memory？谨慎论文论证

### 17.1 现有结果支持的论点

1. **RoboMME 对 memory scaffolding 有可测敏感性。** 在 160 个 matched pair 上，仅加入 visual control history 就产生 29 个正向与 4 个反向翻转。
2. **最强效应与瞬时证据任务对齐。** 25/29 个正向翻转来自按键揭示、交换和高亮任务，机制上符合“动作期间 cue 消失，当前最终帧不足”的预测。
3. **评测对象是整个 agent system。** 请求本身无 session state；harness 将 demonstration、action history 和 visual history 重新编码进每轮请求。因此分数反映模型与外部记忆设计的组合。
4. **RoboMME 仍有诊断价值。** 它能暴露 agent 是否保存了足以完成任务的过去证据，以及 history 何时造成干扰。
5. **但它不是纯 model-memory test。** 重复 demonstration、结构化 action history、benchmark-specific notes 和官方 planner 均提供 shortcut 或混杂。

### 17.2 推荐的中心 claim

> 在无状态、逐轮独立 API 调用的多模态 agent 中，RoboMME 的任务成功率显著依赖 harness 是否重新呈现过去控制过程的视觉证据。该 benchmark 仍可测量 agent-level memory pipeline 的有效性，但不能在未控制 observation protocol、action abstraction 和 benchmark conventions 时，把最终 success rate 归因为基础模型的 episodic memory。

这个 claim 与数据的因果粒度一致：它谈的是“当前 harness 中视觉控制历史的边际作用”，不谈模型内部表征，也不宣称 benchmark 无效。

## 18. 建议的 paper figures 与 tables

### Figure 1：请求协议与信息边界

画出 demonstration、structured action history、visual control history、current RGB 和 model reasoning 的来源与时间轴。突出“每轮是独立 API request”，并用虚线表示 reasoning 不进入下一轮。该图应成为理解论文的第一张方法图。

### Figure 2：matched outcome mosaic / Sankey

展示 109 both-success、18 both-non-success、29 history-only、4 none-only。旁边标出 +15.625 pp 和 exact McNemar `p=1.093e-5`。

### Figure 3：逐任务配对效应

用 task-level slope graph 或 forest-style dot plot 展示每任务 10 个 episode 中 none/history 成功数。按瞬时 cue、示范依赖、序列/计数、空间路径四类排序。视觉上应明确 25/29 正向翻转集中在三个任务。

### Figure 4：代表性 episode 时间条

选择 `ButtonUnmask` 或 `PickHighlight` episode 0：展示按钮前、短暂 reveal/highlight、动作结束当前帧、none/history 的点击像素与 outcome。它能直接说明为什么当前最终帧不足。

### Figure 5：accuracy–cost trade-off

两点即可：`none`（70.625%，$11.9960）和 history（86.25%，$17.3962），附 input token 和 call 数。不要把两点拟合成趋势线。

### 主文/附录表建议

- **Table 1：协议因素表。** 明确哪些输入固定、哪些被操纵，以及 `none` 为何仍有 action history。
- **Table 2：aggregate outcome + compute。** 直接使用第 10 节表。
- **Table 3：逐任务 matched outcomes。** 主文可保留成功数与 H-only/N-only，完整 token/cost 列放附录。
- **Table 4：失败 taxonomy。** 列 transient cue loss、demo misidentification、no-op/path、history interference、coordinate convention、environment timeout/error，并给代表 episode。
- **Appendix provenance table。** 列 model/provider、episode、budgets、artifact hashes、git commit、reasoning flag、环境/依赖版本；现有缺失字段用 “not recorded” 而非猜测。

## 19. 下一步关键 ablations

按论文信息增益优先级建议：

1. **2×2 memory source 分解。** Structured action history on/off × visual control history on/off，直接区分符号状态与视觉状态贡献；无 history 条件仍需提供当前帧和最小合法任务文本。
2. **Demonstration exposure。** 每轮重复 demonstration vs. 仅 decision 0 提供；这才更接近测量模型/harness 是否保存示范。
3. **History representation。** 最后一帧、最近 K 帧、24 帧均匀 sheet、event-triggered frames、短视频；同时控制像素和 token budget。
4. **负对照。** 打乱 control-history 时间顺序、提供其他 episode/task 的 history、遮盖 transient cue；检验收益是否来自正确时序证据而非额外图像或位置先验。
5. **因果 cue 测试。** 针对 `ButtonUnmask*`/`PickHighlight`，只保留 reveal/highlight 关键帧或只删除关键帧，验证 25 个集中翻转的机制。
6. **随机化运行顺序与重复调用。** 每 pair 随机 mode 先后；每个 cell 至少多个 API seeds/runs，以估计托管模型方差。
7. **任务聚类统计。** 增加 episodes 后使用 task-cluster bootstrap、分层 logistic model 或按 task 的 permutation test，避免把同机制 episode 当完全独立。
8. **动作抽象分层。** 同一任务分别报告 `multi_choice`、`ee_pose` 和低层 control；将 recall/grounding、skill planning 和 final evaluator outcome 分开。
9. **坐标稳健性。** image-left/right vs. world-left/right prompt 对照、水平镜像并同步镜像 point、改变相机位姿；验证 benchmark-specific mapping 是否泛化。
10. **环境错误政策。** 预先定义 `status=error` 是否重试、重试次数和主/敏感性分析，避免 mode-specific 环境异常进入处理效应。
11. **模型与 provider 复现。** 冻结 git commit、依赖、reasoning flag、route/version；至少增加一个不同模型和一个可控本地模型，验证结论是否只属于单一托管 route。
12. **视频/trace 审计增强。** 保存 `history_sent`、request hash、response ID、纯 API latency、env-step latency 和每步 screenshot 清单，消除现有可变引用与混合计时问题。

## 20. Workshop paper 可直接使用的结论段落

在 RoboMME `test` split 的 16 个任务和 10 个 matched episodes 上，我们比较了两种无状态 API agent 协议。两种协议均在每轮提供相同 prompt、当前 RGB、可用高层动作、结构化 action history，以及适用任务的重复 demonstration contact sheet；唯一差异是是否额外提供由此前控制过程均匀采样得到的 24 帧 visual control-history sheet。`openai/gpt-6-astra` 在 `none` 下成功 113/160（70.625%），在 `contact-sheet` 下成功 138/160（86.25%），绝对提高 15.625 个百分点。160 个配对中，29 个仅 history 成功、4 个仅 none 成功，exact two-sided McNemar `p=1.093e-5`。然而，25/29 个正向翻转集中在三个依赖短暂视觉 cue 的任务，且 history 增加 80.37% input tokens 与 45.02% API cost，并造成 4 个反向翻转。结果表明 RoboMME 对 agent harness 的外部视觉记忆设计高度敏感：它仍能诊断 agent-level memory pipeline，但最终成功率不能在缺少更严格控制时被解释为基础模型原生 episodic memory 的独立证据。
