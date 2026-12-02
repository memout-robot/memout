# RMBench 单次决策协议与 Harness 精简设计

Date: 2026-10-09

Status: implemented on `feat/rmbench-single-attempt`; ablation (section 8.1) pending.
Implementation record: `docs/superpowers/plans/2026-10-09-rmbench-single-attempt-protocol.md`

Related designs:
`docs/superpowers/specs/2026-10-08-rmbench-all-task-franka-design.md`,
`docs/superpowers/specs/2026-10-08-rmbench-wrist-rgbd-grasp-refinement-design.md`

Evidence base: this worktree (`feat/rmbench-all-tasks`, commit `c752359`) 下
`runs/` 里全部 RMBench run 的 `runtime_state.json`、`summary.json`、
`decisions/*/response_*.json` 与 `decisions/*/refinement/*.json`，共 740 个
skill 事件、801 次决策调用、235 次身份确认调用、242 次 grasp。

## 1. 目标

**Agent 只是一个拥有记忆的高层规划器。** 模型每次说要做什么（一个 skill
加一个像素位置），harness 用设计好的工具直接执行出来；模型不参与几何、
不参与恢复。参照形态是 RoboMME 的 `scripts/run_multichoice_episode.py`：
一次调用选一个动作并指一个点，harness 执行，非法或错误立即终止，
`action_history` 文本做 symbolic memory，控制帧 contact sheet 做 visual
memory 的实验开关。

RMBench 与 RoboMME 的差别只有两处：RMBench 没有 oracle skill planner，所以
grasp / transport / place 这些工具要由我们自己用公开 RGB-D 和 CuRobo 实现；
RMBench 是双臂，手臂选择交给 harness 按可达性决定。除此之外的所有附加环节
都应该与 RoboMME 对齐。

这个 harness 的目的是测**记忆方法**对模型规划质量的影响，而不是测模型的
错误恢复能力，也不是测感知与执行层的鲁棒性。当前实现把三者混在一起：

- 模型每个 skill 失败后都能重新决策，系统提示还在教它怎么恢复；
- 感知与执行层的失败（滑落、超时、精化门）会回到模型那里再花一次调用；
- 每次调用都附带一张 5760×960 的记忆拼图，占输入 token 的约 70%。

结果是单个 episode 最多 24 次调用、最贵 $4.56，`cover_blocks` 的七次诊断
花了 $10.10，而成功率上的收益几乎为零：16 个评测成功的 episode 里只有 2 个
是靠重试救回来的。

本设计做四件事：

1. **指点接口**：模型用像素指定目标，不再用文字描述。
2. **单次决策协议**：模型对每个 skill 只决策一次；语义错误立即终止
   episode，执行错误由 harness 自己重做，不回到模型。
3. **精简 harness**：去掉数据证明无效或净负面的环节。
4. **指标分离**：分别报告 planning-correct rate 与端到端 success。

## 2. 证据摘要

### 2.1 失败归属

| 类别 | 失败码 | 次数 | 占比 |
| --- | --- | --- | --- |
| 模型可归责 | AMBIGUOUS_TARGET 40、TARGET_IDENTITY_REJECTED 13、INVALID_REQUEST 1、OBJECT_NOT_ATTACHED 1 | 55 | 23% |
| harness 可归责 | LOCAL_REFINEMENT_AMBIGUOUS 35、UNREACHABLE_TARGET 27、OBJECT_SLIPPED 27、EXECUTION_TIMEOUT 23、LOCAL_CORRECTION_OUT_OF_BOUNDS 21、PLACE_NOT_CONTAINED 13、DESTINATION_TOO_SMALL 11、TARGET_NOT_VISIBLE_IN_WRIST 11、GLOBAL_GROUNDING_LOW_QUALITY 5、UNVERIFIED_EFFECT 3 | 176 | 74% |
| 其他 | DESTINATION_NOT_FOUND 5、BUDGET_EXHAUSTED 1 | 6 | 3% |

单次 grasp 的成功率是 133/242 = 55%。如果任何失败都终止 episode，六次搬运
的任务无论记忆多好，端到端成功率都会趋近于零。所以终止规则只能对语义
失败生效，执行失败必须由 harness 吸收。

AMBIGUOUS_TARGET 是模型可归责里最大的一类。它的根源是文字 query 在同类
多实例场景下不够用，而不是模型不知道要哪个物体：13 次身份确认拒绝的理由
全部是全局定位锁到了别的东西（蓝垫子而非红块、蓝订书机而非白笔）。改用
指点后这一类失败不再存在。

### 2.2 腕部几何精化

| 指标 | grasp | place |
| --- | --- | --- |
| 修正次数 | 162 | 111 |
| xy 修正量中位数 | 0.22 cm | 0.26 cm |
| xy 修正量均值 / 最大 | 0.46 cm / 2.46 cm | 0.57 cm / 3.63 cm |
| yaw 修正中位数 / 最大 | 0° / 3.2° | — |
| 修正 < 0.5 cm 且 < 1° 的比例 | 62% | — |
| 精化门自身制造的失败 | 36 / 242 = 15% | 31 / 142 = 22% |

块是 4 cm 见方，Franka 开口 8 cm，修正量在容差内。头部 RGB-D 自报的不确定度
中位数 2.25 cm，但腕部重测只挪 0.2 cm，说明全局定位已经足够准。几何精化没有
防住 27 次 OBJECT_SLIPPED，这些 case 的修正量反而更大（中位数 0.87 cm）。
214 次视角对齐移动（中位数 4.9 cm）各多一个 chunk 和一轮观测。

### 2.3 身份确认

13 次 reacquire 拒绝逐条核对，全部是全局定位锁错了对象。确认门在文字
query 方案下有效。改用指点后，实例由模型自己指定，再让同一个模型确认自己
的选择没有信息增益，这次调用随 Grounding DINO 一起移除。

### 2.4 决策冗余

| 项目 | 证据 |
| --- | --- |
| observe | 122 次（占决策 16%），物理上是 hold chunk；97 次带 target，16 次因 AMBIGUOUS_TARGET 失败 |
| observe 只为写 record | 102 次带 record；但 613/740 的事件都带 record，任何 skill 都能写记忆 |
| reach | 30 次，14 次 UNREACHABLE、5 次 AMBIGUOUS，成功率 37% |
| 腕部视角 grounding 入口 | spatial_hint 指名腕部视角 29 次，21 次失败（72%） |
| schema 纠错重试 | 801 次决策、235 次确认里 0 次触发 |
| DiskCache | 建在每个 run 的目录下，key 含仿真像素，跨 run 零命中 |

transport 成功后接 place 的 124 次里 122 次目标一致、0 次被拒。这说明模型
在这一步不会出错，但两者仍保留为独立 skill：将来会有不经 transport 的
place（例如原地放下），合并会把这条路堵死。

### 2.5 每次调用的 token 构成

`place_block_mat` seed 100000 成功 run 的第 17 次决策，输入 12,303 token：

| 分项 | 估算 token |
| --- | --- |
| 6×4 contact sheet（5760×960，约 9 MB PNG） | 6,500 |
| 记忆事件 JSON 文本（14k 字符，含 17 位精度世界坐标） | 3,300 |
| 4 张当前图 320×240 | 1,000 |
| system prompt + CURRENT_CONTEXT | 1,500 |

只有 1 个事件时 `np.linspace(0, 0, 24)` 把同一帧重复 24 次，所以从第二次决策
起就是满额。输出 token 每次 50–130。RoboMME multi_choice runner 每次输入
1,412 token（无控制 sheet）或 2,651 token（有），每次 $0.02–0.03。

## 3. 模型接口：指点

### 3.1 请求格式

模型只看一张 head 当前帧（320×240）和记忆槽，返回：

```json
{"skill": "grasp", "point": [row, col], "record": "optional short fact"}
```

- `skill` ∈ {`observe`, `grasp`, `transport`, `place`, `release`, `done`}。
- `point` 是 head 图像素坐标，`grasp` / `transport` / `place` 必填，
  `observe` / `release` / `done` 禁止。
- 没有 `arm`、`query`、`spatial_hint`、`part`、`constraints`。
- `record` 任何 skill 都可带，写入记忆文本。

### 3.2 harness 如何把点变成几何

1. 像素越界或在禁止 point 的 skill 上出现 → `INVALID_REQUEST`，planning。
2. 该像素深度无效（0、NaN、超出工作区）→ `POINT_OFF_OBJECT`，planning。
3. SAM2 以该像素为点提示分割（`perception/hf_grounder.py` 已有 SAM2
   调用，去掉 Grounding DINO 的框提示路径）。mask 为空或主要落在支撑平面
   上（`rgbd.py` 现有的平面剔除判定）→ `POINT_OFF_OBJECT`，planning。
4. mask 通过 `assess_global_grounding` 的质量门（面积比例、不确定度、
   支撑面溢出）→ 现有 `GroundedTarget`；不通过 → `GLOBAL_GROUNDING_LOW_QUALITY`，
   execution。
5. `transport` / `place` 的点走 `DestinationGrounder`，角色固定为
   surface：点所在的平面区域即目的地；点落在非平面物体上也按其顶面处理
   （cover_blocks 把 lid 放到 block 上的情形）。`DESTINATION_TOO_SMALL`
   仍是 execution。
6. 手臂由 `ManipulationSkillMachine._default_arm` 按可达性选择；
   transport / place 沿用持有该物体的手臂。

### 3.3 记忆里的目标表示

事件文本只记 `skill`、`point`、`status`、`record`。模型之后需要「同一个
物体」时，靠记忆帧（见 4.3）和当前帧对照自行指点，harness 不做跨时刻的
实例匹配。这正是要测的记忆能力。

## 4. 单次决策协议

### 4.1 规则

1. **每个 skill 只向模型要一次决策。** runtime 在 `_decide` 之后不再因为该
   skill 的失败重新进入 `_decide`。
2. **语义失败终止 episode。** 终止原因记为 `planning:<failure_code>`，
   `summary.json` 增加 `failure_class: planning`。评测器那边 episode 由
   `get_action` 返回空列表结束或自然超时。
3. **执行失败由 harness 重做同一个 SkillRequest。** 最多 `execution_retries`
   次（默认 2），不发模型调用，不写新的 CanonicalEvent，只在该事件的
   `effects.attempts` 里记录每次的失败码。重做前用同一个像素重新分割；
   模型完全不知情。
4. **重做仍失败则终止 episode。** 终止原因 `execution:<failure_code>`，
   `failure_class: execution`。这类 episode 不计入记忆指标的分母（见第 7 节）。
5. **不再向模型反馈 IMMEDIATE_RESULT。** 模型只看当前观测与记忆槽。记忆里
   的事件状态永远是 `succeeded`，因为失败事件不会被记录。
6. **done 的判定不变。** 模型声明 done 后 runtime 进入 terminal；评测器判定
   成功与否。过早 done 是 planning failure 的一种，由评测器结果体现。

### 4.2 失败码归属表

| 失败码 | 归属 | 说明 |
| --- | --- | --- |
| INVALID_REQUEST | planning | 格式、越界、skill 与 point 不匹配 |
| POINT_OFF_OBJECT | planning | 点没有落在可分割的物体或平面上 |
| OBJECT_NOT_ATTACHED（请求层） | planning | 没有持有物却要 transport / place |
| UNREACHABLE_TARGET | execution | 手臂由 harness 选 |
| OBJECT_SLIPPED、EXECUTION_TIMEOUT、PLACE_NOT_CONTAINED、UNVERIFIED_EFFECT、GLOBAL_GROUNDING_LOW_QUALITY、DESTINATION_TOO_SMALL | execution | 感知或物理 |
| AMBIGUOUS_TARGET、DESTINATION_NOT_FOUND、TARGET_IDENTITY_REJECTED、LOCAL_*、TARGET_NOT_VISIBLE_IN_WRIST | 不再产生 | 文字 query、确认门、精化门移除 |
| BUDGET_EXHAUSTED | budget | 单独一类 |

### 4.3 系统提示的改动

`src/robomem/policy/skill_policy.py` 的 `SYSTEM_PROMPT` 重写为 RoboMME
runner 那种长度：世界坐标约定、skill 表、`point` 的含义、`record` 的含义、
JSON 格式。删除：

- 「Treat OBJECT_SLIPPED … Do not issue lift … until a later grasp succeeds」一段；
- 「After LOCAL_REFINEMENT_AMBIGUOUS or TARGET_IDENTITY_REJECTED … retry grasp
  with that other empty arm」一段；
- 「Global target grounding uses the current head RGB-D by default. If the target
  is absent … name the exact "left wrist view"」一段；
- 「After transport fails with UNREACHABLE_TARGET or EXECUTION_TIMEOUT …」一段；
- 「The harness reports the immediately preceding skill result …」一句；
- 所有关于 `query` 该怎么写的指导。

`src/robomem/policy/rmbench_prompt_notes.py` 里同样删掉各任务 note 中关于
失败后如何重试、换手、换视角的句子，以及所有「query 用什么名词」的句子，
只保留任务语义（顺序、完成条件、坐标约定）。

## 5. Harness 精简

### 5.1 移除

| 项目 | 位置 | 处理 |
| --- | --- | --- |
| 文字 query + Grounding DINO | `perception/hf_grounder.py` 的检测路径、`grounding.ground_target` 的 query 分支 | 删除；SAM2 点提示成为唯一分割入口 |
| 身份确认 `confirm_target` | `rmbench_runtime._handle_refinement_request`、`policy/target_confirmation.py` | 删除调用；模块保留供 RoboMME 或对照使用 |
| grasp 腕部几何精化（alignment + refine） | `rmbench_runtime._handle_refinement_request`、`manipulation.py` 的 `await_refinement` / `view_alignment` / `correction` 阶段 | 默认关闭；`grasp_refinement.mode` 默认 `disabled`，代码保留供对照 |
| place 腕部几何精化 | 同上的 `place_view_alignment` / `await_place_refinement` / `place_correction` | 同上 |
| reach、lift | capabilities、`SkillName` 模型侧 schema | 删除；grasp 自带 pre_grasp 和 lift |
| observe 带 target | `manipulation.start` | observe 不接受 point，不做分割，只是 hold 一个 chunk 并写 record |
| 腕部视角 grounding 入口 | `rmbench_runtime._request_grounding_camera` | 删除，固定 head |
| 模型侧 arm 字段 | `SkillRequest.from_dict` 的模型侧 schema | 删除，runtime 填 `auto` |
| IMMEDIATE_RESULT | `render_skill_messages` | 删除 |
| left_wrist、right_wrist、third_view 当前图 | `render_skill_messages._current_views` | 删除，只发 head |
| DiskCache（run 内） | `rmbench_bootstrap.build_runtime` | 改为 `ROBOMEM_CACHE_ROOT`（netscratch）下的共享目录；默认仍启用，便于回放 |

### 5.2 保留

| 项目 | 理由 |
| --- | --- |
| 抬起后公开观测验证（RGBDTargetTracker） | 27 次 OBJECT_SLIPPED 全靠它，XPolicyLab 没有手指反馈。改为 SAM2 以预测位置的投影像素做点提示 |
| 放置含容验证 | 13 次 PLACE_NOT_CONTAINED 是真实放偏 |
| transport 与 place 两个独立 skill | 将来会有不经 transport 的 place |
| schema 纠错重试 | 从未触发，零成本 |
| 每 episode 预算 | 上限改为计划长度相关（见 6.3） |

### 5.3 记忆负载

`src/robomem/memory/episode_history.py` 与 `perception/contact_sheet.py`：

- contact sheet 只拼实际存在的帧，列数 `min(6, n)`，行数 `ceil(n / 6)`，
  不重复采样；整张缩放到宽 ≤ 1536。
- 记忆帧只保留 head 视图，不再三视图横拼。每格叠画该次决策的 `point`
  标记，这样模型在记忆帧里能看到自己当时指了哪里。
- `CanonicalEvent.render()` 只输出 `decision`、`skill`、`point`、`status`、
  `record`；`effects` 整个移出模型可见文本（仍写入 `events/*.json` 产物）。
- `robot_state` 不再进入请求。模型不输出位姿，也不需要位姿。

## 6. 配置

### 6.1 新增键（`configs/rmbench/all_tasks_point.yaml`，`all_tasks.yaml` 保持为对照组 A）

```yaml
decision_protocol:              # 顶层 protocol: ws 是 XPolicyLab 的传输协议，不能复用
  single_attempt: true          # 语义失败终止，不回到模型
  execution_retries: 2          # harness 对同一 SkillRequest 的重做次数
  target_spec: point            # 模型用 head 图像素指定目标
  arm_selection: harness        # 模型侧 schema 不含 arm

grasp_refinement:
  mode: disabled                # wrist_rgbd 仅用于对照

memory:
  contact_sheet_max_width: 1536
  frame_views: [head]
  annotate_points: true

prompt:
  views: [head]
  include_immediate_result: false
```

### 6.2 旧键

`max_phase_replans`、`grasp_refinement.*` 的其他字段、`perception.detector_model`、
`perception.box_threshold` 保留但默认不生效；`budget.max_model_calls` 改为由
6.3 推导的上限，yaml 中仍可覆盖。

### 6.3 预算

每个任务在 `rmbench_prompt_notes` 旁登记理想计划长度 `plan_length`：理想
执行下模型需要做出的决策次数，含 done，含该任务必需的 observe。例如
`observe_and_pickup` = 3（observe、grasp、done），`place_block_mat` = 19
（三块各两趟，每趟 grasp、transport、place，加 done）。

`max_model_calls = plan_length + 2`。每个决策恰好一次调用，余量 2 留给
schema 纠错重试。超出即 BUDGET_EXHAUSTED，归为 budget 类。

## 7. 指标与产物

每个 episode 的 `summary.json` 增加：

```json
{
  "failure_class": "none | planning | execution | budget",
  "termination_reason": "planning:POINT_OFF_OBJECT",
  "plan_length": 19,
  "decisions_made": 7,
  "execution_retries_used": 1
}
```

sweep 汇总报告三个数，均带 Wilson 区间：

| 指标 | 定义 |
| --- | --- |
| planning-correct rate | `failure_class ∈ {none, execution}` 的 episode 比例。记忆方法的主指标 |
| end-to-end success | 评测器 success 的比例 |
| execution-conditioned success | 在 `failure_class ≠ execution` 的 episode 中评测器 success 的比例 |

`decisions/NNNN/decision.json` 记录 `point`、分割 mask 路径与归属判定。
`events/NNNN.json` 保留完整 effects，供事后分析。

## 8. 验证

### 8.1 对照实验

同一组 seed（先用 100000 加 4 个新 seed），`observe_and_pickup` 与
`place_block_mat` 各跑：

| 组 | 配置 |
| --- | --- |
| A（现状） | 当前 `all_tasks.yaml` |
| B | A + `grasp_refinement.mode: disabled` |
| C | B + 指点接口 + 单次决策协议 + 精简 + 记忆负载缩减 |

比较 planning-correct rate、end-to-end success、每 episode 调用数与费用。
预期：B 的成功率不低于 A；C 的调用数等于计划长度附近、每次输入 token
降到 3k 以下、费用降 80% 以上。

### 8.2 单元测试

- 指点：越界、无效深度、空 mask 各自产生正确的 planning 失败码；有效点
  产生与旧 query 路径相同结构的 `GroundedTarget`。
- runtime：语义失败后不再调用模型；执行失败重做同一请求且不写新事件；
  重做耗尽后 `failure_class = execution`。
- 模型侧 schema 拒绝 `arm`、`query`、`spatial_hint`、`reach`、`lift`。
- contact sheet：1 帧 → 1 格，7 帧 → 6+1 两行，宽度不超过 1536，point 标记
  落在正确像素。
- `CanonicalEvent.render()` 不含任何浮点坐标。
- RoboMME 隔离测试不受影响（`tests/test_rmbench_isolation.py`）。

### 8.3 回归

`PYTHONPATH=src pytest -q` 全绿；`git diff --check` 无尾随空白。
`docs/RMBENCH_INITIAL_PILOT.md` 增加一节记录 8.1 的结果后，本设计才算验证完成。

## 9. 验收标准

1. 任一 episode 的模型调用数 ≤ `plan_length + 2`，每次输入 ≤ 3,000 token。
2. 语义失败后 `decisions/` 目录不再新增；`summary.json` 的 `failure_class`
   正确。
3. 执行失败的重做不产生模型调用、不写入记忆。
4. `place_block_mat` seed 100000 在配置 C 下评测成功，调用数 ≤ 21，
   费用 ≤ $0.60。
5. 8.1 的三组对照结果写入 pilot 报告。

## 10. 已拍板的决定

| 问题 | 决定 | 日期 |
| --- | --- | --- |
| 目标指定方式 | 指点。文字 query 歧义太大 | 2026-10-09 |
| transport 与 place 是否合并 | 不合并。将来会有不经 transport 的 place | 2026-10-09 |
| AMBIGUOUS_TARGET 限定词表 | 不需要。指点后该失败类不存在 | 2026-10-09 |
| observe 是否计入 plan_length | 计入。plan_length 是理想决策数，手填 | 2026-10-09 |
| 身份确认调用 | 随指点一起移除。模型确认自己的指点没有信息增益 | 2026-10-09，待复核 |
