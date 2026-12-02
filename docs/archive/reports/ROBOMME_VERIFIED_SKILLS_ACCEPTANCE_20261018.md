# RoboMME skills：先本地驱动，再验收，再由用户放行评测

状态：**本地工程验收 PASS；正式模型评测 NOT RUN，等待用户另行放行。**

分支：`feat/robomme-verified-skills`。旧分支、main、RMBench 和原始 68/160
的付费实验全部保留。这里的本地运行不是 GPT-6 的新实验结果。

## 最终验收结论（2026-10-18 上午）

冻结代码：`d53e11f0f64480e9a97adf5c47d0a75919fcfd76`。
最终证据目录：`runs/verified_skills_acceptance_v9_20261018/`。
两个 GPU 各一个队列，从 06:19:59 到 07:14:18 EDT，约 54 分钟；期间无源码改动。

| 验收门槛 | 结果 | 证据 |
| --- | --- | --- |
| 软件回归 | PASS：345 项测试、11 项子测试 | `software-tests.xml`、`final-software-tests.xml` |
| 完整任务组合 | PASS：350/350 | 7 个任务族，每族完整 val0–49；官方 evaluator 成功 |
| 机器人几何/运动探针 | PASS：48/48 | 全部 16 个任务环境，各 val0–2；不算任务成功 |
| 明确提供语义的控制检查 | PASS：36/36 | 剩余 9 个任务族，12 个案例各重复 3 次；不是模型记忆成绩 |
| 历史失败 seed 单列回归 | PASS：11/11 | 不计为独立新 seed，失败列表没有删减 |
| 以上合计 | **PASS：445/445** | `progress.json`：complete、acceptance_pass=true |
| 全量产物核验 | **PASS：445/445** | `audit.json`：无源码漂移、manifest 精确覆盖、全部检查通过 |
| 额外真实故障注入 | PASS：1/1，905 步 | 下文单列；不混入正常 445 项 |
| 评测模型 API | 调用 0；输入/输出 tokens 记录均 0；费用记录 $0 | 本地程序分支不构造模型客户端 |
| GPT-6/Opus 理解与记忆、正式 test | **NOT RUN / NOT VERIFIED** | 新 skill-library 的正式入口仍锁定 |

445 次检查覆盖 381 个不同 `(task, episode)` 组合，包含重复和探针，不是
445 个独立记忆评测 episode。397 次官方任务完成与 48 次 primitive-only
通过分开统计。共执行 196,379 个控制步；产物核验检查了 88,686 份公开状态
快照和 204,083 帧视频。每段视频均为 20 fps，实际帧数等于 writer 报告值，
覆盖全部控制步，首尾均可解码；最短 2.25 秒是短运动探针，不是长任务被截断。

纯运动学检查共 595 次，其中 11 次在动作之前拒绝局部不可行的夹爪朝向
（PickXtimes 10 次、ButtonUnmaskSwap 1 次）。这些不是失败重试洗分；
它们不推进物理时间，由共享技能在同一次运行中检查等价朝向后继续。

### 逐任务覆盖

| 完整任务组合 | val episode | 官方成功 |
| --- | --- | --- |
| SwingXtimes | 0–49 | 50/50 |
| BinFill | 0–49 | 50/50 |
| ButtonUnmask | 0–49 | 50/50 |
| ButtonUnmaskSwap | 0–49 | 50/50 |
| PickXtimes | 0–49 | 50/50 |
| StopCube | 0–49 | 50/50 |
| PickHighlight | 0–49 | 50/50 |

| 提供语义的控制检查（不是模型成绩） | val episode | 每个案例重复次数 | 官方成功 |
| --- | --- | --- | --- |
| InsertPeg | 0、3、4 | 3 | 9/9 |
| PatternLock | 0、3 | 3 | 6/6 |
| RouteStick | 3 | 3 | 3/3 |
| MoveCube | 0 | 3 | 3/3 |
| VideoUnmask | 0 | 3 | 3/3 |
| VideoUnmaskSwap | 0 | 3 | 3/3 |
| VideoRepick | 0 | 3 | 3/3 |
| VideoPlaceButton | 0 | 3 | 3/3 |
| VideoPlaceOrder | 0 | 3 | 3/3 |

### 技能到实际验证的对应

| 技能族 | 实际验证 |
| --- | --- |
| RGB-D 标定、颜色/metric 几何 | 16 环境的双相机标定探针；7 个组合程序完整 50-seed 回归 |
| 自由空间移动/旋转 | 48 个测量到达探针，加后续全部任务组合 |
| 抓取、保持、放置、释放 | 6 个含抓取的完整组合族，以及 Video、InsertPeg、MoveCube 控制案例；释放/抬升失败另有软件故障回归 |
| 接触/按钮/时序动作 | StopCube、ButtonUnmask/Swap、Swing、BinFill、PickXtimes 的实际任务完成 |
| 帧间跟踪/遮挡保留 | ButtonUnmaskSwap 的 val0–49；软件另测缺帧保留和新对象注册 |
| 显式路径/圆弧 | PatternLock 6 次、RouteStick 3 次提供语义的实际控制 |
| 杆几何/端点变换/插入、推进 | InsertPeg 9 次、MoveCube 3 次提供语义的实际控制 |

没有验证通用真机 grasp/pull/任意 6D 装配；这些接口仍受下面列出的 Panda、
桌面和可观测几何假设约束。

### 额外真实恢复验证

`runs/verified_skills_extra_20261018/forced_physical_retry_v9/diagnostic/BinFill/val046_rep0/`
用故障注入程序强制已知受阻的短轴先执行。真实下降在距离目标 3.34 cm 处受阻，
共享技能垂直退回、从新的关节状态重新预检、切换可行长轴，905 步后官方成功。
`execution/stderr.log` 中同时记录了原 stall、第二轴 reached 和
`forced_physical_recovery_verified: 1`。该项的完整视频、动作、公开字段和冻结
实现核验也通过。故障注入的 seed-specific 坐标只存在 runs 内的诊断程序，
不在共享技能或正常任务组合程序中。

约定工程验收范围内未发现遗留阻断项；这不是“任意技能、任意场景永远无错”
的保证。模型能否正确理解示范、选择目标和使用接口，必须等用户放行后另测。

## 本次边界

- 编码 agent 自己读公开图像、编写程序、驱动本地 train/val 仿真，修正后复查。
- 不调用 GPT-6/Opus，不开 subagent，不运行 test。local-program 分支不构造模型客户端。
- 验收子进程额外清空已知 API 凭据，并把 secrets 文件设为 `/dev/null`。
- 新 skill-library 版本的 test 入口锁定，等待用户下一次明确放行。
- 保留每次失败，不能用修好的重试覆盖原来的失败，更不能称为首次成功率。

## 新的执行接口

程序从冻结的 `public_skills` 模块调用几何/数值技能，不再每个 episode
重写底层实现。模块只有 NumPy、OpenCV 和标准库，不导入 RoboMME、ManiSkill
或任务 Oracle。任务对象、端点、入口、方向和次数仍由调用者提供。

主要接口：

| 接口 | 验证的内容 | 不承诺的内容 |
| --- | --- | --- |
| `components` / `metric_components` | RGB-D 几何候选；后者能拆开图像相邻、深度不同的表面 | 不是 GT instance segmentation；完全接触/遮挡物体仍可能歧义 |
| `Skills.move` / `hold` | 有界位姿跟踪、到达检查、保留夹爪状态、无进展报错 | 不自动规划避障路径 |
| `Skills.touch` | 接触与自由空间到达分开；支持预备姿态后的短时按压 | 接触候选不等于按钮或任务已完成 |
| `grasp_candidates` / `Skills.pick` / `place` / `release` | RGB-D 顶面候选轴/夹指空间避让、局部进近有界重试；提升失败保留 candidate；实测张开才清空抓取；放置保留朝向 | 不是 GT grasp/通用 6D grasp 网络；零观测碰撞不是无碰撞保证 |
| `PointTracker` | 帧间几何关联，遮挡时保留已有位置 | 不恢复完全不可观测、身份混淆的任意交换 |
| `arc_waypoints` / `trace_path` | 显式笛卡尔路径和圆弧执行 | 不选择任务路线或记忆答案 |
| `rod_candidates` / `box_candidates` | 桌面水平杆、抬高盒体的几何拟合 | 不选择记忆中的杆/端点，不定位隐藏孔洞 |
| `advance_contact` / `insert_rod` | 显式入口、方向、杆和端点的有界接触推进/水平插入搜索 | 不自动决定任务目标；视觉确认回调由调用者提供 |

这些是本 adapter 中 z=0 桌面和 Panda 数值控制接口下的具体实现。接口以显式
几何参数组织，可以移植；不能宣称无需标定/适配就能覆盖其他 benchmark/真机。

## 输入、记忆与隔离

模型仍只收到原来的 24 帧 chronological contact sheet、当前 front RGB、公开
机器人状态和 API 文档。没有加入新摘要、额外示范帧或跨 episode 检索。
程序内部可以维护 Python 状态，与原代码条件一致。

执行仍在原 bubblewrap 隔离边界内，只接收 RGB-D、标定和测量到的机器人状态。
没有向程序返回 reward、任务标签、actor pose、segmentation 或 Oracle subgoal。
新增 `actions.jsonl/host_only_diagnostics` 仅用于开发者排错，sandbox 读不到，
也不进入模型 prompt 或数值 RPC 的 observations。

开发者查阅了 benchmark 实现和这些 host-only 诊断来定位错误。因此这里是
RAX-inspired 的工程开发流程，不是严格无特权、从零学习的 RAX 复现。

执行层核查：`BenchmarkEnvBuilder(action_space="ee_pose")` 使用官方
`EndeffectorDemonstrationWrapper`，只把显式 TCP 目标送到通用数值 IK，再执行一帧
关节控制；没有接入 `waypoint` 或 `OraclePlannerDemonstrationWrapper` 的任务动作。
reset 时官方示范的生成/加载机制仍保留。因此准确说法是“执行控制不调用语义
Oracle policy”，而不是声称整个 benchmark 或示范来源都不含 Oracle。

新 skill-library 条件还在该 episode 的数值 IK 返回值中选取距当前 7 个臂关节
最近的合法解，而不是直接执行列表首项。MPlib 的列表按成功求解/随机重启顺序
返回，并未按关节距离排序。原 ee-pose wrapper、关节限位/自碰撞检查、外层
FailAware 和内层任务判定均保留；不读 actor pose、不调用语义 planner。
这个 opt-in adapter 不修改 vendor 文件，也不修改 legacy 条件的解选择。

## 已查明的开发错误

1. Swing 的 robot-right/image-left 没有正确贯彻到原单次生成程序；改正后本地
   val 0–9 完成 10/10。新 prompt 明确 world y 和镜头左右。
2. BinFill 成功收纳后会移走方块，旧程序强制要求“放入后仍看见方块”，导致
   错误中止。释放与可见性检查已分开。
3. 固定夹爪 yaw 会让张开的手指碰到旋转容器边角；通过 RGB-D 顶面拟合朝向后，
   ButtonUnmask 和 ButtonUnmaskSwap 的本地 val 0–9 各完成 10/10。
4. 单靠图像连通域会把不同深度的同色方块合成一块。新 metric RGB-D 聚类有
   行为回归测试，并在 PickHighlight/val3 中分离了遮叠的绿色方块。
5. PickHighlight 的 cue 是桌面白色区域，不是方块变白；邻居的白色区域也会
   污染简单半径计数。开发组合程序按环形白色证据区分。
6. StopCube 的方块不总是绿色，也可能低饱和；预备姿态和短时按压必须分开。
   修正后的本地 val 0–9 为 10/10。
7. PatternLock 标记高于桌面。把像素投到 z=0 会产生厘米级偏移，而该任务的
   waypoint 判定很小。改用测量的 marker 几何和较紧到达容差。
8. MoveCube 的 salmon 工具会和红色方块粘成同一个颜色连通域；开发程序先筛选
   饱和红色和 tabletop 高度，再做几何分组。不是“看不见就忘记”；保留接触前
   的测量和每次可见的反馈。r10 失败和 r11 的 563 步成功都保留。
9. 放置函数不应在物体被转动后偷偷恢复抓取时的 yaw。新增故障回归，放置沿用
   当前测量姿态；原始抓取方向只作为抓取元数据保存。
10. 平行夹爪的规范 yaw 和相差 π 的姿态是等价抓取，但连续抓取时机械臂路径不同。
    ButtonUnmask/val39 在停放第一个罩后，第二个罩的规范角度导致长转腕和下降失稳。
    未指定 rpy 时选最近的 π 对称姿态；显式 rpy 不重映射，避免破坏杆端变换。
11. PickHighlight/val38 两方块相邻，完全张开的 80 mm 夹爪在下降时碰邻居。增加
    在深度中确实观察到近邻时才采用基于公开 extent 的预成形开口（窄边 +12 mm，
    最多 80 mm）；没有近邻证据保留完全张开，显式开口可覆盖。
    这不是碰撞规划器，部分几何不可靠时调用者仍需保留可靠旧测量或显式参数。

## 开发证据（不是最终验收）

- `runs/verified_skills_dev_20261018/`：所有本地探索与失败版本。
- `runs/verified_skills_rehearsal_20261018/`：各开发检查轮次，按 r1/r2…分开。
- 六个基础任务族 SwingXtimes、BinFill、ButtonUnmask、ButtonUnmaskSwap、
  PickXtimes、StopCube，已有本地 val 0–9 各 10/10 的检查轮次。
- 16 个环境的 val/4 标定数值一致性、移动、旋转、返回 hover 检查均通过。
- InsertPeg val/0、val/3 已实际插入成功。杆/端点/侧面由编码 agent 解读示范，
  不是 GPT-6 的 memory 成绩。
- PatternLock val/3 的开发参数还参考 host 诊断修正，明确归为 supplied-semantics
  的控制检查，不能冒充纯视觉记忆解码成绩。其通用示范解码示例仍有未通过场景。
- PickHighlight 的开发组合会对已观察的 highlighted 集合做有界重复，以覆盖官方
  有序完成记账；这不是证明模型记对了时间顺序。该解释器没有进入共享技能或
  GPT prompt，最终模型仍须自行读 cue、选择对象并组织任务程序。

早期标定探针使用不合适的 `1e-5 pixel` 数值门槛，float32 外参会产生约
`1e-4 pixel` 的往返误差；旧失败保留。后续检查冻结为 `1e-3 pixel`，并未放宽
机器人位姿到达容差或更改实测标定数据。

## 开发迭代记录（原始失败全部保留）

候选 v1（`7d0b8d5`）完成 **130/133，整体 FAIL**，发现三个真实未通过项：
BinFill/val11 在 1300 步限制处未及按停止按钮；ButtonUnmaskSwap/val11 的空罩身份
没有建档，且相邻罩的侧面在分割时合并；StopCube/val18 在按钮准备阶段已错过第二次
经过。原始记录位于 `runs/verified_skills_acceptance_20261018/`，不会覆盖。

自查还增加了夹爪释放失败、已有抓取时再次抓取、抬升失败后的状态保留等故障注入
测试。这些边界问题必须修复并通过新冻结版本复验；不能以先前任务成功掩盖。

修复后的开发复查 `r9_safety_and_v1_failures`：BinFill/val11 在 1327 步成功；
ButtonUnmaskSwap/val11 在 674 步成功；StopCube/val18 在 92 步成功。
这三个是已调试 seed 的回归检查，不是独立新种子的成功率。

后续轮次已补齐另外六个任务族的 supplied-semantics 控制动作（五个 Video 族和
MoveCube），以及 InsertPeg 的第三种配色/相反入口方向。任务语义明确由开发者
提供；只验证机械动作，不伪装成模型读视频或记忆能力通过。

候选 v2（`1093e86`）完成 **152/154，整体 FAIL**，发现 BinFill/val20 和 val23：图像连通域
分别把按钮/箱沿、两个红色方块合并。冻结版本保持不改，独立开发修复使用已有的
`metric_components`，两个失败 seed 已分别在 295、1092 步成功。原失败仍在
`runs/verified_skills_acceptance_v2_20261018/`，修复回归在
`runs/verified_skills_extra_20261018/bin_metric_regression/`。

产物另由 `scripts/audit_skill_acceptance.py` 独立核验：每个动作记录完整、控制
视频至少包含全部执行步且保持 20 fps、首尾可解码、输入图像与保存的原图一致、
所有 RPC 快照字段均在公开 allowlist、usage 明确为零、实际 job 集合与 manifest
完全对应、冻结 source hashes 无漂移。缺项不能被默认当作零费用或通过。

候选 v3（`1cb4ec2`）在 **16/159 个运动探针通过后主动停止**，没有进入任务组合
阶段，也没有完成验收。原因是在模型接口核查中发现旧 prompt 把预算写死为
1300 步/180 秒，可能让模型在实际 2000/240 的运行配置下提前退出。修正为实际
参数注入；skill-library 默认使用已验证的 2000/240，旧 bare-code 默认仍为
1300/180，显式参数优先。该差异必须在将来比较两条件时报告或统一预算。
停止记录在 systemd journal；progress 文件最后保留 running/16 只是被终止时的
快照，不能当作仍运行或已通过。最终使用全新 v4 root，保留原 root 不覆盖。

候选 v4（`b7f1eb4`）完成 **157/159，整体 FAIL**。唯一两项失败是
ButtonUnmask/val39、PickHighlight/val38 的实际抓取进近。159 项产物完整性均通过，
但这不代表控制通过，整体 gate 仍为 FAIL。

- ButtonUnmask/val39：候选最近 π 对称朝向修复连续复查 3/3，均 672 步成功。
- PickHighlight/val38：仅改朝向仍失败（624 步，下降误差约 3.2 cm）；
  仅预成形开口成功（484 步）；两项一起成功（607 步）。不是靠新记忆或隐藏
  状态绕过失败。各程序/录像保存在 `verified_skills_extra_20261018` 的独立目录。
- 两条通用抓取规则加入共享 pick，并把两个原失败 seed 纳入最终回归。
- r12 检查拦下副作用：对所有 proposal 都缩小开口，会让部分表面宽度低估的
  孤立罩子无法进近。因此最终自动预成形要求 RGB-D 中有额外近邻证据；没有
  证据或缺少深度时沿用完全张开，不因不可见而放弃原目标。r13 的正式共享实现
  在 ButtonUnmask/39、PickHighlight/38 分别 672、549 步成功。
- v5 冻结前：323 个软件测试、11 个子测试通过；Ruff F 与 whitespace 检查通过。

候选 v5（`ab309a4`）在 **103/104 已完成项通过时停止（总协议 161）**：
BinFill/val46 的夹指方向正对邻居，缩小开口仍不够。front/wrist 测量一致，
不是目标坐标失忆。保留 `termination.json` 与原失败视频，不把中断视为验收。

第六版将抓取补为真正的几何候选比较：从公开顶面拟合得到宽/长，仅在尺寸允许
时考虑两条夹取轴；比较完全张开/预成形开口下的保守夹指深度相交，再比较转腕
距离。显式 rpy/开口不改写。局部、闭合前的下降碰撞最多竖直退回并换另一条轴，
目标几何继续保留；大幅位姿失稳、闭合后的抬升失败不被重试掩盖。

r14 共享实现重点检查 6/6：BinFill/46（718 步）、ButtonUnmask/39（562）、
PickHighlight/38（461）、BinFill/23（1096）、InsertPeg/3（364）、Swing/4（394）。
327 个软件测试及 11 个子测试通过；包括邻居方向避让、只允许尺寸合适的轴、
局部碰撞退回重试、显式姿态保持、已有抓取状态保留等行为回归。

另外对 v6 做了**单列故障注入**（不计入 442 项正常回归）：在 BinFill/val46
刻意把有 15 个观测碰撞点的短轴排在零碰撞点的长轴前。实际下降卡住 3.34 cm
后，共享 pick 保留目标、竖直退回、换另一轴，随后抓取/收纳/停止成功，905 步。
正常排序同场景为 718 步。程序、分支诊断、完整录像保存在
`runs/verified_skills_extra_20261018/forced_physical_retry/diagnostic/BinFill/val046_rep0/`。
故障注入只改变这个开发 probe 的候选排序，不改冻结源码或正常回归的控制器。

v6 全量回归又定位 BinFill/val30 的**高位进近**失败（不是闭合后的抬升）：
两个轴均无观测碰撞时，单按少转腕选择了长轴，数值 IK 跟踪姿态振荡。只在该
开发场景先用另一条短轴，770 步完成。拟修正为相同碰撞分数时保留默认短边轴，
而不是用 TCP yaw 变化代替关节空间可行性。

高位自动恢复原型被**否决**：该次失稳已把目标从约 (-0.095,0.226) 推至
(-0.161,0.214)，位移约 6.7 cm；随后沿用旧坐标会空抓，并被夹爪宽度检查拒绝。
保留 `safe_hover_recovery` 的失败记录。不会放宽到达/任务阈值，也不在姿态失稳后
盲目重试；静态目标被遮挡时保留旧几何，与物体已实际移动是不同情形。

第六版（`983db1c`）完整工程回归最终为 **441/442，整体 FAIL**；全部 442 项
产物核验通过、无源码漂移，但控制失败不能被产物完整性掩盖。唯一失败是上面的
BinFill/30。第七版在同等碰撞计分时保留默认短边夹取轴，π 对称方向仍按当前
姿态选取；高位进近失稳只记录 stage=approach 并停止，不做不安全自动恢复。

r15 的正式共享实现复查：BinFill/30（769 步）、BinFill/46（718）、
ButtonUnmask/39（672）、PickHighlight/38（461）均成功。331 项测试和 11 项子测试
通过。视频核验进一步要求文件实际帧数等于 writer 报告帧数，防止 demo 帧数
掩盖部分控制帧被截断。

## 第七版失败与第八版数值控制修复

第七版在发现 PickXtimes/val3 进近失败后停止，最后已完成记录为 110/111 通过，
整体未通过。原产物、termination.json 和失败视频保留。不能继续通过改变夹取
轴排序来掩盖底层不连续：独立记录原始 IK 返回值，复现了 849 步处的同样失败。

原轨迹第 498 帧，首解与当前臂关节的欧氏距离为 6.323 rad，最近合法解为
1.156 rad；第 751 帧首解距离为 6.281 rad，而同次求解中另有 0.131 rad 的解。
数值列表不是按距离排序，却被旧 ee-pose adapter 直接取首项。新版本仅为
skill-library 开启按当前实测关节距离排序的 episode-local adapter。
它不是完整的连续轨迹规划器，不保证任意目标都有局部连续 IK 解。

共享实现定点复查 r16：PickXtimes/3（1012 步）、BinFill/30（769）、
BinFill/46（718）、ButtonUnmask/39（583）均成功。338 项测试和 11 项子测试通过。
这些复查尚不是完整验收；须在新冻结版本上从头运行以下完整协议。

## 第八版失败与第九版进近前运动学检查

第八版（`bd56428`）在发现 PickXtimes/val8 后停止，已完成 121/122 通过，
整体 FAIL。最近 IK 解排序不能解决所有连续到达问题。该次失败前，机械臂第七
关节已在约 2.646 rad；最近的 TCP 夹爪朝向是 yaw=-π，却不代表最近、连续的
关节路径。原始 703 步失败和未执行动作的预检诊断都保留。

在完全相同的实测关节状态下，通用 robot-only screw 检查对 yaw=-π 返回路径
失败，对等价的 yaw=0 返回可行路径（估计 3.506 秒）。该检查不使用物体位姿、
任务标签或示范答案，也没有执行动作。第九版新增 `robot.check_pose(xyz,rpy)`
这一纯数值 RPC：用机器人 URDF、当前关节、限位和自碰撞检查调用者给定的位姿，
只返回局部路径是否可行及估计时长。它不是语义 Oracle policy，不选择对象。

`pick` 对自动夹爪朝向先检查当前候选及 π 对称候选，再执行进近；所有候选都
未通过时，任何物理动作之前报错。下降局部换轴后会从新的实际关节状态重新
检查。显式 rpy 不擅自翻转，以保留调用者提供的杆端/插入变换。
这仍不是完整场景碰撞规划，也不声称局部检查失败就证明全局不可达。

数值检查结果的两个标量通过独立 `pose_check` observation 字段记录，既不含
任务信息，也不改变示范/初始图像输入。动作执行仍使用既有数值 IK 接口和最近
合法解排序；预检轨迹的估计 duration 不是实际执行时长或模型计算成本。

最终重查 r18 的八项均成功：PickXtimes/8（796 步）、PickXtimes/3（927）、
ButtonUnmask/39（583）、BinFill/30（769）、BinFill/46（718）、
PickHighlight/38（461）、InsertPeg/3（364）、SwingXtimes/4（394）。
这些定点复查本身不作为放行依据；其后冻结版本的完整结果见开头验收表。

## 第九版完整工程回归协议

冻结后覆盖现有全部 50 个 val episode，而不是反复挑一个新的 10-seed 小集。
这些 validation 场景已用于开发，因此这是工程回归验收，不是独立模型记忆成绩：

1. 16 个任务各做 val0–2 的公开几何/移动/旋转探针：48 项。
2. 7 个组合程序各做完整 val0–49（含 PickHighlight）：350 项。
3. 明确 supplied-semantics 的 12 个控制案例各重复 3 次：36 项，覆盖 InsertPeg、
   PatternLock、RouteStick、五个 Video 族和 MoveCube。重复不是新 seed。
4. 十一个已知失败 seed 的单列回归：BinFill 11/20/23/30/46、ButtonUnmaskSwap 11、
   StopCube 18、ButtonUnmask 39、PickHighlight 38、PickXtimes 3/8，共 11 项，
   不计为独立新 seed。

总计 445 项，由 `scripts/run_skill_acceptance.py` 执行，两个 GPU 各一个队列。
先重查已知失败，再探针，任务族按 episode 交错，避免问题等到长批次末尾才暴露。
该协议在 16 个环境中均包含实际任务动作，不把空中移动探针当作抓取/接触通过。
每项控制预算 2000 步、240 秒；不是改变 benchmark 的成功标准。
完整结果、source hashes、逐项 PASS/FAIL、视频、原始日志和错误写到独立 root。
源文件漂移会停止运行；失败不自动重试。协议缺项、缺少必要 artifacts 或出现
任何模型调用/费用，都不能得到整体 PASS。

验收分别统计物理探针、任务完成、开发者提供语义的控制检查。445/445 也只说明
该冻结版本通过了这个明确集合，不是 16 个任务的评测模型 100% 成功率，更不是
“所有技能永远不会出问题”。最终正式评测必须等用户审阅后放行。

## 可复现环境

- RoboMME：`76ada2e066c93c9e59c9b0186d72b0108db0ac4d`，验收时仓库干净。
- 执行解释器：`/home/feiyang/repos/memprobe/external/robomme/.venv/bin/python`。
- SAPIEN 3.0.2；ManiSkill 3.0.0b21；MPLib 0.1.1；NumPy 1.26.4；
  OpenCV 4.11.0.86；bubblewrap 0.9.0。
- 仓库代码使用相对 ROOT 和当前 Python，不把上述 workstation 解释器路径写死
  到可移植的 harness；它只是本次运行环境记录。

## 审阅范围与后续评测约束

本次由同一个编码 agent 直接审阅，没有另外调用 reviewer 模型或 subagent。
检查了实际执行路径、正向 observation allowlist、sandbox 文件/网络边界、
进近/接触/释放的失败处理，以及 legacy 条件的默认文档和参数兼容性。
这不是独立第三方 code review，也不是对恶意控制程序的完整安全认证。

- 明确未验证：GPT-6 生成程序的质量、24 帧示范的理解/记忆准确率、未见 seed
  的泛化、任意 6D 抓取/复杂遮挡、真机，以及 cluster 上的运行兼容性。
- 9 个非完整 50-seed 组合的任务族仅完成提供语义的实际控制检查；不能据此
  称这些任务也已有 50/50 或模型记忆成功率。
- legacy 仍默认 1300 步/180 秒，新 skill-library 条件是 2000 步/240 秒。
  旧 68/160 与新条件不能直接作为仅更换 skills 的预算匹配消融比较。
- 本次 validation 场景已参与开发。新正式评测必须冻结代码、使用未在本轮调试
  的 test split，并保留一次性生成/执行和完整成本；须由用户另行明确放行。
- 旧分支、main、RMBench 源码和外部 RoboMME 源码未被此次修复覆盖；RMBench
  未进行新的运行时评测。保持文件未改动不等于重新验证其所有环境。
