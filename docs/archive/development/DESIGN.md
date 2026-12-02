# agentic-robo-mem — 设计文档 (v1)

v0（离线 QA + 闭环两赛道）已作废，原因见 §1。

## 0. 这个仓库是什么 / 不是什么

**是**：把"机器人记忆方法"接到已有 benchmark 和真机上的 harness。
只提供：接口抽象、执行循环、缓存、trace、评测聚合。

**不是**：benchmark 本体、policy 实现、记忆方法本身。

| 上游 | 定位 |
|---|---|
| `robomme_policy_learning` / `robomme_benchmark` | 主 benchmark（RoboMME，闭环 sim） |
| `RoboMemArena` | 备选闭环 benchmark |
| `robot-controller` | 真机控制器 + MCP 工具层 |
| RMBench / ReMemBench | 待评估，见 §7 |

数据位置由 `$ROBOMME_PREPROCESSED_ROOT` 指定；cluster 上原数据目录仍可作为
部署侧配置，本仓库不再把机器路径当作接口的一部分。
（476,857 步 / 1600 episodes，已解压）

## 1. 立论（v1，替换 v0）

### 1.1 背景

原方向是在端到端 VLA 里做 latent recurrent memory，**没跑通**，转向 training-free
的显式记忆。v0 的计划是"记忆改善 subgoal 选择 → 提高任务成功率"。

### 1.2 v0 被外部结果否定

Astra on RoboMME（GPT-6 出 subtask → 微调 π₀.₅ 执行 → 微调 Qwen3-VL-4B 监测完成）：

```
                 Astra    Oracle    gap
Counting         69.50    83.86    +14.36
Reference        92.00    95.17     +3.17
Imitation        61.00    63.98     +2.98
Permanence       94.00    93.31     -0.69   已饱和
────────────────────────────────────────
Overall          79.13    84.08     +4.95
```

它的记忆只是"历史日志 + 子任务进度"，没有巩固、修订或结构，却已经到 79.13%。
在 subgoal 选择这个接口上，任何记忆方法的总分涨幅上限是约 5 个点。**这个论证
方式已经没有空间了。**

### 1.3 但 84.08 是规划器的天花板，不是任务的天花板

`OraclePlannerDemonstrationWrapper` 的实现说明 oracle =
**给对目标像素 + 螺旋运动，失败退 RRT 重试**（`_wrap_planner_with_screw_then_rrt_retry`，
`_apply_position_target(..., target_pixel)`）。

所以存在两层叠加的天花板，而**两层都没用到模型的空间与几何推理**：

```
Astra 输出空间 = {下一个 subtask}      → 上界 = oracle subtask = 84.08
oracle subtask + 经典规划器            → 上界 = 规划器能力
```

被记到"执行器失败"名下的 15.9%，归因只在"模型只负责选任务"的前提下成立。

### 1.4 失败确实集中在路径问题上

| 任务 | 成功 | 硬失败 | timeout | 性质 |
|---|---|---|---|---|
| InsertPeg | 18% | 5 | **36** | timeout 是规划找不到路径的典型症状 |
| StopCube | 18% | **41** | 0 | 何时停——没有 subtask 可选 |
| RouteStick | 58% | **21** | 0 | 几何绕行 |

最差的三个任务全是空间/时机判断，task selector 结构上无话可说。

### 1.5 切入点

**让强模型参与路径决策**，而不只是选下一个任务。

RoboMME 的 `EndeffectorDemonstrationWrapper` 接收 `ee_pose/ee_quat` 动作、
`action_repr="rpy"`，经 IK 转关节——正是 `core/action.py` 的输出格式。
benchmark 侧不需要改动。

### 1.6 记忆为什么在这里非要不可

**RRT 重试是无记忆的随机重启**：第 37 次尝试不知道前 36 次怎么撞的。

"上次从这个角度进刀卡住了，换 10°"是一个纯记忆判断，规划器原理上做不到。
这比"记住已经放了几个方块"强：后者是 bookkeeping，前者是规划器**缺失的能力**。

## 2. 分层

```
Env ──► Perception ──► Memory (★方法在这) ──► Planner ──► Executor ──► Eval
```

只有 Memory 层随方法变化。

## 3. 核心接口

```python
class MemoryStore(ABC):
    def write(self, obs) -> None       # 每控制步，必须廉价，不许调 LLM
    def read(self, query=None)         # inline 快路径，查表级别
    def flush(self, budget=None)       # 后台 sleep-time compute，agentic 推理在这
    def update(key, value) / invalidate(key)
    def tools(self) -> list[Tool]
    def snapshot(path)                 # 必须人可读
```

动作空间见 `core/action.py`：绝对 / 相对位姿可配置，wire format 用
RPY 度数（四元数对 LLM 基本不可生成），内部转 xyzw，每条指令 clamp。

## 4. 硬约束

### 4.1 异步预算
机器人不等 LLM。真机控制循环 10 Hz，GPT-6 调用秒级。
→ `read()` 不许多轮推理；昂贵推理进 `flush()`；必须上报 staleness。

Astra 的做法值得抄：不是固定间隔重规划，而是用小模型做完成度监测、
**事件触发**，每 episode 只调 3.63 次。固定间隔（我们原来的 `plan_every`）更差。

### 4.2 巩固不得破坏计数与顺序
摘要式巩固会把重复动作压成一次提及，counting 类任务直接废。
证据：Astra 的 Counting 缺口 14 个点，占全部剩余规划空间的四分之三。
→ 记忆 schema 要区分「可合并的状态」与「不可去重的事件」。

### 4.3 记忆必须支持修订
物体会移动、状态会变。append-only 在长 horizon 上必然自相矛盾。

## 5. 实验阶梯

**第一步：把天花板量出来。** 跑 oracle-subtask + 现有规划器，给每次失败打标：

| 原因 | 含义 |
|---|---|
| `planner_timeout` / `planner_infeasible` | ← 我们的空间 |
| `execution_error` | π₀.₅ 的，动不了 |
| `wrong_goal` | oracle 下不该出现 |

如果 InsertPeg 那 36 次 timeout 确实是规划失败，"84.08 是 RRT 天花板"
就从推断变成实测。**这个数没人报过，而且它先于任何方法决定项目有没有做头。**

第二步：GPT-6 在 EE 空间出 via-point，与规划器对照。
第三步：加记忆——失败尝试的几何与次数——对照无记忆的重试。

## 6. 工程约定

- 所有 LLM / VLM / embedding 调用走 content-addressed `DiskCache`。
- trace 一等公民：每步 JSONL，含 staleness / latency / cost。
- 每次 run 一个目录：config 快照 + trace + 结果 + memory snapshot。
- 显式 budget：max_steps / tokens / cost / latency，超限截断并记录。
- Python 3.11 + uv，YAML 配置（不上 hydra）。缓存和数据放 netscratch。

## 7. 待定

- RMBench（arXiv:2603.01229）/ ReMemBench 是否补上 RoboMME 缺的场景
  （跨 episode、终身记忆）。数据根目录通过部署侧环境变量配置。
- GPT-6 的 endpoint / key。
- 真机：`LiveBackend.enqueue_waypoint` 要接到控制循环的 waypoint 队列。
