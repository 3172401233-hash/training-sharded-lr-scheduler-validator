# training-sharded-lr-scheduler-validator

分片训练学习率调度一致性校验器（Python 3.8.2，仅标准库）。

它针对三类在分片/多 rank 训练中真实出现的学习率故障，输入
`rank / step / warmup / scheduler / 参数组 / checkpoint / 重启事件`，
重建**权威 global step**，计算每一步所有参数组的**统一学习率**，并输出：

- **错误 LR**：每个参数组“rank 实际算出的 LR”与“统一 LR × 组缩放”的逐条对比；
- **版本漂移**：step/warmup、参数组指纹、调度器版本、config 版本、world size、
  梯度累积、checkpoint id、重放序号缺口等漂移；
- **恢复动作**：按优先级排序的 `REPLAY_EVENTS / REBASE_GLOBAL_STEP /
  RESYNC_PARAM_GROUPS / RECONCILE_WORLD_SIZE / BROADCAST_UNIFIED_LR` 等处方，
  可由 `LrCoordinator.execute_recovery` 落地执行安全动作。

## 故障模型

1. **重启把 local step 当 global step**：worker 重启后本地计数器归零（或来自
   本地旧 checkpoint），调度器据此重跑 warmup，LR 从训练中途的衰减值掉回预热值。
2. **参数组缩放系数 × rank 状态不一致**：backbone/head 等组本来就有不同
   `lr_scale`（这是合法的组间差异）；但重启 step 错误或参数组配置变更后
   部分 rank 未同步，会让**同一组在不同 rank 上得到不同 LR**。
3. **梯度累积 / world size 变化 / 重放**：LR 只应在优化器步（每 `grad_accum_steps`
   个 micro-batch）推进；world size 变化不能重置 global step；重启后需要从
   checkpoint 重放事件日志才能还原权威进度，重复事件必须幂等去重。

## 快速开始

```bash
# 运行全部 unittest（裸命令会自动发现 tests/ 包）
python -m unittest

# 或显式 discover
python -m unittest discover -s tests -v

# 内置重启场景的人类可读报告 / JSON 报告
python -m lr_shard_validator demo
python -m lr_shard_validator demo --json

# 校验 JSON 场景（examples/scenario_restart.json 故意包含重启故障，
# 发现问题时退出码为 2，可直接作为 CI 门禁）
python -m lr_shard_validator validate examples/scenario_restart.json
```

无需安装第三方依赖，也不需要 `pip install`；在仓库根目录运行即可导入
`lr_shard_validator` 包。代码刻意使用 Python 3.8 兼容语法（`typing.List/Dict`、
dataclass、无 3.9+ 内置泛型下标/`match`/`removeprefix`），已在
CPython **3.8.2** 与系统 Python 3.14 上分别跑通全部测试。

## 核心语义（已被测试固定）

- `step` 是 **0-based 优化器步索引**：`step=0` 是第一次优化器更新；
  checkpoint 的 `global_step` 表示“已完成的优化器更新数”，正好是下一次更新
  使用的调度索引。
- Warmup 因子：`min(1, (step + 1) / warmup_steps)`。因此第一步 LR 为
  `base_lr / warmup_steps`，在 `step == warmup_steps - 1` 达到 `base_lr`。
- 衰减曲线支持 `constant`（加 warmup 即 warmup-constant）、`linear_decay`、
  `cosine`、`poly`，后接 `min_lr_ratio` 下限；衰减区间为
  `[warmup_steps, total_steps)`。
- 每个参数组的 LR：`lr = (group.base_lr or scheduler.base_lr) * factor(step)
  * group.lr_scale`。组间缩放差异被保留；只有 rank 与权威配置/进度不一致
  才记为错误。
- 梯度累积：checkpoint 记录 `micro_in_accum`（当前累积窗口余数）；每收到一个
  `MicroBatchEvent` 余数 +1，达到 `grad_accum_steps` 时 `global_step + 1`
  并清零。LR 只随优化器步变化，不随 micro-batch 变化。
- 重放：事件按 `seq` 排序；相同 `seq` 只生效一次并记入 `duplicate_seqs`；
  与 checkpoint `last_event_seq` 或相邻事件之间的序号缺口产生
  `REPLAY_SEQ_GAP` 高严重度冲突。`WorldSizeChangeEvent` 更新拓扑但不动
  `global_step`；`ParamGroupChangeEvent` 替换权威组配置与 `config_version`。

## 库用法

### 单 rank 校验（对应任务输入契约）

```python
from lr_shard_validator import (
    Checkpoint, SchedulerSpec, ParamGroupSpec, RestartEvent, evaluate_step,
)

spec = SchedulerSpec(
    kind="linear_decay", base_lr=1e-3, warmup_steps=100,
    total_steps=1000, version="sched-linear-v1",
)
groups = [ParamGroupSpec("backbone", 0.1), ParamGroupSpec("head", 1.0)]
ckpt = Checkpoint(
    checkpoint_id="ckpt-500", global_step=500, world_size=4,
    grad_accum_steps=1, warmup_steps=100,
    scheduler=spec, param_groups=groups, config_version="cfg-v3",
)

report = evaluate_step(
    rank=0, step=0, warmup=100, scheduler=spec,
    param_groups=groups, checkpoint=ckpt,
    restart_events=[RestartEvent(
        seq=1, rank=0, local_step=0, checkpoint_id="ckpt-500")],
)

print(report.healthy)                 # False
print(report.resolved_global_step)   # 500（重放/ checkpoint 权威值）
print(report.unified_lr)             # 1e-3 * 5/9 ≈ 5.5556e-4
print([(w.group, w.reason) for w in report.wrong_lrs])
# [("backbone", "LOCAL_STEP_USED_AS_GLOBAL"),
#  ("head", "LOCAL_STEP_USED_AS_GLOBAL")]
print([d.code for d in report.drifts])
# ["LOCAL_STEP_USED_AS_GLOBAL", "WARMUP_RESTARTED"]
print([a.code for a in report.actions])
# ["REPLAY_EVENTS", "REBASE_GLOBAL_STEP", "RECOMPUTE_LR"]
print(report.to_dict())              # 全部 JSON 可序列化
```

本场景的数值对照（`warmup=100, total=1000`，线性衰减）：

| 组 | 统一 LR @ global 500（正确） | rank 误用 local 0（错误） |
| --- | --- | --- |
| `head`（scale 1.0） | `1e-3 × (1 - 400/900) = 5.5556e-4` | `1e-3 × 1/100 = 1e-5` |
| `backbone`（scale 0.1） | `5.5556e-5` | `1e-6` |

### 恢复闭环

```python
from lr_shard_validator import LrCoordinator

coord = LrCoordinator(checkpoint=ckpt, scheduler=spec, warmup=100)
coord.record_restart(rank=0, local_step=0)          # 追加重启事件
broken = coord.evaluate(0, step=0, param_groups=groups)
outcome = coord.execute_recovery(broken)             # 应用安全动作并记录日志

canonical_groups = coord.replay().param_groups       # 重放后的权威组配置
fixed = coord.evaluate(0, step=broken.resolved_global_step,
                        param_groups=canonical_groups)
assert fixed.healthy                                # 重新评估通过
```

`execute_recovery` 对 `auto=False` 的动作（如序号缺口/ checkpoint id 不匹配时的
`RELOAD_CHECKPOINT`）返回 `blocked` 且状态为 `requires_manual`，不会假装恢复成功。

### 多 rank 分歧与参数组变更

```python
from lr_shard_validator import RankInput, evaluate_ranks

multi = evaluate_ranks(
    [
        RankInput(rank=0, step=0,   param_groups=groups),                    # 重启
        RankInput(rank=1, step=400, param_groups=stale_groups),               # 旧缩放
        RankInput(rank=2, step=400, param_groups=groups),
        RankInput(rank=3, step=400, param_groups=groups),
    ],
    checkpoint=ckpt_400, events=[restart_event],
    scheduler=cosine_spec, warmup=80,
)
multi.unified_lr_by_rank   # 所有 rank 的统一 LR 完全相同
multi.divergent_ranks      # [0, 1]
multi.group_divergence     # 每组 min/max/spread_rel 与逐 rank 值
[a.code for a in multi.actions]  # 含 BROADCAST_UNIFIED_LR
```

参数组变更通过 `ParamGroupChangeEvent(seq=..., param_groups=new_groups,
config_version="cfg-v2")` 进入重放；仍使用旧组的 rank 会得到
`PARAM_GROUP_FINGERPRINT_DRIFT` + 逐差异漂移与 `RESYNC_PARAM_GROUPS` 动作，
用新组重新评估后 `healthy=True`（见 `tests/test_param_group_changes.py`）。

### 梯度累积与 world size

```python
from lr_shard_validator import MicroBatchEvent, WorldSizeChangeEvent, replay_events

result = replay_events(ckpt(global_step=10, grad_accum_steps=4),
                        [MicroBatchEvent(seq=i) for i in range(1, 5)])
result.global_step            # 11：4 个 micro-batch = 1 个优化步

replay_events(ckpt(world_size=8),
              [WorldSizeChangeEvent(seq=1, new_world_size=4, old_world_size=8)])
# world_size=4 且 global_step 不变，LR 曲线连续
```

## 输入与输出契约

`evaluate_step` 位置参数顺序与任务描述一致：
`rank, step, warmup, scheduler, param_groups, checkpoint, restart_events`，
其余为关键字参数（`events`、`world_size`、`grad_accum_steps`、容差）。
所有结构化输入既可以是 dataclass 对象，也可以是 JSON 友好的 dict；
事件 dict 通过 `kind` 字段分派解析。

`LrReport.to_dict()` 输出结构：

- `unified_lr / unified_factor / resolved_global_step / buggy_step`：权威曲线值；
- `expected_group_lrs`：权威组配置在 `resolved_global_step` 的 LR；
- `observed_group_lrs`：rank 传入组配置在 `buggy_step` 实际算出的 LR；
- `group_views`：逐组 `expected/actual/scale/matched/diff_kind`；
- `wrong_lrs`：`WrongLr(rank, group, expected_lr, actual_lr, abs_error,
  rel_error, reason, step_used, global_step)`，缺失/多余组的 LR 为 `null`；
- `drifts`：`DriftIssue(code, severity, message, component, expected, actual,
  rank, details)`；
- `actions`：`RecoveryAction(code, priority, description, params, auto,
  target_rank)`，按优先级升序；
- `replay_summary`：重放计数、序号、重启 rank 等。

### 漂移代码

| 代码 | 含义 | 严重度 |
| --- | --- | --- |
| `LOCAL_STEP_USED_AS_GLOBAL` | 重启后把 local step 当 global step | high |
| `WARMUP_RESTARTED` | 权威进度已过 warmup，错误 step 仍在 warmup | high |
| `STEP_REGRESSION_AFTER_RESTART` | 重启后调度进度倒退 | high |
| `STEP_MISMATCH` | 非重启场景传入 step 与权威 step 不一致 | medium |
| `PARAM_GROUP_FINGERPRINT_DRIFT` | 参数组指纹与权威配置不一致 | high |
| `PARAM_GROUP_SCALE_DRIFT` / `PARAM_GROUP_BASE_LR_DRIFT` | 组缩放/基准 LR 漂移 | high/medium |
| `PARAM_GROUP_MISSING` / `PARAM_GROUP_EXTRA` | rank 缺组 / 多组 | high |
| `SCHEDULER_VERSION_DRIFT` / `SCHEDULER_CONFIG_DRIFT` | 调度器版本/数值参数漂移 | medium |
| `WORLD_SIZE_MISMATCH` / `WORLD_SIZE_STALE` | world size 不一致/变更后未同步 | high |
| `GRAD_ACCUM_MISMATCH` | 梯度累积步数不一致 | medium |
| `CHECKPOINT_ID_MISMATCH` | 重启加载了非权威 checkpoint | high |
| `CONFIG_VERSION_DRIFT` | 重启恢复的 config 版本过期 | medium |
| `REPLAY_SEQ_GAP` / `REPLAY_DUPLICATE_EVENT` | 重放序号缺口/重复事件 | high/low |
| `RANK_LR_DIVERGENCE` | 多 rank 组 LR 出现实质分歧 | high |

### 恢复动作

| 代码 | 优先级 | 自动 | 要点 |
| --- | --- | --- | --- |
| `RELOAD_CHECKPOINT` | 1 | 否（需确认） | checkpoint id 不匹配/序号缺口时重新加载权威 checkpoint |
| `REPLAY_EVENTS` | 2 | 是 | 从 checkpoint 重放事件日志，补 micro-batch、推进优化步 |
| `RECONCILE_WORLD_SIZE` | 2 | 是 | 对齐 world size，不重置 global step |
| `REBASE_GLOBAL_STEP` | 3 | 是 | 把调度 step 从 local 值改为权威 global step |
| `RESYNC_PARAM_GROUPS` | 3 | 是 | 下发权威组配置、指纹与 config 版本 |
| `SYNC_SCHEDULER_VERSION` | 3 | 是 | 同步调度器参数/版本 |
| `SYNC_GRAD_ACCUM` | 3 | 是 | 对齐梯度累积步数 |
| `RECOMPUTE_LR` | 4 | 是 | 按权威 step 重算统一 LR 与各组 LR |
| `BROADCAST_UNIFIED_LR` | 5 | 是 | 多 rank 广播统一 LR 与分歧 rank 列表 |
| `MANUAL_REVIEW` / `ABORT_TRAINING` | 99/0 | 否 | 无法自动恢复时人工介入/中止 |

## 项目结构

```
lr_shard_validator/
  __init__.py        # 公共 API 导出
  __main__.py        # python -m lr_shard_validator
  cli.py              # demo / validate 子命令
  schedules.py        # SchedulerSpec 与 warmup/linear/cosine/poly 曲线
  groups.py          # ParamGroupSpec、指纹、组 LR、diff
  checkpoint.py       # Checkpoint 序列化/JSON 文件读写/累积余数归一
  events.py           # 重启/micro/优化步/world size/参数组变更事件
  model.py            # LrReport/WrongLr/DriftIssue/RecoveryAction 等
  engine.py           # replay_events、evaluate_step、evaluate_ranks、LrCoordinator
examples/
  scenario_restart.json  # 可被 CLI validate 的重启场景
tests/
  test_schedules.py          # 曲线数值、warmup 约定、校验
  test_param_groups.py       # 缩放、指纹、diff
  test_checkpoint_events.py  # checkpoint 往返、累积、重放、事件解析
  test_restart_recovery.py   # 重启检测、错误 LR、恢复闭环、dict 输入契约
  test_param_group_changes.py# 参数组变更/同步/恢复（任务要求覆盖）
  test_world_size_multi_rank.py # world size 变化、多 rank 分歧
  test_cli.py                # CLI 与子进程模块调用
```

## 测试结果

```bash
$ python -m unittest
.............................................................................
----------------------------------------------------------------------
Ran 77 tests in 0.10s
OK

$ /home/ziyou/tools/python3.8 -m unittest   # CPython 3.8.2
.............................................................................
----------------------------------------------------------------------
Ran 77 tests in 0.07s
OK
```

测试全部使用内存对象与 `tempfile`，不访问仓库外路径、不依赖网络或第三方包。

## 设计取舍与边界

- 本项目是**离线校验/规划库**：不挂钩 PyTorch 优化器、不真正修改训练进程；
  它给出权威 LR、错误证据和可执行恢复处方，`LrCoordinator` 仅在自身状态内
  落地安全动作（同步指纹、world size、恢复日志）。
- “统一学习率”指同一条权威 schedule 曲线；参数组各自的 `lr_scale/base_lr`
  是有意的差异化，校验器只消除 **rank 之间**的非预期分歧。
- 重放假设事件 `seq` 单调且日志完整；检测到缺口时选择高严重度告警并要求
  重新加载 checkpoint，而不是猜测缺失进度。
- 未实现分布式通信（NCCL/gloo）与真实 checkpoint 格式解析；接入真实训练时，
  把各 rank 的本地计数器、checkpoint 元数据和事件日志适配为本模块的输入即可。
