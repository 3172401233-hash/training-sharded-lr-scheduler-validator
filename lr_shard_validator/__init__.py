"""lr_shard_validator — 分片训练学习率调度一致性校验器.

解决三类问题：

1. worker 重启后把 local step 当作 global step，导致 warmup 重跑、LR 回退；
2. 参数组带不同缩放系数，叠加 step 不一致后多个 rank 算出不同 LR；
3. 梯度累积、world size 变化与事件重放造成的 global step 记账偏差。

主入口：

* :func:`evaluate_step` —— 输入 rank/step/warmup/scheduler/参数组/checkpoint/
  重启事件，输出统一 LR、错误 LR、版本漂移与恢复动作；
* :func:`evaluate_ranks` —— 多 rank 汇总与跨 rank 分歧检测；
* :class:`LrCoordinator` —— 有状态事件溯源协调器。

仅使用 Python 标准库，兼容 Python 3.8.2。
"""

from .checkpoint import SCHEMA_VERSION, Checkpoint
from .engine import (
    LR_ABS_TOL,
    LR_REL_TOL,
    LrCoordinator,
    ReplayResult,
    evaluate_ranks,
    evaluate_step,
    execute_recovery,
    replay_events,
)
from .events import (
    MicroBatchEvent,
    OptimizerStepEvent,
    ParamGroupChangeEvent,
    RestartEvent,
    WorldSizeChangeEvent,
    event_from_dict,
    parse_events,
)
from .groups import (
    GroupDiff,
    ParamGroupSpec,
    compute_group_lr,
    diff_groups,
    groups_fingerprint,
    normalize_groups,
)
from .model import (
    ActionCode,
    DriftCode,
    GroupLrView,
    LrReport,
    MultiRankReport,
    RankInput,
    RecoveryAction,
    RecoveryOutcome,
    WrongLr,
)
from .schedules import (
    SCHEDULER_KINDS,
    SchedulerSpec,
    normalize_scheduler,
    schedule_curve,
    schedule_factor,
    schedule_lr,
    warmup_factor,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "SCHEDULER_KINDS",
    "Checkpoint",
    "SchedulerSpec",
    "ParamGroupSpec",
    "GroupDiff",
    "LrCoordinator",
    "LrReport",
    "MultiRankReport",
    "RankInput",
    "WrongLr",
    "DriftCode",
    "ActionCode",
    "GroupLrView",
    "RecoveryAction",
    "RecoveryOutcome",
    "MicroBatchEvent",
    "OptimizerStepEvent",
    "RestartEvent",
    "WorldSizeChangeEvent",
    "ParamGroupChangeEvent",
    "ReplayResult",
    "LR_REL_TOL",
    "LR_ABS_TOL",
    "evaluate_step",
    "evaluate_ranks",
    "execute_recovery",
    "replay_events",
    "normalize_scheduler",
    "normalize_groups",
    "groups_fingerprint",
    "diff_groups",
    "compute_group_lr",
    "schedule_factor",
    "schedule_lr",
    "schedule_curve",
    "warmup_factor",
    "parse_events",
    "event_from_dict",
]
