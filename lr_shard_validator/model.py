"""Output data model: wrong LRs, version drift issues and recovery actions."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class DriftCode:
    LOCAL_STEP_AS_GLOBAL = "LOCAL_STEP_USED_AS_GLOBAL"
    STEP_MISMATCH = "STEP_MISMATCH"
    STEP_REGRESSION_AFTER_RESTART = "STEP_REGRESSION_AFTER_RESTART"
    WARMUP_RESTARTED = "WARMUP_RESTARTED"
    GROUP_FINGERPRINT_DRIFT = "PARAM_GROUP_FINGERPRINT_DRIFT"
    GROUP_SCALE_DRIFT = "PARAM_GROUP_SCALE_DRIFT"
    GROUP_BASE_LR_DRIFT = "PARAM_GROUP_BASE_LR_DRIFT"
    GROUP_MISSING = "PARAM_GROUP_MISSING"
    GROUP_EXTRA = "PARAM_GROUP_EXTRA"
    SCHEDULER_VERSION_DRIFT = "SCHEDULER_VERSION_DRIFT"
    SCHEDULER_CONFIG_DRIFT = "SCHEDULER_CONFIG_DRIFT"
    WORLD_SIZE_MISMATCH = "WORLD_SIZE_MISMATCH"
    WORLD_SIZE_STALE = "WORLD_SIZE_STALE"
    GRAD_ACCUM_MISMATCH = "GRAD_ACCUM_MISMATCH"
    CHECKPOINT_ID_MISMATCH = "CHECKPOINT_ID_MISMATCH"
    CONFIG_VERSION_DRIFT = "CONFIG_VERSION_DRIFT"
    REPLAY_SEQ_GAP = "REPLAY_SEQ_GAP"
    REPLAY_DUPLICATE_EVENT = "REPLAY_DUPLICATE_EVENT"
    RANK_LR_DIVERGENCE = "RANK_LR_DIVERGENCE"
    LR_NUMERICAL_MISMATCH = "LR_NUMERICAL_MISMATCH"


class ActionCode:
    RELOAD_CHECKPOINT = "RELOAD_CHECKPOINT"
    REPLAY_EVENTS = "REPLAY_EVENTS"
    REBASE_GLOBAL_STEP = "REBASE_GLOBAL_STEP"
    RECOMPUTE_LR = "RECOMPUTE_LR"
    RESYNC_PARAM_GROUPS = "RESYNC_PARAM_GROUPS"
    SYNC_SCHEDULER_VERSION = "SYNC_SCHEDULER_VERSION"
    RECONCILE_WORLD_SIZE = "RECONCILE_WORLD_SIZE"
    SYNC_GRAD_ACCUM = "SYNC_GRAD_ACCUM"
    BROADCAST_UNIFIED_LR = "BROADCAST_UNIFIED_LR"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    ABORT_TRAINING = "ABORT_TRAINING"


SEVERITY_HIGH = "high"
SEVERITY_MEDIUM = "medium"
SEVERITY_LOW = "low"


@dataclass
class WrongLr:
    """One group whose rank-computed LR differs from the unified LR."""

    rank: int
    group: str
    expected_lr: Optional[float]
    actual_lr: Optional[float]
    abs_error: Optional[float]
    rel_error: Optional[float]
    reason: str
    step_used: int
    global_step: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DriftIssue:
    """A detected version/state drift or consistency violation."""

    code: str
    severity: str
    message: str
    component: str
    expected: Any = None
    actual: Any = None
    rank: Optional[int] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RecoveryAction:
    """One prescribed recovery step, ordered by ``priority`` (lower first)."""

    code: str
    priority: int
    description: str
    params: Dict[str, Any] = field(default_factory=dict)
    auto: bool = True
    target_rank: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GroupLrView:
    """Per-group comparison view used for human-readable reports."""

    name: str
    expected_lr: Optional[float]
    actual_lr: Optional[float]
    lr_scale: float
    matched: bool
    diff_kind: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LrReport:
    """Full validation result for one rank at one evaluation step."""

    rank: int
    healthy: bool
    requested_step: int
    resolved_global_step: int
    buggy_step: int
    warmup_steps: int
    scheduler_kind: str
    scheduler_version: str
    config_version: str
    world_size_expected: int
    world_size_observed: int
    grad_accum_steps: int
    restarted: bool
    replayed_micro: int
    advanced_optimizer_steps: int
    unified_factor: float
    unified_lr: float
    expected_group_lrs: Dict[str, float]
    observed_group_lrs: Dict[str, float]
    group_views: List[GroupLrView] = field(default_factory=list)
    wrong_lrs: List[WrongLr] = field(default_factory=list)
    drifts: List[DriftIssue] = field(default_factory=list)
    actions: List[RecoveryAction] = field(default_factory=list)
    replay_summary: Dict[str, Any] = field(default_factory=dict)

    @property
    def drift_codes(self) -> List[str]:
        return [issue.code for issue in self.drifts]

    @property
    def wrong_group_names(self) -> List[str]:
        return [item.group for item in self.wrong_lrs]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RankInput:
    """Per-rank evaluation input for :func:`evaluate_ranks`."""

    rank: int
    step: int
    param_groups: Any = None
    world_size: Optional[int] = None
    grad_accum_steps: Optional[int] = None
    scheduler: Any = None
    warmup: Optional[int] = None
    restart_events: Optional[List[Any]] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RankInput":
        return cls(
            rank=int(data["rank"]),
            step=int(data["step"]),
            param_groups=data.get("param_groups"),
            world_size=data.get("world_size"),
            grad_accum_steps=data.get("grad_accum_steps"),
            scheduler=data.get("scheduler"),
            warmup=data.get("warmup"),
            restart_events=data.get("restart_events"),
        )


@dataclass
class MultiRankReport:
    """Aggregated result across all ranks."""

    rank_reports: List[LrReport] = field(default_factory=list)
    unified_lr_by_rank: Dict[str, float] = field(default_factory=dict)
    group_divergence: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    divergent_ranks: List[int] = field(default_factory=list)
    drifts: List[DriftIssue] = field(default_factory=list)
    actions: List[RecoveryAction] = field(default_factory=list)
    healthy: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "healthy": self.healthy,
            "divergent_ranks": self.divergent_ranks,
            "unified_lr_by_rank": self.unified_lr_by_rank,
            "group_divergence": self.group_divergence,
            "drifts": [issue.to_dict() for issue in self.drifts],
            "actions": [action.to_dict() for action in self.actions],
            "ranks": [report.to_dict() for report in self.rank_reports],
        }


@dataclass
class RecoveryRecord:
    code: str
    status: str  # applied | blocked | requires_manual
    priority: int
    params: Dict[str, Any] = field(default_factory=dict)
    target_rank: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RecoveryOutcome:
    """Result of applying a report's recovery actions."""

    applied: List[RecoveryRecord] = field(default_factory=list)
    blocked: List[RecoveryRecord] = field(default_factory=list)
    synced_rank_fingerprints: Dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.blocked

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "applied": [record.to_dict() for record in self.applied],
            "blocked": [record.to_dict() for record in self.blocked],
            "synced_rank_fingerprints": self.synced_rank_fingerprints,
        }
