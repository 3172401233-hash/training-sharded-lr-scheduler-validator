"""Core validator: reconcile steps, replay events, compare LRs, plan recovery.

The central invariant: every rank must derive its LR from the same
authoritative global optimizer step (reconstructed from the checkpoint and
the replay log), while each parameter group keeps its own configured scale.
"""

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

from .checkpoint import Checkpoint
from .events import (
    MicroBatchEvent,
    OptimizerStepEvent,
    ParamGroupChangeEvent,
    RestartEvent,
    WorldSizeChangeEvent,
    parse_events,
)
from .groups import (
    ParamGroupSpec,
    compute_group_lr,
    diff_groups,
    groups_fingerprint,
    normalize_groups,
)
from .model import (
    ActionCode,
    DriftCode,
    DriftIssue,
    GroupLrView,
    LrReport,
    MultiRankReport,
    RankInput,
    RecoveryAction,
    RecoveryOutcome,
    RecoveryRecord,
    WrongLr,
)
from .schedules import normalize_scheduler, schedule_factor


LR_REL_TOL = 1e-9
LR_ABS_TOL = 1e-12


def _coerce_checkpoint(checkpoint: Any) -> Checkpoint:
    if checkpoint is None:
        return Checkpoint()
    if isinstance(checkpoint, Checkpoint):
        return checkpoint
    if isinstance(checkpoint, dict):
        return Checkpoint.from_dict(checkpoint)
    raise TypeError(
        "checkpoint must be a Checkpoint or dict, got %r" % type(checkpoint).__name__
    )


def _lr_equal(expected: Optional[float], actual: Optional[float],
              rel_tol: float = LR_REL_TOL, abs_tol: float = LR_ABS_TOL) -> bool:
    if expected is None or actual is None:
        return False
    scale = max(abs(float(expected)), abs(float(actual)), 1e-300)
    return abs(float(expected) - float(actual)) <= max(abs_tol, rel_tol * scale)


@dataclass
class ReplayResult:
    """Authoritative state reconstructed from a checkpoint plus event log."""

    global_step: int
    micro_in_accum: int
    world_size: int
    config_version: str
    scheduler: Any
    param_groups: List[ParamGroupSpec]
    group_fingerprint: str
    replayed_micro: int = 0
    advanced_optimizer_steps: int = 0
    restarts: Dict[int, RestartEvent] = field(default_factory=dict)
    applied_seqs: List[int] = field(default_factory=list)
    duplicate_seqs: List[int] = field(default_factory=list)
    conflicts: List[DriftIssue] = field(default_factory=list)
    event_count: int = 0

    def to_summary(self) -> Dict[str, Any]:
        return {
            "global_step": self.global_step,
            "micro_in_accum": self.micro_in_accum,
            "world_size": self.world_size,
            "config_version": self.config_version,
            "group_fingerprint": self.group_fingerprint,
            "replayed_micro": self.replayed_micro,
            "advanced_optimizer_steps": self.advanced_optimizer_steps,
            "event_count": self.event_count,
            "applied_seqs": list(self.applied_seqs),
            "duplicate_seqs": list(self.duplicate_seqs),
            "restart_ranks": sorted(self.restarts),
        }


def _advance_micro_window(result: ReplayResult, accum: int, count: int) -> None:
    for _ in range(count):
        result.micro_in_accum += 1
        result.replayed_micro += 1
        if result.micro_in_accum >= accum:
            result.global_step += 1
            result.advanced_optimizer_steps += 1
            result.micro_in_accum = 0


def replay_events(
    checkpoint: Union[Checkpoint, Dict[str, Any]],
    events: Optional[Sequence[Any]] = None,
) -> ReplayResult:
    """Replay events on top of a checkpoint and return authoritative state.

    Events are sorted by ``seq``.  Duplicate ``seq`` values are applied once
    (idempotent replay) and recorded.  Missing sequence ranges produce
    ``REPLAY_SEQ_GAP`` conflicts.
    """
    cp = _coerce_checkpoint(checkpoint)
    events = parse_events(events)
    events = sorted(events, key=lambda event: event.seq)

    result = ReplayResult(
        global_step=cp.global_step,
        micro_in_accum=cp.micro_in_accum,
        world_size=cp.world_size,
        config_version=cp.config_version,
        scheduler=copy.deepcopy(cp.scheduler),
        param_groups=list(cp.param_groups),
        group_fingerprint=cp.group_fingerprint,
    )

    seen_seqs = set()
    previous_seq = cp.last_event_seq
    accum = cp.grad_accum_steps

    for event in events:
        if event.seq in seen_seqs:
            result.duplicate_seqs.append(event.seq)
            result.conflicts.append(DriftIssue(
                code=DriftCode.REPLAY_DUPLICATE_EVENT,
                severity="low",
                message="重复事件 seq=%s 在重放中被跳过（幂等重放）" % event.seq,
                component="replay",
                expected="unique seq",
                actual=event.seq,
            ))
            continue
        seen_seqs.add(event.seq)
        result.applied_seqs.append(event.seq)
        result.event_count += 1

        if previous_seq is not None and event.seq > previous_seq + 1:
            result.conflicts.append(DriftIssue(
                code=DriftCode.REPLAY_SEQ_GAP,
                severity="high",
                message="事件序号缺口：last_seq=%s 之后直接到 seq=%s，重放可能不完整"
                % (previous_seq, event.seq),
                component="replay",
                expected={"last_seq": previous_seq, "next_seq": event.seq},
                actual={"missing_before": event.seq},
                details={"from_seq": previous_seq, "to_seq": event.seq},
            ))
        previous_seq = event.seq

        if isinstance(event, MicroBatchEvent):
            _advance_micro_window(result, accum, 1)

        elif isinstance(event, OptimizerStepEvent):
            if event.global_step > result.global_step:
                result.global_step = event.global_step
            result.micro_in_accum = 0

        elif isinstance(event, RestartEvent):
            result.restarts[event.rank] = event
            if event.checkpoint_id and event.checkpoint_id != cp.checkpoint_id:
                result.conflicts.append(DriftIssue(
                    code=DriftCode.CHECKPOINT_ID_MISMATCH,
                    severity="high",
                    message=(
                        "rank %s 重启时加载的 checkpoint=%r 与权威 checkpoint=%r 不一致"
                        % (event.rank, event.checkpoint_id, cp.checkpoint_id)
                    ),
                    component="checkpoint",
                    expected=cp.checkpoint_id,
                    actual=event.checkpoint_id,
                    rank=event.rank,
                ))
            if event.restored_config_version and event.restored_config_version != result.config_version:
                result.conflicts.append(DriftIssue(
                    code=DriftCode.CONFIG_VERSION_DRIFT,
                    severity="medium",
                    message=(
                        "rank %s 重启恢复的配置版本 %r 与当前权威版本 %r 不一致"
                        % (event.rank, event.restored_config_version, result.config_version)
                    ),
                    component="config_version",
                    expected=result.config_version,
                    actual=event.restored_config_version,
                    rank=event.rank,
                ))
            if event.replay_micro:
                _advance_micro_window(result, accum, event.replay_micro)

        elif isinstance(event, WorldSizeChangeEvent):
            if event.old_world_size is not None and event.old_world_size != result.world_size:
                result.conflicts.append(DriftIssue(
                    code=DriftCode.WORLD_SIZE_MISMATCH,
                    severity="medium",
                    message=(
                        "world size 变更事件声明 old=%s，但重放状态为 %s"
                        % (event.old_world_size, result.world_size)
                    ),
                    component="world_size",
                    expected=result.world_size,
                    actual=event.old_world_size,
                ))
            result.world_size = int(event.new_world_size)

        elif isinstance(event, ParamGroupChangeEvent):
            result.param_groups = list(event.param_groups)
            result.group_fingerprint = groups_fingerprint(result.param_groups)
            if event.config_version:
                result.config_version = event.config_version

    return result


def _add_action(
    actions: List[RecoveryAction],
    code: str,
    priority: int,
    description: str,
    params: Optional[Dict[str, Any]] = None,
    auto: bool = True,
    target_rank: Optional[int] = None,
) -> None:
    if any(action.code == code and action.target_rank == target_rank
           for action in actions):
        return
    actions.append(RecoveryAction(
        code=code,
        priority=priority,
        description=description,
        params=params or {},
        auto=auto,
        target_rank=target_rank,
    ))


def evaluate_step(
    rank: int,
    step: int,
    warmup: Optional[int] = None,
    scheduler: Any = None,
    param_groups: Any = None,
    checkpoint: Any = None,
    restart_events: Optional[Sequence[Any]] = None,
    *,
    events: Optional[Sequence[Any]] = None,
    world_size: Optional[int] = None,
    grad_accum_steps: Optional[int] = None,
    lr_rel_tol: float = LR_REL_TOL,
    lr_abs_tol: float = LR_ABS_TOL,
) -> LrReport:
    """Validate the LR of one rank at one step.

    Parameters
    ----------
    rank:
        Rank id of the worker being validated.
    step:
        The worker-local step counter the (possibly restarted) worker would
        feed to its scheduler.  This is the *suspect* value.
    warmup:
        Warm-up length in optimizer steps (authoritative for this run).
    scheduler:
        Scheduler name (``"constant"``/``"linear_decay"``/``"cosine"``/
        ``"poly"``), a ``SchedulerSpec`` or a dict.
    param_groups:
        The parameter groups actually configured on this rank (specs/dicts/
        tuples).  Their scales are applied to the canonical curve.
    checkpoint:
        Authoritative ``Checkpoint`` or JSON dict.
    restart_events:
        Restart events (or any replay events) observed after the checkpoint.
    events:
        Additional replay events (micro batches, topology/config changes).
    """
    rank = int(rank)
    buggy_step = int(step)
    if buggy_step < 0:
        raise ValueError("step must be >= 0")

    cp = _coerce_checkpoint(checkpoint)
    if scheduler is None:
        scheduler = cp.scheduler
    if warmup is None:
        warmup = cp.warmup_steps or None

    spec = normalize_scheduler(scheduler, warmup=warmup)
    supplied_groups = normalize_groups(param_groups)

    all_events: List[Any] = list(restart_events or []) + list(events or [])
    replay = replay_events(cp, all_events)

    rank_restarts = [
        event for event in replay.restarts.values() if event.rank == rank
    ]
    restart_event = rank_restarts[-1] if rank_restarts else None
    restarted = restart_event is not None

    resolved = int(replay.global_step)
    warmup_steps = int(spec.warmup_steps)

    canonical_groups = replay.param_groups
    # Diff against the *replayed authoritative* configuration (which may
    # include a ParamGroupChangeEvent), not the stale checkpoint copy.
    group_diffs = diff_groups(canonical_groups, supplied_groups)
    canonical_by_name = {group.name: group for group in canonical_groups}
    supplied_by_name = {group.name: group for group in supplied_groups}

    unified_factor = schedule_factor(resolved, spec)
    unified_lr = float(spec.base_lr) * unified_factor

    expected_group_lrs: Dict[str, float] = {
        group.name: compute_group_lr(group, resolved, spec)
        for group in canonical_groups
    }
    observed_group_lrs: Dict[str, float] = {
        group.name: compute_group_lr(group, buggy_step, spec)
        for group in supplied_groups
    }

    drifts: List[DriftIssue] = list(replay.conflicts)
    wrong_lrs: List[WrongLr] = []
    group_views: List[GroupLrView] = []

    # --- Per-group comparison against the canonical configuration --------
    for canonical in canonical_groups:
        expected_lr = expected_group_lrs[canonical.name]
        supplied = supplied_by_name.get(canonical.name)
        if supplied is None:
            group_views.append(GroupLrView(
                name=canonical.name,
                expected_lr=expected_lr,
                actual_lr=None,
                lr_scale=canonical.lr_scale,
                matched=False,
                diff_kind="missing_on_rank",
            ))
            wrong_lrs.append(WrongLr(
                rank=rank, group=canonical.name,
                expected_lr=expected_lr, actual_lr=None,
                abs_error=None, rel_error=None,
                reason=DriftCode.GROUP_MISSING,
                step_used=buggy_step, global_step=resolved,
            ))
            drifts.append(DriftIssue(
                code=DriftCode.GROUP_MISSING, severity="high",
                message="rank %s 缺少权威参数组 %r" % (rank, canonical.name),
                component="param_groups",
                expected=canonical.to_dict(), actual=None, rank=rank,
            ))
            continue

        actual_lr = observed_group_lrs[supplied.name]
        matched = _lr_equal(expected_lr, actual_lr, lr_rel_tol, lr_abs_tol)
        diff_kind: Optional[str] = None
        if not matched:
            abs_error = abs(expected_lr - actual_lr)
            rel_error = abs_error / max(abs(expected_lr), 1e-300)
            if buggy_step != resolved:
                reason = (
                    DriftCode.LOCAL_STEP_AS_GLOBAL if restarted
                    else DriftCode.STEP_MISMATCH
                )
                diff_kind = "step_misalignment"
            elif abs(canonical.lr_scale - supplied.lr_scale) > 1e-12:
                reason = DriftCode.GROUP_SCALE_DRIFT
                diff_kind = "scale_mismatch"
            elif (canonical.base_lr != supplied.base_lr and
                  (canonical.base_lr is None or supplied.base_lr is None or
                   abs(canonical.base_lr - supplied.base_lr) > 1e-12)):
                reason = DriftCode.GROUP_BASE_LR_DRIFT
                diff_kind = "base_lr_mismatch"
            else:
                reason = DriftCode.LR_NUMERICAL_MISMATCH
                diff_kind = "numerical"
            wrong_lrs.append(WrongLr(
                rank=rank, group=canonical.name,
                expected_lr=expected_lr, actual_lr=actual_lr,
                abs_error=abs_error, rel_error=rel_error,
                reason=reason, step_used=buggy_step, global_step=resolved,
            ))
        group_views.append(GroupLrView(
            name=canonical.name,
            expected_lr=expected_lr,
            actual_lr=actual_lr,
            lr_scale=supplied.lr_scale,
            matched=matched,
            diff_kind=diff_kind,
        ))

    for supplied in supplied_groups:
        if supplied.name not in canonical_by_name:
            actual_lr = observed_group_lrs[supplied.name]
            group_views.append(GroupLrView(
                name=supplied.name,
                expected_lr=None,
                actual_lr=actual_lr,
                lr_scale=supplied.lr_scale,
                matched=False,
                diff_kind="extra_on_rank",
            ))
            wrong_lrs.append(WrongLr(
                rank=rank, group=supplied.name,
                expected_lr=None, actual_lr=actual_lr,
                abs_error=None, rel_error=None,
                reason=DriftCode.GROUP_EXTRA,
                step_used=buggy_step, global_step=resolved,
            ))
            drifts.append(DriftIssue(
                code=DriftCode.GROUP_EXTRA, severity="high",
                message="rank %s 存在权威配置中没有的参数组 %r"
                % (rank, supplied.name),
                component="param_groups",
                expected=None, actual=supplied.to_dict(), rank=rank,
            ))

    # --- Fingerprint / version drift for the whole group configuration ----
    rank_fingerprint = groups_fingerprint(supplied_groups)
    if rank_fingerprint != replay.group_fingerprint:
        drifts.append(DriftIssue(
            code=DriftCode.GROUP_FINGERPRINT_DRIFT, severity="high",
            message=(
                "rank %s 参数组指纹 %s 与权威指纹 %s 不一致（%d 项差异）"
                % (rank, rank_fingerprint, replay.group_fingerprint, len(group_diffs))
            ),
            component="param_groups",
            expected={"fingerprint": replay.group_fingerprint,
                      "config_version": replay.config_version},
            actual={"fingerprint": rank_fingerprint},
            rank=rank,
            details={"diffs": [diff.to_dict() for diff in group_diffs]},
        ))
        for diff in group_diffs:
            code_map = {
                "scale_mismatch": DriftCode.GROUP_SCALE_DRIFT,
                "base_lr_mismatch": DriftCode.GROUP_BASE_LR_DRIFT,
                "missing_on_rank": DriftCode.GROUP_MISSING,
                "extra_on_rank": DriftCode.GROUP_EXTRA,
            }
            severity = "medium" if diff.kind == "base_lr_mismatch" else "high"
            drifts.append(DriftIssue(
                code=code_map.get(diff.kind, DriftCode.GROUP_FINGERPRINT_DRIFT),
                severity=severity,
                message=diff.message,
                component="param_groups",
                expected=diff.expected,
                actual=diff.actual,
                rank=rank,
            ))

    # --- Step / warm-up reconciliation (the restart bug) -------------------
    if buggy_step != resolved:
        code = DriftCode.LOCAL_STEP_AS_GLOBAL if restarted else DriftCode.STEP_MISMATCH
        severity = "high" if restarted else "medium"
        drifts.append(DriftIssue(
            code=code, severity=severity,
            message=(
                "rank %s 把本地 step=%s 当作 global step 调度 LR；"
                "checkpoint/重放得到的权威 global step=%s"
                % (rank, buggy_step, resolved)
            ),
            component="global_step",
            expected={"global_step": resolved, "warmup_steps": warmup_steps},
            actual={"local_step": buggy_step, "restarted": restarted},
            rank=rank,
            details={
                "restart_event_seq": restart_event.seq if restart_event else None,
                "restart_checkpoint_id": (
                    restart_event.checkpoint_id if restart_event else None
                ),
            },
        ))
        if restarted and buggy_step < warmup_steps and resolved >= warmup_steps:
            drifts.append(DriftIssue(
                code=DriftCode.WARMUP_RESTARTED, severity="high",
                message=(
                    "重启后 rank %s 从 local step=%s 重新跑 warmup（warmup=%s），"
                    "但权威 global step=%s 已结束 warmup，LR 被错误压到预热曲线"
                    % (rank, buggy_step, warmup_steps, resolved)
                ),
                component="warmup",
                expected={"global_step": resolved, "warmup_steps": warmup_steps},
                actual={"step_used": buggy_step},
                rank=rank,
            ))
        elif restarted and buggy_step < resolved:
            drifts.append(DriftIssue(
                code=DriftCode.STEP_REGRESSION_AFTER_RESTART, severity="high",
                message=(
                    "rank %s 重启后 step 从 %s 回退到 %s，调度进度倒退"
                    % (rank, resolved, buggy_step)
                ),
                component="global_step",
                expected=resolved, actual=buggy_step, rank=rank,
            ))

    # --- Topology / accumulation / scheduler version checks --------------
    observed_world = int(world_size) if world_size is not None else cp.world_size
    if observed_world != replay.world_size:
        changed_topology = any(
            isinstance(event, WorldSizeChangeEvent) for event in parse_events(all_events)
        )
        code = DriftCode.WORLD_SIZE_STALE if changed_topology else DriftCode.WORLD_SIZE_MISMATCH
        drifts.append(DriftIssue(
            code=code, severity="high",
            message=(
                "rank %s 观测 world_size=%s 与权威 world_size=%s 不一致"
                % (rank, observed_world, replay.world_size)
            ),
            component="world_size",
            expected=replay.world_size, actual=observed_world, rank=rank,
        ))

    observed_accum = (
        int(grad_accum_steps) if grad_accum_steps is not None else cp.grad_accum_steps
    )
    if observed_accum != cp.grad_accum_steps:
        drifts.append(DriftIssue(
            code=DriftCode.GRAD_ACCUM_MISMATCH, severity="medium",
            message=(
                "rank %s grad_accum_steps=%s 与 checkpoint 记录 %s 不一致"
                % (rank, observed_accum, cp.grad_accum_steps)
            ),
            component="gradient_accumulation",
            expected=cp.grad_accum_steps, actual=observed_accum, rank=rank,
        ))

    if spec.content_fingerprint() != cp.scheduler.content_fingerprint():
        drifts.append(DriftIssue(
            code=DriftCode.SCHEDULER_CONFIG_DRIFT, severity="medium",
            message="rank %s 的调度器参数与 checkpoint 记录的调度配置不一致" % rank,
            component="scheduler",
            expected=cp.scheduler.to_dict(), actual=spec.to_dict(), rank=rank,
        ))
    if spec.version != cp.scheduler.version:
        drifts.append(DriftIssue(
            code=DriftCode.SCHEDULER_VERSION_DRIFT, severity="medium",
            message=(
                "rank %s 调度器版本 %r 与 checkpoint 版本 %r 漂移"
                % (rank, spec.version, cp.scheduler.version)
            ),
            component="scheduler.version",
            expected=cp.scheduler.version, actual=spec.version, rank=rank,
        ))

    # --- Recovery actions -------------------------------------------------
    actions: List[RecoveryAction] = []
    conflict_codes = {issue.code for issue in replay.conflicts}

    if DriftCode.REPLAY_SEQ_GAP in conflict_codes or DriftCode.CHECKPOINT_ID_MISMATCH in conflict_codes:
        _add_action(
            actions, ActionCode.RELOAD_CHECKPOINT, 1,
            "从权威 checkpoint %s 重新加载并补齐事件日志后再调度 LR" % cp.checkpoint_id,
            params={"checkpoint_id": cp.checkpoint_id,
                    "conflict_codes": sorted(conflict_codes)},
            auto=False, target_rank=rank,
        )

    if restarted or replay.event_count > 0:
        _add_action(
            actions, ActionCode.REPLAY_EVENTS, 2,
            "从 checkpoint %s 重放 %d 个事件（补 %d 个 micro-batch，推进 %d 个优化步）"
            % (cp.checkpoint_id, replay.event_count, replay.replayed_micro,
               replay.advanced_optimizer_steps),
            params=replay.to_summary(), target_rank=rank,
        )

    if buggy_step != resolved:
        _add_action(
            actions, ActionCode.REBASE_GLOBAL_STEP, 3,
            "将 rank %s 的调度 step 从 local %s 修正为权威 global step %s"
            % (rank, buggy_step, resolved),
            params={"rank": rank, "from_local_step": buggy_step,
                    "to_global_step": resolved, "warmup_steps": warmup_steps,
                    "restarted": restarted},
            target_rank=rank,
        )
        _add_action(
            actions, ActionCode.RECOMPUTE_LR, 4,
            "按 global step=%s 重新计算统一 LR：factor=%.12g lr=%.12g"
            % (resolved, unified_factor, unified_lr),
            params={"rank": rank, "global_step": resolved,
                    "unified_factor": unified_factor, "unified_lr": unified_lr},
            target_rank=rank,
        )

    group_codes = {
        DriftCode.GROUP_FINGERPRINT_DRIFT, DriftCode.GROUP_MISSING,
        DriftCode.GROUP_EXTRA, DriftCode.GROUP_SCALE_DRIFT,
        DriftCode.GROUP_BASE_LR_DRIFT,
    }
    if any(issue.code in group_codes for issue in drifts):
        _add_action(
            actions, ActionCode.RESYNC_PARAM_GROUPS, 3,
            "向 rank %s 下发权威参数组配置（fingerprint=%s，config=%s）"
            % (rank, replay.group_fingerprint, replay.config_version),
            params={"rank": rank, "config_version": replay.config_version,
                    "group_fingerprint": replay.group_fingerprint,
                    "groups": [group.to_dict() for group in canonical_groups],
                    "diffs": [diff.to_dict() for diff in group_diffs]},
            target_rank=rank,
        )

    if any(issue.code in (DriftCode.SCHEDULER_VERSION_DRIFT,
                          DriftCode.SCHEDULER_CONFIG_DRIFT) for issue in drifts):
        _add_action(
            actions, ActionCode.SYNC_SCHEDULER_VERSION, 3,
            "向 rank %s 同步权威调度器配置与版本 %r" % (rank, cp.scheduler.version),
            params={"scheduler": spec.to_dict(),
                    "expected_version": cp.scheduler.version,
                    "fingerprint": spec.content_fingerprint()},
            target_rank=rank,
        )

    if observed_world != replay.world_size:
        _add_action(
            actions, ActionCode.RECONCILE_WORLD_SIZE, 2,
            "将 rank %s 的 world_size 从 %s 对齐到 %s（不重置 global step）"
            % (rank, observed_world, replay.world_size),
            params={"rank": rank,
                    "expected_world_size": replay.world_size,
                    "observed_world_size": observed_world},
            target_rank=rank,
        )

    if observed_accum != cp.grad_accum_steps:
        _add_action(
            actions, ActionCode.SYNC_GRAD_ACCUM, 3,
            "将 rank %s 的梯度累积步数对齐到 %s" % (rank, cp.grad_accum_steps),
            params={"rank": rank, "expected": cp.grad_accum_steps,
                    "observed": observed_accum},
            target_rank=rank,
        )

    actions.sort(key=lambda action: (action.priority, action.code,
                                      action.target_rank if action.target_rank is not None else -1))

    high_severity = any(issue.severity == "high" for issue in drifts)
    healthy = not wrong_lrs and not high_severity
    if not healthy and not actions:
        _add_action(
            actions, ActionCode.MANUAL_REVIEW, 99,
            "检测到不一致但无法自动恢复，需要人工检查",
            params={"rank": rank}, target_rank=rank,
        )

    return LrReport(
        rank=rank,
        healthy=healthy,
        requested_step=buggy_step,
        resolved_global_step=resolved,
        buggy_step=buggy_step,
        warmup_steps=warmup_steps,
        scheduler_kind=spec.kind,
        scheduler_version=spec.version,
        config_version=replay.config_version,
        world_size_expected=replay.world_size,
        world_size_observed=observed_world,
        grad_accum_steps=cp.grad_accum_steps,
        restarted=restarted,
        replayed_micro=replay.replayed_micro,
        advanced_optimizer_steps=replay.advanced_optimizer_steps,
        unified_factor=unified_factor,
        unified_lr=unified_lr,
        expected_group_lrs=expected_group_lrs,
        observed_group_lrs=observed_group_lrs,
        group_views=group_views,
        wrong_lrs=wrong_lrs,
        drifts=drifts,
        actions=actions,
        replay_summary=replay.to_summary(),
    )


def evaluate_ranks(
    rank_inputs: Sequence[Union[RankInput, Dict[str, Any]]],
    checkpoint: Any = None,
    events: Optional[Sequence[Any]] = None,
    scheduler: Any = None,
    warmup: Optional[int] = None,
    lr_rel_tol: float = LR_REL_TOL,
    lr_abs_tol: float = LR_ABS_TOL,
) -> MultiRankReport:
    """Evaluate every rank and aggregate cross-rank LR divergence."""
    reports: List[LrReport] = []
    for raw in rank_inputs:
        rank_input = RankInput.from_dict(raw) if isinstance(raw, dict) else raw
        report = evaluate_step(
            rank=rank_input.rank,
            step=rank_input.step,
            warmup=rank_input.warmup if rank_input.warmup is not None else warmup,
            scheduler=rank_input.scheduler if rank_input.scheduler is not None else scheduler,
            param_groups=rank_input.param_groups,
            checkpoint=checkpoint,
            restart_events=rank_input.restart_events,
            events=events,
            world_size=rank_input.world_size,
            grad_accum_steps=rank_input.grad_accum_steps,
            lr_rel_tol=lr_rel_tol,
            lr_abs_tol=lr_abs_tol,
        )
        reports.append(report)

    unified_by_rank: Dict[str, float] = {
        str(report.rank): report.unified_lr for report in reports
    }

    group_divergence: Dict[str, Dict[str, Any]] = {}
    group_names = set()
    for report in reports:
        group_names.update(report.observed_group_lrs.keys())
    for name in sorted(group_names):
        entries = [
            {"rank": report.rank, "lr": report.observed_group_lrs[name]}
            for report in reports
            if name in report.observed_group_lrs
        ]
        values = [entry["lr"] for entry in entries]
        if len(values) < 2:
            continue
        low, high = min(values), max(values)
        spread_abs = high - low
        spread_rel = spread_abs / max(abs(low), abs(high), 1e-300)
        group_divergence[name] = {
            "min_lr": low,
            "max_lr": high,
            "spread_abs": spread_abs,
            "spread_rel": spread_rel,
            "ranks": entries,
            "divergent": spread_rel > lr_rel_tol,
        }

    divergent_ranks = [
        report.rank for report in reports if report.wrong_lrs
    ]

    all_drifts: List[DriftIssue] = []
    for report in reports:
        all_drifts.extend(report.drifts)

    actions: List[RecoveryAction] = []
    for report in reports:
        for action in report.actions:
            if any(existing.code == action.code and
                   existing.target_rank == action.target_rank
                   for existing in actions):
                continue
            actions.append(action)

    if any(item["divergent"] for item in group_divergence.values()) or divergent_ranks:
        reference_lr = reports[0].unified_lr if reports else 0.0
        _add_action(
            actions, ActionCode.BROADCAST_UNIFIED_LR, 5,
            "向所有 rank 广播统一 global step=%s 的 LR（unified_lr=%.12g）"
            % (reports[0].resolved_global_step if reports else -1, reference_lr),
            params={
                "global_step": reports[0].resolved_global_step if reports else None,
                "unified_lr": reference_lr,
                "ranks": [report.rank for report in reports],
                "divergent_ranks": divergent_ranks,
            },
        )
        all_drifts.append(DriftIssue(
            code=DriftCode.RANK_LR_DIVERGENCE,
            severity="high",
            message="多个 rank 的组学习率不一致，分歧 rank=%s" % divergent_ranks,
            component="rank_lr",
            expected="all ranks share the unified curve",
            actual={name: info["spread_rel"] for name, info in group_divergence.items()},
        ))

    actions.sort(key=lambda action: (action.priority, action.code,
                                     action.target_rank if action.target_rank is not None else -1))

    return MultiRankReport(
        rank_reports=reports,
        unified_lr_by_rank=unified_by_rank,
        group_divergence=group_divergence,
        divergent_ranks=divergent_ranks,
        drifts=all_drifts,
        actions=actions,
        healthy=all(report.healthy for report in reports),
    )


class LrCoordinator:
    """Stateful coordinator: append events, replay, evaluate and recover."""

    def __init__(
        self,
        checkpoint: Any = None,
        scheduler: Any = None,
        warmup: Optional[int] = None,
    ) -> None:
        self.checkpoint = _coerce_checkpoint(checkpoint)
        self.scheduler = scheduler
        self.warmup = warmup
        self.events: List[Any] = []
        self.recovery_log: List[Dict[str, Any]] = []
        self.synced_fingerprints: Dict[int, str] = {}

    def add_event(self, event: Any) -> "LrCoordinator":
        self.events.append(event)
        return self

    def add_events(self, events: Sequence[Any]) -> "LrCoordinator":
        self.events.extend(parse_events(events))
        return self

    def next_seq(self) -> int:
        seqs = [getattr(event, "seq", None) for event in self.events]
        seqs = [seq for seq in seqs if isinstance(seq, int)]
        base = max(seqs) if seqs else (self.checkpoint.last_event_seq or 0)
        return base + 1

    def record_micro_batch(self, rank: Optional[int] = None,
                           micro_id: Optional[str] = None,
                           seq: Optional[int] = None) -> MicroBatchEvent:
        event = MicroBatchEvent(
            seq=self.next_seq() if seq is None else seq,
            rank=rank, micro_id=micro_id,
        )
        self.events.append(event)
        return event

    def record_restart(self, rank: int, local_step: int,
                       seq: Optional[int] = None,
                       checkpoint_id: Optional[str] = None,
                       replay_micro: int = 0,
                       restored_config_version: Optional[str] = None,
                       reason: str = "worker_restart") -> RestartEvent:
        event = RestartEvent(
            seq=self.next_seq() if seq is None else seq,
            rank=rank, local_step=local_step,
            checkpoint_id=checkpoint_id or self.checkpoint.checkpoint_id,
            replay_micro=replay_micro,
            restored_config_version=restored_config_version,
            reason=reason,
        )
        self.events.append(event)
        return event

    def change_world_size(self, new_world_size: int,
                          old_world_size: Optional[int] = None,
                          seq: Optional[int] = None,
                          at_global_step: Optional[int] = None) -> WorldSizeChangeEvent:
        event = WorldSizeChangeEvent(
            seq=self.next_seq() if seq is None else seq,
            new_world_size=new_world_size,
            old_world_size=self.checkpoint.world_size if old_world_size is None else old_world_size,
            at_global_step=at_global_step,
        )
        self.events.append(event)
        return event

    def change_param_groups(self, param_groups: Any,
                            config_version: Optional[str] = None,
                            seq: Optional[int] = None,
                            reason: str = "param_group_change") -> ParamGroupChangeEvent:
        event = ParamGroupChangeEvent(
            seq=self.next_seq() if seq is None else seq,
            param_groups=normalize_groups(param_groups),
            config_version=config_version,
            reason=reason,
        )
        self.events.append(event)
        return event

    def replay(self) -> ReplayResult:
        return replay_events(self.checkpoint, self.events)

    def evaluate(self, rank: int, step: int, param_groups: Any = None,
                 world_size: Optional[int] = None,
                 grad_accum_steps: Optional[int] = None,
                 scheduler: Any = None,
                 warmup: Optional[int] = None) -> LrReport:
        return evaluate_step(
            rank=rank,
            step=step,
            warmup=self.warmup if warmup is None else warmup,
            scheduler=self.scheduler if scheduler is None else scheduler,
            param_groups=param_groups,
            checkpoint=self.checkpoint,
            events=self.events,
            world_size=world_size,
            grad_accum_steps=grad_accum_steps,
        )

    def evaluate_all(self, rank_inputs: Sequence[Union[RankInput, Dict[str, Any]]]) -> MultiRankReport:
        return evaluate_ranks(
            rank_inputs,
            checkpoint=self.checkpoint,
            events=self.events,
            scheduler=self.scheduler,
            warmup=self.warmup,
        )

    def execute_recovery(self, report: LrReport) -> RecoveryOutcome:
        return execute_recovery(report, coordinator=self)


def execute_recovery(
    report: LrReport,
    coordinator: Optional[LrCoordinator] = None,
) -> RecoveryOutcome:
    """Apply safe recovery actions and record what still needs manual steps."""
    outcome = RecoveryOutcome()
    for action in report.actions:
        record = RecoveryRecord(
            code=action.code,
            status="applied",
            priority=action.priority,
            params=dict(action.params),
            target_rank=action.target_rank,
        )
        if action.code == ActionCode.ABORT_TRAINING:
            record.status = "blocked"
            outcome.blocked.append(record)
            continue
        if not action.auto:
            record.status = "requires_manual"
            outcome.blocked.append(record)
            if coordinator is not None:
                coordinator.recovery_log.append(record.to_dict())
            continue

        outcome.applied.append(record)
        if coordinator is not None:
            coordinator.recovery_log.append(record.to_dict())
            if action.code == ActionCode.RESYNC_PARAM_GROUPS:
                fingerprint = action.params.get("group_fingerprint")
                rank = action.target_rank
                if rank is None:
                    rank = report.rank
                coordinator.synced_fingerprints[int(rank)] = fingerprint
                outcome.synced_rank_fingerprints[str(rank)] = fingerprint
            elif action.code == ActionCode.RECONCILE_WORLD_SIZE:
                coordinator.checkpoint.world_size = int(
                    action.params["expected_world_size"]
                )
    return outcome
