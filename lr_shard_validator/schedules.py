"""Canonical learning-rate schedule curves.

The schedule is defined on the **authoritative global optimizer step** so
that every rank derives the same unified learning rate.

Step convention (documented and covered by tests):

* ``step`` is the 0-based optimizer-step index currently being executed;
  ``step == 0`` is the very first optimizer update.  A checkpoint stores
  ``global_step`` as the number of optimizer updates already completed,
  which is exactly the index used for the next update.
* Warm-up spans ``warmup_steps`` optimizer steps.  The warm-up factor at
  ``step`` is ``min(1.0, (step + 1) / warmup_steps)``: the first update
  uses ``base_lr / warmup_steps`` and the curve reaches ``base_lr`` at
  ``step == warmup_steps - 1``.
* Decay curves run on the post-warmup interval ``[warmup_steps,
  total_steps)`` on the same 0-based axis and are floored at
  ``min_lr_ratio * base_lr``.

Only the Python standard library is used so the module runs on Python 3.8.2.
"""

import hashlib
import json
import math
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Sequence


SCHEDULER_KINDS = (
    "constant",
    "linear",
    "linear_decay",
    "cosine",
    "poly",
)

_KIND_ALIASES = {
    "warmup_constant": "constant",
    "linear_warmup_constant": "constant",
    "constant_with_warmup": "constant",
    "linear_warmup_linear_decay": "linear_decay",
    "linear_warmup_cosine_decay": "cosine",
    "cosine_decay": "cosine",
    "polynomial": "poly",
}


def normalize_kind(kind: str) -> str:
    """Map a scheduler name/alias to a canonical kind."""
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("scheduler kind must be a non-empty string")
    canonical = _KIND_ALIASES.get(kind.strip(), kind.strip())
    if canonical not in SCHEDULER_KINDS:
        raise ValueError(
            "unknown scheduler kind %r; expected one of %s"
            % (kind, ", ".join(SCHEDULER_KINDS))
        )
    return canonical


@dataclass
class SchedulerSpec:
    """Static description of one LR schedule.

    ``version`` is a human/config version label.  Two specs with identical
    numeric parameters but different ``version`` labels are treated as a
    *version drift*; numeric parameter differences are *config drift*.
    """

    kind: str = "constant"
    base_lr: float = 1e-3
    warmup_steps: int = 0
    total_steps: int = 0
    min_lr_ratio: float = 0.0
    power: float = 1.0
    version: str = "sched-v1"

    def __post_init__(self) -> None:
        self.kind = normalize_kind(self.kind)
        self.base_lr = float(self.base_lr)
        self.warmup_steps = int(self.warmup_steps)
        self.total_steps = int(self.total_steps)
        self.min_lr_ratio = float(self.min_lr_ratio)
        self.power = float(self.power)
        self.version = str(self.version)
        if self.base_lr <= 0.0:
            raise ValueError("base_lr must be positive, got %r" % self.base_lr)
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")
        if self.total_steps < 0:
            raise ValueError("total_steps must be >= 0")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        if self.power <= 0.0:
            raise ValueError("power must be positive")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "base_lr": self.base_lr,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "power": self.power,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SchedulerSpec":
        if not isinstance(data, dict):
            raise TypeError("SchedulerSpec.from_dict expects a dict")
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {key: value for key, value in data.items() if key in known}
        return cls(**kwargs)

    def content_tuple(self) -> tuple:  # pragma: no cover - typing only
        return (
            self.kind,
            round(self.base_lr, 12),
            self.warmup_steps,
            self.total_steps,
            round(self.min_lr_ratio, 12),
            round(self.power, 12),
        )

    def content_fingerprint(self) -> str:
        """Stable hash of the numeric schedule parameters (ignores version)."""
        payload = json.dumps(self.content_tuple(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def with_warmup(self, warmup_steps: int) -> "SchedulerSpec":
        return replace(self, warmup_steps=int(warmup_steps))


def warmup_factor(step: int, warmup_steps: int) -> float:
    """Linear warm-up factor for a 0-based optimizer step."""
    if warmup_steps <= 0:
        return 1.0
    if step < 0:
        step = 0
    return min(1.0, (float(step) + 1.0) / float(warmup_steps))


def _decay_span(spec: SchedulerSpec, warmup_steps: int) -> int:
    horizon = max(spec.total_steps, warmup_steps + 1)
    return max(1, horizon - warmup_steps)


def schedule_factor(
    step: int,
    spec: SchedulerSpec,
    warmup_steps: Optional[int] = None,
) -> float:
    """Return the multiplicative factor (relative to ``base_lr``) at ``step``."""
    step = int(step)
    warmup = spec.warmup_steps if warmup_steps is None else int(warmup_steps)
    if warmup > 0 and step < warmup:
        return warmup_factor(step, warmup)

    span = _decay_span(spec, warmup)
    progress = min(1.0, max(0.0, (step - warmup) / float(span)))
    floor = spec.min_lr_ratio

    if spec.kind == "constant":
        return 1.0
    if spec.kind == "linear_decay":
        return floor + (1.0 - floor) * (1.0 - progress)
    if spec.kind == "cosine":
        return floor + (1.0 - floor) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )
    if spec.kind == "poly":
        return floor + (1.0 - floor) * ((1.0 - progress) ** spec.power)
    raise ValueError("unsupported scheduler kind: %r" % spec.kind)


def schedule_lr(
    step: int,
    spec: SchedulerSpec,
    warmup_steps: Optional[int] = None,
) -> float:
    """Absolute canonical learning rate at ``step`` for the base group."""
    return float(spec.base_lr) * schedule_factor(step, spec, warmup_steps)


def schedule_curve(
    spec: SchedulerSpec,
    steps: Optional[Sequence[int]] = None,
    warmup_steps: Optional[int] = None,
) -> Sequence[float]:
    """Evaluate the schedule over an explicit step sequence or ``range(total)``."""
    if steps is None:
        count = spec.total_steps if spec.total_steps > 0 else spec.warmup_steps + 1
        steps = range(max(1, count))
    return [schedule_lr(step, spec, warmup_steps) for step in steps]


def normalize_scheduler(
    scheduler: Any = None,
    warmup: Optional[int] = None,
) -> SchedulerSpec:
    """Coerce a string / dict / :class:`SchedulerSpec` into a ``SchedulerSpec``.

    The standalone ``warmup`` argument (the warm-up length supplied to the
    validator) takes precedence over ``SchedulerSpec.warmup_steps`` so the
    caller's warm-up contract is always authoritative.
    """
    if scheduler is None:
        spec = SchedulerSpec()
    elif isinstance(scheduler, SchedulerSpec):
        spec = scheduler
    elif isinstance(scheduler, str):
        spec = SchedulerSpec(kind=scheduler)
    elif isinstance(scheduler, dict):
        spec = SchedulerSpec.from_dict(scheduler)
    else:
        raise TypeError(
            "scheduler must be a str, dict or SchedulerSpec, got %r"
            % type(scheduler).__name__
        )
    if warmup is not None:
        spec = spec.with_warmup(int(warmup))
    return spec
