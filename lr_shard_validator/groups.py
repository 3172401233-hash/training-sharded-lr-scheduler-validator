"""Parameter-group specifications, scaling coefficients and drift diffs.

Different parameter groups legitimately use different LR scaling
coefficients (for example a backbone scaled by ``0.1`` and a head by
``1.0``).  The unified schedule is the single canonical curve; each group
gets ``canonical_lr * lr_scale`` (plus an optional absolute ``base_lr``
override).  Rank-to-rank divergence is only a defect when a rank's group
configuration or its step counter disagrees with the authoritative state.
"""

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union

from .schedules import SchedulerSpec, schedule_factor


LR_SCALE_TOL = 1e-12


@dataclass(frozen=True)
class ParamGroupSpec:
    """One optimizer parameter group.

    ``lr_scale`` multiplies the canonical schedule factor.  When
    ``base_lr`` is set it replaces ``SchedulerSpec.base_lr`` for this
    group (used for groups with a genuinely different peak LR).
    """

    name: str
    lr_scale: float = 1.0
    base_lr: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("parameter group name must be a non-empty string")
        object.__setattr__(self, "name", self.name.strip())
        scale = float(self.lr_scale)
        if scale < 0.0:
            raise ValueError("lr_scale must be >= 0, got %r" % self.lr_scale)
        object.__setattr__(self, "lr_scale", scale)
        if self.base_lr is not None:
            base = float(self.base_lr)
            if base <= 0.0:
                raise ValueError("group base_lr must be positive, got %r" % self.base_lr)
            object.__setattr__(self, "base_lr", base)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "lr_scale": self.lr_scale,
            "base_lr": self.base_lr,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ParamGroupSpec":
        if not isinstance(data, dict):
            raise TypeError("ParamGroupSpec.from_dict expects a dict")
        return cls(
            name=data["name"],
            lr_scale=data.get("lr_scale", 1.0),
            base_lr=data.get("base_lr"),
        )

    def effective_base_lr(self, scheduler_base_lr: float) -> float:
        return float(scheduler_base_lr) if self.base_lr is None else self.base_lr


GroupInput = Union[ParamGroupSpec, Dict[str, Any], Sequence[Any]]


def normalize_groups(groups: Optional[Sequence[GroupInput]]) -> List[ParamGroupSpec]:
    """Coerce group inputs (specs, dicts or ``(name, scale[, base_lr])``)."""
    if groups is None:
        return [ParamGroupSpec("default")]
    if isinstance(groups, (ParamGroupSpec, dict)):
        groups = [groups]  # type: ignore[list-item]
    normalized: List[ParamGroupSpec] = []
    seen = set()
    for item in groups:
        if isinstance(item, ParamGroupSpec):
            group = item
        elif isinstance(item, dict):
            group = ParamGroupSpec.from_dict(item)
        elif isinstance(item, (tuple, list)):
            if len(item) not in (1, 2, 3):
                raise ValueError(
                    "group tuple must be (name,) / (name, scale) / "
                    "(name, scale, base_lr), got %r" % (item,)
                )
            name = item[0]
            scale = item[1] if len(item) >= 2 else 1.0
            base_lr = item[2] if len(item) == 3 else None
            group = ParamGroupSpec(name=name, lr_scale=scale, base_lr=base_lr)
        else:
            raise TypeError(
                "unsupported parameter group representation: %r" % type(item).__name__
            )
        if group.name in seen:
            raise ValueError("duplicate parameter group name: %r" % group.name)
        seen.add(group.name)
        normalized.append(group)
    if not normalized:
        raise ValueError("at least one parameter group is required")
    return normalized


def groups_fingerprint(groups: Sequence[ParamGroupSpec]) -> str:
    """Order-independent stable fingerprint of a group configuration."""
    canonical = sorted(
        (group.name, round(group.lr_scale, 12),
         None if group.base_lr is None else round(group.base_lr, 12))
        for group in groups
    )
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compute_group_lr(
    group: ParamGroupSpec,
    step: int,
    spec: SchedulerSpec,
    warmup_steps: Optional[int] = None,
) -> float:
    """Effective LR for one group at a (possibly wrong) step."""
    factor = schedule_factor(step, spec, warmup_steps)
    base = group.effective_base_lr(spec.base_lr)
    return float(base) * factor * group.lr_scale


@dataclass
class GroupDiff:
    """One structural/scale difference between expected and observed groups."""

    name: str
    kind: str  # missing_on_rank | extra_on_rank | scale_mismatch | base_lr_mismatch
    expected: Optional[Dict[str, Any]]
    actual: Optional[Dict[str, Any]]
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "expected": self.expected,
            "actual": self.actual,
            "message": self.message,
        }


def diff_groups(
    expected: Sequence[ParamGroupSpec],
    actual: Sequence[ParamGroupSpec],
    scale_tol: float = LR_SCALE_TOL,
) -> List[GroupDiff]:
    """Compare canonical groups (checkpoint/change event) with rank groups."""
    expected_by_name = {group.name: group for group in expected}
    actual_by_name = {group.name: group for group in actual}
    diffs: List[GroupDiff] = []

    for name in sorted(expected_by_name):
        wanted = expected_by_name[name]
        got = actual_by_name.get(name)
        if got is None:
            diffs.append(GroupDiff(
                name=name,
                kind="missing_on_rank",
                expected=wanted.to_dict(),
                actual=None,
                message="rank is missing parameter group %r" % name,
            ))
            continue
        if abs(wanted.lr_scale - got.lr_scale) > scale_tol:
            diffs.append(GroupDiff(
                name=name,
                kind="scale_mismatch",
                expected=wanted.to_dict(),
                actual=got.to_dict(),
                message="group %r lr_scale expected %r got %r"
                % (name, wanted.lr_scale, got.lr_scale),
            ))
        wanted_base = wanted.base_lr
        got_base = got.base_lr
        if wanted_base is not None or got_base is not None:
            if wanted_base is None or got_base is None or abs(wanted_base - got_base) > scale_tol:
                diffs.append(GroupDiff(
                    name=name,
                    kind="base_lr_mismatch",
                    expected=wanted.to_dict(),
                    actual=got.to_dict(),
                    message="group %r base_lr expected %r got %r"
                    % (name, wanted_base, got_base),
                ))

    for name in sorted(actual_by_name):
        if name not in expected_by_name:
            got = actual_by_name[name]
            diffs.append(GroupDiff(
                name=name,
                kind="extra_on_rank",
                expected=None,
                actual=got.to_dict(),
                message="rank has unexpected parameter group %r" % name,
            ))
    return diffs
