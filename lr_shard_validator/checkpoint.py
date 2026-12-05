"""Durable training checkpoint state used as the authoritative LR truth."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .groups import ParamGroupSpec, groups_fingerprint, normalize_groups
from .schedules import SchedulerSpec, normalize_scheduler


SCHEMA_VERSION = "lr-checkpoint-1.0"


@dataclass
class Checkpoint:
    """Authoritative state persisted at the last durable checkpoint.

    ``global_step`` counts completed optimizer updates (the schedule index
    for the next update).  ``micro_in_accum`` is the number of micro-batches
    already accumulated inside the current gradient-accumulation window
    (``0 <= micro_in_accum < grad_accum_steps``).
    """

    checkpoint_id: str = "ckpt-0"
    global_step: int = 0
    micro_in_accum: int = 0
    rank: int = 0
    world_size: int = 1
    grad_accum_steps: int = 1
    warmup_steps: int = 0
    scheduler: SchedulerSpec = field(default_factory=SchedulerSpec)
    param_groups: List[ParamGroupSpec] = field(
        default_factory=lambda: [ParamGroupSpec("default")]
    )
    config_version: str = "config-v1"
    last_event_seq: Optional[int] = None
    created_at: Optional[str] = None
    note: str = ""
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.checkpoint_id, str) or not self.checkpoint_id:
            raise ValueError("checkpoint_id must be a non-empty string")
        self.global_step = int(self.global_step)
        self.micro_in_accum = int(self.micro_in_accum)
        self.rank = int(self.rank)
        self.world_size = int(self.world_size)
        self.grad_accum_steps = int(self.grad_accum_steps)
        self.warmup_steps = int(self.warmup_steps)
        self.last_event_seq = (
            None if self.last_event_seq is None else int(self.last_event_seq)
        )
        if self.global_step < 0:
            raise ValueError("global_step must be >= 0")
        if self.world_size < 1:
            raise ValueError("world_size must be >= 1")
        if self.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be >= 1")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")

        self.scheduler = normalize_scheduler(self.scheduler, warmup=self.warmup_steps)
        self.param_groups = normalize_groups(self.param_groups)

        # Repair a residue that already fills (or overfills) the accumulation
        # window by carrying completed optimizer updates into global_step.
        if self.micro_in_accum < 0:
            raise ValueError("micro_in_accum must be >= 0")
        carry, residue = divmod(self.micro_in_accum, self.grad_accum_steps)
        if carry:
            self.global_step += carry
        self.micro_in_accum = residue

    @property
    def group_fingerprint(self) -> str:
        return groups_fingerprint(self.param_groups)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "checkpoint_id": self.checkpoint_id,
            "global_step": self.global_step,
            "micro_in_accum": self.micro_in_accum,
            "rank": self.rank,
            "world_size": self.world_size,
            "grad_accum_steps": self.grad_accum_steps,
            "warmup_steps": self.warmup_steps,
            "scheduler": self.scheduler.to_dict(),
            "param_groups": [group.to_dict() for group in self.param_groups],
            "config_version": self.config_version,
            "last_event_seq": self.last_event_seq,
            "created_at": self.created_at,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Checkpoint":
        if not isinstance(data, dict):
            raise TypeError("Checkpoint.from_dict expects a dict")
        scheduler_data = data.get("scheduler")
        scheduler = (
            SchedulerSpec.from_dict(scheduler_data)
            if isinstance(scheduler_data, dict)
            else SchedulerSpec()
        )
        groups = normalize_groups(data.get("param_groups"))
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs: Dict[str, Any] = {}
        for key, value in data.items():
            if key not in known or key in ("scheduler", "param_groups"):
                continue
            kwargs[key] = value
        kwargs["scheduler"] = scheduler
        kwargs["param_groups"] = groups
        return cls(**kwargs)

    def save(self, path: Any) -> str:
        target = Path(path)
        if target.parent and not target.parent.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=False),
            encoding="utf-8",
        )
        return str(target)

    @classmethod
    def load(cls, path: Any) -> "Checkpoint":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
