"""Replayable training events: restarts, micro-batches and topology/config changes."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from .groups import ParamGroupSpec, normalize_groups


@dataclass
class MicroBatchEvent:
    """One micro-batch consumed by the training job (global, not per rank).

    Gradient accumulation advances the optimizer step only every
    ``grad_accum_steps`` such events.
    """

    seq: int
    rank: Optional[int] = None
    micro_id: Optional[str] = None
    kind: str = "micro_batch"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "seq": self.seq,
            "rank": self.rank,
            "micro_id": self.micro_id,
        }


@dataclass
class OptimizerStepEvent:
    """Explicit optimizer update with the authoritative resulting global step."""

    seq: int
    global_step: int
    rank: Optional[int] = None
    kind: str = "optimizer_step"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "seq": self.seq,
            "global_step": self.global_step,
            "rank": self.rank,
        }


@dataclass
class RestartEvent:
    """A worker (rank) restarted.

    ``local_step`` is the counter the restarted worker would naively feed
    to the LR scheduler -- the exact value that must not be treated as the
    global step.  ``replay_micro`` optionally records micro-batches the
    restarted worker replayed while catching up.
    """

    seq: int
    rank: int
    local_step: int
    checkpoint_id: Optional[str] = None
    replay_micro: int = 0
    restored_config_version: Optional[str] = None
    reason: str = "worker_restart"
    kind: str = "restart"

    def __post_init__(self) -> None:
        self.seq = int(self.seq)
        self.rank = int(self.rank)
        self.local_step = int(self.local_step)
        self.replay_micro = int(self.replay_micro)
        if self.local_step < 0:
            raise ValueError("restart local_step must be >= 0")
        if self.replay_micro < 0:
            raise ValueError("replay_micro must be >= 0")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "seq": self.seq,
            "rank": self.rank,
            "local_step": self.local_step,
            "checkpoint_id": self.checkpoint_id,
            "replay_micro": self.replay_micro,
            "restored_config_version": self.restored_config_version,
            "reason": self.reason,
        }


@dataclass
class WorldSizeChangeEvent:
    """World/topology change (node failure or elastic scaling)."""

    seq: int
    new_world_size: int
    old_world_size: Optional[int] = None
    at_global_step: Optional[int] = None
    reason: str = "world_size_change"
    kind: str = "world_size_change"

    def __post_init__(self) -> None:
        self.seq = int(self.seq)
        self.new_world_size = int(self.new_world_size)
        self.old_world_size = (
            None if self.old_world_size is None else int(self.old_world_size)
        )
        if self.new_world_size < 1:
            raise ValueError("new_world_size must be >= 1")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "seq": self.seq,
            "new_world_size": self.new_world_size,
            "old_world_size": self.old_world_size,
            "at_global_step": self.at_global_step,
            "reason": self.reason,
        }


@dataclass
class ParamGroupChangeEvent:
    """Authoritative parameter-group configuration change."""

    seq: int
    param_groups: List[ParamGroupSpec] = field(default_factory=list)
    config_version: Optional[str] = None
    reason: str = "param_group_change"
    kind: str = "param_group_change"

    def __post_init__(self) -> None:
        self.seq = int(self.seq)
        self.param_groups = normalize_groups(self.param_groups)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "seq": self.seq,
            "param_groups": [group.to_dict() for group in self.param_groups],
            "config_version": self.config_version,
            "reason": self.reason,
        }


TrainingEvent = Union[
    MicroBatchEvent,
    OptimizerStepEvent,
    RestartEvent,
    WorldSizeChangeEvent,
    ParamGroupChangeEvent,
]


_EVENT_TYPES = {
    "micro_batch": MicroBatchEvent,
    "micro": MicroBatchEvent,
    "MicroBatchEvent": MicroBatchEvent,
    "optimizer_step": OptimizerStepEvent,
    "optimizer": OptimizerStepEvent,
    "OptimizerStepEvent": OptimizerStepEvent,
    "restart": RestartEvent,
    "RestartEvent": RestartEvent,
    "restart_event": RestartEvent,
    "world_size_change": WorldSizeChangeEvent,
    "world_size": WorldSizeChangeEvent,
    "WorldSizeChangeEvent": WorldSizeChangeEvent,
    "param_group_change": ParamGroupChangeEvent,
    "param_groups_change": ParamGroupChangeEvent,
    "ParamGroupChangeEvent": ParamGroupChangeEvent,
}


def event_from_dict(data: Dict[str, Any]) -> TrainingEvent:
    """Parse one event from a JSON-friendly dict."""
    if not isinstance(data, dict):
        raise TypeError("event must be a dict, got %r" % type(data).__name__)
    kind = data.get("kind") or data.get("event") or data.get("type")
    if kind is None:
        raise ValueError("event dict missing 'kind'/'event'/'type': %r" % data)
    cls = _EVENT_TYPES.get(str(kind))
    if cls is None:
        raise ValueError("unknown event kind %r" % kind)
    payload = {key: value for key, value in data.items() if key not in ("event", "type")}
    return cls(**payload)


def parse_events(items: Optional[List[Any]]) -> List[TrainingEvent]:
    """Coerce a mixed list of event objects/dicts into event objects."""
    if not items:
        return []
    events: List[TrainingEvent] = []
    for item in items:
        if isinstance(
            item,
            (
                MicroBatchEvent,
                OptimizerStepEvent,
                RestartEvent,
                WorldSizeChangeEvent,
                ParamGroupChangeEvent,
            ),
        ):
            events.append(item)
        elif isinstance(item, dict):
            events.append(event_from_dict(item))
        else:
            raise TypeError("unsupported event: %r" % type(item).__name__)
    return events
