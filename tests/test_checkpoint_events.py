import json
import tempfile
import unittest
from pathlib import Path

from lr_shard_validator.checkpoint import Checkpoint
from lr_shard_validator.events import (
    MicroBatchEvent,
    OptimizerStepEvent,
    ParamGroupChangeEvent,
    RestartEvent,
    WorldSizeChangeEvent,
    event_from_dict,
    parse_events,
)
from lr_shard_validator.groups import ParamGroupSpec, groups_fingerprint
from lr_shard_validator.model import DriftCode
from lr_shard_validator.schedules import SchedulerSpec
from lr_shard_validator.engine import evaluate_step, replay_events


def make_checkpoint(**overrides):
    params = dict(
        checkpoint_id="ckpt-test",
        global_step=10,
        micro_in_accum=0,
        world_size=4,
        grad_accum_steps=4,
        warmup_steps=0,
        scheduler=SchedulerSpec(kind="constant", base_lr=1e-3, version="sched-v1"),
        param_groups=[ParamGroupSpec("backbone", 0.1), ParamGroupSpec("head", 1.0)],
        config_version="cfg-1",
        last_event_seq=0,
    )
    params.update(overrides)
    return Checkpoint(**params)


class CheckpointSerializationTests(unittest.TestCase):
    def test_dict_round_trip_preserves_state(self):
        ckpt = make_checkpoint()
        restored = Checkpoint.from_dict(ckpt.to_dict())
        self.assertEqual(restored.to_dict(), ckpt.to_dict())
        self.assertEqual(restored.group_fingerprint, ckpt.group_fingerprint)
        self.assertEqual(restored.scheduler.kind, "constant")
        self.assertEqual(restored.param_groups[0].name, "backbone")

    def test_json_file_save_load(self):
        ckpt = make_checkpoint(config_version="cfg-file")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "ckpt.json"
            returned = ckpt.save(path)
            self.assertEqual(returned, str(path))
            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["config_version"], "cfg-file")
            loaded = Checkpoint.load(path)
            self.assertEqual(loaded.global_step, 10)
            self.assertEqual(loaded.config_version, "cfg-file")

    def test_accum_residue_overflow_is_carried_into_global_step(self):
        ckpt = Checkpoint(
            checkpoint_id="ck", global_step=5, micro_in_accum=6,
            grad_accum_steps=4,
        )
        self.assertEqual(ckpt.global_step, 6)
        self.assertEqual(ckpt.micro_in_accum, 2)

    def test_invalid_checkpoint_rejected(self):
        with self.assertRaises(ValueError):
            Checkpoint(checkpoint_id="")
        with self.assertRaises(ValueError):
            Checkpoint(world_size=0)
        with self.assertRaises(ValueError):
            Checkpoint(grad_accum_steps=0)


class ReplayAccumulationTests(unittest.TestCase):
    def test_four_micro_batches_per_optimizer_step(self):
        ckpt = make_checkpoint(global_step=10, micro_in_accum=0,
                               grad_accum_steps=4)
        events = [MicroBatchEvent(seq=i) for i in range(1, 5)]
        result = replay_events(ckpt, events)
        self.assertEqual(result.global_step, 11)
        self.assertEqual(result.micro_in_accum, 0)
        self.assertEqual(result.replayed_micro, 4)
        self.assertEqual(result.advanced_optimizer_steps, 1)

    def test_partial_accumulation_does_not_advance_step(self):
        ckpt = make_checkpoint(global_step=10, grad_accum_steps=4)
        result = replay_events(ckpt, [MicroBatchEvent(seq=i) for i in range(1, 6)])
        self.assertEqual(result.global_step, 11)
        self.assertEqual(result.micro_in_accum, 1)

    def test_eight_micro_batches_advance_two_steps(self):
        ckpt = make_checkpoint(global_step=10, grad_accum_steps=4)
        result = replay_events(ckpt, [MicroBatchEvent(seq=i) for i in range(1, 9)])
        self.assertEqual(result.global_step, 12)
        self.assertEqual(result.advanced_optimizer_steps, 2)

    def test_restart_replay_micro_advances_accumulation(self):
        ckpt = make_checkpoint(global_step=10, grad_accum_steps=4)
        event = RestartEvent(seq=1, rank=0, local_step=0,
                             checkpoint_id="ckpt-test", replay_micro=8)
        result = replay_events(ckpt, [event])
        self.assertEqual(result.global_step, 12)
        self.assertEqual(result.advanced_optimizer_steps, 2)
        self.assertIn(0, result.restarts)

    def test_duplicate_seq_is_idempotent(self):
        ckpt = make_checkpoint(global_step=10, grad_accum_steps=4)
        events = [MicroBatchEvent(seq=1), MicroBatchEvent(seq=1),
                  MicroBatchEvent(seq=2)]
        result = replay_events(ckpt, events)
        self.assertEqual(result.applied_seqs, [1, 2])
        self.assertEqual(result.duplicate_seqs, [1])
        self.assertEqual(result.replayed_micro, 2)
        self.assertEqual(result.global_step, 10)
        codes = [issue.code for issue in result.conflicts]
        self.assertIn(DriftCode.REPLAY_DUPLICATE_EVENT, codes)

    def test_seq_gap_recorded_as_high_conflict(self):
        ckpt = make_checkpoint(last_event_seq=10)
        result = replay_events(ckpt, [MicroBatchEvent(seq=12)])
        codes = [issue.code for issue in result.conflicts]
        self.assertIn(DriftCode.REPLAY_SEQ_GAP, codes)
        gap = [i for i in result.conflicts
               if i.code == DriftCode.REPLAY_SEQ_GAP][0]
        self.assertEqual(gap.severity, "high")

    def test_world_size_change_updates_authoritative_state(self):
        ckpt = make_checkpoint(world_size=8)
        event = WorldSizeChangeEvent(seq=1, new_world_size=4, old_world_size=8,
                                     at_global_step=10)
        result = replay_events(ckpt, [event])
        self.assertEqual(result.world_size, 4)
        self.assertEqual(result.global_step, 10, "topology change must not reset step")

    def test_param_group_change_updates_groups_and_version(self):
        ckpt = make_checkpoint(config_version="cfg-1")
        new_groups = [ParamGroupSpec("backbone", 0.2),
                     ParamGroupSpec("embedding", 0.05),
                     ParamGroupSpec("head", 1.0)]
        event = ParamGroupChangeEvent(seq=1, param_groups=new_groups,
                                      config_version="cfg-2")
        result = replay_events(ckpt, [event])
        self.assertEqual(result.config_version, "cfg-2")
        self.assertEqual(result.group_fingerprint, groups_fingerprint(new_groups))
        self.assertEqual([g.name for g in result.param_groups],
                         ["backbone", "embedding", "head"])

    def test_restart_wrong_checkpoint_id_conflict(self):
        ckpt = make_checkpoint(checkpoint_id="ckpt-A")
        event = RestartEvent(seq=1, rank=3, local_step=0,
                             checkpoint_id="ckpt-STALE")
        result = replay_events(ckpt, [event])
        codes = [issue.code for issue in result.conflicts]
        self.assertIn(DriftCode.CHECKPOINT_ID_MISMATCH, codes)

    def test_optimizer_step_event_sets_step(self):
        ckpt = make_checkpoint(global_step=10)
        result = replay_events(ckpt, [OptimizerStepEvent(seq=1, global_step=11)])
        self.assertEqual(result.global_step, 11)
        self.assertEqual(result.micro_in_accum, 0)


class EventParsingTests(unittest.TestCase):
    def test_all_event_types_round_trip_through_dict(self):
        events = [
            MicroBatchEvent(seq=1, rank=0, micro_id="m-1"),
            OptimizerStepEvent(seq=2, global_step=5),
            RestartEvent(seq=3, rank=1, local_step=0, checkpoint_id="c",
                         replay_micro=2, restored_config_version="v1"),
            WorldSizeChangeEvent(seq=4, new_world_size=2, old_world_size=4),
            ParamGroupChangeEvent(seq=5,
                                  param_groups=[{"name": "a", "lr_scale": 0.5}],
                                  config_version="cfg-x"),
        ]
        for event in events:
            parsed = event_from_dict(event.to_dict())
            self.assertEqual(parsed.to_dict(), event.to_dict())

    def test_parse_events_accepts_mixed_objects_and_dicts(self):
        parsed = parse_events([
            {"kind": "restart", "seq": 1, "rank": 0, "local_step": 0},
            MicroBatchEvent(seq=2),
        ])
        self.assertEqual(len(parsed), 2)
        self.assertIsInstance(parsed[0], RestartEvent)
        self.assertIsInstance(parsed[1], MicroBatchEvent)

    def test_unknown_event_kind_raises(self):
        with self.assertRaises(ValueError):
            event_from_dict({"kind": "bogus", "seq": 1})


class AccumulationEvaluationTests(unittest.TestCase):
    """LR moves only on optimizer steps, never on individual micro-batches."""

    def _ckpt(self):
        return Checkpoint(
            checkpoint_id="ck-accum", global_step=10, micro_in_accum=0,
            grad_accum_steps=4,
            scheduler=SchedulerSpec(kind="linear_decay", base_lr=1e-3,
                                    warmup_steps=0, total_steps=100),
            param_groups=[ParamGroupSpec("g", 1.0)],
        )

    def test_partial_accumulation_keeps_same_optimizer_lr(self):
        ckpt = self._ckpt()
        events = [MicroBatchEvent(seq=1), MicroBatchEvent(seq=2)]
        report = evaluate_step(
            rank=0, step=10, scheduler=ckpt.scheduler,
            param_groups=ckpt.param_groups, checkpoint=ckpt, events=events,
        )
        self.assertEqual(report.resolved_global_step, 10)
        self.assertEqual(report.replay_summary["micro_in_accum"], 2)
        self.assertAlmostEqual(report.unified_lr, 9e-4)
        self.assertTrue(report.healthy, msg=report.to_dict())

    def test_full_accumulation_window_advances_lr(self):
        ckpt = self._ckpt()
        events = [MicroBatchEvent(seq=i) for i in range(1, 5)]
        report = evaluate_step(
            rank=0, step=11, scheduler=ckpt.scheduler,
            param_groups=ckpt.param_groups, checkpoint=ckpt, events=events,
        )
        self.assertEqual(report.resolved_global_step, 11)
        self.assertEqual(report.advanced_optimizer_steps, 1)
        self.assertAlmostEqual(report.unified_lr, 8.9e-4)
        self.assertTrue(report.healthy, msg=report.to_dict())


if __name__ == "__main__":
    unittest.main()
