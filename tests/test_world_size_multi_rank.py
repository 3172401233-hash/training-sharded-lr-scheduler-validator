import json
import unittest

from lr_shard_validator.engine import evaluate_ranks, evaluate_step
from lr_shard_validator.events import RestartEvent, WorldSizeChangeEvent
from lr_shard_validator.groups import ParamGroupSpec
from lr_shard_validator.model import ActionCode, DriftCode, RankInput
from lr_shard_validator.schedules import SchedulerSpec, schedule_lr


def const_spec():
    return SchedulerSpec(kind="constant", base_lr=1e-3, version="sched-v1")


def cosine_spec():
    return SchedulerSpec(
        kind="cosine", base_lr=1e-3, warmup_steps=80,
        total_steps=800, version="sched-cos-v1",
    )


def groups(backbone_scale=0.1):
    return [
        ParamGroupSpec("backbone", lr_scale=backbone_scale),
        ParamGroupSpec("head", lr_scale=1.0),
    ]


class WorldSizeChangeTests(unittest.TestCase):
    def test_world_size_change_keeps_global_step_and_lr_continuous(self):
        from lr_shard_validator.checkpoint import Checkpoint
        ckpt = Checkpoint(
            checkpoint_id="ck-ws", global_step=300, world_size=8,
            grad_accum_steps=1, scheduler=const_spec(),
            param_groups=groups(), config_version="cfg-ws",
        )
        before = evaluate_step(
            rank=0, step=300, scheduler=const_spec(), param_groups=groups(),
            checkpoint=ckpt, world_size=8,
        )
        self.assertTrue(before.healthy)
        self.assertAlmostEqual(before.unified_lr, 1e-3)

        change = WorldSizeChangeEvent(seq=1, new_world_size=4,
                                      old_world_size=8, at_global_step=300)
        after = evaluate_step(
            rank=0, step=300, scheduler=const_spec(), param_groups=groups(),
            checkpoint=ckpt, events=[change], world_size=4,
        )
        self.assertTrue(after.healthy, msg=after.to_dict())
        self.assertEqual(after.world_size_expected, 4)
        self.assertEqual(after.resolved_global_step, 300)
        self.assertAlmostEqual(after.unified_lr, before.unified_lr)

    def test_stale_world_size_on_rank_flags_drift_and_reconcile_action(self):
        from lr_shard_validator.checkpoint import Checkpoint
        ckpt = Checkpoint(
            checkpoint_id="ck-ws", global_step=300, world_size=8,
            scheduler=const_spec(), param_groups=groups(),
        )
        change = WorldSizeChangeEvent(seq=1, new_world_size=4, old_world_size=8)
        report = evaluate_step(
            rank=2, step=300, scheduler=const_spec(), param_groups=groups(),
            checkpoint=ckpt, events=[change], world_size=8,
        )
        self.assertFalse(report.healthy)
        self.assertIn(DriftCode.WORLD_SIZE_STALE, report.drift_codes)
        action = next(a for a in report.actions
                      if a.code == ActionCode.RECONCILE_WORLD_SIZE)
        self.assertEqual(action.params["expected_world_size"], 4)
        self.assertEqual(action.params["observed_world_size"], 8)
        # LR itself is still the unified curve at step 300
        self.assertEqual(report.wrong_lrs, [])
        self.assertAlmostEqual(report.unified_lr, 1e-3)

    def test_unrelated_world_size_mismatch_without_change_event(self):
        from lr_shard_validator.checkpoint import Checkpoint
        ckpt = Checkpoint(
            checkpoint_id="ck-ws", global_step=10, world_size=4,
            scheduler=const_spec(), param_groups=groups(),
        )
        report = evaluate_step(
            rank=0, step=10, scheduler=const_spec(), param_groups=groups(),
            checkpoint=ckpt, world_size=8,
        )
        self.assertIn(DriftCode.WORLD_SIZE_MISMATCH, report.drift_codes)


class MultiRankDivergenceTests(unittest.TestCase):
    def setUp(self):
        from lr_shard_validator.checkpoint import Checkpoint
        self.spec = cosine_spec()
        self.ckpt = Checkpoint(
            checkpoint_id="ck-multi", global_step=400, world_size=4,
            grad_accum_steps=1, warmup_steps=80, scheduler=self.spec,
            param_groups=groups(), config_version="cfg-multi",
            last_event_seq=0,
        )
        self.restart = RestartEvent(
            seq=1, rank=0, local_step=0, checkpoint_id="ck-multi",
        )

    def _inputs(self):
        return [
            RankInput(rank=0, step=0, param_groups=groups()),               # restarted
            RankInput(rank=1, step=400, param_groups=groups(backbone_scale=0.05)),  # stale scale
            RankInput(rank=2, step=400, param_groups=groups()),             # healthy
            RankInput(rank=3, step=400, param_groups=groups()),             # healthy
        ]

    def test_all_ranks_share_same_unified_lr_despite_local_divergence(self):
        multi = evaluate_ranks(
            self._inputs(), checkpoint=self.ckpt, events=[self.restart],
            scheduler=self.spec, warmup=80,
        )
        expected_unified = schedule_lr(400, self.spec, 80)
        for report in multi.rank_reports:
            self.assertAlmostEqual(report.unified_lr, expected_unified)
        self.assertEqual(len(set(multi.unified_lr_by_rank.values())), 1)

    def test_divergent_ranks_are_restarted_and_stale_group_rank(self):
        multi = evaluate_ranks(
            self._inputs(), checkpoint=self.ckpt, events=[self.restart],
            scheduler=self.spec, warmup=80,
        )
        self.assertEqual(multi.divergent_ranks, [0, 1])
        self.assertFalse(multi.healthy)
        by_rank = {report.rank: report for report in multi.rank_reports}
        self.assertFalse(by_rank[0].healthy)
        self.assertFalse(by_rank[1].healthy)
        self.assertTrue(by_rank[2].healthy)
        self.assertTrue(by_rank[3].healthy)
        self.assertEqual({w.group for w in by_rank[0].wrong_lrs},
                         {"backbone", "head"})
        self.assertEqual([w.group for w in by_rank[1].wrong_lrs], ["backbone"])

    def test_group_divergence_matrix_detects_spread(self):
        multi = evaluate_ranks(
            self._inputs(), checkpoint=self.ckpt, events=[self.restart],
            scheduler=self.spec, warmup=80,
        )
        self.assertTrue(multi.group_divergence["head"]["divergent"])
        self.assertTrue(multi.group_divergence["backbone"]["divergent"])
        head = multi.group_divergence["head"]
        # rank 0 buggy head LR at local step 0 with warmup 80 -> base/80
        self.assertAlmostEqual(head["min_lr"], 1e-3 / 80)
        self.assertGreater(head["spread_rel"], 0.5)

    def test_broadcast_action_and_rank_divergence_drift(self):
        multi = evaluate_ranks(
            self._inputs(), checkpoint=self.ckpt, events=[self.restart],
            scheduler=self.spec, warmup=80,
        )
        codes = [action.code for action in multi.actions]
        self.assertIn(ActionCode.BROADCAST_UNIFIED_LR, codes)
        drift_codes = [issue.code for issue in multi.drifts]
        self.assertIn(DriftCode.RANK_LR_DIVERGENCE, drift_codes)
        broadcast = next(a for a in multi.actions
                         if a.code == ActionCode.BROADCAST_UNIFIED_LR)
        self.assertEqual(broadcast.params["divergent_ranks"], [0, 1])
        self.assertEqual(broadcast.params["global_step"], 400)

    def test_all_healthy_ranks_produce_identical_observed_lrs(self):
        healthy_inputs = [
            RankInput(rank=r, step=400, param_groups=groups()) for r in range(4)
        ]
        multi = evaluate_ranks(
            healthy_inputs, checkpoint=self.ckpt, scheduler=self.spec, warmup=80,
        )
        self.assertTrue(multi.healthy)
        self.assertEqual(multi.divergent_ranks, [])
        for name, info in multi.group_divergence.items():
            self.assertFalse(info["divergent"], msg=name)

    def test_multi_rank_report_json_serializable_with_dict_inputs(self):
        dict_inputs = [
            {"rank": 0, "step": 0, "param_groups": [
                {"name": "backbone", "lr_scale": 0.1},
                {"name": "head", "lr_scale": 1.0}]},
            {"rank": 1, "step": 400, "param_groups": [
                {"name": "backbone", "lr_scale": 0.1},
                {"name": "head", "lr_scale": 1.0}]},
        ]
        multi = evaluate_ranks(
            dict_inputs, checkpoint=self.ckpt,
            events=[{"kind": "restart", "seq": 1, "rank": 0, "local_step": 0,
                     "checkpoint_id": "ck-multi"}],
            scheduler=self.spec, warmup=80,
        )
        payload = json.dumps(multi.to_dict(), ensure_ascii=False)
        decoded = json.loads(payload)
        self.assertEqual(len(decoded["ranks"]), 2)
        self.assertEqual(decoded["divergent_ranks"], [0])


if __name__ == "__main__":
    unittest.main()
