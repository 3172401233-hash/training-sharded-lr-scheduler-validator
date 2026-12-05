import json
import unittest

from lr_shard_validator.engine import LrCoordinator, evaluate_step
from lr_shard_validator.events import ParamGroupChangeEvent
from lr_shard_validator.groups import ParamGroupSpec, groups_fingerprint
from lr_shard_validator.model import ActionCode, DriftCode
from lr_shard_validator.schedules import SchedulerSpec


WARMUP = 50


def spec():
    return SchedulerSpec(
        kind="cosine", base_lr=1e-3, warmup_steps=WARMUP,
        total_steps=400, version="sched-cos-v1",
    )


def old_groups():
    return [
        ParamGroupSpec("backbone", lr_scale=0.1),
        ParamGroupSpec("head", lr_scale=1.0),
    ]


def new_groups():
    return [
        ParamGroupSpec("backbone", lr_scale=0.2),
        ParamGroupSpec("embedding", lr_scale=0.05),
        ParamGroupSpec("head", lr_scale=1.0),
    ]


def checkpoint(groups=None, config_version="cfg-v1", global_step=200):
    from lr_shard_validator.checkpoint import Checkpoint
    return Checkpoint(
        checkpoint_id="ck-groups",
        global_step=global_step,
        world_size=4,
        grad_accum_steps=1,
        warmup_steps=WARMUP,
        scheduler=spec(),
        param_groups=groups if groups is not None else old_groups(),
        config_version=config_version,
    )


class ParamGroupChangeDetectionTests(unittest.TestCase):
    def test_legitimate_different_scales_are_expected_not_errors(self):
        ckpt = checkpoint()
        report = evaluate_step(
            rank=1, step=200, warmup=WARMUP, scheduler=spec(),
            param_groups=old_groups(), checkpoint=ckpt,
        )
        self.assertTrue(report.healthy, msg=report.to_dict())
        self.assertEqual(report.wrong_lrs, [])
        # scales differ by design -> per-group LRs differ deterministically
        self.assertAlmostEqual(
            report.expected_group_lrs["backbone"],
            report.expected_group_lrs["head"] * 0.1,
        )
        self.assertNotAlmostEqual(
            report.expected_group_lrs["backbone"],
            report.expected_group_lrs["head"],
        )

    def test_stale_rank_after_group_change_flags_drift_and_wrong_lrs(self):
        ckpt = checkpoint(groups=old_groups(), config_version="cfg-v1")
        change = ParamGroupChangeEvent(
            seq=10, param_groups=new_groups(), config_version="cfg-v2",
            reason="add_embedding_and_rescale_backbone",
        )
        report = evaluate_step(
            rank=1, step=200, warmup=WARMUP, scheduler=spec(),
            param_groups=old_groups(), checkpoint=ckpt, events=[change],
        )
        self.assertFalse(report.healthy)
        self.assertEqual(report.config_version, "cfg-v2")
        self.assertEqual(report.resolved_global_step, 200)

        codes = report.drift_codes
        self.assertIn(DriftCode.GROUP_FINGERPRINT_DRIFT, codes)
        self.assertIn(DriftCode.GROUP_MISSING, codes)
        self.assertIn(DriftCode.GROUP_SCALE_DRIFT, codes)

        wrong = {item.group: item for item in report.wrong_lrs}
        # backbone scale changed 0.1 -> 0.2 at the SAME global step:
        # the rank's LR is exactly half of the unified group LR.
        self.assertIn("backbone", wrong)
        self.assertEqual(wrong["backbone"].reason, DriftCode.GROUP_SCALE_DRIFT)
        self.assertAlmostEqual(wrong["backbone"].actual_lr,
                              wrong["backbone"].expected_lr * 0.5)
        # new embedding group is missing on the stale rank
        self.assertIn("embedding", wrong)
        self.assertIsNone(wrong["embedding"].actual_lr)
        self.assertEqual(wrong["embedding"].reason, DriftCode.GROUP_MISSING)
        # head scale unchanged and step aligned -> no wrong entry
        self.assertNotIn("head", wrong)

        resync = next(a for a in report.actions
                      if a.code == ActionCode.RESYNC_PARAM_GROUPS)
        self.assertEqual(resync.params["group_fingerprint"],
                         groups_fingerprint(new_groups()))
        self.assertEqual(resync.params["config_version"], "cfg-v2")
        synced_names = [g["name"] for g in resync.params["groups"]]
        self.assertEqual(synced_names, ["backbone", "embedding", "head"])

        payload = json.dumps(report.to_dict(), ensure_ascii=False)
        self.assertIn("PARAM_GROUP_FINGERPRINT_DRIFT", payload)

    def test_resync_to_new_groups_makes_rank_healthy(self):
        ckpt = checkpoint(groups=old_groups(), config_version="cfg-v1")
        change = ParamGroupChangeEvent(seq=10, param_groups=new_groups(),
                                      config_version="cfg-v2")
        broken = evaluate_step(
            rank=1, step=200, warmup=WARMUP, scheduler=spec(),
            param_groups=old_groups(), checkpoint=ckpt, events=[change],
        )
        self.assertFalse(broken.healthy)

        resynced = evaluate_step(
            rank=1, step=200, warmup=WARMUP, scheduler=spec(),
            param_groups=new_groups(), checkpoint=ckpt, events=[change],
        )
        self.assertTrue(resynced.healthy, msg=resynced.to_dict())
        self.assertEqual(resynced.wrong_lrs, [])
        self.assertEqual(resynced.group_views and
                         all(view.matched for view in resynced.group_views), True)

    def test_extra_group_on_rank_is_reported(self):
        ckpt = checkpoint(groups=old_groups())
        rogue = old_groups() + [ParamGroupSpec("experimental", lr_scale=0.9)]
        report = evaluate_step(
            rank=2, step=200, warmup=WARMUP, scheduler=spec(),
            param_groups=rogue, checkpoint=ckpt,
        )
        self.assertIn(DriftCode.GROUP_EXTRA, report.drift_codes)
        extra = next(w for w in report.wrong_lrs if w.group == "experimental")
        self.assertIsNone(extra.expected_lr)
        self.assertIsNotNone(extra.actual_lr)
        self.assertIn(ActionCode.RESYNC_PARAM_GROUPS,
                      [a.code for a in report.actions])


class CoordinatorGroupChangeFlowTests(unittest.TestCase):
    def test_coordinator_change_event_then_evaluate_and_recover(self):
        coordinator = LrCoordinator(
            checkpoint=checkpoint(), scheduler=spec(), warmup=WARMUP,
        )
        coordinator.change_param_groups(new_groups(), config_version="cfg-v2")
        self.assertEqual(coordinator.replay().config_version, "cfg-v2")

        stale_report = coordinator.evaluate(rank=3, step=200,
                                            param_groups=old_groups())
        self.assertFalse(stale_report.healthy)
        outcome = coordinator.execute_recovery(stale_report)
        self.assertTrue(outcome.ok)
        self.assertIn("3", outcome.synced_rank_fingerprints)
        self.assertEqual(outcome.synced_rank_fingerprints["3"],
                         groups_fingerprint(new_groups()))

        fixed = coordinator.evaluate(
            rank=3, step=200, param_groups=coordinator.replay().param_groups,
        )
        self.assertTrue(fixed.healthy, msg=fixed.to_dict())

    def test_group_change_does_not_reset_global_step(self):
        coordinator = LrCoordinator(checkpoint=checkpoint(global_step=200),
                                    scheduler=spec(), warmup=WARMUP)
        before = coordinator.evaluate(rank=0, step=200, param_groups=old_groups())
        coordinator.change_param_groups(new_groups(), config_version="cfg-v2")
        after_canonical = coordinator.evaluate(
            rank=0, step=200, param_groups=coordinator.replay().param_groups,
        )
        self.assertEqual(after_canonical.resolved_global_step, 200)
        self.assertAlmostEqual(after_canonical.unified_lr, before.unified_lr)


if __name__ == "__main__":
    unittest.main()
