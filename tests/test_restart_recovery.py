import json
import unittest

from lr_shard_validator.engine import LrCoordinator, evaluate_step
from lr_shard_validator.events import RestartEvent
from lr_shard_validator.groups import ParamGroupSpec
from lr_shard_validator.model import ActionCode, DriftCode
from lr_shard_validator.schedules import SchedulerSpec, schedule_lr


WARMUP = 100
TOTAL = 1000
BASE_LR = 1e-3


def build_spec():
    return SchedulerSpec(
        kind="linear_decay", base_lr=BASE_LR, warmup_steps=WARMUP,
        total_steps=TOTAL, min_lr_ratio=0.0, version="sched-linear-v1",
    )


def build_groups():
    return [
        ParamGroupSpec("backbone", lr_scale=0.1),
        ParamGroupSpec("head", lr_scale=1.0),
    ]


def build_checkpoint(global_step=500, **overrides):
    params = dict(
        checkpoint_id="ckpt-step500",
        global_step=global_step,
        micro_in_accum=0,
        rank=0,
        world_size=4,
        grad_accum_steps=1,
        warmup_steps=WARMUP,
        scheduler=build_spec(),
        param_groups=build_groups(),
        config_version="cfg-v3",
        last_event_seq=0,
    )
    params.update(overrides)
    from lr_shard_validator.checkpoint import Checkpoint
    return Checkpoint(**params)


def restart_event(rank=0, local_step=0, seq=1, **overrides):
    params = dict(
        seq=seq, rank=rank, local_step=local_step,
        checkpoint_id="ckpt-step500", replay_micro=0,
        reason="node_reboot",
    )
    params.update(overrides)
    return RestartEvent(**params)


class RestartBugDetectionTests(unittest.TestCase):
    def setUp(self):
        self.spec = build_spec()
        self.groups = build_groups()
        self.ckpt = build_checkpoint()
        self.event = restart_event()

    def test_restart_local_step_zero_is_detected_as_global_step_bug(self):
        report = evaluate_step(
            rank=0, step=0, warmup=WARMUP, scheduler=self.spec,
            param_groups=self.groups, checkpoint=self.ckpt,
            restart_events=[self.event],
        )
        self.assertFalse(report.healthy)
        self.assertTrue(report.restarted)
        self.assertEqual(report.requested_step, 0)
        self.assertEqual(report.buggy_step, 0)
        self.assertEqual(report.resolved_global_step, 500)

    def test_unified_lr_follows_authoritative_global_step_not_local(self):
        report = evaluate_step(
            rank=0, step=0, warmup=WARMUP, scheduler=self.spec,
            param_groups=self.groups, checkpoint=self.ckpt,
            restart_events=[self.event],
        )
        expected_unified = schedule_lr(500, self.spec, WARMUP)
        self.assertAlmostEqual(report.unified_lr, expected_unified)
        # linear decay after warmup: factor = 1 - (500-100)/(1000-100) = 5/9
        self.assertAlmostEqual(report.unified_factor, 5.0 / 9.0, places=12)
        self.assertAlmostEqual(report.unified_lr, BASE_LR * 5.0 / 9.0)

    def test_wrong_lrs_are_computed_for_every_group_with_scales(self):
        report = evaluate_step(
            rank=0, step=0, warmup=WARMUP, scheduler=self.spec,
            param_groups=self.groups, checkpoint=self.ckpt,
            restart_events=[self.event],
        )
        wrong_by_group = {item.group: item for item in report.wrong_lrs}
        self.assertEqual(set(wrong_by_group), {"backbone", "head"})

        head = wrong_by_group["head"]
        self.assertEqual(head.reason, DriftCode.LOCAL_STEP_AS_GLOBAL)
        self.assertEqual(head.global_step, 500)
        self.assertEqual(head.step_used, 0)
        # correct head LR at global 500 with scale 1.0
        self.assertAlmostEqual(head.expected_lr, BASE_LR * 5.0 / 9.0)
        # buggy head LR at local step 0: warmup factor (0+1)/100 = 0.01
        self.assertAlmostEqual(head.actual_lr, BASE_LR * 0.01)

        backbone = wrong_by_group["backbone"]
        # intended scale 0.1 is preserved on BOTH sides
        self.assertAlmostEqual(backbone.expected_lr, BASE_LR * 5.0 / 9.0 * 0.1)
        self.assertAlmostEqual(backbone.actual_lr, BASE_LR * 0.01 * 0.1)

        self.assertAlmostEqual(report.expected_group_lrs["backbone"],
                               report.expected_group_lrs["head"] * 0.1)
        self.assertNotAlmostEqual(report.observed_group_lrs["head"],
                                 report.expected_group_lrs["head"])

    def test_warmup_restart_drift_emitted_when_global_past_warmup(self):
        report = evaluate_step(
            rank=0, step=0, warmup=WARMUP, scheduler=self.spec,
            param_groups=self.groups, checkpoint=self.ckpt,
            restart_events=[self.event],
        )
        codes = report.drift_codes
        self.assertIn(DriftCode.LOCAL_STEP_AS_GLOBAL, codes)
        self.assertIn(DriftCode.WARMUP_RESTARTED, codes)
        step_drift = next(d for d in report.drifts
                          if d.code == DriftCode.LOCAL_STEP_AS_GLOBAL)
        self.assertEqual(step_drift.severity, "high")
        self.assertEqual(step_drift.expected["global_step"], 500)
        self.assertEqual(step_drift.actual["local_step"], 0)

    def test_recovery_actions_prescribe_rebase_replay_and_recompute(self):
        report = evaluate_step(
            rank=0, step=0, warmup=WARMUP, scheduler=self.spec,
            param_groups=self.groups, checkpoint=self.ckpt,
            restart_events=[self.event],
        )
        codes = [action.code for action in report.actions]
        self.assertIn(ActionCode.REPLAY_EVENTS, codes)
        self.assertIn(ActionCode.REBASE_GLOBAL_STEP, codes)
        self.assertIn(ActionCode.RECOMPUTE_LR, codes)

        rebase = next(a for a in report.actions
                      if a.code == ActionCode.REBASE_GLOBAL_STEP)
        self.assertEqual(rebase.params["to_global_step"], 500)
        self.assertEqual(rebase.params["from_local_step"], 0)
        self.assertEqual(rebase.target_rank, 0)
        self.assertLess(rebase.priority,
                        next(a for a in report.actions
                             if a.code == ActionCode.RECOMPUTE_LR).priority)

    def test_report_is_json_serializable(self):
        report = evaluate_step(
            rank=0, step=0, warmup=WARMUP, scheduler=self.spec,
            param_groups=self.groups, checkpoint=self.ckpt,
            restart_events=[self.event],
        )
        payload = json.dumps(report.to_dict(), ensure_ascii=False)
        decoded = json.loads(payload)
        self.assertEqual(decoded["resolved_global_step"], 500)
        self.assertEqual(len(decoded["wrong_lrs"]), 2)
        self.assertTrue(any(d["code"] == "WARMUP_RESTARTED"
                            for d in decoded["drifts"]))

    def test_restart_still_inside_warmup_does_not_emit_warmup_restart_code(self):
        ckpt = build_checkpoint(global_step=50)
        report = evaluate_step(
            rank=0, step=0, warmup=WARMUP, scheduler=self.spec,
            param_groups=self.groups, checkpoint=ckpt,
            restart_events=[restart_event()],
        )
        codes = report.drift_codes
        self.assertIn(DriftCode.LOCAL_STEP_AS_GLOBAL, codes)
        self.assertNotIn(DriftCode.WARMUP_RESTARTED, codes)
        # correct curve at step 50 (still warming): factor 51/100
        self.assertAlmostEqual(report.unified_factor, 0.51)
        # buggy step 0 factor 0.01 -> still a wrong LR
        head_wrong = next(w for w in report.wrong_lrs if w.group == "head")
        self.assertAlmostEqual(head_wrong.expected_lr, BASE_LR * 0.51)
        self.assertAlmostEqual(head_wrong.actual_lr, BASE_LR * 0.01)

    def test_correctly_rebased_step_is_healthy_even_with_restart_history(self):
        report = evaluate_step(
            rank=0, step=500, warmup=WARMUP, scheduler=self.spec,
            param_groups=self.groups, checkpoint=self.ckpt,
            restart_events=[self.event],
        )
        self.assertTrue(report.healthy)
        self.assertEqual(report.wrong_lrs, [])
        self.assertNotIn(DriftCode.LOCAL_STEP_AS_GLOBAL, report.drift_codes)
        self.assertAlmostEqual(report.unified_lr, BASE_LR * 5.0 / 9.0)


class RecoveryLoopTests(unittest.TestCase):
    def test_coordinator_recover_then_reevaluate_is_healthy(self):
        coordinator = LrCoordinator(
            checkpoint=build_checkpoint(), scheduler=build_spec(), warmup=WARMUP,
        )
        coordinator.record_restart(rank=0, local_step=0)

        broken = coordinator.evaluate(rank=0, step=0, param_groups=build_groups())
        self.assertFalse(broken.healthy)

        outcome = coordinator.execute_recovery(broken)
        self.assertTrue(outcome.ok)
        applied_codes = {record.code for record in outcome.applied}
        self.assertIn(ActionCode.REBASE_GLOBAL_STEP, applied_codes)
        self.assertIn(ActionCode.REPLAY_EVENTS, applied_codes)
        self.assertIn(ActionCode.RECOMPUTE_LR, applied_codes)
        self.assertEqual(len(coordinator.recovery_log), len(broken.actions))

        canonical_groups = coordinator.replay().param_groups
        fixed = coordinator.evaluate(
            rank=0, step=broken.resolved_global_step, param_groups=canonical_groups,
        )
        self.assertTrue(fixed.healthy, msg=fixed.to_dict())
        self.assertEqual(fixed.wrong_lrs, [])
        self.assertAlmostEqual(fixed.unified_lr, broken.unified_lr)

    def test_recovery_with_manual_action_is_blocked(self):
        coordinator = LrCoordinator(checkpoint=build_checkpoint())
        report = evaluate_step(
            rank=0, step=0, warmup=WARMUP, scheduler=build_spec(),
            param_groups=build_groups(), checkpoint=build_checkpoint(),
            restart_events=[
                RestartEvent(seq=1, rank=0, local_step=0,
                             checkpoint_id="ckpt-WRONG"),
            ],
        )
        self.assertIn(ActionCode.RELOAD_CHECKPOINT,
                      [a.code for a in report.actions])
        reload_action = next(a for a in report.actions
                             if a.code == ActionCode.RELOAD_CHECKPOINT)
        self.assertFalse(reload_action.auto)
        outcome = coordinator.execute_recovery(report)
        self.assertFalse(outcome.ok)
        self.assertTrue(any(r.code == ActionCode.RELOAD_CHECKPOINT
                            and r.status == "requires_manual"
                            for r in outcome.blocked))


class PlainDictInputContractTests(unittest.TestCase):
    """The task contract: everything accepted as plain Python dicts/ints."""

    def test_full_dict_inputs_match_prompt_signature(self):
        scenario = {
            "rank": 7,
            "step": 0,
            "warmup": 5,
            "scheduler": {
                "kind": "cosine", "base_lr": 1e-3,
                "warmup_steps": 5, "total_steps": 50,
                "version": "sched-cos-v1",
            },
            "param_groups": [
                {"name": "backbone", "lr_scale": 0.1},
                {"name": "head", "lr_scale": 1.0},
            ],
            "checkpoint": {
                "checkpoint_id": "ck-dict",
                "global_step": 30,
                "world_size": 2,
                "grad_accum_steps": 2,
                "warmup_steps": 5,
                "scheduler": {
                    "kind": "cosine", "base_lr": 1e-3,
                    "warmup_steps": 5, "total_steps": 50,
                    "version": "sched-cos-v1",
                },
                "param_groups": [
                    {"name": "backbone", "lr_scale": 0.1},
                    {"name": "head", "lr_scale": 1.0},
                ],
                "config_version": "cfg-dict",
            },
            "restart_events": [
                {"kind": "restart", "seq": 1, "rank": 7, "local_step": 0,
                 "checkpoint_id": "ck-dict"},
            ],
        }
        report = evaluate_step(**scenario)
        self.assertEqual(report.rank, 7)
        self.assertEqual(report.resolved_global_step, 30)
        self.assertTrue(report.restarted)
        self.assertFalse(report.healthy)
        self.assertEqual(len(report.wrong_lrs), 2)
        self.assertIn(DriftCode.WARMUP_RESTARTED, report.drift_codes)
        json.dumps(report.to_dict())


if __name__ == "__main__":
    unittest.main()
