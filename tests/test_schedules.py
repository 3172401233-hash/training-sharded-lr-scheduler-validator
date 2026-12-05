import math
import unittest

from lr_shard_validator.schedules import (
    SchedulerSpec,
    normalize_scheduler,
    schedule_curve,
    schedule_factor,
    schedule_lr,
    warmup_factor,
)


class WarmupTests(unittest.TestCase):
    def test_linear_warmup_ramp_is_zero_based(self):
        spec = SchedulerSpec(kind="constant", base_lr=1.0, warmup_steps=4)
        factors = [schedule_factor(step, spec) for step in range(6)]
        self.assertAlmostEqual(factors[0], 0.25)
        self.assertAlmostEqual(factors[1], 0.5)
        self.assertAlmostEqual(factors[2], 0.75)
        self.assertAlmostEqual(factors[3], 1.0)
        self.assertAlmostEqual(factors[4], 1.0)
        self.assertAlmostEqual(factors[5], 1.0)

    def test_warmup_first_step_is_base_over_warmup(self):
        self.assertAlmostEqual(warmup_factor(0, 100), 0.01)
        self.assertAlmostEqual(warmup_factor(99, 100), 1.0)

    def test_zero_warmup_means_immediate_full_lr(self):
        spec = SchedulerSpec(kind="constant", base_lr=2e-3, warmup_steps=0)
        for step in range(5):
            self.assertAlmostEqual(schedule_factor(step, spec), 1.0)
            self.assertAlmostEqual(schedule_lr(step, spec), 2e-3)

    def test_warmup_override_argument_wins(self):
        spec = SchedulerSpec(kind="constant", base_lr=1.0, warmup_steps=0)
        self.assertAlmostEqual(schedule_factor(0, spec, warmup_steps=10), 0.1)
        normalized = normalize_scheduler(spec, warmup=10)
        self.assertEqual(normalized.warmup_steps, 10)
        self.assertEqual(spec.warmup_steps, 0, "original spec must not be mutated")


class DecayCurveTests(unittest.TestCase):
    def setUp(self):
        self.spec = SchedulerSpec(
            kind="linear_decay", base_lr=1e-3, warmup_steps=2,
            total_steps=10, min_lr_ratio=0.0,
        )

    def test_linear_decay_endpoints(self):
        self.assertAlmostEqual(schedule_factor(2, self.spec), 1.0)
        self.assertAlmostEqual(schedule_factor(9, self.spec), 0.125)
        self.assertAlmostEqual(schedule_factor(10, self.spec), 0.0)
        self.assertAlmostEqual(schedule_factor(100, self.spec), 0.0)

    def test_linear_decay_floor(self):
        floored = SchedulerSpec(
            kind="linear_decay", base_lr=1.0, warmup_steps=2,
            total_steps=10, min_lr_ratio=0.1,
        )
        self.assertAlmostEqual(schedule_factor(10, floored), 0.1)
        self.assertAlmostEqual(schedule_factor(50, floored), 0.1)

    def test_cosine_midpoint_and_endpoint(self):
        spec = SchedulerSpec(
            kind="cosine", base_lr=1.0, warmup_steps=2, total_steps=10,
        )
        self.assertAlmostEqual(schedule_factor(2, spec), 1.0)
        self.assertAlmostEqual(schedule_factor(6, spec), 0.5, places=12)
        self.assertAlmostEqual(schedule_factor(10, spec), 0.0, places=12)
        values = [schedule_factor(step, spec) for step in range(2, 11)]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_cosine_with_floor(self):
        spec = SchedulerSpec(
            kind="cosine", base_lr=1.0, warmup_steps=0, total_steps=4,
            min_lr_ratio=0.2,
        )
        self.assertAlmostEqual(schedule_factor(0, spec), 1.0)
        self.assertAlmostEqual(schedule_factor(4, spec), 0.2)

    def test_poly_curve(self):
        spec = SchedulerSpec(
            kind="poly", base_lr=1.0, warmup_steps=0, total_steps=4, power=2,
        )
        self.assertAlmostEqual(schedule_factor(0, spec), 1.0)
        self.assertAlmostEqual(schedule_factor(2, spec), 0.25)
        self.assertAlmostEqual(schedule_factor(3, spec), 0.0625)
        self.assertAlmostEqual(schedule_factor(4, spec), 0.0)

    def test_schedule_curve_length_and_values(self):
        curve = schedule_curve(self.spec, steps=range(4))
        self.assertEqual(len(curve), 4)
        # steps 0..3 with warmup=2: factors 0.5, 1.0, 1.0, 0.875
        self.assertAlmostEqual(curve[0], 5e-4)
        self.assertAlmostEqual(curve[1], 1e-3)
        self.assertAlmostEqual(curve[-1], 8.75e-4)


class NormalizeAndValidationTests(unittest.TestCase):
    def test_string_kind_and_aliases(self):
        self.assertEqual(normalize_scheduler("cosine").kind, "cosine")
        alias = normalize_scheduler("linear_warmup_cosine_decay", warmup=20)
        self.assertEqual(alias.kind, "cosine")
        self.assertEqual(alias.warmup_steps, 20)

    def test_dict_and_spec_inputs(self):
        from_dict = normalize_scheduler({"kind": "poly", "power": 3.0, "version": "v9"})
        self.assertEqual(from_dict.kind, "poly")
        self.assertEqual(from_dict.power, 3.0)
        self.assertEqual(from_dict.version, "v9")
        spec = SchedulerSpec(kind="constant", base_lr=5.0)
        self.assertIs(normalize_scheduler(spec), spec)

    def test_unknown_kind_rejected(self):
        with self.assertRaises(ValueError):
            normalize_scheduler("not-a-schedule")

    def test_invalid_parameters_rejected(self):
        with self.assertRaises(ValueError):
            SchedulerSpec(base_lr=0.0)
        with self.assertRaises(ValueError):
            SchedulerSpec(warmup_steps=-1)
        with self.assertRaises(ValueError):
            SchedulerSpec(min_lr_ratio=1.5)
        with self.assertRaises(ValueError):
            SchedulerSpec(power=0.0)

    def test_content_fingerprint_ignores_version(self):
        a = SchedulerSpec(kind="cosine", total_steps=100, version="v1")
        b = SchedulerSpec(kind="cosine", total_steps=100, version="v2")
        self.assertEqual(a.content_fingerprint(), b.content_fingerprint())
        c = SchedulerSpec(kind="cosine", total_steps=101, version="v2")
        self.assertNotEqual(a.content_fingerprint(), c.content_fingerprint())

    def test_math_cosine_matches_direct_formula(self):
        spec = SchedulerSpec(kind="cosine", total_steps=100, warmup_steps=10)
        step = 55
        progress = (step - 10) / 90.0
        expected = 0.5 * (1.0 + math.cos(math.pi * progress))
        self.assertAlmostEqual(schedule_factor(step, spec), expected)


if __name__ == "__main__":
    unittest.main()
