import unittest

from lr_shard_validator.groups import (
    ParamGroupSpec,
    compute_group_lr,
    diff_groups,
    groups_fingerprint,
    normalize_groups,
)
from lr_shard_validator.schedules import SchedulerSpec


class NormalizeGroupsTests(unittest.TestCase):
    def test_none_defaults_to_single_group(self):
        groups = normalize_groups(None)
        self.assertEqual([g.name for g in groups], ["default"])

    def test_accepts_dicts_tuples_and_specs(self):
        groups = normalize_groups([
            {"name": "backbone", "lr_scale": 0.1},
            ("head", 1.0),
            ("bias", 0.5, 2e-4),
            ParamGroupSpec("norm", lr_scale=0.0),
        ])
        self.assertEqual([g.name for g in groups],
                         ["backbone", "head", "bias", "norm"])
        self.assertAlmostEqual(groups[0].lr_scale, 0.1)
        self.assertAlmostEqual(groups[2].base_lr, 2e-4)
        self.assertAlmostEqual(groups[3].lr_scale, 0.0)

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            normalize_groups([{"name": "a"}, {"name": "a"}])

    def test_empty_list_rejected(self):
        with self.assertRaises(ValueError):
            normalize_groups([])

    def test_bad_scale_rejected(self):
        with self.assertRaises(ValueError):
            ParamGroupSpec("x", lr_scale=-0.1)


class FingerprintTests(unittest.TestCase):
    def test_order_independent(self):
        first = normalize_groups([
            {"name": "backbone", "lr_scale": 0.1},
            {"name": "head", "lr_scale": 1.0},
        ])
        second = normalize_groups([
            {"name": "head", "lr_scale": 1.0},
            {"name": "backbone", "lr_scale": 0.1},
        ])
        self.assertEqual(groups_fingerprint(first), groups_fingerprint(second))

    def test_scale_and_base_change_fingerprint(self):
        base = normalize_groups([{"name": "a", "lr_scale": 1.0}])
        rescaled = normalize_groups([{"name": "a", "lr_scale": 0.2}])
        overridden = normalize_groups([{"name": "a", "lr_scale": 1.0,
                                        "base_lr": 3e-4}])
        self.assertNotEqual(groups_fingerprint(base), groups_fingerprint(rescaled))
        self.assertNotEqual(groups_fingerprint(base), groups_fingerprint(overridden))


class GroupLrTests(unittest.TestCase):
    def test_scale_multiplies_canonical_curve(self):
        spec = SchedulerSpec(kind="constant", base_lr=1e-3, warmup_steps=10)
        backbone = ParamGroupSpec("backbone", lr_scale=0.1)
        head = ParamGroupSpec("head", lr_scale=1.0)
        # step 0 with warmup 10 -> factor 0.1
        self.assertAlmostEqual(compute_group_lr(backbone, 0, spec), 1e-3 * 0.1 * 0.1)
        self.assertAlmostEqual(compute_group_lr(head, 0, spec), 1e-3 * 0.1)
        # after warmup -> factor 1
        self.assertAlmostEqual(compute_group_lr(backbone, 10, spec), 1e-4)
        self.assertAlmostEqual(compute_group_lr(head, 10, spec), 1e-3)

    def test_group_base_lr_override(self):
        spec = SchedulerSpec(kind="constant", base_lr=1e-3)
        group = ParamGroupSpec("special", lr_scale=0.5, base_lr=2e-3)
        self.assertAlmostEqual(compute_group_lr(group, 5, spec), 2e-3 * 0.5)


class DiffGroupsTests(unittest.TestCase):
    def test_missing_extra_and_scale(self):
        expected = normalize_groups([
            {"name": "backbone", "lr_scale": 0.1},
            {"name": "head", "lr_scale": 1.0},
        ])
        actual = normalize_groups([
            {"name": "backbone", "lr_scale": 0.2},
            {"name": "extra", "lr_scale": 1.0},
        ])
        diffs = diff_groups(expected, actual)
        kinds = {(d.name, d.kind) for d in diffs}
        self.assertIn(("backbone", "scale_mismatch"), kinds)
        self.assertIn(("head", "missing_on_rank"), kinds)
        self.assertIn(("extra", "extra_on_rank"), kinds)

    def test_identical_groups_no_diffs(self):
        groups = normalize_groups([{"name": "a", "lr_scale": 0.25},
                                   {"name": "b", "lr_scale": 1.0}])
        self.assertEqual(diff_groups(groups, [g for g in groups]), [])


if __name__ == "__main__":
    unittest.main()
