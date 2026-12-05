import contextlib
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path

from lr_shard_validator import cli

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_SCENARIO = ROOT / "examples" / "scenario_restart.json"


class CliTests(unittest.TestCase):
    def test_demo_text_output_contains_findings(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = cli.main(["demo"])
        text = output.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("LR Shard Validator", text)
        self.assertIn("LOCAL_STEP_USED_AS_GLOBAL", text)
        self.assertIn("WARMUP_RESTARTED", text)
        self.assertIn("REBASE_GLOBAL_STEP", text)
        self.assertIn("healthy=False", text)

    def test_demo_json_output_is_valid_report(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = cli.main(["demo", "--json"])
        self.assertEqual(exit_code, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["resolved_global_step"], 500)
        self.assertEqual(payload["requested_step"], 0)
        self.assertEqual(len(payload["wrong_lrs"]), 2)
        self.assertIn("actions", payload)

    def test_validate_example_scenario_file(self):
        self.assertTrue(EXAMPLE_SCENARIO.exists())
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exit_code = cli.main(["validate", str(EXAMPLE_SCENARIO)])
        # The shipped scenario deliberately describes a broken restart.
        self.assertEqual(exit_code, 2)
        payload = json.loads(output.getvalue())
        self.assertFalse(payload["healthy"])
        self.assertEqual(payload["rank"], 0)
        self.assertEqual(payload["resolved_global_step"], 500)
        codes = [d["code"] for d in payload["drifts"]]
        self.assertIn("LOCAL_STEP_USED_AS_GLOBAL", codes)
        action_codes = [a["code"] for a in payload["actions"]]
        self.assertIn("REBASE_GLOBAL_STEP", action_codes)

    def test_validate_missing_file_raises_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            cli.main(["validate", str(ROOT / "does_not_exist.json")])

    def test_module_invocation_as_subprocess(self):
        result = subprocess.run(
            [sys.executable, "-m", "lr_shard_validator", "demo", "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["resolved_global_step"], 500)


if __name__ == "__main__":
    unittest.main()
