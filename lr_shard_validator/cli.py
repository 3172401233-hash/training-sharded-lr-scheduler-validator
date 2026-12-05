"""Command line interface: run the built-in restart demo or validate JSON."""

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from .engine import evaluate_ranks, evaluate_step
from .model import MultiRankReport, LrReport


def build_demo_scenario() -> Dict[str, Any]:
    """Headline scenario: rank 0 restarts at global step 500 with local 0."""
    scheduler = {
        "kind": "linear_decay",
        "base_lr": 1e-3,
        "warmup_steps": 100,
        "total_steps": 1000,
        "min_lr_ratio": 0.0,
        "version": "sched-linear-v1",
    }
    groups = [
        {"name": "backbone", "lr_scale": 0.1},
        {"name": "head", "lr_scale": 1.0},
    ]
    checkpoint = {
        "checkpoint_id": "ckpt-step500",
        "global_step": 500,
        "micro_in_accum": 0,
        "rank": 0,
        "world_size": 4,
        "grad_accum_steps": 1,
        "warmup_steps": 100,
        "scheduler": scheduler,
        "param_groups": groups,
        "config_version": "cfg-v3",
        "last_event_seq": 0,
    }
    restart_event = {
        "kind": "restart",
        "seq": 1,
        "rank": 0,
        "local_step": 0,
        "checkpoint_id": "ckpt-step500",
        "replay_micro": 0,
        "reason": "node_reboot",
    }
    return {
        "rank": 0,
        "step": 0,
        "warmup": 100,
        "scheduler": scheduler,
        "param_groups": groups,
        "checkpoint": checkpoint,
        "restart_events": [restart_event],
    }


def run_demo() -> LrReport:
    scenario = build_demo_scenario()
    return evaluate_step(**scenario)


def format_text_report(report: LrReport) -> str:
    lines: List[str] = []
    lines.append("=== LR Shard Validator 演示：重启导致 local step 被当作 global step ===")
    lines.append(
        "rank=%s  请求 local step=%s  权威 global step=%s  restarted=%s"
        % (report.rank, report.requested_step, report.resolved_global_step,
           report.restarted)
    )
    lines.append(
        "统一 LR(global=%s, factor=%.6f) = %.10g"
        % (report.resolved_global_step, report.unified_factor, report.unified_lr)
    )
    lines.append("")
    lines.append("参数组 LR 对比（期望 = 统一曲线 × 组缩放）:")
    for view in report.group_views:
        expected = "None" if view.expected_lr is None else "%.10g" % view.expected_lr
        actual = "None" if view.actual_lr is None else "%.10g" % view.actual_lr
        flag = "OK " if view.matched else "WRONG"
        lines.append(
            "  [%s] %-10s scale=%.4g expected=%s actual=%s (%s)"
            % (flag, view.name, view.lr_scale, expected, actual,
               view.diff_kind or "match")
        )
    lines.append("")
    lines.append("错误 LR 条目: %d" % len(report.wrong_lrs))
    for wrong in report.wrong_lrs:
        lines.append(
            "  - group=%s reason=%s expected=%s actual=%s step_used=%s global=%s"
            % (wrong.group, wrong.reason, wrong.expected_lr, wrong.actual_lr,
               wrong.step_used, wrong.global_step)
        )
    lines.append("")
    lines.append("版本/状态漂移:")
    for issue in report.drifts:
        lines.append("  - [%s/%s] %s: %s"
                      % (issue.severity, issue.code, issue.component, issue.message))
    lines.append("")
    lines.append("恢复动作（按优先级）:")
    for action in report.actions:
        lines.append("  %d. %s [auto=%s] %s"
                      % (action.priority, action.code, action.auto, action.description))
    lines.append("")
    lines.append("healthy=%s" % report.healthy)
    return "\n".join(lines)


def load_scenario(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("scenario file must contain a JSON object")
    return data


def run_validate(data: Dict[str, Any]) -> Any:
    if "ranks" in data:
        shared = {
            "checkpoint": data.get("checkpoint"),
            "events": data.get("events") or data.get("restart_events"),
            "scheduler": data.get("scheduler"),
            "warmup": data.get("warmup"),
        }
        return evaluate_ranks(data["ranks"], **shared)
    return evaluate_step(
        rank=data["rank"],
        step=data["step"],
        warmup=data.get("warmup"),
        scheduler=data.get("scheduler"),
        param_groups=data.get("param_groups"),
        checkpoint=data.get("checkpoint"),
        restart_events=data.get("restart_events"),
        events=data.get("events"),
        world_size=data.get("world_size"),
        grad_accum_steps=data.get("grad_accum_steps"),
    )


def _print_json(payload: Any) -> None:
    if hasattr(payload, "to_dict"):
        payload = payload.to_dict()
    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2, sort_keys=False)
    sys.stdout.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lr_shard_validator",
        description="分片训练 LR schedule 一致性校验：重启、参数组缩放、累积与 world size 重放",
    )
    sub = parser.add_subparsers(dest="command")
    demo = sub.add_parser("demo", help="运行内置重启场景并输出报告")
    demo.add_argument("--json", action="store_true", help="输出 JSON 而非人类可读文本")
    validate = sub.add_parser("validate", help="校验 JSON 场景文件")
    validate.add_argument("scenario", help="场景 JSON 路径")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        report = run_demo()
        if args.json:
            _print_json(report)
        else:
            sys.stdout.write(format_text_report(report) + "\n")
        # The demo is a self-contained showcase of a detected fault; it is
        # not a CI gate, so it always exits successfully.
        return 0
    if args.command == "validate":
        data = load_scenario(args.scenario)
        result = run_validate(data)
        _print_json(result)
        if isinstance(result, MultiRankReport):
            return 0 if result.healthy else 2
        return 0 if result.healthy else 2
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
