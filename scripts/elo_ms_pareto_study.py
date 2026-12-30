"""Run and validate the native compute-budget Elo/ms Pareto study.

Delegates simulation, deadline enforcement, Bradley-Terry MLE, bootstrap 95%
Elo confidence intervals, and latency-budget selection to the native C++20
binary (narcade_elo_pareto), then enriches the JSON output with host CPU and
git commit metadata and writes deterministic JSON and Markdown reports.

Usage:
    python scripts/elo_ms_pareto_study.py
    python scripts/elo_ms_pareto_study.py --episodes 12 --budgets 0.1,0.5,1.0,2.0
    python scripts/elo_ms_pareto_study.py --deterministic-only --episodes 4
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_RUNS = os.path.join(_ROOT, "runs")

REQUIRED_SCHEMA = "elo-ms-pareto-v1"
REQUIRED_TOP_KEYS = (
    "schema",
    "hardware",
    "config",
    "totals",
    "arms",
    "pareto_frontier",
    "budget_selections",
)
REQUIRED_ARM_KEYS = (
    "id",
    "kind",
    "budget_ms",
    "episodes",
    "wins",
    "draws",
    "losses",
    "bt_elo",
    "bt_elo_ci_low",
    "bt_elo_ci_high",
    "elo_per_ms",
    "mean_score",
    "decisions",
    "mean_decision_ms",
    "p95_decision_ms",
    "simulations_per_decision",
    "deadline_hit_rate",
    "on_pareto_frontier",
)


def find_native_binary(explicit_path: str | None = None) -> str:
    """Locate the compiled narcade_elo_pareto executable."""
    if explicit_path:
        if not os.path.isfile(explicit_path):
            raise FileNotFoundError(f"native binary not found: {explicit_path}")
        return explicit_path

    candidates = [
        os.path.join(_ROOT, "native", "build", "narcade_elo_pareto"),
        os.path.join(_ROOT, "native", "build", "Release", "narcade_elo_pareto"),
        os.path.join(_ROOT, "native", "build", "narcade_elo_pareto.exe"),
    ]
    candidates.extend(
        sorted(glob.glob(os.path.join(_ROOT, "native", "build*", "narcade_elo_pareto")))
    )
    for path in candidates:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError(
        "narcade_elo_pareto binary not found; build it with "
        "`cmake -S native -B native/build && cmake --build native/build "
        "--target narcade_elo_pareto_app`"
    )


def _detect_cpu_model() -> str:
    if os.path.isfile("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        _, value = line.split(":", 1)
                        return value.strip()
        except OSError:
            pass
    proc = platform.processor().strip()
    return proc or platform.machine() or "unknown"


def _detect_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def extract_pareto_frontier(arms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return non-dominated arms maximizing bt_elo and minimizing mean_decision_ms."""
    ordered = sorted(
        arms,
        key=lambda a: (
            float(a["mean_decision_ms"]),
            -float(a["bt_elo"]),
            str(a["id"]),
        ),
    )
    frontier: list[dict[str, Any]] = []
    best_elo = -math.inf
    for arm in ordered:
        elo = float(arm["bt_elo"])
        if elo > best_elo + 1e-12:
            best_elo = elo
            frontier.append(
                {
                    "arm_id": str(arm["id"]),
                    "bt_elo": elo,
                    "bt_elo_ci_low": float(arm["bt_elo_ci_low"]),
                    "bt_elo_ci_high": float(arm["bt_elo_ci_high"]),
                    "mean_decision_ms": float(arm["mean_decision_ms"]),
                    "p95_decision_ms": float(arm["p95_decision_ms"]),
                    "elo_per_ms": float(arm["elo_per_ms"]),
                }
            )
    return frontier


def validate_pareto_report(report: dict[str, Any]) -> None:
    """Validate structural, numeric, CI, and Pareto dominance invariants."""
    for key in REQUIRED_TOP_KEYS:
        if key not in report:
            raise ValueError(f"missing top-level key: {key}")
    if report["schema"] != REQUIRED_SCHEMA:
        raise ValueError(f"unexpected schema: {report['schema']!r}")

    arms = report["arms"]
    if not isinstance(arms, list) or len(arms) < 2:
        raise ValueError("report must contain at least 2 arms")

    for arm in arms:
        for key in REQUIRED_ARM_KEYS:
            if key not in arm:
                raise ValueError(f"arm {arm.get('id', '?')} missing key: {key}")
        for num_key in (
            "budget_ms",
            "bt_elo",
            "bt_elo_ci_low",
            "bt_elo_ci_high",
            "elo_per_ms",
            "mean_score",
            "mean_decision_ms",
            "p95_decision_ms",
            "simulations_per_decision",
            "deadline_hit_rate",
        ):
            val = float(arm[num_key])
            if not math.isfinite(val):
                raise ValueError(f"arm {arm['id']} has non-finite {num_key}")
        if float(arm["mean_decision_ms"]) < 0.0:
            raise ValueError(f"arm {arm['id']} has negative mean_decision_ms")
        if float(arm["p95_decision_ms"]) < 0.0:
            raise ValueError(f"arm {arm['id']} has negative p95_decision_ms")
        low = float(arm["bt_elo_ci_low"])
        est = float(arm["bt_elo"])
        high = float(arm["bt_elo_ci_high"])
        if not (low <= est + 1e-6 and est <= high + 1e-6):
            raise ValueError(
                f"arm {arm['id']} CI [{low}, {high}] does not bracket {est}"
            )
        hit_rate = float(arm["deadline_hit_rate"])
        if not (0.0 <= hit_rate <= 1.0 + 1e-9):
            raise ValueError(f"arm {arm['id']} invalid deadline_hit_rate: {hit_rate}")

    expected_frontier = extract_pareto_frontier(arms)
    expected_ids = [e["arm_id"] for e in expected_frontier]
    actual_ids = [e["arm_id"] for e in report["pareto_frontier"]]
    if actual_ids != expected_ids:
        raise ValueError(
            f"pareto_frontier mismatch: got {actual_ids}, expected {expected_ids}"
        )


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a concise Markdown summary table from a validated report dict."""
    hw = report["hardware"]
    cfg = report["config"]
    totals = report["totals"]
    lines = [
        "# Compute-Budget Elo/ms Pareto Study",
        "",
        f"- Hardware: {hw.get('os', 'unknown')} {hw.get('arch', 'unknown')}, "
        f"{hw.get('cpu_model', 'unknown')}, "
        f"{hw.get('logical_threads', 0)} logical threads, "
        f"{hw.get('compiler', 'unknown')} ({hw.get('build_type', 'unknown')})",
        f"- Source revision: `{hw.get('git_sha', 'unknown')}`",
        f"- Protocol: {cfg['width']}x{cfg['height']} board, "
        f"{cfg['episodes_per_arm']} paired episodes per arm "
        f"(seed0={cfg['seed0']}), budgets_ms={cfg['budgets_ms']}",
        f"- Totals: {totals['episodes']} episodes, "
        f"{totals['paired_matches']} paired matches, "
        f"{totals['decisions']} decisions, {totals['wall_seconds']:.2f} s wall time",
        f"- Uncertainty: Bradley-Terry MLE with {cfg['bootstrap_resamples']} "
        f"percentile bootstrap resamples "
        f"({cfg['bootstrap_confidence'] * 100:.1f}%, stats_seed={cfg['stats_seed']})",
        "",
        "## Agent Results",
        "",
        "| Arm | Kind | BT Elo (95% CI) | Mean Score | Mean ms | p95 ms | Sims/dec | Deadline % | Elo/ms | Pareto |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for arm in report["arms"]:
        lines.append(
            f"| {arm['id']} | {arm['kind']} | "
            f"{arm['bt_elo']:.1f} [{arm['bt_elo_ci_low']:.1f}, {arm['bt_elo_ci_high']:.1f}] | "
            f"{arm['mean_score']:.2f} | {arm['mean_decision_ms']:.4f} | "
            f"{arm['p95_decision_ms']:.4f} | {arm['simulations_per_decision']:.1f} | "
            f"{arm['deadline_hit_rate'] * 100:.1f} | {arm['elo_per_ms']:.1f} | "
            f"{'yes' if arm['on_pareto_frontier'] else 'no'} |"
        )

    lines.extend(
        [
            "",
            "## Pareto Frontier (Max BT Elo, Min Mean Decision ms)",
            "",
            "| Arm | BT Elo (95% CI) | Mean ms | p95 ms | Elo/ms |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for entry in report["pareto_frontier"]:
        lines.append(
            f"| {entry['arm_id']} | "
            f"{entry['bt_elo']:.1f} [{entry['bt_elo_ci_low']:.1f}, {entry['bt_elo_ci_high']:.1f}] | "
            f"{entry['mean_decision_ms']:.4f} | {entry['p95_decision_ms']:.4f} | "
            f"{entry['elo_per_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Latency-Budget Selections (p95 Budget First, Score Second)",
            "",
            "| p95 Budget (ms) | Selected | Eligible Arms |",
            "| ---: | --- | --- |",
        ]
    )
    for sel in report["budget_selections"]:
        chosen = sel["selected"] if sel["selected"] is not None else "none"
        eligible = ", ".join(sel["eligible"]) if sel["eligible"] else "none"
        lines.append(f"| {sel['p95_budget_ms']:.2f} | {chosen} | {eligible} |")

    return "\n".join(lines) + "\n"


def run_study(args: argparse.Namespace) -> dict[str, Any]:
    binary = find_native_binary(args.binary)
    qtable = args.qtable or os.path.join(_RUNS, "qtable.json")
    dqn = args.dqn or os.path.join(_RUNS, "dqn_weights.json")

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_json = os.path.join(tmpdir, "raw_pareto.json")
        cmd = [
            binary,
            "--board",
            args.board,
            "--episodes",
            str(args.episodes),
            "--seed0",
            str(args.seed0),
            "--budgets",
            args.budgets,
            "--max-sims",
            str(args.max_sims),
            "--chunk-sims",
            str(args.chunk_sims),
            "--mcts-workers",
            str(args.mcts_workers),
            "--bootstrap",
            str(args.bootstrap),
            "--stats-seed",
            str(args.stats_seed),
            "--out-json",
            raw_json,
        ]
        if os.path.isfile(qtable):
            cmd.extend(["--qtable", qtable])
        if os.path.isfile(dqn):
            cmd.extend(["--dqn", dqn])
        if args.deterministic_only:
            cmd.append("--deterministic-only")

        subprocess.run(cmd, check=True)
        with open(raw_json, "r", encoding="utf-8") as fh:
            report = json.load(fh)

    report["hardware"]["cpu_model"] = _detect_cpu_model()
    report["hardware"]["git_sha"] = _detect_git_sha()
    report["hardware"]["python_version"] = platform.python_version()
    validate_pareto_report(report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the native compute-budget Elo/ms Pareto study."
    )
    parser.add_argument("--binary", default=None, help="Path to narcade_elo_pareto")
    parser.add_argument("--board", default="12x12", help="Board size WxH")
    parser.add_argument("--episodes", type=int, default=16, help="Paired episodes per arm")
    parser.add_argument("--seed0", type=int, default=9000, help="Starting episode seed")
    parser.add_argument(
        "--budgets",
        default="0.1,0.25,0.5,1.0,2.0,5.0",
        help="Comma-separated CPU-ms budgets for MCTS",
    )
    parser.add_argument("--max-sims", type=int, default=256)
    parser.add_argument("--chunk-sims", type=int, default=2)
    parser.add_argument("--mcts-workers", type=int, default=1)
    parser.add_argument("--bootstrap", type=int, default=400)
    parser.add_argument("--stats-seed", type=int, default=20261229)
    parser.add_argument("--qtable", default=None)
    parser.add_argument("--dqn", default=None)
    parser.add_argument("--deterministic-only", action="store_true")
    parser.add_argument("--out-json", default=os.path.join(_RUNS, "elo_ms_pareto.json"))
    parser.add_argument("--out-md", default=os.path.join(_RUNS, "elo_ms_pareto.md"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_study(args)
    md = render_markdown_report(report)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as fh:
        fh.write(md)

    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
