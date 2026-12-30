"""Tests for the compute-budget Elo/ms Pareto study harness."""

from __future__ import annotations

import json
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts import elo_ms_pareto_study as study  # noqa: E402


def _make_sample_report() -> dict:
    arms = [
        {
            "id": "random",
            "kind": "random",
            "budget_ms": 0.0,
            "episodes": 8,
            "wins": 0,
            "draws": 0,
            "losses": 16,
            "bt_elo": 950.0,
            "bt_elo_ci_low": 910.0,
            "bt_elo_ci_high": 990.0,
            "elo_per_ms": 0.0,
            "mean_score": 0.25,
            "decisions": 120,
            "mean_decision_ms": 0.001,
            "p95_decision_ms": 0.002,
            "simulations_per_decision": 0.0,
            "deadline_hit_rate": 0.0,
            "on_pareto_frontier": True,
        },
        {
            "id": "dominated",
            "kind": "mcts_budget",
            "budget_ms": 0.5,
            "episodes": 8,
            "wins": 4,
            "draws": 1,
            "losses": 11,
            "bt_elo": 1100.0,
            "bt_elo_ci_low": 1050.0,
            "bt_elo_ci_high": 1150.0,
            "elo_per_ms": 300.0,
            "mean_score": 1.5,
            "decisions": 140,
            "mean_decision_ms": 0.5,
            "p95_decision_ms": 0.7,
            "simulations_per_decision": 12.0,
            "deadline_hit_rate": 0.9,
            "on_pareto_frontier": False,
        },
        {
            "id": "greedy",
            "kind": "greedy",
            "budget_ms": 0.0,
            "episodes": 8,
            "wins": 10,
            "draws": 1,
            "losses": 5,
            "bt_elo": 1250.0,
            "bt_elo_ci_low": 1200.0,
            "bt_elo_ci_high": 1300.0,
            "elo_per_ms": 60000.0,
            "mean_score": 3.0,
            "decisions": 180,
            "mean_decision_ms": 0.005,
            "p95_decision_ms": 0.009,
            "simulations_per_decision": 0.0,
            "deadline_hit_rate": 0.0,
            "on_pareto_frontier": True,
        },
        {
            "id": "mcts_2ms",
            "kind": "mcts_budget",
            "budget_ms": 2.0,
            "episodes": 8,
            "wins": 14,
            "draws": 0,
            "losses": 2,
            "bt_elo": 1400.0,
            "bt_elo_ci_low": 1350.0,
            "bt_elo_ci_high": 1450.0,
            "elo_per_ms": 225.0,
            "mean_score": 6.5,
            "decisions": 260,
            "mean_decision_ms": 2.0,
            "p95_decision_ms": 2.4,
            "simulations_per_decision": 48.0,
            "deadline_hit_rate": 0.95,
            "on_pareto_frontier": True,
        },
    ]
    return {
        "schema": study.REQUIRED_SCHEMA,
        "hardware": {
            "os": "Linux",
            "arch": "x86_64",
            "cpu_model": "test-cpu",
            "logical_threads": 4,
            "compiler": "GCC 12.2.0",
            "build_type": "Release",
            "git_sha": "deadbeef",
        },
        "config": {
            "width": 12,
            "height": 12,
            "episodes_per_arm": 8,
            "seed0": 9000,
            "budgets_ms": [0.5, 2.0],
            "mcts_max_sims": 64,
            "mcts_chunk_sims": 2,
            "mcts_workers": 1,
            "bootstrap_resamples": 200,
            "bootstrap_confidence": 0.95,
            "stats_seed": 20261229,
            "deterministic_only": False,
        },
        "totals": {
            "episodes": 32,
            "paired_matches": 48,
            "decisions": 700,
            "wall_seconds": 1.25,
        },
        "arms": arms,
        "pareto_frontier": study.extract_pareto_frontier(arms),
        "budget_selections": [
            {"p95_budget_ms": 0.5, "eligible": ["greedy", "random"], "selected": "greedy"},
            {"p95_budget_ms": 2.5, "eligible": ["dominated", "greedy", "mcts_2ms", "random"], "selected": "mcts_2ms"},
        ],
    }


def test_pareto_frontier_filters_dominated():
    report = _make_sample_report()
    frontier = study.extract_pareto_frontier(report["arms"])
    assert [f["arm_id"] for f in frontier] == ["random", "greedy", "mcts_2ms"]


def test_validate_pareto_report_accepts_valid_and_rejects_bad():
    report = _make_sample_report()
    study.validate_pareto_report(report)

    bad_ci = _make_sample_report()
    bad_ci["arms"][0]["bt_elo_ci_low"] = 1000.0
    with pytest.raises(ValueError, match="CI"):
        study.validate_pareto_report(bad_ci)

    bad_frontier = _make_sample_report()
    bad_frontier["pareto_frontier"] = []
    with pytest.raises(ValueError, match="pareto_frontier mismatch"):
        study.validate_pareto_report(bad_frontier)

    bad_deadline = _make_sample_report()
    bad_deadline["arms"][1]["deadline_hit_rate"] = 1.5
    with pytest.raises(ValueError, match="deadline_hit_rate"):
        study.validate_pareto_report(bad_deadline)


def test_markdown_renderer_is_clean_and_complete():
    report = _make_sample_report()
    md = study.render_markdown_report(report)
    assert "# Compute-Budget Elo/ms Pareto Study" in md
    assert "## Pareto Frontier" in md
    assert "## Latency-Budget Selections" in md
    assert "95% CI" in md
    assert "\u2014" not in md


def test_native_cli_determinism_smoke(tmp_path):
    try:
        binary = study.find_native_binary()
    except FileNotFoundError:
        pytest.skip("native binary narcade_elo_pareto not built")

    out1 = tmp_path / "run1.json"
    md1 = tmp_path / "run1.md"
    out2 = tmp_path / "run2.json"
    md2 = tmp_path / "run2.md"

    for out_j, out_m in ((out1, md1), (out2, md2)):
        rc = study.main(
            [
                "--binary",
                binary,
                "--board",
                "8x8",
                "--episodes",
                "4",
                "--seed0",
                "700",
                "--budgets",
                "0.2,1.0",
                "--max-sims",
                "4",
                "--chunk-sims",
                "2",
                "--bootstrap",
                "60",
                "--stats-seed",
                "1234",
                "--deterministic-only",
                "--out-json",
                str(out_j),
                "--out-md",
                str(out_m),
            ]
        )
        assert rc == 0

    r1 = json.loads(out1.read_text(encoding="utf-8"))
    r2 = json.loads(out2.read_text(encoding="utf-8"))
    study.validate_pareto_report(r1)
    study.validate_pareto_report(r2)

    for a1, a2 in zip(r1["arms"], r2["arms"]):
        assert a1["bt_elo"] == pytest.approx(a2["bt_elo"], abs=1e-9)
        assert a1["bt_elo_ci_low"] == pytest.approx(a2["bt_elo_ci_low"], abs=1e-9)
        assert a1["bt_elo_ci_high"] == pytest.approx(a2["bt_elo_ci_high"], abs=1e-9)
        assert a1["mean_score"] == pytest.approx(a2["mean_score"], abs=1e-9)
    assert "\u2014" not in md1.read_text(encoding="utf-8")
