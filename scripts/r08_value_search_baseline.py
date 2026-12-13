"""R-08 part 1: pure-search baseline capture for value-guided search.

Plays the pure_search arm of the R-08 ablation contract (see
``narcade.value_search``) on the first validation episodes reserved
for the study: 12x12 board, 300-step episode cap, 40 simulations per
decision with the greedy rollout, one fresh environment per episode
key played from its constructor opening and one fresh player per
episode seeded with the episode's policy key. Every decision's wall
time is recorded, and the simulator-call count is decisions times the
per-decision budget, so the document states the compute the baseline
spent in the same units the value-only and hybrid arms will report.

This is a baseline, not a result: no value estimator is trained here,
the other arms are not run, the reserved test range is checked for
allocation overlap but never read, and nothing is promoted. Part 2
trains and freezes the estimator, then runs the three arms at matched
budgets.

Usage:
    PYTHONPATH=src:. python scripts/r08_value_search_baseline.py
Writes runs/r08_value_search_baseline.json and prints the summary.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from narcade.experiment_seeds import check_split_allocation, episode_keys
from narcade.mcts import FIXED_ROLLOUT_STEPS, MCTSPlayer
from narcade.snake import SnakeEnv
from narcade.value_search import (
    BASELINE_EPISODES,
    BASELINE_SIMULATIONS,
    BOARD,
    EPISODE_MAX_STEPS,
    STUDY_ID,
    TEST_COUNT,
    TEST_START,
    VALIDATION_COUNT,
    VALIDATION_START,
    ComputeBudget,
    ComputeLedger,
    build_baseline_document,
    validate_baseline_document,
)

RUNS = os.path.join(_HERE, "..", "runs")
OUTPUT = os.path.join(RUNS, "r08_value_search_baseline.json")


def run_baseline(episodes=BASELINE_EPISODES,
                 simulations=BASELINE_SIMULATIONS):
    """Play the pure-search baseline rows.

    The validation and test allocations are checked against the split
    registry first, so a range another study already used fails here
    instead of silently re-reading held-out episodes. Only validation
    episodes are played; the test range is reserved, not read.
    """
    check_split_allocation("validation", VALIDATION_START,
                           VALIDATION_COUNT, STUDY_ID)
    check_split_allocation("test", TEST_START, TEST_COUNT, STUDY_ID)
    budget = ComputeBudget(simulator_calls=simulations)
    rows = []
    for key in episode_keys("validation", VALIDATION_START, episodes):
        env = SnakeEnv(width=BOARD, height=BOARD, seed=key.env_key,
                       max_steps=EPISODE_MAX_STEPS)
        player = MCTSPlayer(simulations=simulations,
                            rollout_steps=FIXED_ROLLOUT_STEPS,
                            seed=key.policy_key, rollout="greedy")
        ledger = ComputeLedger()
        decision_seconds = []
        while not env.done:
            started = time.perf_counter()
            action = player.act(env)
            elapsed = time.perf_counter() - started
            # The wall ceiling is a reporting line for the baseline,
            # not a reason to discard a measured episode: a slow
            # decision is recorded and the summary verdict says so.
            # Simulator calls, the matched quantity, are exact by
            # construction and checked.
            if simulations > budget.simulator_calls:
                raise AssertionError("simulator budget exceeded")
            ledger.record_decision(simulator_calls=simulations)
            decision_seconds.append(elapsed)
            env.step(action)
        rows.append({
            "index": key.index,
            "env_key": key.env_key,
            "policy_key": key.policy_key,
            "score": env.score,
            "steps": env.steps,
            "decisions": ledger.decisions,
            "simulator_calls": ledger.simulator_calls,
            "value_evaluations": ledger.value_evaluations,
            "decision_seconds": decision_seconds,
        })
    return rows


def _code_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=BASELINE_EPISODES)
    parser.add_argument("--simulations", type=int,
                        default=BASELINE_SIMULATIONS)
    parser.add_argument("--output", default=OUTPUT)
    args = parser.parse_args(argv)
    rows = run_baseline(episodes=args.episodes,
                        simulations=args.simulations)
    doc = build_baseline_document(
        rows,
        simulations=args.simulations,
        code_commit=_code_commit(),
        platform_name=platform.platform(),
    )
    validate_baseline_document(doc)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    summary = doc["summary"]
    print(
        f"pure_search baseline: {summary['episodes']} validation "
        f"episodes, mean score {summary['mean_score']:.2f}, mean "
        f"steps {summary['mean_steps']:.1f}, "
        f"{summary['total_simulator_calls']} simulator calls, "
        f"p95 decision {summary['p95_decision_seconds'] * 1000:.1f} ms "
        f"(wall ceiling met: {summary['meets_wall_ceiling']})"
    )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
