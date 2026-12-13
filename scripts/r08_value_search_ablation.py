"""R-08 part 2: the three-way ablation, validation then one test read.

Plays pure search, value-only and the trained-value-guided search
hybrid paired on the same held-out episodes: validation indices
700-709 at both simulation budgets (40 and 80 per decision), then
the reserved test indices 4100-4109 exactly once, with the estimator
already frozen and no tuning on test. Arms are interleaved per
episode so per-decision latency is measured under shared machine
conditions, every arm gets a fresh player per episode seeded with
the episode policy key, and simulator calls and value evaluations
are counted separately in the rows the document recomputes from.

The outcome is reported as measured, including a null or negative
result for the hybrid. The script refuses to overwrite an existing
ablation document: a second run would be a second test read, and
the study allows one.

Usage:
    PYTHONPATH=src:. python scripts/r08_value_search_ablation.py
Writes runs/r08_value_search_ablation.json and prints the summaries.
``--split validation --episodes N --output PATH`` plays a validation
subset only, for pipeline checks; it never reads test.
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
from narcade.value_estimator import FrozenValueEstimator
from narcade.value_search import (
    ABLATION_EPISODES,
    BOARD,
    EPISODE_MAX_STEPS,
    SIMULATION_BUDGETS,
    STUDY_ID,
    TEST_COUNT,
    TEST_START,
    VALIDATION_COUNT,
    VALIDATION_START,
    HybridPlayer,
    ValueOnlyPlayer,
    build_ablation_document,
    validate_ablation_document,
    validate_value_manifest,
)

RUNS = os.path.join(_HERE, "..", "runs")
OUTPUT = os.path.join(RUNS, "r08_value_search_ablation.json")
WEIGHTS = os.path.join(RUNS, "r08_value_estimator_weights.json")
MANIFEST = os.path.join(RUNS, "r08_value_estimator_manifest.json")
_SPLIT_RANGES = {
    "validation": (VALIDATION_START, VALIDATION_COUNT),
    "test": (TEST_START, TEST_COUNT),
}


def _play_episode(key, player, simulations):
    """Play one keyed episode, recording compute and latency."""
    env = SnakeEnv(width=BOARD, height=BOARD, seed=key.env_key,
                   max_steps=EPISODE_MAX_STEPS)
    decision_seconds = []
    value_evaluations = 0
    while not env.done:
        started = time.perf_counter()
        action = player.act(env)
        decision_seconds.append(time.perf_counter() - started)
        value_evaluations += getattr(player, "last_value_evaluations", 0)
        env.step(action)
    return {
        "index": key.index,
        "env_key": key.env_key,
        "policy_key": key.policy_key,
        "score": env.score,
        "steps": env.steps,
        "decisions": env.steps,
        "simulator_calls": env.steps * simulations,
        "value_evaluations": value_evaluations,
        "decision_seconds": decision_seconds,
    }


def run_split(split, episodes, estimator):
    """Play all arms paired on one split, interleaved per episode."""
    start, reserved = _SPLIT_RANGES[split]
    check_split_allocation(split, start, reserved, STUDY_ID)
    arm_rows = {
        "pure_search": {budget: [] for budget in SIMULATION_BUDGETS},
        "hybrid": {budget: [] for budget in SIMULATION_BUDGETS},
        "value_only": [],
    }
    for key in episode_keys(split, start, episodes):
        for budget in SIMULATION_BUDGETS:
            pure = MCTSPlayer(simulations=budget,
                              rollout_steps=FIXED_ROLLOUT_STEPS,
                              seed=key.policy_key, rollout="greedy")
            arm_rows["pure_search"][budget].append(
                _play_episode(key, pure, budget))
            hybrid = HybridPlayer(simulations=budget,
                                  value_fn=estimator,
                                  seed=key.policy_key)
            arm_rows["hybrid"][budget].append(
                _play_episode(key, hybrid, budget))
        value_only = ValueOnlyPlayer(value_fn=estimator,
                                     seed=key.policy_key)
        arm_rows["value_only"].append(_play_episode(key, value_only, 0))
        print(f"{split} {key.index} done", flush=True)
    return arm_rows


def _code_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _print_split(split, split_doc):
    for arm in ("pure_search", "hybrid"):
        for budget in SIMULATION_BUDGETS:
            summary = split_doc["arms"][arm][str(budget)]["summary"]
            print(
                f"{split} {arm} {budget} sims: mean score "
                f"{summary['mean_score']:.2f}, mean steps "
                f"{summary['mean_steps']:.1f}, p95 decision "
                f"{summary['p95_decision_seconds'] * 1000:.1f} ms, "
                f"{summary['value_evaluations_per_decision']:.1f} "
                f"value evaluations per decision")
    summary = split_doc["arms"]["value_only"]["summary"]
    print(
        f"{split} value_only: mean score {summary['mean_score']:.2f}, "
        f"mean steps {summary['mean_steps']:.1f}, p95 decision "
        f"{summary['p95_decision_seconds'] * 1000:.1f} ms, "
        f"{summary['value_evaluations_per_decision']:.1f} value "
        f"evaluations per decision")
    for name, paired in split_doc["paired"].items():
        print(
            f"{split} {name}: mean score difference "
            f"{paired['mean_score_difference']:+.2f} "
            f"({paired['episodes_ahead']} ahead, "
            f"{paired['episodes_tied']} tied, "
            f"{paired['episodes_behind']} behind)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=ABLATION_EPISODES)
    parser.add_argument("--split", choices=("validation", "both"),
                        default="both")
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--weights", default=WEIGHTS)
    parser.add_argument("--manifest", default=MANIFEST)
    args = parser.parse_args(argv)
    if os.path.exists(args.output):
        print(f"refusing to overwrite {args.output}: a second run "
              f"would read the test split again", file=sys.stderr)
        return 1
    with open(args.manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    validate_value_manifest(manifest)
    estimator = FrozenValueEstimator(args.weights)
    if estimator.weights_sha256 != manifest["checkpoint_sha256"]:
        print("checkpoint hash does not match the frozen manifest",
              file=sys.stderr)
        return 1
    split_rows = {"validation": run_split(
        "validation", args.episodes, estimator)}
    if args.split == "validation":
        # Pipeline check only: report validation rows, write no
        # study document, never touch test.
        from narcade.value_search import summarize_arm_rows
        for arm in ("pure_search", "hybrid"):
            for budget in SIMULATION_BUDGETS:
                summary = summarize_arm_rows(
                    split_rows["validation"][arm][budget])
                print(f"validation {arm} {budget}: mean score "
                      f"{summary['mean_score']:.2f}, p95 "
                      f"{summary['p95_decision_seconds'] * 1000:.1f} ms")
        summary = summarize_arm_rows(split_rows["validation"]["value_only"])
        print(f"validation value_only: mean score "
              f"{summary['mean_score']:.2f}, p95 "
              f"{summary['p95_decision_seconds'] * 1000:.1f} ms")
        return 0
    split_rows["test"] = run_split("test", args.episodes, estimator)
    doc = build_ablation_document(
        split_rows, manifest,
        code_commit=_code_commit(),
        platform_name=platform.platform(),
        notes=(
            "Three-way ablation as measured, negative results "
            "retained. Pure search and the trained-value-guided "
            "search hybrid share simulator calls per decision at "
            "each budget; value-only spends no simulator calls. "
            "The estimator was trained on train-namespace "
            "trajectories and frozen before either held-out split "
            "was read; the test split was read once, after "
            "validation, with no tuning on it. Nothing here "
            "promotes a tier or activates by default; browser "
            "inference remains out of scope until an approved "
            "integration."),
    )
    validate_ablation_document(doc)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, indent=2)
        handle.write("\n")
    _print_split("validation", doc["splits"]["validation"])
    _print_split("test", doc["splits"]["test"])
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
