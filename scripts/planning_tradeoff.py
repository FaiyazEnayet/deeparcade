"""DA5: measure the planning versus inference tradeoff.

Eight arms play the same eight validation episodes (indices 800-807,
allocated to DA5 in the split registry) on the 12x12 board with a
300-step cap, interleaved per episode so per-decision latency is
measured under shared machine conditions. Every arm gets a fresh
player per episode seeded with the episode policy key.

Arms, cheapest first: greedy heuristic inference, learned value-only
inference (one-step lookahead scored by the frozen R-08 estimator),
pure MCTS at 10/40/80 simulations, model-guided rollout MCTS at 10
simulations with a 5-step learned-value rollout horizon, pure MCTS
at 80 simulations truncated by a 15 ms wall-clock deadline, and pure
MCTS at 80 simulations under a 25-node tree budget. The last two
separate the two budget kinds: a deadline caps time and lets the
completed simulation count float with machine load, a node budget
caps tree size exactly and lets time float.

The document (runs/da5_planning_tradeoff.json) stores every
per-episode row and recomputes summaries, latency-budget selections
and paired differences from those rows. Latencies are wall-clock on
the measuring machine. The script refuses to overwrite an existing
document, so a rerun cannot quietly replace a measured result.

Usage:
    PYTHONPATH=src:. python scripts/planning_tradeoff.py
    PYTHONPATH=src:. python scripts/planning_tradeoff.py \
        --episodes 1 --output /tmp/da5_smoke.json   # pipeline check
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
from narcade.planning_tradeoff import (
    build_tradeoff_document,
    validate_tradeoff_document,
)
from narcade.policies import GreedyPolicy
from narcade.snake import SnakeEnv
from narcade.value_estimator import FrozenValueEstimator
from narcade.value_search import ValueOnlyPlayer

RUNS = os.path.join(_HERE, "..", "runs")
OUTPUT = os.path.join(RUNS, "da5_planning_tradeoff.json")
WEIGHTS = os.path.join(RUNS, "r08_value_estimator_weights.json")

BOARD = 12
MAX_STEPS = 300
NAMESPACE = "validation"
START_INDEX = 800
EPISODES = 8
LATENCY_BUDGETS_SECONDS = (0.001, 0.005, 0.02, 0.05, 0.1)

# Arm definitions are data, recorded in the document config exactly
# as played. "simulations" is the requested budget; rows record what
# actually completed, which differs for the deadline arm by design.
ARMS = {
    "greedy": {"kind": "greedy"},
    "value_only": {"kind": "value_only"},
    "pure_mcts_10": {"kind": "pure_mcts", "simulations": 10},
    "pure_mcts_40": {"kind": "pure_mcts", "simulations": 40},
    "pure_mcts_80": {"kind": "pure_mcts", "simulations": 80},
    "model_rollout_10": {"kind": "model_rollout", "simulations": 10,
                         "rollout_steps": 5},
    "deadline_80_15ms": {"kind": "deadline", "simulations": 80,
                         "deadline_seconds": 0.015},
    "node_budget_80_cap25": {"kind": "node_budget", "simulations": 80,
                             "node_budget": 25},
}

PAIRED_PAIRS = (
    ("pure_mcts_10", "greedy"),
    ("pure_mcts_40", "pure_mcts_10"),
    ("pure_mcts_80", "pure_mcts_40"),
    ("value_only", "greedy"),
    ("model_rollout_10", "pure_mcts_10"),
    ("model_rollout_10", "pure_mcts_80"),
    ("deadline_80_15ms", "pure_mcts_80"),
    ("node_budget_80_cap25", "pure_mcts_80"),
)


def make_player(arm, seed, estimator):
    spec = ARMS[arm]
    kind = spec["kind"]
    if kind == "greedy":
        return GreedyPolicy()
    if kind == "value_only":
        return ValueOnlyPlayer(value_fn=estimator, seed=seed)
    if kind == "pure_mcts":
        return MCTSPlayer(simulations=spec["simulations"],
                          rollout_steps=FIXED_ROLLOUT_STEPS, seed=seed)
    if kind == "model_rollout":
        return MCTSPlayer(simulations=spec["simulations"],
                          rollout_steps=spec["rollout_steps"], seed=seed,
                          rollout="model", rollout_value_fn=estimator)
    if kind == "deadline":
        return MCTSPlayer(simulations=spec["simulations"],
                          rollout_steps=FIXED_ROLLOUT_STEPS, seed=seed,
                          deadline_seconds=spec["deadline_seconds"])
    if kind == "node_budget":
        return MCTSPlayer(simulations=spec["simulations"],
                          rollout_steps=FIXED_ROLLOUT_STEPS, seed=seed,
                          node_budget=spec["node_budget"])
    raise ValueError(f"unknown arm kind {kind!r}")


def play_episode(key, player):
    """Play one keyed episode, recording compute and latency."""
    env = SnakeEnv(width=BOARD, height=BOARD, seed=key.env_key,
                   max_steps=MAX_STEPS)
    decision_seconds = []
    simulations_completed = 0
    nodes_total = 0
    nodes_max = 0
    deadline_hits = 0
    node_budget_hits = 0
    value_evaluations = 0
    while not env.done:
        started = time.perf_counter()
        action = player.act(env)
        decision_seconds.append(time.perf_counter() - started)
        diag = getattr(player, "last_search_diagnostics", None)
        if diag is not None:
            simulations_completed += diag["simulations_completed"]
            nodes_total += diag["nodes_created"]
            nodes_max = max(nodes_max, diag["nodes_created"])
            deadline_hits += 1 if diag["deadline_hit"] else 0
            node_budget_hits += 1 if diag["node_budget_hit"] else 0
            value_evaluations += diag["rollout_value_evaluations"]
            value_evaluations += diag["leaf_evaluations"]
        else:
            value_evaluations += getattr(
                player, "last_value_evaluations", 0)
        env.step(action)
    return {
        "index": key.index,
        "env_key": key.env_key,
        "policy_key": key.policy_key,
        "score": env.score,
        "steps": env.steps,
        "decisions": len(decision_seconds),
        "decision_seconds": decision_seconds,
        "simulations_completed": simulations_completed,
        "nodes_created_total": nodes_total,
        "nodes_created_max": nodes_max,
        "deadline_hits": deadline_hits,
        "node_budget_hits": node_budget_hits,
        "value_evaluations": value_evaluations,
    }


def _code_commit():
    try:
        out = subprocess.run(
            ["git", "-C", _ROOT, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def run(episodes=EPISODES, output=OUTPUT):
    if os.path.exists(output):
        raise SystemExit(
            f"refusing to overwrite {output}: a rerun would replace "
            "a measured result; pass a different --output")
    check_split_allocation(NAMESPACE, START_INDEX, EPISODES, "DA5")
    estimator = FrozenValueEstimator(WEIGHTS)
    # Warm the estimator once, unrecorded, so first-call setup cost
    # never lands inside a measured decision.
    warm = SnakeEnv(width=BOARD, height=BOARD, seed=1)
    ValueOnlyPlayer(value_fn=estimator, seed=1).act(warm)

    arm_rows = {arm: [] for arm in ARMS}
    for key in episode_keys(NAMESPACE, START_INDEX, episodes):
        for arm in ARMS:
            player = make_player(arm, key.policy_key, estimator)
            row = play_episode(key, player)
            arm_rows[arm].append(row)
            print(f"{arm} index={key.index} score={row['score']} "
                  f"steps={row['steps']}", flush=True)

    config = {
        "board": BOARD,
        "max_steps": MAX_STEPS,
        "namespace": NAMESPACE,
        "start_index": START_INDEX,
        "episodes": episodes,
        "rollout_steps_pure": FIXED_ROLLOUT_STEPS,
        "arms": ARMS,
        "latency_budgets_seconds": list(LATENCY_BUDGETS_SECONDS),
    }
    doc = build_tradeoff_document(
        arm_rows,
        config=config,
        latency_budgets_seconds=LATENCY_BUDGETS_SECONDS,
        paired_pairs=PAIRED_PAIRS,
        estimator={"weights": "runs/r08_value_estimator_weights.json",
                   "weights_sha256": estimator.weights_sha256,
                   "frozen": True},
        platform={"python": platform.python_version(),
                  "system": platform.system(),
                  "machine": platform.machine()},
        code_commit=_code_commit(),
        notes=(
            "Measured play on fixed validation episode keys; arms "
            "interleaved per episode for shared-machine latency.",
            "Latencies are wall-clock on the measuring machine; "
            "scores and counts are exact for the recorded seeds "
            "except the deadline arm, whose completed simulations "
            "float with machine load by design.",
            "Model-guided rollouts score each safe successor with "
            "the frozen learned value estimator over a 5-step "
            "horizon; pure arms roll out greedily for "
            f"{FIXED_ROLLOUT_STEPS} steps. Value evaluations and "
            "simulations are counted separately so the compute "
            "tradeoff is visible, not hidden in one number.",
        ),
    )
    validate_tradeoff_document(doc)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, indent=1)
        handle.write("\n")
    for arm, summary in doc["summaries"].items():
        print(f"{arm}: mean_score={summary['mean_score']:.2f} "
              f"p95_ms={summary['p95_seconds'] * 1000:.2f} "
              f"sims/dec={summary['simulations_per_decision']:.1f} "
              f"nodes/dec={summary['nodes_per_decision']:.1f} "
              f"value_evals/dec="
              f"{summary['value_evaluations_per_decision']:.1f}")
    for budget, selection in doc["selections"].items():
        print(f"p95 budget {float(budget) * 1000:.0f} ms -> "
              f"{selection['selected']}")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--output", default=OUTPUT)
    args = parser.parse_args()
    if not 1 <= args.episodes <= EPISODES:
        parser.error(f"--episodes must be in 1..{EPISODES}")
    run(episodes=args.episodes, output=args.output)


if __name__ == "__main__":
    main()
