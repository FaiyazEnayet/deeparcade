"""R-07 search-quality / compute frontier: MCTS 40 / 80 / 160 simulations.

Compares the three proposed simulation budgets on the same fixed
episode keys, with a fixed RNG and a fixed rollout horizon
(``FIXED_ROLLOUT_STEPS`` from ``narcade.mcts``), and instruments
decisions per second, p50/p95 decision latency, survival (steps)
and food (score) per budget.

Two measurements, kept separate because they answer different
questions and have different costs:

- Latency probe: timed decisions on the playable 12x12 board, from
  fresh openings and from a constructed mid-game state (body length
  12). This is where the latency budget is judged.
- Paired episodes: full episodes on an 8x8 board with a 300-step
  cap, one episode per validation episode key (indices 300 onwards,
  never read by an earlier study: R-09 used 0-199, R-01 used
  200-299), a fresh player per episode seeded with the episode's
  policy key, the environment played from its constructor opening.
  A full 12x12 episode takes minutes per budget at these budgets,
  so the quality curve is measured where it is affordable; the
  board and the step cap are recorded in the document, and every
  budget plays the identical episodes, so the comparison is paired.

Latency budget (explicit design constraint): the p95 decision
latency on the 12x12 board must stay at or below
``PLAYABLE_LATENCY_BUDGET_S`` (100 ms, 10 decisions per second).
A slower, higher-scoring search is not necessarily an improvement
for the playable game: a budget is judged against this limit first
and its score second. ``meets_latency_budget`` is that verdict.

Rollout arms: "greedy" is the default rollout (the long-standing
one); "random" is the optional alternative-policy rollout arm, a
uniform safe move. The horizon is fixed across arms and budgets.

Investigation outcome (R-07): incremental body representation,
reusable arrays, fast free-cell sampling and state-keyed subtree
reuse were investigated and not adopted. Measured latency is
dominated by the simulation count, not by body copying on a 12x12
board, and subtree reuse is unsafe here: the tree is open-loop, so
the same action history with different food draws reaches different
states (pinned by tests/test_mcts_dynamics.py), and reuse across
moves is unsafe as well because the tree's food draws come from the
player's RNG stream while the environment's next food comes from its
own stream. No search semantics changed: with the default greedy
rollout the reference search reproduces identical seeded actions
and scores.

Usage:
    PYTHONPATH=src:. python scripts/bench_search.py [--episodes 6] [--rollout greedy]
Writes runs/r07_search_frontier.json and prints the curve.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import deque

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from narcade.experiment_seeds import episode_keys
from narcade.mcts import (
    FIXED_ROLLOUT_STEPS,
    PLAYABLE_LATENCY_BUDGET_S,
    MCTSPlayer,
)
from narcade.snake import SnakeEnv

RUNS = os.path.join(_HERE, "..", "runs")

SCHEMA_VERSION = 1
BUDGETS = (40, 80, 160)
ROLLOUT_ARMS = ("greedy", "random")
EPISODE_NAMESPACE = "validation"
EPISODE_START = 300
EPISODE_BOARD = 8
EPISODE_MAX_STEPS = 300
LATENCY_BOARD = 12
LATENCY_FRESH_STATES = 10
LATENCY_MIDGAME_STATES = 10


def percentile(values, q):
    """q-th percentile of a non-empty list, nearest-rank style.

    Sorted ascending, index min(n - 1, int(q * n)): p50 of 20 values
    is the 11th smallest, p95 the 20th (the maximum). The rule is
    fixed here so a stored p50/p95 recomputes exactly.
    """
    if not values:
        raise ValueError("percentile of an empty list is undefined")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"percentile q must be in [0, 1], got {q!r}")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def summarize_latencies(latencies):
    """Latency summary for one list of per-decision seconds."""
    total = sum(latencies)
    return {
        "n_decisions": len(latencies),
        "total_seconds": total,
        "decisions_per_second": len(latencies) / total if total > 0 else 0.0,
        "mean_seconds": statistics.mean(latencies) if latencies else 0.0,
        "p50_seconds": percentile(latencies, 0.5),
        "p95_seconds": percentile(latencies, 0.95),
    }


def meets_latency_budget(p95_seconds,
                         budget_s=PLAYABLE_LATENCY_BUDGET_S):
    """True when the p95 decision latency is within the budget.

    The boundary meets: a p95 exactly at the budget is within it.
    """
    return p95_seconds <= budget_s


def budget_verdict(p95_seconds, budget_s=PLAYABLE_LATENCY_BUDGET_S):
    """'meets' or 'exceeds' for a p95 latency against the budget."""
    return "meets" if meets_latency_budget(p95_seconds, budget_s) else "exceeds"


def _midgame_env():
    """A constructed 12x12 mid-game state: body length 12, head at
    (6, 11) facing up, food at (0, 0). Legal and distinct from any
    fresh opening, so the probe covers long-body states too."""
    env = SnakeEnv(width=LATENCY_BOARD, height=LATENCY_BOARD, seed=1)
    env.body = deque([(6, c) for c in range(12)])
    env.heading = 0
    env.food = (0, 0)
    env.steps = 0
    env.score = 0
    env.done = False
    return env


def _latency_states():
    """Timed-decision states: fresh openings, then mid-game states."""
    states = []
    for i in range(LATENCY_FRESH_STATES):
        env = SnakeEnv(width=LATENCY_BOARD, height=LATENCY_BOARD,
                       seed=9000 + i)
        env.reset()
        states.append(("fresh", env))
    for _ in range(LATENCY_MIDGAME_STATES):
        states.append(("midgame", _midgame_env()))
    return states


def run_latency_probe(budgets=BUDGETS, rollout="greedy",
                      rollout_steps=FIXED_ROLLOUT_STEPS):
    """Timed decisions per budget on the 12x12 board.

    Every budget times the same states with a fresh player seeded
    31337, so latency differences are budget differences, not
    state or seed differences. Returns {budget: [seconds, ...]}.
    """
    states = _latency_states()
    out = {}
    for budget in budgets:
        latencies = []
        for _kind, env in states:
            player = MCTSPlayer(simulations=budget,
                                rollout_steps=rollout_steps,
                                seed=31337, rollout=rollout)
            started = time.perf_counter()
            player.act(env)
            latencies.append(time.perf_counter() - started)
        out[budget] = latencies
    return out


def run_episodes_for_budget(simulations, keys, rollout="greedy",
                            rollout_steps=FIXED_ROLLOUT_STEPS,
                            board=EPISODE_BOARD,
                            max_steps=EPISODE_MAX_STEPS):
    """Paired episodes for one budget.

    One fresh environment per episode key (constructor opening, no
    second reset) and one fresh player per episode seeded with the
    episode's policy key, so an episode's outcome never depends on
    which episodes ran before it. Returns one row per episode with
    its key, score, steps, and per-decision latencies.
    """
    rows = []
    for key in keys:
        env = SnakeEnv(width=board, height=board, seed=key.env_key,
                       max_steps=max_steps)
        player = MCTSPlayer(simulations=simulations,
                            rollout_steps=rollout_steps,
                            seed=key.policy_key, rollout=rollout)
        latencies = []
        while not env.done:
            started = time.perf_counter()
            action = player.act(env)
            latencies.append(time.perf_counter() - started)
            env.step(action)
        rows.append({
            "episode_key": key.label,
            "env_key": key.env_key,
            "policy_key": key.policy_key,
            "score": env.score,
            "steps": env.steps,
            "decisions": len(latencies),
            "latencies_seconds": latencies,
        })
    return rows


def summarize_episode_rows(rows):
    """Per-budget episode summary, recomputed from the stored rows."""
    scores = [r["score"] for r in rows]
    steps = [r["steps"] for r in rows]
    latencies = [t for r in rows for t in r["latencies_seconds"]]
    lat = summarize_latencies(latencies)
    return {
        "n_episodes": len(rows),
        "mean_score": statistics.mean(scores) if scores else 0.0,
        "mean_steps": statistics.mean(steps) if steps else 0.0,
        "scores": scores,
        "steps": steps,
        "decisions_per_second": lat["decisions_per_second"],
        "mean_latency_seconds": lat["mean_seconds"],
        "p50_latency_seconds": lat["p50_seconds"],
        "p95_latency_seconds": lat["p95_seconds"],
    }


def _hardware():
    """Stated hardware for the run-time measurements."""
    cpu = None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        cpu = None
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor() or cpu,
        "cpu_count": os.cpu_count(),
    }


def _git_info():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = None
    return commit


def build_document(latency_probe, episode_rows_by_budget, rollout,
                   rollout_steps, budgets, episode_count):
    """Assemble the frontier document from measured rows."""
    latency = {}
    for budget in budgets:
        lat = summarize_latencies(latency_probe[budget])
        lat["verdict"] = budget_verdict(lat["p95_seconds"])
        lat["meets_budget"] = meets_latency_budget(lat["p95_seconds"])
        latency[str(budget)] = lat
    episodes = {}
    for budget in budgets:
        # No budget verdict here: the latency budget is defined on
        # the 12x12 board (the latency probe), and these episodes run
        # on 8x8, so their p95 is reported as a measurement only.
        # The verdict lives on the curve, from the probe.
        summary = summarize_episode_rows(episode_rows_by_budget[budget])
        episodes[str(budget)] = {
            "summary": summary,
            "rows": episode_rows_by_budget[budget],
        }
    curve = []
    for budget in budgets:
        summary = episodes[str(budget)]["summary"]
        curve.append({
            "simulations": budget,
            "mean_score": summary["mean_score"],
            "mean_steps": summary["mean_steps"],
            "decisions_per_second": summary["decisions_per_second"],
            "p50_latency_seconds": summary["p50_latency_seconds"],
            "p95_latency_seconds": summary["p95_latency_seconds"],
            "latency_probe_p95_seconds":
                latency[str(budget)]["p95_seconds"],
            "meets_latency_budget":
                latency[str(budget)]["meets_budget"],
            "latency_verdict": latency[str(budget)]["verdict"],
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "scripts/bench_search.py",
        "generated_from_commit": _git_info(),
        "budgets": list(budgets),
        "rollout": rollout,
        "rollout_steps": rollout_steps,
        "hardware": _hardware(),
        "latency_budget": {
            "seconds": PLAYABLE_LATENCY_BUDGET_S,
            "rule": ("p95 decision latency on the 12x12 board must stay "
                     "at or below the budget"),
            "rationale": ("10 decisions per second keeps the playable "
                          "game responsive; a slower, higher-scoring "
                          "search is not necessarily an improvement"),
        },
        "latency_probe": {
            "board": LATENCY_BOARD,
            "states": (f"{LATENCY_FRESH_STATES} fresh openings plus "
                       f"{LATENCY_MIDGAME_STATES} constructed mid-game "
                       "states (body length 12)"),
            "player_seed": 31337,
            "per_budget": latency,
            "latencies_seconds": {
                str(b): latency_probe[b] for b in budgets
            },
        },
        "episodes": {
            "namespace": EPISODE_NAMESPACE,
            "start_index": EPISODE_START,
            "count": episode_count,
            "board": EPISODE_BOARD,
            "max_steps": EPISODE_MAX_STEPS,
            "per_budget": episodes,
        },
        "curve": curve,
    }


def validate_document(doc):
    """Recompute every stored summary from the stored rows.

    Returns the document unchanged on success; raises ValueError
    naming the first mismatch, so a tampered number fails loudly.
    """
    if not isinstance(doc, dict):
        raise ValueError("search frontier document must be a JSON object")
    if doc.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported search frontier schema_version "
            f"{doc.get('schema_version')!r}")
    if doc.get("generated_by") != "scripts/bench_search.py":
        raise ValueError("search frontier generated_by is not this module")
    budgets = doc.get("budgets")
    if budgets != list(BUDGETS) and set(budgets or []) != set(BUDGETS):
        # A document may legitimately run a subset (tests do); what
        # matters is that every listed budget has rows and a probe.
        if not budgets:
            raise ValueError("search frontier document lists no budgets")
    if doc.get("rollout") not in ROLLOUT_ARMS:
        raise ValueError(
            f"search frontier rollout {doc.get('rollout')!r} is not a "
            "known rollout arm")
    if doc.get("rollout_steps") != FIXED_ROLLOUT_STEPS:
        raise ValueError(
            "search frontier rollout_steps must be the fixed horizon "
            f"{FIXED_ROLLOUT_STEPS}")
    budget = doc.get("latency_budget", {})
    if budget.get("seconds") != PLAYABLE_LATENCY_BUDGET_S:
        raise ValueError(
            "search frontier latency budget does not match "
            "PLAYABLE_LATENCY_BUDGET_S")
    if not budget.get("rule"):
        raise ValueError("search frontier latency budget has no rule")
    probe = doc.get("latency_probe", {})
    for b in budgets:
        stored = probe.get("per_budget", {}).get(str(b))
        latencies = probe.get("latencies_seconds", {}).get(str(b))
        if stored is None or latencies is None:
            raise ValueError(
                f"search frontier latency probe is missing budget {b}")
        rebuilt = summarize_latencies(latencies)
        for key in ("n_decisions", "decisions_per_second",
                    "mean_seconds", "p50_seconds", "p95_seconds"):
            if abs(rebuilt[key] - stored[key]) > 1e-9:
                raise ValueError(
                    f"latency probe budget {b} {key} does not recompute")
        if stored["verdict"] != budget_verdict(rebuilt["p95_seconds"]):
            raise ValueError(
                f"latency probe budget {b} verdict does not recompute")
        if stored["meets_budget"] != meets_latency_budget(
                rebuilt["p95_seconds"]):
            raise ValueError(
                f"latency probe budget {b} meets_budget does not recompute")
    episodes = doc.get("episodes", {}).get("per_budget", {})
    for b in budgets:
        cell = episodes.get(str(b))
        if cell is None:
            raise ValueError(
                f"search frontier episodes are missing budget {b}")
        rebuilt = summarize_episode_rows(cell["rows"])
        stored = cell["summary"]
        for key in ("n_episodes", "mean_score", "mean_steps",
                    "decisions_per_second", "mean_latency_seconds",
                    "p50_latency_seconds", "p95_latency_seconds"):
            if abs(rebuilt[key] - stored[key]) > 1e-9:
                raise ValueError(
                    f"episodes budget {b} {key} does not recompute")
        if stored["scores"] != rebuilt["scores"] \
                or stored["steps"] != rebuilt["steps"]:
            raise ValueError(
                f"episodes budget {b} stored scores/steps do not recompute")
    curve = doc.get("curve", [])
    if [c["simulations"] for c in curve] != list(budgets):
        raise ValueError("search frontier curve does not cover the budgets")
    for cell in curve:
        b = cell["simulations"]
        summary = episodes[str(b)]["summary"]
        probe_p95 = probe["per_budget"][str(b)]["p95_seconds"]
        for key, want in (
                ("mean_score", summary["mean_score"]),
                ("mean_steps", summary["mean_steps"]),
                ("decisions_per_second",
                 summary["decisions_per_second"]),
                ("p50_latency_seconds", summary["p50_latency_seconds"]),
                ("p95_latency_seconds", summary["p95_latency_seconds"]),
                ("latency_probe_p95_seconds", probe_p95)):
            if abs(cell[key] - want) > 1e-9:
                raise ValueError(
                    f"curve budget {b} {key} does not recompute")
        if cell["meets_latency_budget"] != \
                probe["per_budget"][str(b)]["meets_budget"]:
            raise ValueError(
                f"curve budget {b} meets_latency_budget does not recompute")
    return doc


def load_document(path):
    """Load and validate a frontier document."""
    with open(path, encoding="utf-8") as f:
        return validate_document(json.load(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=RUNS)
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--rollout", default="greedy", choices=ROLLOUT_ARMS)
    ap.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    args = ap.parse_args()
    if args.episodes < 1:
        raise ValueError("--episodes must be at least 1")
    keys = episode_keys(EPISODE_NAMESPACE, EPISODE_START, args.episodes)
    print("latency probe (12x12 board)...", flush=True)
    probe = run_latency_probe(budgets=args.budgets, rollout=args.rollout)
    rows_by_budget = {}
    for budget in args.budgets:
        print(f"episodes: {budget} simulations "
              f"({args.episodes} episodes)...", flush=True)
        rows_by_budget[budget] = run_episodes_for_budget(
            budget, keys, rollout=args.rollout)
    doc = build_document(probe, rows_by_budget, args.rollout,
                         FIXED_ROLLOUT_STEPS, args.budgets, args.episodes)
    validate_document(doc)
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "r07_search_frontier.json")
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2)
    print(f"wrote {out_path}")
    print("Performance vs budget "
          f"(latency budget: p95 <= {PLAYABLE_LATENCY_BUDGET_S * 1000:.0f} ms "
          "on 12x12):")
    for cell in doc["curve"]:
        print(f"  {cell['simulations']:>3d} sims: mean score "
              f"{cell['mean_score']:.2f}, mean steps "
              f"{cell['mean_steps']:.1f}, "
              f"{cell['decisions_per_second']:.1f} decisions/s, "
              f"probe p95 {cell['latency_probe_p95_seconds'] * 1000:.1f} ms "
              f"-> {cell['latency_verdict']}")


if __name__ == "__main__":
    main()
