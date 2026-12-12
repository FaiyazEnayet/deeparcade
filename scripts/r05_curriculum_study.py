"""R-05 exploration and curriculum study: does training variety help
without changing the test?

Five arms, matched on everything except the named intervention (same
DQN, shaping, replay, update cadence, training steps, seeds, and
training-namespace episode keys):

- ``baseline``: linear epsilon decay, canonical opening throughout.
- ``cosine_epsilon``: cosine epsilon decay, canonical opening.
- ``exponential_epsilon``: exponential epsilon decay, canonical
  opening.
- ``random_start``: linear decay, random-start board states.
- ``length_curriculum``: linear decay, snake-length curriculum.
- ``length_obstacle_curriculum``: linear decay, length and obstacle
  density curriculum.

That is six arms; the epsilon question and the curriculum question
each get their own control. The budget is fixture-scale (30,000 steps
per run, epsilon decay scaled to 20,000 steps for every arm, two
seeds), not a full retrain, and no arm replaces a deployed tier.

Protocol: selection reads validation only (namespace ``validation``,
indices 400-499, a fresh allocation recorded in the split registry).
The training trace is in-sample and never selects anything. After the
selection is frozen, the canonical final test reads test indices
900-999 once, the same 12x12 episode keys for every arm and seed.
Earlier studies read test 0-899 and 2000-2199; 900-999 is fresh.

Out-of-distribution panels (8x8, 16x16, maze 12x12) are labeled
``out_of_distribution`` and are not a leaderboard: the learned DQN
encoder asserts the 12x12 board and carries no wall channel, so the
learned tier is recorded as not evaluable there, with the reason, and
no learned score is claimed for a mode it was not trained or
validated on. A greedy heuristic reference row shows the panel
machinery on validation indices 500-549; it is not a learned tier
and not a human comparison. No human play was measured anywhere in
this study, and the document records that as a null field the
validator enforces.

``validate_study_document`` recomputes every stored mean, interval,
selection and stage count from the stored rows and traces, so a
tampered score or a swapped pick fails loudly.

Usage:
    PYTHONPATH=src:. python scripts/r05_curriculum_study.py
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

import torch

from narcade.curriculum import curriculum_stages
from narcade.experiment_seeds import (
    check_split_allocation,
    check_split_use,
    episode_keys,
)
from narcade.policies import GreedyPolicy
from narcade.snake import SnakeEnv
from scripts.evaluate import run_keyed_episodes
from scripts.generalization import WalledSnakeEnv, maze_walls
from scripts.statistical_benchmark import (
    mean_bootstrap_ci,
    paired_bootstrap_ci,
)
from scripts.train_dqn import encode_dqn, export_weights, train_dqn

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")

STUDY_SCHEMA_VERSION = 1
TRAINING_STEPS = 30000
EPS_DECAY_STEPS = 20000
SEEDS = (7, 8)

ARMS = {
    "baseline": {"epsilon_schedule": "linear", "curriculum": "none"},
    "cosine_epsilon": {"epsilon_schedule": "cosine",
                       "curriculum": "none"},
    "exponential_epsilon": {"epsilon_schedule": "exponential",
                            "curriculum": "none"},
    "random_start": {"epsilon_schedule": "linear",
                     "curriculum": "random_start"},
    "length_curriculum": {"epsilon_schedule": "linear",
                          "curriculum": "length"},
    "length_obstacle_curriculum": {
        "epsilon_schedule": "linear",
        "curriculum": "length_obstacles"},
}

VALIDATION_NAMESPACE = "validation"
VALIDATION_START = 400
VALIDATION_COUNT = 100
FINAL_TEST_NAMESPACE = "test"
FINAL_TEST_START = 900
FINAL_TEST_COUNT = 100
OOD_NAMESPACE = "validation"
OOD_START = 500
OOD_COUNT = 50

CANONICAL_BOARD = {"width": 12, "height": 12}

OOD_CONDITIONS = (
    {"id": "classic-8x8", "kind": "classic", "width": 8, "height": 8},
    {"id": "classic-16x16", "kind": "classic", "width": 16, "height": 16},
    {"id": "maze-12x12", "kind": "maze", "width": 12, "height": 12},
)


class _NetPolicy:
    """Greedy policy around an in-memory DQN net."""

    def __init__(self, net):
        self.net = net

    def act(self, env):
        with torch.no_grad():
            q = self.net(torch.from_numpy(encode_dqn(env)).unsqueeze(0))
        return int(q.argmax(1).item())


def _evaluate_net(net, keys):
    policy = _NetPolicy(net)
    return run_keyed_episodes(lambda _key: policy, keys)


def _pooled_scores(arm_doc, field):
    """Scores aligned by (seed, episode index) across an arm's runs."""
    values = []
    for seed in SEEDS:
        rows = sorted(arm_doc["runs"][str(seed)][field],
                      key=lambda r: r["index"])
        values.extend(r["score"] for r in rows)
    return values


def _ood_panels():
    """Labeled out-of-distribution panels. The learned tier is not
    evaluable off the canonical board; the greedy reference is a
    heuristic, recorded separately, on validation keys."""
    check_split_use(OOD_NAMESPACE, "tuning")
    check_split_allocation(OOD_NAMESPACE, OOD_START, OOD_COUNT,
                           study="R-05-OOD")
    keys = episode_keys(OOD_NAMESPACE, OOD_START, OOD_COUNT)
    panels = []
    for condition in OOD_CONDITIONS:
        if condition["kind"] == "maze":
            reason = ("the DQN encoding carries no wall or obstacle "
                      "channel, so the learned tier would play blind "
                      "to the maze walls; no maze claim is made for a "
                      "mode it was not trained or validated on")
        else:
            reason = ("the DQN encoder asserts the 12x12 training "
                      "board and cannot encode a "
                      f"{condition['width']}x{condition['height']} "
                      "board; a different board size is a different "
                      "distribution, not the canonical leaderboard")
        rows = []
        for key in keys:
            if condition["kind"] == "maze":
                walls = maze_walls(condition["width"],
                                   condition["height"])
                env = WalledSnakeEnv(width=condition["width"],
                                     height=condition["height"],
                                     seed=key.env_key, walls=walls)
            else:
                env = SnakeEnv(width=condition["width"],
                               height=condition["height"],
                               seed=key.env_key)
            policy = GreedyPolicy()
            done = False
            info = {}
            while not done:
                _, _, done, info = env.step(policy.act(env))
            rows.append({
                "namespace": key.namespace,
                "index": key.index,
                "episode_key": key.label,
                "score": env.score,
                "steps": env.steps,
                "outcome": info.get("reason", "death"),
            })
        panels.append({
            "condition": condition,
            "label": "out_of_distribution",
            "learned_tier": {"status": "not_evaluable", "reason": reason},
            "greedy_reference": {
                "policy": "greedy-heuristic",
                "note": ("heuristic reference only; not a learned "
                         "tier, not a leaderboard entry, and not a "
                         "human comparison"),
                "namespace": OOD_NAMESPACE,
                "start": OOD_START,
                "count": OOD_COUNT,
                "mean_score": statistics.mean(
                    r["score"] for r in rows),
                "rows": rows,
            },
        })
    return panels


def run_study(steps=TRAINING_STEPS, seeds=SEEDS, verbose=True):
    """Train every arm, select on validation, then read the canonical
    final test once. Returns the study document."""
    # One thread: the network is small, and a fixed thread count
    # keeps seeded reruns on the same arithmetic.
    torch.set_num_threads(1)
    check_split_use(VALIDATION_NAMESPACE, "tuning")
    check_split_allocation(VALIDATION_NAMESPACE, VALIDATION_START,
                           VALIDATION_COUNT, study="R-05")
    val_keys = episode_keys(VALIDATION_NAMESPACE, VALIDATION_START,
                            VALIDATION_COUNT)
    arms = {}
    nets = {}
    for arm_name, config in ARMS.items():
        runs = {}
        for seed in seeds:
            if verbose:
                print(f"training {arm_name} seed {seed} ...", flush=True)
            net, _scores, _rewards, meta = train_dqn(
                steps=steps, seed=seed, verbose=False,
                epsilon_schedule=config["epsilon_schedule"],
                eps_decay_steps=EPS_DECAY_STEPS,
                curriculum=config["curriculum"],
                training_namespace="train", trace_curriculum=True)
            nets[(arm_name, seed)] = net
            val_rows = _evaluate_net(net, val_keys)
            weights_doc = export_weights(net)
            runs[str(seed)] = {
                "meta": {k: v for k, v in meta.items()
                         if k != "curriculum_trace"},
                "curriculum_trace": meta["curriculum_trace"],
                "weights_sha256": weights_doc["weights_sha256"],
                "validation_rows": val_rows,
                "validation_mean": statistics.mean(
                    r["score"] for r in val_rows),
                "test_rows": None,
                "test_mean": None,
            }
            if verbose:
                print(f"  {arm_name} seed {seed}: validation mean "
                      f"{runs[str(seed)]['validation_mean']:.2f}",
                      flush=True)
        arms[arm_name] = {"config": config, "runs": runs}

    # Selection: highest pooled validation mean, ties by arm name.
    # The training trace is in-sample and plays no part here.
    validation_means = {
        name: statistics.mean(_pooled_scores(arm, "validation_rows"))
        for name, arm in arms.items()
    }
    selected = sorted(validation_means,
                      key=lambda n: (-validation_means[n], n))[0]
    selection = {
        "source": "validation",
        "in_sample_selection": False,
        "rule": ("highest pooled validation mean over seeds "
                 f"{list(seeds)}, ties broken by arm name; the "
                 "training trace never selects"),
        "namespace": VALIDATION_NAMESPACE,
        "start": VALIDATION_START,
        "count": VALIDATION_COUNT,
        "validation_means": validation_means,
        "arm": selected,
    }

    # Canonical final test, read once after the selection is frozen:
    # the same 12x12 test keys for every arm and seed.
    check_split_use(FINAL_TEST_NAMESPACE, "final")
    check_split_allocation(FINAL_TEST_NAMESPACE, FINAL_TEST_START,
                           FINAL_TEST_COUNT, study="R-05")
    test_keys = episode_keys(FINAL_TEST_NAMESPACE, FINAL_TEST_START,
                             FINAL_TEST_COUNT)
    for arm_name, arm in arms.items():
        for seed in seeds:
            rows = _evaluate_net(nets[(arm_name, seed)], test_keys)
            arm["runs"][str(seed)]["test_rows"] = rows
            arm["runs"][str(seed)]["test_mean"] = statistics.mean(
                r["score"] for r in rows)
        arm["test_mean_pooled"] = statistics.mean(
            _pooled_scores(arm, "test_rows"))
        arm["test_mean_ci"] = mean_bootstrap_ci(
            _pooled_scores(arm, "test_rows"))
    baseline_scores = _pooled_scores(arms["baseline"], "test_rows")
    comparisons = {}
    for arm_name, arm in arms.items():
        if arm_name == "baseline":
            continue
        comparisons[arm_name] = paired_bootstrap_ci(
            _pooled_scores(arm, "test_rows"), baseline_scores)

    doc = {
        "schema_version": STUDY_SCHEMA_VERSION,
        "study": "R-05 exploration and curriculum",
        "canonical_board": CANONICAL_BOARD,
        "training_steps": steps,
        "eps_decay_steps": EPS_DECAY_STEPS,
        "seeds": list(seeds),
        "training_namespace": "train",
        "budget_note": (
            "fixture-scale budget, not a full retrain; epsilon decay "
            "scaled to 20000 steps for every arm so the schedule "
            "completes inside the budget; no arm replaces a deployed "
            "tier and nothing activates by default"),
        "arms": arms,
        "selection": selection,
        "final_test": {
            "namespace": FINAL_TEST_NAMESPACE,
            "start": FINAL_TEST_START,
            "count": FINAL_TEST_COUNT,
            "board": CANONICAL_BOARD,
            "note": ("the same canonical 12x12 test keys for every "
                     "arm and seed, read once after selection was "
                     "frozen on validation"),
        },
        "comparisons_vs_baseline": comparisons,
        "ood_panels": _ood_panels(),
        "human_comparison": None,
        "human_comparison_note": (
            "no human play was measured; no human-game comparison is "
            "claimed"),
        "obstacle_visibility_note": (
            "the DQN encoding carries no obstacle channel, so the "
            "length_obstacle_curriculum arm trains under partially "
            "observed walls; its result is read with that limit, and "
            "no maze or obstacle mode claim follows from it"),
    }
    validate_study_document(doc)
    return doc


def _close(a, b, tol=1e-9):
    return abs(a - b) <= tol


def validate_study_document(doc):
    """Recompute the document from its stored rows and traces.

    Raises ValueError on any inconsistency: a tampered score, a
    swapped selection, mismatched final-test keys, a trace that does
    not recompute its stage counts, an out-of-distribution panel
    carrying a learned score, or a human comparison appearing where
    none was measured."""
    if doc.get("schema_version") != STUDY_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported study schema_version "
            f"{doc.get('schema_version')!r}")
    if doc.get("canonical_board") != CANONICAL_BOARD:
        raise ValueError("canonical board must stay 12x12")
    if doc.get("human_comparison") is not None:
        raise ValueError(
            "human_comparison must be null: no human play was measured")
    arms = doc["arms"]
    if set(arms) != set(ARMS):
        raise ValueError(f"arms must be {sorted(ARMS)}, got {sorted(arms)}")
    seeds = doc["seeds"]
    expected_test_keys = tuple(
        k.label for k in episode_keys(FINAL_TEST_NAMESPACE,
                                      FINAL_TEST_START, FINAL_TEST_COUNT))
    expected_val_keys = tuple(
        k.label for k in episode_keys(VALIDATION_NAMESPACE,
                                      VALIDATION_START, VALIDATION_COUNT))
    for arm_name, arm in arms.items():
        if arm["config"] != ARMS[arm_name]:
            raise ValueError(f"arm {arm_name} config mismatch")
        stage_names = {s.name for s in curriculum_stages(
            ARMS[arm_name]["curriculum"])}
        for seed in seeds:
            run = arm["runs"][str(seed)]
            val_keys = tuple(r["episode_key"]
                             for r in run["validation_rows"])
            if val_keys != expected_val_keys:
                raise ValueError(
                    f"{arm_name} seed {seed} validation keys mismatch")
            test_keys = tuple(r["episode_key"]
                              for r in run["test_rows"])
            if test_keys != expected_test_keys:
                raise ValueError(
                    f"{arm_name} seed {seed} final-test keys are not "
                    f"the shared canonical keys")
            if not _close(run["validation_mean"], statistics.mean(
                    r["score"] for r in run["validation_rows"])):
                raise ValueError(
                    f"{arm_name} seed {seed} validation mean mismatch")
            if not _close(run["test_mean"], statistics.mean(
                    r["score"] for r in run["test_rows"])):
                raise ValueError(
                    f"{arm_name} seed {seed} test mean mismatch")
            trace = run["curriculum_trace"]
            if len(trace) != run["meta"]["episodes"]:
                raise ValueError(
                    f"{arm_name} seed {seed} trace length does not "
                    f"match completed episodes")
            counts = {}
            for row in trace:
                if row["namespace"] != "train":
                    raise ValueError(
                        "curriculum trace rows must come from the "
                        "training namespace only")
                if row["stage"] not in stage_names:
                    raise ValueError(
                        f"trace stage {row['stage']!r} is not in the "
                        f"{arm_name} curriculum")
                counts[row["stage"]] = counts.get(row["stage"], 0) + 1
            if counts != run["meta"]["curriculum_stage_episodes"]:
                raise ValueError(
                    f"{arm_name} seed {seed} stage counts do not "
                    f"recompute from the trace")
        pooled = _pooled_scores(arm, "test_rows")
        if not _close(arm["test_mean_pooled"], statistics.mean(pooled)):
            raise ValueError(f"{arm_name} pooled test mean mismatch")
        ci = mean_bootstrap_ci(pooled)
        for field in ("mean", "ci_low", "ci_high"):
            if not _close(arm["test_mean_ci"][field], ci[field]):
                raise ValueError(f"{arm_name} test CI {field} mismatch")
    # Selection recomputes from validation rows only.
    selection = doc["selection"]
    if selection["source"] != "validation" \
            or selection["in_sample_selection"] is not False:
        raise ValueError("selection must read validation only")
    validation_means = {
        name: statistics.mean(_pooled_scores(arm, "validation_rows"))
        for name, arm in arms.items()
    }
    for name, mean in validation_means.items():
        if not _close(selection["validation_means"][name], mean):
            raise ValueError(f"selection validation mean for {name} "
                             f"does not recompute")
    expected_pick = sorted(validation_means,
                           key=lambda n: (-validation_means[n], n))[0]
    if selection["arm"] != expected_pick:
        raise ValueError(
            f"selection arm {selection['arm']!r} is not the "
            f"validation pick {expected_pick!r}")
    baseline_scores = _pooled_scores(arms["baseline"], "test_rows")
    for arm_name, comparison in doc["comparisons_vs_baseline"].items():
        rebuilt = paired_bootstrap_ci(
            _pooled_scores(arms[arm_name], "test_rows"), baseline_scores)
        for field in ("mean_diff", "ci_low", "ci_high"):
            if not _close(comparison[field], rebuilt[field]):
                raise ValueError(
                    f"comparison {arm_name} {field} does not recompute")
    for panel in doc["ood_panels"]:
        if panel["label"] != "out_of_distribution":
            raise ValueError("OOD panels must carry the OOD label")
        learned = panel["learned_tier"]
        if learned["status"] != "not_evaluable" \
                or "mean_score" in learned:
            raise ValueError(
                "learned tier must stay not evaluable, with no score "
                "claim, on out-of-distribution panels")
        reference = panel["greedy_reference"]
        if not _close(reference["mean_score"], statistics.mean(
                r["score"] for r in reference["rows"])):
            raise ValueError("greedy reference mean does not recompute")
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=TRAINING_STEPS)
    ap.add_argument("--out", default=os.path.join(
        RUNS, "r05_curriculum_study.json"))
    args = ap.parse_args()
    doc = run_study(steps=args.steps)
    # Compact separators: the document carries full curriculum traces
    # and per-episode rows for twelve runs.
    with open(args.out, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
        f.write("\n")
    print(f"wrote {args.out}")
    print(f"selected on validation: {doc['selection']['arm']}")
    for name, arm in doc["arms"].items():
        ci = arm["test_mean_ci"]
        print(f"{name}: validation "
              f"{doc['selection']['validation_means'][name]:.2f}, "
              f"canonical test {arm['test_mean_pooled']:.2f} "
              f"[{ci['ci_low']:.2f}, {ci['ci_high']:.2f}]")
    for name, comp in doc["comparisons_vs_baseline"].items():
        print(f"{name} vs baseline: {comp['mean_diff']:+.2f} "
              f"[{comp['ci_low']:+.2f}, {comp['ci_high']:+.2f}]")


if __name__ == "__main__":
    main()
