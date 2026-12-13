"""R-06 risk-aware behavior study: how episodes end, per model version.

Question: when each policy's episode ends, what ends it? Mean score
cannot distinguish wall deaths from self-traps, food pursuit into
space too small for the body, oscillatory loops that burn the step
limit, or deaths a few moves before a body segment would have
vacated. This study records traces for distinct model versions on
the same held-out episodes, labels every trace with the deterministic
definitions in narcade.risk_labels, and reports score alongside
terminal-risk metrics in one row per model version.

Design, bounded and seeded. Four model versions play the same 100
test episodes (indices 5000-5099, allocated to R-06 in the split
registry): random, greedy, the tabular Rookie table, and the Pro DQN
weights. Learned artifacts are identified by SHA-256 of the committed
file, so a row can never be mistaken for a different checkpoint.
Every policy is built fresh per episode from the episode policy key,
and the constructor opening is played as-is, matching keyed
evaluation. Nothing here changes a policy: the labeler is diagnostic
only and no handcrafted move rule enters any tier.

The auxiliary terminal-risk head is a separately measured model. It
is a logistic regression over state features (escape ratio, length
ratio, lethal-move fraction, food and tail distance, wall distance,
blocked-neighbor fraction) predicting death within 10 steps. It trains on traces
from train-namespace episodes only (75 episodes per model version,
indices 0-74), with fixed hyperparameters declared here and no
tuning read of any split, and it is evaluated once on the test
traces against the constant training prevalence and a single-feature
escape-volume ranking. It is not wired into any policy; a good AUC
would justify a future separately trained model, not a quiet rule
inserted into Pro.

Conclusions report measured terminal risk on these episodes only.
No row in this document claims a policy cannot fail, and
check_no_safety_claim enforces that in code.

Usage:
    PYTHONPATH=src:. python scripts/r06_risk_study.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

from narcade.experiment_seeds import (
    check_split_allocation,
    check_split_use,
    episode_keys,
)
from narcade.policies import GreedyPolicy, QTablePolicy, RandomPolicy
from narcade.risk_labels import (
    check_no_safety_claim,
    evaluate_risk_head,
    label_definitions,
    label_trace,
    record_episode,
    risk_dataset,
    summarize_labels,
    train_risk_head,
)
from narcade.snake import SnakeEnv
from scripts.evaluate import DQNPolicy

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")

STUDY_SCHEMA_VERSION = 1
TEST_START = 5000
TEST_COUNT = 100
TRAIN_START = 0
TRAIN_PER_POLICY = 75
MODEL_NAMES = ("random", "greedy", "rookie", "pro")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_versions(runs_dir=RUNS):
    """Distinct evaluated model versions, identified by artifact hash
    where a learned artifact exists."""
    qtable_path = os.path.join(runs_dir, "qtable.json")
    dqn_path = os.path.join(runs_dir, "dqn_weights.json")
    return {
        "random": {
            "kind": "uniform random baseline",
            "artifact": None,
            "sha256": None,
            "version": "random-v1 (per-episode policy key)",
        },
        "greedy": {
            "kind": "heuristic baseline",
            "artifact": None,
            "sha256": None,
            "version": "greedy-v1 (Manhattan food pursuit)",
        },
        "rookie": {
            "kind": "tabular Q-learning",
            "artifact": "runs/qtable.json",
            "sha256": _sha256(qtable_path),
            "version": "rookie-qtable-" + _sha256(qtable_path)[:12],
        },
        "pro": {
            "kind": "DQN (frozen MLP)",
            "artifact": "runs/dqn_weights.json",
            "sha256": _sha256(dqn_path),
            "version": "pro-dqn-" + _sha256(dqn_path)[:12],
        },
    }


def _policy_factory(name, runs_dir=RUNS):
    """Fresh policy per episode, seeded from the episode policy key
    where the policy is stochastic."""
    if name == "random":
        return lambda key: RandomPolicy(seed=key.policy_key).act
    if name == "greedy":
        return lambda key: GreedyPolicy().act
    if name == "rookie":
        with open(os.path.join(runs_dir, "qtable.json")) as f:
            qtable = json.load(f)
        return lambda key: QTablePolicy(qtable).act
    if name == "pro":
        policy = DQNPolicy(os.path.join(runs_dir, "dqn_weights.json"))
        return lambda key: policy.act
    raise ValueError(f"unknown model {name!r}")


def record_model_traces(name, keys, model_id, runs_dir=RUNS):
    factory = _policy_factory(name, runs_dir)
    traces = []
    for key in keys:
        env = SnakeEnv(seed=key.env_key)
        traces.append(record_episode(
            factory(key), env, key.label, model_id))
    return traces


def build_study(test_count=TEST_COUNT, train_per_policy=TRAIN_PER_POLICY,
                runs_dir=RUNS):
    check_split_use("test", "final")
    check_split_use("train", "training")
    check_split_allocation("test", TEST_START, test_count, "R-06")
    versions = model_versions(runs_dir)
    test_keys = episode_keys("test", TEST_START, test_count)
    train_keys = episode_keys("train", TRAIN_START, train_per_policy)

    models = {}
    test_traces = []
    train_traces = []
    for name in MODEL_NAMES:
        model_id = versions[name]["version"]
        traces = record_model_traces(name, test_keys, model_id, runs_dir)
        test_traces.extend(traces)
        rows = [label_trace(trace) for trace in traces]
        models[name] = {
            "model_version": versions[name],
            "score_and_terminal_risk": summarize_labels(rows),
            "episodes": rows,
        }
        train_traces.extend(
            record_model_traces(name, train_keys, model_id, runs_dir))

    train_features, train_labels = risk_dataset(train_traces)
    head = train_risk_head(train_features, train_labels)
    test_features, test_labels = risk_dataset(test_traces)
    head_metrics = evaluate_risk_head(head, test_features, test_labels)

    document = {
        "schema_version": STUDY_SCHEMA_VERSION,
        "study": "R-06 risk-aware behavior, survival and loop escape",
        "canonical_board": {"width": 12, "height": 12},
        "definitions": label_definitions(),
        "test_episodes": {
            "namespace": "test",
            "start": TEST_START,
            "count": test_count,
            "paired_across_models": True,
        },
        "risk_head_training_episodes": {
            "namespace": "train",
            "start": TRAIN_START,
            "per_model": train_per_policy,
            "models": list(MODEL_NAMES),
        },
        "models": models,
        "auxiliary_risk_head": {
            "kind": "logistic regression over state features",
            "wired_into_policy": False,
            "head": head,
            "held_out_test_metrics": head_metrics,
        },
        "conclusions": _conclusions(models, head_metrics),
        "limitations": [
            "Labels are deterministic functions of recorded traces on "
            "the canonical 12x12 board; they describe these episodes "
            "and do not bound behavior on other boards or openings.",
            "Escape volume is a one-step flood fill with the tail "
            "treated as vacating; it does not model the body unwinding "
            "over several moves, so low escape is a risk marker, not "
            "a proof that death was forced.",
            "The auxiliary head is measured separately and changes no "
            "policy; using it inside a policy would need its own "
            "separately trained and evaluated model.",
        ],
    }
    return check_no_safety_claim(document)


def _conclusions(models, head_metrics):
    rows = {name: models[name]["score_and_terminal_risk"]
            for name in MODEL_NAMES}
    best_score = max(MODEL_NAMES, key=lambda name: rows[name]["mean_score"])
    death_rates = {rows[name]["death_rate"] for name in MODEL_NAMES}
    if len(death_rates) == 1:
        death_note = (
            f"every model version ended in death in "
            f"{death_rates.pop()} of episodes, so the measured "
            "difference between versions is how they died, not "
            "whether they died")
    else:
        lowest_death = min(
            MODEL_NAMES, key=lambda name: rows[name]["death_rate"])
        death_note = (
            f"{lowest_death} had the lowest measured death rate "
            f"({rows[lowest_death]['death_rate']})")
    conclusions = [
        f"On the paired test episodes, {best_score} posted the "
        f"highest mean score ({rows[best_score]['mean_score']}) and "
        f"{death_note}; the per-model rows report score and "
        "cause-specific terminal risk together so the trade-off "
        "reads directly.",
    ]
    for name in MODEL_NAMES:
        causes = rows[name]["primary_cause_rates"]
        dominant = max(causes, key=lambda cause: causes[cause])
        conclusions.append(
            f"{name}: mean score {rows[name]['mean_score']}, death "
            f"rate {rows[name]['death_rate']}, timeout rate "
            f"{rows[name]['timeout_rate']}, most common ending "
            f"{dominant} ({causes[dominant]} of episodes), "
            f"oscillatory-loop label rate "
            f"{rows[name]['label_rates']['oscillatory_loop']}, "
            f"food-pursuit low-escape label rate "
            f"{rows[name]['label_rates']['food_pursuit_low_escape']}, "
            f"body-tail-timing label rate "
            f"{rows[name]['label_rates']['body_tail_timing']}.")
    conclusions.append(
        f"The auxiliary terminal-risk head reached held-out AUC "
        f"{head_metrics['auc']} against {head_metrics['escape_only_auc']} "
        f"for the escape-volume ranking alone, with Brier score "
        f"{head_metrics['brier']} against "
        f"{head_metrics['base_rate_brier']} for the constant training "
        "prevalence. It remains a separately measured predictor; no "
        "policy uses it.")
    return conclusions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(RUNS,
                                                  "r06_risk_study.json"))
    ap.add_argument("--test-count", type=int, default=TEST_COUNT)
    ap.add_argument("--train-per-policy", type=int,
                    default=TRAIN_PER_POLICY)
    args = ap.parse_args()
    document = build_study(test_count=args.test_count,
                           train_per_policy=args.train_per_policy)
    with open(args.out, "w") as f:
        json.dump(document, f, indent=2)
        f.write("\n")
    for name in MODEL_NAMES:
        row = document["models"][name]["score_and_terminal_risk"]
        print(f"{name:8s} score={row['mean_score']:.2f} "
              f"death={row['death_rate']:.2f} "
              f"timeout={row['timeout_rate']:.2f} "
              f"causes={row['primary_cause_rates']}")
    metrics = document["auxiliary_risk_head"]["held_out_test_metrics"]
    print(f"risk head: auc={metrics['auc']} "
          f"escape_only_auc={metrics['escape_only_auc']} "
          f"brier={metrics['brier']} "
          f"base_rate_brier={metrics['base_rate_brier']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
