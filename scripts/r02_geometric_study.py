"""R-02 geometric generalization study: symmetry, egocentric views, data.

Question: does the board symmetry that relative actions carry
(rotation invariance, reflection with left and right swapped) buy
held-out score or data efficiency, and does an egocentric
heading-aligned local tensor plus a global summary beat the absolute
full board? R-01 already showed a plain head-centred crop loses
badly; this study adds the heading alignment and the global summary
that crop lacked, and tests augmentation directly.

Design, bounded and seeded. The expert is the deterministic
GreedyPolicy, so every label is known and the study measures
imitation of a fixed teacher rather than a moving DQN target; that
is a fixture-scale comparison of representations, not a retrain of
any shipped tier, and nothing here activates by default. Four arms
share one small CNN shape, optimizer, batch size, learning rate and
gradient-step count at each budget:

- ``absolute``: full-board head/body/food/tail planes (the R-01 tail
  encoding) plus heading one-hot.
- ``egocentric``: heading-aligned 9x9 local tensor with a wall
  channel, plus the 10-value global summary.
- ``rotation``: absolute encoding, training transitions expanded by
  the four rotations (labels unchanged).
- ``reflection``: absolute encoding, training transitions expanded
  by the left-right mirror (left and right labels swapped).

Budgets count unique expert transitions (1,000 / 4,000 / 16,000,
nested prefixes grouped by source episode). Gradient steps are
matched across arms at each budget, so augmentation arms see the
same number of examples as the absolute arm and differ only in how
those examples are spread over the symmetry orbit; an epoch-matched
design would hand them more compute and confound the comparison.
Batches are class-balanced (equal draws per action class) for every
arm: expert labels are about 79% straight, and unbalanced batches
collapse the absolute arms to the majority class, which would
measure label imbalance rather than representation. The shared CNN
pools to 4x4, so within-quadrant position survives to the head.
Augmentation expands inside the training fold only, grouped by
source episode, and the leakage check runs before training.

Splits follow the P0-06 registry. Training transitions come from
train-namespace episodes; the data-efficiency curve reads validation
indices 500-559 (earlier studies used 0-299 and the search bench
starts at 300); the final read uses test indices 4000-4059, past
every index earlier studies report. The final read plays each
largest-budget model from the standard opening, from rotated
openings (the opening body, heading and food rotated by one, two
and three quarter turns), and from the mirrored opening. Those
transformed openings are built from test episodes only and never
enter training in any form; food respawns after the opening are
ordinary RNG draws in every condition.

Usage:
    PYTHONPATH=src:. python scripts/r02_geometric_study.py
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from narcade.experiment_seeds import (
    check_split_allocation,
    check_split_use,
    episode_keys,
)
from narcade.policies import GreedyPolicy
from narcade.snake import SnakeEnv
from narcade.transforms import (
    assert_no_group_leakage,
    encode_absolute,
    encode_egocentric,
    expand_augmentation,
    state_from_env,
    state_to_env,
    transform_state,
)
from scripts.statistical_benchmark import paired_bootstrap_ci, win_draw_loss

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")

STUDY_SCHEMA_VERSION = 1
ARMS = ("absolute", "egocentric", "rotation", "reflection")
BUDGETS = (1000, 4000, 16000)
SEEDS = (7, 8)
BATCH = 63  # divisible by the three action classes
LR = 1e-3
MAX_EVAL_STEPS = 600
CONDITIONS = ("standard", "rotated", "reflected")

TRAIN_START = 0
VALIDATION_START = 600
VALIDATION_COUNT = 60
TEST_START = 4000
TEST_COUNT = 60

_ARM_AUGMENTATION = {
    "absolute": "none",
    "egocentric": "none",
    "rotation": "rotation",
    "reflection": "reflection",
}
_ARM_CHANNELS = {"absolute": 4, "egocentric": 5, "rotation": 4,
                 "reflection": 4}
_ARM_SUMMARY_DIM = {"absolute": 4, "egocentric": 10, "rotation": 4,
                    "reflection": 4}


def gradient_steps(budget):
    """Matched compute: eight examples seen per unique transition."""
    return max(125, budget // 8)


class GeometricNet(nn.Module):
    """The shared study CNN: two convolutions, pool, summary, head."""

    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.conv1 = nn.Conv2d(_ARM_CHANNELS[arm], 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.head1 = nn.Linear(32 * 4 * 4 + _ARM_SUMMARY_DIM[arm], 64)
        self.head2 = nn.Linear(64, 3)

    def forward(self, spatial, summary):
        x = F.relu(self.conv1(spatial))
        x = F.relu(self.conv2(x))
        x = F.adaptive_avg_pool2d(x, (4, 4))
        x = torch.flatten(x, start_dim=1)
        x = torch.cat([x, summary], dim=1)
        return self.head2(F.relu(self.head1(x)))

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def _encode(arm, state):
    if arm == "egocentric":
        return encode_egocentric(state)
    return encode_absolute(state)


def collect_expert_transitions(max_transitions):
    """Greedy transitions from train episodes, grouped by episode.

    Episodes are collected whole, in index order, until the largest
    budget is covered; budgets then take nested prefixes, so a
    smaller budget is a strict subset of a larger one and no episode
    is split across budgets.
    """
    check_split_use("train", "training")
    expert = GreedyPolicy()
    samples = []
    index = TRAIN_START
    while len(samples) < max_transitions:
        key = episode_keys("train", index, 1)[0]
        env = SnakeEnv(seed=key.env_key)
        while not env.done and env.steps < MAX_EVAL_STEPS:
            action = expert.act(env)
            samples.append((state_from_env(env), action, key.label))
            env.step(action)
        index += 1
    return samples, index - TRAIN_START


def _budget_samples(samples, budget):
    """Nested prefix holding at least ``budget`` whole-episode samples.

    The prefix ends at an episode boundary, so the unique count can
    exceed the nominal budget by less than one episode; the exact
    count is what the study reports.
    """
    out = []
    for sample in samples:
        if len(out) >= budget and sample[2] != out[-1][2]:
            break
        out.append(sample)
    return out


def _dataset(arm, samples):
    expanded = expand_augmentation(samples, _ARM_AUGMENTATION[arm])
    spatial = []
    summary = []
    labels = []
    for state, action, _group in expanded:
        planes, vector = _encode(arm, state)
        spatial.append(planes)
        summary.append(vector)
        labels.append(action)
    return (np.stack(spatial).astype(np.float32),
            np.stack(summary).astype(np.float32),
            np.asarray(labels, dtype=np.int64),
            len(expanded))


_DATASET_CACHE = {}


def _cached_dataset(arm, samples, budget):
    key = (arm, budget)
    if key not in _DATASET_CACHE:
        _DATASET_CACHE[key] = _dataset(arm, samples)
    return _DATASET_CACHE[key]


def train_arm(arm, samples, budget, seed):
    """Train one arm at one budget and seed; return (net, expanded)."""
    spatial, summary, labels, expanded_count = _cached_dataset(
        arm, samples, budget)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = GeometricNet(arm)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    x = torch.from_numpy(spatial)
    s = torch.from_numpy(summary)
    y = torch.from_numpy(labels)
    by_class = [np.flatnonzero(labels == c) for c in range(3)]
    for _step in range(gradient_steps(budget)):
        idx = torch.from_numpy(np.concatenate([
            rng.choice(by_class[c], size=BATCH // 3) for c in range(3)]))
        loss = F.cross_entropy(net(x[idx], s[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    return net, expanded_count


def _batched_actions(net, arm, envs):
    spatial = []
    summary = []
    for env in envs:
        planes, vector = _encode(arm, state_from_env(env))
        spatial.append(planes)
        summary.append(vector)
    with torch.no_grad():
        logits = net(torch.from_numpy(np.stack(spatial).astype(np.float32)),
                     torch.from_numpy(np.stack(summary).astype(np.float32)))
    return logits.argmax(1).tolist()


def evaluate_openings(net, arm, openings):
    """Play greedy from each (env) opening; return per-episode scores.

    Episodes advance in lockstep with batched forwards, capped at
    MAX_EVAL_STEPS so a looping policy terminates. The cap is part
    of the protocol and applies to every arm and condition.
    """
    envs = list(openings)
    active = [True] * len(envs)
    for _step in range(MAX_EVAL_STEPS):
        live = [i for i, on in enumerate(active) if on]
        if not live:
            break
        actions = _batched_actions(net, arm, [envs[i] for i in live])
        for i, action in zip(live, actions):
            _state, _reward, done, _info = envs[i].step(action)
            if done:
                active[i] = False
    return [env.score for env in envs]


def _openings(keys, condition):
    """Fresh envs for a condition, built from the episode openings.

    The standard opening is the constructor opening. Rotated and
    reflected openings transform that opening state; the respawn RNG
    is seeded from the same episode key in every condition, so
    conditions differ only in the opening geometry.
    """
    envs = []
    for key in keys:
        base = SnakeEnv(seed=key.env_key)
        state = state_from_env(base)
        if condition == "standard":
            envs.append(base)
        elif condition == "rotated":
            for quarter_turns in (1, 2, 3):
                envs.append(state_to_env(
                    transform_state(state, quarter_turns),
                    seed=key.env_key))
        elif condition == "reflected":
            envs.append(state_to_env(
                transform_state(state, 0, reflect=True),
                seed=key.env_key))
        else:
            raise ValueError(f"unknown condition {condition!r}")
    return envs


def _expert_scores(keys):
    expert = GreedyPolicy()
    scores = []
    for key in keys:
        env = SnakeEnv(seed=key.env_key)
        while not env.done and env.steps < MAX_EVAL_STEPS:
            env.step(expert.act(env))
        scores.append(env.score)
    return scores


_AGREEMENT_CACHE = {}


def _expert_agreement(net, arm, keys):
    """Fraction of held-out expert states where the net matches."""
    if arm not in _AGREEMENT_CACHE:
        expert = GreedyPolicy()
        states = []
        labels = []
        for key in keys:
            env = SnakeEnv(seed=key.env_key)
            while not env.done and env.steps < MAX_EVAL_STEPS:
                action = expert.act(env)
                states.append(state_from_env(env))
                labels.append(action)
                env.step(action)
        spatial = []
        summary = []
        for state in states:
            planes, vector = _encode(arm, state)
            spatial.append(planes)
            summary.append(vector)
        _AGREEMENT_CACHE[arm] = (
            np.stack(spatial).astype(np.float32),
            np.stack(summary).astype(np.float32),
            labels)
    spatial, summary, labels = _AGREEMENT_CACHE[arm]
    correct = 0
    for start in range(0, len(labels), 512):
        with torch.no_grad():
            logits = net(
                torch.from_numpy(spatial[start:start + 512]),
                torch.from_numpy(summary[start:start + 512]))
        predicted = logits.argmax(1).tolist()
        correct += sum(1 for p, y in zip(predicted, labels[start:start + 512])
                       if p == y)
    return correct / len(labels)


def _verdict_from_ci(ci):
    if ci["ci_low"] > 0:
        return "helps"
    if ci["ci_high"] < 0:
        return "hurts"
    return "no measurable difference at this budget"


def run_study(out_dir):
    check_split_use("validation", "tuning")
    check_split_use("test", "final")
    check_split_allocation("validation", VALIDATION_START,
                           VALIDATION_COUNT, "R-02")
    check_split_allocation("test", TEST_START, TEST_COUNT, "R-02")
    validation_keys = episode_keys("validation", VALIDATION_START,
                                   VALIDATION_COUNT)
    test_keys = episode_keys("test", TEST_START, TEST_COUNT)
    samples, train_episodes = collect_expert_transitions(max(BUDGETS))
    held_out_groups = [(None, None, key.label)
                       for key in validation_keys + test_keys]
    # The leakage guard runs on the expanded training fold, so a
    # transform of any held-out episode would fail here by group id.
    for arm in ARMS:
        expanded = expand_augmentation(samples, _ARM_AUGMENTATION[arm])
        assert_no_group_leakage(expanded, held_out_groups)

    data_efficiency = {arm: [] for arm in ARMS}
    final_nets = {}
    for budget in BUDGETS:
        budget_samples = _budget_samples(samples, budget)
        for arm in ARMS:
            scores_by_seed = {}
            agreement_by_seed = {}
            expanded_count = None
            for seed in SEEDS:
                net, expanded_count = train_arm(
                    arm, budget_samples, budget, seed)
                scores = evaluate_openings(
                    net, arm, _openings(validation_keys, "standard"))
                scores_by_seed[str(seed)] = scores
                agreement_by_seed[str(seed)] = _expert_agreement(
                    net, arm, validation_keys)
                if budget == max(BUDGETS):
                    final_nets[(arm, seed)] = net
                print(f"{arm} budget {budget} seed {seed}: validation "
                      f"mean {statistics.mean(scores):.2f}, expert "
                      f"agreement {agreement_by_seed[str(seed)]:.3f}",
                      flush=True)
            pooled = [s for seed in SEEDS
                      for s in scores_by_seed[str(seed)]]
            data_efficiency[arm].append({
                "budget": budget,
                "unique_transitions": len(budget_samples),
                "expanded_transitions": expanded_count,
                "gradient_steps": gradient_steps(budget),
                "validation_scores_by_seed": scores_by_seed,
                "validation_mean_by_seed": {
                    str(seed): statistics.mean(scores_by_seed[str(seed)])
                    for seed in SEEDS},
                "validation_mean": statistics.mean(pooled),
                "expert_agreement_by_seed": agreement_by_seed,
            })

    final_test = {}
    for arm in ARMS:
        final_test[arm] = {}
        for condition in CONDITIONS:
            scores_by_seed = {}
            for seed in SEEDS:
                scores = evaluate_openings(
                    final_nets[(arm, seed)], arm,
                    _openings(test_keys, condition))
                scores_by_seed[str(seed)] = scores
            pooled = [s for seed in SEEDS
                      for s in scores_by_seed[str(seed)]]
            final_test[arm][condition] = {
                "scores_by_seed": scores_by_seed,
                "mean_by_seed": {
                    str(seed): statistics.mean(scores_by_seed[str(seed)])
                    for seed in SEEDS},
                "mean": statistics.mean(pooled),
                "n": len(pooled),
            }
            print(f"final {arm} {condition}: mean "
                  f"{final_test[arm][condition]['mean']:.2f} "
                  f"(n={len(pooled)})", flush=True)
    paired_vs_absolute = {}
    for arm in ARMS:
        if arm == "absolute":
            continue
        paired_vs_absolute[arm] = {}
        for condition in CONDITIONS:
            arm_scores = [s for seed in SEEDS for s in
                          final_test[arm][condition]["scores_by_seed"]
                          [str(seed)]]
            base_scores = [s for seed in SEEDS for s in
                           final_test["absolute"][condition]
                           ["scores_by_seed"][str(seed)]]
            pair = paired_bootstrap_ci(arm_scores, base_scores)
            counts = win_draw_loss(arm_scores, base_scores)
            paired_vs_absolute[arm][condition] = {
                "mean_diff": pair["mean_diff"],
                "ci_low": pair["ci_low"],
                "ci_high": pair["ci_high"],
                "wins": counts["wins"],
                "draws": counts["draws"],
                "losses": counts["losses"],
                "n": counts["n"],
                "verdict": _verdict_from_ci(pair),
            }

    expert_validation = _expert_scores(validation_keys)
    expert_test = _expert_scores(test_keys)
    doc = {
        "schema_version": STUDY_SCHEMA_VERSION,
        "arms": list(ARMS),
        "budgets": list(BUDGETS),
        "seeds": list(SEEDS),
        "protocol": {
            "expert": "GreedyPolicy (deterministic heuristic teacher)",
            "task": "supervised imitation of the expert, fixture scale",
            "batch": BATCH,
            "batch_sampling": "class-balanced, equal draws per "
                              "action class, every arm",
            "pool_size": 4,
            "learning_rate": LR,
            "gradient_steps_rule": "max(125, budget // 8), matched "
                                   "across arms at each budget",
            "max_eval_steps": MAX_EVAL_STEPS,
            "train_namespace": "train",
            "train_start": TRAIN_START,
            "train_episodes_collected": train_episodes,
            "validation": {"namespace": "validation",
                           "start": VALIDATION_START,
                           "count": VALIDATION_COUNT},
            "final_test": {"namespace": "test", "start": TEST_START,
                           "count": TEST_COUNT},
            "conditions": list(CONDITIONS),
            "augmentation": dict(_ARM_AUGMENTATION),
            "leakage_rule": "augmentation expands inside the training "
                            "fold only, grouped by source episode; "
                            "transformed final-test openings are built "
                            "from test episodes and never trained on",
            "params_by_arm": {arm: GeometricNet(arm).num_params()
                              for arm in ARMS},
        },
        "expert_reference": {
            "validation_scores": expert_validation,
            "validation_mean": statistics.mean(expert_validation),
            "test_scores": expert_test,
            "test_mean": statistics.mean(expert_test),
        },
        "data_efficiency": data_efficiency,
        "final_test": final_test,
        "paired_vs_absolute": paired_vs_absolute,
    }
    validate_r02_study_document(doc)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "r02_geometric_study.json"), "w") as f:
        json.dump(doc, f, indent=2)
    return doc


def validate_r02_study_document(doc):
    """Recompute every stored summary from the stored rows.

    Returns the document unchanged on success; raises ValueError
    naming the first mismatch. Paired intervals are deterministic
    under the shared bootstrap seed, so they recompute exactly.
    """
    if not isinstance(doc, dict):
        raise ValueError("R-02 study document must be a JSON object")
    if doc.get("schema_version") != STUDY_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported R-02 study schema_version "
            f"{doc.get('schema_version')!r}")
    if doc.get("arms") != list(ARMS) or doc.get("budgets") != list(BUDGETS) \
            or doc.get("seeds") != list(SEEDS):
        raise ValueError("R-02 study arms, budgets or seeds do not match")
    expert = doc.get("expert_reference", {})
    for name in ("validation", "test"):
        scores = expert.get(f"{name}_scores", [])
        if not scores or abs(
                statistics.mean(scores) - expert[f"{name}_mean"]) > 1e-9:
            raise ValueError(
                f"R-02 expert {name} mean does not recompute")
    for arm in ARMS:
        curve = doc["data_efficiency"][arm]
        if [row["budget"] for row in curve] != list(BUDGETS):
            raise ValueError(f"R-02 {arm} curve budgets do not match")
        for row in curve:
            if row["gradient_steps"] != gradient_steps(row["budget"]):
                raise ValueError(f"R-02 {arm} gradient steps do not match")
            pooled = []
            for seed in SEEDS:
                scores = row["validation_scores_by_seed"][str(seed)]
                if len(scores) != VALIDATION_COUNT:
                    raise ValueError(
                        f"R-02 {arm} seed {seed} holds {len(scores)} "
                        f"validation scores, expected {VALIDATION_COUNT}")
                if abs(statistics.mean(scores)
                       - row["validation_mean_by_seed"][str(seed)]) > 1e-9:
                    raise ValueError(
                        f"R-02 {arm} seed {seed} validation mean does "
                        "not recompute")
                pooled.extend(scores)
            if abs(statistics.mean(pooled)
                   - row["validation_mean"]) > 1e-9:
                raise ValueError(
                    f"R-02 {arm} pooled validation mean does not "
                    "recompute")
    expected_n = {"standard": TEST_COUNT * len(SEEDS),
                  "rotated": 3 * TEST_COUNT * len(SEEDS),
                  "reflected": TEST_COUNT * len(SEEDS)}
    for arm in ARMS:
        for condition in CONDITIONS:
            cell = doc["final_test"][arm][condition]
            pooled = []
            for seed in SEEDS:
                scores = cell["scores_by_seed"][str(seed)]
                pooled.extend(scores)
                if abs(statistics.mean(scores)
                       - cell["mean_by_seed"][str(seed)]) > 1e-9:
                    raise ValueError(
                        f"R-02 {arm} {condition} seed {seed} mean does "
                        "not recompute")
            if len(pooled) != expected_n[condition] \
                    or cell["n"] != expected_n[condition]:
                raise ValueError(
                    f"R-02 {arm} {condition} n does not match")
            if abs(statistics.mean(pooled) - cell["mean"]) > 1e-9:
                raise ValueError(
                    f"R-02 {arm} {condition} mean does not recompute")
    for arm in ARMS:
        if arm == "absolute":
            continue
        for condition in CONDITIONS:
            arm_scores = [s for seed in SEEDS for s in
                          doc["final_test"][arm][condition]
                          ["scores_by_seed"][str(seed)]]
            base_scores = [s for seed in SEEDS for s in
                           doc["final_test"]["absolute"][condition]
                           ["scores_by_seed"][str(seed)]]
            pair = paired_bootstrap_ci(arm_scores, base_scores)
            counts = win_draw_loss(arm_scores, base_scores)
            stored = doc["paired_vs_absolute"][arm][condition]
            for key in ("mean_diff", "ci_low", "ci_high"):
                if abs(stored[key] - pair[key]) > 1e-9:
                    raise ValueError(
                        f"R-02 paired {arm} {condition} {key} does not "
                        "recompute")
            for key in ("wins", "draws", "losses", "n"):
                if stored[key] != counts[key]:
                    raise ValueError(
                        f"R-02 paired {arm} {condition} {key} does not "
                        "recompute")
            if stored["verdict"] != _verdict_from_ci(pair):
                raise ValueError(
                    f"R-02 paired {arm} {condition} verdict does not "
                    "recompute")
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=RUNS)
    args = ap.parse_args()
    torch.set_num_threads(2)
    doc = run_study(args.out)
    print("data-efficiency (validation mean by budget):")
    for arm in ARMS:
        curve = doc["data_efficiency"][arm]
        print(f"  {arm}: " + ", ".join(
            f"{row['unique_transitions']} -> {row['validation_mean']:.2f}"
            for row in curve))
    print("final test paired vs absolute:")
    for arm, by_condition in doc["paired_vs_absolute"].items():
        for condition, cell in by_condition.items():
            print(f"  {arm} {condition}: {cell['mean_diff']:+.2f} "
                  f"[{cell['ci_low']:+.2f}, {cell['ci_high']:+.2f}] "
                  f"-> {cell['verdict']}")


if __name__ == "__main__":
    main()
