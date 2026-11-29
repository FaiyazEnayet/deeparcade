"""Research-grade model selection and ensembling (Stage 3 deeparcade R-09).

Candidates are the nine DA8 nets: three architectures (MLP control,
plain CNN, residual CNN) trained at the same 300,000-step budget on
three seeds each (7, 8, 9). Nothing is retrained here; the study is
selection and ensembling over committed artifacts.

Protocol, committed in runs/selection_protocol.json before the run:

- Selection reads the validation split only (indices 0-199). The
  selection rule is the highest validation mean, ties broken by
  candidate name. The same rule picks the best single, the best
  three-seed ensemble, and the two plain-CNN seeds that form the
  equal-parameter challenger.
- Ensembles average Q-values across same-architecture member nets and
  act greedily on the mean. No member is dropped without a recorded
  reason; the registry lists every candidate as retained.
- The final test reads fresh test indices 500-699 once, after the
  selection is frozen. Those indices were never read by any earlier
  study: DA8 used test 0-499, DA6 generalization used test 2000-2199,
  the P1-05 imitation arm used test 0-99.
- Equal budgets are judged against the best single (the best residual
  CNN seed on validation): the equal-parameter challenger is the
  two-seed plain-CNN ensemble (27,590 params, inside the single's
  32,291 budget); the equal-latency challenger is the three-seed MLP
  ensemble (its measured decisions per second must be at least the
  single's rate). Plain single-vs-ensemble numbers are reported
  alongside at their true 3x cost, not as equal-budget claims.
- Variance across runs is the per-architecture across-seed mean and
  sample standard deviation of the validation means.

The study document (runs/selection_study.json) is built in two
phases: validation first, with the frozen selection recorded and the
test section null; then the single final-test read fills the test
section once. attach_final_test refuses a second fill, and
validate_study_document recomputes every stored mean, interval and
frozen pick from the stored rows, so a tampered score, a changed
pick, or a post-test addition fails loudly.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import statistics

import numpy as np

from narcade.experiment_seeds import check_split_use, episode_keys
from scripts.compare_cnn_dqn import benchmark_policy
from scripts.evaluate import CNNDQNPolicy, DQNPolicy, run_keyed_episodes
from scripts.statistical_benchmark import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CONFIDENCE,
    mean_bootstrap_ci,
    paired_bootstrap_ci,
    select_best_on_validation,
    win_draw_loss,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")

PROTOCOL_SCHEMA_VERSION = 1
STUDY_SCHEMA_VERSION = 1
REGISTRY_SCHEMA_VERSION = 1

CANDIDATE_ARCHITECTURES = ("mlp_control", "cnn_dqn_plain", "cnn_dqn_residual")
CANDIDATE_SEEDS = (7, 8, 9)
TRAINING_STEPS = 300000

SELECTION_NAMESPACE = "validation"
SELECTION_START = 0
SELECTION_COUNT = 200
FINAL_TEST_NAMESPACE = "test"
FINAL_TEST_START = 500
FINAL_TEST_COUNT = 200

# Test indices already read by earlier studies, which the final test
# must not reuse: DA8 used test 0-499, DA6 generalization used test
# 2000-2199, the P1-05 imitation arm used test 0-99.
USED_TEST_RANGES = ((0, 499), (2000, 2199))

# Parameter budgets, measured from the committed artifacts before the
# run: residual CNN 32,291 params, plain CNN 13,795 params, so the
# two-seed plain ensemble costs 27,590 params.
REFERENCE_PARAMS = 32291
CHALLENGER_PARAMS = 27590

ENSEMBLE_NAMES = {
    "mlp_control": "ensemble_mlp_control_3seed",
    "cnn_dqn_plain": "ensemble_cnn_dqn_plain_3seed",
    "cnn_dqn_residual": "ensemble_cnn_dqn_residual_3seed",
}
TWO_SEED_PLAIN_NAME = "ensemble_cnn_dqn_plain_2seed"


def candidate_definitions():
    """The nine candidates, sorted by name.

    Each entry names the architecture, the training seed, and the
    committed weights and meta files under runs/."""
    defs = []
    for arch in CANDIDATE_ARCHITECTURES:
        for seed in CANDIDATE_SEEDS:
            name = f"{arch}_seed{seed}"
            defs.append({
                "name": name,
                "architecture": arch,
                "seed": seed,
                "weights_file": f"{name}_weights.json",
                "meta_file": f"{name}_meta.json",
            })
    return sorted(defs, key=lambda d: d["name"])


def sha256_file(path):
    """SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_meta(runs_dir, entry):
    path = os.path.join(runs_dir, entry["meta_file"])
    if not os.path.exists(path):
        raise ValueError(
            f"candidate {entry['name']!r} is missing its meta file: {path}")
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    for field in ("steps", "episodes", "seed", "seconds", "final_mean100"):
        if field not in meta:
            raise ValueError(
                f"candidate {entry['name']!r} meta file is missing "
                f"{field!r}: {path}")
    if meta["seed"] != entry["seed"]:
        raise ValueError(
            f"candidate {entry['name']!r} meta seed {meta['seed']!r} != "
            f"candidate seed {entry['seed']!r}")
    if meta["steps"] != TRAINING_STEPS:
        raise ValueError(
            f"candidate {entry['name']!r} trained {meta['steps']!r} steps, "
            f"expected {TRAINING_STEPS}; the registry covers the DA8 "
            f"300,000-step candidates only")
    return meta


def _candidate_params(entry, runs_dir):
    """Parameter count from the loaded net, checked against the meta
    file when the meta file records one."""
    policy = load_candidate_policy(entry, runs_dir)
    params = policy_params(policy)
    return params


def load_candidate_policy(entry, runs_dir):
    """Load one candidate through its strict checkpoint loader.

    MLP controls load through scripts.train_dqn.load_checkpoint (via
    DQNPolicy); CNN candidates through narcade.models.load_cnn_checkpoint
    (via CNNDQNPolicy). A corrupt checkpoint raises here, never a
    silently partial net."""
    path = os.path.join(
        runs_dir, entry.get("weights_file", entry.get("artifact")))
    if not os.path.exists(path):
        raise ValueError(
            f"candidate {entry['name']!r} weights file missing: {path}")
    if entry["architecture"] == "mlp_control":
        return DQNPolicy(path)
    return CNNDQNPolicy(path)


def policy_params(policy):
    """Parameter count of a loaded policy's net."""
    return sum(p.numel() for p in policy.net.parameters())


def build_candidate_registry(runs_dir):
    """Registry retaining all nine candidates, plus comparators.

    Every candidate carries its architecture, seed, training steps,
    episodes, seconds and final mean-100 from its meta file, its
    parameter count computed from the loaded net (checked against the
    meta file when the meta records one), the artifact SHA-256 of the
    weights file bytes, and the weights SHA-256 recorded inside the
    checkpoint document. Comparators (frozen MLP, Rookie, Greedy) are
    listed separately with role "comparator": they are baselines, not
    selection candidates. "excluded" is empty: no candidate is dropped,
    and any future exclusion must be recorded here with a reason."""
    candidates = []
    for entry in candidate_definitions():
        meta = _load_meta(runs_dir, entry)
        weights_path = os.path.join(runs_dir, entry["weights_file"])
        with open(weights_path, encoding="utf-8") as f:
            doc = json.load(f)
        if "weights_sha256" not in doc:
            raise ValueError(
                f"candidate {entry['name']!r} weights document has no "
                f"weights_sha256")
        params = _candidate_params(entry, runs_dir)
        if "params" in meta and meta["params"] != params:
            raise ValueError(
                f"candidate {entry['name']!r} meta params {meta['params']!r} "
                f"!= computed params {params}")
        candidates.append({
            "name": entry["name"],
            "architecture": entry["architecture"],
            "seed": entry["seed"],
            "status": "retained",
            "training_steps": meta["steps"],
            "training_episodes": meta["episodes"],
            "training_seconds": meta["seconds"],
            "final_mean100": meta["final_mean100"],
            "params": params,
            "artifact": entry["weights_file"],
            "artifact_sha256": sha256_file(weights_path),
            "weights_sha256": doc["weights_sha256"],
        })
    comparators = []
    for name, artifact in (("mlp_frozen", "dqn_weights.json"),
                           ("rookie", "qtable.json"),
                           ("greedy", None)):
        item = {"name": name, "role": "comparator", "artifact": artifact}
        if artifact is not None:
            item["artifact_sha256"] = sha256_file(
                os.path.join(runs_dir, artifact))
        comparators.append(item)
    return {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "generated_by": "scripts/model_selection.py",
        "candidates": candidates,
        "comparators": comparators,
        "excluded": [],
    }


class EnsemblePolicy:
    """Action averaging over same-architecture member nets.

    The ensemble's Q-values are the member mean; its action is the
    greedy argmax of that mean with the first-max tie-break. Members
    must share one policy class (MLP nets average with MLP nets, CNN
    nets with CNN nets) so the average is over one architecture, and
    at least two members are required. Combined parameter count is the
    sum of the member counts."""

    def __init__(self, members, name):
        if len(members) < 2:
            raise ValueError(
                f"ensemble {name!r} needs at least 2 members, got "
                f"{len(members)}")
        first = type(members[0])
        for member in members[1:]:
            if type(member) is not first:
                raise ValueError(
                    f"ensemble {name!r} mixes policy classes "
                    f"{first.__name__} and {type(member).__name__}; "
                    f"ensembles average one architecture only")
        for member in members:
            if not callable(getattr(member, "q_values", None)):
                raise ValueError(
                    f"ensemble member {member!r} has no q_values method")
        self.members = list(members)
        self.name = name
        self.params = sum(policy_params(m) for m in members)

    def q_values(self, env):
        """Mean Q-values across members, as floats."""
        total = None
        for member in self.members:
            q = np.asarray(member.q_values(env), dtype=np.float64)
            total = q if total is None else total + q
        return [float(v) for v in (total / len(self.members)).tolist()]

    def act(self, env):
        return int(np.argmax(np.asarray(self.q_values(env))))


def build_selection_protocol():
    """The committed validation protocol, as a document.

    This must equal runs/selection_protocol.json exactly; the test
    suite checks the committed file against this builder, so the file
    and the code can never drift apart."""
    return {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "generated_by": "scripts/model_selection.py",
        "selection": {
            "namespace": SELECTION_NAMESPACE,
            "start_index": SELECTION_START,
            "count": SELECTION_COUNT,
            "rule": "highest validation mean; ties broken by candidate name",
            "note": "Selection reads the validation split only. The test "
                    "split is never read for selection.",
        },
        "candidates": [d["name"] for d in candidate_definitions()],
        "architectures": list(CANDIDATE_ARCHITECTURES),
        "seeds": list(CANDIDATE_SEEDS),
        "ensembles": {
            "three_seed": {
                "members": "all three seeds of one architecture",
                "rule": "mean Q-values across members, greedy argmax",
            },
            "two_seed_plain": {
                "members": "the two cnn_dqn_plain seeds with the highest "
                           "validation means",
                "rule": "mean Q-values across members, greedy argmax",
            },
        },
        "equal_parameter_budget": {
            "reference": "best cnn_dqn_residual single on validation",
            "challenger": "two-seed cnn_dqn_plain ensemble",
            "reference_params": REFERENCE_PARAMS,
            "challenger_params": CHALLENGER_PARAMS,
            "rule": "challenger combined parameters must not exceed "
                    "reference parameters",
        },
        "equal_latency_budget": {
            "reference": "best cnn_dqn_residual single on validation",
            "challenger": "three-seed mlp_control ensemble",
            "rule": "challenger measured decisions per second must be at "
                    "least the reference rate",
        },
        "final_test": {
            "namespace": FINAL_TEST_NAMESPACE,
            "start_index": FINAL_TEST_START,
            "count": FINAL_TEST_COUNT,
            "frozen_policies_rule": "best single on validation; best "
                "three-seed ensemble on validation; equal-parameter pair "
                "members; equal-latency pair members; deduplicated",
            "note": "Test indices 500-699 were never read by any earlier "
                    "study: DA8 used test 0-499, DA6 generalization used "
                    "test 2000-2199, the P1-05 imitation arm used test "
                    "0-99. The test split is read once, after the "
                    "selection is frozen.",
        },
        "freeze_rule": "The selection is frozen from validation means "
                       "before the test split is read. The study document "
                       "records the frozen policy set with test null first; "
                       "the test section is filled once and any later "
                       "change fails validation.",
        "bootstrap": {
            "n_boot": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "confidence": CONFIDENCE,
        },
    }


def validate_selection_protocol(doc):
    """Fail visibly on any protocol deviation. Returns the document."""
    if not isinstance(doc, dict):
        raise ValueError("selection protocol must be a JSON object")
    if doc.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported selection protocol schema_version "
            f"{doc.get('schema_version')!r}")
    if doc.get("generated_by") != "scripts/model_selection.py":
        raise ValueError(
            f"selection protocol generated_by "
            f"{doc.get('generated_by')!r} is not this module")
    selection = doc.get("selection", {})
    if selection.get("namespace") != SELECTION_NAMESPACE:
        raise ValueError(
            "selection must read the validation split, not "
            f"{selection.get('namespace')!r}")
    if (selection.get("start_index"), selection.get("count")) != \
            (SELECTION_START, SELECTION_COUNT):
        raise ValueError(
            "selection must read validation indices "
            f"{SELECTION_START}-{SELECTION_START + SELECTION_COUNT - 1}")
    if [d["name"] for d in candidate_definitions()] != \
            doc.get("candidates"):
        raise ValueError("protocol candidate list does not match the "
                         "nine DA8 candidates")
    if doc.get("architectures") != list(CANDIDATE_ARCHITECTURES) or \
            doc.get("seeds") != list(CANDIDATE_SEEDS):
        raise ValueError("protocol architectures or seeds are not the "
                         "nine DA8 candidates")
    for key in ("three_seed", "two_seed_plain"):
        if key not in doc.get("ensembles", {}):
            raise ValueError(f"protocol is missing ensemble rule {key!r}")
    param_budget = doc.get("equal_parameter_budget", {})
    if param_budget.get("reference_params") != REFERENCE_PARAMS or \
            param_budget.get("challenger_params") != CHALLENGER_PARAMS:
        raise ValueError(
            "equal-parameter budget does not match the measured artifact "
            f"params ({REFERENCE_PARAMS} vs {CHALLENGER_PARAMS})")
    if CHALLENGER_PARAMS > REFERENCE_PARAMS:
        raise ValueError(
            "equal-parameter challenger does not fit the reference budget")
    if "rule" not in doc.get("equal_latency_budget", {}):
        raise ValueError("protocol is missing the equal-latency budget rule")
    final = doc.get("final_test", {})
    if final.get("namespace") != FINAL_TEST_NAMESPACE:
        raise ValueError("final test must read the test split, not "
                         f"{final.get('namespace')!r}")
    start = final.get("start_index")
    count = final.get("count")
    if (start, count) != (FINAL_TEST_START, FINAL_TEST_COUNT):
        raise ValueError(
            "final test must read test indices "
            f"{FINAL_TEST_START}-{FINAL_TEST_START + FINAL_TEST_COUNT - 1}")
    for lo, hi in USED_TEST_RANGES:
        if start <= hi and start + count - 1 >= lo:
            raise ValueError(
                f"final test indices {start}-{start + count - 1} overlap "
                f"the already-used test range {lo}-{hi}")
    if not doc.get("freeze_rule"):
        raise ValueError("protocol is missing the freeze rule")
    bootstrap = doc.get("bootstrap", {})
    if (bootstrap.get("n_boot"), bootstrap.get("seed"),
            bootstrap.get("confidence")) != \
            (BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, CONFIDENCE):
        raise ValueError("protocol bootstrap settings do not match the "
                         "shared benchmark settings")
    return doc


def load_selection_protocol(path):
    """Load and validate a protocol document."""
    if not os.path.exists(path):
        raise ValueError(f"selection protocol missing: {path}")
    with open(path, encoding="utf-8") as f:
        return validate_selection_protocol(json.load(f))


def evaluate_policies(policies, namespace, start, count, purpose):
    """Run every policy on the same keyed episodes, paired by key.

    check_split_use enforces the split protocol: "tuning" reads
    validation only, "final" reads test only."""
    check_split_use(namespace, purpose)
    keys = episode_keys(namespace, start, count)
    rows = {}
    for name, policy in policies.items():
        print(f"evaluating {name} ({count} keyed {namespace} episodes)...",
              flush=True)
        rows[name] = run_keyed_episodes(lambda _key, p=policy: p, keys)
    return rows


def summarize_scores(rows_by_policy, protocol=None):
    """Per-policy mean with a paired-bootstrap interval.

    Bootstrap settings come from the protocol when given, else the
    shared benchmark defaults (same values)."""
    if protocol is None:
        n_boot, seed, confidence = (BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED,
                                    CONFIDENCE)
    else:
        bootstrap = protocol["bootstrap"]
        n_boot = bootstrap["n_boot"]
        seed = bootstrap["seed"]
        confidence = bootstrap["confidence"]
    summary = {}
    for name in sorted(rows_by_policy):
        scores = [r["score"] for r in rows_by_policy[name]]
        ci = mean_bootstrap_ci(scores, n_boot=n_boot, seed=seed,
                               confidence=confidence)
        summary[name] = {
            "n": ci["n"],
            "mean": ci["mean"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
        }
    return summary


def across_seed_variance(summary):
    """Per-architecture variance across the three seeds.

    Each architecture carries its per-seed validation means, the
    across-seed mean, and the sample standard deviation (n-1) across
    the three seeds."""
    variance = {}
    for arch in CANDIDATE_ARCHITECTURES:
        per_seed = {}
        for seed in CANDIDATE_SEEDS:
            name = f"{arch}_seed{seed}"
            per_seed[str(seed)] = summary[name]["mean"]
        means = list(per_seed.values())
        variance[arch] = {
            "per_seed": per_seed,
            "across_seed_mean": statistics.mean(means),
            "across_seed_std": statistics.stdev(means),
            "n_seeds": len(means),
        }
    return variance


def _best_by_mean(summary, names):
    """Highest mean; ties broken by name, matching
    select_best_on_validation."""
    pick = select_best_on_validation(
        {n: [summary[n]["mean"]] for n in names}, SELECTION_NAMESPACE)
    return pick["selected_policy"]


def build_equal_budget_pairs(protocol, registry, validation_rows,
                             inference_rates):
    """The two equal-budget challenger pairs, decided on validation.

    The reference for both is the best residual-CNN single on
    validation. The equal-parameter challenger is the two-seed
    plain-CNN ensemble built from the two plain seeds with the highest
    validation means; its combined params must not exceed the
    reference params, checked against both the registry and the
    protocol budgets. The equal-latency challenger is the three-seed
    MLP ensemble; it fits when its measured decisions per second are
    at least the reference rate. A pair that does not fit is still
    reported, with fits_budget false, never silently dropped."""
    summary = summarize_scores(validation_rows, protocol)
    residual = [f"cnn_dqn_residual_seed{s}" for s in CANDIDATE_SEEDS]
    reference = _best_by_mean(summary, residual)
    params = {c["name"]: c["params"] for c in registry["candidates"]}
    if params[reference] != protocol["equal_parameter_budget"][
            "reference_params"]:
        raise ValueError(
            f"reference {reference!r} params {params[reference]} != "
            f"protocol budget "
            f"{protocol['equal_parameter_budget']['reference_params']}")
    plain = [f"cnn_dqn_plain_seed{s}" for s in CANDIDATE_SEEDS]
    ranked_plain = sorted(plain, key=lambda n: (-summary[n]["mean"], n))
    two_seed_members = sorted(ranked_plain[:2])
    challenger_params = sum(params[n] for n in two_seed_members)
    if challenger_params != protocol["equal_parameter_budget"][
            "challenger_params"]:
        raise ValueError(
            f"two-seed plain ensemble params {challenger_params} != "
            f"protocol budget "
            f"{protocol['equal_parameter_budget']['challenger_params']}")
    latency_challenger = ENSEMBLE_NAMES["mlp_control"]
    return {
        "equal_parameter": {
            "reference": reference,
            "reference_params": params[reference],
            "challenger": TWO_SEED_PLAIN_NAME,
            "challenger_members": two_seed_members,
            "challenger_params": challenger_params,
            "fits_budget": challenger_params <= params[reference],
        },
        "equal_latency": {
            "reference": reference,
            "reference_decisions_per_second":
                inference_rates[reference]["decisions_per_second"],
            "challenger": latency_challenger,
            "challenger_decisions_per_second":
                inference_rates[latency_challenger]["decisions_per_second"],
            "fits_budget": inference_rates[latency_challenger][
                "decisions_per_second"] >= inference_rates[reference][
                "decisions_per_second"],
        },
    }


def freeze_selection(protocol, registry, validation_rows, inference_rates):
    """Freeze the selection from validation means only.

    Every validation row must carry the validation namespace; a test
    row here raises instead of letting test data pick the winner.
    Returns the frozen selection: best single, best three-seed
    ensemble, the two-seed plain members, the equal-budget pairs, and
    the deduplicated frozen policy set that alone may read the test
    split."""
    for name, rows in validation_rows.items():
        for row in rows:
            if row["namespace"] != SELECTION_NAMESPACE:
                raise ValueError(
                    f"selection read a {row['namespace']!r} row for "
                    f"{name!r}; selection reads validation only")
    summary = summarize_scores(validation_rows, protocol)
    candidates = [d["name"] for d in candidate_definitions()]
    selected_single = _best_by_mean(summary, candidates)
    ensembles = [ENSEMBLE_NAMES[a] for a in CANDIDATE_ARCHITECTURES]
    best_ensemble = _best_by_mean(summary, ensembles)
    pairs = build_equal_budget_pairs(protocol, registry, validation_rows,
                                     inference_rates)
    frozen = sorted({
        selected_single,
        best_ensemble,
        pairs["equal_parameter"]["challenger"],
        pairs["equal_parameter"]["reference"],
        pairs["equal_latency"]["challenger"],
        pairs["equal_latency"]["reference"],
    })
    return {
        "selected_single": selected_single,
        "best_ensemble": best_ensemble,
        "two_seed_plain_members": pairs["equal_parameter"][
            "challenger_members"],
        "equal_budget_pairs": pairs,
        "frozen_policies": frozen,
        "validation_summary": summary,
        "variance": across_seed_variance(summary),
    }


def _paired_comparisons(rows_by_policy, pairs, protocol):
    """Paired bootstrap CIs plus win/draw/loss for named pairs."""
    bootstrap = protocol["bootstrap"]
    out = {}
    for a, b in pairs:
        scores_a = [r["score"] for r in rows_by_policy[a]]
        scores_b = [r["score"] for r in rows_by_policy[b]]
        ci = paired_bootstrap_ci(scores_a, scores_b,
                                 n_boot=bootstrap["n_boot"],
                                 seed=bootstrap["seed"],
                                 confidence=bootstrap["confidence"])
        counts = win_draw_loss(scores_a, scores_b)
        out[f"{a}_vs_{b}"] = {
            "candidate": a,
            "reference": b,
            "n": ci["n"],
            "mean_diff": ci["mean_diff"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "wins": counts["wins"],
            "draws": counts["draws"],
            "losses": counts["losses"],
        }
    return out


def build_study_document(protocol, registry, validation_rows, frozen):
    """Assemble the study document with the test section null.

    The frozen selection is recorded here, before the test split is
    read; attach_final_test fills the test section exactly once."""
    return {
        "schema_version": STUDY_SCHEMA_VERSION,
        "generated_by": "scripts/model_selection.py",
        "protocol": protocol,
        "registry": registry,
        "validation": {
            "namespace": SELECTION_NAMESPACE,
            "start_index": SELECTION_START,
            "count": SELECTION_COUNT,
            "rows": validation_rows,
            "summary": frozen["validation_summary"],
            "variance": frozen["variance"],
        },
        "selection": {
            "selected_single": frozen["selected_single"],
            "best_ensemble": frozen["best_ensemble"],
            "two_seed_plain_members": frozen["two_seed_plain_members"],
            "equal_budget_pairs": frozen["equal_budget_pairs"],
            "frozen_policies": frozen["frozen_policies"],
        },
        "test": None,
    }


def attach_final_test(doc, test_rows):
    """Fill the test section once, from the single final-test read.

    The test policies must be exactly the frozen set: no policy may
    be added after the read, and no frozen policy may be dropped. A
    document whose test section is already filled raises instead of
    letting the test split be read a second time. Returns a new
    document; the input is left unchanged."""
    if doc.get("test") is not None:
        raise ValueError(
            "final test already recorded; the test split is read once")
    frozen = doc["selection"]["frozen_policies"]
    if sorted(test_rows) != sorted(frozen):
        raise ValueError(
            f"final test policies {sorted(test_rows)} != frozen set "
            f"{sorted(frozen)}; no policy may be added or dropped after "
            f"the read")
    protocol = doc["protocol"]
    for name, rows in test_rows.items():
        for row in rows:
            if row["namespace"] != FINAL_TEST_NAMESPACE:
                raise ValueError(
                    f"final test row for {name!r} carries namespace "
                    f"{row['namespace']!r}, expected 'test'")
            if not (FINAL_TEST_START <= row["index"] <
                    FINAL_TEST_START + FINAL_TEST_COUNT):
                raise ValueError(
                    f"final test row for {name!r} has index "
                    f"{row['index']!r}, outside "
                    f"{FINAL_TEST_START}-"
                    f"{FINAL_TEST_START + FINAL_TEST_COUNT - 1}")
    summary = summarize_scores(test_rows, protocol)
    pairs = doc["selection"]["equal_budget_pairs"]
    compare_pairs = [
        (doc["selection"]["best_ensemble"],
         doc["selection"]["selected_single"]),
        (pairs["equal_parameter"]["challenger"],
         pairs["equal_parameter"]["reference"]),
        (pairs["equal_latency"]["challenger"],
         pairs["equal_latency"]["reference"]),
    ]
    seen = set()
    unique_pairs = []
    for pair in compare_pairs:
        if pair not in seen:
            seen.add(pair)
            unique_pairs.append(pair)
    filled = copy.deepcopy(doc)
    filled["test"] = {
        "namespace": FINAL_TEST_NAMESPACE,
        "start_index": FINAL_TEST_START,
        "count": FINAL_TEST_COUNT,
        "rows": test_rows,
        "summary": summary,
        "comparisons": _paired_comparisons(test_rows, unique_pairs,
                                           protocol),
    }
    return filled


def validate_study_document(doc):
    """Fail visibly on any inconsistency. Returns the document.

    Recomputes the validation summary, the frozen picks and the
    equal-budget pairs from the stored validation rows, and, when a
    test section is present, the test summary and comparisons from the
    stored test rows. A tampered score, a changed pick, a post-test
    addition, or a protocol that drifted from the committed one all
    fail here."""
    if not isinstance(doc, dict):
        raise ValueError("study document must be a JSON object")
    if doc.get("schema_version") != STUDY_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported study schema_version {doc.get('schema_version')!r}")
    protocol = validate_selection_protocol(doc.get("protocol", {}))
    registry = doc.get("registry", {})
    if [c["name"] for c in registry.get("candidates", [])] != \
            [d["name"] for d in candidate_definitions()]:
        raise ValueError("study registry does not retain all nine "
                         "candidates")
    for excluded in registry.get("excluded", []):
        if not excluded.get("reason"):
            raise ValueError(
                f"excluded candidate {excluded.get('name')!r} has no "
                f"recorded reason; no unreported exclusion is allowed")
    validation = doc.get("validation", {})
    if (validation.get("namespace"), validation.get("start_index"),
            validation.get("count")) != \
            (SELECTION_NAMESPACE, SELECTION_START, SELECTION_COUNT):
        raise ValueError("study validation section does not match the "
                         "protocol")
    expected_policies = sorted(
        [d["name"] for d in candidate_definitions()]
        + list(ENSEMBLE_NAMES.values()) + [TWO_SEED_PLAIN_NAME])
    if sorted(validation.get("rows", {})) != expected_policies:
        raise ValueError(
            "study validation rows must cover all nine candidates and all "
            "four ensembles")
    inference = doc.get("inference", {})
    if sorted(inference) != expected_policies:
        raise ValueError("study inference section must cover all nine "
                         "candidates and all four ensembles")
    frozen = freeze_selection(protocol, registry, validation["rows"],
                              inference)
    selection = doc.get("selection", {})
    for key in ("selected_single", "best_ensemble",
                "two_seed_plain_members", "frozen_policies"):
        if selection.get(key) != frozen[key]:
            raise ValueError(
                f"stored selection {key} {selection.get(key)!r} does not "
                f"recompute from the stored validation rows "
                f"({frozen[key]!r})")
    if selection.get("equal_budget_pairs") != frozen["equal_budget_pairs"]:
        raise ValueError("stored equal-budget pairs do not recompute from "
                         "the stored validation rows")
    if validation.get("summary") != frozen["validation_summary"]:
        raise ValueError("stored validation summary does not recompute "
                         "from the stored rows")
    if validation.get("variance") != frozen["variance"]:
        raise ValueError("stored across-seed variance does not recompute "
                         "from the stored rows")
    test = doc.get("test")
    if test is not None:
        if (test.get("namespace"), test.get("start_index"),
                test.get("count")) != \
                (FINAL_TEST_NAMESPACE, FINAL_TEST_START, FINAL_TEST_COUNT):
            raise ValueError("study test section does not match the "
                             "protocol")
        if sorted(test.get("rows", {})) != sorted(frozen["frozen_policies"]):
            raise ValueError("study test rows must cover exactly the "
                             "frozen policy set")
        if test.get("summary") != summarize_scores(test["rows"], protocol):
            raise ValueError("stored test summary does not recompute from "
                             "the stored rows")
        pairs = selection["equal_budget_pairs"]
        compare_pairs = [
            (selection["best_ensemble"], selection["selected_single"]),
            (pairs["equal_parameter"]["challenger"],
             pairs["equal_parameter"]["reference"]),
            (pairs["equal_latency"]["challenger"],
             pairs["equal_latency"]["reference"]),
        ]
        seen = set()
        unique_pairs = []
        for pair in compare_pairs:
            if pair not in seen:
                seen.add(pair)
                unique_pairs.append(pair)
        if test.get("comparisons") != _paired_comparisons(
                test["rows"], unique_pairs, protocol):
            raise ValueError("stored test comparisons do not recompute "
                             "from the stored rows")
    return doc


def measure_inference_rates(policies):
    """Measured decisions per second for each policy, same states."""
    rates = {}
    for name, policy in policies.items():
        print(f"measuring inference rate for {name}...", flush=True)
        rates[name] = benchmark_policy(policy.act)
    return rates


def _load_all_policies(registry, runs_dir):
    """All nine singles plus the three three-seed ensembles."""
    policies = {}
    for entry in registry["candidates"]:
        policies[entry["name"]] = load_candidate_policy(entry, runs_dir)
    for arch in CANDIDATE_ARCHITECTURES:
        by_name = {e["name"]: policies[e["name"]]
                   for e in registry["candidates"]
                   if e["architecture"] == arch}
        ordered = [by_name[f"{arch}_seed{s}"] for s in CANDIDATE_SEEDS]
        policies[ENSEMBLE_NAMES[arch]] = EnsemblePolicy(
            ordered, ENSEMBLE_NAMES[arch])
    return policies


def run_validation_phase(protocol_path, runs_dir, out_path,
                         registry_out_path):
    """Phase one: protocol, registry, validation, freeze.

    Writes the registry and the study document with the frozen
    selection recorded and the test section null. The test split is
    not read here."""
    protocol = load_selection_protocol(protocol_path)
    registry = build_candidate_registry(runs_dir)
    with open(registry_out_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
        f.write("\n")
    print(f"wrote {registry_out_path}", flush=True)

    policies = _load_all_policies(registry, runs_dir)
    rates = measure_inference_rates(policies)
    rows = evaluate_policies(policies, SELECTION_NAMESPACE, SELECTION_START,
                             SELECTION_COUNT, "tuning")
    summary = summarize_scores(rows, protocol)
    plain = [f"cnn_dqn_plain_seed{s}" for s in CANDIDATE_SEEDS]
    ranked_plain = sorted(plain, key=lambda n: (-summary[n]["mean"], n))
    two_seed_members = sorted(ranked_plain[:2])
    two_seed = EnsemblePolicy(
        [policies[n] for n in two_seed_members], TWO_SEED_PLAIN_NAME)
    policies[TWO_SEED_PLAIN_NAME] = two_seed
    rates[TWO_SEED_PLAIN_NAME] = benchmark_policy(two_seed.act)
    rows.update(evaluate_policies(
        {TWO_SEED_PLAIN_NAME: two_seed}, SELECTION_NAMESPACE,
        SELECTION_START, SELECTION_COUNT, "tuning"))
    frozen = freeze_selection(protocol, registry, rows, rates)
    doc = build_study_document(protocol, registry, rows, frozen)
    doc["inference"] = rates
    validate_study_document(doc)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    print(f"wrote {out_path} (validation frozen, test null)", flush=True)
    print(f"frozen selection: single={frozen['selected_single']}, "
          f"ensemble={frozen['best_ensemble']}, frozen policies="
          f"{frozen['frozen_policies']}", flush=True)
    return doc


def load_frozen_policies(doc, runs_dir):
    """Policies for exactly the frozen set, rebuilt from the document.

    The two-seed plain ensemble is rebuilt from the member names the
    frozen selection records, so the final test reads the same
    ensemble the validation phase froze."""
    policies = _load_all_policies(doc["registry"], runs_dir)
    members = [policies[n]
               for n in doc["selection"]["two_seed_plain_members"]]
    policies[TWO_SEED_PLAIN_NAME] = EnsemblePolicy(
        members, TWO_SEED_PLAIN_NAME)
    frozen_names = doc["selection"]["frozen_policies"]
    return {n: policies[n] for n in frozen_names}


def run_final_test_phase(runs_dir, out_path):
    """Phase two: the single final-test read.

    Loads the frozen study document (test must be null), evaluates
    exactly the frozen policies on the fresh test indices once,
    attaches the test section, validates, and writes. Refuses when the
    document already holds a test section, so the test split is read
    once."""
    if not os.path.exists(out_path):
        raise ValueError(
            f"{out_path} is missing; run the validation phase first")
    with open(out_path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("test") is not None:
        raise ValueError(
            f"{out_path} already holds a final test; refusing to read "
            f"the test split again")
    validate_study_document(doc)
    frozen_policies = load_frozen_policies(doc, runs_dir)
    test_rows = evaluate_policies(frozen_policies, FINAL_TEST_NAMESPACE,
                                  FINAL_TEST_START, FINAL_TEST_COUNT, "final")
    filled = attach_final_test(doc, test_rows)
    validate_study_document(filled)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(filled, f, indent=2)
        f.write("\n")
    print(f"wrote {out_path} (final test complete)", flush=True)
    for name, entry in filled["test"]["summary"].items():
        print(f"test {name}: mean {entry['mean']:.2f} "
              f"[{entry['ci_low']:.2f}, {entry['ci_high']:.2f}] n={entry['n']}",
              flush=True)
    for key, comp in filled["test"]["comparisons"].items():
        print(f"test {key}: mean diff {comp['mean_diff']:+.2f} "
              f"[{comp['ci_low']:+.2f}, {comp['ci_high']:+.2f}] "
              f"W{comp['wins']}/D{comp['draws']}/L{comp['losses']}",
              flush=True)
    return filled


def run_study(protocol_path, runs_dir, out_path, registry_out_path):
    """Run the full study: validation phase, then one final test."""
    run_validation_phase(protocol_path, runs_dir, out_path,
                         registry_out_path)
    return run_final_test_phase(runs_dir, out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol",
                    default=os.path.join(RUNS, "selection_protocol.json"))
    ap.add_argument("--runs", default=RUNS)
    ap.add_argument("--out",
                    default=os.path.join(RUNS, "selection_study.json"))
    ap.add_argument("--registry-out",
                    default=os.path.join(RUNS, "selection_registry.json"))
    ap.add_argument("--phase", choices=("validation", "final", "full"),
                    default="full",
                    help="validation: freeze only, no test read; final: "
                    "the single test read on a frozen document; full: both")
    args = ap.parse_args()
    if args.phase == "validation":
        run_validation_phase(args.protocol, args.runs, args.out,
                             args.registry_out)
    elif args.phase == "final":
        run_final_test_phase(args.runs, args.out)
    else:
        run_study(args.protocol, args.runs, args.out, args.registry_out)


if __name__ == "__main__":
    main()
