"""R-01 tail-age encoding study: do tail and segment-age inputs help the CNN?

Controlled arms, all trained under the same fixed protocol (the DA8
protocol: same reward shaping, Adam, gamma, batch, replay, update
cadence, target sync, epsilon schedule, warmup, environment steps and
CPU hardware; the only difference is the input encoding):

- ``base``: the DA8 CNN on the original three channels.
- ``tail``: base plus an explicit tail-position channel.
- ``age``: base plus the tail channel and a normalized segment-age /
  time-to-vacate channel.
- ``crop``: the optional head-relative crop variant (base planes
  translated so the head sits at the board centre).

Sample efficiency comes from snapshots taken at 100,000 and 200,000
steps of each 300,000-step run, evaluated on fresh validation
episodes (namespace ``validation``, indices 200-299; R-09 used 0-199).
The final paired comparison reads the test split once (namespace
``test``, indices 700-899; DA8 used 0-499, R-09 used 500-699, DA6
used 2000-2199), so no earlier study has read these episodes.

The run is two phases, so a long training run is resumable:
``--phase train`` trains all arms and writes the weights artifacts
plus ``runs/r01_training_manifest.json`` (which carries the snapshot
validation rows); ``--phase evaluate`` reads the committed artifacts
and writes ``runs/r01_tail_age_study.json``. ``--phase all`` does
both. ``validate_r01_study_document`` recomputes every stored mean,
interval, ranking and verdict from the stored rows, so a tampered
score fails loudly.

Usage:
    PYTHONPATH=src:. python scripts/r01_tail_age_study.py --phase all
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

import numpy as np
import torch

from narcade.experiment_seeds import check_split_use, episode_keys
from narcade.models import (
    CNN_ENCODER_VARIANTS,
    CNNDQN,
    CNNConfig,
    export_cnn_weights,
    load_cnn_checkpoint,
)
from scripts.evaluate import CNNDQNPolicy, run_keyed_episodes
from scripts.statistical_benchmark import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CONFIDENCE,
    mean_bootstrap_ci,
    paired_bootstrap_ci,
    rank_with_uncertainty,
    win_draw_loss,
)
from scripts.train_cnn_dqn import train_cnn_dqn

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")

STUDY_SCHEMA_VERSION = 1
MANIFEST_SCHEMA_VERSION = 1

TRAINING_STEPS = 300000
SEEDS = (7, 8, 9)
ARMS = ("base", "tail", "age", "crop")
SNAPSHOT_STEPS = (100000, 200000)
SAMPLE_EFFICIENCY_THRESHOLDS = (5.0, 8.0)

VALIDATION_NAMESPACE = "validation"
VALIDATION_START = 200
VALIDATION_COUNT = 100
FINAL_TEST_NAMESPACE = "test"
FINAL_TEST_START = 700
FINAL_TEST_COUNT = 200


def _arm_config(arm):
    return CNNConfig(channels=(16, 32), residual=False, encoder=arm)


def _stem(arm, seed):
    return f"r01_{arm}_seed{seed}"


class _NetPolicy:
    """Greedy policy around an in-memory net and encoder function."""

    def __init__(self, net, encode):
        self.net = net
        self._encode = encode

    def act(self, env):
        spatial, heading = self._encode(env)
        with torch.no_grad():
            q = self.net(torch.from_numpy(spatial).unsqueeze(0),
                         torch.from_numpy(heading).unsqueeze(0))
        return int(q.argmax(1).item())


def _evaluate_net(net, encode, keys):
    """Mean score and rows for a net over keyed episodes."""
    policy = _NetPolicy(net, encode)
    rows = run_keyed_episodes(lambda _key: policy, keys)
    return statistics.mean(r["score"] for r in rows), rows


def train_phase(out_dir):
    """Train every arm and seed; write artifacts and the manifest.

    The manifest is rewritten after every run, and runs already in it
    are skipped, so an interrupted training run resumes from the next
    unfinished arm and seed instead of starting over.
    """
    check_split_use(VALIDATION_NAMESPACE, "tuning")
    val_keys = episode_keys(VALIDATION_NAMESPACE, VALIDATION_START,
                            VALIDATION_COUNT)
    manifest_path = os.path.join(out_dir, "r01_training_manifest.json")
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "arms": list(ARMS),
        "seeds": list(SEEDS),
        "training_steps": TRAINING_STEPS,
        "snapshot_steps": list(SNAPSHOT_STEPS),
        "validation": {"namespace": VALIDATION_NAMESPACE,
                       "start": VALIDATION_START,
                       "count": VALIDATION_COUNT},
        "config": _arm_config("base").to_dict(),
        "runs": [],
    }
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            existing = json.load(f)
        if existing.get("schema_version") == MANIFEST_SCHEMA_VERSION \
                and existing.get("arms") == list(ARMS) \
                and existing.get("seeds") == list(SEEDS) \
                and existing.get("training_steps") == TRAINING_STEPS:
            manifest = existing
            print(f"resuming: {len(manifest['runs'])} runs already in "
                  "the manifest", flush=True)
    done = {(r["arm"], r["seed"]) for r in manifest["runs"]}
    for arm in ARMS:
        encode = CNN_ENCODER_VARIANTS[arm]["encode"]
        config = _arm_config(arm)
        for seed in SEEDS:
            if (arm, seed) in done:
                print(f"skipping {arm} seed {seed} (already trained)",
                      flush=True)
                continue
            stem = _stem(arm, seed)
            print(f"training {arm} seed {seed} ...", flush=True)
            snapshots = {}
            net, scores, rewards, meta = train_cnn_dqn(
                steps=TRAINING_STEPS, seed=seed, config=config,
                verbose=True, snapshot_at=SNAPSHOT_STEPS,
                snapshots=snapshots,
            )
            torch.save(net.state_dict(),
                       os.path.join(out_dir, f"{stem}.pt"))
            doc = export_cnn_weights(
                net, config=config,
                training_args={"steps": TRAINING_STEPS, "seed": seed,
                               "config": "plain", "encoder": arm},
                data_key_range={
                    "episode_seeds": [seed, seed + meta["episodes"] - 1]},
                code_commit=None,
            )
            with open(os.path.join(out_dir, f"{stem}_weights.json"),
                      "w") as f:
                json.dump(doc, f)
            with open(os.path.join(out_dir, f"{stem}_curve.json"),
                      "w") as f:
                json.dump({"mean_score": scores,
                           "mean_reward": rewards}, f)
            with open(os.path.join(out_dir, f"{stem}_meta.json"),
                      "w") as f:
                json.dump(meta, f, indent=2)
            snapshot_validation = {}
            for step in SNAPSHOT_STEPS:
                snap_net = CNNDQN(config)
                snap_net.load_state_dict(snapshots[step])
                snap_net.eval()
                mean, rows = _evaluate_net(snap_net, encode, val_keys)
                snapshot_validation[str(step)] = {
                    "mean": mean, "rows": rows}
                print(f"  {arm} seed {seed} step {step}: "
                      f"validation mean {mean:.2f}", flush=True)
            manifest["runs"].append({
                "arm": arm,
                "seed": seed,
                "weights_file": f"{stem}_weights.json",
                "meta_file": f"{stem}_meta.json",
                "curve_file": f"{stem}_curve.json",
                "meta": meta,
                "snapshot_validation": snapshot_validation,
            })
            # Atomic rewrite so a restart never leaves a torn manifest.
            tmp_path = manifest_path + ".tmp"
            with open(tmp_path, "w") as f:
                json.dump(manifest, f, indent=2)
            os.replace(tmp_path, manifest_path)
            print(f"  {arm} seed {seed}: final mean100 "
                  f"{meta['final_mean100']:.2f}", flush=True)
    return manifest


def _arm_test_arrays(rows_by_arm_seed):
    """Per-arm score arrays aligned by (seed, episode index)."""
    arrays = {}
    for arm, by_seed in rows_by_arm_seed.items():
        values = []
        for seed in SEEDS:
            rows = sorted(by_seed[str(seed)],
                          key=lambda r: r["index"])
            values.extend(r["score"] for r in rows)
        arrays[arm] = values
    return arrays


def _verdict_from_ci(ci):
    if ci["ci_low"] > 0:
        return "helps"
    if ci["ci_high"] < 0:
        return "hurts"
    return "no measurable difference at this budget"


def _first_reaching_step(pooled_means, threshold):
    """First snapshot step whose pooled mean reaches the threshold."""
    for step in SNAPSHOT_STEPS:
        if pooled_means[str(step)] >= threshold:
            return step
    return None


def evaluate_phase(out_dir):
    """Final paired test read; write and validate the study document."""
    check_split_use(FINAL_TEST_NAMESPACE, "final")
    with open(os.path.join(out_dir, "r01_training_manifest.json")) as f:
        manifest = json.load(f)
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            "unsupported r01 training manifest schema_version "
            f"{manifest.get('schema_version')!r}"
        )
    test_keys = episode_keys(FINAL_TEST_NAMESPACE, FINAL_TEST_START,
                             FINAL_TEST_COUNT)
    rows_by_policy = {}
    rows_by_arm_seed = {}
    metas = {}
    for run in manifest["runs"]:
        arm, seed = run["arm"], run["seed"]
        name = f"{arm}_seed{seed}"
        with open(os.path.join(out_dir, run["weights_file"])) as f:
            doc = json.load(f)
        policy = CNNDQNPolicy(doc)
        rows = run_keyed_episodes(lambda _key: policy, test_keys)
        rows_by_policy[name] = rows
        rows_by_arm_seed.setdefault(arm, {})[str(seed)] = rows
        metas[name] = run["meta"]
        print(f"evaluated {name}: mean "
              f"{statistics.mean(r['score'] for r in rows):.2f}",
              flush=True)
    ranking = rank_with_uncertainty(rows_by_policy)
    arm_arrays = _arm_test_arrays(rows_by_arm_seed)
    arm_summary = {}
    for arm in ARMS:
        ci = mean_bootstrap_ci(arm_arrays[arm])
        arm_summary[arm] = {
            "n": ci["n"],
            "mean": ci["mean"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "per_seed_means": {
                str(seed): statistics.mean(
                    r["score"]
                    for r in rows_by_arm_seed[arm][str(seed)])
                for seed in SEEDS
            },
        }
    paired_vs_base = {}
    for arm in ARMS:
        if arm == "base":
            continue
        pair = paired_bootstrap_ci(arm_arrays[arm], arm_arrays["base"])
        counts = win_draw_loss(arm_arrays[arm], arm_arrays["base"])
        paired_vs_base[arm] = {
            "mean_diff": pair["mean_diff"],
            "ci_low": pair["ci_low"],
            "ci_high": pair["ci_high"],
            "wins": counts["wins"],
            "draws": counts["draws"],
            "losses": counts["losses"],
            "n": counts["n"],
            "verdict": _verdict_from_ci(pair),
        }
    # Sample efficiency from the snapshot validation rows in the
    # manifest: pooled mean across seeds per step, then the first
    # step reaching each threshold.
    sample_efficiency = {}
    for arm in ARMS:
        pooled = {}
        for step in SNAPSHOT_STEPS:
            values = []
            for run in manifest["runs"]:
                if run["arm"] != arm:
                    continue
                values.extend(
                    r["score"]
                    for r in run["snapshot_validation"][str(step)]["rows"]
                )
            pooled[str(step)] = statistics.mean(values)
        sample_efficiency[arm] = {
            "pooled_validation_means": pooled,
            "first_step_reaching": {
                str(t): _first_reaching_step(pooled, t)
                for t in SAMPLE_EFFICIENCY_THRESHOLDS
            },
            "verdict_vs_base": None,
        }
    for arm in ARMS:
        if arm == "base":
            continue
        verdicts = []
        for t in SAMPLE_EFFICIENCY_THRESHOLDS:
            a = sample_efficiency[arm]["first_step_reaching"][str(t)]
            b = sample_efficiency["base"]["first_step_reaching"][str(t)]
            if a is None and b is None:
                verdicts.append(f"threshold {t}: neither arm reached it")
            elif a is not None and b is None:
                verdicts.append(
                    f"threshold {t}: {arm} reached it at {a} steps, "
                    "base did not")
            elif a is None:
                verdicts.append(
                    f"threshold {t}: base reached it at {b} steps, "
                    f"{arm} did not")
            elif a < b:
                verdicts.append(
                    f"threshold {t}: {arm} reached it at {a} steps vs "
                    f"base at {b}")
            elif a > b:
                verdicts.append(
                    f"threshold {t}: base reached it at {b} steps vs "
                    f"{arm} at {a}")
            else:
                verdicts.append(
                    f"threshold {t}: both reached it at {a} steps")
        sample_efficiency[arm]["verdict_vs_base"] = "; ".join(verdicts)
    sample_efficiency["base"]["verdict_vs_base"] = "reference arm"
    doc = {
        "schema_version": STUDY_SCHEMA_VERSION,
        "arms": list(ARMS),
        "seeds": list(SEEDS),
        "training_steps": TRAINING_STEPS,
        "snapshot_steps": list(SNAPSHOT_STEPS),
        "config": _arm_config("base").to_dict(),
        "thresholds": list(SAMPLE_EFFICIENCY_THRESHOLDS),
        "validation": {"namespace": VALIDATION_NAMESPACE,
                       "start": VALIDATION_START,
                       "count": VALIDATION_COUNT},
        "final_test": {"namespace": FINAL_TEST_NAMESPACE,
                       "start": FINAL_TEST_START,
                       "count": FINAL_TEST_COUNT},
        "bootstrap": {"n_boot": BOOTSTRAP_RESAMPLES,
                      "seed": BOOTSTRAP_SEED,
                      "confidence": CONFIDENCE},
        "training": {
            f"{run['arm']}_seed{run['seed']}": {
                "weights_file": run["weights_file"],
                "meta": run["meta"],
            } for run in manifest["runs"]
        },
        "sample_efficiency": {
            arm: {
                "pooled_validation_means":
                    sample_efficiency[arm]["pooled_validation_means"],
                "first_step_reaching":
                    sample_efficiency[arm]["first_step_reaching"],
                "verdict_vs_base":
                    sample_efficiency[arm]["verdict_vs_base"],
                "rows_by_seed": {
                    f"{seed}_{step}": [
                        r["score"] for r in next(
                            run for run in manifest["runs"]
                            if run["arm"] == arm
                            and run["seed"] == seed
                        )["snapshot_validation"][str(step)]["rows"]
                    ]
                    for seed in SEEDS for step in SNAPSHOT_STEPS
                },
            } for arm in ARMS
        },
        "final_test_rows": rows_by_policy,
        "ranking": ranking,
        "arm_summary": arm_summary,
        "paired_vs_base": paired_vs_base,
    }
    # The snapshot rows above are stored per (seed, step) as plain
    # score lists; rebuild the per-step pooled means from them here so
    # the stored means stay recomputable from the stored rows.
    validate_r01_study_document(doc)
    with open(os.path.join(out_dir, "r01_tail_age_study.json"), "w") as f:
        json.dump(doc, f, indent=2)
    return doc


def validate_r01_study_document(doc):
    """Recompute every stored number from the stored rows.

    Returns the document unchanged on success; raises ValueError
    naming the first mismatch. The bootstrap is deterministic under
    the stored seed, so recomputation must agree to 1e-9.
    """
    if not isinstance(doc, dict):
        raise ValueError("R-01 study document must be a JSON object")
    if doc.get("schema_version") != STUDY_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported R-01 study schema_version "
            f"{doc.get('schema_version')!r}"
        )
    if doc.get("arms") != list(ARMS) or doc.get("seeds") != list(SEEDS):
        raise ValueError("R-01 study arms or seeds do not match the protocol")
    if doc.get("training_steps") != TRAINING_STEPS:
        raise ValueError(
            f"R-01 study training_steps {doc.get('training_steps')!r} != "
            f"{TRAINING_STEPS}"
        )
    if doc.get("snapshot_steps") != list(SNAPSHOT_STEPS):
        raise ValueError("R-01 study snapshot_steps do not match the protocol")
    boot = doc.get("bootstrap", {})
    if (boot.get("n_boot"), boot.get("seed"),
            boot.get("confidence")) != (BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED,
                                        CONFIDENCE):
        raise ValueError("R-01 study bootstrap settings do not match")
    rows = doc.get("final_test_rows", {})
    expected_names = {f"{arm}_seed{seed}" for arm in ARMS for seed in SEEDS}
    if set(rows) != expected_names:
        raise ValueError(
            f"R-01 study final test rows must cover {sorted(expected_names)}, "
            f"got {sorted(rows)}"
        )
    key_sets = []
    for name in sorted(rows):
        if len(rows[name]) != FINAL_TEST_COUNT:
            raise ValueError(
                f"R-01 study {name} holds {len(rows[name])} test rows, "
                f"expected {FINAL_TEST_COUNT}"
            )
        key_sets.append({r["episode_key"] for r in rows[name]})
    if any(ks != key_sets[0] for ks in key_sets[1:]):
        raise ValueError("R-01 study test rows are not paired by episode key")
    ranking = rank_with_uncertainty(rows)
    if ranking != doc.get("ranking"):
        raise ValueError("R-01 study ranking does not recompute from the rows")
    rows_by_arm_seed = {}
    for arm in ARMS:
        rows_by_arm_seed[arm] = {}
        for seed in SEEDS:
            by_index = sorted(rows[f"{arm}_seed{seed}"],
                              key=lambda r: r["index"])
            rows_by_arm_seed[arm][str(seed)] = by_index
    arm_arrays = _arm_test_arrays(rows_by_arm_seed)
    for arm in ARMS:
        ci = mean_bootstrap_ci(arm_arrays[arm])
        stored = doc["arm_summary"][arm]
        for key in ("n", "mean", "ci_low", "ci_high"):
            if abs(stored[key] - ci[key]) > 1e-9:
                raise ValueError(
                    f"R-01 study arm summary {arm}.{key} does not recompute"
                )
        for seed in SEEDS:
            want = statistics.mean(
                r["score"] for r in rows_by_arm_seed[arm][str(seed)])
            if abs(stored["per_seed_means"][str(seed)] - want) > 1e-9:
                raise ValueError(
                    f"R-01 study {arm} seed {seed} mean does not recompute"
                )
    for arm in ARMS:
        if arm == "base":
            continue
        pair = paired_bootstrap_ci(arm_arrays[arm], arm_arrays["base"])
        counts = win_draw_loss(arm_arrays[arm], arm_arrays["base"])
        stored = doc["paired_vs_base"][arm]
        for key in ("mean_diff", "ci_low", "ci_high"):
            if abs(stored[key] - pair[key]) > 1e-9:
                raise ValueError(
                    f"R-01 study paired {arm} vs base {key} does not recompute"
                )
        for key in ("wins", "draws", "losses", "n"):
            if stored[key] != counts[key]:
                raise ValueError(
                    f"R-01 study paired {arm} vs base {key} does not recompute"
                )
        if stored["verdict"] != _verdict_from_ci(pair):
            raise ValueError(
                f"R-01 study paired {arm} vs base verdict does not recompute"
            )
    for arm in ARMS:
        stored = doc["sample_efficiency"][arm]
        for step in SNAPSHOT_STEPS:
            values = []
            for seed in SEEDS:
                values.extend(
                    stored["rows_by_seed"][f"{seed}_{step}"]
                )
            pooled = statistics.mean(values)
            if abs(
                    pooled - stored["pooled_validation_means"][str(step)]
            ) > 1e-9:
                raise ValueError(
                    f"R-01 study {arm} snapshot step {step} pooled mean "
                    "does not recompute from the stored rows"
                )
        want_first = {}
        for t in SAMPLE_EFFICIENCY_THRESHOLDS:
            want_first[str(t)] = _first_reaching_step(
                stored["pooled_validation_means"], t)
        if stored["first_step_reaching"] != want_first:
            raise ValueError(
                f"R-01 study {arm} first-step-reaching does not recompute"
            )
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all",
                    choices=("train", "evaluate", "all"))
    ap.add_argument("--out", default=RUNS)
    args = ap.parse_args()
    # Two torch threads is the measured sweet spot on this VM: the
    # default thread count oversubscribes the shared CPUs and runs
    # several times slower, and four threads is slower than two.
    torch.set_num_threads(2)
    os.makedirs(args.out, exist_ok=True)
    if args.phase in ("train", "all"):
        train_phase(args.out)
    if args.phase in ("evaluate", "all"):
        doc = evaluate_phase(args.out)
        print("R-01 verdicts (paired vs base, test):")
        for arm, cell in doc["paired_vs_base"].items():
            print(f"  {arm}: mean diff {cell['mean_diff']:+.2f} "
                  f"[{cell['ci_low']:+.2f}, {cell['ci_high']:+.2f}] "
                  f"W/D/L {cell['wins']}/{cell['draws']}/{cell['losses']} "
                  f"-> {cell['verdict']}")
        print("Sample efficiency:")
        for arm in ARMS:
            se = doc["sample_efficiency"][arm]
            print(f"  {arm}: pooled validation means "
                  f"{se['pooled_validation_means']}; "
                  f"{se['verdict_vs_base']}")


if __name__ == "__main__":
    main()
