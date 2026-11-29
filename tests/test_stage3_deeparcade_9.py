"""Stage 3 deeparcade R-09: research-grade model selection and ensembling.

The nine DA8 nets (three architectures x three seeds) are the candidates.
Selection reads the validation split only; the final test reads fresh
test indices 500-699 once, after the selection is frozen. Ensembles
average Q-values across same-architecture seeds. These tests pin the
protocol document, the candidate registry (all nine retained, none
dropped silently), the ensemble arithmetic, the equal-budget pairs, and
the freeze that stops any second test read or any post-test addition.
"""

import copy
import json
import os

import numpy as np
import pytest

from narcade.snake import SnakeEnv
from scripts.evaluate import CNNDQNPolicy, DQNPolicy
from scripts.model_selection import (
    EnsemblePolicy,
    load_frozen_policies,
    attach_final_test,
    build_candidate_registry,
    build_equal_budget_pairs,
    build_selection_protocol,
    build_study_document,
    candidate_definitions,
    freeze_selection,
    load_candidate_policy,
    load_selection_protocol,
    policy_params,
    validate_selection_protocol,
    validate_study_document,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
PROTOCOL_PATH = os.path.join(RUNS, "selection_protocol.json")

CANDIDATE_PARAMS = {
    "mlp_control_seed7": 64387,
    "mlp_control_seed8": 64387,
    "mlp_control_seed9": 64387,
    "cnn_dqn_plain_seed7": 13795,
    "cnn_dqn_plain_seed8": 13795,
    "cnn_dqn_plain_seed9": 13795,
    "cnn_dqn_residual_seed7": 32291,
    "cnn_dqn_residual_seed8": 32291,
    "cnn_dqn_residual_seed9": 32291,
}


def _fixed_env(seed=3):
    env = SnakeEnv(seed=seed)
    env.reset()
    return env


def _fake_rows(name, namespace, scores, start=0):
    rows = []
    for i, score in enumerate(scores):
        rows.append({
            "namespace": namespace,
            "index": start + i,
            "env_key": 1000 + start + i,
            "policy_key": 2000 + start + i,
            "episode_key": f"{namespace}:{start + i}",
            "score": score,
        })
    return rows


def _fake_validation_rows():
    """Synthetic validation rows for all 13 study policies.

    Residual seed9 is the best single, the residual 3-seed ensemble is
    the best ensemble, plain seeds 8 and 9 are the top two plain seeds.
    """
    means = {
        "mlp_control_seed7": 5.0,
        "mlp_control_seed8": 5.5,
        "mlp_control_seed9": 5.2,
        "cnn_dqn_plain_seed7": 12.0,
        "cnn_dqn_plain_seed8": 13.0,
        "cnn_dqn_plain_seed9": 12.5,
        "cnn_dqn_residual_seed7": 17.0,
        "cnn_dqn_residual_seed8": 20.0,
        "cnn_dqn_residual_seed9": 21.0,
        "ensemble_mlp_control_3seed": 6.0,
        "ensemble_cnn_dqn_plain_3seed": 13.5,
        "ensemble_cnn_dqn_residual_3seed": 22.0,
        "ensemble_cnn_dqn_plain_2seed": 13.8,
    }
    return {name: _fake_rows(name, "validation", [m] * 5)
            for name, m in means.items()}


def _fake_rates():
    plain = {
        "mlp_control_seed7": 21900.0,
        "mlp_control_seed8": 21900.0,
        "mlp_control_seed9": 21900.0,
        "cnn_dqn_plain_seed7": 2100.0,
        "cnn_dqn_plain_seed8": 2100.0,
        "cnn_dqn_plain_seed9": 2100.0,
        "cnn_dqn_residual_seed7": 1030.0,
        "cnn_dqn_residual_seed8": 1030.0,
        "cnn_dqn_residual_seed9": 1030.0,
        "ensemble_mlp_control_3seed": 7300.0,
        "ensemble_cnn_dqn_plain_3seed": 700.0,
        "ensemble_cnn_dqn_residual_3seed": 340.0,
        "ensemble_cnn_dqn_plain_2seed": 1050.0,
    }
    return {name: {"decisions": 1000, "seconds": 1.0,
                   "decisions_per_second": rate}
            for name, rate in plain.items()}


def test_stage3_deeparcade_9_protocol_file_matches_module():
    assert os.path.exists(PROTOCOL_PATH)
    with open(PROTOCOL_PATH, encoding="utf-8") as f:
        committed = json.load(f)
    assert committed == build_selection_protocol()
    validate_selection_protocol(committed)
    assert load_selection_protocol(PROTOCOL_PATH) == committed


def test_stage3_deeparcade_9_protocol_rejects_test_selection():
    doc = build_selection_protocol()
    doc["selection"]["namespace"] = "test"
    with pytest.raises(ValueError):
        validate_selection_protocol(doc)


def test_stage3_deeparcade_9_protocol_rejects_used_test_indices():
    doc = build_selection_protocol()
    doc["final_test"]["start_index"] = 0
    with pytest.raises(ValueError):
        validate_selection_protocol(doc)
    doc = build_selection_protocol()
    doc["final_test"]["start_index"] = 2000
    with pytest.raises(ValueError):
        validate_selection_protocol(doc)


def test_stage3_deeparcade_9_registry_has_all_nine_candidates():
    registry = build_candidate_registry(RUNS)
    assert registry["schema_version"] == 1
    assert registry["excluded"] == []
    names = [c["name"] for c in registry["candidates"]]
    assert names == sorted(CANDIDATE_PARAMS)
    assert len(names) == 9
    for entry in registry["candidates"]:
        assert entry["params"] == CANDIDATE_PARAMS[entry["name"]]
        assert entry["training_steps"] == 300000
        assert entry["seed"] == int(entry["name"].rsplit("seed", 1)[1])
        assert entry["status"] == "retained"
        with open(os.path.join(RUNS, entry["artifact"]), "rb") as f:
            import hashlib
            digest = hashlib.sha256(f.read()).hexdigest()
        assert entry["artifact_sha256"] == digest
        assert len(entry["weights_sha256"]) == 64
    comparators = {c["name"]: c for c in registry["comparators"]}
    assert set(comparators) == {"mlp_frozen", "rookie", "greedy"}
    assert all(c["role"] == "comparator" for c in comparators.values())


def test_stage3_deeparcade_9_registry_rejects_missing_meta(tmp_path):
    for name in ("mlp_control_seed7", "cnn_dqn_plain_seed7",
                 "cnn_dqn_residual_seed7", "mlp_control_seed8",
                 "cnn_dqn_plain_seed8", "cnn_dqn_residual_seed8",
                 "mlp_control_seed9", "cnn_dqn_plain_seed9",
                 "cnn_dqn_residual_seed9"):
        os.symlink(os.path.join(RUNS, f"{name}_weights.json"),
                   tmp_path / f"{name}_weights.json")
    for name in ("mlp_control_seed7", "cnn_dqn_plain_seed7",
                 "cnn_dqn_residual_seed7", "mlp_control_seed8",
                 "cnn_dqn_plain_seed8", "cnn_dqn_residual_seed8",
                 "mlp_control_seed9", "cnn_dqn_plain_seed9"):
        os.symlink(os.path.join(RUNS, f"{name}_meta.json"),
                   tmp_path / f"{name}_meta.json")
    with pytest.raises(ValueError):
        build_candidate_registry(str(tmp_path))


def test_stage3_deeparcade_9_ensemble_q_values_are_member_mean():
    a = DQNPolicy(os.path.join(RUNS, "mlp_control_seed7_weights.json"))
    b = DQNPolicy(os.path.join(RUNS, "mlp_control_seed8_weights.json"))
    ens = EnsemblePolicy([a, b], name="ensemble_mlp_control_2seed")
    assert ens.params == 2 * 64387
    for seed in (3, 11, 42):
        env = _fixed_env(seed)
        qa = np.asarray(a.q_values(env), dtype=np.float64)
        qb = np.asarray(b.q_values(env), dtype=np.float64)
        qe = np.asarray(ens.q_values(env), dtype=np.float64)
        assert np.allclose(qe, (qa + qb) / 2.0, atol=1e-12)
        assert ens.act(env) == int(np.argmax((qa + qb) / 2.0))


def test_stage3_deeparcade_9_ensemble_of_identical_members_matches_member():
    net = CNNDQNPolicy(
        os.path.join(RUNS, "cnn_dqn_plain_seed7_weights.json"))
    ens = EnsemblePolicy([net, net], name="ensemble_identical")
    for seed in (3, 11):
        env = _fixed_env(seed)
        assert np.allclose(ens.q_values(env), net.q_values(env), atol=0.0)
        assert ens.act(env) == net.act(env)


def test_stage3_deeparcade_9_ensemble_rejects_mixed_classes():
    mlp = DQNPolicy(os.path.join(RUNS, "mlp_control_seed7_weights.json"))
    cnn = CNNDQNPolicy(
        os.path.join(RUNS, "cnn_dqn_plain_seed7_weights.json"))
    with pytest.raises(ValueError):
        EnsemblePolicy([mlp, cnn], name="ensemble_mixed")


def test_stage3_deeparcade_9_ensemble_rejects_single_member():
    mlp = DQNPolicy(os.path.join(RUNS, "mlp_control_seed7_weights.json"))
    with pytest.raises(ValueError):
        EnsemblePolicy([mlp], name="ensemble_single")


def test_stage3_deeparcade_9_q_values_match_act():
    registry = build_candidate_registry(RUNS)
    for entry in registry["candidates"]:
        policy = load_candidate_policy(entry, RUNS)
        assert policy_params(policy) == entry["params"]
        for seed in (3, 11):
            env = _fixed_env(seed)
            q = policy.q_values(env)
            assert len(q) == 3
            assert all(isinstance(v, float) for v in q)
            assert policy.act(env) == int(np.argmax(np.asarray(q)))


def test_stage3_deeparcade_9_equal_budget_pairs_fit():
    registry = build_candidate_registry(RUNS)
    rows = _fake_validation_rows()
    frozen = freeze_selection(build_selection_protocol(), registry, rows,
                              _fake_rates())
    pairs = frozen["equal_budget_pairs"]
    assert pairs["equal_parameter"]["reference"] == "cnn_dqn_residual_seed9"
    assert pairs["equal_parameter"]["reference_params"] == 32291
    assert pairs["equal_parameter"]["challenger"] == \
        "ensemble_cnn_dqn_plain_2seed"
    assert pairs["equal_parameter"]["challenger_params"] == 27590
    assert pairs["equal_parameter"]["fits_budget"] is True
    assert pairs["equal_latency"]["reference"] == "cnn_dqn_residual_seed9"
    assert pairs["equal_latency"]["challenger"] == \
        "ensemble_mlp_control_3seed"
    assert pairs["equal_latency"]["fits_budget"] is True
    assert frozen["selected_single"] == "cnn_dqn_residual_seed9"
    assert frozen["best_ensemble"] == "ensemble_cnn_dqn_residual_3seed"
    assert frozen["two_seed_plain_members"] == [
        "cnn_dqn_plain_seed8", "cnn_dqn_plain_seed9"]
    assert "ensemble_cnn_dqn_plain_2seed" in frozen["frozen_policies"]
    assert "cnn_dqn_residual_seed9" in frozen["frozen_policies"]


def test_stage3_deeparcade_9_equal_budget_pair_flags_over_budget():
    registry = build_candidate_registry(RUNS)
    rows = _fake_validation_rows()
    rates = _fake_rates()
    rates["ensemble_mlp_control_3seed"]["decisions_per_second"] = 500.0
    pairs = build_equal_budget_pairs(
        build_selection_protocol(), registry, rows, rates)
    assert pairs["equal_latency"]["fits_budget"] is False
    assert pairs["equal_parameter"]["fits_budget"] is True


def test_stage3_deeparcade_9_study_doc_round_trip_and_freeze():
    protocol = build_selection_protocol()
    registry = build_candidate_registry(RUNS)
    rows = _fake_validation_rows()
    rates = _fake_rates()
    frozen = freeze_selection(protocol, registry, rows, rates)
    doc = build_study_document(protocol, registry, rows, frozen)
    doc["inference"] = rates
    assert doc["test"] is None
    assert validate_study_document(doc) is doc
    tampered = copy.deepcopy(doc)
    tampered["validation"]["summary"]["cnn_dqn_residual_seed9"]["mean"] += 1.0
    with pytest.raises(ValueError):
        validate_study_document(tampered)
    test_rows = {
        name: _fake_rows(name, "test", [20.0] * 5, start=500)
        for name in frozen["frozen_policies"]
    }
    filled = attach_final_test(doc, test_rows)
    assert filled["test"] is not None
    assert validate_study_document(filled) is filled
    with pytest.raises(ValueError):
        attach_final_test(filled, test_rows)
    wrong = copy.deepcopy(doc)
    extra = dict(test_rows)
    extra["greedy"] = _fake_rows("greedy", "test", [1.0] * 5, start=500)
    with pytest.raises(ValueError):
        attach_final_test(wrong, extra)


def test_stage3_deeparcade_9_selection_never_reads_test_rows():
    protocol = build_selection_protocol()
    registry = build_candidate_registry(RUNS)
    rows = _fake_validation_rows()
    rows["cnn_dqn_residual_seed9"] = _fake_rows(
        "cnn_dqn_residual_seed9", "test", [99.0] * 5)
    with pytest.raises(ValueError):
        freeze_selection(protocol, registry, rows, _fake_rates())


def test_stage3_deeparcade_9_frozen_policies_include_two_seed_ensemble():
    protocol = build_selection_protocol()
    registry = build_candidate_registry(RUNS)
    rows = _fake_validation_rows()
    rates = _fake_rates()
    frozen = freeze_selection(protocol, registry, rows, rates)
    doc = build_study_document(protocol, registry, rows, frozen)
    doc["inference"] = rates
    policies = load_frozen_policies(doc, RUNS)
    assert sorted(policies) == sorted(frozen["frozen_policies"])
    two_seed = policies["ensemble_cnn_dqn_plain_2seed"]
    assert two_seed.params == 27590
    assert len(two_seed.members) == 2


def test_stage3_deeparcade_9_candidate_definitions_match_registry():
    defs = candidate_definitions()
    assert len(defs) == 9
    assert [d["name"] for d in defs] == sorted(CANDIDATE_PARAMS)
    for d in defs:
        assert os.path.exists(os.path.join(RUNS, d["weights_file"]))
        assert os.path.exists(os.path.join(RUNS, d["meta_file"]))
