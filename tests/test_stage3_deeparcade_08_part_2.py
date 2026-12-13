"""R-08 part 2: frozen value estimator and the three-way ablation.

Part 2 trains the CNN value estimator on train-namespace
trajectories, freezes it behind the part 1 manifest, implements the
value-only and hybrid arms, and reads validation and then test once
at matched simulator calls. These tests pin the arm mechanics with
known-answer value functions, the estimator checkpoint discipline,
and the committed ablation document, which must recompute from its
rows and reject tampering. No shipped tier changes and nothing
activates by default.
"""

import copy
import json
import os

import pytest

from narcade.experiment_seeds import derive_key
from narcade.mcts import MCTSPlayer
from narcade.snake import LEFT, RIGHT, STRAIGHT, SnakeEnv
from narcade.value_estimator import (
    ENCODER_VARIANT,
    FrozenValueEstimator,
    ValueEstimatorError,
    ValueNet,
    build_value_manifest,
    encode_value_state,
    export_value_checkpoint,
    generate_trajectories,
    validate_value_checkpoint,
)
from narcade.value_search import (
    GAMMA,
    HYBRID_LABEL,
    SIMULATION_BUDGETS,
    TEST_START,
    VALIDATION_START,
    HybridPlayer,
    ValueOnlyPlayer,
    ValueSearchError,
    build_ablation_document,
    clip_value,
    discounted_returns_to_go,
    validate_ablation_document,
    validate_value_manifest,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ABLATION_PATH = os.path.join(ROOT, "runs", "r08_value_search_ablation.json")
WEIGHTS_PATH = os.path.join(ROOT, "runs", "r08_value_estimator_weights.json")
MANIFEST_PATH = os.path.join(
    ROOT, "runs", "r08_value_estimator_manifest.json")


def _distance_value(body, food, heading, walls, width, height):
    """Known-answer stand-in estimator: closer to food is worth more."""
    distance = abs(body[-1][0] - food[0]) + abs(body[-1][1] - food[1])
    return max(0.0, 5.0 - 0.2 * distance)


def _env_with(body, food, heading):
    env = SnakeEnv(width=12, height=12, seed=1, max_steps=300)
    from collections import deque
    env.body = deque(body)
    env.food = food
    env.heading = heading
    env.steps = 0
    env.score = len(body) - 3
    env.done = False
    return env


def test_stage3_deeparcade_08_part_2_returns_to_go_known_answers():
    targets = discounted_returns_to_go([False, True, False, True])
    assert targets[3] == 1.0
    assert targets[2] == GAMMA
    assert targets[1] == pytest.approx(1.0 + GAMMA ** 2)
    assert targets[0] == pytest.approx(GAMMA + GAMMA ** 3)
    assert discounted_returns_to_go([]) == []
    with pytest.raises(ValueSearchError):
        discounted_returns_to_go([True], gamma=0.0)


def test_stage3_deeparcade_08_part_2_clip_value_contract_range():
    assert clip_value(-3.0) == 0.0
    assert clip_value(2.5) == 2.5
    assert clip_value(100.0) == pytest.approx(20.0)
    with pytest.raises(ValueSearchError):
        clip_value(float("nan"))


def test_stage3_deeparcade_08_part_2_value_only_eats_and_avoids_death():
    # Food directly ahead: straight eats and must win.
    env = _env_with([(6, 4), (6, 5), (6, 6)], (6, 7), 1)
    player = ValueOnlyPlayer(lambda *args: 0.0, seed=1)
    scores = player.action_values(env)
    assert scores[STRAIGHT] == 1.0
    assert scores[LEFT] == 0.0 and scores[RIGHT] == 0.0
    assert player.act(env) == STRAIGHT
    assert player.last_value_evaluations == 3
    # Head at the right wall: straight dies and scores exactly the
    # oracle's 0 future food; a surviving turn must be chosen.
    env = _env_with([(6, 9), (6, 10), (6, 11)], (2, 11), 1)
    player = ValueOnlyPlayer(_distance_value, seed=1)
    scores = player.action_values(env)
    assert scores[STRAIGHT] == 0.0
    assert player.act(env) in (LEFT, RIGHT)
    assert player.last_value_evaluations == 2


def test_stage3_deeparcade_08_part_2_value_only_deterministic():
    actions = []
    for _ in range(2):
        env = SnakeEnv(width=12, height=12, seed=7, max_steps=300)
        player = ValueOnlyPlayer(_distance_value, seed=11)
        played = []
        while not env.done and len(played) < 60:
            action = player.act(env)
            played.append(action)
            env.step(action)
        actions.append(played)
    assert actions[0] == actions[1]


def test_stage3_deeparcade_08_part_2_hybrid_counts_leaf_evaluations():
    env = SnakeEnv(width=12, height=12, seed=3, max_steps=300)
    hybrid = HybridPlayer(simulations=40, value_fn=_distance_value, seed=5)
    action = hybrid.act(env)
    assert action in (STRAIGHT, LEFT, RIGHT)
    assert 0 < hybrid.last_value_evaluations <= 40
    # Same seed and same value function reproduce the same decision.
    env = SnakeEnv(width=12, height=12, seed=3, max_steps=300)
    again = HybridPlayer(simulations=40, value_fn=_distance_value, seed=5)
    assert again.act(env) == action
    assert again.last_value_evaluations == hybrid.last_value_evaluations


def test_stage3_deeparcade_08_part_2_pure_search_unchanged_by_hook():
    # The leaf-evaluator hook defaults off: pure search spends no
    # value evaluations and a fixed seed reproduces its decision.
    decisions = []
    for _ in range(2):
        env = SnakeEnv(width=12, height=12, seed=3, max_steps=300)
        pure = MCTSPlayer(simulations=40, seed=5, rollout="greedy")
        decisions.append(pure.act(env))
        assert pure.last_leaf_evaluations == 0
        assert pure.leaf_evaluator is None
    assert decisions[0] == decisions[1]


def test_stage3_deeparcade_08_part_2_encoder_shape_and_grid():
    spatial, heading = encode_value_state(
        ((6, 4), (6, 5), (6, 6)), (2, 10), 1)
    assert spatial.shape == (5, 12, 12)
    assert spatial.dtype.name == "uint8"
    assert heading.shape == (4,)
    assert heading[1] == 1.0
    assert spatial[0, 6, 6] == 255  # head plane
    assert spatial[2, 2, 10] == 255  # food plane
    assert ENCODER_VARIANT == "age"


def test_stage3_deeparcade_08_part_2_training_data_train_only():
    spatial, heading, targets, stats = generate_trajectories(0, 4)
    assert stats["episodes"] == 4
    assert spatial.shape[0] == heading.shape[0] == targets.shape[0]
    assert stats["samples"] == targets.shape[0]
    assert (targets >= 0).all()
    assert (targets <= 20.0).all()
    # Deterministic: the same train range regenerates the same data.
    again = generate_trajectories(0, 4)
    assert (again[2] == targets).all()
    assert (again[0] == spatial).all()


def test_stage3_deeparcade_08_part_2_checkpoint_round_trip_and_tamper():
    net = ValueNet()
    doc = export_value_checkpoint(net)
    validate_value_checkpoint(doc)
    estimator = FrozenValueEstimator(doc)
    value = estimator(((6, 4), (6, 5), (6, 6)), (2, 10), 1,
                      frozenset(), 12, 12)
    assert 0.0 <= value <= 20.0
    tampered = copy.deepcopy(doc)
    tampered["layers"][0]["values"][0][0][0][0] += 1.0
    with pytest.raises(ValueEstimatorError):
        validate_value_checkpoint(tampered)
    relabeled = copy.deepcopy(doc)
    relabeled["label"] = "purely trained Grandmaster"
    with pytest.raises(ValueEstimatorError):
        validate_value_checkpoint(relabeled)


def _synthetic_manifest():
    return {
        "kind": "deeparcade-value-estimator-manifest",
        "schema_version": 1,
        "label": HYBRID_LABEL,
        "frozen": True,
        "value_units": "discounted future food count",
        "gamma": GAMMA,
        "encoder_variant": "age",
        "board": [12, 12],
        "checkpoint_sha256": "a" * 64,
        "training_data_sha256": "b" * 64,
        "training": {"namespace": "train", "start": 0, "count": 1200},
    }


def _synthetic_rows(split, budget, episodes=3, evaluations=0):
    start = VALIDATION_START if split == "validation" else TEST_START
    rows = []
    for offset in range(episodes):
        decisions = 100 + offset
        rows.append({
            "index": start + offset,
            "env_key": derive_key(split, start + offset, "env"),
            "policy_key": derive_key(split, start + offset, "policy"),
            "score": 10 + offset,
            "steps": decisions,
            "decisions": decisions,
            "simulator_calls": decisions * budget,
            "value_evaluations": evaluations * decisions,
            "decision_seconds": [0.01] * decisions,
        })
    return rows


def _synthetic_split_rows(split):
    return {
        "pure_search": {budget: _synthetic_rows(split, budget)
                        for budget in SIMULATION_BUDGETS},
        "hybrid": {budget: _synthetic_rows(split, budget,
                                           evaluations=budget)
                   for budget in SIMULATION_BUDGETS},
        "value_only": _synthetic_rows(split, 0, evaluations=3),
    }


def test_stage3_deeparcade_08_part_2_ablation_document_round_trip():
    doc = build_ablation_document(
        {"validation": _synthetic_split_rows("validation"),
         "test": _synthetic_split_rows("test")},
        _synthetic_manifest())
    validate_ablation_document(doc)
    assert doc["status"]["test_reads"] == 1
    assert doc["status"]["tuning_on_test"] is False
    paired = doc["splits"]["test"]["paired"][
        "hybrid_minus_pure_search_40"]
    assert paired["mean_score_difference"] == 0.0
    tampered = copy.deepcopy(doc)
    tampered["splits"]["test"]["arms"]["hybrid"]["40"]["rows"][0][
        "score"] += 5
    with pytest.raises(ValueSearchError):
        validate_ablation_document(tampered)
    unmatched = copy.deepcopy(doc)
    unmatched["splits"]["validation"]["arms"]["hybrid"]["80"]["rows"][0][
        "simulator_calls"] += 80
    with pytest.raises(ValueSearchError):
        validate_ablation_document(unmatched)


def test_stage3_deeparcade_08_part_2_manifest_builds_from_record():
    checkpoint = export_value_checkpoint(ValueNet())
    record = {
        "training_data_sha256": "c" * 64,
        "fit": {"start": 0, "count": 1200},
    }
    manifest = build_value_manifest(checkpoint, record)
    validate_value_manifest(manifest)
    assert manifest["checkpoint_sha256"] == checkpoint["weights_sha256"]
    assert manifest["training"]["namespace"] == "train"


def test_stage3_deeparcade_08_part_2_committed_artifacts():
    with open(MANIFEST_PATH, encoding="utf-8") as handle:
        manifest = json.load(handle)
    validate_value_manifest(manifest)
    assert manifest["training"]["namespace"] == "train"
    estimator = FrozenValueEstimator(WEIGHTS_PATH)
    assert estimator.weights_sha256 == manifest["checkpoint_sha256"]
    with open(ABLATION_PATH, encoding="utf-8") as handle:
        doc = json.load(handle)
    validate_ablation_document(doc)
    assert doc["manifest"]["checkpoint_sha256"] == \
        manifest["checkpoint_sha256"]
    assert doc["manifest"]["training_data_sha256"] == \
        manifest["training_data_sha256"]
    for split in ("validation", "test"):
        arms = doc["splits"][split]["arms"]
        for budget in SIMULATION_BUDGETS:
            pure = arms["pure_search"][str(budget)]["summary"]
            hybrid = arms["hybrid"][str(budget)]["summary"]
            assert pure["simulator_calls_per_decision"] == budget
            assert hybrid["simulator_calls_per_decision"] == budget
            assert pure["value_evaluations_per_decision"] == 0.0
            assert hybrid["value_evaluations_per_decision"] > 0.0
        value_only = arms["value_only"]["summary"]
        assert value_only["simulator_calls_per_decision"] == 0.0
        assert 0.0 < value_only["value_evaluations_per_decision"] <= 3.0
