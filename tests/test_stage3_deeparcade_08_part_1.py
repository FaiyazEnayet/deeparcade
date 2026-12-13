"""R-08 part 1: value-guided search contract, oracle and baseline.

Part 1 lays the groundwork only. These tests pin the three-way
ablation contract (pure search, value-only, trained-value-guided
search hybrid) under matched compute, the frozen value-estimator
manifest format, the independent exhaustive oracle against
hand-computed fixture values, the fresh split allocations, and the
committed pure-search baseline document, which must recompute from
its stored rows and reject tampering. No value estimator is trained
here and no shipped tier changes.
"""

import copy
import json
import os

import pytest

from narcade.experiment_seeds import (
    check_split_allocation,
    derive_key,
)
from narcade.models import CNN_ENCODER_VARIANTS
from narcade.snake import LEFT, RIGHT, STRAIGHT, SnakeEnv
from narcade.value_search import (
    ARMS,
    BASELINE_EPISODES,
    ENCODER_VARIANTS,
    GAMMA,
    HYBRID_LABEL,
    TEST_COUNT,
    TEST_START,
    VALIDATION_COUNT,
    VALIDATION_START,
    ComputeBudget,
    ComputeLedger,
    SearchState,
    ValueSearchError,
    _oracle_step,
    build_ablation_contract,
    build_baseline_document,
    fixture_states,
    oracle_action_values,
    oracle_best_actions,
    oracle_value,
    require_matched_budgets,
    validate_ablation_contract,
    validate_baseline_document,
    validate_value_manifest,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE_PATH = os.path.join(ROOT, "runs", "r08_value_search_baseline.json")


def _valid_manifest():
    return {
        "kind": "deeparcade-value-estimator-manifest",
        "schema_version": 1,
        "label": HYBRID_LABEL,
        "frozen": True,
        "value_units": "discounted future food count",
        "gamma": GAMMA,
        "encoder_variant": "tail",
        "board": [12, 12],
        "checkpoint_sha256": "a" * 64,
        "training_data_sha256": "b" * 64,
        "training": {"namespace": "train", "start": 0, "count": 2000},
    }


def _synthetic_rows(episodes=2):
    rows = []
    for offset in range(episodes):
        decisions = 10 + offset
        rows.append({
            "index": VALIDATION_START + offset,
            "env_key": derive_key("validation", VALIDATION_START + offset,
                                  "env"),
            "policy_key": derive_key("validation",
                                     VALIDATION_START + offset, "policy"),
            "score": 3 + offset,
            "steps": decisions,
            "decisions": decisions,
            "simulator_calls": decisions * 40,
            "value_evaluations": 0,
            "decision_seconds": [0.01] * decisions,
        })
    return rows


def test_stage3_deeparcade_08_part_1_contract_shape():
    contract = build_ablation_contract()
    assert validate_ablation_contract(contract) is contract
    assert contract["arms"] == list(ARMS)
    assert contract["label"] == "trained-value-guided search hybrid"
    assert contract["negative_results_retained"] is True
    status = contract["status"]
    assert status["part"] == 1
    assert status["baseline_captured"] is True
    # Part 1 promotes nothing and reads no test episode.
    assert status["value_estimator_trained"] is False
    assert status["value_only_run"] is False
    assert status["hybrid_run"] is False
    assert status["test_read"] is False
    assert status["performance_promotion"] is False


def test_stage3_deeparcade_08_part_1_contract_drift_refused():
    for mutate in (
        lambda c: c.update(label="trained Grandmaster"),
        lambda c: c.update(arms=["pure_search", "hybrid"]),
        lambda c: c["splits"]["test"].update(start=0),
        lambda c: c["status"].update(test_read=True),
        lambda c: c["status"].update(performance_promotion=True),
        lambda c: c.update(simulation_budgets=[40, 80, 160]),
    ):
        contract = copy.deepcopy(build_ablation_contract())
        mutate(contract)
        with pytest.raises(ValueSearchError):
            validate_ablation_contract(contract)


def test_stage3_deeparcade_08_part_1_split_allocations_fresh():
    # The reserved ranges check clean for R-08 and are refused to any
    # other study, so held-out episodes cannot be silently re-read.
    check_split_allocation("validation", VALIDATION_START,
                           VALIDATION_COUNT, "R-08")
    check_split_allocation("test", TEST_START, TEST_COUNT, "R-08")
    with pytest.raises(ValueError):
        check_split_allocation("validation", VALIDATION_START, 10, "R-99")
    with pytest.raises(ValueError):
        check_split_allocation("test", TEST_START, 10, "R-99")


def test_stage3_deeparcade_08_part_1_oracle_food_ahead_and_left():
    fixtures = fixture_states()
    ahead = oracle_action_values(fixtures["food_ahead"], horizon=1)
    assert ahead == {STRAIGHT: 1.0, LEFT: 0.0, RIGHT: 0.0}
    assert oracle_best_actions(fixtures["food_ahead"], horizon=1) == (
        STRAIGHT,)
    left = oracle_action_values(fixtures["food_left"], horizon=1)
    assert left == {STRAIGHT: 0.0, LEFT: 1.0, RIGHT: 0.0}
    assert oracle_best_actions(fixtures["food_left"], horizon=1) == (LEFT,)


def test_stage3_deeparcade_08_part_1_oracle_wall_ahead_discount():
    # Straight dies on the wall. Left then straight eats one step
    # later, worth exactly gamma. Right cannot reach the food in the
    # remaining step.
    values = oracle_action_values(fixture_states()["wall_ahead"], horizon=2)
    assert values[STRAIGHT] == 0.0
    assert values[LEFT] == pytest.approx(GAMMA)
    assert values[RIGHT] == 0.0
    assert oracle_value(fixture_states()["wall_ahead"], horizon=2) == \
        pytest.approx(GAMMA)


def test_stage3_deeparcade_08_part_1_oracle_tail_vacates():
    state = fixture_states()["tail_vacates"]
    outcomes = _oracle_step(state.body, state.food, state.heading,
                            state.walls, state.width, state.height,
                            STRAIGHT)
    # Moving onto the vacating tail cell is legal: one live successor.
    assert len(outcomes) == 1
    probability, ate, successor = outcomes[0]
    assert probability == 1.0 and ate is False and successor is not None
    assert successor[0][-1] == state.body[0]
    # The food is out of reach at horizon 1, so every value is zero
    # and the tie is reported, not broken.
    assert oracle_best_actions(state, horizon=1) == (STRAIGHT, LEFT, RIGHT)


def test_stage3_deeparcade_08_part_1_oracle_win_and_timeout():
    # Eating the last food on a full board wins and pays exactly 1.
    win = SearchState(width=3, height=2,
                      body=((0, 0), (0, 1), (0, 2), (1, 2), (1, 1)),
                      food=(1, 0), heading=3)
    assert oracle_action_values(win, horizon=5)[STRAIGHT] == 1.0
    # Food on the final allowed step still counts; with no steps
    # left, nothing counts.
    last_step = SearchState(width=5, height=5,
                            body=((2, 0), (2, 1), (2, 2)), food=(2, 3),
                            heading=1, steps=4, max_steps=5)
    assert oracle_action_values(last_step, horizon=10)[STRAIGHT] == 1.0
    no_time = SearchState(width=5, height=5,
                          body=((2, 0), (2, 1), (2, 2)), food=(2, 3),
                          heading=1, steps=5, max_steps=5)
    assert oracle_action_values(no_time, horizon=10) == {
        STRAIGHT: 0.0, LEFT: 0.0, RIGHT: 0.0}
    # A won board and a zero horizon both value at zero.
    won = SearchState(width=3, height=2,
                      body=((0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0)),
                      food=None, heading=3)
    assert oracle_value(won, horizon=5) == 0.0
    assert oracle_value(fixture_states()["food_ahead"], horizon=0) == 0.0


def test_stage3_deeparcade_08_part_1_oracle_respawn_expectation():
    # Horizon 2 from food_ahead: straight eats now (1.0) and the
    # respawned food is uniform over the 21 free cells, so the second
    # step adds gamma times the chance a free cell is one move from
    # the new head (2, 3) heading right. The reachable cells are
    # (2, 4), (1, 3) and (3, 3): 3 of 21, and no other first action
    # eats within two steps except turning toward the food, which
    # cannot eat before step 2 either. The exact expectation pins
    # the chance-node averaging.
    values = oracle_action_values(fixture_states()["food_ahead"], horizon=2)
    assert values[STRAIGHT] == pytest.approx(1.0 + GAMMA * 3 / 21)
    assert values[LEFT] == 0.0
    assert values[RIGHT] == 0.0


def test_stage3_deeparcade_08_part_1_state_validation():
    with pytest.raises(ValueSearchError):
        SearchState(width=5, height=5, body=((2, 0), (2, 2)),
                    food=(0, 0), heading=1)  # not contiguous
    with pytest.raises(ValueSearchError):
        SearchState(width=5, height=5, body=((2, 0), (2, 1), (2, 1)),
                    food=(0, 0), heading=1)  # repeated cell
    with pytest.raises(ValueSearchError):
        SearchState(width=5, height=5, body=((2, 0), (2, 1), (2, 2)),
                    food=(2, 1), heading=1)  # food on the body
    with pytest.raises(ValueSearchError):
        SearchState(width=5, height=5, body=((2, 0), (2, 1), (2, 2)),
                    food=(0, 0), heading=4)  # bad heading
    env = SnakeEnv(width=12, height=12, seed=3)
    before = (tuple(env.body), env.food, env.heading, env.steps)
    state = SearchState.from_env(env)
    assert (tuple(env.body), env.food, env.heading, env.steps) == before
    assert state.body == before[0] and state.food == before[1]


def test_stage3_deeparcade_08_part_1_matched_budgets_required():
    budget = ComputeBudget(simulator_calls=40)
    matched = {arm: budget for arm in ARMS}
    assert require_matched_budgets(matched) is budget
    with pytest.raises(ValueSearchError):
        require_matched_budgets({"pure_search": budget, "hybrid": budget})
    with pytest.raises(ValueSearchError):
        require_matched_budgets({
            "pure_search": budget,
            "value_only": budget,
            "hybrid": ComputeBudget(simulator_calls=80),
        })
    with pytest.raises(ValueSearchError):
        ComputeBudget(simulator_calls=0)


def test_stage3_deeparcade_08_part_1_compute_ledger():
    ledger = ComputeLedger()
    ledger.record_decision(simulator_calls=40, value_evaluations=3)
    ledger.record_decision(simulator_calls=40, value_evaluations=3)
    summary = ledger.as_dict()
    assert summary["decisions"] == 2
    assert summary["simulator_calls"] == 80
    assert summary["value_evaluations"] == 6
    assert summary["simulator_calls_per_decision"] == 40.0
    budget = ComputeBudget(simulator_calls=40, wall_seconds=0.1)
    ledger.check_decision(budget, simulator_calls=40, elapsed_seconds=0.1)
    with pytest.raises(ValueSearchError):
        ledger.check_decision(budget, simulator_calls=41,
                              elapsed_seconds=0.01)
    with pytest.raises(ValueSearchError):
        ledger.check_decision(budget, simulator_calls=40,
                              elapsed_seconds=0.11)


def test_stage3_deeparcade_08_part_1_manifest_valid_and_pinned():
    manifest = _valid_manifest()
    assert validate_value_manifest(manifest) is manifest
    # The variant names repeated in the contract module stay in step
    # with the encoder registry they mirror.
    assert set(ENCODER_VARIANTS) == set(CNN_ENCODER_VARIANTS)


def test_stage3_deeparcade_08_part_1_manifest_fails_closed():
    mutations = (
        lambda m: m.update(label="trained Grandmaster"),
        lambda m: m.update(frozen=False),
        lambda m: m.update(value_units="score"),
        lambda m: m.update(gamma=0.99),
        lambda m: m.update(encoder_variant="unknown"),
        lambda m: m.update(board=[8, 8]),
        lambda m: m.update(checkpoint_sha256="0" * 64),
        lambda m: m.update(training_data_sha256="not-a-hash"),
        lambda m: m["training"].update(namespace="validation"),
        lambda m: m["training"].update(namespace="test"),
        lambda m: m["training"].update(count=0),
    )
    for mutate in mutations:
        manifest = copy.deepcopy(_valid_manifest())
        mutate(manifest)
        with pytest.raises(ValueSearchError):
            validate_value_manifest(manifest)


def test_stage3_deeparcade_08_part_1_baseline_document_round_trip():
    doc = build_baseline_document(_synthetic_rows())
    assert validate_baseline_document(doc) is doc
    assert doc["summary"]["episodes"] == 2
    assert doc["summary"]["mean_score"] == 3.5
    assert doc["summary"]["total_simulator_calls"] == (10 + 11) * 40
    assert doc["contract"]["status"]["test_read"] is False


def test_stage3_deeparcade_08_part_1_baseline_tamper_refused():
    doc = build_baseline_document(_synthetic_rows())
    for mutate in (
        lambda d: d["summary"].update(mean_score=99.0),
        lambda d: d["rows"][0].update(score=99),
        lambda d: d["rows"][0].update(index=VALIDATION_START + 5),
        lambda d: d["rows"][0].update(simulator_calls=1),
        lambda d: d["rows"][0].update(decision_seconds=[0.01]),
        lambda d: d["config"].update(simulations_per_decision=160),
        lambda d: d.update(arm="hybrid"),
    ):
        tampered = copy.deepcopy(doc)
        mutate(tampered)
        with pytest.raises(ValueSearchError):
            validate_baseline_document(tampered)


def test_stage3_deeparcade_08_part_1_committed_baseline_document():
    with open(BASELINE_PATH, encoding="utf-8") as f:
        doc = json.load(f)
    validate_baseline_document(doc)
    assert doc["summary"]["episodes"] == BASELINE_EPISODES
    assert doc["config"]["simulations_per_decision"] == 40
    for offset, row in enumerate(doc["rows"]):
        index = VALIDATION_START + offset
        assert row["index"] == index
        assert row["env_key"] == derive_key("validation", index, "env")
        assert row["policy_key"] == derive_key("validation", index,
                                               "policy")
        assert row["value_evaluations"] == 0
