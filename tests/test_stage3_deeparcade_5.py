"""DA5: planning versus inference tradeoff.

Budgeted MCTS (node budget and wall-clock deadline), model-guided
rollouts, and latency-constrained selection across greedy, learned
inference and pure search arms, measured on fixed seeds and boards.
The default search must stay exactly as shipped: every new control is
opt-in and off by default.
"""

import copy
import math

import pytest

from narcade.experiment_seeds import check_split_allocation
from narcade.mcts import MCTSPlayer
from narcade.planning_tradeoff import (
    build_tradeoff_document,
    percentile,
    select_under_latency_budget,
    summarize_arm_rows,
    validate_tradeoff_document,
)
from narcade.snake import LEFT, RIGHT, STRAIGHT, SnakeEnv


def _env(seed=123):
    return SnakeEnv(width=12, height=12, seed=seed)


def test_stage3_deeparcade_5_default_search_unchanged_known_answer():
    """Known answer recorded from the shipped search before DA5: the
    opening at env seed 123 (body (6,4)-(6,6), food (1,1), heading
    east) at 40 simulations answers LEFT for player seeds 1, 7, 42,
    and the diagnostics describe a full, untruncated search."""
    for seed in (1, 7, 42):
        player = MCTSPlayer(simulations=40, seed=seed)
        assert player.act(_env()) == LEFT
        diag = player.last_search_diagnostics
        assert diag["simulations_requested"] == 40
        assert diag["simulations_completed"] == 40
        assert diag["deadline_hit"] is False
        assert diag["node_budget_hit"] is False
        assert diag["nodes_created"] > 1
        assert sum(diag["root_visits"].values()) == 40


def test_stage3_deeparcade_5_node_budget_caps_nodes_deterministically():
    """A node budget caps tree size exactly, is reproducible for a
    fixed seed (stochastic search, deterministic budget), and still
    completes every requested simulation by rolling out from the
    deepest existing node once expansion is blocked."""
    actions = []
    for _ in range(2):
        player = MCTSPlayer(simulations=80, seed=7, node_budget=10)
        actions.append(player.act(_env()))
        diag = player.last_search_diagnostics
        assert diag["nodes_created"] == 10
        assert diag["node_budget"] == 10
        assert diag["node_budget_hit"] is True
        assert diag["simulations_completed"] == 80
    assert actions[0] == actions[1]


def test_stage3_deeparcade_5_node_budget_one_falls_back_to_greedy():
    """With room for the root only, no child can be created, so the
    player falls back to the greedy safe move toward the food instead
    of failing or returning an arbitrary action. Food at (1,1) from
    head (6,6) heading east: LEFT (north) and STRAIGHT (east) differ
    in distance, LEFT is closer."""
    player = MCTSPlayer(simulations=80, seed=7, node_budget=1)
    assert player.act(_env()) == LEFT
    diag = player.last_search_diagnostics
    assert diag["nodes_created"] == 1
    assert diag["root_visits"] == {}


def test_stage3_deeparcade_5_deadline_truncates_after_first_simulation():
    """Timeout dynamics: an already-expired deadline still completes
    exactly one simulation (so the answer comes from search, not a
    fallback), reports the hit, and a generous deadline completes the
    full budget with no hit."""
    player = MCTSPlayer(simulations=80, seed=7, deadline_seconds=1e-9)
    action = player.act(_env())
    assert action in (STRAIGHT, LEFT, RIGHT)
    diag = player.last_search_diagnostics
    assert diag["simulations_completed"] == 1
    assert diag["deadline_hit"] is True
    assert diag["elapsed_seconds"] >= 0.0

    player = MCTSPlayer(simulations=20, seed=7, deadline_seconds=60.0)
    player.act(_env())
    diag = player.last_search_diagnostics
    assert diag["simulations_completed"] == 20
    assert diag["deadline_hit"] is False


def test_stage3_deeparcade_5_budget_validation():
    with pytest.raises(ValueError):
        MCTSPlayer(node_budget=0)
    with pytest.raises(ValueError):
        MCTSPlayer(node_budget=2.5)
    with pytest.raises(ValueError):
        MCTSPlayer(deadline_seconds=0)
    with pytest.raises(ValueError):
        MCTSPlayer(deadline_seconds=math.inf)
    with pytest.raises(ValueError):
        MCTSPlayer(rollout="model")  # needs a value function
    with pytest.raises(ValueError):
        MCTSPlayer(rollout="greedy",
                   rollout_value_fn=lambda *args: 0.0)


def test_stage3_deeparcade_5_model_guided_rollout_counts_and_repeats():
    """Model-guided rollouts score each safe successor with the
    learned value function. A stub value that rewards closeness to
    the food must be consulted, counted, and reproducible."""
    calls = []

    def value_fn(body, food, heading, walls, width, height):
        calls.append((tuple(body), food, heading))
        head = body[-1]
        return 20.0 - float(abs(head[0] - food[0])
                            + abs(head[1] - food[1]))

    actions = []
    for _ in range(2):
        calls.clear()
        player = MCTSPlayer(simulations=10, seed=3, rollout="model",
                            rollout_steps=5, rollout_value_fn=value_fn)
        actions.append(player.act(_env()))
        diag = player.last_search_diagnostics
        assert diag["rollout_value_evaluations"] > 0
        assert diag["rollout_value_evaluations"] == len(calls)
        assert diag["leaf_evaluations"] == 0
    assert actions[0] == actions[1]


def test_stage3_deeparcade_5_model_rollout_rejects_nonfinite_value():
    player = MCTSPlayer(simulations=5, seed=3, rollout="model",
                        rollout_steps=3,
                        rollout_value_fn=lambda *args: math.nan)
    with pytest.raises(ValueError):
        player.act(_env())


def _summary(mean_score, p95):
    return {"mean_score": mean_score, "p95_seconds": p95}


def test_stage3_deeparcade_5_latency_constrained_selection():
    """Selection is judged against the latency budget first: the
    highest mean score among arms whose p95 fits, boundary included,
    ties broken by lower p95 then arm name; nothing eligible selects
    nothing rather than silently exceeding the budget."""
    summaries = {
        "greedy": _summary(12.0, 0.0002),
        "value_only": _summary(25.0, 0.001),
        "pure_mcts_40": _summary(28.0, 0.040),
        "pure_mcts_80": _summary(29.0, 0.080),
    }
    picked = select_under_latency_budget(summaries, 0.050)
    assert picked["selected"] == "pure_mcts_40"
    assert picked["eligible"] == ["greedy", "pure_mcts_40", "value_only"]
    # Boundary p95 exactly at the budget is eligible.
    assert select_under_latency_budget(summaries, 0.080)["selected"] \
        == "pure_mcts_80"
    assert select_under_latency_budget(summaries, 0.0001)["selected"] is None
    tied = {"b_arm": _summary(20.0, 0.010), "a_arm": _summary(20.0, 0.010),
            "c_arm": _summary(20.0, 0.005)}
    assert select_under_latency_budget(tied, 0.050)["selected"] == "c_arm"
    del tied["c_arm"]
    assert select_under_latency_budget(tied, 0.050)["selected"] == "a_arm"
    with pytest.raises(ValueError):
        select_under_latency_budget(summaries, 0)


def _row(index, score, latencies, sims=10):
    return {
        "index": index,
        "env_key": 1000 + index,
        "policy_key": 2000 + index,
        "score": score,
        "steps": len(latencies),
        "decisions": len(latencies),
        "decision_seconds": latencies,
        "simulations_completed": sims * len(latencies),
        "nodes_created_total": 11 * len(latencies),
        "nodes_created_max": 11,
        "deadline_hits": 0,
        "node_budget_hits": 0,
        "value_evaluations": 0,
    }


def test_stage3_deeparcade_5_percentile_and_summary_recompute():
    assert percentile([0.01, 0.02, 0.03, 0.04], 0.95) == 0.04
    rows = [_row(800, 10, [0.01, 0.03]), _row(801, 20, [0.02, 0.04])]
    summary = summarize_arm_rows(rows)
    assert summary["episodes"] == 2
    assert summary["mean_score"] == 15.0
    assert summary["p95_seconds"] == 0.04
    assert summary["simulations_per_decision"] == 10.0
    assert summary["nodes_per_decision"] == 11.0


def test_stage3_deeparcade_5_document_round_trip_and_tamper_rejection():
    arm_rows = {
        "greedy": [_row(800, 10, [0.001, 0.001], sims=0),
                   _row(801, 12, [0.001, 0.002], sims=0)],
        "pure_mcts_40": [_row(800, 28, [0.03, 0.04], sims=40),
                         _row(801, 30, [0.03, 0.05], sims=40)],
    }
    config = {"board": 12, "max_steps": 300, "namespace": "validation",
              "start_index": 800, "episodes": 2,
              "arms": {"greedy": {"kind": "greedy"},
                       "pure_mcts_40": {"kind": "pure_mcts",
                                        "simulations": 40}}}
    doc = build_tradeoff_document(
        arm_rows, config=config, latency_budgets_seconds=(0.005, 0.1),
        paired_pairs=(("pure_mcts_40", "greedy"),))
    validate_tradeoff_document(doc)
    assert doc["selections"]["0.005"]["selected"] == "greedy"
    assert doc["selections"]["0.1"]["selected"] == "pure_mcts_40"
    assert doc["paired_differences"]["pure_mcts_40_minus_greedy"][
        "mean_difference"] == 18.0

    tampered = copy.deepcopy(doc)
    tampered["summaries"]["greedy"]["mean_score"] = 99.0
    with pytest.raises(ValueError):
        validate_tradeoff_document(tampered)
    tampered = copy.deepcopy(doc)
    tampered["arms"]["greedy"][0]["score"] = 99
    with pytest.raises(ValueError):
        validate_tradeoff_document(tampered)


def test_stage3_deeparcade_5_validation_allocation_is_fresh():
    """DA5 reads validation indices 800-807, a range no earlier study
    allocated; the registry must say so."""
    check_split_allocation("validation", 800, 8, "DA5")


def test_stage3_deeparcade_5_committed_document_recomputes():
    """The committed DA5 document validates against its own rows and
    covers greedy, learned inference, pure search at three budgets,
    model-guided rollouts, and both budget kinds on the allocated
    validation indices."""
    import json
    import os

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "runs", "da5_planning_tradeoff.json"),
              encoding="utf-8") as handle:
        doc = json.load(handle)
    validate_tradeoff_document(doc)
    assert doc["provenance"] == "measured"
    assert doc["config"]["namespace"] == "validation"
    assert doc["config"]["start_index"] == 800
    assert doc["config"]["episodes"] == 8
    assert set(doc["arms"]) == {
        "greedy", "value_only", "pure_mcts_10", "pure_mcts_40",
        "pure_mcts_80", "model_rollout_10", "deadline_80_15ms",
        "node_budget_80_cap25",
    }
    for rows in doc["arms"].values():
        assert [row["index"] for row in rows] == list(range(800, 808))
    # Budget semantics in the measured rows: the node cap is exact,
    # the deadline truncates, pure arms complete their budgets.
    assert doc["summaries"]["node_budget_80_cap25"]["nodes_max"] == 25
    assert doc["summaries"]["deadline_80_15ms"][
        "simulations_per_decision"] < 80
    assert doc["summaries"]["deadline_80_15ms"][
        "deadline_hit_rate"] > 0.9
    for arm, sims in (("pure_mcts_10", 10), ("pure_mcts_40", 40),
                      ("pure_mcts_80", 80), ("model_rollout_10", 10)):
        assert doc["summaries"][arm]["simulations_per_decision"] == sims
    assert doc["summaries"]["greedy"]["simulations_per_decision"] == 0
    assert doc["summaries"]["model_rollout_10"][
        "value_evaluations_per_decision"] > 0
