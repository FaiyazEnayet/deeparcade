"""Stage 3 deeparcade R-06: risk-aware behavior diagnostics.

Known-answer fixtures for the deterministic cause labeler: each
hand-built trace has exactly one intended reading under the
definitions in narcade.risk_labels (wall, self-trap, avoidable
self-collision with tail timing, food pursuit into low escape
volume, timeout with an oscillatory loop, late-length saturation,
win), plus trace-schema rejection, the auxiliary terminal-risk head
measured separately from every policy, and a tiny end-to-end study
build with distinct model versions on paired episodes.
"""

import copy

import pytest

from narcade.experiment_seeds import check_split_allocation
from narcade.policies import GreedyPolicy
from narcade.risk_labels import (
    PRIMARY_CAUSES,
    auc_score,
    check_no_safety_claim,
    escape_volume,
    evaluate_risk_head,
    label_trace,
    record_episode,
    risk_dataset,
    summarize_labels,
    train_risk_head,
    validate_trace,
)
from narcade.snake import SnakeEnv
import scripts.analyze as analyze_mod
from scripts.r06_risk_study import build_study


def _trace(steps, outcome, score=0, final_length=None, width=12,
           height=12, obstacles=()):
    if final_length is None:
        final_length = len(steps[-1]["body"])
    return {
        "schema_version": 1,
        "episode": "fixture:0",
        "model_id": "fixture-v1",
        "width": width,
        "height": height,
        "obstacles": [list(cell) for cell in obstacles],
        "steps": steps,
        "outcome": outcome,
        "score": score,
        "final_length": final_length,
    }


def _step(body, heading, food, action, done=False, reason=None, score=0):
    return {
        "body": [list(cell) for cell in body],
        "heading": heading,
        "food": list(food) if food is not None else None,
        "score": score,
        "action": action,
        "done": done,
        "reason": reason,
    }


def test_stage3_deeparcade_06_escape_volume_known_answers():
    # Open board, length 3: every cell except the head and the neck
    # is reachable, and the tail cell counts because it vacates.
    body = [(6, 4), (6, 5), (6, 6)]
    assert escape_volume(body, 12, 12) == 144 - 2
    assert escape_volume(body, 12, 12, cap=3) == 3
    # Head ringed by its own body: nothing is reachable.
    pocket = [(2, 2), (2, 3), (2, 4), (3, 4), (4, 4), (4, 3), (4, 2),
              (3, 2), (3, 3)]
    assert escape_volume(pocket, 12, 12) == 0
    # An obstacle wall across the board halves the reachable space:
    # rows 0-4 (60 cells) minus head and neck.
    wall = [(5, c) for c in range(12)]
    assert escape_volume([(2, 4), (2, 5), (2, 6)], 12, 12,
                         obstacles=wall) == 60 - 2


def test_stage3_deeparcade_06_wall_death():
    trace = _trace(
        [_step([(6, 9), (6, 10), (6, 11)], 1, (0, 0), 0,
               done=True, reason="death")],
        "death")
    row = label_trace(trace)
    assert row["primary_cause"] == "wall"
    assert row["labels"] == []
    assert row["fatal_segment_index"] is None


def test_stage3_deeparcade_06_obstacle_death_is_wall():
    trace = _trace(
        [_step([(6, 4), (6, 5), (6, 6)], 1, (0, 0), 0,
               done=True, reason="death")],
        "death", obstacles=[(6, 7)])
    row = label_trace(trace)
    assert row["primary_cause"] == "wall"
    assert row["labels"] == ["obstacle_collision"]


def test_stage3_deeparcade_06_self_trap_with_tail_timing():
    # Head in a pocket: all three relative moves enter the body.
    pocket = [(2, 2), (2, 3), (2, 4), (3, 4), (4, 4), (4, 3), (4, 2),
              (3, 2), (3, 3)]
    # Turning left enters segment index 1, which would have vacated
    # within two non-eating moves.
    trace = _trace(
        [_step(pocket, 1, (0, 0), 1, done=True, reason="death")],
        "death")
    row = label_trace(trace)
    assert row["primary_cause"] == "self_trap"
    assert row["fatal_segment_index"] == 1
    # The fatal turn also approached the food into zero escape
    # volume, so the food-pursuit label applies as well.
    assert row["labels"] == ["food_pursuit_low_escape",
                             "body_tail_timing"]
    assert row["final_escape_volume"] == 0


def test_stage3_deeparcade_06_avoidable_self_collision():
    # Fatal move enters segment index 1, but turning up survives and
    # the reachable space is wide open: collision, not a trap.
    body = [(4, 7), (5, 7), (6, 7), (6, 8), (7, 8), (7, 9), (6, 9),
            (5, 9), (5, 8)]
    trace = _trace(
        [_step(body, 3, (0, 0), 0, done=True, reason="death")],
        "death")
    row = label_trace(trace)
    assert row["primary_cause"] == "self_collision"
    assert row["fatal_segment_index"] == 1
    assert row["labels"] == ["body_tail_timing"]
    assert row["final_escape_volume"] >= len(body)


def test_stage3_deeparcade_06_food_pursuit_into_low_escape():
    # The snake eats the food inside the pocket mouth, growing into
    # a state with zero escape volume, then dies against its body.
    before = [(1, 2), (2, 2), (2, 3), (2, 4), (3, 4), (4, 4), (4, 3),
              (4, 2), (3, 2)]
    after = before + [(3, 3)]
    trace = _trace(
        [_step(before, 1, (3, 3), 0, score=0),
         _step(after, 1, (0, 0), 0, done=True, reason="death",
               score=1)],
        "death", score=1)
    row = label_trace(trace)
    assert row["primary_cause"] == "self_trap"
    assert "food_pursuit_low_escape" in row["labels"]
    assert row["food_pursuit_low_escape_steps"] >= 1


def test_stage3_deeparcade_06_timeout_loop_and_tail_escapes():
    # Length-4 snake circling a 2x2 square: every move enters the
    # vacating tail cell and the opening configuration repeats every
    # four steps, three times in nine steps, until the timeout.
    bodies = [
        [(5, 5), (5, 6), (6, 6), (6, 5)],
        [(5, 6), (6, 6), (6, 5), (5, 5)],
        [(6, 6), (6, 5), (5, 5), (5, 6)],
        [(6, 5), (5, 5), (5, 6), (6, 6)],
    ]
    headings = [3, 0, 1, 2]
    steps = []
    for i in range(9):
        last = i == 8
        steps.append(_step(bodies[i % 4], headings[i % 4], (0, 0), 2,
                           done=last,
                           reason="timeout" if last else None))
    row = label_trace(_trace(steps, "timeout"))
    assert row["primary_cause"] == "timeout"
    assert "oscillatory_loop" in row["labels"]
    assert row["max_configuration_repeats"] == 3
    assert row["tail_timing_escapes"] == 9


def test_stage3_deeparcade_06_late_length_saturation():
    body = []
    for r in range(3):
        columns = range(12) if r % 2 == 0 else reversed(range(12))
        body.extend((r, c) for c in columns)
    assert len(body) == 36  # exactly a quarter of the board
    trace = _trace(
        [_step(body, 1, (11, 11), 0, done=True, reason="death",
               score=33)],
        "death", score=33)
    row = label_trace(trace)
    assert row["primary_cause"] == "wall"
    assert "late_length_saturation" in row["labels"]
    assert row["saturation_ratio"] == 0.25


def test_stage3_deeparcade_06_win():
    trace = _trace(
        [_step([(6, 4), (6, 5), (6, 6)], 1, None, 0,
               done=True, reason="win", score=141)],
        "win", score=141)
    row = label_trace(trace)
    assert row["primary_cause"] == "win"
    assert row["labels"] == []


def test_stage3_deeparcade_06_trace_schema_rejection():
    good = _trace(
        [_step([(6, 9), (6, 10), (6, 11)], 1, (0, 0), 0,
               done=True, reason="death")],
        "death")
    validate_trace(good)

    bad_schema = copy.deepcopy(good)
    bad_schema["schema_version"] = 99
    with pytest.raises(ValueError):
        validate_trace(bad_schema)

    food_on_body = copy.deepcopy(good)
    food_on_body["steps"][0]["food"] = [6, 10]
    with pytest.raises(ValueError):
        validate_trace(food_on_body)

    done_early = _trace(
        [_step([(6, 4), (6, 5), (6, 6)], 1, (0, 0), 0,
               done=True, reason="death"),
         _step([(6, 5), (6, 6), (6, 7)], 1, (0, 0), 0,
               done=True, reason="death")],
        "death")
    with pytest.raises(ValueError):
        validate_trace(done_early)

    outcome_mismatch = copy.deepcopy(good)
    outcome_mismatch["outcome"] = "timeout"
    with pytest.raises(ValueError):
        validate_trace(outcome_mismatch)


def test_stage3_deeparcade_06_record_and_summarize():
    rows = []
    for seed in (11, 12, 13):
        env = SnakeEnv(seed=seed)
        trace = record_episode(
            GreedyPolicy().act, env, f"test:{seed}", "greedy-v1")
        assert trace["score"] == env.score
        row = label_trace(trace)
        assert row["primary_cause"] in PRIMARY_CAUSES
        rows.append(row)
    summary = summarize_labels(rows)
    assert summary["episodes"] == 3
    assert abs(sum(summary["primary_cause_rates"].values()) - 1.0) < 1e-9
    # Score sits alongside the terminal-risk metrics in one row.
    for key in ("mean_score", "median_score", "death_rate",
                "timeout_rate", "primary_cause_rates", "label_rates"):
        assert key in summary


def test_stage3_deeparcade_06_auc_known_answers():
    assert auc_score([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
    assert auc_score([0, 1], [0.5, 0.5]) == 0.5
    assert auc_score([0, 1], [0.1, 0.9]) == 1.0
    with pytest.raises(ValueError):
        auc_score([1, 1], [0.1, 0.2])


def test_stage3_deeparcade_06_risk_dataset_censoring():
    death = _trace(
        [_step([(6, 9), (6, 10), (6, 11)], 1, (0, 0), 0,
               done=True, reason="death")],
        "death")
    features, labels = risk_dataset([death], horizon=10)
    assert labels == [1]
    assert len(features[0]) == 7

    # Timeout ending: steps within the horizon of the end are
    # censored, earlier steps are negative.
    steps = [
        _step([(6, 4), (6, 5), (6, 6)], 1, (0, 0), 0,
              done=(i == 8), reason="timeout" if i == 8 else None)
        for i in range(9)
    ]
    _, labels = risk_dataset([_trace(steps, "timeout")], horizon=2)
    assert labels == [0] * 6


def test_stage3_deeparcade_06_risk_head_separable_and_deterministic():
    # Positives: low escape ratio, many lethal moves. Negatives the
    # reverse. The head must rank them apart and refit identically.
    features, labels = [], []
    for i in range(40):
        jitter = (i % 5) * 0.01
        features.append([0.05 + jitter, 0.2, 1.0, 0.5, 0.5, 0.1, 0.1])
        labels.append(1)
        features.append([0.95 - jitter, 0.05, 0.0, 0.5, 0.5, 0.8, 0.0])
        labels.append(0)
    head = train_risk_head(features, labels)
    assert head == train_risk_head(features, labels)
    metrics = evaluate_risk_head(head, features, labels)
    assert metrics["auc"] > 0.95
    assert metrics["brier"] < metrics["base_rate_brier"]
    assert metrics["escape_only_auc"] > 0.95
    with pytest.raises(ValueError):
        train_risk_head(features, [1] * len(labels))


def test_stage3_deeparcade_06_analyze_risk_opt_in():
    report = analyze_mod.analyze_risk(
        GreedyPolicy().act, 2, seed0=31000, model_id="greedy")
    assert report["summary"]["episodes"] == 2
    assert len(report["episodes"]) == 2
    assert report["episodes"][0]["model_id"] == "greedy"


def test_stage3_deeparcade_06_split_allocation_is_fresh():
    check_split_allocation("test", 5000, 100, "R-06")
    with pytest.raises(ValueError):
        check_split_allocation("test", 5000, 100, "another-study")


def test_stage3_deeparcade_06_no_safety_claim_guard():
    check_no_safety_claim(
        {"conclusions": ["Measured death rate was 0.40."]})
    with pytest.raises(ValueError):
        check_no_safety_claim(
            {"conclusions": ["The pro policy is safe."]})


def test_stage3_deeparcade_06_study_document_tiny_build():
    document = build_study(test_count=3, train_per_policy=3)
    assert document["test_episodes"] == {
        "namespace": "test", "start": 5000, "count": 3,
        "paired_across_models": True,
    }
    versions = {
        name: document["models"][name]["model_version"]["version"]
        for name in document["models"]
    }
    assert len(set(versions.values())) == 4  # distinct model versions
    assert document["models"]["rookie"]["model_version"]["sha256"]
    assert document["models"]["pro"]["model_version"]["sha256"]
    assert (document["models"]["rookie"]["model_version"]["sha256"]
            != document["models"]["pro"]["model_version"]["sha256"])
    episode_sets = {
        tuple(row["episode"]
              for row in document["models"][name]["episodes"])
        for name in document["models"]
    }
    assert len(episode_sets) == 1  # paired episodes across models
    for name in document["models"]:
        summary = document["models"][name]["score_and_terminal_risk"]
        assert summary["episodes"] == 3
        assert "mean_score" in summary and "death_rate" in summary
    head = document["auxiliary_risk_head"]
    assert head["wired_into_policy"] is False
    assert 0.0 <= head["held_out_test_metrics"]["auc"] <= 1.0
    check_no_safety_claim(document)
