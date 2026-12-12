"""Stage 3 deeparcade R-02: geometric generalization / egocentric views.

Relative actions (straight, left, right) are unchanged by rotating the
whole board, and a mirror reflection swaps left and right while
straight stays straight. These tests pin that algebra exactly:
reversible transforms, inverse-action equivalence, stable food and
occupancy placement, trajectory consistency under every dihedral
transform, the egocentric heading-aligned encoding, and the
grouped-augmentation rule that keeps evaluation episodes out of the
training fold. The bounded study document is validated by
recomputing its stored summaries from its stored rows.
"""

import copy
import json
import os
from collections import deque

import numpy as np
import pytest

from narcade.snake import LEFT, RIGHT, STRAIGHT, SnakeEnv
from narcade.transforms import (
    GeometricState,
    assert_no_group_leakage,
    encode_absolute,
    encode_egocentric,
    expand_augmentation,
    global_summary,
    inverse_transform_state,
    reflect_action,
    rotate_action,
    state_from_env,
    state_to_env,
    transform_action,
    transform_state,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(HERE, "runs")

ALL_TRANSFORMS = [(k, reflect) for reflect in (False, True) for k in range(4)]


def _state(body=((3, 4), (3, 5), (4, 5), (4, 6), (5, 6), (5, 7)),
           heading=1, food=(9, 2)):
    return GeometricState(body=tuple(body), heading=heading, food=food,
                          width=12, height=12)


def test_stage3_deeparcade_02_rotation_action_labels_unchanged():
    for k in range(4):
        for action in (STRAIGHT, LEFT, RIGHT):
            assert rotate_action(action, k) == action
            assert transform_action(action, k, reflect=False) == action


def test_stage3_deeparcade_02_reflection_swaps_left_and_right():
    assert reflect_action(STRAIGHT) == STRAIGHT
    assert reflect_action(LEFT) == RIGHT
    assert reflect_action(RIGHT) == LEFT
    for k in range(4):
        assert transform_action(LEFT, k, reflect=True) == RIGHT
        assert transform_action(RIGHT, k, reflect=True) == LEFT
        assert transform_action(STRAIGHT, k, reflect=True) == STRAIGHT
    with pytest.raises(ValueError):
        reflect_action(3)


def test_stage3_deeparcade_02_transforms_are_reversible():
    state = _state()
    for k, reflect in ALL_TRANSFORMS:
        moved = transform_state(state, k, reflect=reflect)
        back = inverse_transform_state(moved, k, reflect=reflect)
        assert back == state
        # Inverse-action equivalence: transforming then inverse
        # transforming an action returns the original label.
        for action in (STRAIGHT, LEFT, RIGHT):
            assert transform_action(
                transform_action(action, k, reflect=reflect),
                k, reflect=reflect) == action if reflect else True
    # Four quarter turns and a double reflection are identities.
    turned = state
    for _ in range(4):
        turned = transform_state(turned, 1)
    assert turned == state
    assert transform_state(
        transform_state(state, 0, reflect=True), 0, reflect=True) == state


def test_stage3_deeparcade_02_food_and_occupancy_placement_stable():
    state = _state()
    for k, reflect in ALL_TRANSFORMS:
        moved = transform_state(state, k, reflect=reflect)
        assert len(moved.body) == len(state.body)
        assert len(set(moved.body)) == len(moved.body)
        # Body order (tail first, head last) is preserved, so the
        # vacancy schedule travels with the cells.
        assert moved.body[0] != moved.body[-1]
        for (r1, c1), (r2, c2) in zip(moved.body, moved.body[1:]):
            assert abs(r1 - r2) + abs(c1 - c2) == 1
        assert moved.food is not None
        assert moved.food not in set(moved.body)
        assert 0 <= moved.food[0] < 12 and 0 <= moved.food[1] < 12
        # Occupancy and food counts in the absolute encoding are
        # invariant: one head, body-minus-head, one food, one tail.
        spatial, heading = encode_absolute(moved)
        assert spatial.shape == (4, 12, 12)
        assert spatial[0].sum() == 1.0
        assert spatial[1].sum() == len(state.body) - 1
        assert spatial[2].sum() == 1.0
        assert spatial[3].sum() == 1.0
        assert spatial[0, moved.body[-1][0], moved.body[-1][1]] == 1.0
        assert spatial[2, moved.food[0], moved.food[1]] == 1.0
        assert spatial[3, moved.body[0][0], moved.body[0][1]] == 1.0
        assert heading.sum() == 1.0
        assert heading[moved.heading] == 1.0
    # A terminal win state (no food) stays foodless under transforms.
    won = _state(food=None)
    for k, reflect in ALL_TRANSFORMS:
        assert transform_state(won, k, reflect=reflect).food is None


def test_stage3_deeparcade_02_heading_transforms_with_the_board():
    # Heading right, rotated once clockwise, points down; mirrored
    # left-right it points left. The neck stays behind the head.
    state = _state()
    assert transform_state(state, 1).heading == 2
    assert transform_state(state, 2).heading == 3
    assert transform_state(state, 0, reflect=True).heading == 3
    for k, reflect in ALL_TRANSFORMS:
        moved = transform_state(state, k, reflect=reflect)
        hr, hc = moved.body[-1]
        nr, nc = moved.body[-2]
        dr, dc = [( -1, 0), (0, 1), (1, 0), (0, -1)][moved.heading]
        # The cell behind the head is the neck when the snake came
        # from its heading direction, as in this fixture.
        assert (hr - dr, hc - dc) == (nr, nc)


def test_stage3_deeparcade_02_known_trajectory_action_consistency():
    """Stepping a transformed state equals transforming the successor.

    Known trajectory: a fixed body and action sequence with no eating
    step (food respawn draws from the RNG and is not a geometric
    operation, so eating steps are excluded by construction and the
    food cell must travel unchanged). Death steps are included: the
    body stays put and only the heading turns.
    """
    actions = [STRAIGHT, LEFT, STRAIGHT, RIGHT, STRAIGHT, LEFT, LEFT]
    base = _state(body=((6, 3), (6, 4), (6, 5), (6, 6)), heading=1,
                  food=(0, 11))
    for k, reflect in ALL_TRANSFORMS:
        env = state_to_env(base, seed=5)
        moved_env = state_to_env(transform_state(base, k, reflect=reflect),
                                 seed=5)
        for action in actions:
            _, reward, done, _ = env.step(action)
            _, reward_m, done_m, _ = moved_env.step(
                transform_action(action, k, reflect=reflect))
            assert reward_m == reward
            assert done_m == done
            assert state_from_env(moved_env) == transform_state(
                state_from_env(env), k, reflect=reflect)
            if done:
                break
    # Death: heading up into the wall. Every transform dies the same
    # way with the body unmoved.
    doomed = _state(body=((2, 6), (1, 6), (0, 6)), heading=0, food=(11, 11))
    for k, reflect in ALL_TRANSFORMS:
        env = state_to_env(transform_state(doomed, k, reflect=reflect),
                           seed=5)
        before = state_from_env(env)
        _, reward, done, info = env.step(STRAIGHT)
        assert done is True and info["reason"] == "death"
        assert reward == SnakeEnv.DEATH_REWARD
        assert state_from_env(env).body == before.body


def test_stage3_deeparcade_02_egocentric_view_is_heading_aligned():
    """The same relative situation gives the same egocentric tensor.

    Rotating the board rotates the heading with it, so the
    heading-aligned local tensor and the global summary are exactly
    invariant under rotation. Under reflection the tensor mirrors and
    the signed summary components flip, which is the left/right swap
    the action labels undergo.
    """
    state = _state()
    local, summary = encode_egocentric(state)
    assert local.shape == (5, 9, 9)
    assert local[0, 4, 4] == 1.0  # head at the centre
    assert summary.shape == (10,)
    for k in range(4):
        local_k, summary_k = encode_egocentric(transform_state(state, k))
        assert np.array_equal(local_k, local)
        assert np.allclose(summary_k, summary)
    local_m, summary_m = encode_egocentric(
        transform_state(state, 0, reflect=True))
    assert np.array_equal(local_m, local[:, :, ::-1])
    # Signed lateral components flip; unsigned ones do not.
    assert summary_m[1] == pytest.approx(-summary[1])  # food right comp
    assert summary_m[5] == pytest.approx(-summary[5])  # tail right comp
    assert summary_m[0] == pytest.approx(summary[0])   # food forward comp
    assert summary_m[2] == pytest.approx(summary[2])   # food distance


def test_stage3_deeparcade_02_egocentric_global_summary_keeps_far_food():
    """Food outside the local window still reaches the summary.

    This is the lost-global-context guard the R-01 crop lacked: the
    local tensor drops far cells, so the summary must carry the food
    direction and distance, the tail direction, wall distances in the
    heading frame, and the body length.
    """
    far = _state(body=((6, 3), (6, 4), (6, 5), (6, 6)), heading=1,
                 food=(0, 11))
    local, summary = encode_egocentric(far)
    assert local[2].sum() == 0.0  # food is outside the 9x9 window
    # Heading right: food is 5 ahead and 6 to the left, normalized /11.
    assert summary[0] == pytest.approx(5 / 11)
    assert summary[1] == pytest.approx(-6 / 11)
    assert summary[2] == pytest.approx(11 / 22)
    assert summary[3] == pytest.approx(4 / 144)  # body length fraction
    # Wall distances ahead / left / right / behind, normalized /11:
    # head (6, 6) heading right.
    assert summary[6] == pytest.approx(5 / 11)
    assert summary[7] == pytest.approx(6 / 11)
    assert summary[8] == pytest.approx(5 / 11)
    assert summary[9] == pytest.approx(6 / 11)
    assert np.allclose(summary, global_summary(far))
    # Out-of-board cells are marked, never confused with empty cells:
    # head in the corner heading right, the rows above are wall.
    corner = _state(body=((0, 0), (0, 1)), heading=1, food=(5, 5))
    local_c, _ = encode_egocentric(corner)
    assert local_c[4].sum() > 0
    assert local_c[4, 4, 4] == 0.0  # the head cell is on the board


def test_stage3_deeparcade_02_augmentation_never_crosses_folds():
    """Augmentation expands inside a fold, grouped by source episode.

    Every expanded sample keeps its source group id, so a leakage
    check on group ids catches any evaluation episode (or a transform
    of one) that reached the training fold.
    """
    train = [(_state(), LEFT, "train:1"), (_state(food=(1, 1)), RIGHT,
                                            "train:2")]
    held_out = [(_state(food=(2, 2)), STRAIGHT, "test:1")]
    for mode, factor in (("none", 1), ("rotation", 4), ("reflection", 2),
                         ("dihedral", 8)):
        expanded = expand_augmentation(train, mode)
        assert len(expanded) == factor * len(train)
        assert {g for _, _, g in expanded} == {"train:1", "train:2"}
        assert_no_group_leakage(expanded, held_out)
    # Rotation keeps labels; reflection swaps them, per sample.
    rotated = expand_augmentation([(_state(), LEFT, "g")], "rotation")
    assert [a for _, a, _ in rotated] == [LEFT] * 4
    mirrored = expand_augmentation([(_state(), LEFT, "g")], "reflection")
    assert [a for _, a, _ in mirrored] == [LEFT, RIGHT]
    with pytest.raises(ValueError):
        expand_augmentation(train, "flip-everything")
    leaked = expand_augmentation(held_out, "rotation")
    with pytest.raises(ValueError):
        assert_no_group_leakage(leaked, held_out)


def test_stage3_deeparcade_02_env_round_trip():
    env = SnakeEnv(seed=11)
    env.body = deque([(6, 3), (6, 4), (6, 5)])
    env.heading = 1
    env.food = (2, 9)
    state = state_from_env(env)
    clone = state_to_env(state, seed=11)
    assert list(clone.body) == list(env.body)
    assert clone.heading == env.heading
    assert clone.food == env.food
    assert state_from_env(clone) == state
    # The absolute encoding agrees with the R-01 tail encoder planes.
    from narcade.models import encode_cnn_dqn_tail

    spatial, heading = encode_absolute(state)
    tail_spatial, tail_heading = encode_cnn_dqn_tail(env)
    assert np.array_equal(spatial, tail_spatial)
    assert np.array_equal(heading, tail_heading)


def test_stage3_deeparcade_02_study_document_validates():
    from scripts.r02_geometric_study import validate_r02_study_document

    with open(os.path.join(RUNS, "r02_geometric_study.json")) as f:
        doc = json.load(f)
    assert validate_r02_study_document(doc) is doc
    # The study reports every arm at every budget, with held-out
    # scores and a data-efficiency curve, and states its verdicts.
    assert doc["arms"] == ["absolute", "egocentric", "rotation",
                           "reflection"]
    for arm in doc["arms"]:
        curve = doc["data_efficiency"][arm]
        assert [row["budget"] for row in curve] == doc["budgets"]
        for row in curve:
            assert row["unique_transitions"] >= row["budget"]
        for row in curve:
            assert 0.0 <= row["validation_mean"] <= 144.0
    tampered = copy.deepcopy(doc)
    tampered["data_efficiency"]["absolute"][0]["validation_mean"] += 1.0
    with pytest.raises(ValueError):
        validate_r02_study_document(tampered)
