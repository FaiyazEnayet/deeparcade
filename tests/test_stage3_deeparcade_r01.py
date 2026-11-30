"""Stage 3 deeparcade R-01: observation sufficiency / tail-age encoding.

The plain occupancy encoding marks every body cell the same way, so
two game states can look identical to the network while their snakes
are ordered differently. The order decides the tail-vacancy schedule:
the tail cell vacates on the next non-eating move and a middle segment
does not, so the same move can be safe in one state and fatal in the
other. These tests pin the counterexample, the new encodings that
carry the order, their exact rotation invariants, and the encoder
registry that keeps checkpoints paired with the right encoder.
"""

import copy
import json
import os
from collections import deque

import numpy as np
import pytest
import torch

from narcade.models import (
    CNN_ENCODER_VARIANTS,
    CNNCheckpointError,
    CNNConfig,
    CNNDQN,
    cnn_encoder_for,
    cnn_logits_numpy,
    encode_cnn_dqn,
    encode_cnn_dqn_age,
    encode_cnn_dqn_crop,
    encode_cnn_dqn_tail,
    export_cnn_weights,
    load_cnn_checkpoint,
)
from narcade.snake import SnakeEnv, vacancy_schedule
from scripts.evaluate import CNNDQNPolicy
from scripts.train_cnn_dqn import train_cnn_dqn
from scripts.train_dqn import encode_dqn

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(HERE, "runs")


def _fixed_env(body, heading=0, food=(0, 0)):
    """An env with the given ordered body, heading and food.

    body is tail-first, as stored on SnakeEnv. The environment is
    built from a seed and then restated, so the construction holds
    exactly the requested state.
    """
    env = SnakeEnv(seed=1)
    env.body = deque(body)
    env.heading = heading
    env.food = food
    env.steps = 0
    env.done = False
    env.score = 0
    return env


def _counterexample_pair():
    """Two valid states with identical old encodings, different bodies.

    Both snakes occupy the same 2x2 block with the same head (6, 5),
    the same heading (up) and the same food (0, 0), so the flat and
    spatial occupancy encodings agree exactly. The bodies run through
    the block in opposite orders, so the tail sits at (5, 5) in one
    state and at (6, 6) in the other. Moving straight (up, into
    (5, 5)) is legal in the first state, where (5, 5) is the vacating
    tail, and fatal in the second, where (5, 5) is a middle segment.
    """
    body_a = [(5, 5), (5, 6), (6, 6), (6, 5)]
    body_b = [(6, 6), (5, 6), (5, 5), (6, 5)]
    return _fixed_env(body_a), _fixed_env(body_b)


def _rotate_cell_cw(cell):
    r, c = cell
    return (c, 11 - r)


def _rotate_env_cw(env):
    """The env rotated 90 degrees clockwise about the board centre."""
    body = [_rotate_cell_cw(cell) for cell in env.body]
    food = None if env.food is None else _rotate_cell_cw(env.food)
    return _fixed_env(body, heading=(env.heading + 1) % 4, food=food)


def _rotate_planes_cw(spatial):
    """Rotate each plane 90 degrees clockwise, by explicit index math."""
    out = np.zeros_like(spatial)
    for r in range(12):
        for c in range(12):
            r2, c2 = _rotate_cell_cw((r, c))
            out[:, r2, c2] = spatial[:, r, c]
    return out


def test_stage3_deeparcade_r01_counterexample_bodies_are_valid():
    env_a, env_b = _counterexample_pair()
    for env in (env_a, env_b):
        body = list(env.body)
        assert len(body) == len(set(body))  # no repeated cell
        for (r1, c1), (r2, c2) in zip(body, body[1:]):
            assert abs(r1 - r2) + abs(c1 - c2) == 1  # contiguous path
    assert set(env_a.body) == set(env_b.body)  # same occupied set
    assert env_a.body[-1] == env_b.body[-1]  # same head
    assert env_a.body[0] != env_b.body[0]  # different tail
    assert env_a.heading == env_b.heading
    assert env_a.food == env_b.food


def test_stage3_deeparcade_r01_counterexample_old_encodings_identical():
    env_a, env_b = _counterexample_pair()
    assert np.array_equal(encode_dqn(env_a), encode_dqn(env_b))
    spatial_a, heading_a = encode_cnn_dqn(env_a)
    spatial_b, heading_b = encode_cnn_dqn(env_b)
    assert np.array_equal(spatial_a, spatial_b)
    assert np.array_equal(heading_a, heading_b)


def test_stage3_deeparcade_r01_counterexample_successors_differ():
    env_a, env_b = _counterexample_pair()
    # Straight up, into (5, 5): legal in A (tail vacates), fatal in B.
    a_up = copy.deepcopy(env_a)
    _, _, done_a, info_a = a_up.step(0)
    assert done_a is False
    b_up = copy.deepcopy(env_b)
    _, _, done_b, info_b = b_up.step(0)
    assert done_b is True
    assert info_b["reason"] == "death"
    # Heading right, straight into (6, 6): the asymmetry reverses.
    env_a_r = _fixed_env(list(env_a.body), heading=1, food=(0, 0))
    env_b_r = _fixed_env(list(env_b.body), heading=1, food=(0, 0))
    assert np.array_equal(encode_dqn(env_a_r), encode_dqn(env_b_r))
    _, _, done_a_r, _ = env_a_r.step(0)
    assert done_a_r is True  # (6, 6) is a middle segment in A
    _, _, done_b_r, _ = env_b_r.step(0)
    assert done_b_r is False  # (6, 6) is the vacating tail in B


def test_stage3_deeparcade_r01_new_encodings_separate_the_pair():
    env_a, env_b = _counterexample_pair()
    tail_a, _ = encode_cnn_dqn_tail(env_a)
    tail_b, _ = encode_cnn_dqn_tail(env_b)
    assert not np.array_equal(tail_a, tail_b)
    assert tail_a[3, 5, 5] == 1.0  # tail of A
    assert tail_b[3, 6, 6] == 1.0  # tail of B
    age_a, _ = encode_cnn_dqn_age(env_a)
    age_b, _ = encode_cnn_dqn_age(env_b)
    assert not np.array_equal(age_a, age_b)
    # The first three planes of both new encodings are the base planes.
    base_a, _ = encode_cnn_dqn(env_a)
    assert np.array_equal(tail_a[:3], base_a)
    assert np.array_equal(age_a[:3], base_a)
    assert np.array_equal(age_a[3], tail_a[3])  # age carries the tail plane


def test_stage3_deeparcade_r01_vacancy_schedule_values():
    body = [(5, 5), (5, 6), (6, 6), (6, 5)]
    schedule = vacancy_schedule(body)
    assert schedule == {
        (5, 5): 0.25,  # tail vacates first
        (5, 6): 0.5,
        (6, 6): 0.75,
        (6, 5): 1.0,  # head vacates last
    }
    assert vacancy_schedule([]) == {}
    env = SnakeEnv(seed=1)
    age, _ = encode_cnn_dqn_age(env)
    n = len(env.body)
    for i, cell in enumerate(env.body):
        assert age[4, cell[0], cell[1]] == pytest.approx((i + 1) / n)
    assert age[4].sum() == pytest.approx(sum((i + 1) / n for i in range(n)))
    assert age[3].sum() == 1.0  # exactly one tail cell
    assert age[3, env.body[0][0], env.body[0][1]] == 1.0


def test_stage3_deeparcade_r01_rotation_equivariance():
    env = _fixed_env(
        [(3, 4), (3, 5), (4, 5), (4, 6), (5, 6), (5, 7)],
        heading=1, food=(9, 2),
    )
    for encode in (encode_cnn_dqn, encode_cnn_dqn_tail, encode_cnn_dqn_age):
        spatial, heading = encode(env)
        rotated, heading_rot = encode(_rotate_env_cw(env))
        assert np.array_equal(rotated, _rotate_planes_cw(spatial))
        assert np.array_equal(heading_rot, np.roll(heading, 1))
    # Four quarter turns return the original encoding exactly.
    env4 = env
    for _ in range(4):
        env4 = _rotate_env_cw(env4)
    for encode in (encode_cnn_dqn, encode_cnn_dqn_tail, encode_cnn_dqn_age):
        spatial, heading = encode(env)
        spatial4, heading4 = encode(env4)
        assert np.array_equal(spatial4, spatial)
        assert np.array_equal(heading4, heading)


def test_stage3_deeparcade_r01_flat_spatial_parity():
    env = SnakeEnv(seed=5)
    flat = encode_dqn(env)
    spatial, heading = encode_cnn_dqn(env)
    assert np.array_equal(spatial[0].reshape(-1), flat[0:144])
    assert np.array_equal(spatial[1].reshape(-1), flat[144:288])
    assert np.array_equal(spatial[2].reshape(-1), flat[288:432])
    assert np.array_equal(heading, flat[432:436])
    assert flat.sum() == len(env.body) + 2


def test_stage3_deeparcade_r01_crop_invariants():
    env = _fixed_env([(0, 0), (0, 1)], heading=1, food=(1, 1))
    cropped, heading = encode_cnn_dqn_crop(env)
    assert cropped.shape == (3, 12, 12)
    assert cropped[0, 6, 6] == 1.0  # head always at the centre
    assert cropped[1, 6, 5] == 1.0  # body cell follows the head
    assert cropped[2, 7, 6] == 1.0  # food follows the same shift
    assert np.array_equal(heading, np.array([0, 1, 0, 0], dtype=np.float32))
    # Food outside the shifted frame is dropped, never wrapped.
    far = _fixed_env([(0, 0), (0, 1)], heading=1, food=(11, 11))
    cropped_far, _ = encode_cnn_dqn_crop(far)
    assert cropped_far[2].sum() == 0.0
    assert cropped_far[:2].sum() == cropped[:2].sum()
    # The crop keeps the same cell counts as the base encoding.
    base, _ = encode_cnn_dqn(env)
    assert cropped.sum() == base.sum()


def test_stage3_deeparcade_r01_registry_channels_and_config():
    assert sorted(CNN_ENCODER_VARIANTS) == ["age", "base", "crop", "tail"]
    env = SnakeEnv(seed=1)
    for variant, entry in CNN_ENCODER_VARIANTS.items():
        encode, channels = cnn_encoder_for(variant)
        assert channels == entry["input_channels"]
        spatial, _ = encode(env)
        assert spatial.shape[0] == channels
        net = CNNDQN(CNNConfig(encoder=variant))
        assert net.convs[0].in_channels == channels
        assert net.describe()["encoder"] == variant
        assert net.describe()["input_channels"] == channels
    with pytest.raises(ValueError):
        CNNConfig(encoder="coordinate")
    with pytest.raises(CNNCheckpointError):
        cnn_encoder_for("coordinate")


def test_stage3_deeparcade_r01_checkpoint_round_trip_per_variant():
    torch.manual_seed(0)
    env = SnakeEnv(seed=3)
    for variant in ("base", "tail", "age", "crop"):
        config = CNNConfig(encoder=variant)
        net = CNNDQN(config)
        doc = export_cnn_weights(net, config=config)
        assert doc["encoder"]["variant"] == variant
        assert doc["config"]["encoder"] == variant
        loaded, info = load_cnn_checkpoint(doc)
        assert info["encoder"]["variant"] == variant
        assert info["config"].encoder == variant
        # The NumPy mirror agrees with the torch forward for the variant.
        encode, _ = cnn_encoder_for(variant)
        spatial, heading = encode(env)
        with torch.no_grad():
            torch_logits = net(
                torch.from_numpy(spatial).unsqueeze(0),
                torch.from_numpy(heading).unsqueeze(0),
            ).numpy()
        mirror = cnn_logits_numpy(
            doc, spatial[np.newaxis, :, :, :], heading[np.newaxis, :]
        )
        assert mirror.shape == (1, 3)
        assert np.max(np.abs(torch_logits - mirror)) < 1e-5
        # The evaluation policy encodes with the checkpoint's variant.
        policy = CNNDQNPolicy(doc)
        assert policy.act(env) in (0, 1, 2)
        assert policy.q_values(env) == pytest.approx(
            torch_logits[0].tolist(), abs=1e-5
        )


def test_stage3_deeparcade_r01_checkpoint_legacy_and_mismatch():
    torch.manual_seed(0)
    config = CNNConfig(encoder="base")
    doc = export_cnn_weights(CNNDQN(config), config=config)
    legacy = copy.deepcopy(doc)
    del legacy["encoder"]["variant"]
    del legacy["config"]["encoder"]
    _, info = load_cnn_checkpoint(legacy)
    assert info["encoder"]["variant"] == "base"
    mismatched = copy.deepcopy(doc)
    mismatched["config"]["encoder"] = "age"
    with pytest.raises(CNNCheckpointError):
        load_cnn_checkpoint(mismatched)
    wrong_channels = copy.deepcopy(doc)
    wrong_channels["encoder"]["input_channels"] = 5
    with pytest.raises(CNNCheckpointError):
        load_cnn_checkpoint(wrong_channels)


def test_stage3_deeparcade_r01_trainer_snapshots_and_encoder_meta():
    for variant in ("base", "age"):
        snapshots = {}
        # Past the 2000-step warmup, so the snapshot differs from the
        # final net: updates start at step 2000 and run every 8 steps.
        net, _, _, meta = train_cnn_dqn(
            steps=3000, seed=123, config=CNNConfig(encoder=variant),
            verbose=False, snapshot_at=(2500,), snapshots=snapshots,
        )
        assert meta["encoder"] == variant
        assert meta["config"]["encoder"] == variant
        assert list(snapshots) == [2500]
        assert set(snapshots[2500]) == set(net.state_dict())
        assert any(
            not torch.equal(snapshots[2500][k], v)
            for k, v in net.state_dict().items()
        )


def test_stage3_deeparcade_r01_study_document_validates():
    from scripts.r01_tail_age_study import validate_r01_study_document

    with open(os.path.join(RUNS, "r01_tail_age_study.json")) as f:
        doc = json.load(f)
    assert validate_r01_study_document(doc) is doc
