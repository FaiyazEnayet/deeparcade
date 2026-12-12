"""Stage 3 deeparcade R-05: exploration and curriculum, test unchanged.

The DQN trains from one fixed opening (length 3, center row, heading
right, food uniform on the free cells) with one linear epsilon decay.
R-05 asks whether better exploration and a training curriculum help
without quietly changing what is tested:

- epsilon schedules (linear baseline, exponential, cosine, constant)
  as a training configuration, with known-answer values;
- random-start board states (random valid body, heading and food) and
  stage-specific curricula on snake length and obstacle density, as
  training interventions only, drawn from the training namespace;
- the canonical final test stays the 12x12 board with the same episode
  keys for every arm. Small and large boards and maze walls are an
  explicitly labeled out-of-distribution panel, never a replacement
  leaderboard, and no human play is measured or compared.

Selection reads validation only; the training trace (in-sample) never
selects a model.
"""

import copy
import json
import math
import os

import pytest

from narcade.curriculum import (
    CURRICULA,
    curriculum_stages,
    epsilon_at,
    stage_at,
)
from narcade.experiment_seeds import (
    check_split_allocation,
    derive_key,
    episode_keys,
)
from narcade.snake import SnakeEnv
from scripts.train_dqn import train_dqn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------- epsilon schedules

def test_stage3_deeparcade_05_epsilon_linear_matches_legacy_formula():
    # The default schedule reproduces the original trainer exactly:
    # max(0.05, 1.0 - 0.95 * step / 120000).
    for step in (0, 1, 30000, 60000, 119999, 120000, 200000):
        expected = max(0.05, 1.0 - 0.95 * step / 120000)
        assert epsilon_at(step) == pytest.approx(expected)
        assert epsilon_at(step, schedule="linear") == pytest.approx(expected)


def test_stage3_deeparcade_05_epsilon_schedule_known_answers():
    # Exponential: multiplicative decay from start to end over the
    # decay horizon, so the midpoint is the geometric mean.
    assert epsilon_at(0, schedule="exponential") == pytest.approx(1.0)
    assert epsilon_at(60000, schedule="exponential") == pytest.approx(
        math.sqrt(0.05))
    assert epsilon_at(120000, schedule="exponential") == pytest.approx(0.05)
    assert epsilon_at(999999, schedule="exponential") == pytest.approx(0.05)
    # Cosine: midpoint equals the linear midpoint, ends pinned.
    assert epsilon_at(0, schedule="cosine") == pytest.approx(1.0)
    assert epsilon_at(60000, schedule="cosine") == pytest.approx(0.525)
    assert epsilon_at(120000, schedule="cosine") == pytest.approx(0.05)
    # Constant: no decay at all.
    assert epsilon_at(0, schedule="constant") == pytest.approx(1.0)
    assert epsilon_at(200000, schedule="constant") == pytest.approx(1.0)
    # Every schedule is monotone non-increasing and bounded.
    for schedule in ("linear", "exponential", "cosine", "constant"):
        values = [epsilon_at(s, schedule=schedule)
                  for s in range(0, 240001, 10000)]
        assert all(a >= b for a, b in zip(values, values[1:]))
        assert all(0.05 <= v <= 1.0 for v in values)


def test_stage3_deeparcade_05_epsilon_schedule_validation():
    with pytest.raises(ValueError):
        epsilon_at(0, schedule="quadratic")
    with pytest.raises(ValueError):
        epsilon_at(-1)
    with pytest.raises(ValueError):
        epsilon_at(0, start=0.5, end=0.9)
    with pytest.raises(ValueError):
        epsilon_at(0, decay_steps=0)


# ------------------------------------------------- configurable reset (env)

def test_stage3_deeparcade_05_default_reset_unchanged():
    # The canonical opening is bit-for-bit the old one: same body,
    # heading, and first food draw for the same seed.
    env = SnakeEnv(seed=42)
    assert list(env.body) == [(6, 4), (6, 5), (6, 6)]
    assert env.heading == 1
    assert env.obstacles == frozenset()
    assert env.score == 0
    env2 = SnakeEnv(seed=42)
    assert env2.food == env.food
    # An explicit reset with default options reproduces the opening.
    env.reset(seed=42)
    assert list(env.body) == [(6, 4), (6, 5), (6, 6)]
    assert env.food == env2.food


def test_stage3_deeparcade_05_random_start_valid_and_reproducible():
    seen_heads = set()
    for i in range(60):
        key = derive_key("train", 7000000 + i, "env")
        env = SnakeEnv(seed=key, initial_length=10, random_start=True)
        body = list(env.body)
        assert len(body) == 10
        assert len(set(body)) == 10
        # Contiguous body, heading consistent with neck -> head.
        for (r1, c1), (r2, c2) in zip(body, body[1:]):
            assert abs(r1 - r2) + abs(c1 - c2) == 1
        from narcade.snake import DIRS
        hr, hc = body[-1]
        nr, nc = body[-2]
        assert DIRS[env.heading] == (hr - nr, hc - nc)
        # The cell ahead is on the board and free: no forced death.
        ar, ac = hr + DIRS[env.heading][0], hc + DIRS[env.heading][1]
        assert 0 <= ar < 12 and 0 <= ac < 12
        assert (ar, ac) not in set(body)
        assert env.food is not None and env.food not in set(body)
        assert env.score == 0  # starting length is not score
        seen_heads.add(body[-1])
        # Same key, same opening.
        again = SnakeEnv(seed=key, initial_length=10, random_start=True)
        assert list(again.body) == body
        assert again.heading == env.heading
        assert again.food == env.food
    # Random starts actually vary (not one fixed opening in disguise).
    assert len(seen_heads) > 20


def test_stage3_deeparcade_05_obstacle_density_blocks_and_excludes_food():
    env = SnakeEnv(seed=derive_key("train", 1, "env"),
                   initial_length=6, random_start=True,
                   obstacle_density=0.04)
    # round(0.04 * 144) = 6 obstacle cells.
    assert len(env.obstacles) == 6
    assert not (env.obstacles & set(env.body))
    assert env.food not in env.obstacles
    for (r, c) in env.obstacles:
        assert env._cell_blocked(r, c)
    # Danger bits in the tabular encoding read obstacles like walls.
    env2 = SnakeEnv(seed=3)
    hr, hc = env2.body[-1]
    env2.obstacles = frozenset({(hr, hc + 1)})  # directly ahead
    state = env2.encode_state()
    assert state // 16 == 1  # danger-straight bit set, left/right clear


def test_stage3_deeparcade_05_reset_validation():
    with pytest.raises(ValueError):
        SnakeEnv(seed=1, initial_length=2)
    with pytest.raises(ValueError):
        SnakeEnv(seed=1, initial_length=144)
    with pytest.raises(ValueError):
        SnakeEnv(seed=1, obstacle_density=-0.1)
    with pytest.raises(ValueError):
        SnakeEnv(seed=1, obstacle_density=0.9)
    env = SnakeEnv(seed=1)
    with pytest.raises(ValueError):
        env.reset(initial_length=0)


def test_stage3_deeparcade_05_deterministic_long_start():
    env = SnakeEnv(seed=5, initial_length=10)
    body = list(env.body)
    assert len(body) == 10
    assert body[-1] == (6, 6)  # head stays at the canonical center
    assert env.heading == 1
    for (r1, c1), (r2, c2) in zip(body, body[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) == 1
    assert env.food not in set(body)


# ------------------------------------------------------------- curriculum

def test_stage3_deeparcade_05_curriculum_stages_cover_and_return_home():
    for name in CURRICULA:
        stages = curriculum_stages(name)
        assert stages[-1].until_fraction == 1.0
        fractions = [s.until_fraction for s in stages]
        assert fractions == sorted(fractions)
        # Every curriculum ends on the canonical opening, so the final
        # training distribution matches the canonical test board.
        last = stages[-1]
        assert last.initial_length == 3
        assert last.random_start is False
        assert last.obstacle_density == 0.0
    # The length curriculum actually varies length; the obstacle one
    # actually varies density; random_start actually randomizes.
    assert max(s.initial_length
               for s in curriculum_stages("length")) > 3
    assert max(s.obstacle_density
               for s in curriculum_stages("length_obstacles")) > 0
    assert all(s.random_start
               for s in curriculum_stages("random_start")[:-1])
    # stage_at picks by training progress fraction.
    idx, stage = stage_at("length", step=0, total_steps=1000)
    assert idx == 0 and stage.initial_length == 3
    idx, stage = stage_at("length", step=999, total_steps=1000)
    assert stage.initial_length == 3 and not stage.random_start
    with pytest.raises(ValueError):
        curriculum_stages("maze_first")


def test_stage3_deeparcade_05_trainer_trace_logs_curriculum():
    _, _, _, meta = train_dqn(
        steps=3000, seed=7, verbose=False,
        curriculum="length_obstacles", training_namespace="train",
        trace_curriculum=True, eps_decay_steps=2000)
    trace = meta["curriculum_trace"]
    assert trace, "trace must log every training episode"
    assert len(trace) == meta["episodes"]
    # Training episodes come from the training namespace only.
    assert all(row["namespace"] == "train" for row in trace)
    # Episode keys match the split registry derivation for this seed.
    for row in trace[:5]:
        index = 7 * 1000000 + row["episode"]
        assert row["env_key"] == derive_key("train", index, "env")
    # Stage counts in the summary recompute from the trace.
    counts = {}
    for row in trace:
        counts[row["stage"]] = counts.get(row["stage"], 0) + 1
    assert counts == meta["curriculum_stage_episodes"]
    # Epsilon at each episode start follows the configured schedule.
    for row in trace:
        assert row["epsilon"] == pytest.approx(
            epsilon_at(row["start_step"], schedule="linear",
                       decay_steps=2000))
    assert meta["curriculum"] == "length_obstacles"
    assert meta["training_namespace"] == "train"


def test_stage3_deeparcade_05_trainer_defaults_unchanged():
    # Default training keeps the legacy episode seeds and no trace is
    # recorded unless requested.
    _, _, _, meta = train_dqn(steps=1500, seed=123, verbose=False)
    assert meta["curriculum"] == "none"
    assert meta["epsilon_schedule"] == "linear"
    assert meta["training_namespace"] == "legacy"
    assert "curriculum_trace" not in meta
    with pytest.raises(ValueError):
        train_dqn(steps=100, seed=1, verbose=False, curriculum="nope")
    with pytest.raises(ValueError):
        train_dqn(steps=100, seed=1, verbose=False,
                  epsilon_schedule="nope")
    with pytest.raises(ValueError):
        train_dqn(steps=100, seed=1, verbose=False,
                  training_namespace="test")


# --------------------------------------------------------- split registry

def test_stage3_deeparcade_05_split_allocation_registry():
    # R-05 allocations are fresh: validation 400-499, test 900-999.
    check_split_allocation("validation", 400, 100, study="R-05")
    check_split_allocation("test", 900, 100, study="R-05")
    # Overlapping an earlier study's range is refused.
    with pytest.raises(ValueError):
        check_split_allocation("test", 850, 100, study="R-05")
    with pytest.raises(ValueError):
        check_split_allocation("validation", 250, 100, study="R-05")
    # The canonical final-test keys are the test namespace, 12x12.
    keys = episode_keys("test", 900, 100)
    assert [k.label for k in keys[:2]] == ["test:900", "test:901"]


# ------------------------------------------------------------ study document

def _load_study():
    path = os.path.join(ROOT, "runs", "r05_curriculum_study.json")
    with open(path) as f:
        return json.load(f)


def test_stage3_deeparcade_05_study_document_validates():
    from scripts.r05_curriculum_study import validate_study_document
    doc = _load_study()
    validate_study_document(doc)
    # Same canonical final-test keys for every arm and seed.
    key_sets = set()
    for arm in doc["arms"].values():
        for run in arm["runs"].values():
            key_sets.add(tuple(r["episode_key"]
                               for r in run["test_rows"]))
    assert len(key_sets) == 1
    only = next(iter(key_sets))
    assert only[0] == "test:900" and only[-1] == "test:999"
    assert doc["canonical_board"] == {"width": 12, "height": 12}
    # Selection came from validation, never from the training trace.
    assert doc["selection"]["source"] == "validation"
    assert doc["selection"]["in_sample_selection"] is False
    # No human comparison is claimed anywhere.
    assert doc["human_comparison"] is None
    # Out-of-distribution panels are labeled and carry no learned-tier
    # score claim for modes the tier was not trained or validated on.
    for panel in doc["ood_panels"]:
        assert panel["label"] == "out_of_distribution"
        assert panel["learned_tier"]["status"] == "not_evaluable"
        assert "mean_score" not in panel["learned_tier"]


def test_stage3_deeparcade_05_study_validator_rejects_tampering():
    from scripts.r05_curriculum_study import validate_study_document
    doc = _load_study()
    tampered = copy.deepcopy(doc)
    arm = next(iter(tampered["arms"].values()))
    run = next(iter(arm["runs"].values()))
    run["test_rows"][0]["score"] += 5
    with pytest.raises(ValueError):
        validate_study_document(tampered)
    tampered = copy.deepcopy(doc)
    tampered["selection"]["arm"] = "baseline" \
        if doc["selection"]["arm"] != "baseline" else "random_start"
    with pytest.raises(ValueError):
        validate_study_document(tampered)
