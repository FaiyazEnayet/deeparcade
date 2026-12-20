"""MCTS simulator dynamics: transition equivalence against the engine.

P1-04. Every legal transition the simulator can take is enumerated here
and checked against SnakeEnv.step on the same state: ordinary moves,
turns, moving into the vacating tail, eating straight and on a turn,
collisions with walls and the body, eating into the tail cell, the
full-board win, and the step-limit timeout. Food draws are checked
against an independent seeded RNG, and search determinism is checked
with fixed player seeds.

One representation differs from the engine and is pinned explicitly
rather than hidden: on a win the engine reports food None, while the
simulator reports the historical sentinel (-1, -1) with outcome
"win", so the search draw pattern stays exactly as recorded. See
src/narcade/mcts.py.
"""

import json
import random
from collections import deque

import pytest

from narcade.mcts import _NO_FOOD, ACTIONS, MCTSPlayer
from narcade.snake import DIRS, LEFT, RIGHT, STRAIGHT, SnakeEnv


def _sim(body, food, heading, action, w, h, seed=0, walls=frozenset(),
         steps=0, max_steps=None):
    """One simulator step with a controlled RNG draw."""
    player = MCTSPlayer(seed=seed)
    return player._step_state(list(body), food, heading, walls, w, h,
                              action, random.Random(seed),
                              steps=steps, max_steps=max_steps)


def _eng(w, h, body, food, heading, action, seed=0, steps=0, max_steps=None):
    """One engine step from a constructed state, same RNG alignment."""
    env = SnakeEnv(width=w, height=h, seed=seed,
                   max_steps=max_steps if max_steps is not None else 20 * w * h)
    env.body = deque(body)
    env.food = food
    env.heading = heading
    env.steps = steps
    env.score = 0
    env.done = False
    env.rng = random.Random(seed)
    _, _, done, info = env.step(action)
    return list(env.body), env.food, env.heading, done, info.get("reason"), env.score


def _assert_equivalent(w, h, body, food, heading, action, seed=0,
                       walls=frozenset(), steps=0, max_steps=None):
    """Simulator and engine must agree on one transition.

    Walls are a simulator-only extension (the engine has no maze
    mode), so equivalence is asserted with empty walls only.
    """
    assert not walls
    s_body, s_food, s_head, s_ate, s_dead, s_out = _sim(
        body, food, heading, action, w, h, seed=seed,
        steps=steps, max_steps=max_steps)
    e_body, e_food, e_head, e_done, e_reason, e_score = _eng(
        w, h, body, food, heading, action, seed=seed,
        steps=steps, max_steps=max_steps)
    assert s_body == e_body
    assert s_head == e_head
    assert s_ate == (e_score == 1)
    assert s_dead == (e_done and e_reason == "death")
    if s_out == "win":
        assert e_reason == "win" and e_food is None
        assert s_food == _NO_FOOD
    else:
        assert s_food == e_food
    if s_out is None:
        assert not e_done
    elif s_out == "death":
        assert e_reason == "death"
    elif s_out == "timeout":
        assert e_reason == "timeout"
    return s_out


# ----------------------------------------------------------------
# Enumerated transitions: (board, body, food, heading, action, outcome)
# Bodies are tail-first, heads last.
# ----------------------------------------------------------------

CASES = [
    # Ordinary straight move: body shifts, tail vacates.
    dict(w=6, h=6, body=[(2, 1), (2, 2), (2, 3)], food=(0, 0), heading=1,
         action=STRAIGHT, outcome=None),
    # Left and right turns from the same state.
    dict(w=6, h=6, body=[(2, 1), (2, 2), (2, 3)], food=(0, 0), heading=1,
         action=LEFT, outcome=None),
    dict(w=6, h=6, body=[(2, 1), (2, 2), (2, 3)], food=(0, 0), heading=1,
         action=RIGHT, outcome=None),
    # Moving into the vacating tail is legal.
    dict(w=6, h=6, body=[(2, 2), (2, 3), (3, 3), (3, 2)], food=(0, 0),
         heading=0, action=STRAIGHT, outcome=None),
    # Moving into a non-tail body cell is lethal.
    dict(w=6, h=6, body=[(2, 1), (2, 2), (2, 3), (3, 3)], food=(0, 0),
         heading=0, action=STRAIGHT, outcome="death"),
    # Wall collision is lethal.
    dict(w=6, h=6, body=[(2, 1), (1, 1), (0, 1)], food=(5, 5), heading=0,
         action=STRAIGHT, outcome="death"),
    # Eating straight grows the body by one.
    dict(w=6, h=6, body=[(2, 1), (2, 2), (2, 3)], food=(2, 4), heading=1,
         action=STRAIGHT, outcome=None),
    # Eating on a turn grows the body by one.
    dict(w=6, h=6, body=[(2, 1), (2, 2), (2, 3)], food=(1, 3), heading=1,
         action=LEFT, outcome=None),
    # Eating into the tail cell is lethal: the tail does not vacate.
    dict(w=6, h=6, body=[(2, 2), (2, 3), (3, 3), (3, 2)], food=(2, 2),
         heading=0, action=STRAIGHT, outcome="death"),
    # Full-board win: eating the last food fills the board.
    dict(w=3, h=2, body=[(1, 1), (1, 0), (0, 0), (0, 1), (0, 2)],
         food=(1, 2), heading=2, action=STRAIGHT, outcome="win"),
]


@pytest.mark.parametrize("case", CASES,
                         ids=[f"case{i}-{c['outcome'] or 'live'}"
                              for i, c in enumerate(CASES)])
def test_enumerated_transition_matches_engine(case):
    assert _assert_equivalent(
        case["w"], case["h"], case["body"], case["food"], case["heading"],
        case["action"]) == case["outcome"]


def test_win_reports_sentinel_and_full_body():
    body, food, heading, ate, dead, outcome = _sim(
        [(1, 1), (1, 0), (0, 0), (0, 1), (0, 2)], (1, 2), 2, STRAIGHT, 3, 2)
    assert outcome == "win"
    assert ate is True and dead is False
    assert food == _NO_FOOD
    assert len(body) == 6  # board completely filled


def test_eat_redraw_uses_controlled_rng_draw():
    # The redrawn food is exactly the seeded draw over the free cells.
    body, food, heading, ate, dead, outcome = _sim(
        [(2, 1), (2, 2), (2, 3)], (2, 4), 1, STRAIGHT, 6, 6, seed=42)
    assert ate is True and outcome is None
    occ = {(2, 1), (2, 2), (2, 3), (2, 4)}
    free = [(r, c) for r in range(6) for c in range(6) if (r, c) not in occ]
    assert food == random.Random(42).choice(free)


def test_step_state_food_draw_is_deterministic():
    args = ([(2, 1), (2, 2), (2, 3)], (2, 4), 1, STRAIGHT, 6, 6)
    first = _sim(*args, seed=7)[1]
    second = _sim(*args, seed=7)[1]
    assert first == second


def test_wall_collision_is_death_and_walls_get_no_food():
    walls = frozenset([(3, 3), (3, 4), (4, 3)])
    body, food, heading, ate, dead, outcome = _sim(
        [(2, 3), (2, 4), (2, 5)], (0, 0), 2, STRAIGHT, 8, 8,
        walls=walls)
    # Straight from (2, 5) heading down reaches (3, 5): free, so live.
    assert outcome is None and dead is False
    # Heading into a wall cell dies.
    body, food, heading, ate, dead, outcome = _sim(
        [(2, 2), (2, 3), (2, 4)], (0, 0), 2, STRAIGHT, 8, 8, walls=walls)
    assert outcome == "death" and dead is True
    # Food is never drawn onto a wall cell.
    for seed in range(50):
        _, food, _, ate, _, _ = _sim(
            [(2, 1), (2, 2), (2, 3)], (2, 4), 1, STRAIGHT, 8, 8,
            seed=seed, walls=walls)
        assert ate is True
        assert food not in walls


# ----------------------------------------------------------------
# Timeout
# ----------------------------------------------------------------

def test_timeout_on_step_reaching_limit():
    body, food, heading, ate, dead, outcome = _sim(
        [(2, 1), (2, 2), (2, 3)], (0, 0), 1, STRAIGHT, 6, 6,
        steps=9, max_steps=10)
    assert outcome == "timeout" and dead is False
    assert body == [(2, 2), (2, 3), (2, 4)]  # the step itself still moves
    assert _assert_equivalent(6, 6, [(2, 1), (2, 2), (2, 3)], (0, 0), 1,
                              STRAIGHT, steps=9, max_steps=10) == "timeout"


def test_timeout_step_still_pays_food():
    body, food, heading, ate, dead, outcome = _sim(
        [(2, 1), (2, 2), (2, 3)], (2, 4), 1, STRAIGHT, 6, 6,
        steps=9, max_steps=10, seed=3)
    assert outcome == "timeout" and ate is True
    assert len(body) == 4


def test_death_beats_timeout_and_win_beats_timeout():
    # Death on the limit step reports death, not timeout.
    _, _, _, _, dead, outcome = _sim(
        [(2, 1), (1, 1), (0, 1)], (5, 5), 0, STRAIGHT, 6, 6,
        steps=9, max_steps=10)
    assert outcome == "death" and dead is True
    # A win on the limit step reports win, not timeout.
    _, food, _, ate, dead, outcome = _sim(
        [(1, 1), (1, 0), (0, 0), (0, 1), (0, 2)], (1, 2), 2, STRAIGHT, 3, 2,
        steps=9, max_steps=10)
    assert outcome == "win" and ate is True and dead is False


def test_rollout_stops_at_timeout_and_counts_the_eat():
    # One step from the limit, first step eats: value is exactly the
    # discounted first eat, with no second step after the limit.
    player = MCTSPlayer(simulations=1, rollout_steps=100, seed=1)
    value = player._rollout([(2, 1), (2, 2), (2, 3)], (2, 4), 1,
                            frozenset(), 6, 6, random.Random(1),
                            steps=9, max_steps=10)
    assert value == pytest.approx(1.0)


def test_search_near_timeout_completes():
    env = SnakeEnv(width=6, height=6, seed=1, max_steps=10)
    env.reset()
    env.steps = 9
    m = MCTSPlayer(simulations=20, seed=1)
    assert m.act(env) in ACTIONS


# ----------------------------------------------------------------
# Post-win behavior: no rollout error
# ----------------------------------------------------------------

def test_search_on_finished_episode_raises_like_engine():
    env = SnakeEnv(width=3, height=2, seed=1)
    env.reset()
    env.body = deque([(1, 1), (1, 0), (0, 0), (0, 1), (0, 2), (1, 2)])
    env.heading = 3  # left; straight ahead is the tail cell, a safe move
    env.food = None
    env.done = True
    with pytest.raises(RuntimeError):
        MCTSPlayer(simulations=10, seed=1).search(env)


def test_rollout_from_won_state_returns_zero_without_error():
    # The exact state that used to raise TypeError: a full board with
    # a safe move into the vacating tail and food None.
    player = MCTSPlayer(seed=1)
    body = [(1, 1), (1, 0), (0, 0), (0, 1), (0, 2), (1, 2)]
    assert player._greedy_rollout_action(body, None, 3, frozenset(), 3, 2) is None
    assert player._rollout(body, None, 3, frozenset(), 3, 2,
                           random.Random(1)) == 0.0


def test_search_one_move_from_win_completes_and_eats():
    env = SnakeEnv(width=3, height=2, seed=1)
    env.reset()
    env.body = deque([(1, 1), (1, 0), (0, 0), (0, 1), (0, 2)])
    env.heading = 2  # down; straight ahead is the last food (1, 2)
    env.food = (1, 2)
    env.done = False
    m = MCTSPlayer(simulations=50, seed=1)
    assert m.act(env) == STRAIGHT
    _, _, done, info = env.step(STRAIGHT)
    assert done and info["reason"] == "win"


# ----------------------------------------------------------------
# Greedy rollout action: tail handling
# ----------------------------------------------------------------

def test_greedy_rollout_avoids_eating_into_tail():
    # Head (3, 2) faces the tail (2, 2) straight ahead. With the food
    # on the tail cell, straight would eat and die, so it is not safe.
    player = MCTSPlayer(seed=1)
    body = [(2, 2), (2, 3), (3, 3), (3, 2)]
    assert player._greedy_rollout_action(body, (2, 2), 0, frozenset(), 6, 6)[0] == LEFT
    # With the food elsewhere, moving into the vacating tail is safe
    # and, tied on distance, wins as the first action tried.
    assert player._greedy_rollout_action(body, (0, 0), 0, frozenset(), 6, 6)[0] == STRAIGHT


# ----------------------------------------------------------------
# Differential: simulator vs engine on seeded random states
# ----------------------------------------------------------------

def _random_state(rng, w, h):
    start = (rng.randrange(h), rng.randrange(w))
    body = [start]
    seen = {start}
    for _ in range(rng.randrange(2, 9)):
        r, c = body[-1]
        nbrs = [(r + dr, c + dc) for dr, dc in DIRS
                if (r + dr, c + dc) not in seen
                and 0 <= r + dr < h and 0 <= c + dc < w]
        if not nbrs:
            break
        nxt = rng.choice(nbrs)
        body.append(nxt)
        seen.add(nxt)
    free = [(r, c) for r in range(h) for c in range(w) if (r, c) not in seen]
    if not free:
        return None  # walk filled the board; no food cell exists
    # Sometimes put the food on the tail cell to cover eating into it.
    if rng.random() < 0.15:
        food = body[0]
    else:
        food = rng.choice(free)
    return body, food, rng.randrange(4)


def test_differential_simulator_vs_engine():
    rng = random.Random(20261130)
    outcomes = set()
    for i in range(300):
        w = rng.choice([3, 4, 5, 6])
        h = rng.choice([3, 4, 5, 6])
        state = _random_state(rng, w, h)
        if state is None:
            continue
        body, food, heading = state
        action = rng.randrange(3)
        seed = rng.randrange(10 ** 6)
        if rng.random() < 0.3:
            max_steps = rng.choice([5, 10, 20])
            steps = rng.randrange(0, max_steps)
        else:
            max_steps, steps = None, 0
        outcomes.add(_assert_equivalent(
            w, h, body, food, heading, action, seed=seed,
            steps=steps, max_steps=max_steps))
    # The sweep must have exercised live steps, deaths, and timeouts.
    assert None in outcomes
    assert "death" in outcomes
    assert "timeout" in outcomes


# ----------------------------------------------------------------
# Determinism and the retained open-loop approximation
# ----------------------------------------------------------------

def test_search_deterministic_fixed_rng():
    def run():
        env = SnakeEnv(seed=1)
        env.body = deque([(4, 5), (4, 4), (3, 4)])
        env.heading = 0
        env.food = (2, 4)
        return MCTSPlayer(simulations=50, seed=7).act(env)

    assert run() == run()


def test_open_loop_approximation_is_marked_in_code():
    import narcade.mcts as mcts_mod

    assert "open-loop" in mcts_mod.__doc__.lower()
    assert "open-loop" in MCTSPlayer.search.__doc__.lower()


# ----------------------------------------------------------------
# Stage 3 R-07: search-quality / compute frontier
# ----------------------------------------------------------------

def _stage3_deeparcade_07_state():
    """Fixed constructed state for the R-07 determinism pins."""
    env = SnakeEnv(seed=1)
    env.body = deque([(4, 5), (4, 4), (3, 4)])
    env.heading = 0
    env.food = (2, 4)
    return env


def test_stage3_deeparcade_07_reference_action_is_deterministic():
    # Two fresh players with the same fixed seed and budget choose
    # the same action on the same state: the reference search
    # reproduces exactly.
    first = MCTSPlayer(simulations=50, seed=7).act(_stage3_deeparcade_07_state())
    second = MCTSPlayer(simulations=50, seed=7).act(_stage3_deeparcade_07_state())
    assert first == second
    # The greedy default is pinned: straight toward the food.
    assert first == STRAIGHT


def test_stage3_deeparcade_07_reference_episode_score_reproduces():
    # A full episode replays identically: same score and same
    # survival, so the reference-versus-reference comparison is exact.
    def run():
        env = SnakeEnv(width=6, height=6, seed=42, max_steps=150)
        env.reset()
        player = MCTSPlayer(simulations=40, seed=7)
        while not env.done:
            env.step(player.act(env))
        return env.score, env.steps

    assert run() == run()


def test_stage3_deeparcade_07_default_rollout_is_greedy_and_random_arm_is_valid():
    assert MCTSPlayer().rollout == "greedy"
    with pytest.raises(ValueError):
        MCTSPlayer(rollout="bogus")
    # The random rollout arm returns a legal action and is
    # deterministic under a fixed seed.
    env = _stage3_deeparcade_07_state()
    first = MCTSPlayer(simulations=50, seed=7, rollout="random").act(env)
    second = MCTSPlayer(simulations=50, seed=7, rollout="random").act(env)
    assert first == second
    assert first in ACTIONS


def test_stage3_deeparcade_07_greedy_rollout_unchanged_by_rollout_parameter():
    # The rollout parameter must not disturb the greedy path: an
    # explicit greedy player matches the default player exactly.
    default = MCTSPlayer(simulations=50, seed=7).act(
        _stage3_deeparcade_07_state())
    explicit = MCTSPlayer(simulations=50, seed=7, rollout="greedy").act(
        _stage3_deeparcade_07_state())
    assert default == explicit == STRAIGHT


def test_stage3_deeparcade_07_history_keyed_reuse_is_unsafe():
    # The same action history from the same state reaches different
    # states when the food draw differs, so a tree keyed only by
    # action history would conflate them. The full state (body,
    # food, heading) is what distinguishes the successors.
    player = MCTSPlayer(seed=0)
    body0, food0, _, ate0, _, _ = player._step_state(
        [(2, 1), (2, 2), (2, 3)], (2, 4), 1, frozenset(), 6, 6,
        STRAIGHT, random.Random(0))
    body1, food1, _, ate1, _, _ = player._step_state(
        [(2, 1), (2, 2), (2, 3)], (2, 4), 1, frozenset(), 6, 6,
        STRAIGHT, random.Random(1))
    assert ate0 is True and ate1 is True
    assert body0 == body1  # same action history, same body
    assert food0 != food1  # ... but different successor states
    assert (tuple(body0), food0, 1) != (tuple(body1), food1, 1)


def test_stage3_deeparcade_07_last_search_seconds_recorded():
    player = MCTSPlayer(simulations=10, seed=1)
    assert player.last_search_seconds is None
    player.act(_stage3_deeparcade_07_state())
    assert isinstance(player.last_search_seconds, float)
    assert player.last_search_seconds >= 0.0


def test_stage3_deeparcade_07_latency_budget_verdict():
    from scripts.bench_search import (
        PLAYABLE_LATENCY_BUDGET_S,
        budget_verdict,
        meets_latency_budget,
    )

    assert PLAYABLE_LATENCY_BUDGET_S == 0.10
    # 69 ms meets the 100 ms budget; 169 ms exceeds it.
    assert meets_latency_budget(0.069) is True
    assert meets_latency_budget(0.169) is False
    assert budget_verdict(0.069) == "meets"
    assert budget_verdict(0.169) == "exceeds"
    # The boundary meets: a p95 exactly at the budget is within it.
    assert meets_latency_budget(PLAYABLE_LATENCY_BUDGET_S) is True


def test_stage3_deeparcade_07_percentile_helper():
    from scripts.bench_search import percentile

    values = [float(i) for i in range(1, 21)]  # 1..20
    assert percentile(values, 0.5) == 11.0
    assert percentile(values, 0.95) == 20.0
    assert percentile(values, 0.0) == 1.0
    with pytest.raises(ValueError):
        percentile([], 0.5)


def test_stage3_deeparcade_07_fixed_rollout_horizon_shared_across_budgets():
    from scripts.bench_search import (
        FIXED_ROLLOUT_STEPS,
        build_document,
        run_episodes_for_budget,
        run_latency_probe,
        validate_document,
    )
    from narcade.experiment_seeds import episode_keys

    assert FIXED_ROLLOUT_STEPS == 100
    keys = episode_keys("validation", 300, 2)
    budgets = [40, 80]
    probe = run_latency_probe(budgets=budgets)
    rows = {b: run_episodes_for_budget(
        b, keys, board=6, max_steps=60) for b in budgets}
    doc = build_document(probe, rows, "greedy", FIXED_ROLLOUT_STEPS,
                         budgets, 2)
    assert doc["rollout_steps"] == FIXED_ROLLOUT_STEPS
    assert doc["budgets"] == budgets
    assert [c["simulations"] for c in doc["curve"]] == budgets
    assert validate_document(doc) is doc


def test_stage3_deeparcade_07_bench_document_rejects_tampering():
    from scripts.bench_search import (
        FIXED_ROLLOUT_STEPS,
        build_document,
        run_episodes_for_budget,
        run_latency_probe,
        validate_document,
    )
    from narcade.experiment_seeds import episode_keys

    keys = episode_keys("validation", 300, 2)
    budgets = [40, 80]
    probe = run_latency_probe(budgets=budgets)
    rows = {b: run_episodes_for_budget(
        b, keys, board=6, max_steps=60) for b in budgets}
    doc = build_document(probe, rows, "greedy", FIXED_ROLLOUT_STEPS,
                         budgets, 2)
    validate_document(doc)
    tampered = json.loads(json.dumps(doc))
    tampered["episodes"]["per_budget"]["40"]["summary"]["mean_score"] += 5.0
    with pytest.raises(ValueError):
        validate_document(tampered)
    tampered = json.loads(json.dumps(doc))
    tampered["latency_budget"]["seconds"] = 0.5
    with pytest.raises(ValueError):
        validate_document(tampered)


# ----------------------------------------------------------------
# Search-parameter honesty: core budgets and exploration weight
# ----------------------------------------------------------------

@pytest.mark.parametrize("simulations", [0, -1, True, 2.5])
def test_mcts_rejects_invalid_simulations(simulations):
    with pytest.raises(ValueError, match="simulations"):
        MCTSPlayer(simulations=simulations)


@pytest.mark.parametrize("rollout_steps", [0, -5, True, 1.5])
def test_mcts_rejects_invalid_rollout_steps(rollout_steps):
    with pytest.raises(ValueError, match="rollout_steps"):
        MCTSPlayer(rollout_steps=rollout_steps)


@pytest.mark.parametrize(
    "c", [-0.1, float("nan"), float("inf"), True])
def test_mcts_rejects_invalid_exploration_weight(c):
    with pytest.raises(ValueError, match=r"\bc\b"):
        MCTSPlayer(c=c)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_mcts_rejects_nonfinite_leaf_evaluator(value):
    player = MCTSPlayer(
        simulations=5, seed=7,
        leaf_evaluator=lambda *args: value)
    with pytest.raises(ValueError, match="leaf_evaluator"):
        player.search(_stage3_deeparcade_07_state())


@pytest.mark.parametrize("kwargs", [
    {"simulations": 1},
    {"rollout_steps": 1},
    {"c": 0.0},
])
def test_mcts_boundary_parameters_construct_and_act(kwargs):
    player = MCTSPlayer(seed=7, **kwargs)
    assert player.act(_stage3_deeparcade_07_state()) in ACTIONS


def test_mcts_reference_action_unchanged_by_parameter_validation():
    player = MCTSPlayer(simulations=50, seed=7)
    assert player.act(_stage3_deeparcade_07_state()) == STRAIGHT
