"""Stage 3 deeparcade R-04: prioritized replay and n-step returns.

The DQN trains on uniform 1-step replay. R-04 asks whether proportional
prioritized replay with importance-weight correction helps, and whether
n-step returns (n = 3, 5) help, each in isolation and then together.
These tests pin the math before any implementation exists:

- n-step returns against known answers, including terminal truncation:
  the return stops at a terminal transition and never bootstraps past it.
- the sampled-priority distribution: sampling frequencies match the
  intended proportional distribution.
- the importance-weight formula: complete, normalized so the largest
  weight is 1, and in (0, 1].
- no priority-based leakage: priorities depend only on a transition and
  its TD error, never on future information, and updating one priority
  leaves the others alone.
- the trainer runs every factorial arm (uniform/prioritized x 1/3/5
  steps) on matched environment steps, with more than one seed.
"""

import numpy as np
import pytest

from narcade.replay import (
    NStepAccumulator,
    PrioritizedReplayBuffer,
    n_step_return,
)
from scripts import train_dqn as train_dqn_module
from scripts.train_dqn import train_dqn


def test_stage3_deeparcade_04_nstep_known_answer_no_terminal():
    # rewards [1, 1, 1], gamma 0.9, bootstrap value 10 at horizon 3:
    # G = 1 + 0.9 + 0.81 + 0.9**3 * 10 = 2.71 + 7.29 = 10.0
    value, horizon, truncated = n_step_return(
        rewards=[1.0, 1.0, 1.0], dones=[False, False, False],
        gamma=0.9, bootstrap_value=10.0)
    assert value == pytest.approx(10.0)
    assert horizon == 3
    assert truncated is False


def test_stage3_deeparcade_04_nstep_terminal_truncation():
    # The episode ends at step 1: rewards after it must not count, and
    # the bootstrap value must not be added.
    value, horizon, truncated = n_step_return(
        rewards=[1.0, 2.0, 3.0, 4.0],
        dones=[False, True, False, False],
        gamma=0.9, bootstrap_value=100.0)
    assert value == pytest.approx(1.0 + 0.9 * 2.0)
    assert horizon == 2
    assert truncated is True


def test_stage3_deeparcade_04_nstep_terminal_at_first_step():
    value, horizon, truncated = n_step_return(
        rewards=[5.0, 9.0], dones=[True, False],
        gamma=0.9, bootstrap_value=100.0)
    assert value == pytest.approx(5.0)
    assert horizon == 1
    assert truncated is True


def test_stage3_deeparcade_04_nstep_five_step_known_answer():
    # rewards [1, 2, 3, 4, 5], gamma 0.95, bootstrap 0:
    # G = 1 + .95*2 + .95^2*3 + .95^3*4 + .95^4*5
    expected = (1.0 + 0.95 * 2.0 + 0.95 ** 2 * 3.0
                + 0.95 ** 3 * 4.0 + 0.95 ** 4 * 5.0)
    value, horizon, truncated = n_step_return(
        rewards=[1.0, 2.0, 3.0, 4.0, 5.0],
        dones=[False] * 5, gamma=0.95, bootstrap_value=0.0)
    assert value == pytest.approx(expected)
    assert horizon == 5
    assert truncated is False


def test_stage3_deeparcade_04_nstep_accumulator_emits_and_flushes():
    acc = NStepAccumulator(n=3, gamma=0.9)
    # Two ordinary steps: nothing complete yet.
    assert acc.push(("s0", 0, 1.0, "s1", False)) == []
    assert acc.push(("s1", 1, 2.0, "s2", False)) == []
    # Third step completes the first window: 1 + 0.9*2 + 0.81*3 = 5.23.
    emitted = acc.push(("s2", 0, 3.0, "s3", False))
    assert len(emitted) == 1
    s0, a0, value, s_last, done_flag, horizon = emitted[0]
    assert (s0, a0) == ("s0", 0)
    assert value == pytest.approx(5.23)
    assert s_last == "s3"
    assert done_flag is False
    assert horizon == 3
    # The window slides by one step, so the next step emits s1, and
    # the terminal step then flushes every remaining start (s2, s3
    # and s4) with horizons truncated at the terminal transition.
    emitted = acc.push(("s3", 1, 4.0, "s4", False))
    assert [t[0] for t in emitted] == ["s1"]
    assert emitted[0][2] == pytest.approx(2.0 + 0.9 * 3.0 + 0.81 * 4.0)
    tail = acc.push(("s4", 0, 5.0, "s5", True))
    assert [t[0] for t in tail] == ["s2", "s3", "s4"]
    assert [t[2] for t in tail] == pytest.approx(
        [3.0 + 0.9 * 4.0 + 0.81 * 5.0, 4.0 + 0.9 * 5.0, 5.0])
    assert [t[3] for t in tail] == ["s5", "s5", "s5"]
    assert [t[4] for t in tail] == [True, True, True]
    assert [t[5] for t in tail] == [3, 2, 1]
    assert acc.flush() == []


def test_nstep_accumulator_sliding_window_n3_known_answers():
    acc = NStepAccumulator(n=3, gamma=0.9)
    rewards = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    emitted = [acc.push((f"s{i}", i % 3, rewards[i], f"s{i + 1}", False))
               for i in range(6)]
    # Every starting transition is emitted once its 3-step window
    # fills: starts s0 through s3 over six steps, one per step once
    # the window is full.
    assert [len(batch) for batch in emitted] == [0, 0, 1, 1, 1, 1]
    flat = [t for batch in emitted for t in batch]
    assert [t[0] for t in flat] == ["s0", "s1", "s2", "s3"]
    assert [t[1] for t in flat] == [0, 1, 2, 0]
    assert [t[2] for t in flat] == pytest.approx([
        1.0 + 0.9 * 2.0 + 0.81 * 3.0,
        2.0 + 0.9 * 3.0 + 0.81 * 4.0,
        3.0 + 0.9 * 4.0 + 0.81 * 5.0,
        4.0 + 0.9 * 5.0 + 0.81 * 6.0,
    ])
    assert [t[3] for t in flat] == ["s3", "s4", "s5", "s6"]
    assert [t[4] for t in flat] == [False] * 4
    assert [t[5] for t in flat] == [3] * 4


def test_nstep_accumulator_sliding_window_n5_known_answers():
    acc = NStepAccumulator(n=5, gamma=1.0)
    emitted = [acc.push((f"s{i}", 0, float(i + 1), f"s{i + 1}", False))
               for i in range(10)]
    # Ten steps emit the first six starts, not only s0 and s5.
    assert [len(batch) for batch in emitted] == [0] * 4 + [1] * 6
    flat = [t for batch in emitted for t in batch]
    assert [t[0] for t in flat] == [f"s{i}" for i in range(6)]
    # gamma 1, rewards 1..10: each return is the sum of its 5 rewards.
    assert [t[2] for t in flat] == pytest.approx(
        [15.0, 20.0, 25.0, 30.0, 35.0, 40.0])
    assert [t[3] for t in flat] == [f"s{i + 5}" for i in range(6)]
    assert [t[5] for t in flat] == [5] * 6


def test_nstep_accumulator_terminal_flush_before_window_fills():
    acc = NStepAccumulator(n=5, gamma=0.9)
    assert acc.push(("s0", 0, 1.0, "s1", False)) == []
    tail = acc.push(("s1", 1, 2.0, "s2", True))
    # Both remaining starts are emitted, truncated at the terminal
    # step, so no return reaches past it.
    assert [t[0] for t in tail] == ["s0", "s1"]
    assert [t[2] for t in tail] == pytest.approx([1.0 + 0.9 * 2.0, 2.0])
    assert [t[3] for t in tail] == ["s2", "s2"]
    assert [t[4] for t in tail] == [True, True]
    assert [t[5] for t in tail] == [2, 1]
    assert acc.flush() == []
    # The next episode starts from an empty window: nothing from the
    # finished episode leaks into its first window.
    assert acc.push(("t0", 2, 7.0, "t1", False)) == []
    tail = acc.push(("t1", 0, 8.0, "t2", True))
    assert [t[0] for t in tail] == ["t0", "t1"]
    assert [t[2] for t in tail] == pytest.approx([7.0 + 0.9 * 8.0, 8.0])


def test_nstep_accumulator_flush_emits_all_remaining_starts():
    acc = NStepAccumulator(n=3, gamma=0.9)
    assert acc.push(("s0", 0, 1.0, "s1", False)) == []
    assert acc.push(("s1", 1, 2.0, "s2", False)) == []
    flushed = acc.flush()
    assert [t[0] for t in flushed] == ["s0", "s1"]
    assert [t[2] for t in flushed] == pytest.approx([1.0 + 0.9 * 2.0, 2.0])
    assert [t[3] for t in flushed] == ["s2", "s2"]
    assert [t[4] for t in flushed] == [False, False]
    assert [t[5] for t in flushed] == [2, 1]
    assert acc.flush() == []


def test_nstep_accumulator_n1_emits_each_step_unchanged():
    acc = NStepAccumulator(n=1, gamma=0.95)
    steps = [
        ("s0", 0, 1.5, "s1", False),
        ("s1", 1, -2.0, "s2", True),
        ("t0", 2, 0.25, "t1", False),
    ]
    for state, action, reward, next_state, done in steps:
        # The 1-step path emits exactly the transition it was given,
        # with horizon 1, on the step it arrives.
        assert acc.push((state, action, reward, next_state, done)) == [
            (state, action, reward, next_state, done, 1)]
    assert acc.flush() == []


def test_trainer_stores_every_sliding_nstep_transition(monkeypatch):
    stored = []
    original_store = train_dqn_module._store_transition

    def counting_store(buffer, transition, replay_kind, replay_max):
        stored.append(transition)
        return original_store(buffer, transition, replay_kind, replay_max)

    monkeypatch.setattr(
        train_dqn_module, "_store_transition", counting_store)
    steps = 600
    _, _, _, meta = train_dqn(
        steps=steps, seed=123, verbose=False, n_step=3)
    assert meta["steps"] == steps
    assert meta["episodes"] > 0
    # Every environment step starts a transition that reaches the
    # buffer, apart from at most the last n - 1 starts still waiting
    # for their window when training stops mid-episode.
    assert steps - 2 <= len(stored) <= steps
    assert all(1 <= t[5] <= 3 for t in stored)
    # Terminal truncations are stored as terminal, so the trainer
    # adds no bootstrap past them.
    assert any(t[4] and t[5] < 3 for t in stored)


def test_stage3_deeparcade_04_priorities_follow_td_error_only():
    buf = PrioritizedReplayBuffer(capacity=8, alpha=0.6, epsilon=1e-6)
    for i in range(4):
        buf.add((f"s{i}", 0, float(i), f"s{i+1}", False))
    # New transitions start at the current max priority (1.0 here).
    assert list(buf.priorities[:4]) == pytest.approx([1.0] * 4)
    buf.update_priorities([0, 2], [2.0, 0.5])
    assert buf.priorities[0] == pytest.approx(2.0 + 1e-6)
    assert buf.priorities[2] == pytest.approx(0.5 + 1e-6)
    # Updating a subset leaves every other priority untouched.
    assert buf.priorities[1] == pytest.approx(1.0)
    assert buf.priorities[3] == pytest.approx(1.0)
    # A later add takes the new max priority, whatever its reward is.
    buf.add(("s9", 0, 999.0, "s10", False))
    assert buf.priorities[4] == pytest.approx(2.0 + 1e-6)


def test_stage3_deeparcade_04_sampled_priority_distribution():
    rng = np.random.default_rng(7)
    buf = PrioritizedReplayBuffer(capacity=8, alpha=1.0, epsilon=0.0)
    for i in range(4):
        buf.add((f"s{i}", 0, 0.0, f"s{i+1}", False))
    buf.update_priorities([0, 1, 2, 3], [1.0, 2.0, 3.0, 4.0])
    counts = np.zeros(4, dtype=int)
    draws = 20000
    for _ in range(draws):
        idx, _, _ = buf.sample(1, beta=0.4, rng=rng)
        counts[idx[0]] += 1
    freq = counts / draws
    # Intended P(i) = priority / sum = [0.1, 0.2, 0.3, 0.4].
    assert freq == pytest.approx([0.1, 0.2, 0.3, 0.4], abs=0.02)


def test_stage3_deeparcade_04_importance_weights_formula():
    rng = np.random.default_rng(11)
    buf = PrioritizedReplayBuffer(capacity=8, alpha=1.0, epsilon=0.0)
    for i in range(4):
        buf.add((f"s{i}", 0, 0.0, f"s{i+1}", False))
    buf.update_priorities([0, 1, 2, 3], [1.0, 2.0, 3.0, 4.0])
    beta = 0.4
    idx, _, weights = buf.sample(64, beta=beta, rng=rng)
    # Complete formula: w_i = (N * P(i)) ** -beta, normalized by the
    # largest weight in the buffer, so every weight is in (0, 1].
    probs = np.array([1.0, 2.0, 3.0, 4.0]) / 10.0
    raw = (4.0 * probs) ** (-beta)
    expected = raw / raw.max()
    assert np.all(weights > 0.0)
    assert np.all(weights <= 1.0)
    assert weights == pytest.approx(expected[idx])
    # The least-likely transition carries weight exactly 1.
    assert expected[0] == pytest.approx(1.0)


def test_stage3_deeparcade_04_importance_weights_beta_one():
    rng = np.random.default_rng(3)
    buf = PrioritizedReplayBuffer(capacity=8, alpha=1.0, epsilon=0.0)
    for i in range(4):
        buf.add((f"s{i}", 0, 0.0, f"s{i+1}", False))
    buf.update_priorities([0, 1, 2, 3], [1.0, 2.0, 3.0, 4.0])
    idx, _, weights = buf.sample(64, beta=1.0, rng=rng)
    # beta = 1 fully corrects the bias: w_i proportional to 1 / P(i).
    probs = np.array([1.0, 2.0, 3.0, 4.0]) / 10.0
    expected = (1.0 / probs) / (1.0 / probs).max()
    assert weights == pytest.approx(expected[idx])


def test_stage3_deeparcade_04_no_priority_based_leakage():
    # Two buffers hold the same priorities but different transition
    # contents (different future states and rewards). With the same
    # seed they must draw the identical index sequence: sampling may
    # look at priorities only, never at what a transition contains.
    rng_a = np.random.default_rng(5)
    rng_b = np.random.default_rng(5)
    buf_a = PrioritizedReplayBuffer(capacity=8, alpha=0.6, epsilon=1e-6)
    buf_b = PrioritizedReplayBuffer(capacity=8, alpha=0.6, epsilon=1e-6)
    for i in range(6):
        buf_a.add((f"a{i}", 0, float(i), f"a{i+1}", False))
        buf_b.add((f"b{i}", 2, 100.0 - float(i), f"b{i+1}", True))
    buf_a.update_priorities(list(range(6)), [0.1, 3.0, 0.2, 0.4, 2.0, 0.7])
    buf_b.update_priorities(list(range(6)), [0.1, 3.0, 0.2, 0.4, 2.0, 0.7])
    seq_a = [buf_a.sample(4, beta=0.4, rng=rng_a)[0].tolist()
             for _ in range(50)]
    seq_b = [buf_b.sample(4, beta=0.4, rng=rng_b)[0].tolist()
             for _ in range(50)]
    assert seq_a == seq_b


def test_stage3_deeparcade_04_sum_tree_total_matches_priorities():
    buf = PrioritizedReplayBuffer(capacity=8, alpha=0.6, epsilon=1e-6)
    for i in range(5):
        buf.add((f"s{i}", 0, 0.0, f"s{i+1}", False))
    buf.update_priorities([0, 2, 4], [2.0, 0.5, 1.0])
    expected = float(np.sum(buf.priorities ** 0.6))
    assert buf.total_scaled_priority() == pytest.approx(expected)
    # Overwriting the oldest slot keeps the tree total in step.
    for i in range(5, 10):
        buf.add((f"s{i}", 0, 0.0, f"s{i+1}", False))
    expected = float(np.sum(buf.priorities ** 0.6))
    assert buf.total_scaled_priority() == pytest.approx(expected)


def test_stage3_deeparcade_04_sampling_after_wraparound():
    rng = np.random.default_rng(7)
    buf = PrioritizedReplayBuffer(capacity=4, alpha=1.0, epsilon=0.0)
    for i in range(6):
        buf.add((f"s{i}", 0, 0.0, f"s{i+1}", False))
    # Only s2..s5 survive; give the oldest-first positions priorities
    # 1, 2, 3, 4 and check sampling still follows them after the ring
    # wrapped, and that only surviving transitions are ever drawn.
    buf.update_priorities([0, 1, 2, 3], [1.0, 2.0, 3.0, 4.0])
    counts = np.zeros(4, dtype=int)
    seen = set()
    draws = 20000
    for _ in range(draws):
        idx, trans, _ = buf.sample(1, beta=0.4, rng=rng)
        counts[idx[0]] += 1
        seen.add(trans[0][0])
    assert (counts / draws) == pytest.approx([0.1, 0.2, 0.3, 0.4],
                                             abs=0.02)
    assert seen == {"s2", "s3", "s4", "s5"}


def test_stage3_deeparcade_04_zero_priorities_fall_back_to_uniform():
    rng = np.random.default_rng(9)
    buf = PrioritizedReplayBuffer(capacity=8, alpha=1.0, epsilon=0.0)
    for i in range(4):
        buf.add((f"s{i}", 0, 0.0, f"s{i+1}", False))
    # Every TD error is exactly zero, so every priority is zero: the
    # buffer must fall back to uniform sampling instead of dividing
    # by zero, and the returned weights must stay finite.
    buf.update_priorities([0, 1, 2, 3], [0.0, 0.0, 0.0, 0.0])
    idx, _, weights = buf.sample(64, beta=0.4, rng=rng)
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0.0)
    assert np.all(weights <= 1.0)
    assert weights == pytest.approx(np.ones(64))


def test_stage3_deeparcade_04_buffer_capacity_evicts_oldest():
    buf = PrioritizedReplayBuffer(capacity=4, alpha=1.0, epsilon=0.0)
    for i in range(6):
        buf.add((f"s{i}", 0, float(i), f"s{i+1}", False))
    assert len(buf) == 4
    # The ring keeps the four newest transitions; priorities stay
    # aligned with the transitions they belong to.
    states = [t[0] for t in buf.transitions]
    assert states == ["s2", "s3", "s4", "s5"]
    assert buf.priorities == pytest.approx([1.0] * 4)


def test_stage3_deeparcade_04_trainer_rejects_unknown_replay():
    with pytest.raises(ValueError):
        train_dqn(steps=100, seed=1, verbose=False, replay="double")
    with pytest.raises(ValueError):
        train_dqn(steps=100, seed=1, verbose=False, n_step=2)
    with pytest.raises(ValueError):
        train_dqn(steps=100, seed=1, verbose=False, n_step=4)


@pytest.mark.parametrize("replay,n_step", [
    ("uniform", 1),
    ("prioritized", 1),
    ("uniform", 3),
    ("prioritized", 3),
    ("uniform", 5),
    ("prioritized", 5),
])
def test_stage3_deeparcade_04_trainer_factorial_arms(replay, n_step):
    # Every arm runs on matched environment steps (3000) and the same
    # seed, so later comparisons hold steps and compute fixed.
    _, _, _, meta = train_dqn(
        steps=3000, seed=123, verbose=False,
        replay=replay, n_step=n_step)
    assert meta["steps"] == 3000
    assert meta["episodes"] > 0
    assert meta["replay"] == replay
    assert meta["n_step"] == n_step


def test_stage3_deeparcade_04_trainer_multiple_seeds():
    # The two arms that matter most for the comparison repeat on a
    # second seed, so a one-seed fluke cannot decide the verdict.
    for seed in (123, 124):
        _, _, _, meta = train_dqn(
            steps=3000, seed=seed, verbose=False,
            replay="prioritized", n_step=3)
        assert meta["steps"] == 3000
        assert meta["episodes"] > 0
        _, _, _, meta = train_dqn(
            steps=3000, seed=seed, verbose=False,
            replay="uniform", n_step=1)
        assert meta["steps"] == 3000
        assert meta["episodes"] > 0


@pytest.mark.parametrize("indices,td_errors", [
    ([2], [1.0]),                    # past the stored count: empty slot
    ([-1], [1.0]),                   # negative: wraps to an empty slot
    ([0.0], [1.0]),                  # float index, even integral
    ([True], [1.0]),                 # bool is not an index
    ([0, 1], [1.0]),                 # mismatched lengths
    ([0], [float("nan")]),           # NaN TD error poisons the tree
    ([0], [float("inf")]),           # infinite TD error likewise
    ([0, 5], [3.0, 1.0]),            # one bad index refuses the batch
])
def test_priority_update_refuses_invalid_updates_atomically(
        indices, td_errors):
    # Capacity exceeds the stored count, so an out-of-range index
    # names a real but empty ring slot: before this guard it took
    # priority there and sampling returned phantom None transitions.
    buf = PrioritizedReplayBuffer(capacity=4, alpha=1.0, epsilon=0.0)
    for i in range(2):
        buf.add((f"s{i}", 0, 0.0, f"s{i+1}", False))
    before_priorities = buf.priorities.copy()
    before_total = buf.total_scaled_priority()
    with pytest.raises(ValueError):
        buf.update_priorities(indices, td_errors)
    # Nothing mutated, not even the valid prefix of a mixed batch.
    assert buf.priorities == pytest.approx(before_priorities)
    assert buf.total_scaled_priority() == pytest.approx(before_total)
    # Sampling still returns only stored transitions, finite weights.
    idx, transitions, weights = buf.sample(
        32, rng=np.random.default_rng(0))
    assert set(idx.tolist()) <= {0, 1}
    assert all(t is not None for t in transitions)
    assert np.all(np.isfinite(weights))


def test_priority_update_accepts_numpy_integer_indices():
    # The trainer passes the index array sample() returned, so NumPy
    # integer arrays (and an empty update) stay valid.
    buf = PrioritizedReplayBuffer(capacity=4, alpha=1.0, epsilon=0.0)
    for i in range(2):
        buf.add((f"s{i}", 0, 0.0, f"s{i+1}", False))
    buf.update_priorities(np.array([0, 1], dtype=np.int64),
                          np.array([2.0, 0.5]))
    assert buf.priorities == pytest.approx([2.0, 0.5])
    buf.update_priorities([], [])
    assert buf.priorities == pytest.approx([2.0, 0.5])
