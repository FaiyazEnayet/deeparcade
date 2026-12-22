"""Prioritized replay and n-step returns for the DQN (R-04).

Two components, kept separate so each can be measured alone:

- Proportional prioritized replay (Schaul et al. 2016): a transition is
  sampled with probability proportional to its priority raised to
  alpha, where the priority is the absolute TD error plus a small
  epsilon. Importance-sampling weights (N * P(i)) ** -beta, normalized
  by the largest weight, correct the bias the non-uniform sampling
  introduces. Priorities depend only on a transition and its TD error.
- n-step returns: the target for a transition sums the next n rewards,
  discounted, and bootstraps from the state n steps ahead. The window
  slides by one step, so every starting transition is emitted once
  its window fills. A terminal transition truncates the sum: rewards
  past it never count and no bootstrap is added past it.
"""

from __future__ import annotations

from collections import deque

import numpy as np


def n_step_return(rewards, dones, gamma, bootstrap_value=0.0):
    """Discounted n-step return over one window of rewards.

    rewards and dones are parallel sequences for consecutive steps.
    The return sums gamma**k * rewards[k] up to the first terminal
    step (inclusive) or the end of the window. When no step in the
    window is terminal, gamma**horizon * bootstrap_value is added,
    where horizon is the number of steps summed. Returns
    (value, horizon, truncated): truncated is True when a terminal
    step cut the window short.
    """
    value = 0.0
    discount = 1.0
    horizon = 0
    truncated = False
    for reward, done in zip(rewards, dones):
        value += discount * reward
        discount *= gamma
        horizon += 1
        if done:
            truncated = True
            break
    if not truncated:
        value += discount * bootstrap_value
    return value, horizon, truncated


class NStepAccumulator:
    """Collects 1-step transitions and emits n-step transitions.

    push() takes (state, action, reward, next_state, done) and returns
    a list of completed n-step transitions (state, action, return,
    next_state, done, horizon). The window slides by one step: once
    it holds n transitions, each push emits the oldest start and
    keeps the rest, so every starting transition reaches the caller.
    A terminal step flushes every remaining start at once, each with
    its horizon truncated at the terminal transition and done set, so
    no return or bootstrap reaches past it. flush() emits every
    start still pending, oldest first, or an empty list when nothing
    is pending. With n = 1 each push emits exactly the transition it
    was given, with horizon 1.
    """

    def __init__(self, n, gamma):
        if n < 1:
            raise ValueError(f"n_step must be at least 1, got {n}")
        self.n = n
        self.gamma = gamma
        self._window = deque()

    def push(self, transition):
        self._window.append(transition)
        if transition[4]:
            return self.flush()
        if len(self._window) < self.n:
            return []
        emitted = self._transition_from(list(self._window))
        self._window.popleft()
        return [emitted]

    def flush(self):
        window = list(self._window)
        self._window.clear()
        return [self._transition_from(window[i:])
                for i in range(len(window))]

    def _transition_from(self, window):
        rewards = [t[2] for t in window]
        dones = [t[4] for t in window]
        value, horizon, _ = n_step_return(
            rewards, dones, self.gamma, bootstrap_value=0.0)
        last = window[horizon - 1]
        return (window[0][0], window[0][1], value,
                last[3], last[4], horizon)


class PrioritizedReplayBuffer:
    """Fixed-capacity ring buffer with proportional prioritized sampling.

    Sampling probability is P(i) = priority[i] ** alpha / sum(priority
    ** alpha). A new transition starts at the current maximum
    priority, so it is sampled at least as often as anything already
    seen; priorities are only ever set from TD errors through
    update_priorities. Sampling looks at priorities only, never at
    the contents of a transition. When the buffer is full, the oldest
    transition is overwritten and its priority slot is reused.

    Sampling runs through a segment sum-tree over the ring slots, so
    a draw costs O(log capacity) instead of a scan over the whole
    buffer: the prioritized update stays about as cheap as the
    uniform one, which is what keeps comparisons matched on compute.
    """

    def __init__(self, capacity, alpha=0.6, epsilon=1e-6):
        if capacity < 1:
            raise ValueError(f"capacity must be at least 1, got {capacity}")
        self.capacity = capacity
        self.alpha = alpha
        self.epsilon = epsilon
        self._storage = [None] * capacity
        self._priorities = np.zeros(capacity, dtype=np.float64)
        self._pos = 0
        self._size = 0
        # Sum-tree: leaves hold priority ** alpha per ring slot, the
        # root holds the total. tree_size is the next power of two.
        self._tree_size = 1
        while self._tree_size < capacity:
            self._tree_size *= 2
        self._tree = np.zeros(2 * self._tree_size, dtype=np.float64)

    def __len__(self):
        return self._size

    def _slot_to_index(self, slot):
        """Ring slot -> position in the oldest-first ordering."""
        if self._size < self.capacity:
            return slot
        return (slot - self._pos) % self.capacity

    def _index_to_slot(self, index):
        """Position in the oldest-first ordering -> ring slot."""
        if self._size < self.capacity:
            return index
        return (self._pos + index) % self.capacity

    def _set_leaf(self, slot, scaled_value):
        node = self._tree_size + slot
        self._tree[node] = scaled_value
        node //= 2
        while node:
            self._tree[node] = (self._tree[2 * node]
                                + self._tree[2 * node + 1])
            node //= 2

    def _find_slot(self, value):
        """Smallest slot whose cumulative scaled priority exceeds value."""
        node = 1
        while node < self._tree_size:
            left = 2 * node
            if value < self._tree[left]:
                node = left
            else:
                value -= self._tree[left]
                node = left + 1
        return node - self._tree_size

    @property
    def priorities(self):
        """Priorities of the stored transitions, oldest first."""
        if self._size == 0:
            return np.zeros(0, dtype=np.float64)
        if self._size < self.capacity:
            return self._priorities[:self._size].copy()
        order = [(self._pos + i) % self.capacity
                 for i in range(self.capacity)]
        return self._priorities[order].copy()

    @property
    def transitions(self):
        """Stored transitions, oldest first."""
        if self._size == 0:
            return []
        if self._size < self.capacity:
            return list(self._storage[:self._size])
        order = [(self._pos + i) % self.capacity
                 for i in range(self.capacity)]
        return [self._storage[i] for i in order]

    def add(self, transition):
        self._storage[self._pos] = transition
        max_priority = float(self._priorities[:self._size].max()) \
            if self._size else 1.0
        self._priorities[self._pos] = max_priority
        self._set_leaf(self._pos, max_priority ** self.alpha)
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def _probabilities(self):
        scaled = self._priorities[:self._size] ** self.alpha
        total = scaled.sum()
        if total <= 0.0:
            # Every priority is zero (only possible with epsilon 0):
            # fall back to uniform rather than dividing by zero.
            return np.full(self._size, 1.0 / self._size)
        return scaled / total

    def total_scaled_priority(self):
        """Sum of priority ** alpha over stored transitions (tree root)."""
        return float(self._tree[1])

    def sample(self, batch_size, beta=0.4, rng=None):
        """Draw a batch with replacement; return (indices, transitions,
        importance weights).

        indices are positions into the oldest-first ordering used by
        the priorities and transitions properties. Weights follow
        w_i = (N * P(i)) ** -beta, normalized by the largest weight,
        so every weight is in (0, 1].
        """
        if self._size == 0:
            raise ValueError("cannot sample from an empty buffer")
        rng = np.random.default_rng() if rng is None else rng
        total = self._tree[1]
        if total <= 0.0:
            # Every priority is zero: uniform fallback.
            slots = rng.integers(0, self._size, size=batch_size)
            weights = np.ones(batch_size)
        else:
            draws = rng.random(batch_size) * total
            slots = np.array([self._find_slot(v) for v in draws],
                             dtype=int)
            scaled = self._priorities[slots] ** self.alpha
            probs = scaled / total
            all_scaled = self._priorities[:self._size] ** self.alpha
            all_weights = (self._size * all_scaled / total) ** (-beta)
            finite = all_weights[np.isfinite(all_weights)]
            top = finite.max() if finite.size else 1.0
            weights = (self._size * probs) ** (-beta) / top
        indices = np.array([self._slot_to_index(s) for s in slots],
                           dtype=int)
        return indices, [self._storage[s] for s in slots], weights

    def update_priorities(self, indices, td_errors):
        """Set priorities from absolute TD errors: |td| + epsilon.

        indices are positions into the oldest-first ordering. Only
        the named slots change; every other priority is untouched.

        The whole update is validated before anything mutates, so a
        refused update leaves the buffer exactly as it was. Indices
        must be integers naming stored transitions: an index past
        the stored count would otherwise write priority into an
        empty ring slot, and sampling would then hand back phantom
        None transitions with plausible-looking weights. TD errors
        must be finite: a NaN priority poisons the sum-tree total
        and collapses every draw onto one slot with NaN weights,
        silently turning a diverged training step into garbage
        batches instead of a visible failure.
        """
        raw_indices = np.asarray(indices)
        td_errors = np.asarray(td_errors, dtype=np.float64)
        if raw_indices.ndim != 1 or td_errors.ndim != 1 \
                or len(raw_indices) != len(td_errors):
            raise ValueError(
                "indices and td_errors must be parallel 1-D sequences, "
                f"got shapes {raw_indices.shape} and {td_errors.shape}")
        if len(raw_indices) == 0:
            return
        if not np.issubdtype(raw_indices.dtype, np.integer):
            raise ValueError(
                f"indices must be integers, got dtype "
                f"{raw_indices.dtype}")
        indices = raw_indices.astype(int)
        if indices.min() < 0 or indices.max() >= self._size:
            raise ValueError(
                f"indices must name stored transitions in "
                f"[0, {self._size}), got {indices.tolist()}")
        if not np.all(np.isfinite(td_errors)):
            raise ValueError(
                f"td_errors must be finite, got {td_errors.tolist()}")
        new_priorities = np.abs(td_errors) + self.epsilon
        if not np.all(np.isfinite(new_priorities)) \
                or np.any(new_priorities < 0.0):
            raise ValueError(
                f"priorities must be finite and non-negative, got "
                f"{new_priorities.tolist()} from epsilon "
                f"{self.epsilon!r}")
        slots = np.array([self._index_to_slot(i) for i in indices],
                         dtype=int)
        self._priorities[slots] = new_priorities
        for slot, priority in zip(slots, new_priorities):
            self._set_leaf(int(slot), float(priority) ** self.alpha)
