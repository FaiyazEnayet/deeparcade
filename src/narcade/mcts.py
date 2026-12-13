"""MCTS player for Snake: real search with UCT and greedy rollouts.

This is the "Grandmaster" tier: no training, just lookahead. It works in any
mode (classic, maze) because it searches the actual game dynamics.

Open-loop stochastic tree (retained approximation): food respawns inside
the tree are sampled from one shared RNG stream instead of being modeled
as chance nodes, so the same state and action can lead to different
successors across simulations and the tree values average over the
sampled food placements. A chance-node expansion would multiply the
branching factor by the number of free cells, so the sampled form is
kept deliberately and stated here.

Two further behaviors are retained as-is and stated here rather than
hidden. First, a win inside the tree or a rollout keeps stepping on the
full board with the historical no-food sentinel (-1, -1); it can score
nothing further, so the values are unaffected, and the draw pattern is
preserved for the frozen search records. The transition function itself
reports the win with outcome "win" (see _step_state). Second, the
timeout is modeled from the environment step count, so the search stops
valuing food it can no longer reach before the limit.

R-07 investigated, and did not adopt, incremental body
representation, reusable arrays, fast free-cell sampling and
state-keyed subtree reuse. Measured latency is dominated by the
simulation count, not by body copying on a 12x12 board, and subtree
reuse is unsafe here: the tree is open-loop, so the same action
history with different food draws reaches different states (a
history-keyed cache would conflate them), and reuse across moves is
unsafe as well because the tree's food draws come from the player's
RNG stream while the environment's next food comes from its own
stream, so a child subtree's root state generally does not match the
next real state. See scripts/bench_search.py.
"""

from __future__ import annotations

import math
import random
import time

from .snake import DIRS, LEFT, RIGHT, STRAIGHT

ACTIONS = (STRAIGHT, LEFT, RIGHT)

# Playable-game latency budget (R-07 design constraint): a decision
# must take at most 100 ms at p95 on the 12x12 board, i.e. the search
# sustains at least 10 decisions per second. A slower, higher-scoring
# search is not necessarily an improvement for the playable game, so
# a budget is judged against this limit first and its score second.
# scripts/bench_search.py measures the 40/80/160 budgets against it.
PLAYABLE_LATENCY_BUDGET_S = 0.10

# Fixed rollout horizon for the R-07 comparison: every budget and
# every rollout arm rolls out at most this many steps, so a budget
# difference is a search difference, never a horizon difference.
FIXED_ROLLOUT_STEPS = 100

# No-food sentinel kept inside search after a full-board eat. The
# engine reports food None on a win; the transition function reports
# this sentinel instead, with outcome "win", so the search draw
# pattern, and therefore every recorded search value, stays exactly
# as it was. See _step_state().
_NO_FOOD = (-1, -1)


def _rel_heading(heading, action):
    if action == LEFT:
        return (heading + 3) % 4
    if action == RIGHT:
        return (heading + 1) % 4
    return heading


class _Node:
    __slots__ = ("parent", "action", "children", "untried", "visits", "value")

    def __init__(self, parent, action):
        self.parent = parent
        self.action = action
        self.children = {}
        self.untried = [STRAIGHT, LEFT, RIGHT]
        self.visits = 0
        self.value = 0.0


class MCTSPlayer:
    """UCT search. `simulations` = search budget per move (real search depth).

    `rollout` selects the rollout policy: "greedy" (the default, the
    long-standing rollout that moves toward the food while avoiding
    instant death) or "random" (a uniform safe move, an alternative
    arm for comparison). The greedy rollout is unchanged by this
    parameter: with rollout="greedy" the search consumes the RNG
    stream exactly as before, so a fixed seed reproduces the same
    search exactly. `last_search_seconds` records the wall time of
    the most recent search() call, or None before the first search.
    """

    def __init__(self, simulations=300, rollout_steps=FIXED_ROLLOUT_STEPS,
                 c=1.0, seed=None, rollout="greedy", leaf_evaluator=None):
        if rollout not in ("greedy", "random"):
            raise ValueError(
                f"unknown rollout {rollout!r}; expected 'greedy' or 'random'")
        self.simulations = simulations
        self.rollout_steps = rollout_steps
        self.c = c
        self.rng = random.Random(seed)
        self.rollout = rollout
        # Optional learned leaf evaluation (R-08): when set, a
        # simulation that reaches a live leaf is scored by
        # leaf_evaluator(body, food, heading, walls, w, h), which
        # returns the discounted future food count from that leaf,
        # instead of by a greedy rollout. The default None keeps the
        # shipped search exactly as it was, RNG stream included: the
        # evaluator is never called and no extra draw is made.
        # last_leaf_evaluations counts evaluator calls in the most
        # recent search, so the compute ledger can report them
        # separately from simulator calls.
        self.leaf_evaluator = leaf_evaluator
        self.last_search_seconds = None
        self.last_leaf_evaluations = 0

    # ---- state helpers (lightweight tuples, no env copies) ----
    @staticmethod
    def _blocked(body_set, walls, w, h, r, c):
        if not (0 <= r < h and 0 <= c < w):
            return True
        return (r, c) in body_set or (r, c) in walls

    def _greedy_rollout_action(self, body, food, heading, walls, w, h):
        if food is None:
            # Won state: no target and no legal rollout move.
            return None
        hr, hc = body[-1]
        body_set = set(body)
        best, best_d = None, None
        safe = []
        for a in ACTIONS:
            hh = _rel_heading(heading, a)
            dr, dc = DIRS[hh]
            nr, nc = hr + dr, hc + dc
            tail = body[0]
            # The tail vacates only when this move does not eat; a move
            # onto the tail cell that eats is lethal, so the tail stays
            # occupied exactly when the target cell holds the food.
            occ = body_set - {tail} if (nr, nc) != food else body_set
            if not (0 <= nr < h and 0 <= nc < w) or (nr, nc) in occ \
                    or (nr, nc) in walls:
                continue
            safe.append((a, hh, nr, nc))
            d = abs(nr - food[0]) + abs(nc - food[1])
            if best_d is None or d < best_d:
                best_d, best = d, (a, hh, nr, nc)
        if best is not None:
            return best
        if safe:
            return self.rng.choice(safe)
        return None

    def _random_rollout_action(self, body, food, heading, walls, w, h):
        """Uniform safe move for the "random" rollout arm.

        The safe-move set is the same one the greedy rollout uses (a
        move is safe when its target cell is inside the board, not a
        wall, and not occupied once the tail vacates, with the
        eating-into-the-tail exception), so the two arms differ only
        in how they choose among safe moves, never in what counts as
        safe. Draws come from the same shared RNG stream.
        """
        if food is None:
            return None
        hr, hc = body[-1]
        body_set = set(body)
        safe = []
        for a in ACTIONS:
            hh = _rel_heading(heading, a)
            dr, dc = DIRS[hh]
            nr, nc = hr + dr, hc + dc
            tail = body[0]
            occ = body_set - {tail} if (nr, nc) != food else body_set
            if not (0 <= nr < h and 0 <= nc < w) or (nr, nc) in occ \
                    or (nr, nc) in walls:
                continue
            safe.append((a, hh, nr, nc))
        if safe:
            return self.rng.choice(safe)
        return None

    def _step_state(self, body, food, heading, walls, w, h, action, rng,
                    steps=0, max_steps=None):
        """Apply action to a lightweight state.

        Returns (body, food, heading, ate, dead, outcome), mirroring
        SnakeEnv.step transition by transition: the tail vacates
        unless the move eats, moving into the tail cell while eating
        is lethal, walls and bounds kill, and eating the last food on
        a full board is a win. outcome is None for a live step,
        "death" on a collision, "win" when the board fills, and
        "timeout" when the step reaches max_steps. Death is checked
        before the win and the timeout, and the win before the
        timeout, in the same order as SnakeEnv.step. steps counts the
        steps already taken, so this call performs step steps + 1;
        max_steps None means no time limit.

        One representation differs from the engine and is kept
        deliberately: on a win the engine reports food None, while
        this function reports the historical sentinel (-1, -1), so
        the search draw pattern stays exactly as recorded. The win
        itself is unambiguous from outcome == "win".
        """
        heading = _rel_heading(heading, action)
        hr, hc = body[-1]
        dr, dc = DIRS[heading]
        nr, nc = hr + dr, hc + dc
        ate = food is not None and (nr, nc) == food
        occ = set(body)
        if not ate:
            occ.discard(body[0])
        if not (0 <= nr < h and 0 <= nc < w) or (nr, nc) in occ or (nr, nc) in walls:
            return body, food, heading, False, True, "death"
        body = body + [(nr, nc)]
        if ate:
            occ = set(body)
            free = [(r, c) for r in range(h) for c in range(w)
                    if (r, c) not in occ and (r, c) not in walls]
            if not free:
                return body, _NO_FOOD, heading, True, False, "win"
            food = rng.choice(free)
        else:
            body = body[1:]
        if max_steps is not None and steps + 1 >= max_steps:
            return body, food, heading, ate, False, "timeout"
        return body, food, heading, ate, False, None

    def _rollout(self, body, food, heading, walls, w, h, rng, disc0=1.0,
                 gamma=0.95, steps=0, max_steps=None):
        """Greedy rollout with discounted return.

        value = sum_t gamma^t * [food eaten at step t]. Discounting makes the
        search sensitive to the immediate action: eating soon beats eating late.
        Without it, a competent greedy rollout washes out all value differences.
        disc0 lets the caller align the rollout's discount with rewards already
        accumulated along the tree path.

        A won starting state (food None) scores nothing further and
        returns at once, so no rollout step runs past a win reached
        before the rollout and no error is raised. A win reached
        inside a rollout keeps stepping on the full board with the
        historical sentinel (see _step_state); it can score nothing
        further, so the values are unaffected, and the draw pattern
        is preserved. The rollout also stops at the step limit,
        mirroring the engine timeout, so it never values food past
        the time left. Food eaten on the timeout step itself still
        counts, exactly as the engine pays it.
        """
        if food is None:
            return 0.0
        disc, value = disc0, 0.0
        for _ in range(self.rollout_steps):
            if self.rollout == "random":
                mv = self._random_rollout_action(
                    body, food, heading, walls, w, h)
            else:
                mv = self._greedy_rollout_action(
                    body, food, heading, walls, w, h)
            if mv is None:
                break
            a, hh, nr, nc = mv
            body, food, heading, ate, dead, outcome = self._step_state(
                body, food, heading, walls, w, h, a, rng,
                steps=steps, max_steps=max_steps)
            steps += 1
            if dead:
                break
            if ate:
                value += disc
            if outcome == "timeout":
                break
            disc *= gamma
        return value

    def _uct(self, node):
        best, best_v = None, -1e18
        for a, ch in node.children.items():
            if ch.visits == 0:
                v = 1e17
            else:
                v = (ch.value / ch.visits
                     + self.c * math.sqrt(math.log(node.visits) / ch.visits))
            if v > best_v:
                best_v, best = v, a
        return best

    def search(self, env, walls=frozenset()):
        """Return the best relative action from the env's current state.

        Food respawns inside the tree are sampled from the one shared
        RNG stream (the open-loop stochastic tree approximation stated
        at the top of this module): no chance nodes are built, so the
        same state and action can lead to different successors across
        simulations. A fixed player seed reproduces the same search
        exactly.

        The search is refused on a finished episode, matching the
        engine, which raises on step() after the episode ends.
        """
        if env.done or env.food is None:
            raise RuntimeError(
                "search() called on finished episode; call reset() first")
        search_started = time.perf_counter()
        w, h = env.width, env.height
        root_body = tuple(env.body)
        root_food = env.food
        root_heading = env.heading
        rng = self.rng
        max_steps = env.max_steps

        root = _Node(None, None)
        gamma = 0.95
        leaf_evaluations = 0
        for _ in range(self.simulations):
            # --- selection ---
            # Every simulation replays from the root state, so the
            # step count restarts at the environment step count.
            steps = env.steps
            node = root
            body = list(root_body)
            food = root_food
            heading = root_heading
            dead = False
            outcome = None
            # Accumulate discounted immediate rewards along the tree path so
            # food eaten inside the tree is credited (not just rollout food).
            path_value, disc = 0.0, 1.0
            while node.children and not node.untried and not dead \
                    and outcome != "timeout":
                a = self._uct(node)
                node = node.children[a]
                body, food, heading, ate, dead, outcome = self._step_state(
                    body, food, heading, walls, w, h, a, rng,
                    steps=steps, max_steps=max_steps)
                steps += 1
                if ate:
                    path_value += disc
                disc *= gamma
            # --- expansion ---
            if not dead and outcome != "timeout" and node.untried:
                a = node.untried.pop(rng.randrange(len(node.untried)))
                child = _Node(node, a)
                node.children[a] = child
                node = child
                body, food, heading, ate, dead, outcome = self._step_state(
                    body, food, heading, walls, w, h, a, rng,
                    steps=steps, max_steps=max_steps)
                steps += 1
                if ate:
                    path_value += disc
                disc *= gamma
            # --- simulation ---
            if dead or outcome == "timeout" or (
                    outcome == "win" and self.leaf_evaluator is not None):
                # A win has no future food to value, so the learned
                # leaf scoring stops at the path value. The rollout
                # path keeps its historical sentinel behavior (and
                # RNG draw pattern) exactly as recorded.
                value = path_value
            elif self.leaf_evaluator is not None:
                leaf_evaluations += 1
                value = path_value + disc * self.leaf_evaluator(
                    tuple(body), food, heading, walls, w, h)
            else:
                # A win inside the tree keeps the historical no-food
                # sentinel, so the rollout below runs exactly as it
                # always has (it can score nothing further on a full
                # board). Only a genuinely won starting state, food
                # None, is refused above and returns 0.0 in _rollout.
                value = path_value + self._rollout(body, food, heading, walls,
                                                   w, h, rng, disc0=disc,
                                                   gamma=gamma, steps=steps,
                                                   max_steps=max_steps)
            # --- backprop ---
            while node is not None:
                node.visits += 1
                node.value += value
                node = node.parent

        # most-visited child = best action
        best_a, best_v = STRAIGHT, -1
        for a, ch in root.children.items():
            if ch.visits > best_v:
                best_v, best_a = ch.visits, a
        self.last_search_seconds = time.perf_counter() - search_started
        self.last_leaf_evaluations = leaf_evaluations
        return best_a

    def act(self, env, walls=frozenset()):
        return self.search(env, walls=walls)
