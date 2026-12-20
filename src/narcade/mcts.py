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

DA5 adds opt-in budgeted search on top of the shipped player: a
node budget that caps tree size, a wall-clock deadline that truncates
the simulation loop between simulations, and model-guided rollouts
that score each safe successor with a learned value function. All
three are off by default and the default search consumes the RNG
stream exactly as before. Budgeted and model-guided arms are study
configurations; nothing activates by default.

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

    The core search parameters are validated at construction so a
    recorded search always ran the search it claims: `simulations`
    and `rollout_steps` must be ints of at least 1 (bools do not
    count), and the UCT exploration weight `c` must be a finite
    number of at least 0, with `c=0` keeping pure exploitation. A
    `leaf_evaluator` must return a finite value on every call;
    search() raises ValueError on a non-finite result instead of
    letting it poison the tree values.
    """

    def __init__(self, simulations=300, rollout_steps=FIXED_ROLLOUT_STEPS,
                 c=1.0, seed=None, rollout="greedy", leaf_evaluator=None,
                 node_budget=None, deadline_seconds=None,
                 rollout_value_fn=None):
        if not isinstance(simulations, int) \
                or isinstance(simulations, bool) or simulations < 1:
            raise ValueError(
                f"simulations must be an int >= 1, got {simulations!r}")
        if not isinstance(rollout_steps, int) \
                or isinstance(rollout_steps, bool) or rollout_steps < 1:
            raise ValueError(
                f"rollout_steps must be an int >= 1, "
                f"got {rollout_steps!r}")
        if not isinstance(c, (int, float)) \
                or isinstance(c, bool) \
                or not math.isfinite(c) or c < 0:
            raise ValueError(
                f"c must be a finite number >= 0, got {c!r}")
        if rollout not in ("greedy", "random", "model"):
            raise ValueError(
                f"unknown rollout {rollout!r}; expected 'greedy', "
                "'random' or 'model'")
        if rollout == "model" and rollout_value_fn is None:
            raise ValueError(
                "rollout='model' requires rollout_value_fn, the learned "
                "value function that guides each rollout step")
        if rollout != "model" and rollout_value_fn is not None:
            raise ValueError(
                "rollout_value_fn only applies with rollout='model'; "
                f"got rollout={rollout!r}")
        if node_budget is not None and (
                not isinstance(node_budget, int)
                or isinstance(node_budget, bool) or node_budget < 1):
            raise ValueError(
                f"node_budget must be an int >= 1 (the root counts), "
                f"got {node_budget!r}")
        if deadline_seconds is not None and (
                not isinstance(deadline_seconds, (int, float))
                or isinstance(deadline_seconds, bool)
                or not math.isfinite(deadline_seconds)
                or deadline_seconds <= 0):
            raise ValueError(
                f"deadline_seconds must be a positive finite number, "
                f"got {deadline_seconds!r}")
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
        # Budgeted search (DA5), all opt-in. node_budget caps the
        # number of tree nodes created, root included; once it is
        # reached, simulations keep selecting and rolling out from
        # the deepest existing node instead of expanding, so the
        # simulation count is still honored and the cap is exact.
        # deadline_seconds caps wall time, checked between
        # simulations: at least one simulation always completes, so
        # the answer comes from search, and overshoot is at most one
        # simulation. rollout_value_fn guides rollout="model" steps.
        # last_search_diagnostics records what the most recent search
        # actually spent; it is None before the first search.
        self.node_budget = node_budget
        self.deadline_seconds = deadline_seconds
        self.rollout_value_fn = rollout_value_fn
        self.last_search_seconds = None
        self.last_leaf_evaluations = 0
        self.last_rollout_value_evaluations = 0
        self.last_search_diagnostics = None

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

    def _model_rollout_action(self, body, food, heading, walls, w, h,
                              rng, steps=0, max_steps=None):
        """Model-guided rollout move (DA5).

        Every safe move, by the same safe-move rule the greedy and
        random rollouts use, is stepped once through the simulator
        and scored in discounted-food units: food eaten on the step
        plus gamma times the learned value of the successor, clipped
        to the value contract range [0, 20]. Death is already
        excluded by the safe set; a win or timeout scores only the
        food eaten on the step. The best score wins, ties break in
        the fixed action order, and each value call is counted in
        last_rollout_value_evaluations.

        Stochastic-search note: scoring an eating move samples its
        food respawn from the shared RNG stream, and the rollout
        then steps the chosen move again, sampling the respawn it
        actually plays. The evaluated successor and the played
        successor can therefore carry different food after an eat.
        That is the same open-loop sampling the tree itself uses,
        stated here rather than hidden; a fixed seed still
        reproduces the whole search exactly.
        """
        if food is None:
            return None
        hr, hc = body[-1]
        body_set = set(body)
        best, best_score = None, None
        for a in ACTIONS:
            hh = _rel_heading(heading, a)
            dr, dc = DIRS[hh]
            nr, nc = hr + dr, hc + dc
            tail = body[0]
            occ = body_set - {tail} if (nr, nc) != food else body_set
            if not (0 <= nr < h and 0 <= nc < w) or (nr, nc) in occ \
                    or (nr, nc) in walls:
                continue
            new_body, new_food, new_heading, ate, dead, outcome = \
                self._step_state(body, food, heading, walls, w, h, a,
                                 rng, steps=steps, max_steps=max_steps)
            immediate = 1.0 if ate else 0.0
            if dead or outcome in ("win", "timeout"):
                score = immediate if not dead else 0.0
            else:
                value = self.rollout_value_fn(
                    tuple(new_body), new_food, new_heading, walls, w, h)
                self.last_rollout_value_evaluations += 1
                if not math.isfinite(value):
                    raise ValueError(
                        f"rollout value function returned {value!r}; "
                        "predictions must be finite")
                score = immediate + 0.95 * min(max(float(value), 0.0), 20.0)
            if best_score is None or score > best_score:
                best_score, best = score, (a, hh, nr, nc)
        return best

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
        terminated = False
        for _ in range(self.rollout_steps):
            if self.rollout == "random":
                mv = self._random_rollout_action(
                    body, food, heading, walls, w, h)
            elif self.rollout == "model":
                mv = self._model_rollout_action(
                    body, food, heading, walls, w, h, rng,
                    steps=steps, max_steps=max_steps)
            else:
                mv = self._greedy_rollout_action(
                    body, food, heading, walls, w, h)
            if mv is None:
                terminated = True
                break
            a, hh, nr, nc = mv
            body, food, heading, ate, dead, outcome = self._step_state(
                body, food, heading, walls, w, h, a, rng,
                steps=steps, max_steps=max_steps)
            steps += 1
            if dead:
                terminated = True
                break
            if ate:
                value += disc
            if outcome == "timeout":
                terminated = True
                break
            disc *= gamma
        if self.rollout == "model" and not terminated \
                and food is not None and food != _NO_FOOD:
            # Horizon bootstrap (DA5): a short model-guided rollout
            # ends by horizon, not by death, so the learned value of
            # the final state stands in for the food beyond the
            # horizon, discounted to the rollout start. Without it
            # a 5-step rollout return is near zero for every action
            # and the search has no signal to rank them. Death,
            # timeout and no-safe-move endings add nothing: their
            # future food is genuinely zero.
            estimate = self.rollout_value_fn(
                tuple(body), food, heading, walls, w, h)
            self.last_rollout_value_evaluations += 1
            if not math.isfinite(estimate):
                raise ValueError(
                    f"rollout value function returned {estimate!r}; "
                    "predictions must be finite")
            value += disc * min(max(float(estimate), 0.0), 20.0)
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
        self.last_rollout_value_evaluations = 0
        nodes_created = 1
        node_budget_hit = False
        deadline_hit = False
        simulations_completed = 0
        for _ in range(self.simulations):
            if simulations_completed >= 1 \
                    and self.deadline_seconds is not None \
                    and time.perf_counter() - search_started \
                    >= self.deadline_seconds:
                # Timeout dynamics: the deadline is checked between
                # simulations, never inside one, so a truncated
                # search always returns the best action of the
                # simulations it completed and overshoots the
                # deadline by at most one simulation.
                deadline_hit = True
                break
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
            if not dead and outcome != "timeout" and node.untried \
                    and self.node_budget is not None \
                    and nodes_created >= self.node_budget:
                # Node budget reached: this simulation rolls out
                # from the deepest existing node instead of
                # expanding, so the tree never exceeds the cap.
                node_budget_hit = True
            elif not dead and outcome != "timeout" and node.untried:
                a = node.untried.pop(rng.randrange(len(node.untried)))
                child = _Node(node, a)
                nodes_created += 1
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
                leaf_value = self.leaf_evaluator(
                    tuple(body), food, heading, walls, w, h)
                if not math.isfinite(leaf_value):
                    raise ValueError(
                        f"leaf_evaluator returned {leaf_value!r}; "
                        "predictions must be finite")
                value = path_value + disc * leaf_value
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
            simulations_completed += 1

        # most-visited child = best action
        best_a, best_v = None, -1
        for a, ch in root.children.items():
            if ch.visits > best_v:
                best_v, best_a = ch.visits, a
        if best_a is None:
            # No child could be created (a node budget of 1): fall
            # back to the greedy safe move toward the food, or
            # STRAIGHT when no safe move exists.
            mv = self._greedy_rollout_action(
                list(root_body), root_food, root_heading, walls, w, h)
            best_a = mv[0] if mv is not None else STRAIGHT
        elapsed = time.perf_counter() - search_started
        self.last_search_seconds = elapsed
        self.last_leaf_evaluations = leaf_evaluations
        self.last_search_diagnostics = {
            "simulations_requested": self.simulations,
            "simulations_completed": simulations_completed,
            "nodes_created": nodes_created,
            "node_budget": self.node_budget,
            "node_budget_hit": node_budget_hit,
            "deadline_seconds": self.deadline_seconds,
            "deadline_hit": deadline_hit,
            "elapsed_seconds": elapsed,
            "leaf_evaluations": leaf_evaluations,
            "rollout_value_evaluations":
                self.last_rollout_value_evaluations,
            "root_visits": {a: ch.visits
                            for a, ch in root.children.items()},
        }
        return best_a

    def act(self, env, walls=frozenset()):
        return self.search(env, walls=walls)
