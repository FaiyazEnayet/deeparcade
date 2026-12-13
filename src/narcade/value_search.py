"""Learned value-guided tree search: contract, oracle and baseline (R-08).

Part 1 of R-08. This module writes down the study contract and the
independent oracle the later experiment is judged against. It does not
train a value estimator, it does not implement the value-only or hybrid
arms, and nothing here activates by default: the shipped tiers are
unchanged and pure UCT search remains the Grandmaster.

The question R-08 asks, in full: can a validated CNN value estimator,
trained on training trajectories and then frozen, prioritize MCTS
expansion or evaluate leaf states more efficiently than generic greedy
rollouts under an equal compute and latency budget? The comparison is
a three-way ablation, pure search against value-only against the
hybrid, on held-out samples, compute normalized, with negative
results retained. The hybrid is labeled a "trained-value-guided
search hybrid", never a purely trained Grandmaster and never an
untrained result.

Value definition (the contract every arm shares): the discounted
count of future food, ``sum_t gamma**t * [food eaten at step t]`` with
gamma 0.95, exactly the quantity the existing MCTS rollout already
accumulates (see ``narcade.mcts``). Death, a full-board win and the
step-limit timeout end the return; food eaten on the timeout step
still counts, matching the engine. A learned estimator is only
comparable to search if it predicts this quantity in these units, so
the manifest format below pins the units and gamma and refuses
anything else.

Compute normalization: one simulator call is one MCTS simulation
(selection, expansion and one rollout of at most
``FIXED_ROLLOUT_STEPS`` steps). Arms are compared at matched simulator
calls per decision and under the same wall-clock ceiling per decision
(the playable latency budget from R-07). Value evaluations are counted
separately in the ledger, because the hybrid spends them instead of
some rollouts and that trade is the point of the study; hiding them
inside the simulator count would flatter the hybrid.

Splits: training trajectories come from the train namespace only.
Validation indices 700-759 and test indices 4100-4159 are reserved
for this study in the split registry (``narcade.experiment_seeds``);
neither range was read by an earlier study. Part 1 reads only the
first few validation episodes, to capture the pure-search baseline.
The test range is reserved here and not read; part 2 reads it once,
after the value estimator is frozen, and no tuning touches it.

The oracle: ``oracle_action_values`` computes the exact optimal
discounted food return on a small state by exhaustive recursion over
actions, with food respawns averaged uniformly over the free cells
(the chance nodes the open-loop tree samples instead). It shares no
code with the MCTS rollout, so a fixture value that the oracle and a
hand computation agree on is an independent known answer for what a
value estimator should predict and for what search should prefer.
Exhaustive recursion is exponential, so the oracle is a fixture tool
for small boards and short horizons, not a player.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache

from .mcts import FIXED_ROLLOUT_STEPS, PLAYABLE_LATENCY_BUDGET_S
from .snake import DIRS, LEFT, RIGHT, STRAIGHT

STUDY_ID = "R-08"
HYBRID_LABEL = "trained-value-guided search hybrid"
ARMS = ("pure_search", "value_only", "hybrid")
VALUE_UNITS = "discounted future food count"
GAMMA = 0.95
ACTIONS = (STRAIGHT, LEFT, RIGHT)

# Simulation budgets per decision for the ablation. 40 and 80 are the
# budgets R-07 measured inside the playable latency budget on 12x12;
# 160 already exceeds that budget with rollouts alone, so it is not a
# budget the hybrid needs to win at to matter for the playable game.
SIMULATION_BUDGETS = (40, 80)
WALL_SECONDS_CEILING = PLAYABLE_LATENCY_BUDGET_S

# The CNN encoder asserts the 12x12 training board, so every arm plays
# 12x12. Episodes are capped at 300 steps for the baseline capture and
# the ablation alike; the cap is a truncation, recorded in every
# document, and the same cap applies to every arm.
BOARD = 12
EPISODE_MAX_STEPS = 300

TRAIN_NAMESPACE = "train"
VALIDATION_START = 700
VALIDATION_COUNT = 60
TEST_START = 4100
TEST_COUNT = 60
BASELINE_EPISODES = 6
BASELINE_SIMULATIONS = 40

VALUE_MANIFEST_KIND = "deeparcade-value-estimator-manifest"
VALUE_MANIFEST_SCHEMA_VERSION = 1
# Mirrors the encoder variant registry in narcade.models. The names
# are repeated here so contract validation does not need to import the
# torch-backed models module; a test pins the two sets equal.
ENCODER_VARIANTS = ("base", "tail", "age", "crop")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ValueSearchError(ValueError):
    """A contract, manifest, budget or document violation. Raised
    instead of silently accepting a comparison that is not matched, a
    manifest that is not frozen, or a document that does not
    recompute."""


# ---------------------------------------------------------------- state

@dataclass(frozen=True)
class SearchState:
    """One immutable board state, in the simulator's terms.

    ``body`` is tail-first, head last, as in ``SnakeEnv``. ``food`` is
    a cell or None for a won board. ``steps`` counts steps already
    taken and ``max_steps`` is the episode step limit, so the oracle
    and the search value food only while time remains.
    """

    width: int
    height: int
    body: tuple
    food: tuple | None
    heading: int
    steps: int = 0
    max_steps: int | None = None
    walls: frozenset = frozenset()

    def __post_init__(self):
        body = tuple(tuple(cell) for cell in self.body)
        object.__setattr__(self, "body", body)
        if self.food is not None:
            object.__setattr__(self, "food", tuple(self.food))
        object.__setattr__(self, "walls", frozenset(self.walls))
        if self.width <= 0 or self.height <= 0:
            raise ValueSearchError(
                f"board must be positive, got {self.width}x{self.height}")
        if not body:
            raise ValueSearchError("body must not be empty")
        if len(set(body)) != len(body):
            raise ValueSearchError(f"body cells must be unique, got {body}")
        for cell in body:
            if not self._inside(cell):
                raise ValueSearchError(f"body cell {cell} is off the board")
            if cell in self.walls:
                raise ValueSearchError(f"body cell {cell} is inside a wall")
        for tail, head in zip(body, body[1:]):
            if abs(tail[0] - head[0]) + abs(tail[1] - head[1]) != 1:
                raise ValueSearchError(
                    f"body must be contiguous, {tail} to {head} is not")
        if self.food is not None:
            if not self._inside(self.food):
                raise ValueSearchError(f"food {self.food} is off the board")
            if self.food in body:
                raise ValueSearchError(f"food {self.food} is on the body")
            if self.food in self.walls:
                raise ValueSearchError(f"food {self.food} is inside a wall")
        if self.heading not in (0, 1, 2, 3):
            raise ValueSearchError(f"heading must be 0-3, got {self.heading}")
        if self.steps < 0:
            raise ValueSearchError(f"steps must be >= 0, got {self.steps}")
        if self.max_steps is not None and self.max_steps <= 0:
            raise ValueSearchError(
                f"max_steps must be positive, got {self.max_steps}")

    def _inside(self, cell):
        return 0 <= cell[0] < self.height and 0 <= cell[1] < self.width

    @classmethod
    def from_env(cls, env, walls=frozenset()):
        """Snapshot a live ``SnakeEnv`` without mutating it."""
        return cls(
            width=env.width,
            height=env.height,
            body=tuple(env.body),
            food=env.food,
            heading=env.heading,
            steps=env.steps,
            max_steps=env.max_steps,
            walls=frozenset(walls),
        )


def fixture_states():
    """Named small states with hand-computable oracle values.

    Each state is small enough that the exact discounted return can be
    worked out by hand at a short horizon, which is what makes the
    oracle checkable rather than merely self-consistent.
    """
    return {
        # Food directly ahead: straight eats at step 0.
        "food_ahead": SearchState(
            width=5, height=5, body=((2, 0), (2, 1), (2, 2)),
            food=(2, 3), heading=1),
        # Food on the left: a left turn (heading right, left is up)
        # eats at step 0; straight and right do not.
        "food_left": SearchState(
            width=5, height=5, body=((2, 0), (2, 1), (2, 2)),
            food=(1, 2), heading=1),
        # Head at the right wall, food two cells above it: straight
        # dies, left then straight eats at step 1 (value gamma).
        "wall_ahead": SearchState(
            width=5, height=5, body=((2, 2), (2, 3), (2, 4)),
            food=(0, 4), heading=1),
        # Straight moves onto the vacating tail cell: legal, because
        # the tail leaves as the head arrives and the move does not
        # eat. Food is far, so short-horizon values are all zero and
        # the fixture pins legality, not appetite.
        "tail_vacates": SearchState(
            width=5, height=5,
            body=((2, 0), (1, 0), (1, 1), (1, 2), (2, 2), (2, 1)),
            food=(4, 4), heading=3),
    }


# ---------------------------------------------------------------- oracle

def _oracle_step(body, food, heading, walls, width, height, action):
    """One exact transition for the oracle.

    Returns a list of (probability, ate, successor) outcomes, where
    successor is (body, food, heading) or None when the episode ends
    (death or a full-board win). Food respawn is a chance node: every
    free cell is equally likely, as in the engine. Written from the
    game rules, not by calling the MCTS simulator, so the oracle stays
    an independent check on the search semantics.
    """
    if action == LEFT:
        heading = (heading + 3) % 4
    elif action == RIGHT:
        heading = (heading + 1) % 4
    dr, dc = DIRS[heading]
    head = (body[-1][0] + dr, body[-1][1] + dc)
    ate = food is not None and head == food
    occupied = set(body) if ate else set(body[1:])
    if not (0 <= head[0] < height and 0 <= head[1] < width) \
            or head in occupied or head in walls:
        return [(1.0, False, None)]
    new_body = body + (head,) if ate else body[1:] + (head,)
    if not ate:
        return [(1.0, False, (new_body, food, heading))]
    free = [(r, c) for r in range(height) for c in range(width)
            if (r, c) not in new_body and (r, c) not in walls]
    if not free:
        return [(1.0, True, None)]  # full-board win
    return [(1.0 / len(free), True, (new_body, cell, heading))
            for cell in free]


def oracle_action_values(state, horizon, gamma=GAMMA):
    """Exact optimal discounted food return per first action.

    ``Q(s, a) = E[ate + gamma * V(s')]`` over the food-respawn chance
    node, with ``V`` the optimal value over the remaining horizon.
    Death, win and timeout contribute nothing beyond food already
    eaten; food eaten on the final allowed step counts. The horizon
    is also bounded by the steps left before ``max_steps``.
    """
    if horizon < 0:
        raise ValueSearchError(f"horizon must be >= 0, got {horizon}")
    if not 0.0 < gamma <= 1.0:
        raise ValueSearchError(f"gamma must be in (0, 1], got {gamma}")
    if state.food is None or horizon == 0:
        return {action: 0.0 for action in ACTIONS}
    steps_left = horizon
    if state.max_steps is not None:
        steps_left = min(steps_left, state.max_steps - state.steps)
    if steps_left <= 0:
        return {action: 0.0 for action in ACTIONS}

    walls, width, height = state.walls, state.width, state.height

    @lru_cache(maxsize=None)
    def value(body, food, heading, remaining):
        if remaining == 0 or food is None:
            return 0.0
        return max(action_value(body, food, heading, remaining, action)
                   for action in ACTIONS)

    @lru_cache(maxsize=None)
    def action_value(body, food, heading, remaining, action):
        terms = []
        for prob, ate, successor in _oracle_step(
                body, food, heading, walls, width, height, action):
            immediate = 1.0 if ate else 0.0
            future = 0.0
            if successor is not None and remaining > 1:
                future = gamma * value(*successor, remaining - 1)
            terms.append(prob * (immediate + future))
        # fsum keeps a certain eat worth exactly 1.0 instead of
        # accumulating respawn-probability rounding.
        return math.fsum(terms)

    return {
        action: action_value(state.body, state.food, state.heading,
                             steps_left, action)
        for action in ACTIONS
    }


def oracle_value(state, horizon, gamma=GAMMA):
    """Exact optimal value: the best first action's return."""
    return max(oracle_action_values(state, horizon, gamma).values())


def oracle_best_actions(state, horizon, gamma=GAMMA, tol=1e-12):
    """Every first action within ``tol`` of the optimal value, in the
    fixed action order, so ties are reported rather than broken."""
    values = oracle_action_values(state, horizon, gamma)
    best = max(values.values())
    return tuple(a for a in ACTIONS if values[a] >= best - tol)


# ------------------------------------------------------- compute budgets

@dataclass(frozen=True)
class ComputeBudget:
    """The per-decision budget every arm is held to.

    ``simulator_calls`` counts MCTS simulations (one selection,
    expansion and rollout each). ``wall_seconds`` is the per-decision
    ceiling. Value evaluations are not in the budget because the arms
    spend them differently by design; they are counted in the ledger
    and reported, never hidden.
    """

    simulator_calls: int
    wall_seconds: float = WALL_SECONDS_CEILING
    rollout_steps: int = FIXED_ROLLOUT_STEPS

    def __post_init__(self):
        if not isinstance(self.simulator_calls, int) \
                or isinstance(self.simulator_calls, bool) \
                or self.simulator_calls <= 0:
            raise ValueSearchError(
                f"simulator_calls must be a positive int, "
                f"got {self.simulator_calls!r}")
        if not math.isfinite(self.wall_seconds) or self.wall_seconds <= 0:
            raise ValueSearchError(
                f"wall_seconds must be positive, got {self.wall_seconds!r}")
        if self.rollout_steps <= 0:
            raise ValueSearchError(
                f"rollout_steps must be positive, got {self.rollout_steps!r}")

    def as_dict(self):
        return {
            "simulator_calls": self.simulator_calls,
            "wall_seconds": self.wall_seconds,
            "rollout_steps": self.rollout_steps,
        }


def require_matched_budgets(budgets):
    """Refuse an ablation whose arms do not share one budget.

    ``budgets`` maps arm name to ``ComputeBudget``. Every arm in
    ``ARMS`` must be present and every budget must be equal; a missing
    arm or a larger budget for the hybrid is a contract violation,
    not a result.
    """
    missing = [arm for arm in ARMS if arm not in budgets]
    if missing:
        raise ValueSearchError(f"ablation is missing arms {missing}")
    extra = [arm for arm in budgets if arm not in ARMS]
    if extra:
        raise ValueSearchError(f"unknown ablation arms {extra}")
    reference = budgets[ARMS[0]]
    for arm in ARMS[1:]:
        if budgets[arm] != reference:
            raise ValueSearchError(
                f"unmatched budgets: {ARMS[0]} has {reference}, "
                f"{arm} has {budgets[arm]}")
    return reference


@dataclass
class ComputeLedger:
    """What one arm actually spent, counted as it spends it."""

    simulator_calls: int = 0
    value_evaluations: int = 0
    decisions: int = 0

    def record_decision(self, simulator_calls=0, value_evaluations=0):
        if simulator_calls < 0 or value_evaluations < 0:
            raise ValueSearchError("compute counts must not be negative")
        self.decisions += 1
        self.simulator_calls += simulator_calls
        self.value_evaluations += value_evaluations

    def check_decision(self, budget, simulator_calls, elapsed_seconds):
        """Refuse a single decision that overran its budget. Checked
        per decision, not on average, so one slow arm cannot hide
        behind fast ones."""
        if simulator_calls > budget.simulator_calls:
            raise ValueSearchError(
                f"decision used {simulator_calls} simulator calls, "
                f"budget is {budget.simulator_calls}")
        if elapsed_seconds > budget.wall_seconds:
            raise ValueSearchError(
                f"decision took {elapsed_seconds:.4f}s, ceiling is "
                f"{budget.wall_seconds:.4f}s")

    def as_dict(self):
        return {
            "decisions": self.decisions,
            "simulator_calls": self.simulator_calls,
            "value_evaluations": self.value_evaluations,
            "simulator_calls_per_decision": (
                self.simulator_calls / self.decisions
                if self.decisions else 0.0),
            "value_evaluations_per_decision": (
                self.value_evaluations / self.decisions
                if self.decisions else 0.0),
        }


# ------------------------------------------------------------- manifest

def validate_value_manifest(doc):
    """Validate a frozen value-estimator artifact manifest.

    The estimator is trained on training trajectories only, frozen
    before any held-out read, and predicts the contract value in the
    contract units. Anything else fails closed: a manifest that
    trained on validation or test, is not frozen, predicts a
    different quantity, or carries a placeholder hash is refused
    before it can enter the ablation.
    """
    if not isinstance(doc, dict):
        raise ValueSearchError("value manifest must be a JSON object")
    if doc.get("kind") != VALUE_MANIFEST_KIND:
        raise ValueSearchError(
            f"value manifest kind must be {VALUE_MANIFEST_KIND!r}, "
            f"got {doc.get('kind')!r}")
    if doc.get("schema_version") != VALUE_MANIFEST_SCHEMA_VERSION:
        raise ValueSearchError(
            f"unsupported value manifest schema_version "
            f"{doc.get('schema_version')!r}")
    if doc.get("label") != HYBRID_LABEL:
        raise ValueSearchError(
            f"value manifest label must be {HYBRID_LABEL!r}, "
            f"got {doc.get('label')!r}")
    if doc.get("frozen") is not True:
        raise ValueSearchError(
            "value estimator must be frozen before held-out evaluation")
    if doc.get("value_units") != VALUE_UNITS:
        raise ValueSearchError(
            f"value_units must be {VALUE_UNITS!r}, "
            f"got {doc.get('value_units')!r}")
    if doc.get("gamma") != GAMMA:
        raise ValueSearchError(
            f"gamma must be {GAMMA}, got {doc.get('gamma')!r}")
    if doc.get("encoder_variant") not in ENCODER_VARIANTS:
        raise ValueSearchError(
            f"encoder_variant must be one of {ENCODER_VARIANTS}, "
            f"got {doc.get('encoder_variant')!r}")
    if doc.get("board") != [BOARD, BOARD]:
        raise ValueSearchError(
            f"board must be [{BOARD}, {BOARD}], got {doc.get('board')!r}")
    for field_name in ("checkpoint_sha256", "training_data_sha256"):
        digest = doc.get(field_name)
        if not isinstance(digest, str) or not _SHA256_RE.match(digest) \
                or set(digest) == {"0"}:
            raise ValueSearchError(
                f"{field_name} must be a real SHA-256 hex digest, "
                f"got {digest!r}")
    training = doc.get("training")
    if not isinstance(training, dict):
        raise ValueSearchError("value manifest needs a training record")
    if training.get("namespace") != TRAIN_NAMESPACE:
        raise ValueSearchError(
            f"training namespace must be {TRAIN_NAMESPACE!r}, "
            f"got {training.get('namespace')!r}; validation and test "
            f"episodes never train the estimator")
    start, count = training.get("start"), training.get("count")
    if not isinstance(start, int) or isinstance(start, bool) or start < 0 \
            or not isinstance(count, int) or isinstance(count, bool) \
            or count <= 0:
        raise ValueSearchError(
            f"training start/count must be start >= 0 and count > 0, "
            f"got start={start!r} count={count!r}")
    return doc


# -------------------------------------------------------------- contract

def build_ablation_contract():
    """The R-08 source contract, as data.

    Part 1 records the contract and the pure-search baseline. The
    value-only and hybrid arms, the training run and the single test
    read belong to part 2; the contract says so in the document
    itself, so a reader of the baseline cannot mistake it for the
    ablation result.
    """
    return {
        "study": STUDY_ID,
        "label": HYBRID_LABEL,
        "question": (
            "Can a frozen CNN value estimator, trained on training "
            "trajectories, guide tree search more efficiently than "
            "greedy rollouts under matched simulator calls and a "
            "matched wall-clock ceiling?"
        ),
        "arms": list(ARMS),
        "arm_definitions": {
            "pure_search": (
                "UCT search with greedy rollouts, the shipped "
                "Grandmaster mechanics, no learned component."),
            "value_only": (
                "One-step lookahead over the three relative actions, "
                "scored by the frozen value estimator, no tree and "
                "no rollouts."),
            "hybrid": (
                "UCT search whose leaf evaluation (and, if the "
                "budget allows, expansion prior) comes from the "
                "frozen value estimator instead of a greedy rollout: "
                "a trained-value-guided search hybrid."),
        },
        "value_units": VALUE_UNITS,
        "gamma": GAMMA,
        "simulation_budgets": list(SIMULATION_BUDGETS),
        "wall_seconds_ceiling": WALL_SECONDS_CEILING,
        "rollout_steps": FIXED_ROLLOUT_STEPS,
        "board": [BOARD, BOARD],
        "episode_max_steps": EPISODE_MAX_STEPS,
        "splits": {
            "training_namespace": TRAIN_NAMESPACE,
            "validation": {"start": VALIDATION_START,
                           "count": VALIDATION_COUNT},
            "test": {"start": TEST_START, "count": TEST_COUNT},
        },
        "compute_normalization": (
            "Arms share simulator calls per decision and the "
            "wall-clock ceiling per decision. Value evaluations are "
            "counted and reported separately in the compute ledger."
        ),
        "negative_results_retained": True,
        "browser_inference": (
            "Only after an approved integration; no browser change "
            "is part of this study until then."
        ),
        "status": {
            "part": 1,
            "baseline_captured": True,
            "value_estimator_trained": False,
            "value_only_run": False,
            "hybrid_run": False,
            "test_read": False,
            "performance_promotion": False,
        },
    }


def validate_ablation_contract(doc):
    """Refuse a contract document that drifts from the study design:
    a renamed hybrid, a dropped arm, a moved split, a test read
    claimed in part 1, or a promotion the baseline cannot support."""
    expected = build_ablation_contract()
    if doc != expected:
        differing = sorted(
            key for key in set(doc) | set(expected)
            if doc.get(key) != expected.get(key))
        raise ValueSearchError(
            f"ablation contract differs from the R-08 design in "
            f"{differing}")
    return doc


# -------------------------------------------------------------- baseline

def percentile(values, q):
    """q-th percentile, nearest-rank style, matching the R-07
    benchmark: sorted ascending, index min(n - 1, int(q * n))."""
    if not values:
        raise ValueSearchError("percentile of an empty list is undefined")
    if not 0.0 <= q <= 1.0:
        raise ValueSearchError(f"percentile q must be in [0, 1], got {q!r}")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def summarize_baseline_rows(rows):
    """Recompute the baseline summary from stored per-episode rows."""
    if not rows:
        raise ValueSearchError("baseline document has no episode rows")
    latencies = [seconds for row in rows
                 for seconds in row["decision_seconds"]]
    return {
        "episodes": len(rows),
        "mean_score": sum(row["score"] for row in rows) / len(rows),
        "mean_steps": sum(row["steps"] for row in rows) / len(rows),
        "total_simulator_calls": sum(
            row["simulator_calls"] for row in rows),
        "decisions": sum(row["decisions"] for row in rows),
        "p50_decision_seconds": percentile(latencies, 0.5),
        "p95_decision_seconds": percentile(latencies, 0.95),
        "meets_wall_ceiling": (
            percentile(latencies, 0.95) <= WALL_SECONDS_CEILING),
    }


BASELINE_SCHEMA_VERSION = 1


def build_baseline_document(rows, *, simulations=BASELINE_SIMULATIONS,
                            code_commit=None, platform_name=None):
    """Assemble the part 1 baseline document from measured rows.

    Rows come from ``scripts/r08_value_search_baseline.py``: one row
    per validation episode, played by pure UCT search from the
    constructor opening with a fresh player per episode.
    """
    doc = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "study": STUDY_ID,
        "arm": "pure_search",
        "contract": build_ablation_contract(),
        "config": {
            "board": [BOARD, BOARD],
            "episode_max_steps": EPISODE_MAX_STEPS,
            "simulations_per_decision": simulations,
            "rollout": "greedy",
            "rollout_steps": FIXED_ROLLOUT_STEPS,
            "namespace": "validation",
            "validation_start": VALIDATION_START,
            "episodes": len(rows),
        },
        "rows": rows,
        "summary": summarize_baseline_rows(rows),
        "code_commit": code_commit,
        "platform": platform_name,
        "notes": (
            "Pure-search baseline only. The value-only and hybrid "
            "arms are not run in part 1, no value estimator is "
            "trained here, the reserved test range is not read, and "
            "no performance promotion follows from this document."
        ),
    }
    validate_baseline_document(doc)
    return doc


def validate_baseline_document(doc):
    """Recompute a baseline document from its rows and refuse drift.

    Every stored summary value must recompute from the rows, the rows
    must be the declared validation episodes in order, each row's
    simulator calls must equal decisions times the per-decision
    budget, and the embedded contract must be the R-08 contract.
    Timings are checked for shape and consistency with the stored
    percentiles, not re-measured.
    """
    if not isinstance(doc, dict):
        raise ValueSearchError("baseline document must be a JSON object")
    if doc.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueSearchError(
            f"unsupported baseline schema_version "
            f"{doc.get('schema_version')!r}")
    if doc.get("study") != STUDY_ID or doc.get("arm") != "pure_search":
        raise ValueSearchError(
            "baseline document must be the R-08 pure_search arm")
    validate_ablation_contract(doc.get("contract") or {})
    config = doc.get("config") or {}
    expected_config = {
        "board": [BOARD, BOARD],
        "episode_max_steps": EPISODE_MAX_STEPS,
        "rollout": "greedy",
        "rollout_steps": FIXED_ROLLOUT_STEPS,
        "namespace": "validation",
        "validation_start": VALIDATION_START,
    }
    for key, expected in expected_config.items():
        if config.get(key) != expected:
            raise ValueSearchError(
                f"baseline config {key} must be {expected!r}, "
                f"got {config.get(key)!r}")
    simulations = config.get("simulations_per_decision")
    if simulations not in SIMULATION_BUDGETS:
        raise ValueSearchError(
            f"simulations_per_decision must be one of "
            f"{SIMULATION_BUDGETS}, got {simulations!r}")
    rows = doc.get("rows") or []
    if config.get("episodes") != len(rows) or not rows:
        raise ValueSearchError(
            "baseline config episodes must match the stored rows")
    for offset, row in enumerate(rows):
        if row.get("index") != VALIDATION_START + offset:
            raise ValueSearchError(
                f"baseline row {offset} must be validation index "
                f"{VALIDATION_START + offset}, got {row.get('index')!r}")
        if row.get("decisions") != row.get("steps"):
            raise ValueSearchError(
                f"baseline row {offset}: decisions "
                f"{row.get('decisions')!r} != steps {row.get('steps')!r}")
        if row.get("simulator_calls") != row["decisions"] * simulations:
            raise ValueSearchError(
                f"baseline row {offset}: simulator_calls "
                f"{row.get('simulator_calls')!r} != decisions * "
                f"{simulations}")
        if len(row.get("decision_seconds") or []) != row["decisions"]:
            raise ValueSearchError(
                f"baseline row {offset}: decision_seconds must hold "
                f"one timing per decision")
        if row.get("score", -1) < 0 or row.get("steps", 0) <= 0:
            raise ValueSearchError(
                f"baseline row {offset}: score and steps must be "
                f"a played episode")
        if row["steps"] > EPISODE_MAX_STEPS:
            raise ValueSearchError(
                f"baseline row {offset}: steps exceed the episode cap")
    summary = summarize_baseline_rows(rows)
    stored = doc.get("summary") or {}
    for key, expected in summary.items():
        actual = stored.get(key)
        if isinstance(expected, float):
            if actual is None or abs(actual - expected) > 1e-12:
                raise ValueSearchError(
                    f"baseline summary {key} is {actual!r}, "
                    f"recomputes to {expected!r}")
        elif actual != expected:
            raise ValueSearchError(
                f"baseline summary {key} is {actual!r}, "
                f"recomputes to {expected!r}")
    return doc
