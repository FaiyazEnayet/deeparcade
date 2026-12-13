"""Cause-specific failure labels over recorded episodes (R-06).

Score says how much food a policy collected; it does not say how the
episode ended. This module records an episode as a versioned trace of
states and actions, then labels the trace with deterministic
definitions so two model versions can be compared on score alongside
terminal risk: wall collision, self-trap, food pursuit into space too
small for the body, timeout, late-length saturation, oscillatory
loops, and body-tail timing.

This is a diagnostic labeler over recorded states. It contains no
move rules and no policy reads it: nothing here changes how any tier
plays. The auxiliary terminal-risk head at the bottom is trained and
measured separately from every policy for the same reason; it
predicts death within a fixed horizon from state features and is
never wired into a policy.

Definitions (all deterministic functions of the trace):

- Escape volume of a state: the number of free cells reachable from
  the head by flood fill, with body cells blocked except the tail
  cell, which vacates on the next non-eating move, and obstacle cells
  blocked. Low escape means escape volume is smaller than the body
  length: the reachable space cannot hold the snake.
- ``wall``: the fatal move left the board or entered an obstacle.
- ``self_trap``: the fatal move entered the body and the final state
  was already trapped, meaning every relative move was lethal or the
  escape volume was low. A body death with a surviving move available
  and room to use it is ``self_collision`` instead.
- ``food_pursuit_low_escape``: within the last five transitions
  before a death, a move brought the head closer to the food (or ate
  it) and the resulting state had low escape volume.
- ``timeout``: the episode reached the step limit alive.
- ``late_length_saturation``: the final body length covered at least
  a quarter of the board cells.
- ``oscillatory_loop``: the same (head, heading, food, length,
  score) configuration occurred at least three times in one episode,
  so the snake revisited a configuration without progress.
- ``body_tail_timing``: the fatal move entered a body segment at
  index 1 or 2 (tail-first), a segment that would have vacated
  within two or three non-eating moves. Surviving moves into the
  vacating tail cell are counted separately as tail-timing escapes.

The primary cause is one of ``win``, ``timeout``, ``wall``,
``self_trap``, or ``self_collision``. The remaining labels are
contributing labels and can co-occur with any primary cause.
"""

from __future__ import annotations

import statistics
from collections import Counter, deque

from .snake import DIRS, LEFT, RIGHT, STRAIGHT

TRACE_SCHEMA_VERSION = 1

PRIMARY_CAUSES = ("win", "timeout", "wall", "self_trap", "self_collision")
CONTRIBUTING_LABELS = (
    "food_pursuit_low_escape",
    "late_length_saturation",
    "oscillatory_loop",
    "body_tail_timing",
    "obstacle_collision",
)
ALL_LABELS = PRIMARY_CAUSES + CONTRIBUTING_LABELS

# A death is attributed to food pursuit only when the low-escape
# approach happened this close to the end; earlier low-escape steps
# are reported as a rate, not as a cause.
FOOD_PURSUIT_WINDOW = 5
# Final length at or above this fraction of the board is saturation.
SATURATION_FRACTION = 0.25
# Repetitions of one configuration that count as an oscillatory loop.
LOOP_MIN_REPEATS = 3
# Fatal segment indices (tail-first) that count as tail timing: the
# segment would have vacated within index + 1 non-eating moves.
TAIL_TIMING_MAX_INDEX = 2
# Horizon for the auxiliary terminal-risk head, in steps.
RISK_HEAD_HORIZON = 10


def _cell(value):
    return (int(value[0]), int(value[1]))


def record_episode(policy_fn, env, episode_label, model_id):
    """Play one episode from the environment's current opening and
    return its trace. The environment is played as-is, exactly like
    keyed evaluation: the constructor opening is the episode opening
    and no extra reset draw is consumed."""
    steps = []
    done = False
    info = {}
    while not done:
        snapshot = {
            "body": [[r, c] for r, c in env.body],
            "heading": env.heading,
            "food": list(env.food) if env.food is not None else None,
            "score": env.score,
        }
        action = policy_fn(env)
        _, _, done, info = env.step(action)
        snapshot["action"] = int(action)
        snapshot["done"] = bool(done)
        snapshot["reason"] = info.get("reason") if done else None
        steps.append(snapshot)
    trace = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "episode": episode_label,
        "model_id": model_id,
        "width": env.width,
        "height": env.height,
        "obstacles": sorted([list(cell) for cell in env.obstacles]),
        "steps": steps,
        "outcome": info.get("reason", "?"),
        "score": env.score,
        "final_length": len(env.body),
    }
    validate_trace(trace)
    return trace


def validate_trace(trace):
    """Reject a malformed trace instead of labeling it. Raises
    ValueError naming the first inconsistency found."""
    if trace.get("schema_version") != TRACE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported trace schema {trace.get('schema_version')!r}")
    width, height = trace["width"], trace["height"]
    obstacles = {_cell(cell) for cell in trace.get("obstacles", [])}
    steps = trace["steps"]
    if not steps:
        raise ValueError("trace has no steps")
    previous_score = None
    for i, step in enumerate(steps):
        body = [_cell(cell) for cell in step["body"]]
        if len(body) < 3 or len(set(body)) != len(body):
            raise ValueError(f"step {i}: body must have unique cells")
        for cell in body:
            if not (0 <= cell[0] < height and 0 <= cell[1] < width):
                raise ValueError(f"step {i}: body cell {cell} off board")
            if cell in obstacles:
                raise ValueError(f"step {i}: body cell {cell} on obstacle")
        for a, b in zip(body, body[1:]):
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
                raise ValueError(f"step {i}: body is not contiguous")
        if step["heading"] not in (0, 1, 2, 3):
            raise ValueError(f"step {i}: bad heading {step['heading']!r}")
        if step["action"] not in (STRAIGHT, LEFT, RIGHT):
            raise ValueError(f"step {i}: bad action {step['action']!r}")
        food = step["food"]
        if food is not None:
            food = _cell(food)
            if not (0 <= food[0] < height and 0 <= food[1] < width):
                raise ValueError(f"step {i}: food {food} off board")
            if food in body or food in obstacles:
                raise ValueError(f"step {i}: food on body or obstacle")
        if previous_score is not None and step["score"] < previous_score:
            raise ValueError(f"step {i}: score decreased")
        previous_score = step["score"]
        if step["done"] and i != len(steps) - 1:
            raise ValueError(f"step {i}: done before the final step")
        if not step["done"] and step["reason"] is not None:
            raise ValueError(f"step {i}: reason on a non-terminal step")
    last = steps[-1]
    if not last["done"]:
        raise ValueError("trace does not end in a terminal step")
    if trace["outcome"] != last["reason"]:
        raise ValueError("trace outcome disagrees with the final step")
    if trace["outcome"] not in ("death", "win", "timeout"):
        raise ValueError(f"unknown outcome {trace['outcome']!r}")
    return trace


def escape_volume(body, width, height, obstacles=(), cap=None):
    """Free cells reachable from the head, tail cell treated as free.

    Body cells other than the tail and obstacle cells block the flood
    fill. The head cell itself is not counted, so a head with every
    neighbor blocked has escape volume 0 and an open board returns
    every free cell the head can reach. With ``cap`` the count stops
    at the cap, which is all a low-escape comparison needs."""
    body = [_cell(cell) for cell in body]
    # Blocked: every segment except the vacating tail and the head
    # itself, which is the flood-fill source.
    blocked = set(body[1:-1]) | {_cell(cell) for cell in obstacles}
    head = body[-1]
    seen = {head}
    queue = deque([head])
    reached = 0
    while queue:
        r, c = queue.popleft()
        for dr, dc in DIRS:
            cell = (r + dr, c + dc)
            if cell in seen or cell in blocked:
                continue
            if not (0 <= cell[0] < height and 0 <= cell[1] < width):
                continue
            seen.add(cell)
            reached += 1
            if cap is not None and reached >= cap:
                return reached
            queue.append(cell)
    return reached


def _attempted_cell(step):
    heading = step["heading"]
    if step["action"] == LEFT:
        heading = (heading + 3) % 4
    elif step["action"] == RIGHT:
        heading = (heading + 1) % 4
    head = _cell(step["body"][-1])
    dr, dc = DIRS[heading]
    return (head[0] + dr, head[1] + dc)


def _lethal_moves(step, width, height, obstacles):
    """Relative actions that would kill from this state, under the
    environment's own collision rule: the tail vacates unless the
    move eats, and food never sits on the body, so a move into the
    tail cell always survives."""
    body = [_cell(cell) for cell in step["body"]]
    food = _cell(step["food"]) if step["food"] is not None else None
    lethal = []
    for action in (STRAIGHT, LEFT, RIGHT):
        probe = dict(step, action=action)
        cell = _attempted_cell(probe)
        if not (0 <= cell[0] < height and 0 <= cell[1] < width):
            lethal.append(action)
        elif cell in obstacles:
            lethal.append(action)
        elif cell in body and not (cell == body[0] and cell != food):
            lethal.append(action)
    return lethal


def _manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def label_trace(trace):
    """Deterministic cause labels and survival metrics for one trace."""
    validate_trace(trace)
    width, height = trace["width"], trace["height"]
    obstacles = {_cell(cell) for cell in trace.get("obstacles", [])}
    steps = trace["steps"]
    outcome = trace["outcome"]
    final = steps[-1]
    final_body = [_cell(cell) for cell in final["body"]]
    final_length = trace["final_length"]
    final_escape = escape_volume(final_body, width, height, obstacles)

    # Capped at the body length: the labels only compare escape
    # volume against length, and the exact final volume above is the
    # one reported as a metric.
    escapes = [
        escape_volume(step["body"], width, height, obstacles,
                      cap=len(step["body"]))
        for step in steps
    ]
    low_escape_steps = sum(
        1 for step, volume in zip(steps, escapes)
        if volume < len(step["body"]))

    # Transitions: where the head went, whether it approached food,
    # and whether it used the vacating tail cell.
    tail_timing_escapes = 0
    food_pursuit_low_escape_steps = 0
    last_food_pursuit_step = None
    for i, step in enumerate(steps):
        body = [_cell(cell) for cell in step["body"]]
        target = _attempted_cell(step)
        survived = not (step["done"] and outcome == "death")
        if survived and target == body[0]:
            tail_timing_escapes += 1
        food = _cell(step["food"]) if step["food"] is not None else None
        if food is None:
            continue
        approached = _manhattan(target, food) < _manhattan(body[-1], food)
        ate = target == food
        if not (approached or ate):
            continue
        if i + 1 < len(steps):
            next_length = len(steps[i + 1]["body"])
            next_escape = escapes[i + 1]
        else:
            next_length = final_length
            next_escape = final_escape
        if next_escape < next_length:
            food_pursuit_low_escape_steps += 1
            last_food_pursuit_step = i

    configurations = Counter(
        (_cell(step["body"][-1]), step["heading"],
         _cell(step["food"]) if step["food"] is not None else None,
         len(step["body"]), step["score"])
        for step in steps)
    max_configuration_repeats = max(configurations.values())

    labels = []
    fatal_segment_index = None
    if outcome == "win":
        primary = "win"
    elif outcome == "timeout":
        primary = "timeout"
    else:
        target = _attempted_cell(final)
        if not (0 <= target[0] < height and 0 <= target[1] < width):
            primary = "wall"
        elif target in obstacles:
            primary = "wall"
            labels.append("obstacle_collision")
        elif target in final_body:
            fatal_segment_index = final_body.index(target)
            trapped = (
                len(_lethal_moves(final, width, height, obstacles)) == 3
                or final_escape < len(final_body))
            primary = "self_trap" if trapped else "self_collision"
            if fatal_segment_index <= TAIL_TIMING_MAX_INDEX:
                labels.append("body_tail_timing")
        else:  # pragma: no cover - validate_trace plus env rules
            raise ValueError("death step has no lethal target cell")
        if last_food_pursuit_step is not None and \
                last_food_pursuit_step > len(steps) - 1 - FOOD_PURSUIT_WINDOW:
            labels.append("food_pursuit_low_escape")

    saturation_ratio = final_length / (width * height)
    if saturation_ratio >= SATURATION_FRACTION:
        labels.append("late_length_saturation")
    if max_configuration_repeats >= LOOP_MIN_REPEATS:
        labels.append("oscillatory_loop")

    ordered = [label for label in CONTRIBUTING_LABELS if label in labels]
    return {
        "episode": trace["episode"],
        "model_id": trace["model_id"],
        "primary_cause": primary,
        "labels": ordered,
        "score": trace["score"],
        "steps": len(steps),
        "final_length": final_length,
        "saturation_ratio": round(saturation_ratio, 4),
        "final_escape_volume": final_escape,
        "final_escape_ratio": round(
            final_escape / max(1, len(final_body)), 4),
        "low_escape_step_fraction": round(
            low_escape_steps / len(steps), 4),
        "food_pursuit_low_escape_steps": food_pursuit_low_escape_steps,
        "tail_timing_escapes": tail_timing_escapes,
        "fatal_segment_index": fatal_segment_index,
        "max_configuration_repeats": max_configuration_repeats,
    }


def summarize_labels(rows):
    """Score alongside terminal-risk metrics for one model version.

    Every rate is over the same episodes as the score statistics, so
    a higher score bought with more self-traps or more loops reads
    that way in one row."""
    if not rows:
        raise ValueError("cannot summarize zero labeled episodes")
    n = len(rows)
    primary = Counter(row["primary_cause"] for row in rows)
    contributing = Counter(
        label for row in rows for label in row["labels"])
    scores = [row["score"] for row in rows]
    return {
        "episodes": n,
        "mean_score": round(statistics.fmean(scores), 4),
        "median_score": statistics.median(scores),
        "mean_steps": round(
            statistics.fmean(row["steps"] for row in rows), 2),
        "death_rate": round(
            sum(primary[c] for c in ("wall", "self_trap",
                                     "self_collision")) / n, 4),
        "timeout_rate": round(primary["timeout"] / n, 4),
        "win_rate": round(primary["win"] / n, 4),
        "primary_cause_rates": {
            cause: round(primary[cause] / n, 4)
            for cause in PRIMARY_CAUSES
        },
        "label_rates": {
            label: round(contributing[label] / n, 4)
            for label in CONTRIBUTING_LABELS
        },
        "mean_low_escape_step_fraction": round(statistics.fmean(
            row["low_escape_step_fraction"] for row in rows), 4),
        "mean_final_escape_ratio": round(statistics.fmean(
            row["final_escape_ratio"] for row in rows), 4),
        "mean_saturation_ratio": round(statistics.fmean(
            row["saturation_ratio"] for row in rows), 4),
        "tail_timing_escapes_per_episode": round(statistics.fmean(
            row["tail_timing_escapes"] for row in rows), 4),
    }


# --- Auxiliary terminal-risk head (separately measured) ---

RISK_FEATURE_NAMES = (
    "escape_ratio_capped",
    "length_ratio",
    "lethal_move_fraction",
    "food_distance_ratio",
    "tail_distance_ratio",
    "wall_distance_ratio",
    "neighbor_blocked_fraction",
)


def risk_features(step, width, height, obstacles=()):
    """State features for the auxiliary head, all in [0, 1] or capped
    there. Escape ratio is capped at 2 before scaling so a wide-open
    board does not dominate the fit."""
    body = [_cell(cell) for cell in step["body"]]
    head = body[-1]
    obstacles = {_cell(cell) for cell in obstacles}
    volume = escape_volume(body, width, height, obstacles,
                           cap=2 * len(body))
    span = max(1, width + height - 2)
    food = _cell(step["food"]) if step["food"] is not None else head
    wall_distance = min(head[0], head[1], height - 1 - head[0],
                        width - 1 - head[1])
    body_cells = set(body)
    blocked_neighbors = sum(
        1 for dr in (-1, 0, 1) for dc in (-1, 0, 1)
        if (dr, dc) != (0, 0) and (
            not (0 <= head[0] + dr < height
                 and 0 <= head[1] + dc < width)
            or (head[0] + dr, head[1] + dc) in body_cells
            or (head[0] + dr, head[1] + dc) in obstacles))
    return [
        min(volume / max(1, len(body)), 2.0) / 2.0,
        len(body) / (width * height),
        len(_lethal_moves(step, width, height, obstacles)) / 3.0,
        _manhattan(head, food) / span,
        _manhattan(head, body[0]) / span,
        wall_distance / max(1, min(width, height) // 2),
        blocked_neighbors / 8.0,
    ]


def risk_dataset(traces, horizon=RISK_HEAD_HORIZON):
    """(features, labels) for death within ``horizon`` steps.

    A step is positive when the episode ends in death at most
    ``horizon`` steps later. Steps within the horizon of a win or
    timeout ending are censored and excluded, since death after the
    ending is unobserved; the fatal step itself is included, as the
    state before the fatal action is exactly what a risk head would
    score."""
    features, labels = [], []
    for trace in traces:
        validate_trace(trace)
        steps = trace["steps"]
        terminal = len(steps) - 1
        for i, step in enumerate(steps):
            steps_to_end = terminal - i
            if trace["outcome"] == "death":
                label = 1 if steps_to_end <= horizon else 0
            elif steps_to_end <= horizon:
                continue
            else:
                label = 0
            features.append(risk_features(
                step, trace["width"], trace["height"],
                trace.get("obstacles", ())))
            labels.append(label)
    return features, labels


def _sigmoid(values):
    import numpy as np

    return 1.0 / (1.0 + np.exp(-np.clip(values, -60.0, 60.0)))


def train_risk_head(features, labels, epochs=300, lr=0.5, l2=1e-3):
    """Deterministic logistic regression by full-batch gradient
    descent. Fixed initialization at zero, fixed epoch count, feature
    standardization from the training rows only, so the same traces
    always produce the same head."""
    import numpy as np

    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(RISK_FEATURE_NAMES):
        raise ValueError("feature rows must match RISK_FEATURE_NAMES")
    if len(y) == 0 or y.min() == y.max():
        raise ValueError("risk head needs both classes present")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    z = (x - mean) / scale
    weights = np.zeros(x.shape[1])
    bias = 0.0
    for _ in range(epochs):
        error = _sigmoid(z @ weights + bias) - y
        grad_w = z.T @ error / len(y) + l2 * weights
        grad_b = error.mean()
        weights -= lr * grad_w
        bias -= lr * grad_b
    return {
        "feature_names": list(RISK_FEATURE_NAMES),
        "mean": [round(float(v), 6) for v in mean],
        "scale": [round(float(v), 6) for v in scale],
        "weights": [round(float(v), 6) for v in weights],
        "bias": round(float(bias), 6),
        "horizon": RISK_HEAD_HORIZON,
        "training_rows": int(len(y)),
        "training_prevalence": round(float(y.mean()), 4),
    }


def risk_head_predict(head, features):
    import numpy as np

    x = np.asarray(features, dtype=np.float64)
    z = (x - np.asarray(head["mean"])) / np.asarray(head["scale"])
    return _sigmoid(z @ np.asarray(head["weights"]) + head["bias"])


def auc_score(labels, scores):
    """Rank AUC with ties counted as half, computed exactly by
    average ranks: AUC = (sum of positive ranks - P(P+1)/2) / (P*N)."""
    pairs = sorted(zip(scores, labels), key=lambda pair: pair[0])
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs both classes present")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        average_rank = (i + 1 + j) / 2.0  # ranks i+1 .. j, 1-based
        rank_sum += average_rank * sum(
            1 for k in range(i, j) if pairs[k][1] == 1)
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def evaluate_risk_head(head, features, labels):
    """Held-out metrics for the head next to two references: the
    constant training prevalence and a single-feature escape-volume
    ranking. AUC measures ranking, Brier score measures calibration;
    both are reported because a head can rank well and still be
    badly calibrated."""
    import numpy as np

    y = np.asarray(labels, dtype=np.float64)
    predicted = risk_head_predict(head, features)
    prevalence = head["training_prevalence"]
    escape_ranking = [-row[0] for row in features]
    return {
        "rows": int(len(y)),
        "prevalence": round(float(y.mean()), 4),
        "auc": round(auc_score(labels, list(predicted)), 4),
        "brier": round(float(np.mean((predicted - y) ** 2)), 4),
        "base_rate_brier": round(
            float(np.mean((prevalence - y) ** 2)), 4),
        "escape_only_auc": round(auc_score(labels, escape_ranking), 4),
    }


def label_definitions():
    """The deterministic definitions, as data, for study documents."""
    return {
        "escape_volume": (
            "free cells reachable from the head by flood fill, body "
            "blocked except the vacating tail cell, obstacles blocked"
        ),
        "low_escape": "escape volume smaller than the body length",
        "wall": "fatal move left the board or entered an obstacle",
        "self_trap": (
            "fatal move entered the body from a state where every "
            "relative move was lethal or escape volume was low"
        ),
        "self_collision": (
            "fatal move entered the body with a surviving move and "
            "non-low escape volume available"
        ),
        "food_pursuit_low_escape": (
            f"within the last {FOOD_PURSUIT_WINDOW} transitions before "
            "death, a move approached or ate the food and the "
            "resulting state had low escape volume"
        ),
        "timeout": "episode reached the step limit alive",
        "late_length_saturation": (
            f"final length at least {SATURATION_FRACTION} of board cells"
        ),
        "oscillatory_loop": (
            "same (head, heading, food, length, score) configuration "
            f"at least {LOOP_MIN_REPEATS} times in one episode"
        ),
        "body_tail_timing": (
            f"fatal move entered a body segment at tail-first index "
            f"at most {TAIL_TIMING_MAX_INDEX}, which would have "
            "vacated within index + 1 non-eating moves"
        ),
        "risk_head": (
            f"auxiliary logistic head predicting death within "
            f"{RISK_HEAD_HORIZON} steps from state features, trained "
            "and measured separately from every policy"
        ),
    }


def check_no_safety_claim(document):
    """Guard the acceptance rule in code: a study document may report
    measured terminal risk, but it must not claim a policy is safe.
    Raises ValueError if a conclusion does."""
    conclusions = document.get("conclusions", [])
    if isinstance(conclusions, str):
        conclusions = [conclusions]
    for text in conclusions:
        lowered = text.lower()
        if "is safe" in lowered or "safe policy" in lowered \
                or "guaranteed" in lowered:
            raise ValueError(
                f"unsupported safety claim in conclusion: {text!r}")
    return document


__all__ = [
    "ALL_LABELS",
    "CONTRIBUTING_LABELS",
    "PRIMARY_CAUSES",
    "RISK_FEATURE_NAMES",
    "RISK_HEAD_HORIZON",
    "TRACE_SCHEMA_VERSION",
    "auc_score",
    "check_no_safety_claim",
    "escape_volume",
    "evaluate_risk_head",
    "label_definitions",
    "label_trace",
    "record_episode",
    "risk_dataset",
    "risk_features",
    "risk_head_predict",
    "summarize_labels",
    "train_risk_head",
    "validate_trace",
]
