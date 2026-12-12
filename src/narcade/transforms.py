"""Geometric transforms and egocentric observations (Stage 3 R-02).

Snake actions are relative (straight, left, right), so the game has
exact geometric symmetry. Rotating the whole board, heading included,
leaves every relative action label unchanged. Mirroring the board
left-right swaps left and right while straight stays straight. This
module makes that algebra explicit and testable, and builds the
egocentric observation the symmetry suggests: a heading-aligned local
tensor (the board rotated so the heading points up, cropped around
the head) plus a global summary that carries what the crop drops,
such as a far-away food cell. The R-01 study showed a plain
head-centred crop, which keeps the absolute heading and drops far
cells with nothing in their place, scores far below the full board;
the heading alignment and the summary are the two pieces that crop
was missing.

Nothing here is active by default. The shipped encoders in
``narcade.models`` are unchanged; these transforms and encodings are
study inputs until a measured result earns them a place in a policy.

One boundary is worth stating plainly: food respawn after an eating
step is an RNG draw over free cells, not a geometric operation, so
trajectory consistency holds step for step on non-eating and death
steps, and the eating step itself matches in body, heading, score
and reward while the new food cell is a fresh draw in both frames.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from narcade.snake import DIRS, LEFT, RIGHT, STRAIGHT, SnakeEnv

# Egocentric local window side; the head sits at its centre.
EGOCENTRIC_WINDOW = 9
# Global summary width; see global_summary for the layout.
GLOBAL_SUMMARY_DIM = 10

AUGMENTATION_MODES = ("none", "rotation", "reflection", "dihedral")


@dataclass(frozen=True)
class GeometricState:
    """An immutable Snake position: ordered body, heading, food.

    ``body`` is tail-first, head last, as stored on SnakeEnv. ``food``
    is a cell or None on a filled board. Transforms return new
    states; the original is never mutated, which is what makes
    augmentation over a stored transition safe.
    """

    body: tuple
    heading: int
    food: tuple | None
    width: int = 12
    height: int = 12

    def __post_init__(self):
        body = tuple(tuple(cell) for cell in self.body)
        object.__setattr__(self, "body", body)
        if self.food is not None:
            object.__setattr__(self, "food", tuple(self.food))
        if not body:
            raise ValueError("body must hold at least the head cell")
        if self.heading not in (0, 1, 2, 3):
            raise ValueError(f"heading must be 0..3, got {self.heading!r}")
        for r, c in body:
            if not (0 <= r < self.height and 0 <= c < self.width):
                raise ValueError(f"body cell {(r, c)} is off the board")
        if self.food is not None:
            r, c = self.food
            if not (0 <= r < self.height and 0 <= c < self.width):
                raise ValueError(f"food cell {self.food} is off the board")


def state_from_env(env):
    """Snapshot an environment as a GeometricState."""
    return GeometricState(
        body=tuple(env.body), heading=env.heading, food=env.food,
        width=env.width, height=env.height)


def state_to_env(state, seed=None):
    """Build an environment holding exactly this state.

    The constructor opening is overwritten, so the seed only governs
    later food respawns. Score and step count start at zero.
    """
    env = SnakeEnv(width=state.width, height=state.height, seed=seed)
    env.body = deque(state.body)
    env.heading = state.heading
    env.food = state.food
    env.score = 0
    env.steps = 0
    env.done = False
    return env


def _rotate_cell_cw(cell, height):
    r, c = cell
    return (c, height - 1 - r)


def _rotate_state_cw(state):
    return GeometricState(
        body=tuple(_rotate_cell_cw(cell, state.height)
                   for cell in state.body),
        heading=(state.heading + 1) % 4,
        food=None if state.food is None
        else _rotate_cell_cw(state.food, state.height),
        width=state.height, height=state.width)


def _reflect_state_lr(state):
    """Mirror left-right: column c becomes width - 1 - c.

    Headings mirror with the board: up stays up, right becomes left,
    down stays down, left becomes right, which is (-heading) mod 4.
    """
    def mirror(cell):
        r, c = cell
        return (r, state.width - 1 - c)

    return GeometricState(
        body=tuple(mirror(cell) for cell in state.body),
        heading=(-state.heading) % 4,
        food=None if state.food is None else mirror(state.food),
        width=state.width, height=state.height)


def transform_state(state, quarter_turns=0, reflect=False):
    """Rotate ``quarter_turns`` clockwise, then optionally mirror.

    Body order, food placement and occupancy travel with the cells,
    so the vacancy schedule and every count derived from them are
    preserved exactly. The transform is reversible: see
    inverse_transform_state.
    """
    out = state
    for _ in range(quarter_turns % 4):
        out = _rotate_state_cw(out)
    if reflect:
        out = _reflect_state_lr(out)
    return out


def inverse_transform_state(state, quarter_turns=0, reflect=False):
    """Undo transform_state with the same parameters.

    A pure rotation inverts by rotating back. A reflected transform
    is its own inverse: mirroring, rotating and mirroring again
    reverses the rotation, so applying the same reflected transform
    twice returns the original state.
    """
    if reflect:
        return transform_state(state, quarter_turns, reflect=True)
    return transform_state(state, -quarter_turns, reflect=False)


def rotate_action(action, quarter_turns=0):
    """Relative labels are rotation-invariant; this pins that fact."""
    if action not in (STRAIGHT, LEFT, RIGHT):
        raise ValueError(f"bad action {action!r}")
    return action


def reflect_action(action):
    """Mirroring swaps left and right; straight stays straight."""
    if action == STRAIGHT:
        return STRAIGHT
    if action == LEFT:
        return RIGHT
    if action == RIGHT:
        return LEFT
    raise ValueError(f"bad action {action!r}")


def transform_action(action, quarter_turns=0, reflect=False):
    """The label a transformed state must carry for the same move."""
    action = rotate_action(action, quarter_turns)
    return reflect_action(action) if reflect else action


def encode_absolute(state):
    """Full-board planes plus heading, matching the R-01 tail encoder.

    Returns (spatial, heading): spatial is float32 (4, height, width)
    with planes head, body without head, food, tail; heading is a
    float32 (4,) one-hot. On the standard 12x12 board this is exactly
    ``narcade.models.encode_cnn_dqn_tail`` for the same position, so
    the absolute arm of the R-02 study reads the strongest R-01
    encoding rather than the weaker base planes.
    """
    spatial = np.zeros((4, state.height, state.width), dtype=np.float32)
    hr, hc = state.body[-1]
    spatial[0, hr, hc] = 1.0
    for r, c in state.body[:-1]:
        spatial[1, r, c] = 1.0
    if state.food is not None:
        spatial[2, state.food[0], state.food[1]] = 1.0
    tr, tc = state.body[0]
    spatial[3, tr, tc] = 1.0
    heading = np.zeros(4, dtype=np.float32)
    heading[state.heading] = 1.0
    return spatial, heading


def _heading_frame(state, cell):
    """(forward, right) components of head-to-cell in the heading frame."""
    hr, hc = state.body[-1]
    dr, dc = cell[0] - hr, cell[1] - hc
    fr, fc = DIRS[state.heading]
    rr, rc = DIRS[(state.heading + 1) % 4]
    return dr * fr + dc * fc, dr * rr + dc * rc


def global_summary(state):
    """What the egocentric crop drops, as a float32 (10,) vector.

    Layout: food forward and right components in the heading frame
    (normalized by the longer board side minus one), food Manhattan
    distance over width + height - 2, body length over board area,
    tail forward and right components, then wall distances ahead,
    left, right and behind the head in the heading frame. A filled
    board has no food; its food components read zero. Signed lateral
    components flip under reflection, matching the left/right swap.
    """
    scale = max(state.width, state.height) - 1
    out = np.zeros(GLOBAL_SUMMARY_DIM, dtype=np.float32)
    if state.food is not None:
        forward, right = _heading_frame(state, state.food)
        out[0] = forward / scale
        out[1] = right / scale
        hr, hc = state.body[-1]
        out[2] = (abs(state.food[0] - hr) + abs(state.food[1] - hc)) \
            / (state.width + state.height - 2)
    out[3] = len(state.body) / (state.width * state.height)
    forward, right = _heading_frame(state, state.body[0])
    out[4] = forward / scale
    out[5] = right / scale
    hr, hc = state.body[-1]
    # Cells from the head to each wall, in absolute directions first:
    # up, right, down, left; then read them in the heading frame.
    wall = (hr, state.width - 1 - hc, state.height - 1 - hr, hc)
    h = state.heading
    out[6] = wall[h] / scale                # ahead
    out[7] = wall[(h + 3) % 4] / scale      # left
    out[8] = wall[(h + 1) % 4] / scale      # right
    out[9] = wall[(h + 2) % 4] / scale      # behind
    return out


def encode_egocentric(state, window=EGOCENTRIC_WINDOW):
    """Heading-aligned local tensor plus the global summary.

    The board is rotated so the heading points up, then cropped to a
    ``window`` x ``window`` square centred on the head. Channels are
    head, body without head, food, tail, and wall: cells that fall
    outside the board are marked in the wall channel rather than
    reading as empty, and cells outside the window are dropped, with
    the global summary carrying the far food and tail directions.
    The same relative situation at any absolute heading gives the
    identical tensor and summary; a mirrored situation gives the
    mirrored tensor with signed summary components flipped.
    """
    if window <= 0 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd int, got {window!r}")
    aligned = transform_state(state, (-state.heading) % 4)
    planes, _ = encode_absolute(aligned)
    hr, hc = aligned.body[-1]
    radius = window // 2
    local = np.zeros((5, window, window), dtype=np.float32)
    for i in range(window):
        for j in range(window):
            r, c = hr + i - radius, hc + j - radius
            if 0 <= r < aligned.height and 0 <= c < aligned.width:
                local[:4, i, j] = planes[:, r, c]
            else:
                local[4, i, j] = 1.0
    return local, global_summary(state)


def _augmentation_transforms(mode):
    if mode == "none":
        return [(0, False)]
    if mode == "rotation":
        return [(k, False) for k in range(4)]
    if mode == "reflection":
        return [(0, False), (0, True)]
    if mode == "dihedral":
        return [(k, reflect) for reflect in (False, True)
                for k in range(4)]
    raise ValueError(
        f"unknown augmentation mode {mode!r}; expected one of "
        f"{AUGMENTATION_MODES}")


def expand_augmentation(samples, mode):
    """Expand (state, action, group_id) samples under a symmetry.

    Rotation copies keep the action label; reflection copies swap
    left and right. Every copy keeps its source group id, so the
    caller can prove no source episode crosses a fold boundary.
    Expansion happens inside one fold only: augmenting before a
    split would put transforms of an evaluation episode into
    training, which is exactly the leakage the group ids expose.
    """
    transforms = _augmentation_transforms(mode)
    expanded = []
    for state, action, group_id in samples:
        for quarter_turns, reflect in transforms:
            expanded.append((
                transform_state(state, quarter_turns, reflect=reflect),
                transform_action(action, quarter_turns, reflect=reflect),
                group_id,
            ))
    return expanded


def assert_no_group_leakage(train_samples, held_out_samples):
    """Raise if any source group appears in both folds.

    Samples are (state, action, group_id) triples, expanded or not.
    Because augmentation preserves group ids, this also catches a
    transformed copy of a held-out episode inside the training fold.
    """
    train_groups = {group_id for _, _, group_id in train_samples}
    held_groups = {group_id for _, _, group_id in held_out_samples}
    overlap = train_groups & held_groups
    if overlap:
        raise ValueError(
            f"group leakage across folds: {sorted(overlap)} appear in "
            "both training and held-out samples")
