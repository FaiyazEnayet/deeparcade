"""Exploration schedules and training curricula (Stage 3 R-05).

Training interventions only. Nothing here changes the canonical test:
the final evaluation stays the 12x12 board, the fixed length-3 center
opening, and the same test-namespace episode keys for every arm. A
curriculum stage may start episodes from longer snakes, random board
states, or obstacle-dense boards during training, and every curriculum
returns to the canonical opening for its final stage so the last
training distribution matches the test board. Small and large boards
and maze walls are out-of-distribution conditions, studied in labeled
panels (scripts/generalization.py, scripts/r05_curriculum_study.py),
never a quiet replacement for the canonical leaderboard.

Epsilon schedules: the default "linear" schedule reproduces the
original trainer exactly (1.0 decaying linearly to 0.05 over 120,000
steps). "exponential" decays multiplicatively from start to end over
the same horizon (the midpoint is the geometric mean), "cosine"
follows a half-cosine (the midpoint equals the linear midpoint), and
"constant" never decays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

EPSILON_SCHEDULES = ("linear", "exponential", "cosine", "constant")


def epsilon_at(step, schedule="linear", start=1.0, end=0.05,
               decay_steps=120000):
    """Exploration rate at a training step under a named schedule.

    All schedules start at ``start``, are monotone non-increasing, and
    stay inside [end, start]; every decaying schedule reaches ``end``
    at ``decay_steps`` and holds it afterwards.
    """
    if schedule not in EPSILON_SCHEDULES:
        raise ValueError(
            f"unknown epsilon schedule {schedule!r}; expected one of "
            f"{EPSILON_SCHEDULES}")
    if step < 0:
        raise ValueError(f"step must be non-negative, got {step!r}")
    if not (0.0 <= end <= start <= 1.0):
        raise ValueError(
            f"need 0 <= end <= start <= 1, got start={start!r} end={end!r}")
    if decay_steps <= 0:
        raise ValueError(
            f"decay_steps must be positive, got {decay_steps!r}")
    if schedule == "constant":
        return float(start)
    frac = min(1.0, step / decay_steps)
    if schedule == "linear":
        return max(end, start - (start - end) * frac)
    if schedule == "exponential":
        if start == 0.0:
            return 0.0
        return max(end, start * (end / start) ** frac) if end > 0 else \
            start * (1.0 - frac)
    # cosine
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * frac))


@dataclass(frozen=True)
class CurriculumStage:
    """One training stage: episodes starting before ``until_fraction``
    of the training budget use this opening distribution."""

    name: str
    until_fraction: float
    initial_length: int = 3
    random_start: bool = False
    obstacle_density: float = 0.0

    def to_dict(self):
        return {
            "name": self.name,
            "until_fraction": self.until_fraction,
            "initial_length": self.initial_length,
            "random_start": self.random_start,
            "obstacle_density": self.obstacle_density,
        }


_CANONICAL = CurriculumStage("canonical", 1.0)

CURRICULA = {
    # The original training distribution throughout.
    "none": (_CANONICAL,),
    # Random valid board states at the canonical length, then home.
    "random_start": (
        CurriculumStage("random_start", 0.9, initial_length=3,
                        random_start=True),
        _CANONICAL,
    ),
    # Snake length grows through random starts, then home.
    "length": (
        CurriculumStage("canonical_opening", 0.4),
        CurriculumStage("length_6_random", 0.7, initial_length=6,
                        random_start=True),
        CurriculumStage("length_10_random", 0.9, initial_length=10,
                        random_start=True),
        _CANONICAL,
    ),
    # Length and obstacle density grow together, then home. Obstacles
    # block movement and read in the tabular danger bits; the DQN's
    # spatial encoding carries no obstacle channel, so for the DQN
    # this arm also measures training under partially observed walls,
    # which the study document states plainly.
    "length_obstacles": (
        CurriculumStage("canonical_opening", 0.4),
        CurriculumStage("length_6_obstacles_0.02", 0.7, initial_length=6,
                        random_start=True, obstacle_density=0.02),
        CurriculumStage("length_10_obstacles_0.04", 0.9,
                        initial_length=10, random_start=True,
                        obstacle_density=0.04),
        _CANONICAL,
    ),
}


def curriculum_stages(name):
    """The stage tuple for a named curriculum, validated."""
    if name not in CURRICULA:
        raise ValueError(
            f"unknown curriculum {name!r}; expected one of "
            f"{tuple(CURRICULA)}")
    stages = CURRICULA[name]
    fractions = [s.until_fraction for s in stages]
    if fractions != sorted(fractions) or fractions[-1] != 1.0:
        raise ValueError(f"curriculum {name!r} stages do not cover [0, 1]")
    return stages


def stage_at(name, step, total_steps):
    """(index, stage) for an episode starting at ``step`` of
    ``total_steps``. The stage is chosen once, at the episode start;
    an episode never changes distribution mid-flight."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps!r}")
    if step < 0:
        raise ValueError(f"step must be non-negative, got {step!r}")
    frac = step / total_steps
    stages = curriculum_stages(name)
    for index, stage in enumerate(stages):
        if frac < stage.until_fraction:
            return index, stage
    return len(stages) - 1, stages[-1]
