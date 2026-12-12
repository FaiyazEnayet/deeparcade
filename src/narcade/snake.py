"""Snake environment: pure logic, no rendering.

Shared by the Python trainer and mirrored 1:1 in the browser game (web/game.html).
The state encoding documented here MUST stay identical in both implementations.
"""

from __future__ import annotations

import random
from collections import deque

# Headings: 0=up, 1=right, 2=down, 3=left. Row 0 is the top row.
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]

# Relative actions.
STRAIGHT, LEFT, RIGHT = 0, 1, 2


class SnakeEnv:
    """Minimal Snake. step() returns (state, reward, done, info).

    Reward shaping (Stage 3 R-03): the default shaping is "dense", the
    long-standing baseline: +0.5 for moving closer to the food in
    Manhattan distance, -0.5 for moving farther, 0 for no change, food
    +10, death -10. Two further modes share the same base rewards:
    "potential" adds F(s,a,s') = gamma*Phi(s') - Phi(s) with
    Phi(s) = -scale * Manhattan(head, food) / (width + height - 2), and
    "none" pays only the base rewards. Every step's info carries the
    exact decomposition: reward == base_reward + shaping_reward.
    """

    FOOD_REWARD = 10.0
    DEATH_REWARD = -10.0
    CLOSER_REWARD = 0.5
    FARTHER_REWARD = -0.5

    SHAPING_MODES = ("dense", "potential", "none")

    def __init__(self, width=12, height=12, seed=None, max_steps=None,
                 shaping="dense", shaping_gamma=0.95, shaping_scale=1.0,
                 initial_length=3, random_start=False,
                 obstacle_density=0.0):
        self.width = width
        self.height = height
        self.rng = random.Random(seed)
        self.episode_seed = seed
        self.max_steps = max_steps if max_steps is not None else 20 * width * height
        if shaping not in self.SHAPING_MODES:
            raise ValueError(
                f"unknown shaping {shaping!r}; expected one of "
                f"{self.SHAPING_MODES}")
        self.shaping = shaping
        self.shaping_gamma = float(shaping_gamma)
        self.shaping_scale = float(shaping_scale)
        # Configurable opening (Stage 3 R-05), training interventions
        # only: the defaults reproduce the canonical opening exactly,
        # including the RNG stream. Non-default openings (longer
        # snake, random board state, obstacle cells) exist so a
        # curriculum can vary the training distribution; evaluation
        # on the canonical board never sets them.
        self._validate_opening(initial_length, obstacle_density)
        self.initial_length = initial_length
        self.random_start = bool(random_start)
        self.obstacle_density = float(obstacle_density)
        self.obstacles = frozenset()
        # The constructor performs exactly one opening reset: the first
        # food placement consumes the first draw of the seeded stream.
        # That opening is the episode opening for keyed episodes (see
        # scripts/evaluate.py run_keyed_episodes, which does not reset
        # again). A caller that calls bare reset() afterwards plays a
        # second draw, not the constructor opening.
        self.reset()

    def _validate_opening(self, initial_length, obstacle_density):
        if not isinstance(initial_length, int) \
                or isinstance(initial_length, bool) \
                or not (3 <= initial_length < self.width * self.height):
            raise ValueError(
                f"initial_length must be an int in "
                f"[3, {self.width * self.height}), got {initial_length!r}")
        if not (0.0 <= obstacle_density <= 0.25):
            raise ValueError(
                f"obstacle_density must be in [0, 0.25], "
                f"got {obstacle_density!r}")

    def reset(self, seed=None, *, initial_length=None, random_start=None,
              obstacle_density=None):
        """Start a new episode on this environment.

        With no seed, the episode continues the current RNG stream: the
        food placement is the next draw, so two bare resets in a row
        give different openings and an episode replayed on a reused
        environment is not the same episode. With an explicit seed, the
        stream restarts first, so reset(seed=X) reproduces the opening
        of SnakeEnv(seed=X) exactly. Keyed episodes pass the episode's
        environment key here (or, equivalently, construct a fresh env
        with it) so every episode opening is counted and reproducible.

        The opening options (Stage 3 R-05) default to the constructor
        configuration, which defaults to the canonical opening: length
        3 on the center row, heading right, no obstacles, food uniform
        on the free cells, with the same RNG draws as before. A longer
        initial_length, random_start, or a positive obstacle_density
        is a training intervention: random_start draws a valid random
        body (contiguous, heading consistent with neck to head, the
        cell ahead on the board and free) and food from the remaining
        free cells; obstacles are sampled from free cells other than
        the body, the food cell's reserve, and the cell ahead, and
        block movement exactly like walls. The starting length is a
        board state, not score: score always starts at 0.
        """
        if seed is not None:
            self.rng = random.Random(seed)
            self.episode_seed = seed
        if initial_length is not None:
            self._validate_opening(
                initial_length,
                self.obstacle_density if obstacle_density is None
                else obstacle_density)
            self.initial_length = initial_length
        if random_start is not None:
            self.random_start = bool(random_start)
        if obstacle_density is not None:
            self._validate_opening(self.initial_length, obstacle_density)
            self.obstacle_density = float(obstacle_density)
        self.score = 0
        self.steps = 0
        self.done = False
        if self.initial_length == 3 and not self.random_start \
                and self.obstacle_density == 0.0:
            cy, cx = self.height // 2, self.width // 2
            self.body = deque([(cy, cx - 2), (cy, cx - 1), (cy, cx)])
            self.heading = 1  # right
            self.obstacles = frozenset()
            self._place_food()
            return self.encode_state()
        if self.random_start:
            body, heading = self._random_body(self.initial_length)
        else:
            body, heading = self._extended_body(self.initial_length)
        self.body = deque(body)
        self.heading = heading
        self.obstacles = self._sample_obstacles()
        self._place_food()
        return self.encode_state()

    def _extended_body(self, length):
        """Deterministic long opening: head at the canonical center,
        heading right, body extending left along the center row and
        then serpentining through the rows above. The cell ahead of
        the head stays free."""
        cy, cx = self.height // 2, self.width // 2
        head_first = [(cy, cx)]
        # Rows cy, cy-1, ...; the center row contributes columns
        # cx-1 down to 0, each row above the full width, alternating
        # direction so consecutive cells stay adjacent.
        row, col, step = cy, cx, -1
        while len(head_first) < length:
            nxt = col + step
            if 0 <= nxt < self.width:
                col = nxt
            else:
                row -= 1
                if row < 0:
                    raise ValueError(
                        f"initial_length {length} does not fit the "
                        f"deterministic opening on a "
                        f"{self.width}x{self.height} board; use "
                        f"random_start for longer snakes")
                step = -step
            head_first.append((row, col))
        return list(reversed(head_first)), 1

    def _random_body(self, length):
        """A valid random body of the given length, drawn from the
        environment RNG: contiguous and self-avoiding, heading from
        neck to head, the cell ahead on the board and not body, so no
        opening is a forced death. Retries with fresh draws; raises
        only if no attempt succeeds, which the curriculum lengths
        (at most 10 on 12x12) never approach."""
        for _attempt in range(200):
            heading = self.rng.randrange(4)
            dr, dc = DIRS[heading]
            # Head must leave room for the neck behind and a free cell
            # ahead.
            heads = [(r, c) for r in range(self.height)
                     for c in range(self.width)
                     if 0 <= r - dr < self.height
                     and 0 <= c - dc < self.width
                     and 0 <= r + dr < self.height
                     and 0 <= c + dc < self.width]
            head = self.rng.choice(heads)
            ahead = (head[0] + dr, head[1] + dc)
            path = [head, (head[0] - dr, head[1] - dc)]  # head-first
            budget = [20000]

            def extend():
                if len(path) == length:
                    return True
                if budget[0] <= 0:
                    return False
                budget[0] -= 1
                tr, tc = path[-1]
                neighbors = [(tr + d[0], tc + d[1]) for d in DIRS]
                self.rng.shuffle(neighbors)
                for cell in neighbors:
                    if not (0 <= cell[0] < self.height
                            and 0 <= cell[1] < self.width):
                        continue
                    if cell in path or cell == ahead:
                        continue
                    path.append(cell)
                    if extend():
                        return True
                    path.pop()
                return False

            if extend():
                return list(reversed(path)), heading
        raise ValueError(
            f"could not draw a random body of length {length} on a "
            f"{self.width}x{self.height} board")

    def _sample_obstacles(self):
        count = round(self.obstacle_density * self.width * self.height)
        if count == 0:
            return frozenset()
        hr, hc = self.body[-1]
        dr, dc = DIRS[self.heading]
        reserved = set(self.body) | {(hr + dr, hc + dc)}
        free = [(r, c) for r in range(self.height)
                for c in range(self.width)
                if (r, c) not in reserved]
        if count >= len(free):
            raise ValueError(
                f"obstacle_density {self.obstacle_density} leaves no "
                f"cell for food on a {self.width}x{self.height} board "
                f"with length {len(self.body)}")
        return frozenset(self.rng.sample(free, count))

    def _place_food(self):
        occupied = set(self.body) | set(getattr(self, "obstacles", ()))
        free = [(r, c) for r in range(self.height) for c in range(self.width)
                if (r, c) not in occupied]
        self.food = self.rng.choice(free) if free else None

    def _cell_blocked(self, r, c, ignore_tail=True):
        if not (0 <= r < self.height and 0 <= c < self.width):
            return True
        if (r, c) in getattr(self, "obstacles", ()):
            return True
        body = set(self.body)
        if ignore_tail and len(self.body) > 0:
            body.discard(self.body[0])  # tail vacates this turn (unless eating)
        return (r, c) in body

    def encode_state(self):
        """32-state encoding. MUST match web/game.html exactly.

        Bits: danger straight / left / right (cell ahead is wall or body),
        then food direction relative to heading: 0=ahead, 1=right, 2=left, 3=behind.
        state = ((ds*2 + dl)*2 + dr) * 4 + food_dir  -> 0..31

        On a filled board (food is None, terminal win) there is no food
        direction; the encoding uses food_dir 0 and the danger bits as
        computed (all set, since every neighbor is body or wall).
        """
        hr, hc = self.body[-1]
        h = self.heading
        ahead = DIRS[h]
        left = DIRS[(h + 3) % 4]
        right = DIRS[(h + 1) % 4]
        ds = 1 if self._cell_blocked(hr + ahead[0], hc + ahead[1]) else 0
        dl = 1 if self._cell_blocked(hr + left[0], hc + left[1]) else 0
        dr = 1 if self._cell_blocked(hr + right[0], hc + right[1]) else 0

        if self.food is None:
            food_dir = 0  # terminal win: no food direction
        else:
            fr, fc = self.food
            dy, dx = fr - hr, fc - hc
            # Rotate (dx, dy) into the heading frame: fa = forward comp, ra = right comp.
            if h == 0:      # up
                fa, ra = -dy, dx
            elif h == 1:    # right
                fa, ra = dx, dy
            elif h == 2:    # down
                fa, ra = dy, -dx
            else:           # left
                fa, ra = -dx, -dy
            if abs(fa) >= abs(ra):
                food_dir = 0 if fa > 0 else 3
            else:
                food_dir = 1 if ra > 0 else 2
        return ((ds * 2 + dl) * 2 + dr) * 4 + food_dir

    def potential(self):
        """Phi(s) for the current state.

        Negative normalized Manhattan distance from the head to the
        food, scaled: -scale * d / (width + height - 2), so Phi lives
        in [-scale, 0]. Terminal states have no food (a filled board is
        a win), and Phi is 0 there by definition: the shaping term on a
        terminal step is gamma * 0 - Phi(s) = -Phi(s), bounded by the
        scale, so a death step stays negative and a win step stays
        positive. Timeout is a truncation, not a terminal state, so Phi
        is evaluated normally on the timeout step.
        """
        if self.food is None:
            return 0.0
        hr, hc = self.body[-1]
        d = abs(hr - self.food[0]) + abs(hc - self.food[1])
        return -self.shaping_scale * d / (self.width + self.height - 2)

    def step(self, action):
        """Take a relative action. Returns (state, reward, done, info).

        info carries the exact reward decomposition: reward is always
        base_reward + shaping_reward, with shaping_reward 0 in "none"
        mode, the closer/farther term in "dense" mode, and the
        potential term gamma*Phi(s') - Phi(s) in "potential" mode.
        On an eating step Phi(s') is evaluated against the newly placed
        food, so a respawn cannot leak reward from the old food.
        """
        if self.done:
            raise RuntimeError("step() called on finished episode; call reset() first")
        if action == LEFT:
            self.heading = (self.heading + 3) % 4
        elif action == RIGHT:
            self.heading = (self.heading + 1) % 4
        elif action != STRAIGHT:
            raise ValueError(f"bad action {action}")

        hr, hc = self.body[-1]
        dr, dc = DIRS[self.heading]
        nr, nc = hr + dr, hc + dc
        self.steps += 1

        phi_before = self.potential() if self.shaping == "potential" else 0.0

        ate = (nr, nc) == self.food
        # The tail vacates unless we eat; check collision against the post-move body.
        if self._cell_blocked(nr, nc, ignore_tail=not ate):
            self.done = True
            base = self.DEATH_REWARD
            shaping = -phi_before if self.shaping == "potential" else 0.0
            return self.encode_state(), base + shaping, True, {
                "reason": "death", "base_reward": base,
                "shaping_reward": shaping, "shaping": self.shaping}

        dist_before = abs(hr - self.food[0]) + abs(hc - self.food[1])
        self.body.append((nr, nc))
        if ate:
            self.score += 1
            self._place_food()
            base = self.FOOD_REWARD
            if self.shaping == "potential":
                # Phi(s') against the newly placed food (0 on a win,
                # where the board is full and the food is None).
                shaping = self.shaping_gamma * self.potential() - phi_before
            else:
                shaping = 0.0
            if self.food is None:
                # Board completely filled: win.
                self.done = True
                return self.encode_state(), base + shaping, True, {
                    "reason": "win", "base_reward": base,
                    "shaping_reward": shaping, "shaping": self.shaping}
        else:
            self.body.popleft()
            dist_after = abs(nr - self.food[0]) + abs(nc - self.food[1])
            base = 0.0
            if self.shaping == "dense":
                if dist_after < dist_before:
                    shaping = self.CLOSER_REWARD
                elif dist_after > dist_before:
                    shaping = self.FARTHER_REWARD
                else:
                    shaping = 0.0
            elif self.shaping == "potential":
                shaping = self.shaping_gamma * self.potential() - phi_before
            else:
                shaping = 0.0

        if self.steps >= self.max_steps:
            self.done = True
            return self.encode_state(), base + shaping, True, {
                "reason": "timeout", "base_reward": base,
                "shaping_reward": shaping, "shaping": self.shaping}
        return self.encode_state(), base + shaping, False, {
            "base_reward": base, "shaping_reward": shaping,
            "shaping": self.shaping}

    @property
    def occupied(self):
        return set(self.body)


def vacancy_schedule(body):
    """Normalized time-to-vacate for each body cell.

    ``body`` is ordered tail-first (index 0 is the tail, index -1 the
    head), as stored on SnakeEnv. On a non-eating move the tail cell
    vacates, so the segment at index ``i`` vacates after ``i + 1``
    non-eating moves. The returned value is ``(i + 1) / len(body)``,
    in (0, 1]: the tail is the smallest, the head the largest. Eating
    pauses the schedule for one move (the tail is kept), so these are
    the no-eating times; that is exactly the schedule the plain
    occupancy encoding hides from the network.
    """
    n = len(body)
    if n == 0:
        return {}
    return {(r, c): (i + 1) / n for i, (r, c) in enumerate(body)}

    def render_ascii(self):
        rows = []
        occ = set(self.body)
        for r in range(self.height):
            row = []
            for c in range(self.width):
                if (r, c) == self.food:
                    row.append("*")
                elif (r, c) == self.body[-1]:
                    row.append("H")
                elif (r, c) in occ:
                    row.append("o")
                else:
                    row.append(".")
            rows.append("".join(row))
        return "\n".join(rows)
