// Exact value oracle: see value_oracle.hpp for the contract. The
// transition below is written from the game rules, not by calling
// the MCTS simulator, so the oracle stays an independent check on
// the search semantics, exactly as in Python.
#include "narcade/value_oracle.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <tuple>

namespace narcade {

// Lexicographic order for the memo key (Cell itself only defines ==).
bool operator<(Cell a, Cell b) {
    return a.r != b.r ? a.r < b.r : a.c < b.c;
}

namespace {

// snake.py DIRS, indexed by heading (0=up, 1=right, 2=down, 3=left).
constexpr int kDirs[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
constexpr int kActions[3] = {kStraight, kLeft, kRight};

bool contains(const std::vector<Cell>& cells, Cell cell) {
    return std::find(cells.begin(), cells.end(), cell) != cells.end();
}

std::string cell_text(Cell cell) {
    return "(" + std::to_string(cell.r) + ", " + std::to_string(cell.c) +
           ")";
}

void require_gamma(double gamma) {
    if (!(gamma > 0.0 && gamma <= 1.0)) {
        throw std::invalid_argument("gamma must be in (0, 1]");
    }
}

// One exact transition outcome: probability, whether food was eaten,
// and the successor (body, food, heading), or nullopt when the
// episode ends (death or a full-board win). Food respawn is a chance
// node: every free cell is equally likely, as in the engine.
struct Outcome {
    double probability = 1.0;
    bool ate = false;
    std::optional<std::tuple<std::vector<Cell>, std::optional<Cell>, int>>
        successor;
};

std::vector<Outcome> oracle_step(const std::vector<Cell>& body,
                                 std::optional<Cell> food, int heading,
                                 const std::vector<Cell>& walls, int width,
                                 int height, int action) {
    if (action == kLeft) {
        heading = (heading + 3) % 4;
    } else if (action == kRight) {
        heading = (heading + 1) % 4;
    }
    const Cell head{body.back().r + kDirs[heading][0],
                    body.back().c + kDirs[heading][1]};
    const bool ate = food.has_value() && head == *food;
    // The tail vacates unless the move eats, so a non-eating move
    // onto the tail cell is legal.
    const bool occupied =
        ate ? contains(body, head)
            : std::find(body.begin() + 1, body.end(), head) != body.end();
    if (!(0 <= head.r && head.r < height && 0 <= head.c && head.c < width) ||
        occupied || contains(walls, head)) {
        return {{1.0, false, std::nullopt}};
    }
    std::vector<Cell> new_body;
    if (ate) {
        new_body = body;
    } else {
        new_body.assign(body.begin() + 1, body.end());
    }
    new_body.push_back(head);
    if (!ate) {
        return {{1.0, false,
                 std::make_tuple(new_body, food, heading)}};
    }
    std::vector<Cell> free_cells;
    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            const Cell cell{r, c};
            if (!contains(new_body, cell) && !contains(walls, cell)) {
                free_cells.push_back(cell);
            }
        }
    }
    if (free_cells.empty()) {
        return {{1.0, true, std::nullopt}};  // full-board win
    }
    std::vector<Outcome> outcomes;
    outcomes.reserve(free_cells.size());
    for (Cell cell : free_cells) {
        outcomes.push_back(
            {1.0 / static_cast<double>(free_cells.size()), true,
             std::make_tuple(new_body, std::optional<Cell>(cell), heading)});
    }
    return outcomes;
}

// Memoized exact recursion, mirroring the Python lru_cache pair.
// The key packs body, food, heading and remaining horizon; boards
// here are fixture-sized, so a std::map over the tuple is plenty.
class Oracle {
public:
    Oracle(const SearchState& state, double gamma)
        : walls_(state.walls),
          width_(state.width),
          height_(state.height),
          gamma_(gamma) {}

    double action_value(const std::vector<Cell>& body,
                        std::optional<Cell> food, int heading,
                        int remaining, int action) {
        const Key key{body, food, heading, remaining, action};
        const auto cached = action_cache_.find(key);
        if (cached != action_cache_.end()) {
            return cached->second;
        }
        double total = 0.0;
        for (const Outcome& outcome : oracle_step(body, food, heading,
                                                  walls_, width_, height_,
                                                  action)) {
            const double immediate = outcome.ate ? 1.0 : 0.0;
            double future = 0.0;
            if (outcome.successor.has_value() && remaining > 1) {
                const auto& [next_body, next_food, next_heading] =
                    *outcome.successor;
                future = gamma_ * value(next_body, next_food, next_heading,
                                        remaining - 1);
            }
            total += outcome.probability * (immediate + future);
        }
        action_cache_.emplace(key, total);
        return total;
    }

    double value(const std::vector<Cell>& body, std::optional<Cell> food,
                 int heading, int remaining) {
        if (remaining == 0 || !food.has_value()) {
            return 0.0;
        }
        double best = action_value(body, food, heading, remaining,
                                   kActions[0]);
        for (int i = 1; i < 3; ++i) {
            best = std::max(best, action_value(body, food, heading,
                                               remaining, kActions[i]));
        }
        return best;
    }

private:
    using Key = std::tuple<std::vector<Cell>, std::optional<Cell>, int, int,
                           int>;

    std::vector<Cell> walls_;
    int width_;
    int height_;
    double gamma_;
    std::map<Key, double> action_cache_;
};

}  // namespace

SearchState::SearchState(int width_, int height_, std::vector<Cell> body_,
                         std::optional<Cell> food_, int heading_,
                         std::int64_t steps_,
                         std::optional<std::int64_t> max_steps_,
                         std::vector<Cell> walls_)
    : width(width_),
      height(height_),
      body(std::move(body_)),
      food(food_),
      heading(heading_),
      steps(steps_),
      max_steps(max_steps_),
      walls(std::move(walls_)) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("board must be positive, got " +
                                    std::to_string(width) + "x" +
                                    std::to_string(height));
    }
    if (body.empty()) {
        throw std::invalid_argument("body must not be empty");
    }
    for (std::size_t i = 0; i < body.size(); ++i) {
        for (std::size_t j = i + 1; j < body.size(); ++j) {
            if (body[i] == body[j]) {
                throw std::invalid_argument("body cells must be unique");
            }
        }
    }
    for (Cell cell : body) {
        if (!inside(cell)) {
            throw std::invalid_argument("body cell " + cell_text(cell) +
                                        " is off the board");
        }
        if (in_walls(cell)) {
            throw std::invalid_argument("body cell " + cell_text(cell) +
                                        " is inside a wall");
        }
    }
    for (std::size_t i = 1; i < body.size(); ++i) {
        const int distance = std::abs(body[i - 1].r - body[i].r) +
                             std::abs(body[i - 1].c - body[i].c);
        if (distance != 1) {
            throw std::invalid_argument("body must be contiguous, " +
                                        cell_text(body[i - 1]) + " to " +
                                        cell_text(body[i]) + " is not");
        }
    }
    if (food.has_value()) {
        if (!inside(*food)) {
            throw std::invalid_argument("food " + cell_text(*food) +
                                        " is off the board");
        }
        if (contains(body, *food)) {
            throw std::invalid_argument("food " + cell_text(*food) +
                                        " is on the body");
        }
        if (in_walls(*food)) {
            throw std::invalid_argument("food " + cell_text(*food) +
                                        " is inside a wall");
        }
    }
    if (heading < 0 || heading > 3) {
        throw std::invalid_argument("heading must be 0-3, got " +
                                    std::to_string(heading));
    }
    if (steps < 0) {
        throw std::invalid_argument("steps must be >= 0, got " +
                                    std::to_string(steps));
    }
    if (max_steps.has_value() && *max_steps <= 0) {
        throw std::invalid_argument("max_steps must be positive, got " +
                                    std::to_string(*max_steps));
    }
}

bool SearchState::in_walls(Cell cell) const {
    return contains(walls, cell);
}

std::vector<std::pair<std::string, SearchState>> fixture_states() {
    return {
        // Food directly ahead: straight eats at step 0.
        {"food_ahead",
         SearchState(5, 5, {{2, 0}, {2, 1}, {2, 2}}, Cell{2, 3}, 1)},
        // Food on the left: a left turn (heading right, left is up)
        // eats at step 0; straight and right do not.
        {"food_left",
         SearchState(5, 5, {{2, 0}, {2, 1}, {2, 2}}, Cell{1, 2}, 1)},
        // Head at the right wall, food two cells above it: straight
        // dies, left then straight eats at step 1 (value gamma).
        {"wall_ahead",
         SearchState(5, 5, {{2, 2}, {2, 3}, {2, 4}}, Cell{0, 4}, 1)},
        // Straight moves onto the vacating tail cell: legal, because
        // the tail leaves as the head arrives and the move does not
        // eat. Food is far, so short-horizon values are all zero and
        // the fixture pins legality, not appetite.
        {"tail_vacates",
         SearchState(5, 5,
                     {{2, 0}, {1, 0}, {1, 1}, {1, 2}, {2, 2}, {2, 1}},
                     Cell{4, 4}, 3)},
    };
}

std::array<double, 3> oracle_action_values(const SearchState& state,
                                           int horizon, double gamma) {
    if (horizon < 0) {
        throw std::invalid_argument("horizon must be >= 0, got " +
                                    std::to_string(horizon));
    }
    require_gamma(gamma);
    std::array<double, 3> values{0.0, 0.0, 0.0};
    if (!state.food.has_value() || horizon == 0) {
        return values;
    }
    std::int64_t steps_left = horizon;
    if (state.max_steps.has_value()) {
        steps_left =
            std::min(steps_left, *state.max_steps - state.steps);
    }
    if (steps_left <= 0) {
        return values;
    }
    Oracle oracle(state, gamma);
    for (int action : kActions) {
        values[static_cast<std::size_t>(action)] = oracle.action_value(
            state.body, state.food, state.heading,
            static_cast<int>(steps_left), action);
    }
    return values;
}

double oracle_value(const SearchState& state, int horizon, double gamma) {
    const std::array<double, 3> values =
        oracle_action_values(state, horizon, gamma);
    return *std::max_element(values.begin(), values.end());
}

std::vector<int> oracle_best_actions(const SearchState& state, int horizon,
                                     double gamma, double tol) {
    const std::array<double, 3> values =
        oracle_action_values(state, horizon, gamma);
    const double best = *std::max_element(values.begin(), values.end());
    std::vector<int> actions;
    for (int action : kActions) {
        if (values[static_cast<std::size_t>(action)] >= best - tol) {
            actions.push_back(action);
        }
    }
    return actions;
}

double clip_value(double value) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument("value prediction must be finite");
    }
    return std::min(std::max(value, 0.0), kValueClipMax);
}

std::vector<double> discounted_returns_to_go(
    const std::vector<bool>& ate_flags, double gamma) {
    require_gamma(gamma);
    std::vector<double> targets(ate_flags.size(), 0.0);
    double running = 0.0;
    for (std::size_t i = ate_flags.size(); i-- > 0;) {
        running = (ate_flags[i] ? 1.0 : 0.0) + gamma * running;
        targets[i] = running;
    }
    return targets;
}

}  // namespace narcade
