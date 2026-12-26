// Exact value oracle: a C++20 port of the oracle half of
// src/narcade/value_search.py (the semantics authority), namely
// SearchState validation, fixture_states, oracle_action_values,
// oracle_value, oracle_best_actions, clip_value and
// discounted_returns_to_go. The study contract, manifests, ablation
// documents and the value-guided players are ported in
// value_search.hpp; this module is the exact-recursion ground
// truth those studies are judged
// against, so it is the piece a native caller needs when checking a
// learned estimator or a search arm without a Python process.
//
// Value definition (the contract every arm shares): the discounted
// count of future food, sum_t gamma**t * [food eaten at step t] with
// gamma 0.95, exactly the quantity the MCTS rollout accumulates.
// Death, a full-board win and the step-limit timeout end the return;
// food eaten on the timeout step still counts, matching the engine.
//
// Parity is gated on native/tests/value_oracle_unit_test.cpp, whose
// expected values were produced by the Python reference for the four
// fixture states at horizons 1, 2, 3, 4 and 6 plus wall, timeout and
// full-board-win states, and cross-checked by hand where the fixture
// docstrings give the hand computation.
#ifndef NARCADE_VALUE_ORACLE_HPP
#define NARCADE_VALUE_ORACLE_HPP

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "narcade/snake.hpp"  // Cell, kStraight, kLeft, kRight

namespace narcade {

// value_search.py: GAMMA, VALUE_CLIP_MAX = 1 / (1 - GAMMA).
inline constexpr double kValueGamma = 0.95;
inline constexpr double kValueClipMax = 1.0 / (1.0 - kValueGamma);

// One immutable board state, in the simulator's terms (SearchState).
// `body` is tail-first, head last, as in SnakeEnv. `food` is nullopt
// for a won board. `steps` counts steps already taken and
// `max_steps` is the episode step limit (nullopt for none), so the
// oracle values food only while time remains. Construction validates
// exactly as the Python dataclass does and throws
// std::invalid_argument (Python ValueSearchError, a ValueError) on
// the first inconsistency found.
struct SearchState {
    int width = 0;
    int height = 0;
    std::vector<Cell> body;
    std::optional<Cell> food;
    int heading = 1;
    std::int64_t steps = 0;
    std::optional<std::int64_t> max_steps;
    std::vector<Cell> walls;  // Python frozenset; membership only

    SearchState() = default;
    SearchState(int width_, int height_, std::vector<Cell> body_,
                std::optional<Cell> food_, int heading_,
                std::int64_t steps_ = 0,
                std::optional<std::int64_t> max_steps_ = std::nullopt,
                std::vector<Cell> walls_ = {});

    bool inside(Cell cell) const {
        return 0 <= cell.r && cell.r < height && 0 <= cell.c &&
               cell.c < width;
    }
    bool in_walls(Cell cell) const;
};

// Named small states with hand-computable oracle values, in the
// Python dict's insertion order: food_ahead, food_left, wall_ahead,
// tail_vacates.
std::vector<std::pair<std::string, SearchState>> fixture_states();

// Exact optimal discounted food return per first action, indexed by
// relative action (kStraight, kLeft, kRight):
// Q(s, a) = E[ate + gamma * V(s')] over the food-respawn chance
// node, with V the optimal value over the remaining horizon. Death,
// win and timeout contribute nothing beyond food already eaten; food
// eaten on the final allowed step counts. The horizon is also
// bounded by the steps left before max_steps. Throws
// std::invalid_argument for a negative horizon or gamma outside
// (0, 1], as Python does. Exhaustive recursion is exponential, so
// this is a fixture tool for small boards and short horizons, not a
// player.
std::array<double, 3> oracle_action_values(const SearchState& state,
                                           int horizon,
                                           double gamma = kValueGamma);

// Exact optimal value: the best first action's return.
double oracle_value(const SearchState& state, int horizon,
                    double gamma = kValueGamma);

// Every first action within `tol` of the optimal value, in the fixed
// action order, so ties are reported rather than broken.
std::vector<int> oracle_best_actions(const SearchState& state,
                                     int horizon,
                                     double gamma = kValueGamma,
                                     double tol = 1e-12);

// Clip a predicted value to the contract range [0, 20]. Throws
// std::invalid_argument on a non-finite prediction: a prediction
// outside the range is extrapolation, not information, and a
// non-finite one is a bug, not a value.
double clip_value(double value);

// Return-to-go target for every step of one trajectory:
// targets[t] = sum_{k>=t} gamma**(k-t) * ate_flags[k], the contract
// value realized by the trajectory from step t onward. Death, a win
// and the step cap end the trajectory, so no term beyond the
// recorded flags contributes, matching the oracle.
std::vector<double> discounted_returns_to_go(
    const std::vector<bool>& ate_flags, double gamma = kValueGamma);

}  // namespace narcade

#endif  // NARCADE_VALUE_ORACLE_HPP
