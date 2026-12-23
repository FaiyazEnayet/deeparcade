// value_oracle_unit_test: parity tests for the native exact value
// oracle (native/src/value_oracle.cpp) against the Python reference
// in src/narcade/value_search.py.
//
// Every expected action value below was produced by the Python
// oracle_action_values for the four fixture_states at horizons 1, 2,
// 3, 4 and 6, plus a walled state, a step-limit state and a
// full-board-win state, and the short-horizon ones agree with the
// hand computations in the fixture docstrings (food ahead eats at
// step 0 for exactly 1.0; wall_ahead left eats at step 1 for
// exactly gamma). Tolerance is 1e-9: both sides sum the same chance
// node terms in the same order, so agreement is far tighter.
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "narcade/value_oracle.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cout << "FAIL: " << what << '\n';
        ++failures;
    }
}

void check_values(const narcade::SearchState& state, int horizon,
                  std::array<double, 3> want, const std::string& what) {
    const std::array<double, 3> got =
        narcade::oracle_action_values(state, horizon);
    for (int action = 0; action < 3; ++action) {
        if (std::fabs(got[static_cast<std::size_t>(action)] -
                      want[static_cast<std::size_t>(action)]) > 1e-9) {
            std::cout << "FAIL: " << what << " horizon " << horizon
                      << " action " << action << ": got "
                      << got[static_cast<std::size_t>(action)] << ", want "
                      << want[static_cast<std::size_t>(action)] << '\n';
            ++failures;
        }
    }
}

void check_best(const narcade::SearchState& state, int horizon,
                std::vector<int> want, const std::string& what) {
    check(narcade::oracle_best_actions(state, horizon) == want,
          what + " best actions horizon " + std::to_string(horizon));
}

template <typename Fn>
void check_throws(Fn&& fn, const std::string& what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, what);
}

}  // namespace

int main() {
    using narcade::Cell;
    using narcade::SearchState;

    const auto fixtures = narcade::fixture_states();
    check(fixtures.size() == 4, "four fixture states");
    check(fixtures[0].first == "food_ahead" &&
              fixtures[1].first == "food_left" &&
              fixtures[2].first == "wall_ahead" &&
              fixtures[3].first == "tail_vacates",
          "fixture order matches Python dict");

    // Frozen Python values, horizons 1, 2, 3, 4, 6 per fixture.
    const SearchState& ahead = fixtures[0].second;
    check_values(ahead, 1, {1.0, 0.0, 0.0}, "food_ahead");
    check_values(ahead, 2, {1.135714285714, 0.0, 0.0}, "food_ahead");
    check_values(ahead, 3, {1.410761904762, 0.9025, 0.9025}, "food_ahead");
    check_values(ahead, 4, {1.706438095238, 0.984154761905, 0.984154761905},
                 "food_ahead");
    check_values(ahead, 6, {2.136319362507, 1.479743029018, 1.479743029018},
                 "food_ahead");
    check_best(ahead, 1, {narcade::kStraight}, "food_ahead");

    const SearchState& left = fixtures[1].second;
    check_values(left, 1, {0.0, 1.0, 0.0}, "food_left");
    check_values(left, 2, {0.0, 1.135714285714, 0.0}, "food_left");
    check_values(left, 3, {0.9025, 1.365636904762, 0.0}, "food_left");
    check_values(left, 4, {0.984154761905, 1.611997916667, 0.0}, "food_left");
    check_values(left, 6, {1.479743029018, 2.094475541105, 0.925046383929},
                 "food_left");
    check_best(left, 1, {narcade::kLeft}, "food_left");

    const SearchState& wall = fixtures[2].second;
    check_values(wall, 1, {0.0, 0.0, 0.0}, "wall_ahead");
    check_values(wall, 2, {0.0, 0.95, 0.0}, "wall_ahead");
    check_values(wall, 3, {0.0, 0.992976190476, 0.0}, "wall_ahead");
    check_values(wall, 4, {0.0, 1.078713690476, 0.0}, "wall_ahead");
    check_values(wall, 6, {0.0, 1.349207564319, 0.7737809375}, "wall_ahead");
    check_best(wall, 1,
               {narcade::kStraight, narcade::kLeft, narcade::kRight},
               "wall_ahead tie reported, not broken");

    const SearchState& tail = fixtures[3].second;
    check_values(tail, 1, {0.0, 0.0, 0.0}, "tail_vacates");
    check_values(tail, 4, {0.0, 0.0, 0.0}, "tail_vacates");
    check_values(tail, 6, {0.0, 0.857494079861, 0.0}, "tail_vacates");
    check_best(tail, 1,
               {narcade::kStraight, narcade::kLeft, narcade::kRight},
               "tail_vacates");

    // Walls block the direct route; the detour eats at step 3.
    const SearchState walled(4, 4, {{1, 0}, {1, 1}}, Cell{1, 3}, 1, 0,
                             std::nullopt, {{1, 2}});
    check_values(walled, 2, {0.0, 0.0, 0.0}, "walled");
    check_values(walled, 4, {0.0, 0.857375, 0.857375}, "walled");

    // Food eaten on the final allowed step counts; the horizon is
    // bounded by the steps left before max_steps.
    const SearchState last_step(5, 5, {{2, 0}, {2, 1}, {2, 2}}, Cell{2, 3},
                                1, 9, 10);
    check_values(last_step, 10, {1.0, 0.0, 0.0}, "timeout step counts");
    const SearchState expired(5, 5, {{2, 0}, {2, 1}, {2, 2}}, Cell{2, 3}, 1,
                              10, 10);
    check_values(expired, 10, {0.0, 0.0, 0.0}, "no steps left");

    // Full-board win: eating the last free cell is worth exactly 1.
    const SearchState win(2, 2, {{0, 0}, {0, 1}, {1, 1}}, Cell{1, 0}, 2);
    check_values(win, 5, {0.0, 0.0, 1.0}, "full-board win");
    check(std::fabs(narcade::oracle_value(win, 5) - 1.0) <= 1e-9,
          "oracle_value is the best action");

    // Won board and zero horizon are worth zero, not an error.
    const SearchState won(5, 5, {{2, 0}, {2, 1}, {2, 2}}, std::nullopt, 1);
    check_values(won, 5, {0.0, 0.0, 0.0}, "won board");
    check_values(ahead, 0, {0.0, 0.0, 0.0}, "zero horizon");

    // Contract helpers.
    check(std::fabs(narcade::clip_value(99.0) - narcade::kValueClipMax) <=
              1e-9,
          "clip_value caps at 20");
    check(narcade::clip_value(-1.0) == 0.0, "clip_value floors at 0");
    check(std::fabs(narcade::clip_value(3.5) - 3.5) <= 1e-9,
          "clip_value passes through");
    const std::vector<double> returns =
        narcade::discounted_returns_to_go({false, true, false, true});
    const std::array<double, 4> want_returns{1.807375, 1.9025, 0.95, 1.0};
    check(returns.size() == want_returns.size(), "returns length");
    for (std::size_t i = 0; i < want_returns.size(); ++i) {
        check(std::fabs(returns[i] - want_returns[i]) <= 1e-9,
              "return to go step " + std::to_string(i));
    }
    check(narcade::discounted_returns_to_go({}).empty(), "empty returns");

    // Validation mirrors the Python dataclass and guards.
    check_throws([] { SearchState(0, 5, {{0, 0}}, Cell{1, 1}, 1); },
                 "non-positive board refused");
    check_throws([] { SearchState(5, 5, {}, Cell{1, 1}, 1); },
                 "empty body refused");
    check_throws(
        [] { SearchState(5, 5, {{2, 0}, {2, 0}}, Cell{1, 1}, 1); },
        "duplicate body refused");
    check_throws(
        [] { SearchState(5, 5, {{2, 0}, {2, 2}}, Cell{1, 1}, 1); },
        "non-contiguous body refused");
    check_throws(
        [] { SearchState(5, 5, {{2, 0}, {2, 1}}, Cell{2, 1}, 1); },
        "food on body refused");
    check_throws(
        [] {
            SearchState(5, 5, {{2, 0}, {2, 1}}, Cell{1, 1}, 1, 0,
                        std::nullopt, {{2, 1}});
        },
        "body in wall refused");
    check_throws([] { SearchState(5, 5, {{2, 0}}, Cell{1, 1}, 4); },
                 "bad heading refused");
    check_throws(
        [&] { narcade::oracle_action_values(ahead, -1); },
        "negative horizon refused");
    check_throws(
        [&] { narcade::oracle_action_values(ahead, 2, 0.0); },
        "gamma zero refused");
    check_throws(
        [&] { narcade::oracle_action_values(ahead, 2, 1.5); },
        "gamma above one refused");
    check_throws(
        [] {
            narcade::clip_value(
                std::numeric_limits<double>::quiet_NaN());
        },
        "non-finite prediction refused");

    if (failures == 0) {
        std::cout << "value_oracle_unit_test: all checks passed\n";
        return 0;
    }
    std::cout << "value_oracle_unit_test: " << failures << " failures\n";
    return 1;
}
