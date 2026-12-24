// transforms_unit_test: parity tests for the native geometric
// transforms (native/src/transforms.cpp) against the Python
// reference in src/narcade/transforms.py.
//
// Every expected body, heading, food cell, summary component and
// tensor cell below was produced by the Python reference: all eight
// dihedral transforms on a 12x12 mid-board snake, on a rectangular
// 8x6 board with no food, and on a filled 3x2 board (every cell
// occupied, no food), plus a length-1 snake on a 12x10 board.
// Summary components are float32 in Python, so they are compared
// exactly after the same float32 rounding, and the egocentric
// tensor is compared cell for cell, not only by channel sums.
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "narcade/transforms.hpp"

namespace {

using narcade::Cell;
using narcade::GeometricState;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cout << "FAIL: " << what << '\n';
        ++failures;
    }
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

GeometricState square_state() {
    return GeometricState({{5, 5}, {5, 6}, {5, 7}}, 1, Cell{2, 9});
}
GeometricState rect_state() {
    return GeometricState({{0, 0}, {1, 0}, {2, 0}, {2, 1}}, 2,
                          std::nullopt, 8, 6);
}
GeometricState filled_state() {
    // Every cell of a 3x2 board occupied, so food is nullopt.
    return GeometricState(
        {{0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 1}, {1, 2}}, 1,
        std::nullopt, 3, 2);
}
GeometricState single_state() {
    return GeometricState({{3, 3}}, 0, Cell{3, 10}, 12, 10);
}

void check_transform(const GeometricState& state, int turns,
                     bool reflect, const GeometricState& want,
                     const std::string& what) {
    const GeometricState got =
        narcade::transform_state(state, turns, reflect);
    check(got == want, what);
    // Every transform inverts back to the original state exactly.
    check(narcade::inverse_transform_state(got, turns, reflect) ==
              state,
          what + " inverse round trip");
}

void check_summary(const GeometricState& state,
                   std::array<float, 10> want,
                   const std::string& what) {
    const auto got = narcade::global_summary(state);
    for (std::size_t i = 0; i < want.size(); ++i) {
        check(got[i] == want[i],
              what + " summary[" + std::to_string(i) + "]");
    }
}

float plane_sum(const std::vector<float>& tensor, int plane,
                int rows, int cols) {
    float total = 0.0f;
    for (int i = 0; i < rows * cols; ++i) {
        total += tensor[static_cast<std::size_t>(plane * rows * cols +
                                                 i)];
    }
    return total;
}

// The set of 1.0 cells in one plane, compared exactly: a channel
// sum alone would pass with the right count in the wrong cells.
void check_plane_cells(const std::vector<float>& tensor, int plane,
                       int rows, int cols,
                       const std::vector<std::pair<int, int>>& want,
                       const std::string& what) {
    std::vector<std::pair<int, int>> got;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (tensor[static_cast<std::size_t>(
                    (plane * rows + r) * cols + c)] == 1.0f) {
                got.emplace_back(r, c);
            }
        }
    }
    check(got == want, what);
}

}  // namespace

int main() {
    const GeometricState square = square_state();
    const GeometricState rect = rect_state();
    const GeometricState single = single_state();
    const GeometricState filled = filled_state();

    // All eight dihedral transforms of the square state (Python).
    check_transform(square, 0, false, square, "square identity");
    check_transform(square, 0, true,
                    GeometricState({{5, 6}, {5, 5}, {5, 4}}, 3,
                                   Cell{2, 2}),
                    "square reflect");
    check_transform(square, 1, false,
                    GeometricState({{5, 6}, {6, 6}, {7, 6}}, 2,
                                   Cell{9, 9}),
                    "square rotate 1");
    check_transform(square, 1, true,
                    GeometricState({{5, 5}, {6, 5}, {7, 5}}, 2,
                                   Cell{9, 2}),
                    "square rotate 1 reflect");
    check_transform(square, 2, false,
                    GeometricState({{6, 6}, {6, 5}, {6, 4}}, 3,
                                   Cell{9, 2}),
                    "square rotate 2");
    check_transform(square, 2, true,
                    GeometricState({{6, 5}, {6, 6}, {6, 7}}, 1,
                                   Cell{9, 9}),
                    "square rotate 2 reflect");
    check_transform(square, 3, false,
                    GeometricState({{6, 5}, {5, 5}, {4, 5}}, 0,
                                   Cell{2, 2}),
                    "square rotate 3");
    check_transform(square, 3, true,
                    GeometricState({{6, 6}, {5, 6}, {4, 6}}, 0,
                                   Cell{2, 9}),
                    "square rotate 3 reflect");
    // Quarter turns wrap, including negative counts.
    check(narcade::transform_state(square, 5) ==
              narcade::transform_state(square, 1),
          "quarter turns wrap at 5");
    check(narcade::transform_state(square, -1) ==
              narcade::transform_state(square, 3),
          "negative quarter turns wrap");

    // Rectangular board: rotation swaps width and height.
    check_transform(rect, 1, false,
                    GeometricState({{0, 5}, {0, 4}, {0, 3}, {1, 3}},
                                   3, std::nullopt, 6, 8),
                    "rect rotate 1 swaps sides");
    check_transform(rect, 1, true,
                    GeometricState({{0, 0}, {0, 1}, {0, 2}, {1, 2}},
                                   1, std::nullopt, 6, 8),
                    "rect rotate 1 reflect");
    check_transform(rect, 3, true,
                    GeometricState({{7, 5}, {7, 4}, {7, 3}, {6, 3}},
                                   3, std::nullopt, 6, 8),
                    "rect rotate 3 reflect");
    check_transform(rect, 0, false, rect, "rect identity");
    check_transform(rect, 2, false,
                    GeometricState({{5, 7}, {4, 7}, {3, 7}, {3, 6}},
                                   0, std::nullopt, 8, 6),
                    "rect rotate 2");
    check_transform(rect, 3, false,
                    GeometricState({{7, 0}, {7, 1}, {7, 2}, {6, 2}},
                                   1, std::nullopt, 6, 8),
                    "rect rotate 3");
    check_transform(rect, 0, true,
                    GeometricState({{0, 7}, {1, 7}, {2, 7}, {2, 6}},
                                   2, std::nullopt, 8, 6),
                    "rect reflect");
    check_transform(rect, 2, true,
                    GeometricState({{5, 0}, {4, 0}, {3, 0}, {3, 1}},
                                   0, std::nullopt, 8, 6),
                    "rect rotate 2 reflect");

    // Filled 3x2 board: all eight dihedral transforms (Python).
    check_transform(filled, 0, false, filled, "filled identity");
    check_transform(
        filled, 1, false,
        GeometricState({{0, 1}, {1, 1}, {2, 1}, {0, 0}, {1, 0},
                        {2, 0}},
                       2, std::nullopt, 2, 3),
        "filled rotate 1");
    check_transform(
        filled, 2, false,
        GeometricState({{1, 2}, {1, 1}, {1, 0}, {0, 2}, {0, 1},
                        {0, 0}},
                       3, std::nullopt, 3, 2),
        "filled rotate 2");
    check_transform(
        filled, 3, false,
        GeometricState({{2, 0}, {1, 0}, {0, 0}, {2, 1}, {1, 1},
                        {0, 1}},
                       0, std::nullopt, 2, 3),
        "filled rotate 3");
    check_transform(
        filled, 0, true,
        GeometricState({{0, 2}, {0, 1}, {0, 0}, {1, 2}, {1, 1},
                        {1, 0}},
                       3, std::nullopt, 3, 2),
        "filled reflect");
    check_transform(
        filled, 1, true,
        GeometricState({{0, 0}, {1, 0}, {2, 0}, {0, 1}, {1, 1},
                        {2, 1}},
                       2, std::nullopt, 2, 3),
        "filled rotate 1 reflect");
    check_transform(
        filled, 2, true,
        GeometricState({{1, 0}, {1, 1}, {1, 2}, {0, 0}, {0, 1},
                        {0, 2}},
                       1, std::nullopt, 3, 2),
        "filled rotate 2 reflect");
    check_transform(
        filled, 3, true,
        GeometricState({{2, 1}, {1, 1}, {0, 1}, {2, 0}, {1, 0},
                        {0, 0}},
                       0, std::nullopt, 2, 3),
        "filled rotate 3 reflect");

    // Length-1 snake: head and tail are the same cell.
    check_transform(single, 1, false,
                    GeometricState({{3, 6}}, 1, Cell{10, 6}, 10, 12),
                    "single rotate 1");
    check_transform(single, 2, true,
                    GeometricState({{6, 3}}, 2, Cell{6, 10}, 12, 10),
                    "single rotate 2 reflect");

    // Action labels: rotation-invariant, reflection swaps left/right.
    for (int turns = 0; turns < 4; ++turns) {
        check(narcade::transform_action(narcade::kLeft, turns) ==
                  narcade::kLeft,
              "rotation keeps left label");
        check(narcade::transform_action(narcade::kLeft, turns,
                                        true) == narcade::kRight,
              "reflection swaps left to right");
        check(narcade::transform_action(narcade::kStraight, turns,
                                        true) == narcade::kStraight,
              "reflection keeps straight");
    }
    check_throws([] { narcade::rotate_action(3); },
                 "bad action refused");
    check_throws([] { narcade::reflect_action(-1); },
                 "bad reflected action refused");

    // Construction validation mirrors the Python dataclass.
    check_throws(
        [] { GeometricState({}, 1, Cell{0, 0}); },
        "empty body refused");
    check_throws(
        [] { GeometricState({{0, 0}}, 4, Cell{0, 1}); },
        "heading 4 refused");
    check_throws(
        [] { GeometricState({{12, 0}}, 1, Cell{0, 1}); },
        "off-board body refused");
    check_throws(
        [] { GeometricState({{0, 0}}, 1, Cell{0, 12}); },
        "off-board food refused");

    // Global summaries, float32-exact against Python.
    check_summary(square,
                  {0.1818181872367859f, -0.27272728085517883f,
                   0.22727273404598236f, 0.02083333395421505f,
                   -0.1818181872367859f, 0.0f, 0.3636363744735718f,
                   0.4545454680919647f, 0.5454545617103577f,
                   0.6363636255264282f},
                  "square");
    check_summary(rect,
                  {0.0f, 0.0f, 0.0f, 0.0833333358168602f,
                   -0.2857142984867096f, 0.1428571492433548f,
                   0.4285714328289032f, 0.8571428656578064f,
                   0.1428571492433548f, 0.2857142984867096f},
                  "rect no food");
    check_summary(filled,
                  {0.0f, 0.0f, 0.0f, 1.0f, -1.0f, -0.5f, 0.0f, 0.5f,
                   0.0f, 1.0f},
                  "filled 3x2");
    check_summary(single,
                  {0.0f, 0.6363636255264282f, 0.3499999940395355f,
                   0.008333333767950535f, 0.0f, 0.0f,
                   0.27272728085517883f, 0.27272728085517883f,
                   0.7272727489471436f, 0.5454545617103577f},
                  "single");

    // Absolute encoding: plane sums and heading one-hot (Python).
    const auto absolute = narcade::encode_absolute(square);
    check(plane_sum(absolute.spatial, 0, 12, 12) == 1.0f,
          "absolute head plane");
    check(plane_sum(absolute.spatial, 1, 12, 12) == 2.0f,
          "absolute body plane");
    check(plane_sum(absolute.spatial, 2, 12, 12) == 1.0f,
          "absolute food plane");
    check(plane_sum(absolute.spatial, 3, 12, 12) == 1.0f,
          "absolute tail plane");
    check(absolute.heading ==
              std::array<float, 4>{0.0f, 1.0f, 0.0f, 0.0f},
          "absolute heading one-hot");
    check_plane_cells(absolute.spatial, 0, 12, 12, {{5, 7}},
                      "absolute head cell");
    check_plane_cells(absolute.spatial, 1, 12, 12, {{5, 5}, {5, 6}},
                      "absolute body cells");
    check_plane_cells(absolute.spatial, 2, 12, 12, {{2, 9}},
                      "absolute food cell");
    check_plane_cells(absolute.spatial, 3, 12, 12, {{5, 5}},
                      "absolute tail cell");

    // Egocentric encoding: channel sums and head placement (Python).
    const auto ego = narcade::encode_egocentric(square);
    check(ego.window == 9 && ego.local.size() == 5u * 9u * 9u,
          "egocentric shape");
    check(plane_sum(ego.local, 0, 9, 9) == 1.0f, "ego head count");
    check(plane_sum(ego.local, 1, 9, 9) == 2.0f, "ego body count");
    check(plane_sum(ego.local, 2, 9, 9) == 1.0f, "ego food count");
    check(plane_sum(ego.local, 4, 9, 9) == 0.0f,
          "ego wall count mid-board");
    check(ego.local[static_cast<std::size_t>(4 * 9 + 4)] == 1.0f,
          "ego head at centre");
    // Exact egocentric cells (Python), not only channel sums.
    check_plane_cells(ego.local, 0, 9, 9, {{4, 4}}, "ego head cell");
    check_plane_cells(ego.local, 1, 9, 9, {{5, 4}, {6, 4}},
                      "ego body cells");
    check_plane_cells(ego.local, 2, 9, 9, {{2, 1}}, "ego food cell");
    check_plane_cells(ego.local, 3, 9, 9, {{6, 4}}, "ego tail cell");
    check_plane_cells(ego.local, 4, 9, 9, {}, "ego wall cells");
    check(ego.summary == narcade::global_summary(square),
          "ego summary matches global summary");
    // Heading alignment: rotating the whole situation changes
    // nothing in the egocentric tensor or summary.
    const auto ego_rotated = narcade::encode_egocentric(
        narcade::transform_state(square, 1));
    check(ego_rotated.local == ego.local,
          "ego tensor is rotation-invariant");
    check(ego_rotated.summary == ego.summary,
          "ego summary is rotation-invariant");
    // Near a corner the wall channel fills the off-board cells.
    const auto ego_rect = narcade::encode_egocentric(rect);
    check(plane_sum(ego_rect.local, 4, 9, 9) == 45.0f,
          "ego wall count at corner");
    check(plane_sum(ego_rect.local, 2, 9, 9) == 0.0f,
          "ego food count without food");
    check_plane_cells(ego_rect.local, 0, 9, 9, {{4, 4}},
                      "ego rect head cell");
    check_plane_cells(ego_rect.local, 1, 9, 9,
                      {{4, 5}, {5, 5}, {6, 5}}, "ego rect body cells");
    check_plane_cells(ego_rect.local, 3, 9, 9, {{6, 5}},
                      "ego rect tail cell");
    check_throws([&] { narcade::encode_egocentric(square, 8); },
                 "even window refused");
    check_throws([&] { narcade::encode_egocentric(square, 0); },
                 "zero window refused");

    // Augmentation expansion keeps group ids and swaps labels only
    // under reflection; dihedral gives 8 copies per sample.
    const std::vector<narcade::AugmentationSample> samples = {
        {square, narcade::kLeft, "g1"},
        {rect, narcade::kRight, "g2"}};
    const auto expanded =
        narcade::expand_augmentation(samples, "dihedral");
    check(expanded.size() == 16u, "dihedral expansion count");
    int left_labels = 0;
    int right_labels = 0;
    for (const auto& sample : expanded) {
        if (sample.group_id == "g1" &&
            sample.action == narcade::kLeft) {
            ++left_labels;
        }
        if (sample.group_id == "g1" &&
            sample.action == narcade::kRight) {
            ++right_labels;
        }
    }
    check(left_labels == 4 && right_labels == 4,
          "dihedral label split for g1");
    check(narcade::expand_augmentation(samples, "none").size() == 2u,
          "none expansion count");
    check(narcade::expand_augmentation(samples, "rotation").size() ==
              8u,
          "rotation expansion count");
    check(narcade::expand_augmentation(samples, "reflection")
                  .size() == 4u,
          "reflection expansion count");
    check_throws(
        [&] { narcade::expand_augmentation(samples, "flip"); },
        "unknown augmentation mode refused");

    // Leakage guard: disjoint groups pass, a shared group (even via
    // an expanded copy) raises.
    narcade::assert_no_group_leakage(
        expanded, {{single, narcade::kStraight, "g3"}});
    check_throws(
        [&] {
            narcade::assert_no_group_leakage(
                expanded, {{single, narcade::kStraight, "g2"}});
        },
        "shared group leakage refused");


    // Edge regressions: degenerate boards, extreme turn counts and
    // states that bypassed the validating constructor must raise
    // std::invalid_argument, never NaN or undefined behavior.
    check_throws(
        [] {
            narcade::global_summary(
                GeometricState({{0, 0}}, 1, std::nullopt, 1, 1));
        },
        "1x1 global summary refused");
    check_throws(
        [] {
            narcade::global_summary(
                GeometricState({{0, 0}}, 1, Cell{4, 0}, 1, 5));
        },
        "1-wide global summary refused");
    check_throws(
        [] {
            narcade::global_summary(
                GeometricState({{0, 0}}, 1, Cell{0, 4}, 5, 1));
        },
        "1-tall global summary refused");
    check_throws(
        [] {
            narcade::encode_egocentric(
                GeometricState({{0, 0}}, 1, std::nullopt, 1, 1));
        },
        "1x1 egocentric refused");
    // INT_MIN quarter turns normalize to 0; negating the raw count
    // in the inverse used to overflow.
    const int int_min = std::numeric_limits<int>::min();
    check(narcade::transform_state(square, int_min) == square,
          "INT_MIN quarter turns wrap to identity");
    check(narcade::inverse_transform_state(square, int_min) == square,
          "INT_MIN inverse is identity");
    check(narcade::inverse_transform_state(
              narcade::transform_state(square, int_min + 1),
              int_min + 1) == square,
          "INT_MIN+1 inverse round trip");
    check(narcade::transform_action(narcade::kLeft, int_min, true) ==
              narcade::kRight,
          "INT_MIN action transform");
    // A default-constructed state has an empty body; every entry
    // point refuses it instead of reading body.back() past the end.
    const GeometricState empty;
    check_throws([&] { narcade::transform_state(empty); },
                 "empty state transform refused");
    check_throws([&] { narcade::encode_absolute(empty); },
                 "empty state absolute refused");
    check_throws([&] { narcade::global_summary(empty); },
                 "empty state summary refused");
    check_throws([&] { narcade::encode_egocentric(empty); },
                 "empty state egocentric refused");
    check_throws(
        [&] {
            narcade::expand_augmentation(
                {{empty, narcade::kStraight, "g-empty"}}, "none");
        },
        "empty state augmentation refused");
    // Mutating public fields after construction is re-validated.
    GeometricState mutated = square;
    mutated.heading = int_min;
    check_throws([&] { narcade::global_summary(mutated); },
                 "mutated heading refused");
    check_throws([&] { narcade::transform_state(mutated, 0, true); },
                 "mutated heading reflect refused");
    mutated = square;
    mutated.body.clear();
    check_throws([&] { narcade::encode_absolute(mutated); },
                 "cleared body refused");
    mutated = square;
    mutated.width = 3;
    check_throws([&] { narcade::encode_absolute(mutated); },
                 "mutated width refused");

    if (failures != 0) {
        std::cout << failures << " transforms parity failure(s)\n";
        return 1;
    }
    std::cout << "transforms parity: all checks passed\n";
    return 0;
}
