// transforms_unit_test: parity tests for the native geometric
// transforms (native/src/transforms.cpp) against the Python
// reference in src/narcade/transforms.py.
//
// Every expected body, heading, food cell, summary component and
// tensor count below was produced by the Python reference for three
// states: a 12x12 mid-board snake, a rectangular 8x6 board with no
// food (filled-board shape), and a length-1 snake on a 12x10 board.
// Summary components are float32 in Python, so they are compared
// exactly after the same float32 rounding.
#include <array>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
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

}  // namespace

int main() {
    const GeometricState square = square_state();
    const GeometricState rect = rect_state();
    const GeometricState single = single_state();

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

    if (failures != 0) {
        std::cout << failures << " transforms parity failure(s)\n";
        return 1;
    }
    std::cout << "transforms parity: all checks passed\n";
    return 0;
}
