// value_estimator_unit_test: parity tests for the native frozen
// value estimator inference (native/src/value_estimator.cpp)
// against the Python reference in src/narcade/value_estimator.py.
//
// The checkpoint under test is formula-built (the recorded
// channels [16, 32], pool 2, hidden 64 config with deterministic
// weights), so no trained artifact is needed at test time. The
// expected predictions come from the Python reference encoding
// (encode_value_state) and a NumPy mirror of ValueNet.forward in
// the declared float regime (double accumulation over the stored
// weights, hidden activations rounded to float32 after each
// ReLU), computed for opening, coiled, single-segment, long-body
// and board-edge states. The committed frozen checkpoint itself
// is checked against the Python FrozenValueEstimator through the
// pybind11 binding in tests/test_native_backend.py. Tolerance is
// 1e-9: both sides do the same arithmetic, only the summation
// order inside a convolution window may differ.
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "narcade/value_estimator.hpp"
#include "narcade/value_search.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cout << "FAIL: " << what << '\n';
        ++failures;
    }
}

void check_close(double got, double want, const std::string& what) {
    if (std::fabs(got - want) > 1e-9) {
        std::cout << "FAIL: " << what << ": got " << got << ", want "
                  << want << '\n';
        ++failures;
    }
}

template <typename Fn>
void check_throws(Fn&& fn, const std::string& what) {
    bool threw = false;
    try {
        fn();
    } catch (const narcade::ValueEstimatorError&) {
        threw = true;
    }
    check(threw, what);
}

// The formula checkpoint: layer shapes in state-dict order for
// channels [16, 32], pool 2, hidden 64, values a deterministic
// function of the running index, biases on their own formula.
narcade::ValueCheckpoint formula_checkpoint() {
    narcade::ValueCheckpoint checkpoint;
    checkpoint.schema_version = 1;
    checkpoint.kind = narcade::kValueCheckpointKind;
    checkpoint.label = narcade::kValueEstimatorLabel;
    checkpoint.value_units = narcade::kValueEstimatorUnits;
    checkpoint.gamma = narcade::kValueGamma;
    checkpoint.encoder_variant = narcade::kValueEncoderVariant;
    checkpoint.channels = {16, 32};
    checkpoint.pool_size = 2;
    checkpoint.hidden = 64;
    checkpoint.weights_sha256 = std::string(64, 'a');
    const std::vector<std::pair<std::string,
                                std::vector<std::int64_t>>>
        shapes = {
            {"convs.0.weight", {16, 5, 3, 3}},
            {"convs.0.bias", {16}},
            {"convs.1.weight", {32, 16, 3, 3}},
            {"convs.1.bias", {32}},
            {"head1.weight", {64, 132}},
            {"head1.bias", {64}},
            {"head2.weight", {1, 64}},
            {"head2.bias", {1}},
        };
    std::int64_t index = 0;
    for (const auto& [name, shape] : shapes) {
        narcade::ValueLayer layer;
        layer.name = name;
        layer.shape = shape;
        std::int64_t count = 1;
        for (const std::int64_t dim : shape) {
            count *= dim;
        }
        for (std::int64_t i = 0; i < count; ++i, ++index) {
            if (shape.size() == 1) {
                layer.values.push_back(
                    static_cast<double>((index * 53 + 7) % 41 - 20) /
                    100.0);
            } else {
                layer.values.push_back(
                    static_cast<double>((index * 37 + 11) % 101 - 50) /
                    200.0);
            }
        }
        checkpoint.layers.push_back(std::move(layer));
    }
    return checkpoint;
}

std::uint8_t plane(const narcade::ValueEncoding& encoding, int channel,
                   int r, int c) {
    return encoding.spatial[static_cast<std::size_t>(
        (channel * 12 + r) * 12 + c)];
}

void check_encoding() {
    const std::vector<narcade::Cell> body = {{6, 4}, {6, 5}, {6, 6}};
    const narcade::ValueEncoding enc =
        narcade::encode_value_state(body, narcade::Cell{6, 9}, 1);
    check(plane(enc, 0, 6, 6) == 255 && plane(enc, 0, 6, 5) == 0,
          "head plane marks only the head");
    check(plane(enc, 1, 6, 4) == 255 && plane(enc, 1, 6, 5) == 255 &&
              plane(enc, 1, 6, 6) == 0,
          "body plane excludes the head");
    check(plane(enc, 2, 6, 9) == 255, "food plane");
    check(plane(enc, 3, 6, 4) == 255 && plane(enc, 3, 6, 5) == 0,
          "tail plane marks the tail");
    // Age plane on the 1/255 grid: 1/3, 2/3, 1 of 255 exactly.
    check(plane(enc, 4, 6, 4) == 85 && plane(enc, 4, 6, 5) == 170 &&
              plane(enc, 4, 6, 6) == 255,
          "age plane quantization at length 3");
    check(enc.heading == std::array<float, 4>{0.0f, 1.0f, 0.0f, 0.0f},
          "heading one-hot");

    // Round-half-to-even on the grid, as numpy.rint: at length 20
    // the tail reads 255/20 = 12.75 -> 13, segment 1 reads 25.5
    // -> 26, segment 5 reads 76.5 -> 76.
    std::vector<narcade::Cell> coil = {
        {2, 2}, {2, 3}, {2, 4}, {2, 5}, {2, 6}, {3, 6}, {4, 6},
        {4, 5}, {4, 4}, {4, 3}, {4, 2}, {5, 2}, {6, 2}, {6, 3},
        {6, 4}, {6, 5}, {6, 6}, {6, 7}, {5, 7}, {5, 8}};
    const narcade::ValueEncoding coil_enc =
        narcade::encode_value_state(coil, narcade::Cell{9, 9}, 0);
    check(plane(coil_enc, 4, 2, 2) == 13, "age tail at length 20");
    check(plane(coil_enc, 4, 2, 3) == 26, "age half rounds to even up");
    check(plane(coil_enc, 4, 3, 6) == 76,
          "age half rounds to even down");
    check(plane(coil_enc, 4, 5, 8) == 255, "age head at length 20");

    const narcade::ValueEncoding no_food = narcade::encode_value_state(
        body, std::nullopt, 1);
    bool food_empty = true;
    for (int r = 0; r < 12; ++r) {
        for (int c = 0; c < 12; ++c) {
            food_empty = food_empty && plane(no_food, 2, r, c) == 0;
        }
    }
    check(food_empty, "no food leaves the food plane empty");

    check_throws(
        [] { narcade::encode_value_state({}, narcade::Cell{0, 0}, 0); },
        "empty body refused");
    check_throws(
        [] {
            narcade::encode_value_state({{12, 0}}, narcade::Cell{0, 0},
                                        0);
        },
        "body cell off the board refused");
    check_throws(
        [] {
            narcade::encode_value_state({{0, 0}}, narcade::Cell{-1, 0},
                                        0);
        },
        "food cell off the board refused");
    check_throws(
        [] {
            narcade::encode_value_state({{0, 0}}, narcade::Cell{1, 1},
                                        4);
        },
        "heading outside 0..3 refused");
}

void check_predictions() {
    const narcade::FrozenValueEstimator estimator(
        formula_checkpoint());
    check(estimator.weights_sha256() == std::string(64, 'a'),
          "weights hash carried through");
    struct Case {
        std::vector<narcade::Cell> body;
        narcade::Cell food;
        int heading;
        double want;
        const char* name;
    };
    std::vector<narcade::Cell> long_body;
    for (int r = 0; r < 4; ++r) {
        if (r % 2 == 0) {
            for (int c = 0; c < 10; ++c) {
                long_body.push_back({r, c});
            }
        } else {
            for (int c = 9; c >= 0; --c) {
                long_body.push_back({r, c});
            }
        }
    }
    const std::vector<Case> cases = {
        {{{6, 4}, {6, 5}, {6, 6}}, {6, 9}, 1, 0.10324743160512292,
         "opening"},
        {{{2, 2}, {2, 3}, {2, 4}, {2, 5}, {2, 6}, {3, 6}, {4, 6},
          {4, 5}, {4, 4}, {4, 3}, {4, 2}, {5, 2}, {6, 2}, {6, 3},
          {6, 4}, {6, 5}, {6, 6}, {6, 7}, {5, 7}, {5, 8}},
         {9, 9},
         0,
         0.17974709397181865,
         "coil20"},
        {{{0, 0}}, {11, 11}, 2, 0.28413087663124315, "single"},
        {long_body, {11, 0}, 1, 0.12482114387676121, "long40"},
        {{{11, 9}, {11, 10}, {11, 11}}, {0, 0}, 3,
         0.1227571300044656, "edge"},
    };
    for (const Case& test_case : cases) {
        check_close(estimator(test_case.body, test_case.food,
                              test_case.heading, 12, 12),
                    test_case.want,
                    std::string("prediction ") + test_case.name);
        // The value-function signature the search arms take, walls
        // ignored as in Python.
        check_close(estimator(test_case.body, test_case.food,
                              test_case.heading, narcade::MctsWalls{},
                              12, 12),
                    test_case.want,
                    std::string("value-function prediction ") +
                        test_case.name);
    }
    check_close(estimator(cases[0].body, std::nullopt, 1, 12, 12), 0.0,
                "won board is worth exactly 0");
    check_throws(
        [&] { estimator(cases[0].body, cases[0].food, 1, 10, 12); },
        "non-12x12 board refused");
}

void check_clipping() {
    narcade::ValueCheckpoint high = formula_checkpoint();
    high.layers.back().values[0] = 100.0;
    const narcade::FrozenValueEstimator high_estimator(high);
    check_close(high_estimator({{6, 4}, {6, 5}, {6, 6}},
                               narcade::Cell{6, 9}, 1, 12, 12),
                20.0, "prediction clipped at the contract maximum");
    narcade::ValueCheckpoint low = formula_checkpoint();
    low.layers.back().values[0] = -100.0;
    const narcade::FrozenValueEstimator low_estimator(low);
    check_close(low_estimator({{6, 4}, {6, 5}, {6, 6}},
                              narcade::Cell{6, 9}, 1, 12, 12),
                0.0, "prediction clipped at zero");
}

void check_tamper_refusal() {
    const narcade::ValueCheckpoint good = formula_checkpoint();
    check(narcade::validate_value_checkpoint(good).layers.size() == 8,
          "formula checkpoint validates");
    const auto refused = [](narcade::ValueCheckpoint checkpoint,
                            const std::string& what) {
        check_throws(
            [&] { narcade::validate_value_checkpoint(checkpoint); },
            what);
    };
    narcade::ValueCheckpoint bad = good;
    bad.schema_version = 2;
    refused(bad, "schema version refused");
    bad = good;
    bad.kind = "other";
    refused(bad, "kind refused");
    bad = good;
    bad.label = "purely trained Grandmaster";
    refused(bad, "label refused");
    bad = good;
    bad.gamma = 0.9;
    refused(bad, "gamma refused");
    bad = good;
    bad.encoder_variant = "base";
    refused(bad, "encoder variant refused");
    bad = good;
    bad.channels = {};
    refused(bad, "empty channels refused");
    bad = good;
    bad.pool_size = 0;
    refused(bad, "zero pool refused");
    bad = good;
    bad.layers.pop_back();
    refused(bad, "missing layer refused");
    bad = good;
    std::swap(bad.layers[0], bad.layers[1]);
    refused(bad, "layer order refused");
    bad = good;
    bad.layers[0].shape = {16, 3, 3, 3};
    refused(bad, "layer shape refused");
    bad = good;
    bad.layers[0].values.pop_back();
    refused(bad, "truncated values refused");
    bad = good;
    bad.layers[0].values[0] =
        std::numeric_limits<double>::quiet_NaN();
    refused(bad, "non-finite value refused");
    bad = good;
    bad.weights_sha256 = "not-a-digest";
    refused(bad, "malformed weights hash refused");
    bad = good;
    bad.pool_size = std::numeric_limits<int>::max();
    refused(bad, "overflowing pool refused");
}

void check_search_integration() {
    // The estimator plugs into both native arms with no Python
    // call per leaf: value-only scores its three successors and
    // the hybrid counts one leaf evaluation per simulation.
    const narcade::FrozenValueEstimator estimator(
        formula_checkpoint());
    narcade::MctsState board;
    board.width = 12;
    board.height = 12;
    board.body = {{6, 4}, {6, 5}, {6, 6}};
    board.food = {6, 9};
    board.heading = 1;
    narcade::ValueOnlyPlayer value_only(estimator, 0);
    const int action = value_only.act(board);
    check(action >= 0 && action <= 2, "value-only action in range");
    check(value_only.last_value_evaluations() == 3,
          "value-only counts its evaluations");
    narcade::HybridPlayer hybrid(10, estimator, 0);
    const narcade::MctsSearchResult result =
        hybrid.search_with_stats(board);
    check(result.action >= 0 && result.action <= 2,
          "hybrid action in range");
    check(hybrid.last_value_evaluations() > 0 &&
              hybrid.last_value_evaluations() <= 10,
          "hybrid counts its leaf evaluations");
}

}  // namespace

int main() {
    check_encoding();
    check_predictions();
    check_clipping();
    check_tamper_refusal();
    check_search_integration();
    if (failures == 0) {
        std::cout << "value_estimator_unit_test: all checks passed\n";
        return 0;
    }
    std::cout << "value_estimator_unit_test: " << failures
              << " failure(s)\n";
    return 1;
}
