// risk_labels_unit_test: parity tests for the native cause-specific
// failure labeler (native/src/risk_labels.cpp) against the Python
// reference in src/narcade/risk_labels.py.
//
// Every expected value below was produced by the Python reference:
// escape volumes and feature rows for open, capped, boxed and
// board-edge states; label rows for hand-built wall, self-collision
// and timeout traces; the summary over those three rows; and a
// fixed 12-row training set whose head weights, predictions and
// evaluation metrics are frozen here. Rounded fields compare exact
// (both sides round half-even to the same digits); raw doubles use
// a 1e-9 tolerance.
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "narcade/risk_labels.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cout << "FAIL: " << what << '\n';
        ++failures;
    }
}

void check_near(double got, double want, const std::string& what) {
    if (std::fabs(got - want) > 1e-9) {
        std::cout << "FAIL: " << what << ": got " << got << ", want " << want
                  << '\n';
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

narcade::TraceStep step(std::vector<narcade::Cell> body, int heading,
                        narcade::Cell food, std::int64_t score, int action,
                        bool done = false,
                        std::optional<std::string> reason = std::nullopt) {
    narcade::TraceStep result;
    result.body = std::move(body);
    result.heading = heading;
    result.food = food;
    result.score = score;
    result.action = action;
    result.done = done;
    result.reason = std::move(reason);
    return result;
}

narcade::EpisodeTrace trace(std::string episode, int width, int height,
                            std::vector<narcade::TraceStep> steps,
                            std::string outcome, std::int64_t score,
                            std::int64_t final_length) {
    narcade::EpisodeTrace result;
    result.episode = std::move(episode);
    result.model_id = "m";
    result.width = width;
    result.height = height;
    result.steps = std::move(steps);
    result.outcome = std::move(outcome);
    result.score = score;
    result.final_length = final_length;
    return result;
}

}  // namespace

int main() {
    using narcade::Cell;

    // Escape volume: open board, cap, and a boxed head.
    check(narcade::escape_volume({{2, 0}, {2, 1}, {2, 2}}, 5, 5) == 23,
          "open escape volume");
    check(narcade::escape_volume({{2, 0}, {2, 1}, {2, 2}}, 5, 5, {}, 3) == 3,
          "capped escape volume");
    check(narcade::escape_volume({{0, 1}, {1, 1}, {1, 0}}, 3, 3,
                                 {{0, 0}, {2, 0}}) == 0,
          "boxed escape volume");

    // Feature rows: open board and board edge with an obstacle.
    const auto open_step =
        step({{2, 0}, {2, 1}, {2, 2}}, 1, Cell{2, 4}, 0, narcade::kStraight);
    const std::array<double, 7> open_features =
        narcade::risk_features(open_step, 5, 5);
    const std::array<double, 7> want_open{1.0, 0.12, 0.0, 0.25,
                                          0.25, 1.0, 0.125};
    for (std::size_t i = 0; i < want_open.size(); ++i) {
        check_near(open_features[i], want_open[i],
                   "open feature " + std::to_string(i));
    }
    const auto edge_step =
        step({{0, 2}, {0, 1}, {0, 0}}, 3, Cell{4, 4}, 3, narcade::kStraight);
    const std::array<double, 7> edge_features =
        narcade::risk_features(edge_step, 5, 5, {{1, 0}});
    const std::array<double, 7> want_edge{0.0, 0.12, 1.0, 1.0,
                                          0.25, 0.0, 0.875};
    for (std::size_t i = 0; i < want_edge.size(); ++i) {
        check_near(edge_features[i], want_edge[i],
                   "edge feature " + std::to_string(i));
    }

    // Label rows for the three hand-built traces.
    const auto wall_trace = trace(
        "wall-ep", 5, 5,
        {step({{2, 1}, {2, 2}, {2, 3}}, 1, Cell{0, 0}, 0,
              narcade::kStraight),
         step({{2, 2}, {2, 3}, {2, 4}}, 1, Cell{0, 0}, 0,
              narcade::kStraight, true, "death")},
        "death", 0, 3);
    const narcade::LabelRow wall = narcade::label_trace(wall_trace);
    check(wall.primary_cause == "wall", "wall primary cause");
    check(wall.labels.empty(), "wall contributing labels");
    check(wall.final_escape_volume == 23, "wall final escape");
    check_near(wall.final_escape_ratio, 7.6667, "wall escape ratio");
    check_near(wall.saturation_ratio, 0.12, "wall saturation");
    check(!wall.fatal_segment_index.has_value(), "wall fatal index none");
    check(wall.max_configuration_repeats == 1, "wall repeats");

    const auto trap_trace = trace(
        "trap-ep", 4, 4,
        {step({{1, 1}, {1, 2}, {2, 2}, {2, 1}, {2, 0}}, 0, Cell{0, 3}, 2,
              narcade::kRight, true, "death")},
        "death", 2, 5);
    const narcade::LabelRow trap = narcade::label_trace(trap_trace);
    check(trap.primary_cause == "self_collision", "trap primary cause");
    check(trap.labels ==
              std::vector<std::string>{"late_length_saturation"},
          "trap contributing labels");
    check(trap.fatal_segment_index.has_value() &&
              *trap.fatal_segment_index == 3,
          "trap fatal segment index");
    check(trap.final_escape_volume == 12, "trap final escape");
    check_near(trap.saturation_ratio, 0.3125, "trap saturation");

    const auto timeout_trace = trace(
        "to-ep", 5, 5,
        {step({{2, 0}, {2, 1}, {2, 2}}, 1, Cell{4, 4}, 1,
              narcade::kStraight, true, "timeout")},
        "timeout", 1, 3);
    const narcade::LabelRow timeout = narcade::label_trace(timeout_trace);
    check(timeout.primary_cause == "timeout", "timeout primary cause");

    // Summary over the three rows, frozen from Python.
    const narcade::LabelSummary summary =
        narcade::summarize_labels({wall, trap, timeout});
    check(summary.episodes == 3, "summary episodes");
    check_near(summary.mean_score, 1.0, "summary mean score");
    check_near(summary.median_score, 1.0, "summary median score");
    check_near(summary.mean_steps, 1.33, "summary mean steps");
    check_near(summary.death_rate, 0.6667, "summary death rate");
    check_near(summary.timeout_rate, 0.3333, "summary timeout rate");
    check_near(summary.win_rate, 0.0, "summary win rate");
    check_near(summary.mean_final_escape_ratio, 5.9111,
               "summary escape ratio");
    check_near(summary.mean_saturation_ratio, 0.1842,
               "summary saturation");
    // primary_causes order: win, timeout, wall, self_trap,
    // self_collision.
    check_near(summary.primary_cause_rates[2], 0.3333, "summary wall rate");
    check_near(summary.primary_cause_rates[4], 0.3333,
               "summary self-collision rate");
    // contributing order: food pursuit, saturation, loop, tail
    // timing, obstacle.
    check_near(summary.label_rates[1], 0.3333, "summary saturation rate");

    // Risk dataset censoring: the timeout trace contributes no rows
    // inside the horizon; the wall death labels both steps positive.
    const narcade::RiskDataset dataset =
        narcade::risk_dataset({wall_trace, timeout_trace});
    check(dataset.labels == std::vector<int>({1, 1}),
          "dataset censoring and labels");

    // AUC with and without ties.
    check_near(narcade::auc_score({0, 0, 1, 1}, {0.1, 0.4, 0.35, 0.8}),
               0.75, "auc");
    check_near(narcade::auc_score({0, 1}, {0.5, 0.5}), 0.5, "auc tie");

    // Fixed training set: frozen head, predictions, evaluation.
    const std::vector<std::array<double, 7>> rows = {
        {0.1, 0.2, 0.0, 0.5, 0.5, 0.5, 0.25},
        {0.9, 0.1, 0.0, 0.1, 0.2, 0.5, 0.0},
        {0.2, 0.8, 0.67, 0.9, 0.1, 0.0, 0.75},
        {0.8, 0.3, 0.33, 0.2, 0.4, 0.5, 0.125},
        {0.1, 0.2, 0.0, 0.5, 0.5, 0.5, 0.25},
        {0.9, 0.1, 0.0, 0.1, 0.2, 0.5, 0.0},
        {0.2, 0.8, 0.67, 0.9, 0.1, 0.0, 0.75},
        {0.8, 0.3, 0.33, 0.2, 0.4, 0.5, 0.125},
        {0.1, 0.2, 0.0, 0.5, 0.5, 0.5, 0.25},
        {0.9, 0.1, 0.0, 0.1, 0.2, 0.5, 0.0},
        {0.2, 0.8, 0.67, 0.9, 0.1, 0.0, 0.75},
        {0.8, 0.3, 0.33, 0.2, 0.4, 0.5, 0.125},
    };
    const std::vector<int> labels = {1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0};
    const narcade::RiskHead head = narcade::train_risk_head(rows, labels);
    const std::array<double, 7> want_weights{
        -2.885638, 0.24653, -0.748374, 1.812233,
        0.700037,  -0.565901, 1.206112};
    const std::array<double, 7> want_mean{0.5, 0.35, 0.25, 0.425,
                                          0.3, 0.375, 0.28125};
    const std::array<double, 7> want_scale{0.353553, 0.269258, 0.277399,
                                           0.311247, 0.158114, 0.216506,
                                           0.284701};
    for (std::size_t i = 0; i < want_weights.size(); ++i) {
        check_near(head.weights[i], want_weights[i],
                   "head weight " + std::to_string(i));
        check_near(head.mean[i], want_mean[i],
                   "head mean " + std::to_string(i));
        check_near(head.scale[i], want_scale[i],
                   "head scale " + std::to_string(i));
    }
    check_near(head.bias, 0.010714, "head bias");
    check(head.training_rows == 12, "head training rows");
    check_near(head.training_prevalence, 0.5, "head prevalence");

    const std::vector<double> predicted =
        narcade::risk_head_predict(head, rows);
    const std::array<double, 4> want_predicted{0.9907663214, 0.0012773047,
                                               0.9986201249, 0.0104007556};
    for (std::size_t i = 0; i < want_predicted.size(); ++i) {
        check_near(predicted[i], want_predicted[i],
                   "prediction " + std::to_string(i));
    }

    const narcade::RiskHeadEvaluation evaluation =
        narcade::evaluate_risk_head(head, rows, labels);
    check(evaluation.rows == 12, "evaluation rows");
    check_near(evaluation.auc, 1.0, "evaluation auc");
    check_near(evaluation.brier, 0.0, "evaluation brier");
    check_near(evaluation.base_rate_brier, 0.25, "evaluation base brier");
    check_near(evaluation.escape_only_auc, 1.0, "evaluation escape auc");

    // Validation mirrors Python.
    check_throws(
        [] {
            auto bad = trace("x", 5, 5, {}, "death", 0, 3);
            narcade::validate_trace(bad);
        },
        "empty trace refused");
    check_throws(
        [&] {
            auto bad = wall_trace;
            bad.schema_version = 2;
            narcade::validate_trace(bad);
        },
        "bad schema refused");
    check_throws(
        [&] {
            auto bad = wall_trace;
            bad.outcome = "timeout";
            narcade::validate_trace(bad);
        },
        "outcome disagreement refused");
    check_throws([] { narcade::summarize_labels({}); },
                 "empty summary refused");
    check_throws(
        [&] { narcade::train_risk_head(rows, std::vector<int>(12, 1)); },
        "single-class head refused");
    check_throws([] { narcade::auc_score({1, 1}, {0.1, 0.2}); },
                 "single-class auc refused");

    if (failures == 0) {
        std::cout << "risk_labels_unit_test: all checks passed\n";
        return 0;
    }
    std::cout << "risk_labels_unit_test: " << failures << " failures\n";
    return 1;
}
