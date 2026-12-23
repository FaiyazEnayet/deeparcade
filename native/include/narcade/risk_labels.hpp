// Cause-specific failure labels: a C++20 port of
// src/narcade/risk_labels.py (the semantics authority), minus
// record_episode (playing an episode stays with the env owners) and
// the document-text helpers. Everything here is a deterministic
// function of a recorded trace: escape volume, trace validation,
// cause labeling, label summaries, risk features, the auxiliary
// terminal-risk head (deterministic logistic regression), AUC and
// head evaluation.
//
// This is a diagnostic labeler over recorded states. It contains no
// move rules and no policy reads it: nothing here changes how any
// tier plays. The risk head predicts death within a fixed horizon
// from state features and is never wired into a policy.
//
// Parity is gated on native/tests/risk_labels_unit_test.cpp, whose
// expected values were produced by the Python reference for
// hand-built wall, self-collision and timeout traces, feature rows
// at the board edge and in the open, and a fixed training set whose
// head weights, predictions and evaluation metrics are frozen there.
#ifndef NARCADE_RISK_LABELS_HPP
#define NARCADE_RISK_LABELS_HPP

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "narcade/snake.hpp"  // Cell, kStraight, kLeft, kRight

namespace narcade {

// risk_labels.py constants.
inline constexpr int kTraceSchemaVersion = 1;
inline constexpr int kFoodPursuitWindow = 5;
inline constexpr double kSaturationFraction = 0.25;
inline constexpr int kLoopMinRepeats = 3;
inline constexpr int kTailTimingMaxIndex = 2;
inline constexpr int kRiskHeadHorizon = 10;

inline const std::vector<std::string>& primary_causes() {
    static const std::vector<std::string> causes = {
        "win", "timeout", "wall", "self_trap", "self_collision"};
    return causes;
}

inline const std::vector<std::string>& contributing_labels() {
    static const std::vector<std::string> labels = {
        "food_pursuit_low_escape", "late_length_saturation",
        "oscillatory_loop", "body_tail_timing", "obstacle_collision"};
    return labels;
}

// One recorded step: the state before the action, then the action
// and whether it ended the episode (Python trace step dict).
struct TraceStep {
    std::vector<Cell> body;  // tail-first, head last
    int heading = 1;
    std::optional<Cell> food;
    std::int64_t score = 0;
    int action = kStraight;
    bool done = false;
    std::optional<std::string> reason;  // set only on the final step
};

// One recorded episode (Python trace dict, schema version 1).
struct EpisodeTrace {
    int schema_version = kTraceSchemaVersion;
    std::string episode;
    std::string model_id;
    int width = 0;
    int height = 0;
    std::vector<Cell> obstacles;
    std::vector<TraceStep> steps;
    std::string outcome;  // "death", "win" or "timeout"
    std::int64_t score = 0;
    std::int64_t final_length = 0;
};

// Reject a malformed trace instead of labeling it. Throws
// std::invalid_argument naming the first inconsistency found,
// mirroring validate_trace.
void validate_trace(const EpisodeTrace& trace);

// Free cells reachable from the head, tail cell treated as free.
// Body cells other than the tail and obstacle cells block the flood
// fill. The head cell itself is not counted, so a head with every
// neighbor blocked has escape volume 0. With `cap` the count stops
// at the cap, which is all a low-escape comparison needs.
std::int64_t escape_volume(const std::vector<Cell>& body, int width,
                           int height,
                           const std::vector<Cell>& obstacles = {},
                           std::optional<std::int64_t> cap = std::nullopt);

// Deterministic cause labels and survival metrics for one trace
// (Python label_trace return dict; ratios rounded to 4 decimals as
// in Python).
struct LabelRow {
    std::string episode;
    std::string model_id;
    std::string primary_cause;
    std::vector<std::string> labels;  // contributing, canonical order
    std::int64_t score = 0;
    std::int64_t steps = 0;
    std::int64_t final_length = 0;
    double saturation_ratio = 0.0;
    std::int64_t final_escape_volume = 0;
    double final_escape_ratio = 0.0;
    double low_escape_step_fraction = 0.0;
    std::int64_t food_pursuit_low_escape_steps = 0;
    std::int64_t tail_timing_escapes = 0;
    std::optional<std::int64_t> fatal_segment_index;
    std::int64_t max_configuration_repeats = 0;
};

LabelRow label_trace(const EpisodeTrace& trace);

// Score alongside terminal-risk metrics for one model version.
// Every rate is over the same episodes as the score statistics, so
// a higher score bought with more self-traps or more loops reads
// that way in one row. Rates align with primary_causes() and
// contributing_labels() order.
struct LabelSummary {
    std::int64_t episodes = 0;
    double mean_score = 0.0;
    double median_score = 0.0;
    double mean_steps = 0.0;
    double death_rate = 0.0;
    double timeout_rate = 0.0;
    double win_rate = 0.0;
    std::vector<double> primary_cause_rates;
    std::vector<double> label_rates;
    double mean_low_escape_step_fraction = 0.0;
    double mean_final_escape_ratio = 0.0;
    double mean_saturation_ratio = 0.0;
    double tail_timing_escapes_per_episode = 0.0;
};

LabelSummary summarize_labels(const std::vector<LabelRow>& rows);

// --- Auxiliary terminal-risk head (separately measured) ---

inline const std::array<std::string, 7>& risk_feature_names() {
    static const std::array<std::string, 7> names = {
        "escape_ratio_capped",   "length_ratio",
        "lethal_move_fraction",  "food_distance_ratio",
        "tail_distance_ratio",   "wall_distance_ratio",
        "neighbor_blocked_fraction"};
    return names;
}

// State features for the auxiliary head, all in [0, 1] or capped
// there. Escape ratio is capped at 2 before scaling so a wide-open
// board does not dominate the fit.
std::array<double, 7> risk_features(
    const TraceStep& step, int width, int height,
    const std::vector<Cell>& obstacles = {});

// (features, labels) for death within `horizon` steps. A step is
// positive when the episode ends in death at most `horizon` steps
// later. Steps within the horizon of a win or timeout ending are
// censored and excluded, since death after the ending is
// unobserved; the fatal step itself is included, as the state
// before the fatal action is exactly what a risk head would score.
struct RiskDataset {
    std::vector<std::array<double, 7>> features;
    std::vector<int> labels;
};

RiskDataset risk_dataset(const std::vector<EpisodeTrace>& traces,
                         int horizon = kRiskHeadHorizon);

// Trained head (Python train_risk_head return dict; mean, scale,
// weights and bias rounded to 6 decimals, prevalence to 4, exactly
// as Python stores them, and prediction uses the stored values).
struct RiskHead {
    std::array<double, 7> mean{};
    std::array<double, 7> scale{};
    std::array<double, 7> weights{};
    double bias = 0.0;
    int horizon = kRiskHeadHorizon;
    std::int64_t training_rows = 0;
    double training_prevalence = 0.0;
};

// Deterministic logistic regression by full-batch gradient descent.
// Fixed initialization at zero, fixed epoch count, feature
// standardization from the training rows only, so the same traces
// always produce the same head. Throws std::invalid_argument when
// only one class is present.
RiskHead train_risk_head(
    const std::vector<std::array<double, 7>>& features,
    const std::vector<int>& labels, int epochs = 300, double lr = 0.5,
    double l2 = 1e-3);

std::vector<double> risk_head_predict(
    const RiskHead& head,
    const std::vector<std::array<double, 7>>& features);

// Rank AUC with ties counted as half, computed exactly by average
// ranks: AUC = (sum of positive ranks - P(P+1)/2) / (P*N). Throws
// std::invalid_argument when only one class is present.
double auc_score(const std::vector<int>& labels,
                 const std::vector<double>& scores);

// Held-out metrics for the head next to two references: the
// constant training prevalence and a single-feature escape-volume
// ranking. AUC measures ranking, Brier score measures calibration;
// both are reported because a head can rank well and still be
// badly calibrated.
struct RiskHeadEvaluation {
    std::int64_t rows = 0;
    double prevalence = 0.0;
    double auc = 0.0;
    double brier = 0.0;
    double base_rate_brier = 0.0;
    double escape_only_auc = 0.0;
};

RiskHeadEvaluation evaluate_risk_head(
    const RiskHead& head,
    const std::vector<std::array<double, 7>>& features,
    const std::vector<int>& labels);

}  // namespace narcade

#endif  // NARCADE_RISK_LABELS_HPP
