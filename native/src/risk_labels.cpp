// Cause-specific failure labels: see risk_labels.hpp for the
// definitions. Every label is a deterministic function of the
// trace; nothing here reads or changes a policy.
#include "narcade/risk_labels.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

namespace narcade {
namespace {

constexpr int kDirs[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
constexpr int kActions[3] = {kStraight, kLeft, kRight};

bool contains(const std::vector<Cell>& cells, Cell cell) {
    return std::find(cells.begin(), cells.end(), cell) != cells.end();
}

bool inside(Cell cell, int width, int height) {
    return 0 <= cell.r && cell.r < height && 0 <= cell.c && cell.c < width;
}

// Python round(x, n): round-half-even on the scaled value.
double round_to(double value, int digits) {
    const double scale = std::pow(10.0, digits);
    return std::nearbyint(value * scale) / scale;
}

double mean_of(const std::vector<double>& values) {
    return std::accumulate(values.begin(), values.end(), 0.0) /
           static_cast<double>(values.size());
}

Cell attempted_cell(const TraceStep& step) {
    int heading = step.heading;
    if (step.action == kLeft) {
        heading = (heading + 3) % 4;
    } else if (step.action == kRight) {
        heading = (heading + 1) % 4;
    }
    const Cell head = step.body.back();
    return {head.r + kDirs[heading][0], head.c + kDirs[heading][1]};
}

// Relative actions that would kill from this state, under the
// environment's own collision rule: the tail vacates unless the
// move eats, and food never sits on the body, so a move into the
// tail cell always survives.
std::vector<int> lethal_moves(const TraceStep& step, int width, int height,
                              const std::vector<Cell>& obstacles) {
    std::vector<int> lethal;
    for (int action : kActions) {
        TraceStep probe = step;
        probe.action = action;
        const Cell cell = attempted_cell(probe);
        if (!inside(cell, width, height) || contains(obstacles, cell)) {
            lethal.push_back(action);
        } else if (contains(step.body, cell) &&
                   !(cell == step.body.front() &&
                     !(step.food.has_value() && cell == *step.food))) {
            lethal.push_back(action);
        }
    }
    return lethal;
}

int manhattan(Cell a, Cell b) {
    return std::abs(a.r - b.r) + std::abs(a.c - b.c);
}

double sigmoid(double value) {
    return 1.0 / (1.0 + std::exp(-std::clamp(value, -60.0, 60.0)));
}

}  // namespace

void validate_trace(const EpisodeTrace& trace) {
    if (trace.schema_version != kTraceSchemaVersion) {
        throw std::invalid_argument("unsupported trace schema " +
                                    std::to_string(trace.schema_version));
    }
    if (trace.steps.empty()) {
        throw std::invalid_argument("trace has no steps");
    }
    std::optional<std::int64_t> previous_score;
    for (std::size_t i = 0; i < trace.steps.size(); ++i) {
        const TraceStep& step = trace.steps[i];
        const std::string where = "step " + std::to_string(i) + ": ";
        std::set<std::pair<int, int>> unique;
        for (Cell cell : step.body) {
            unique.emplace(cell.r, cell.c);
        }
        if (step.body.size() < 3 || unique.size() != step.body.size()) {
            throw std::invalid_argument(where +
                                        "body must have unique cells");
        }
        for (Cell cell : step.body) {
            if (!inside(cell, trace.width, trace.height)) {
                throw std::invalid_argument(where + "body cell off board");
            }
            if (contains(trace.obstacles, cell)) {
                throw std::invalid_argument(where + "body cell on obstacle");
            }
        }
        for (std::size_t j = 1; j < step.body.size(); ++j) {
            if (manhattan(step.body[j - 1], step.body[j]) != 1) {
                throw std::invalid_argument(where +
                                            "body is not contiguous");
            }
        }
        if (step.heading < 0 || step.heading > 3) {
            throw std::invalid_argument(where + "bad heading");
        }
        if (step.action != kStraight && step.action != kLeft &&
            step.action != kRight) {
            throw std::invalid_argument(where + "bad action");
        }
        if (step.food.has_value()) {
            if (!inside(*step.food, trace.width, trace.height)) {
                throw std::invalid_argument(where + "food off board");
            }
            if (contains(step.body, *step.food) ||
                contains(trace.obstacles, *step.food)) {
                throw std::invalid_argument(where +
                                            "food on body or obstacle");
            }
        }
        if (previous_score.has_value() && step.score < *previous_score) {
            throw std::invalid_argument(where + "score decreased");
        }
        previous_score = step.score;
        if (step.done && i != trace.steps.size() - 1) {
            throw std::invalid_argument(where + "done before the final step");
        }
        if (!step.done && step.reason.has_value()) {
            throw std::invalid_argument(where +
                                        "reason on a non-terminal step");
        }
    }
    const TraceStep& last = trace.steps.back();
    if (!last.done) {
        throw std::invalid_argument(
            "trace does not end in a terminal step");
    }
    if (!last.reason.has_value() || trace.outcome != *last.reason) {
        throw std::invalid_argument(
            "trace outcome disagrees with the final step");
    }
    if (trace.outcome != "death" && trace.outcome != "win" &&
        trace.outcome != "timeout") {
        throw std::invalid_argument("unknown outcome " + trace.outcome);
    }
}

std::int64_t escape_volume(const std::vector<Cell>& body, int width,
                           int height,
                           const std::vector<Cell>& obstacles,
                           std::optional<std::int64_t> cap) {
    // Blocked: every segment except the vacating tail and the head
    // itself, which is the flood-fill source.
    std::set<std::pair<int, int>> blocked;
    for (std::size_t i = 1; i + 1 < body.size(); ++i) {
        blocked.emplace(body[i].r, body[i].c);
    }
    for (Cell cell : obstacles) {
        blocked.emplace(cell.r, cell.c);
    }
    const Cell head = body.back();
    std::set<std::pair<int, int>> seen{{head.r, head.c}};
    std::deque<Cell> queue{head};
    std::int64_t reached = 0;
    while (!queue.empty()) {
        const Cell current = queue.front();
        queue.pop_front();
        for (const auto& dir : kDirs) {
            const Cell cell{current.r + dir[0], current.c + dir[1]};
            if (seen.count({cell.r, cell.c}) ||
                blocked.count({cell.r, cell.c}) ||
                !inside(cell, width, height)) {
                continue;
            }
            seen.emplace(cell.r, cell.c);
            ++reached;
            if (cap.has_value() && reached >= *cap) {
                return reached;
            }
            queue.push_back(cell);
        }
    }
    return reached;
}

LabelRow label_trace(const EpisodeTrace& trace) {
    validate_trace(trace);
    const int width = trace.width;
    const int height = trace.height;
    const std::vector<TraceStep>& steps = trace.steps;
    const TraceStep& final = steps.back();
    const std::int64_t final_escape =
        escape_volume(final.body, width, height, trace.obstacles);

    // Capped at the body length: the labels only compare escape
    // volume against length, and the exact final volume above is
    // the one reported as a metric.
    std::vector<std::int64_t> escapes;
    escapes.reserve(steps.size());
    for (const TraceStep& step : steps) {
        escapes.push_back(escape_volume(
            step.body, width, height, trace.obstacles,
            static_cast<std::int64_t>(step.body.size())));
    }
    std::int64_t low_escape_steps = 0;
    for (std::size_t i = 0; i < steps.size(); ++i) {
        if (escapes[i] < static_cast<std::int64_t>(steps[i].body.size())) {
            ++low_escape_steps;
        }
    }

    // Transitions: where the head went, whether it approached food,
    // and whether it used the vacating tail cell.
    std::int64_t tail_timing_escapes = 0;
    std::int64_t food_pursuit_low_escape_steps = 0;
    std::optional<std::size_t> last_food_pursuit_step;
    for (std::size_t i = 0; i < steps.size(); ++i) {
        const TraceStep& step = steps[i];
        const Cell target = attempted_cell(step);
        const bool survived = !(step.done && trace.outcome == "death");
        if (survived && target == step.body.front()) {
            ++tail_timing_escapes;
        }
        if (!step.food.has_value()) {
            continue;
        }
        const bool approached =
            manhattan(target, *step.food) <
            manhattan(step.body.back(), *step.food);
        const bool ate = target == *step.food;
        if (!approached && !ate) {
            continue;
        }
        std::int64_t next_length = 0;
        std::int64_t next_escape = 0;
        if (i + 1 < steps.size()) {
            next_length =
                static_cast<std::int64_t>(steps[i + 1].body.size());
            next_escape = escapes[i + 1];
        } else {
            next_length = trace.final_length;
            next_escape = final_escape;
        }
        if (next_escape < next_length) {
            ++food_pursuit_low_escape_steps;
            last_food_pursuit_step = i;
        }
    }

    using Configuration =
        std::tuple<Cell, int, std::optional<Cell>, std::size_t,
                   std::int64_t>;
    std::map<Configuration, std::int64_t> configurations;
    for (const TraceStep& step : steps) {
        ++configurations[{step.body.back(), step.heading, step.food,
                          step.body.size(), step.score}];
    }
    std::int64_t max_configuration_repeats = 0;
    for (const auto& [config, count] : configurations) {
        max_configuration_repeats =
            std::max(max_configuration_repeats, count);
    }

    std::vector<std::string> labels;
    std::optional<std::int64_t> fatal_segment_index;
    std::string primary;
    if (trace.outcome == "win") {
        primary = "win";
    } else if (trace.outcome == "timeout") {
        primary = "timeout";
    } else {
        const Cell target = attempted_cell(final);
        if (!inside(target, width, height)) {
            primary = "wall";
        } else if (contains(trace.obstacles, target)) {
            primary = "wall";
            labels.push_back("obstacle_collision");
        } else if (contains(final.body, target)) {
            fatal_segment_index = static_cast<std::int64_t>(
                std::find(final.body.begin(), final.body.end(), target) -
                final.body.begin());
            const bool trapped =
                lethal_moves(final, width, height, trace.obstacles)
                        .size() == 3 ||
                final_escape <
                    static_cast<std::int64_t>(final.body.size());
            primary = trapped ? "self_trap" : "self_collision";
            if (*fatal_segment_index <= kTailTimingMaxIndex) {
                labels.push_back("body_tail_timing");
            }
        } else {
            throw std::invalid_argument(
                "death step has no lethal target cell");
        }
        if (last_food_pursuit_step.has_value() &&
            *last_food_pursuit_step >
                steps.size() - 1 -
                    static_cast<std::size_t>(kFoodPursuitWindow)) {
            labels.push_back("food_pursuit_low_escape");
        }
    }

    const double saturation_ratio =
        static_cast<double>(trace.final_length) / (width * height);
    if (saturation_ratio >= kSaturationFraction) {
        labels.push_back("late_length_saturation");
    }
    if (max_configuration_repeats >= kLoopMinRepeats) {
        labels.push_back("oscillatory_loop");
    }

    LabelRow row;
    row.episode = trace.episode;
    row.model_id = trace.model_id;
    row.primary_cause = primary;
    for (const std::string& label : contributing_labels()) {
        if (std::find(labels.begin(), labels.end(), label) != labels.end()) {
            row.labels.push_back(label);
        }
    }
    row.score = trace.score;
    row.steps = static_cast<std::int64_t>(steps.size());
    row.final_length = trace.final_length;
    row.saturation_ratio = round_to(saturation_ratio, 4);
    row.final_escape_volume = final_escape;
    row.final_escape_ratio = round_to(
        static_cast<double>(final_escape) /
            std::max<std::int64_t>(
                1, static_cast<std::int64_t>(final.body.size())),
        4);
    row.low_escape_step_fraction = round_to(
        static_cast<double>(low_escape_steps) /
            static_cast<double>(steps.size()),
        4);
    row.food_pursuit_low_escape_steps = food_pursuit_low_escape_steps;
    row.tail_timing_escapes = tail_timing_escapes;
    row.fatal_segment_index = fatal_segment_index;
    row.max_configuration_repeats = max_configuration_repeats;
    return row;
}

LabelSummary summarize_labels(const std::vector<LabelRow>& rows) {
    if (rows.empty()) {
        throw std::invalid_argument("cannot summarize zero labeled episodes");
    }
    const double n = static_cast<double>(rows.size());
    auto count_primary = [&](const std::string& cause) {
        return static_cast<double>(std::count_if(
            rows.begin(), rows.end(), [&](const LabelRow& row) {
                return row.primary_cause == cause;
            }));
    };
    std::vector<double> scores;
    std::vector<double> step_counts;
    std::vector<double> low_escape;
    std::vector<double> escape_ratio;
    std::vector<double> saturation;
    std::vector<double> tail_escapes;
    for (const LabelRow& row : rows) {
        scores.push_back(static_cast<double>(row.score));
        step_counts.push_back(static_cast<double>(row.steps));
        low_escape.push_back(row.low_escape_step_fraction);
        escape_ratio.push_back(row.final_escape_ratio);
        saturation.push_back(row.saturation_ratio);
        tail_escapes.push_back(
            static_cast<double>(row.tail_timing_escapes));
    }
    std::vector<double> sorted_scores = scores;
    std::sort(sorted_scores.begin(), sorted_scores.end());
    const std::size_t mid = sorted_scores.size() / 2;
    const double median = sorted_scores.size() % 2 == 1
                              ? sorted_scores[mid]
                              : (sorted_scores[mid - 1] + sorted_scores[mid]) /
                                    2.0;

    LabelSummary summary;
    summary.episodes = static_cast<std::int64_t>(rows.size());
    summary.mean_score = round_to(mean_of(scores), 4);
    summary.median_score = median;
    summary.mean_steps = round_to(mean_of(step_counts), 2);
    summary.death_rate = round_to(
        (count_primary("wall") + count_primary("self_trap") +
         count_primary("self_collision")) /
            n,
        4);
    summary.timeout_rate = round_to(count_primary("timeout") / n, 4);
    summary.win_rate = round_to(count_primary("win") / n, 4);
    for (const std::string& cause : primary_causes()) {
        summary.primary_cause_rates.push_back(
            round_to(count_primary(cause) / n, 4));
    }
    for (const std::string& label : contributing_labels()) {
        const double count = static_cast<double>(std::count_if(
            rows.begin(), rows.end(), [&](const LabelRow& row) {
                return std::find(row.labels.begin(), row.labels.end(),
                                 label) != row.labels.end();
            }));
        summary.label_rates.push_back(round_to(count / n, 4));
    }
    summary.mean_low_escape_step_fraction = round_to(mean_of(low_escape), 4);
    summary.mean_final_escape_ratio = round_to(mean_of(escape_ratio), 4);
    summary.mean_saturation_ratio = round_to(mean_of(saturation), 4);
    summary.tail_timing_escapes_per_episode =
        round_to(mean_of(tail_escapes), 4);
    return summary;
}

std::array<double, 7> risk_features(const TraceStep& step, int width,
                                    int height,
                                    const std::vector<Cell>& obstacles) {
    const Cell head = step.body.back();
    const std::int64_t volume = escape_volume(
        step.body, width, height, obstacles,
        2 * static_cast<std::int64_t>(step.body.size()));
    const double span = std::max(1, width + height - 2);
    const Cell food = step.food.value_or(head);
    const int wall_distance =
        std::min(std::min(head.r, head.c),
                 std::min(height - 1 - head.r, width - 1 - head.c));
    int blocked_neighbors = 0;
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) {
                continue;
            }
            const Cell cell{head.r + dr, head.c + dc};
            if (!inside(cell, width, height) ||
                contains(step.body, cell) || contains(obstacles, cell)) {
                ++blocked_neighbors;
            }
        }
    }
    const double length = static_cast<double>(step.body.size());
    return {
        std::min(static_cast<double>(volume) / std::max(1.0, length), 2.0) /
            2.0,
        length / (width * height),
        static_cast<double>(
            lethal_moves(step, width, height, obstacles).size()) /
            3.0,
        manhattan(head, food) / span,
        manhattan(head, step.body.front()) / span,
        wall_distance / std::max(1, std::min(width, height) / 2),
        blocked_neighbors / 8.0,
    };
}

RiskDataset risk_dataset(const std::vector<EpisodeTrace>& traces,
                         int horizon) {
    RiskDataset dataset;
    for (const EpisodeTrace& trace : traces) {
        validate_trace(trace);
        const std::int64_t terminal =
            static_cast<std::int64_t>(trace.steps.size()) - 1;
        for (std::size_t i = 0; i < trace.steps.size(); ++i) {
            const std::int64_t steps_to_end =
                terminal - static_cast<std::int64_t>(i);
            int label = 0;
            if (trace.outcome == "death") {
                label = steps_to_end <= horizon ? 1 : 0;
            } else if (steps_to_end <= horizon) {
                continue;
            }
            dataset.features.push_back(risk_features(
                trace.steps[i], trace.width, trace.height, trace.obstacles));
            dataset.labels.push_back(label);
        }
    }
    return dataset;
}

RiskHead train_risk_head(
    const std::vector<std::array<double, 7>>& features,
    const std::vector<int>& labels, int epochs, double lr, double l2) {
    if (features.empty() || features.size() != labels.size()) {
        throw std::invalid_argument(
            "feature rows must match RISK_FEATURE_NAMES");
    }
    const bool any_positive =
        std::any_of(labels.begin(), labels.end(),
                    [](int label) { return label == 1; });
    const bool any_negative =
        std::any_of(labels.begin(), labels.end(),
                    [](int label) { return label == 0; });
    if (!any_positive || !any_negative) {
        throw std::invalid_argument("risk head needs both classes present");
    }
    const double n = static_cast<double>(features.size());
    std::array<double, 7> mean{};
    std::array<double, 7> scale{};
    for (std::size_t j = 0; j < mean.size(); ++j) {
        double total = 0.0;
        for (const auto& row : features) {
            total += row[j];
        }
        mean[j] = total / n;
        double squared = 0.0;
        for (const auto& row : features) {
            squared += (row[j] - mean[j]) * (row[j] - mean[j]);
        }
        const double stddev = std::sqrt(squared / n);
        scale[j] = stddev > 0.0 ? stddev : 1.0;
    }
    std::vector<std::array<double, 7>> z(features.size());
    for (std::size_t i = 0; i < features.size(); ++i) {
        for (std::size_t j = 0; j < mean.size(); ++j) {
            z[i][j] = (features[i][j] - mean[j]) / scale[j];
        }
    }
    std::array<double, 7> weights{};
    double bias = 0.0;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        std::array<double, 7> grad_w{};
        double grad_b = 0.0;
        for (std::size_t i = 0; i < z.size(); ++i) {
            double logit = bias;
            for (std::size_t j = 0; j < weights.size(); ++j) {
                logit += z[i][j] * weights[j];
            }
            const double error = sigmoid(logit) - labels[i];
            for (std::size_t j = 0; j < weights.size(); ++j) {
                grad_w[j] += z[i][j] * error;
            }
            grad_b += error;
        }
        for (std::size_t j = 0; j < weights.size(); ++j) {
            weights[j] -= lr * (grad_w[j] / n + l2 * weights[j]);
        }
        bias -= lr * (grad_b / n);
    }
    RiskHead head;
    for (std::size_t j = 0; j < mean.size(); ++j) {
        head.mean[j] = round_to(mean[j], 6);
        head.scale[j] = round_to(scale[j], 6);
        head.weights[j] = round_to(weights[j], 6);
    }
    head.bias = round_to(bias, 6);
    head.horizon = kRiskHeadHorizon;
    head.training_rows = static_cast<std::int64_t>(features.size());
    head.training_prevalence = round_to(
        static_cast<double>(std::count(labels.begin(), labels.end(), 1)) / n,
        4);
    return head;
}

std::vector<double> risk_head_predict(
    const RiskHead& head,
    const std::vector<std::array<double, 7>>& features) {
    std::vector<double> predicted;
    predicted.reserve(features.size());
    for (const auto& row : features) {
        double logit = head.bias;
        for (std::size_t j = 0; j < row.size(); ++j) {
            logit += (row[j] - head.mean[j]) / head.scale[j] * head.weights[j];
        }
        predicted.push_back(sigmoid(logit));
    }
    return predicted;
}

double auc_score(const std::vector<int>& labels,
                 const std::vector<double>& scores) {
    std::vector<std::pair<double, int>> pairs;
    pairs.reserve(labels.size());
    std::int64_t n_pos = 0;
    for (std::size_t i = 0; i < labels.size(); ++i) {
        pairs.emplace_back(scores[i], labels[i]);
        if (labels[i] == 1) {
            ++n_pos;
        }
    }
    const std::int64_t n_neg =
        static_cast<std::int64_t>(labels.size()) - n_pos;
    if (n_pos == 0 || n_neg == 0) {
        throw std::invalid_argument("AUC needs both classes present");
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    double rank_sum = 0.0;
    std::size_t i = 0;
    while (i < pairs.size()) {
        std::size_t j = i;
        while (j < pairs.size() && pairs[j].first == pairs[i].first) {
            ++j;
        }
        const double average_rank =
            (static_cast<double>(i) + 1.0 + static_cast<double>(j)) / 2.0;
        std::int64_t positives = 0;
        for (std::size_t k = i; k < j; ++k) {
            if (pairs[k].second == 1) {
                ++positives;
            }
        }
        rank_sum += average_rank * static_cast<double>(positives);
        i = j;
    }
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) /
           static_cast<double>(n_pos * n_neg);
}

RiskHeadEvaluation evaluate_risk_head(
    const RiskHead& head,
    const std::vector<std::array<double, 7>>& features,
    const std::vector<int>& labels) {
    const std::vector<double> predicted = risk_head_predict(head, features);
    const double n = static_cast<double>(labels.size());
    double brier = 0.0;
    double base_brier = 0.0;
    std::vector<double> escape_ranking;
    escape_ranking.reserve(features.size());
    for (std::size_t i = 0; i < labels.size(); ++i) {
        brier += (predicted[i] - labels[i]) * (predicted[i] - labels[i]);
        base_brier += (head.training_prevalence - labels[i]) *
                      (head.training_prevalence - labels[i]);
        escape_ranking.push_back(-features[i][0]);
    }
    RiskHeadEvaluation evaluation;
    evaluation.rows = static_cast<std::int64_t>(labels.size());
    evaluation.prevalence = round_to(
        static_cast<double>(std::count(labels.begin(), labels.end(), 1)) / n,
        4);
    evaluation.auc = round_to(auc_score(labels, predicted), 4);
    evaluation.brier = round_to(brier / n, 4);
    evaluation.base_rate_brier = round_to(base_brier / n, 4);
    evaluation.escape_only_auc =
        round_to(auc_score(labels, escape_ranking), 4);
    return evaluation;
}

}  // namespace narcade
