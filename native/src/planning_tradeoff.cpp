// planning_tradeoff.cpp: C++20 port of the measurement contract in
// src/narcade/planning_tradeoff.py. The Python module is the
// semantics authority, including row validation, the nearest-rank
// percentile rule, and deterministic selection tie-breaking.
#include "narcade/planning_tradeoff.hpp"

#include <algorithm>
#include <cmath>
#include <map>

namespace narcade {
namespace {

void validate_row(const TradeoffRow& row, const std::string& where) {
    if (row.decision_seconds.empty()) {
        throw PlanningTradeoffError(
            where + ": decision_seconds must be a non-empty list");
    }
    if (row.decisions !=
        static_cast<std::int64_t>(row.decision_seconds.size())) {
        throw PlanningTradeoffError(
            where + ": decisions " + std::to_string(row.decisions) +
            " does not match " +
            std::to_string(row.decision_seconds.size()) +
            " recorded latencies");
    }
    for (const double latency : row.decision_seconds) {
        if (!std::isfinite(latency) || latency < 0.0) {
            throw PlanningTradeoffError(
                where + ": latencies must be finite and non-negative");
        }
    }
    const std::pair<const char*, std::int64_t> counters[] = {
        {"score", row.score},
        {"steps", row.steps},
        {"simulations_completed", row.simulations_completed},
        {"nodes_created_total", row.nodes_created_total},
        {"nodes_created_max", row.nodes_created_max},
        {"deadline_hits", row.deadline_hits},
        {"node_budget_hits", row.node_budget_hits},
        {"value_evaluations", row.value_evaluations},
    };
    for (const auto& [field, value] : counters) {
        if (value < 0) {
            throw PlanningTradeoffError(
                where + ": " + field +
                " must be a non-negative int, got " +
                std::to_string(value));
        }
    }
}

double mean_of(const std::vector<double>& values) {
    double total = 0.0;
    for (const double value : values) {
        total += value;
    }
    return total / static_cast<double>(values.size());
}

}  // namespace

double tradeoff_percentile(const std::vector<double>& values,
                           double q) {
    if (values.empty()) {
        throw PlanningTradeoffError(
            "percentile of an empty list is undefined");
    }
    if (!(0.0 <= q && q <= 1.0)) {
        throw PlanningTradeoffError(
            "percentile q must be in [0, 1]");
    }
    std::vector<double> ordered = values;
    std::sort(ordered.begin(), ordered.end());
    const std::size_t index = std::min(
        ordered.size() - 1,
        static_cast<std::size_t>(
            q * static_cast<double>(ordered.size())));
    return ordered[index];
}

ArmSummary summarize_arm_rows(const std::vector<TradeoffRow>& rows) {
    if (rows.empty()) {
        throw PlanningTradeoffError("arm has no episode rows");
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        validate_row(rows[i], "row " + std::to_string(i));
    }
    std::vector<double> latencies;
    std::vector<double> scores;
    std::vector<double> steps;
    std::int64_t decisions = 0;
    std::int64_t simulations = 0;
    std::int64_t nodes_total = 0;
    std::int64_t deadline_hits = 0;
    std::int64_t node_budget_hits = 0;
    std::int64_t value_evaluations = 0;
    ArmSummary summary;
    summary.episodes = static_cast<std::int64_t>(rows.size());
    for (const TradeoffRow& row : rows) {
        latencies.insert(latencies.end(), row.decision_seconds.begin(),
                         row.decision_seconds.end());
        scores.push_back(static_cast<double>(row.score));
        steps.push_back(static_cast<double>(row.steps));
        decisions += row.decisions;
        simulations += row.simulations_completed;
        nodes_total += row.nodes_created_total;
        deadline_hits += row.deadline_hits;
        node_budget_hits += row.node_budget_hits;
        value_evaluations += row.value_evaluations;
        summary.nodes_max =
            std::max(summary.nodes_max, row.nodes_created_max);
    }
    const double decision_count = static_cast<double>(decisions);
    summary.mean_score = mean_of(scores);
    summary.mean_steps = mean_of(steps);
    summary.decisions = decisions;
    summary.mean_seconds = mean_of(latencies);
    summary.p50_seconds = tradeoff_percentile(latencies, 0.5);
    summary.p95_seconds = tradeoff_percentile(latencies, 0.95);
    summary.simulations_per_decision =
        static_cast<double>(simulations) / decision_count;
    summary.nodes_per_decision =
        static_cast<double>(nodes_total) / decision_count;
    summary.deadline_hit_rate =
        static_cast<double>(deadline_hits) / decision_count;
    summary.node_budget_hit_rate =
        static_cast<double>(node_budget_hits) / decision_count;
    summary.value_evaluations_per_decision =
        static_cast<double>(value_evaluations) / decision_count;
    return summary;
}

LatencySelection select_under_latency_budget(
    const std::map<std::string, ArmSummary>& summaries,
    double p95_budget_seconds) {
    if (!std::isfinite(p95_budget_seconds) ||
        p95_budget_seconds <= 0.0) {
        throw PlanningTradeoffError(
            "p95 budget must be positive and finite");
    }
    LatencySelection selection;
    selection.p95_budget_seconds = p95_budget_seconds;
    // std::map iterates in arm-name order, matching Python's sorted
    // eligible list.
    for (const auto& [arm, summary] : summaries) {
        if (summary.p95_seconds <= p95_budget_seconds) {
            selection.eligible.push_back(arm);
        }
    }
    if (selection.eligible.empty()) {
        return selection;
    }
    const std::string* best = nullptr;
    for (const std::string& arm : selection.eligible) {
        if (best == nullptr) {
            best = &arm;
            continue;
        }
        const ArmSummary& candidate = summaries.at(arm);
        const ArmSummary& current = summaries.at(*best);
        // Highest mean score, then lower p95, then arm name (the
        // eligible list is already name-sorted, so a full tie keeps
        // the earlier name).
        if (candidate.mean_score > current.mean_score ||
            (candidate.mean_score == current.mean_score &&
             candidate.p95_seconds < current.p95_seconds)) {
            best = &arm;
        }
    }
    selection.selected = *best;
    return selection;
}

PairedDifference paired_difference(
    const std::vector<TradeoffRow>& rows_a,
    const std::vector<TradeoffRow>& rows_b) {
    std::map<std::int64_t, std::int64_t> by_index_a;
    std::map<std::int64_t, std::int64_t> by_index_b;
    for (const TradeoffRow& row : rows_a) {
        by_index_a[row.index] = row.score;
    }
    for (const TradeoffRow& row : rows_b) {
        by_index_b[row.index] = row.score;
    }
    bool same_indices = by_index_a.size() == by_index_b.size();
    if (same_indices) {
        auto it_a = by_index_a.begin();
        auto it_b = by_index_b.begin();
        for (; it_a != by_index_a.end(); ++it_a, ++it_b) {
            if (it_a->first != it_b->first) {
                same_indices = false;
                break;
            }
        }
    }
    if (!same_indices) {
        throw PlanningTradeoffError(
            "paired difference needs identical episode indices");
    }
    PairedDifference out;
    std::vector<double> differences;
    for (const auto& [index, score_a] : by_index_a) {
        const std::int64_t diff = score_a - by_index_b.at(index);
        out.differences.push_back(diff);
        differences.push_back(static_cast<double>(diff));
        if (diff > 0) {
            out.ahead += 1;
        } else if (diff == 0) {
            out.tied += 1;
        } else {
            out.behind += 1;
        }
    }
    if (differences.empty()) {
        // Python's statistics.mean refuses an empty difference list;
        // an unpaired comparison with no episodes is not a result.
        throw PlanningTradeoffError(
            "paired difference needs at least one episode");
    }
    out.episodes = static_cast<std::int64_t>(out.differences.size());
    out.mean_difference = mean_of(differences);
    return out;
}

}  // namespace narcade
