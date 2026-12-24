// planning_tradeoff_unit_test: parity tests for the native
// planning-versus-inference measurement contract
// (native/src/planning_tradeoff.cpp) against the Python reference
// in src/narcade/planning_tradeoff.py.
//
// Expected values come from the Python reference for three
// hand-built episode rows, nearest-rank percentiles, latency
// selection at three budgets (including the no-arm-fits verdict and
// a score tie broken by p95), and a paired difference.
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "narcade/planning_tradeoff.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cout << "FAIL: " << what << '\n';
        ++failures;
    }
}

void check_close(double got, double want, const std::string& what) {
    if (std::fabs(got - want) > 1e-12) {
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
    } catch (const narcade::PlanningTradeoffError&) {
        threw = true;
    }
    check(threw, what);
}

narcade::TradeoffRow row(std::int64_t index, std::int64_t score,
                         std::int64_t steps,
                         std::vector<double> latencies,
                         std::int64_t simulations,
                         std::int64_t nodes_total,
                         std::int64_t nodes_max,
                         std::int64_t deadline_hits,
                         std::int64_t node_budget_hits,
                         std::int64_t value_evaluations) {
    narcade::TradeoffRow out;
    out.index = index;
    out.env_key = static_cast<std::uint64_t>(100 + index);
    out.policy_key = static_cast<std::uint64_t>(200 + index);
    out.score = score;
    out.steps = steps;
    out.decisions = static_cast<std::int64_t>(latencies.size());
    out.decision_seconds = std::move(latencies);
    out.simulations_completed = simulations;
    out.nodes_created_total = nodes_total;
    out.nodes_created_max = nodes_max;
    out.deadline_hits = deadline_hits;
    out.node_budget_hits = node_budget_hits;
    out.value_evaluations = value_evaluations;
    return out;
}

std::vector<narcade::TradeoffRow> arm_rows() {
    return {row(0, 20, 100, {0.01, 0.02, 0.03}, 240, 300, 50, 1, 0,
                10),
            row(1, 26, 120, {0.04, 0.05}, 160, 200, 40, 0, 2, 20),
            row(2, 18, 90, {0.005}, 80, 90, 30, 0, 0, 0)};
}

}  // namespace

int main() {
    // Nearest-rank percentiles (Python).
    check_close(narcade::tradeoff_percentile({3, 1, 2, 10}, 0.0), 1,
                "percentile q0");
    check_close(narcade::tradeoff_percentile({3, 1, 2, 10}, 0.5), 3,
                "percentile median");
    check_close(narcade::tradeoff_percentile({3, 1, 2, 10}, 0.95),
                10, "percentile p95");
    check_close(narcade::tradeoff_percentile({3, 1, 2, 10}, 1.0), 10,
                "percentile q1");
    check_throws([] { narcade::tradeoff_percentile({}, 0.5); },
                 "empty percentile refused");
    check_throws(
        [] { narcade::tradeoff_percentile({1.0}, 1.5); },
        "percentile q above 1 refused");

    // Arm summary recomputed from rows (Python).
    const auto rows = arm_rows();
    const narcade::ArmSummary summary =
        narcade::summarize_arm_rows(rows);
    check(summary.episodes == 3 && summary.decisions == 6,
          "summary counts");
    check_close(summary.mean_score, 21.333333333333332,
                "summary mean score");
    check_close(summary.mean_steps, 103.33333333333333,
                "summary mean steps");
    check_close(summary.mean_seconds, 0.025833333333333333,
                "summary mean seconds");
    check_close(summary.p50_seconds, 0.03, "summary p50");
    check_close(summary.p95_seconds, 0.05, "summary p95");
    check_close(summary.simulations_per_decision, 80.0,
                "summary simulations per decision");
    check_close(summary.nodes_per_decision, 98.33333333333333,
                "summary nodes per decision");
    check(summary.nodes_max == 50, "summary nodes max");
    check_close(summary.deadline_hit_rate, 0.16666666666666666,
                "summary deadline hit rate");
    check_close(summary.node_budget_hit_rate, 0.3333333333333333,
                "summary node budget hit rate");
    check_close(summary.value_evaluations_per_decision, 5.0,
                "summary value evaluations per decision");

    // Row validation rejects corrupt rows instead of averaging them.
    check_throws([] { narcade::summarize_arm_rows({}); },
                 "empty arm refused");
    auto bad = arm_rows();
    bad[0].decisions = 99;
    check_throws([&] { narcade::summarize_arm_rows(bad); },
                 "decisions mismatch refused");
    bad = arm_rows();
    bad[1].decision_seconds[0] = -0.01;
    check_throws([&] { narcade::summarize_arm_rows(bad); },
                 "negative latency refused");
    bad = arm_rows();
    bad[2].decision_seconds[0] =
        std::numeric_limits<double>::quiet_NaN();
    check_throws([&] { narcade::summarize_arm_rows(bad); },
                 "NaN latency refused");
    bad = arm_rows();
    bad[0].simulations_completed = -1;
    check_throws([&] { narcade::summarize_arm_rows(bad); },
                 "negative counter refused");
    bad = arm_rows();
    bad[0].decision_seconds.clear();
    bad[0].decisions = 0;
    check_throws([&] { narcade::summarize_arm_rows(bad); },
                 "empty latencies refused");

    // Latency selection (Python): budget first, score second, ties
    // by lower p95; no fit selects nothing.
    std::map<std::string, narcade::ArmSummary> summaries;
    summaries["slow"].mean_score = 30.0;
    summaries["slow"].p95_seconds = 0.09;
    summaries["fast"].mean_score = 25.0;
    summaries["fast"].p95_seconds = 0.02;
    summaries["mid"].mean_score = 25.0;
    summaries["mid"].p95_seconds = 0.01;
    const auto none_fit =
        narcade::select_under_latency_budget(summaries, 0.005);
    check(none_fit.eligible.empty() && !none_fit.selected.has_value(),
          "no arm fits selects nothing");
    const auto tight =
        narcade::select_under_latency_budget(summaries, 0.02);
    check(tight.eligible ==
              std::vector<std::string>{"fast", "mid"},
          "eligible arms name-sorted, boundary included");
    check(tight.selected.has_value() && *tight.selected == "mid",
          "score tie breaks by lower p95");
    const auto roomy =
        narcade::select_under_latency_budget(summaries, 0.1);
    check(roomy.selected.has_value() && *roomy.selected == "slow",
          "highest score wins when it fits");
    check_throws(
        [&] { narcade::select_under_latency_budget(summaries, 0.0); },
        "zero budget refused");
    check_throws(
        [&] {
            narcade::select_under_latency_budget(
                summaries, std::numeric_limits<double>::infinity());
        },
        "infinite budget refused");

    // Paired difference (Python): same indices, per-episode diffs.
    auto rows_b = arm_rows();
    rows_b[0].score -= 2;
    rows_b[2].score += 3;
    const auto paired = narcade::paired_difference(rows, rows_b);
    check(paired.episodes == 3 && paired.ahead == 1 &&
              paired.tied == 1 && paired.behind == 1,
          "paired split");
    check_close(paired.mean_difference, -0.3333333333333333,
                "paired mean difference");
    check(paired.differences ==
              std::vector<std::int64_t>{2, 0, -3},
          "paired differences in index order");
    auto mismatched = arm_rows();
    mismatched[2].index = 99;
    check_throws(
        [&] { narcade::paired_difference(rows, mismatched); },
        "mismatched indices refused");

    if (failures != 0) {
        std::cout << failures
                  << " planning tradeoff parity failure(s)\n";
        return 1;
    }
    std::cout << "planning tradeoff parity: all checks passed\n";
    return 0;
}
