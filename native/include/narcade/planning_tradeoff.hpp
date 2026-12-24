// Planning versus inference tradeoff: a C++20 port of the
// measurement contract in src/narcade/planning_tradeoff.py (the
// semantics authority, Stage 3 DA5), minus the JSON document
// assembly and validation, which stay with the Python owners of
// runs/da5_planning_tradeoff.json.
//
// Raw score does not compare an 80-simulation MCTS move with a
// single greedy or learned inference step fairly: they spend
// different compute per decision. Every arm plays the same fixed
// episode keys on the same board, and every summary here recomputes
// from the stored per-episode rows, so a stored number that no
// longer matches its rows is rejected instead of quoted. Arms are
// judged against a p95 move-latency budget first and score second,
// the same rule the playable game uses: a slower arm that scores
// more is not automatically the better configuration.
// select_under_latency_budget is that verdict, applied at several
// budgets so the tradeoff curve, not one operating point, is the
// result.
//
// Provenance: rows are measured play on the stated board and seeds.
// Latencies are wall-clock on the measuring machine; scores,
// simulation counts and node counts are exact for the recorded
// seeds, except deadline-truncated arms, whose completed simulation
// count depends on machine load by design and is reported per
// decision rather than assumed.
//
// The Python module remains the reference and the fallback; nothing
// activates by default. Parity is gated on
// native/tests/planning_tradeoff_unit_test.cpp, whose expected
// values come from the Python reference for hand-built arm rows,
// latency selection at three budgets, and a paired difference.
#ifndef NARCADE_PLANNING_TRADEOFF_HPP
#define NARCADE_PLANNING_TRADEOFF_HPP

#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace narcade {

// A tradeoff row or summary failed validation (Python
// PlanningTradeoffError, a ValueError).
class PlanningTradeoffError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

// One measured episode row for one arm: the Python row dict's
// fields, typed. decision_seconds holds one latency per decision,
// so decisions must equal its length; the counters are exact
// non-negative counts for the recorded seed.
struct TradeoffRow {
    std::int64_t index = 0;
    std::uint64_t env_key = 0;
    std::uint64_t policy_key = 0;
    std::int64_t score = 0;
    std::int64_t steps = 0;
    std::int64_t decisions = 0;
    std::vector<double> decision_seconds;
    std::int64_t simulations_completed = 0;
    std::int64_t nodes_created_total = 0;
    std::int64_t nodes_created_max = 0;
    std::int64_t deadline_hits = 0;
    std::int64_t node_budget_hits = 0;
    std::int64_t value_evaluations = 0;
};

// One arm's summary, recomputed from its rows: mean score and
// steps, decision count, mean and percentile latencies, and the
// per-decision compute rates the tradeoff is judged on.
struct ArmSummary {
    std::int64_t episodes = 0;
    double mean_score = 0.0;
    double mean_steps = 0.0;
    std::int64_t decisions = 0;
    double mean_seconds = 0.0;
    double p50_seconds = 0.0;
    double p95_seconds = 0.0;
    double simulations_per_decision = 0.0;
    double nodes_per_decision = 0.0;
    std::int64_t nodes_max = 0;
    double deadline_hit_rate = 0.0;
    double node_budget_hit_rate = 0.0;
    double value_evaluations_per_decision = 0.0;
};

// q-th percentile of a non-empty list, nearest-rank style: sorted
// ascending, index min(n - 1, int(q * n)), the same rule the search
// frontier study uses, so a stored p95 recomputes exactly from the
// stored latencies. Throws PlanningTradeoffError for an empty list
// or q outside [0, 1].
double tradeoff_percentile(const std::vector<double>& values, double q);

// Recompute one arm's summary from its per-episode rows. Every row
// is validated first (latencies present, finite and non-negative,
// decisions matching the latency count, counters non-negative), so
// a corrupt row is rejected rather than averaged over.
ArmSummary summarize_arm_rows(const std::vector<TradeoffRow>& rows);

// Latency-constrained selection verdict: the budget, the eligible
// arms in name order, and the selected arm if any fits.
struct LatencySelection {
    double p95_budget_seconds = 0.0;
    std::vector<std::string> eligible;
    std::optional<std::string> selected;
};

// Among arms whose p95 move latency fits the budget (boundary
// included), select the highest mean score; ties break by lower
// p95, then arm name, so the verdict is deterministic. When no arm
// fits, nothing is selected: exceeding a stated latency budget is a
// decision for the owner, not a silent default. Throws
// PlanningTradeoffError unless the budget is positive and finite.
LatencySelection select_under_latency_budget(
    const std::map<std::string, ArmSummary>& summaries,
    double p95_budget_seconds);

// Paired per-episode score difference, arm A minus arm B, with the
// ahead/tied/behind split and the per-episode differences in index
// order.
struct PairedDifference {
    std::int64_t episodes = 0;
    double mean_difference = 0.0;
    std::int64_t ahead = 0;
    std::int64_t tied = 0;
    std::int64_t behind = 0;
    std::vector<std::int64_t> differences;
};

// Episodes pair by index; both arms must have played exactly the
// same indices, so a difference can never mix paired and unpaired
// episodes. Throws PlanningTradeoffError otherwise.
PairedDifference paired_difference(
    const std::vector<TradeoffRow>& rows_a,
    const std::vector<TradeoffRow>& rows_b);

}  // namespace narcade

#endif  // NARCADE_PLANNING_TRADEOFF_HPP
