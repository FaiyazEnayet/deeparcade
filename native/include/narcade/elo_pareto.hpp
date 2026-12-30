// Compute-budget Elo-per-millisecond Pareto study runner.
// Reuses narcade_arena, narcade_planning_tradeoff, narcade_statistics,
// narcade_tournament, and narcade_diagnostics to evaluate fixed-inference
// and deadline-budgeted MCTS policies across paired CPU-millisecond budgets,
// estimating Bradley-Terry Elo ratings with percentile bootstrap 95% CIs.
#ifndef NARCADE_ELO_PARETO_HPP
#define NARCADE_ELO_PARETO_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "narcade/arena.hpp"
#include "narcade/dqn_infer.hpp"
#include "narcade/evaluate.hpp"
#include "narcade/mcts.hpp"
#include "narcade/planning_tradeoff.hpp"
#include "narcade/statistics.hpp"

namespace narcade {

struct ParetoConfig {
    int width = 12;
    int height = 12;
    int episodes_per_pair = 16;
    std::int64_t seed0 = 9000;
    std::vector<double> budgets_ms = {0.1, 0.25, 0.5, 1.0, 2.0, 5.0};
    int mcts_max_sims = 256;
    int mcts_min_sims = 1;
    int mcts_chunk_sims = 2;
    int mcts_workers = 1;
    double elo_k = 32.0;
    double initial_elo = 1200.0;
    int bootstrap_resamples = 400;
    double bootstrap_confidence = 0.95;
    double bt_prior_pseudo_games = 0.5;
    std::int64_t stats_seed = 20261229;
    bool double_reset = true;
    bool deterministic_only = false;
};

struct ParetoArmSpec {
    std::string id;
    std::string kind;  // "random", "greedy", "rookie", "pro", "mcts_fixed", "mcts_budget"
    double budget_ms = 0.0;
    int fixed_sims = 0;
    int max_sims = 256;
    int workers = 1;
    std::int64_t rng_seed = 0;
};

struct BudgetedDecisionStats {
    std::int64_t simulations_completed = 0;
    std::int64_t deadline_hits = 0;
    double elapsed_ms = 0.0;
};

// MCTS player enforcing a per-decision CPU-millisecond budget via iterative
// chunked searches against steady_clock. Stops as soon as the next chunk would
// cross the deadline or max_sims is reached, guaranteeing at least min_sims.
class BudgetedMctsPlayer final : public Player {
public:
    BudgetedMctsPlayer(double budget_ms, int max_sims, int min_sims,
                       int chunk_sims, int workers, std::int64_t seed,
                       bool ignore_deadline = false);

    int act(SnakeEnv& env) override;
    BudgetedDecisionStats last_stats() const { return last_stats_; }

    std::int64_t total_simulations() const { return total_simulations_; }
    std::int64_t total_deadline_hits() const { return total_deadline_hits_; }
    std::int64_t total_decisions() const { return total_decisions_; }

private:
    double budget_ms_;
    int max_sims_;
    int min_sims_;
    int chunk_sims_;
    int workers_;
    bool ignore_deadline_;
    PythonRandom rng_;
    BudgetedDecisionStats last_stats_;
    std::int64_t total_simulations_ = 0;
    std::int64_t total_deadline_hits_ = 0;
    std::int64_t total_decisions_ = 0;
};

struct ParetoMatchOutcome {
    std::size_t idx_a = 0;
    std::size_t idx_b = 0;
    std::int64_t seed = 0;
    int score_a = 0;
    int score_b = 0;
    double result_a = 0.5;
};

struct ParetoArmResult {
    std::string id;
    std::string kind;
    double budget_ms = 0.0;
    int fixed_sims = 0;
    int episodes = 0;
    int wins = 0;
    int draws = 0;
    int losses = 0;
    double seq_elo = 1200.0;
    double bt_elo = 1200.0;
    double bt_elo_ci_low = 1200.0;
    double bt_elo_ci_high = 1200.0;
    double elo_per_ms = 0.0;
    double mean_score = 0.0;
    double mean_steps = 0.0;
    std::int64_t decisions = 0;
    double mean_decision_ms = 0.0;
    double p50_decision_ms = 0.0;
    double p95_decision_ms = 0.0;
    double simulations_per_decision = 0.0;
    double deadline_hit_rate = 0.0;
    bool on_pareto_frontier = false;
    ArmSummary tradeoff_summary;
};

struct ParetoFrontierEntry {
    std::string arm_id;
    double bt_elo = 1200.0;
    double bt_elo_ci_low = 1200.0;
    double bt_elo_ci_high = 1200.0;
    double mean_decision_ms = 0.0;
    double p95_decision_ms = 0.0;
    double elo_per_ms = 0.0;
};

struct ParetoStudyResult {
    ParetoConfig config;
    std::string hardware_os;
    std::string hardware_arch;
    unsigned int hardware_threads = 0;
    std::string compiler_id;
    std::string build_type;
    std::int64_t total_episodes = 0;
    std::int64_t total_paired_matches = 0;
    std::int64_t total_decisions = 0;
    double total_wall_seconds = 0.0;
    std::vector<ParetoArmResult> arms;
    std::vector<ParetoFrontierEntry> frontier;
    std::vector<LatencySelection> budget_selections;
    std::vector<ParetoMatchOutcome> outcomes;
    BradleyTerryResult bradley_terry;
};

// Parse comma-separated positive millisecond budgets (e.g. "0.1,0.5,1.0").
std::vector<double> parse_pareto_budgets(const std::string& csv);

// Build default arm roster covering available baselines plus budgeted MCTS.
std::vector<ParetoArmSpec> build_default_pareto_arms(
    const ParetoConfig& cfg, bool has_qtable, bool has_dqn);

// Extract non-dominated Pareto frontier maximizing bt_elo and minimizing
// mean_decision_ms. Sorted by mean_decision_ms ascending, bt_elo descending,
// then arm_id ascending.
std::vector<ParetoFrontierEntry> extract_pareto_frontier(
    const std::vector<ParetoArmResult>& arms);

// Compute deterministic percentile bootstrap CIs for Bradley-Terry Elo ratings
// by resampling paired match outcomes with replacement.
std::vector<ConfidenceInterval> bootstrap_bradley_terry_elo_cis(
    const std::vector<ParetoMatchOutcome>& outcomes, std::size_t n_agents,
    int resamples, double confidence, std::int64_t seed,
    double prior_pseudo_games = 0.5);

// Execute the full compute-budget Elo/ms Pareto study.
ParetoStudyResult run_elo_pareto_study(
    const ParetoConfig& cfg, const std::vector<ParetoArmSpec>& specs,
    const QTablePolicy::Table* qtable = nullptr,
    const DqnWeights* dqn_weights = nullptr);

// Export ParetoStudyResult as deterministic RFC-8259 JSON.
std::string pareto_study_to_json(const ParetoStudyResult& result);

// Render ParetoStudyResult as a clean Markdown summary report.
std::string pareto_study_to_markdown(const ParetoStudyResult& result);

}  // namespace narcade

#endif  // NARCADE_ELO_PARETO_HPP
