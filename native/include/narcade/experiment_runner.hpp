// Experiment runner: MCTS hyperparameter sweep harness with paired baseline
// evaluation, bootstrap CIs, Pareto-frontier detection (score vs latency),
// and deterministic JSON/CSV/Markdown reporting.
#ifndef NARCADE_EXPERIMENT_RUNNER_HPP
#define NARCADE_EXPERIMENT_RUNNER_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "narcade/statistics.hpp"

namespace narcade {

struct MctsSweepPoint {
    std::string label;
    int simulations = 20;
    int rollout_steps = 50;
    double exploration_c = 1.0;
    int workers = 1;
};

struct SweepPointResult {
    MctsSweepPoint config;
    int episodes = 0;
    DescriptiveStats score_stats;
    DescriptiveStats step_stats;
    DescriptiveStats action_ms_stats;
    ConfidenceInterval score_ci;
    double win_rate_vs_greedy = 0.0;
    double score_diff_vs_greedy = 0.0;
    double p_value_vs_greedy = 1.0;
    bool on_pareto_frontier = false;
};

struct MctsSweepReport {
    int width = 12;
    int height = 12;
    std::vector<std::int64_t> seeds;
    DescriptiveStats greedy_baseline_score;
    std::vector<SweepPointResult> results;
    double total_wall_seconds = 0.0;
};

// Mark every non-dominated point maximizing mean_score and minimizing
// p95 action latency (action_ms_stats.p95).
void mark_pareto_frontier(std::vector<SweepPointResult>& results);

// Run a deterministic MCTS hyperparameter sweep over shared paired seeds,
// comparing each configuration against GreedyPolicy.
MctsSweepReport run_mcts_sweep(int width, int height,
                               const std::vector<std::int64_t>& seeds,
                               const std::vector<MctsSweepPoint>& grid,
                               std::int64_t mcts_seed = 31337);

// Export sweep results as JSON, CSV, or Markdown.
std::string sweep_report_to_json(const MctsSweepReport& report);
std::string sweep_report_to_csv(const MctsSweepReport& report);
std::string sweep_report_to_markdown(const MctsSweepReport& report);

}  // namespace narcade

#endif  // NARCADE_EXPERIMENT_RUNNER_HPP
