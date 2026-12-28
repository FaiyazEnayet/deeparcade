// Arena: multi-format native agent evaluation and tournament runner
// supporting round-robin, Swiss-system, and single-elimination brackets,
// with per-action latency histograms, Bradley-Terry ratings, Glicko-2
// updates, Holm-corrected permutation tests, and JSON/CSV/Markdown output.
#ifndef NARCADE_ARENA_HPP
#define NARCADE_ARENA_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "narcade/dqn_infer.hpp"
#include "narcade/evaluate.hpp"
#include "narcade/statistics.hpp"

namespace narcade {

enum class ArenaFormat {
    RoundRobin,
    Swiss,
    SingleElimination,
};

struct ArenaConfig {
    ArenaFormat format = ArenaFormat::RoundRobin;
    int width = 12;
    int height = 12;
    int rounds = 3;
    int games_per_match = 6;
    std::int64_t seed0 = 7000;
    int mcts_sims = 60;
    int mcts_workers = 1;
    double elo_k = 32.0;
    double initial_elo = 1200.0;
    int bootstrap_resamples = 1000;
    int permutation_trials = 1000;
    std::int64_t stats_seed = 12345;
    bool double_reset = true;
};

struct AgentSpec {
    std::string id;
    std::string kind;  // "random", "greedy", "rookie", "pro", "grandmaster"
    int mcts_sims = 0;  // 0 inherits ArenaConfig::mcts_sims
    int mcts_workers = 0;
    std::int64_t rng_seed = 0;
};

struct MatchGameTelemetry {
    std::int64_t seed = 0;
    int score_a = 0;
    int score_b = 0;
    std::int64_t steps_a = 0;
    std::int64_t steps_b = 0;
    std::string cause_a;
    std::string cause_b;
    double mean_us_a = 0.0;
    double mean_us_b = 0.0;
    double p95_us_a = 0.0;
    double p95_us_b = 0.0;
};

struct ArenaMatch {
    int round_index = 0;
    std::size_t idx_a = 0;
    std::size_t idx_b = 0;
    int wins_a = 0;
    int draws = 0;
    int wins_b = 0;
    double mean_score_a = 0.0;
    double mean_score_b = 0.0;
    std::vector<MatchGameTelemetry> games;
};

struct AgentStanding {
    std::size_t index = 0;
    std::string id;
    std::string kind;
    int wins = 0;
    int draws = 0;
    int losses = 0;
    double points = 0.0;
    double elo = 1200.0;
    double bt_elo = 1200.0;
    Glicko2Rating glicko2;
    DescriptiveStats score_stats;
    DescriptiveStats step_stats;
    DescriptiveStats action_us_stats;
    int wall_deaths = 0;
    int self_deaths = 0;
    int timeouts = 0;
    int board_wins = 0;
    int rank = 0;
};

struct PairwiseComparison {
    std::size_t idx_a = 0;
    std::size_t idx_b = 0;
    std::string id_a;
    std::string id_b;
    int games = 0;
    int wins_a = 0;
    int draws = 0;
    int wins_b = 0;
    ConfidenceInterval win_rate_ci;
    double score_diff_mean = 0.0;
    double raw_p_value = 1.0;
    double holm_p_value = 1.0;
    double effect_size_d = 0.0;
};

struct ArenaResult {
    ArenaConfig config;
    std::vector<AgentSpec> agents;
    std::vector<ArenaMatch> matches;
    std::vector<AgentStanding> standings;
    std::vector<PairwiseComparison> comparisons;
    BradleyTerryResult bradley_terry;
    double total_wall_seconds = 0.0;
    std::int64_t total_episodes_played = 0;
    std::int64_t total_steps_played = 0;
};

// Parse format name: "round-robin", "swiss", "elimination".
ArenaFormat parse_arena_format(const std::string& name);
std::string arena_format_name(ArenaFormat fmt);

// Build a live player instance from an AgentSpec and optional loaded weights.
std::unique_ptr<Player> build_arena_player(
    const AgentSpec& spec, const ArenaConfig& cfg,
    const QTablePolicy::Table* qtable, const DqnWeights* dqn_weights);

// Generate deterministic Swiss pairings for one round given current points
// and already-played pair keys.
std::vector<std::pair<std::size_t, std::size_t>> generate_swiss_pairings(
    const std::vector<double>& points,
    const std::vector<std::vector<int>>& played_counts);

// Run the full arena according to `config` over the given agent specs.
ArenaResult run_arena(const std::vector<AgentSpec>& specs,
                      const ArenaConfig& config,
                      const QTablePolicy::Table* qtable = nullptr,
                      const DqnWeights* dqn_weights = nullptr);

// Export ArenaResult as RFC-8259 JSON.
std::string arena_result_to_json(const ArenaResult& result);

// Export leaderboard standings as RFC-4180 CSV.
std::string arena_standings_to_csv(const ArenaResult& result);

// Export pairwise comparison table as RFC-4180 CSV.
std::string arena_comparisons_to_csv(const ArenaResult& result);

// Render a concise Markdown leaderboard and head-to-head summary.
std::string arena_result_to_markdown(const ArenaResult& result);

}  // namespace narcade

#endif  // NARCADE_ARENA_HPP
