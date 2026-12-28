// Tabular trainer: native C++20 implementations of SARSA, Expected SARSA,
// Double Q-Learning, and Dyna-Q over SnakeEnv's 32-state encoding, with
// epsilon/learning-rate schedules, convergence telemetry, and checkpoint eval.
#ifndef NARCADE_TABULAR_TRAINER_HPP
#define NARCADE_TABULAR_TRAINER_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "narcade/policies.hpp"
#include "narcade/rng.hpp"
#include "narcade/snake.hpp"

namespace narcade {

enum class TabularAlgorithm {
    QLearning,
    Sarsa,
    ExpectedSarsa,
    DoubleQLearning,
    DynaQ,
};

enum class ScheduleKind {
    Constant,
    Linear,
    Exponential,
    Cosine,
};

struct ScalarSchedule {
    ScheduleKind kind = ScheduleKind::Exponential;
    double start = 1.0;
    double end = 0.05;
    double decay_rate = 0.99;
    int total_steps = 1000;

    double value_at(int step) const;
};

struct TabularTrainConfig {
    TabularAlgorithm algorithm = TabularAlgorithm::QLearning;
    int width = 12;
    int height = 12;
    int episodes = 200;
    std::int64_t seed = 42;
    double alpha = 0.15;
    double gamma = 0.90;
    ScalarSchedule epsilon_schedule{ScheduleKind::Exponential, 1.0, 0.05, 0.98, 200};
    ScalarSchedule alpha_schedule{ScheduleKind::Constant, 0.15, 0.15, 1.0, 200};
    int dyna_planning_steps = 5;
    int eval_every = 50;
    int eval_episodes = 10;
    std::int64_t eval_seed0 = 5000;
    double reward_clip = 0.0;  // 0 disables clipping
};

struct TrainingCheckpoint {
    int episode = 0;
    double epsilon = 0.0;
    double alpha = 0.0;
    double train_mean_score = 0.0;
    double eval_mean_score = 0.0;
    double eval_max_score = 0.0;
    double mean_abs_td_error = 0.0;
    double q_delta_l2 = 0.0;
    double greedy_policy_flip_rate = 0.0;
};

struct TabularTrainResult {
    TabularTrainConfig config;
    QTablePolicy::Table q_table;
    std::vector<double> episode_rewards;
    std::vector<int> episode_scores;
    std::vector<std::int64_t> episode_steps;
    std::vector<TrainingCheckpoint> checkpoints;
    double final_eval_mean_score = 0.0;
    std::int64_t total_transitions = 0;
};

TabularAlgorithm parse_tabular_algorithm(const std::string& name);
std::string tabular_algorithm_name(TabularAlgorithm alg);

// Deterministic tabular RL trainer with convergence telemetry.
TabularTrainResult train_tabular_agent(const TabularTrainConfig& config);

// Compare all five algorithms on shared seeds and return their final tables
// and checkpoint curves.
std::vector<TabularTrainResult> compare_tabular_algorithms(
    const TabularTrainConfig& base_config);

// Serialize a TabularTrainResult summary (or multi-algorithm comparison) as JSON/CSV.
std::string tabular_result_to_json(const TabularTrainResult& result);
std::string tabular_comparison_to_csv(
    const std::vector<TabularTrainResult>& results);

}  // namespace narcade

#endif  // NARCADE_TABULAR_TRAINER_HPP
