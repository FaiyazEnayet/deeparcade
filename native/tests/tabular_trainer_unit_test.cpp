// Unit tests for narcade_tabular_trainer: schedules, algorithm parsing,
// determinism, all 5 tabular algorithms, checkpoint telemetry, and exporters.
#include "narcade/tabular_trainer.hpp"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::cerr << "FAIL: " << msg << "\n";
    }
}

void test_schedules() {
    narcade::ScalarSchedule lin{narcade::ScheduleKind::Linear, 1.0, 0.0, 1.0, 11};
    check(std::abs(lin.value_at(0) - 1.0) < 1e-9, "linear start == 1.0");
    check(std::abs(lin.value_at(5) - 0.5) < 1e-9, "linear midpoint == 0.5");
    check(std::abs(lin.value_at(10) - 0.0) < 1e-9, "linear end == 0.0");

    narcade::ScalarSchedule cos_s{narcade::ScheduleKind::Cosine, 1.0, 0.0, 1.0, 11};
    check(std::abs(cos_s.value_at(0) - 1.0) < 1e-9, "cosine start == 1.0");
    check(std::abs(cos_s.value_at(5) - 0.5) < 1e-9, "cosine midpoint == 0.5");
    check(std::abs(cos_s.value_at(10) - 0.0) < 1e-9, "cosine end == 0.0");

    narcade::ScalarSchedule exp_s{
        narcade::ScheduleKind::Exponential, 1.0, 0.1, 0.5, 10};
    check(std::abs(exp_s.value_at(1) - 0.5) < 1e-9, "exp step 1 == 0.5");
    check(std::abs(exp_s.value_at(10) - 0.1) < 1e-9, "exp clamps at floor");
}

void test_all_algorithms_and_determinism() {
    narcade::TabularTrainConfig cfg;
    cfg.width = 8;
    cfg.height = 8;
    cfg.episodes = 20;
    cfg.seed = 42;
    cfg.eval_every = 10;
    cfg.eval_episodes = 4;
    cfg.dyna_planning_steps = 3;

    const auto results = narcade::compare_tabular_algorithms(cfg);
    check(results.size() == 5, "all 5 tabular algorithms ran");
    for (const auto& r : results) {
        check(r.episode_scores.size() == 20, "20 episode scores recorded");
        check(r.checkpoints.size() == 2, "2 checkpoints recorded");
        check(r.total_transitions > 0, "transitions > 0");
        check(r.q_table.size() == 32 && r.q_table[0].size() == 3,
              "q_table shape 32x3");
    }

    // Determinism check for Double Q-learning.
    cfg.algorithm = narcade::TabularAlgorithm::DoubleQLearning;
    const auto r1 = narcade::train_tabular_agent(cfg);
    const auto r2 = narcade::train_tabular_agent(cfg);
    check(r1.episode_scores == r2.episode_scores,
          "double_q training deterministic");
    check(r1.final_eval_mean_score == r2.final_eval_mean_score,
          "double_q eval deterministic");

    const std::string json = narcade::tabular_result_to_json(r1);
    check(json.find("\"algorithm\": \"double_q\"") != std::string::npos,
          "tabular json includes algorithm name");
    const std::string csv = narcade::tabular_comparison_to_csv(results);
    check(csv.find("algorithm,episodes,total_transitions") == 0,
          "tabular comparison csv header");
}

}  // namespace

int main() {
    test_schedules();
    test_all_algorithms_and_determinism();

    std::cout << "tabular_trainer_unit_test: " << g_checks << " checks, "
              << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
