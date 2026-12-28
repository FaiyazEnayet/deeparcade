// Unit tests for narcade_experiment_runner: Pareto frontier detection,
// paired MCTS sweep execution, and JSON/CSV/Markdown report emitters.
#include "narcade/experiment_runner.hpp"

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

void test_pareto_frontier() {
    std::vector<narcade::SweepPointResult> pts(3);
    pts[0].score_stats.mean = 5.0;
    pts[0].action_ms_stats.p95 = 1.0;  // fast, medium -> frontier
    pts[1].score_stats.mean = 4.0;
    pts[1].action_ms_stats.p95 = 2.0;  // dominated by 0
    pts[2].score_stats.mean = 9.0;
    pts[2].action_ms_stats.p95 = 4.0;  // slow, high score -> frontier

    narcade::mark_pareto_frontier(pts);
    check(pts[0].on_pareto_frontier, "pt 0 on frontier");
    check(!pts[1].on_pareto_frontier, "pt 1 dominated");
    check(pts[2].on_pareto_frontier, "pt 2 on frontier");
}

void test_mcts_sweep_smoke() {
    const std::vector<std::int64_t> seeds = {201, 202, 203};
    const std::vector<narcade::MctsSweepPoint> grid = {
        {"s10_w1", 10, 20, 1.0, 1},
        {"s15_w2", 15, 20, 1.4, 2},
    };
    const auto rep = narcade::run_mcts_sweep(8, 8, seeds, grid, 31337);
    check(rep.results.size() == 2, "sweep ran 2 configs");
    check(rep.results[0].episodes == 3, "3 paired episodes");
    check(rep.results[0].on_pareto_frontier ||
              rep.results[1].on_pareto_frontier,
          "at least one point on Pareto frontier");

    check(narcade::sweep_report_to_json(rep).find("\"on_pareto_frontier\"") !=
              std::string::npos,
          "sweep json includes pareto flag");
    check(narcade::sweep_report_to_csv(rep).find("label,simulations") == 0,
          "sweep csv header");
    check(narcade::sweep_report_to_markdown(rep).find("| Config | Sims |") == 0,
          "sweep markdown header");
}

}  // namespace

int main() {
    test_pareto_frontier();
    test_mcts_sweep_smoke();

    std::cout << "experiment_runner_unit_test: " << g_checks << " checks, "
              << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
