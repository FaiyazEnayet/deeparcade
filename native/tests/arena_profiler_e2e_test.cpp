// End-to-end integration test chaining arena -> statistics -> diagnostics ->
// dataset -> pathfinding -> profiler in a single native verification pass.
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "narcade/arena.hpp"
#include "narcade/dataset.hpp"
#include "narcade/diagnostics.hpp"
#include "narcade/pathfinding.hpp"
#include "narcade/profiler.hpp"
#include "narcade/statistics.hpp"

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

}  // namespace

int main() {
    // 1. Run a small 3-agent round-robin arena.
    std::vector<narcade::AgentSpec> specs = {
        {"random", "random", 0, 0, 1001},
        {"greedy", "greedy", 0, 0, 0},
        {"mcts15", "grandmaster", 15, 1, 31337},
    };
    narcade::ArenaConfig cfg;
    cfg.format = narcade::ArenaFormat::RoundRobin;
    cfg.width = 8;
    cfg.height = 8;
    cfg.rounds = 1;
    cfg.games_per_match = 4;
    cfg.bootstrap_resamples = 200;
    cfg.permutation_trials = 200;

    const auto arena = narcade::run_arena(specs, cfg);
    check(arena.standings.size() == 3, "e2e arena produced 3 standings");
    check(arena.total_episodes_played == 24, "e2e arena played 24 episodes");
    check(!narcade::arena_result_to_json(arena).empty(),
          "e2e arena json non-empty");
    check(!narcade::arena_standings_to_csv(arena).empty(),
          "e2e arena csv non-empty");

    // 2. Collect offline dataset from greedy & verify disjoint splits.
    narcade::TrajectoryDataset ds;
    narcade::GreedyPlayer gp;
    ds.collect(gp, {1, 2, 3, 4, 5, 6, 7, 8}, 8, 8, false);
    const auto split = ds.split_by_episode(0.5, 0.25, 99);
    check(narcade::verify_disjoint_splits(split),
          "e2e dataset splits disjoint");
    check(!ds.to_jsonl().empty(), "e2e dataset jsonl non-empty");

    // 3. Validate a live greedy trace with diagnostics & Hamiltonian cycle.
    narcade::HamiltonianCycle cyc(8, 8);
    check(cyc.validate(), "e2e 8x8 Hamiltonian cycle valid");
    narcade::SnakeEnv env(8, 8, 4242);
    std::vector<int> actions;
    for (int i = 0; i < 40 && !env.done(); ++i) {
        const int a = narcade::SafetyPlanner::choose_action(env);
        actions.push_back(a);
        env.step(a);
    }
    const auto trace =
        narcade::replay_and_diagnose(8, 8, 4242, actions, false);
    if (!trace.valid) std::cerr << "trace error: " << trace.error << "\n";
    check(trace.valid, "e2e safety planner trace passes replay validation");
    check(trace.final_score == env.score(), "e2e trace score matches env");

    // 4. Smoke-run profiler and serialize full JSON report.
    const auto b_env = narcade::bench_env_steps(8, 8, 500, 0, 2);
    const auto scaling = narcade::measure_mcts_scaling(8, 8, 10, {1, 2}, 1);
    const auto fit = narcade::fit_amdahl_law(scaling);
    const auto fp = narcade::compute_engine_footprints();
    const auto mem = narcade::read_process_memory();
    const std::string pjson =
        narcade::profiler_report_to_json({b_env}, scaling, fit, fp, mem);
    check(pjson.find("\"amdahl_fit\"") != std::string::npos,
          "e2e profiler report includes amdahl_fit");

    std::cout << "arena_profiler_e2e_test: " << g_checks << " checks, "
              << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
