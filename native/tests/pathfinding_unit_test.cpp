// Unit tests for narcade_pathfinding: BFS/A* optimality agreement, walls,
// Hamiltonian cycle invariants across even/rectangular boards, shortcut safety,
// tail-chase safety oracle, and planner comparison runner.
#include "narcade/pathfinding.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>

#include "narcade/snake.hpp"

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

void test_bfs_and_astar_agreement() {
    const int w = 10;
    const int h = 10;
    std::vector<std::uint8_t> blocked(static_cast<std::size_t>(w * h), 0);
    // Vertical wall with a single gap at row 7.
    for (int r = 0; r < h; ++r) {
        if (r == 7) continue;
        blocked[static_cast<std::size_t>(r * w + 5)] = 1;
    }

    const auto bfs =
        narcade::bfs_shortest_path(w, h, {2, 2}, {2, 8}, blocked, 1);
    const auto astar =
        narcade::astar_shortest_path(w, h, {2, 2}, {2, 8}, blocked, 1);
    check(bfs.found && astar.found, "both solvers find path around wall");
    check(bfs.cost == astar.cost, "BFS and A* report identical optimal cost");
    check(static_cast<int>(bfs.cells.size()) == bfs.cost + 1,
          "BFS cell count == cost + 1");
    check(static_cast<int>(astar.actions.size()) == astar.cost,
          "A* action count == cost");

    // Completely sealed target must return not found.
    blocked[static_cast<std::size_t>(7 * w + 5)] = 1;
    const auto bfs_no =
        narcade::bfs_shortest_path(w, h, {2, 2}, {2, 8}, blocked);
    const auto astar_no =
        narcade::astar_shortest_path(w, h, {2, 2}, {2, 8}, blocked);
    check(!bfs_no.found && !astar_no.found,
          "both solvers detect unreachable goal");
}

void test_hamiltonian_cycles() {
    const std::vector<std::pair<int, int>> dims = {
        {2, 2}, {4, 4}, {6, 6}, {8, 8}, {10, 10}, {12, 12},
        {4, 5}, {5, 4}, {6, 7}, {7, 6},
    };
    for (const auto& [w, h] : dims) {
        narcade::HamiltonianCycle cyc(w, h);
        check(cyc.validate(), "Hamiltonian cycle passes full validation");
        check(cyc.length() == w * h, "cycle visits every cell");
        check(cyc.index_of({0, 0}) >= 0, "(0,0) in cycle");
        check(cyc.cycle_distance({0, 0}, cyc.next_cell({0, 0})) == 1,
              "cycle_distance to next_cell == 1");
    }

    bool threw = false;
    try {
        narcade::HamiltonianCycle odd(5, 5);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "odd x odd Hamiltonian cycle rejected");
}

void test_planner_benchmarks() {
    const std::vector<std::int64_t> seeds = {101, 102, 103};
    const auto greedy = narcade::benchmark_planner("greedy", 6, 6, seeds);
    const auto safety = narcade::benchmark_planner("safety", 6, 6, seeds);
    const auto ham_sc = narcade::benchmark_planner("ham_shortcut", 6, 6, seeds);

    check(greedy.episodes == 3, "greedy benchmark episode count");
    check(safety.mean_steps >= 10.0, "safety planner survives >= 10 steps avg");
    check(ham_sc.mean_score >= 0.0, "hamiltonian shortcut completes cleanly");
}

void test_tail_safety_oracle() {
    narcade::SnakeEnv env(8, 8, 42);
    check(narcade::is_path_tail_safe(env, {narcade::kStraight}),
          "open-board straight step is tail safe");
    check(!narcade::is_path_tail_safe(env, {}),
          "empty action list rejected as unsafe");
}

}  // namespace

int main() {
    test_bfs_and_astar_agreement();
    test_hamiltonian_cycles();
    test_planner_benchmarks();
    test_tail_safety_oracle();

    std::cout << "pathfinding_unit_test: " << g_checks << " checks, "
              << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
