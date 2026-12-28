// mcts_parallel_unit_test: deterministic batch-parallel MCTS.
//
// Batch parallelism is opt-in (workers > 1) and native-only. The
// contract pinned here:
//   - workers = 1 is the shipped search, bit for bit (the golden
//     corpora gate that path; this test pins the result fields).
//   - workers > 1 runs batches over one shared tree: selection
//     and expansion in batch order with virtual loss, rollouts on
//     worker threads with seeds spawned in batch order, and
//     backpropagation in batch order, so the same player seed and
//     state reproduce the identical action, visits and values on
//     every run regardless of thread scheduling.
//   - Root visits sum to the simulation budget and the effective
//     batch width never exceeds the simulation budget.
//   - Invalid worker counts and a leaf evaluator combined with
//     workers > 1 are refused at construction (the evaluator is
//     not required to be thread-safe).
//   - Malformed search states are refused with invalid_argument
//     instead of reaching undefined behavior (empty body, heading
//     outside 0-3, out-of-board or duplicated body cells, walls
//     outside the board, negative step counts).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "narcade/mcts.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

narcade::MctsState midgame_state() {
    narcade::MctsState state;
    state.width = 12;
    state.height = 12;
    state.heading = 1;  // right
    state.body = {{6, 1}, {6, 2}, {6, 3}, {6, 4}, {6, 5}, {5, 5}, {5, 6}};
    state.food = {3, 9};
    state.steps = 40;
    state.max_steps = 2880;
    return state;
}

long long total_visits(const narcade::MctsSearchResult& res) {
    long long visits = 0;
    for (const narcade::MctsRootChild& child : res.root_children) {
        visits += child.visits;
    }
    return visits;
}

bool same_result(const narcade::MctsSearchResult& a,
                 const narcade::MctsSearchResult& b) {
    if (a.action != b.action ||
        a.root_children.size() != b.root_children.size() ||
        a.workers_used != b.workers_used ||
        a.simulations_completed != b.simulations_completed) {
        return false;
    }
    for (std::size_t i = 0; i < a.root_children.size(); ++i) {
        const narcade::MctsRootChild& x = a.root_children[i];
        const narcade::MctsRootChild& y = b.root_children[i];
        if (x.action != y.action || x.visits != y.visits ||
            x.value != y.value) {
            return false;
        }
    }
    return true;
}

template <typename Fn>
bool throws_invalid(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

}  // namespace

int main() {
    const narcade::MctsState state = midgame_state();
    const narcade::MctsWalls walls;

    // The default player is single-worker and reports it.
    {
        narcade::MCTSPlayer player(80, 100, 1.0, 31337);
        check(player.workers() == 1, "default workers is 1");
        const narcade::MctsSearchResult res =
            player.search_with_stats(state, walls);
        check(res.workers_used == 1, "default search uses one worker");
        check(res.simulations_completed == 80,
              "default search completes its budget");
        check(total_visits(res) == 80, "default root visits sum to budget");
        check(player.last_workers_used() == 1,
              "last_workers_used reports the single worker");
    }

    // Parallel search is deterministic across fresh players with
    // the same seed, and across repeated searches on one player
    // (the master stream advances by the spawned seeds only, in
    // worker order, never by thread timing).
    {
        narcade::MCTSPlayer first(160, 100, 1.0, 4242, 4);
        narcade::MCTSPlayer second(160, 100, 1.0, 4242, 4);
        const narcade::MctsSearchResult a =
            first.search_with_stats(state, walls);
        const narcade::MctsSearchResult b =
            second.search_with_stats(state, walls);
        check(same_result(a, b), "parallel search reproduces exactly");
        check(a.workers_used == 4, "four workers used");
        check(a.simulations_completed == 160,
              "parallel search completes its budget");
        check(total_visits(a) == 160,
              "root visits sum to the budget");
        check(first.last_workers_used() == 4,
              "last_workers_used reports four workers");

        const narcade::MctsSearchResult a2 =
            first.search_with_stats(state, walls);
        const narcade::MctsSearchResult b2 =
            second.search_with_stats(state, walls);
        check(same_result(a2, b2),
              "second parallel search reproduces exactly");
        check(total_visits(a2) == 160,
              "second root visits sum to the budget");
    }

    // Uneven budgets end with a short batch: 161 simulations at
    // width 4 is forty full batches plus one, and root visits
    // still sum to 161.
    {
        narcade::MCTSPlayer player(161, 100, 1.0, 7, 4);
        const narcade::MctsSearchResult res =
            player.search_with_stats(state, walls);
        check(res.workers_used == 4, "uneven budget keeps width four");
        check(total_visits(res) == 161, "uneven budget visits sum exactly");
    }

    // More workers than simulations: the effective count is capped
    // at the budget so no worker runs an empty tree.
    {
        narcade::MCTSPlayer player(3, 100, 1.0, 7, 16);
        const narcade::MctsSearchResult res =
            player.search_with_stats(state, walls);
        check(res.workers_used == 3, "workers capped at the budget");
        check(total_visits(res) == 3, "capped search visits sum to budget");
    }

    // Maze walls take the same parallel path.
    {
        narcade::MctsWalls maze;
        for (int r = 0; r < 9; ++r) {
            maze.insert(narcade::mcts_cell_key(r, 8));
        }
        narcade::MCTSPlayer first(120, 100, 1.0, 99, 3);
        narcade::MCTSPlayer second(120, 100, 1.0, 99, 3);
        const narcade::MctsSearchResult a =
            first.search_with_stats(state, maze);
        const narcade::MctsSearchResult b =
            second.search_with_stats(state, maze);
        check(same_result(a, b), "parallel maze search reproduces exactly");
        check(total_visits(a) == 120, "maze root visits sum to budget");
    }

    // Construction refusals.
    check(throws_invalid(
              [] { narcade::MCTSPlayer p(80, 100, 1.0, 0, 0); (void)p; }),
          "workers 0 refused");
    check(throws_invalid(
              [] { narcade::MCTSPlayer p(80, 100, 1.0, 0, -2); (void)p; }),
          "negative workers refused");
    check(throws_invalid(
              [] { narcade::MCTSPlayer p(80, 100, 1.0, 0, 33); (void)p; }),
          "workers above the fixed cap refused");
    check(throws_invalid([] {
              narcade::MCTSPlayer p(
                  80, 100, 1.0, 0,
                  [](const std::vector<narcade::Cell>&, narcade::Cell, int,
                     const narcade::MctsWalls&, int, int) { return 0.0; },
                  2);
              (void)p;
          }),
          "leaf evaluator with workers > 1 refused");

    // Malformed states are refused before any search work, on both
    // the single-worker and parallel paths.
    const auto refused = [&walls](narcade::MctsState bad,
                                  const narcade::MctsWalls& w,
                                  const std::string& what) {
        check(throws_invalid([&] {
                  narcade::MCTSPlayer p(10, 100, 1.0, 0);
                  p.search(bad, w);
              }),
              what + " (single worker)");
        check(throws_invalid([&] {
                  narcade::MCTSPlayer p(10, 100, 1.0, 0, 2);
                  p.search(bad, w);
              }),
              what + " (parallel)");
    };
    {
        narcade::MctsState bad = state;
        bad.body.clear();
        refused(bad, walls, "empty body refused");
    }
    {
        narcade::MctsState bad = state;
        bad.heading = 4;
        refused(bad, walls, "heading 4 refused");
    }
    {
        narcade::MctsState bad = state;
        bad.heading = -1;
        refused(bad, walls, "heading -1 refused");
    }
    {
        narcade::MctsState bad = state;
        bad.width = 0;
        refused(bad, walls, "zero width refused");
    }
    {
        narcade::MctsState bad = state;
        bad.body = {{6, 1}, {6, 2}, {6, 12}};
        refused(bad, walls, "out-of-board body cell refused");
    }
    {
        narcade::MctsState bad = state;
        bad.body = {{6, 1}, {6, 2}, {6, 1}};
        refused(bad, walls, "duplicated body cell refused");
    }
    {
        narcade::MctsState bad = state;
        bad.food = {12, 0};
        refused(bad, walls, "out-of-board food refused");
    }
    {
        narcade::MctsState bad = state;
        bad.steps = -1;
        refused(bad, walls, "negative steps refused");
    }
    {
        narcade::MctsWalls bad_walls;
        bad_walls.insert(narcade::mcts_cell_key(0, 12));
        refused(state, bad_walls, "out-of-board wall refused");
    }

    // A finished episode is still refused as before, parallel or not.
    {
        narcade::MctsState done = state;
        done.food = {-1, -1};
        bool threw = false;
        try {
            narcade::MCTSPlayer p(10, 100, 1.0, 0, 2);
            p.search(done, walls);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "finished episode refused (parallel)");
    }

    if (failures != 0) {
        std::printf("mcts_parallel_unit_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("mcts_parallel_unit_test: PASS\n");
    return 0;
}
