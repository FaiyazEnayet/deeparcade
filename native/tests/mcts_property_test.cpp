// Property-based test suite for MCTSPlayer: visit conservation, determinism
// across single-tree and batch-parallel workers, wall avoidance, leaf
// evaluator hook contracts, full-board refusal, and construction validation.
#include "narcade/mcts.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "narcade/policies.hpp"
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

narcade::MctsState state_from_env(const narcade::SnakeEnv& env) {
    narcade::MctsState st;
    st.width = env.width();
    st.height = env.height();
    st.body.assign(env.body().begin(), env.body().end());
    st.food = env.food().value_or(narcade::Cell{-1, -1});
    st.heading = env.heading();
    st.steps = env.steps();
    st.max_steps = env.max_steps();
    return st;
}

void test_construction_validation() {
    auto expect_throw = [](auto fn, const char* msg) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, msg);
    };
    expect_throw([] { narcade::MCTSPlayer(0, 10, 1.0, 1); },
                 "sims == 0 rejected");
    expect_throw([] { narcade::MCTSPlayer(10, 0, 1.0, 1); },
                 "rollout_steps == 0 rejected");
    expect_throw([] { narcade::MCTSPlayer(10, 10, -0.1, 1); },
                 "negative c rejected");
    expect_throw([] { narcade::MCTSPlayer(10, 10, 1.0, 1, 0); },
                 "workers == 0 rejected");
    expect_throw([] { narcade::MCTSPlayer(10, 10, 1.0, 1, 33); },
                 "workers > 32 rejected");

    auto dummy_eval = [](const std::vector<narcade::Cell>&, narcade::Cell, int,
                         const narcade::MctsWalls&, int, int) { return 0.5; };
    expect_throw(
        [&] { narcade::MCTSPlayer(10, 10, 1.0, 1, dummy_eval, 2); },
        "leaf_evaluator with workers > 1 rejected");
}

void test_visit_conservation_and_determinism() {
    const narcade::MctsWalls empty_walls;
    for (int seed : {101, 202, 303, 404}) {
        narcade::SnakeEnv env(10, 10, seed);
        for (int s = 0; s < 15 && !env.done(); ++s) {
            env.step(narcade::GreedyPolicy::act(env));
        }
        if (env.done() || !env.food().has_value()) continue;
        const auto st = state_from_env(env);

        for (int workers : {1, 2, 4}) {
            const int sims = 25;
            narcade::MCTSPlayer p1(sims, 40, 1.0, 31337 + seed, workers);
            narcade::MCTSPlayer p2(sims, 40, 1.0, 31337 + seed, workers);
            const auto r1 = p1.search_with_stats(st, empty_walls);
            const auto r2 = p2.search_with_stats(st, empty_walls);

            check(r1.action >= 0 && r1.action <= 2, "action valid");
            check(r1.action == r2.action, "repeated search action deterministic");
            check(r1.simulations_completed == sims,
                  "simulations_completed matches budget");
            long long visit_sum = 0;
            for (const auto& ch : r1.root_children) visit_sum += ch.visits;
            check(visit_sum == r1.simulations_completed,
                  "root child visits sum to simulations_completed");
            check(r1.root_children.size() == r2.root_children.size(),
                  "deterministic root child count");
            for (std::size_t i = 0; i < r1.root_children.size(); ++i) {
                check(r1.root_children[i].action == r2.root_children[i].action &&
                          r1.root_children[i].visits ==
                              r2.root_children[i].visits &&
                          r1.root_children[i].value ==
                              r2.root_children[i].value,
                      "deterministic root children");
            }
        }
    }
}

void test_leaf_evaluator_hook() {
    narcade::SnakeEnv env(8, 8, 555);
    const auto st = state_from_env(env);
    int calls = 0;
    auto eval = [&](const std::vector<narcade::Cell>&, narcade::Cell, int,
                    const narcade::MctsWalls&, int, int) {
        ++calls;
        return 1.25;
    };
    narcade::MCTSPlayer player(20, 20, 1.0, 99, eval, 1);
    const auto res = player.search_with_stats(st, {});
    check(calls > 0, "leaf evaluator invoked during search");
    long long visits = 0;
    for (const auto& ch : res.root_children) visits += ch.visits;
    check(visits == res.simulations_completed,
          "leaf evaluator preserves visit conservation");
}

void test_wall_avoidance_and_won_refusal() {
    // Place head at (3, 3) heading right; put walls straight (3,4) and left (2,3).
    narcade::MctsState st;
    st.width = 8;
    st.height = 8;
    st.body = {{3, 1}, {3, 2}, {3, 3}};
    st.food = {6, 6};
    st.heading = 1;
    st.steps = 0;
    st.max_steps = 500;
    narcade::MctsWalls walls;
    walls.insert(narcade::mcts_cell_key(3, 4));
    walls.insert(narcade::mcts_cell_key(2, 3));

    narcade::MCTSPlayer player(30, 30, 1.0, 77, 1);
    const auto res = player.search_with_stats(st, walls);
    check(res.action == narcade::kRight,
          "only safe move (right) selected with walls ahead and left");

    // Full-board / no-food sentinel must be refused.
    st.food = {-1, -1};
    bool threw = false;
    try {
        (void)player.search(st, walls);
    } catch (const std::invalid_argument&) {
        threw = true;
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "no-food sentinel state refused by search");
}


void test_forced_safe_move_all_headings() {
    // Heading: 0=up, 1=right, 2=down, 3=left.
    struct Case {
        int heading;
        narcade::Cell head;
        narcade::Cell prev;
        narcade::Cell wall_straight;
        narcade::Cell wall_left;
        const char* label;
    };
    const std::vector<Case> cases = {
        {0, {3, 3}, {4, 3}, {2, 3}, {3, 2}, "heading up -> only right safe"},
        {1, {3, 3}, {3, 2}, {3, 4}, {2, 3}, "heading right -> only down safe"},
        {2, {3, 3}, {2, 3}, {4, 3}, {3, 4}, "heading down -> only left safe"},
        {3, {3, 3}, {3, 4}, {3, 2}, {4, 3}, "heading left -> only up safe"},
    };
    for (const auto& tc : cases) {
        narcade::MctsState st;
        st.width = 8;
        st.height = 8;
        st.body = {tc.prev, tc.head};
        st.food = {6, 6};
        st.heading = tc.heading;
        st.steps = 0;
        st.max_steps = 400;
        narcade::MctsWalls walls;
        walls.insert(narcade::mcts_cell_key(tc.wall_straight.r, tc.wall_straight.c));
        walls.insert(narcade::mcts_cell_key(tc.wall_left.r, tc.wall_left.c));

        narcade::MCTSPlayer player(32, 24, 1.0, 4242, 1);
        const auto res = player.search_with_stats(st, walls);
        check(res.action == narcade::kRight, tc.label);
        long long visits = 0;
        for (const auto& ch : res.root_children) visits += ch.visits;
        check(visits == res.simulations_completed,
              "forced move preserves visit conservation");
    }
}

void test_board_sizes_and_leaf_value_monotonicity() {
    for (int dim : {6, 8, 12}) {
        narcade::SnakeEnv env(dim, dim, 700 + dim);
        if (env.done() || !env.food().has_value()) continue;
        const auto st = state_from_env(env);
        narcade::MCTSPlayer player(24, 24, 1.0, 8080 + dim, 1);
        const auto res = player.search_with_stats(st, {});
        check(res.action >= 0 && res.action <= 2, "valid action across board size");
        check(res.simulations_completed == 24, "exact sim count across board size");
        long long visits = 0;
        for (const auto& ch : res.root_children) visits += ch.visits;
        check(visits == 24, "visit conservation across board size");
    }

    narcade::SnakeEnv env(8, 8, 909);
    const auto st = state_from_env(env);
    auto low_eval = [](const std::vector<narcade::Cell>&, narcade::Cell, int,
                       const narcade::MctsWalls&, int, int) { return 0.1; };
    auto high_eval = [](const std::vector<narcade::Cell>&, narcade::Cell, int,
                        const narcade::MctsWalls&, int, int) { return 2.5; };
    narcade::MCTSPlayer p_low(20, 20, 1.0, 123, low_eval, 1);
    narcade::MCTSPlayer p_high(20, 20, 1.0, 123, high_eval, 1);
    const auto r_low = p_low.search_with_stats(st, {});
    const auto r_high = p_high.search_with_stats(st, {});
    double mean_low = 0.0;
    double mean_high = 0.0;
    long long v_low = 0;
    long long v_high = 0;
    for (const auto& ch : r_low.root_children) {
        mean_low += ch.value;
        v_low += ch.visits;
    }
    for (const auto& ch : r_high.root_children) {
        mean_high += ch.value;
        v_high += ch.visits;
    }
    if (v_low > 0) mean_low /= static_cast<double>(v_low);
    if (v_high > 0) mean_high /= static_cast<double>(v_high);
    check(std::isfinite(mean_low) && std::isfinite(mean_high),
          "leaf evaluator values stay finite");
    check(mean_high > mean_low,
          "higher constant leaf evaluator yields strictly higher mean value");
}

}  // namespace

int main() {
    test_construction_validation();
    test_visit_conservation_and_determinism();
    test_leaf_evaluator_hook();
    test_wall_avoidance_and_won_refusal();
    test_forced_safe_move_all_headings();
    test_board_sizes_and_leaf_value_monotonicity();

    std::cout << "mcts_property_test: " << g_checks << " checks, " << g_failures
              << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
