// Property-based test suite for policies and QLearningAgent: tie-breaking,
// Bellman update exactness, epsilon boundary semantics, greedy safety,
// and RandomPolicy distribution bounds.
#include "narcade/policies.hpp"
#include "narcade/qlearn.hpp"
#include "narcade/snake.hpp"

#include <array>
#include <cmath>
#include <iostream>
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

bool approx(double a, double b, double tol = 1e-12) {
    return std::abs(a - b) <= tol;
}

void test_qtable_first_max_tie_breaking() {
    narcade::QTablePolicy::Table table(32, std::vector<double>(3, 0.0));
    table[0] = {5.0, 5.0, 5.0};
    table[1] = {1.0, 5.0, 5.0};
    table[2] = {1.0, 2.0, 5.0};
    table[3] = {5.0, 2.0, 5.0};
    table[4] = {1.0, 5.0, 2.0};
    narcade::QTablePolicy policy(table);
    const auto best = policy.best_action();
    check(best[0] == 0, "all tied -> first index 0");
    check(best[1] == 1, "1 and 2 tied -> first index 1");
    check(best[2] == 2, "unique max at 2 -> index 2");
    check(best[3] == 0, "0 and 2 tied -> first index 0");
    check(best[4] == 1, "unique max at 1 -> index 1");
}

void test_qlearning_bellman_updates() {
    narcade::QLearningAgent agent(32, 3, /*alpha=*/0.25, /*gamma=*/0.8,
                                  /*epsilon=*/0.0, /*seed=*/42);
    // Terminal update: q[s][a] += alpha * (r - q[s][a])
    agent.update(5, 1, 10.0, 9, true);
    check(approx(agent.q()[5][1], 2.5), "terminal Bellman update exact");

    // Non-terminal update: target = r + gamma * max(q[s_next])
    agent.update(6, 0, -0.5, 5, false);
    const double expected = 0.25 * (-0.5 + 0.8 * 2.5);
    check(approx(agent.q()[6][0], expected),
          "non-terminal Bellman update exact");

    // Epsilon == 0 must always return greedy action.
    for (int i = 0; i < 100; ++i) {
        check(agent.act(5) == agent.greedy(5),
              "epsilon=0 matches greedy always");
    }

    // Epsilon == 1 must explore all three actions.
    narcade::QLearningAgent explorer(32, 3, 0.1, 0.9, 1.0, 999);
    std::array<int, 3> counts{};
    for (int i = 0; i < 1500; ++i) counts[explorer.act(0)] += 1;
    for (int a = 0; a < 3; ++a) {
        check(counts[a] > 400 && counts[a] < 600,
              "epsilon=1 explores uniformly");
    }
}

void test_greedy_policy_properties() {
    int games_with_food = 0;
    for (int seed = 100; seed < 140; ++seed) {
        narcade::SnakeEnv env(10, 10, seed);
        while (!env.done()) {
            const int a = narcade::GreedyPolicy::act(env);
            check(a >= 0 && a <= 2, "greedy action valid");
            env.step(a);
        }
        if (env.score() > 0) ++games_with_food;
    }
    check(games_with_food >= 35, "greedy scores food on vast majority of seeds");
}

void test_random_policy_determinism() {
    narcade::RandomPolicy a(31337);
    narcade::RandomPolicy b(31337);
    std::array<int, 3> counts{};
    for (int i = 0; i < 3000; ++i) {
        const int aa = a.act();
        const int bb = b.act();
        check(aa == bb, "random policy deterministic per seed");
        check(aa >= 0 && aa <= 2, "random policy action in [0, 2]");
        counts[aa] += 1;
    }
    for (int k = 0; k < 3; ++k) {
        check(counts[k] > 850 && counts[k] < 1150,
              "random policy distribution balanced");
    }
}

}  // namespace

int main() {
    test_qtable_first_max_tie_breaking();
    test_qlearning_bellman_updates();
    test_greedy_policy_properties();
    test_random_policy_determinism();

    std::cout << "policies_qlearn_property_test: " << g_checks << " checks, "
              << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
