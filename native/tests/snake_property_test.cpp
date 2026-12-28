// Property-based test suite for SnakeEnv: randomized invariant checks across
// board geometries, step/reward contracts, state encoding geometry, replay
// determinism, timeout handling, and exception atomicity.
#include "narcade/snake.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "narcade/policies.hpp"
#include "narcade/rng.hpp"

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

std::int64_t cell_key(const narcade::Cell& c) {
    return (static_cast<std::int64_t>(c.r) << 32) |
           static_cast<std::uint32_t>(c.c);
}

bool check_body_invariants(const narcade::SnakeEnv& env) {
    const auto& body = env.body();
    if (body.empty()) return false;
    std::unordered_set<std::int64_t> seen;
    for (std::size_t i = 0; i < body.size(); ++i) {
        const auto& c = body[i];
        if (c.r < 0 || c.r >= env.height() || c.c < 0 || c.c >= env.width()) {
            return false;
        }
        if (!seen.insert(cell_key(c)).second) return false;
        if (i > 0) {
            const int dist = std::abs(body[i].r - body[i - 1].r) +
                             std::abs(body[i].c - body[i - 1].c);
            if (dist != 1) return false;
        }
    }
    if (env.food().has_value()) {
        const auto f = *env.food();
        if (f.r < 0 || f.r >= env.height() || f.c < 0 || f.c >= env.width()) {
            return false;
        }
        if (seen.count(cell_key(f)) > 0) return false;
    }
    return true;
}

void test_randomized_transitions() {
    const std::vector<std::pair<int, int>> boards = {
        {6, 6}, {8, 8}, {10, 10}, {12, 12}, {16, 10},
    };
    int total_steps = 0;
    for (const auto& [w, h] : boards) {
        for (int ep = 0; ep < 60; ++ep) {
            const std::int64_t seed = 10000 + w * 100 + h * 10 + ep;
            narcade::SnakeEnv env(w, h, seed);
            narcade::PythonRandom action_rng(seed + 77);
            check(check_body_invariants(env), "initial body invariants");
            check(env.encode_state() >= 0 && env.encode_state() < 32,
                  "initial state in [0, 32)");

            int prev_score = env.score();
            std::int64_t prev_steps = env.steps();
            std::size_t prev_len = env.body().size();

            while (!env.done()) {
                const int action =
                    (ep % 2 == 0) ? narcade::GreedyPolicy::act(env)
                                  : static_cast<int>(action_rng.randbelow(3));
                const auto res = env.step(action);
                ++total_steps;

                check(res.state >= 0 && res.state < 32,
                      "encoded state in [0, 32)");
                check(env.steps() == prev_steps + 1, "steps increments by 1");
                check(env.score() >= prev_score, "score monotone");
                check(env.body().size() >= prev_len, "body length monotone");
                check(check_body_invariants(env), "post-step body invariants");

                if (!res.done) {
                    check(!res.reason.has_value(),
                          "non-terminal has nullopt reason");
                    const bool ate = env.score() > prev_score;
                    if (ate) {
                        check(res.reward == narcade::SnakeEnv::kFoodReward,
                              "eat reward exact");
                        check(env.body().size() == prev_len + 1,
                              "eat grows body by 1");
                    } else {
                        check(res.reward == narcade::SnakeEnv::kCloserReward ||
                                  res.reward == narcade::SnakeEnv::kFartherReward ||
                                  res.reward == 0.0,
                              "non-eat reward valid");
                        check(env.body().size() == prev_len,
                              "non-eat keeps body length");
                    }
                } else {
                    check(res.reason.has_value(), "terminal has reason");
                    const std::string& rsn = *res.reason;
                    check(rsn == "death" || rsn == "win" || rsn == "timeout",
                          "terminal reason known");
                    if (rsn == "death") {
                        check(res.reward == narcade::SnakeEnv::kDeathReward,
                              "death reward exact");
                    }
                }

                prev_score = env.score();
                prev_steps = env.steps();
                prev_len = env.body().size();
            }
        }
    }
    check(total_steps > 5000, "exercised > 5000 randomized transitions");
}

void test_determinism_and_exceptions() {
    for (std::int64_t seed : {0LL, 1LL, 42LL, 31337LL, 999999LL}) {
        narcade::SnakeEnv a(12, 12, seed);
        narcade::SnakeEnv b(12, 12, seed);
        narcade::PythonRandom rng(seed + 1);
        while (!a.done() && !b.done()) {
            const int act = static_cast<int>(rng.randbelow(3));
            const auto ra = a.step(act);
            const auto rb = b.step(act);
            check(ra.state == rb.state && ra.reward == rb.reward &&
                      ra.done == rb.done && ra.reason == rb.reason,
                  "seed replay identical step output");
            check(a.body() == b.body() && a.food() == b.food() &&
                      a.heading() == b.heading() && a.score() == b.score(),
                  "seed replay identical env state");
        }
    }

    // Invalid action throws before mutating state.
    narcade::SnakeEnv env(8, 8, 55);
    const auto steps_before = env.steps();
    const auto body_before = env.body();
    for (int bad : {-1, 3, 100}) {
        bool threw = false;
        try {
            env.step(bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "invalid action throws invalid_argument");
        check(env.steps() == steps_before && env.body() == body_before,
              "invalid action leaves env unchanged");
    }

    // Post-terminal step throws runtime_error.
    while (!env.done()) env.step(narcade::kStraight);
    bool post_threw = false;
    try {
        env.step(narcade::kStraight);
    } catch (const std::runtime_error&) {
        post_threw = true;
    }
    check(post_threw, "stepping finished episode throws runtime_error");
}

void test_timeout_contract() {
    narcade::SnakeEnv env(12, 12, 4242, /*max_steps=*/5);
    check(env.max_steps() == 5, "custom max_steps honored");
    narcade::StepResult last;
    for (int i = 0; i < 5 && !env.done(); ++i) {
        last = env.step(narcade::GreedyPolicy::act(env));
    }
    check(env.done(), "episode terminates by max_steps");
    check(env.steps() == 5, "step counter stops at max_steps");
    check(last.reason.has_value(), "timeout step carries reason");
}

void test_reset_restores_initial_shape() {
    narcade::SnakeEnv env(10, 10, 888);
    for (int i = 0; i < 10 && !env.done(); ++i) {
        env.step(narcade::GreedyPolicy::act(env));
    }
    const int s = env.reset();
    check(s >= 0 && s < 32, "reset returns valid state");
    check(env.score() == 0 && env.steps() == 0 && !env.done(),
          "reset zeroes score/steps/done");
    check(check_body_invariants(env), "reset body satisfies invariants");
}

}  // namespace

int main() {
    test_randomized_transitions();
    test_determinism_and_exceptions();
    test_timeout_contract();
    test_reset_restores_initial_shape();

    std::cout << "snake_property_test: " << g_checks << " checks, "
              << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
