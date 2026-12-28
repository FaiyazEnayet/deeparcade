// Unit tests for narcade_feature_bank: tabular decoder, 24-dim features,
// Welford online standardization, and empirical MDP transition matrices.
#include "narcade/feature_bank.hpp"

#include <cmath>
#include <iostream>
#include <string>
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

void test_decoder_and_features() {
    for (int s = 0; s < 32; ++s) {
        const auto d = narcade::decode_tabular_state(s);
        check(d.state_id == s, "decoded state id matches");
        check(!narcade::describe_tabular_state(s).empty(),
              "state description non-empty");
    }

    narcade::SnakeEnv env(10, 10, 42);
    const auto f = narcade::extract_feature_vector(env);
    for (int i = 0; i < narcade::kFeatureVectorDim; ++i) {
        check(std::isfinite(f[static_cast<std::size_t>(i)]),
              "feature finite");
    }
    check(f[6 + env.heading()] == 1.0f, "heading one-hot matches env");
    check(f[21] == 1.0f, "fresh board all 3 moves safe");
}

void test_welford_normalizer() {
    narcade::WelfordNormalizer norm(2);
    norm.update({2.0, 10.0});
    norm.update({4.0, 20.0});
    norm.update({6.0, 30.0});
    check(norm.count() == 3, "welford count == 3");
    const auto m = norm.mean();
    check(std::abs(m[0] - 4.0) < 1e-9 && std::abs(m[1] - 20.0) < 1e-9,
          "welford mean exact");
    const auto v = norm.variance();
    check(std::abs(v[0] - 4.0) < 1e-9 && std::abs(v[1] - 100.0) < 1e-9,
          "welford sample variance exact");
    const auto z = norm.normalize({4.0, 30.0});
    check(std::abs(z[0] - 0.0) < 1e-9 && std::abs(z[1] - 1.0) < 1e-9,
          "welford z-score exact");
    norm.reset();
    check(norm.count() == 0, "welford reset clears count");
}

void test_empirical_mdp_stats() {
    narcade::EmpiricalMdpStats mdp;
    narcade::SnakeEnv env(8, 8, 777);
    while (!env.done()) {
        const int s = env.encode_state();
        const int a = narcade::GreedyPolicy::act(env);
        const auto res = env.step(a);
        mdp.observe(s, a, res.reward, res.state, res.done);
    }
    check(mdp.total_transitions() == env.steps(),
          "mdp transition count matches episode steps");
    check(mdp.visited_pairs() > 0, "mdp visited at least one (s, a) pair");
    check(mdp.to_json().find("\"total_transitions\"") != std::string::npos,
          "mdp json includes total_transitions");
    check(mdp.to_csv().find("state,action,visits,mean_reward") == 0,
          "mdp csv header");
}

}  // namespace

int main() {
    test_decoder_and_features();
    test_welford_normalizer();
    test_empirical_mdp_stats();

    std::cout << "feature_bank_unit_test: " << g_checks << " checks, "
              << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
