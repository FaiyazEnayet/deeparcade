// Property-based test suite for dihedral transforms and prioritized replay:
// D4 group laws (identity, inverse, involution), action equivariance,
// group-leakage guards, sum-tree conservation, importance weight bounds,
// update atomicity, and n-step return truncation.
#include "narcade/replay.hpp"
#include "narcade/rng.hpp"
#include "narcade/snake.hpp"
#include "narcade/transforms.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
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

void test_dihedral_group_laws() {
    const std::vector<int> turns = {0, 1, 2, 3, -1, 4};
    for (int seed : {11, 22, 33, 44}) {
        narcade::SnakeEnv env(10, 8, seed);
        env.step(narcade::kStraight);
        const narcade::GeometricState st = narcade::state_from_env(env);

        for (int k : turns) {
            for (bool refl : {false, true}) {
                const auto t = narcade::transform_state(st, k, refl);
                const auto inv = narcade::inverse_transform_state(t, k, refl);
                check(inv == st, "inverse_transform_state recovers original");

                if (refl) {
                    const auto t2 = narcade::transform_state(t, k, true);
                    check(t2 == st, "reflected dihedral transform is involution");
                }

                for (int a : {narcade::kStraight, narcade::kLeft,
                              narcade::kRight}) {
                    const int ta = narcade::transform_action(a, k, refl);
                    const int round_trip =
                        narcade::transform_action(ta, k, refl);
                    if (refl) {
                        check(round_trip == a,
                              "action reflection is involution");
                    } else {
                        check(ta == a, "pure rotation preserves relative action");
                    }
                }
            }
        }
        // 4 quarter turns return identity.
        const auto rot4 = narcade::transform_state(st, 4, false);
        check(rot4 == st, "4 quarter turns == identity");
    }
}

void test_egocentric_rotation_invariance() {
    narcade::SnakeEnv env(12, 12, 123);
    const narcade::GeometricState base = narcade::state_from_env(env);
    const auto enc0 = narcade::encode_egocentric(base, 7);

    for (int k = 1; k < 4; ++k) {
        const auto rot = narcade::transform_state(base, k, false);
        const auto enck = narcade::encode_egocentric(rot, 7);
        check(enck.local == enc0.local,
              "egocentric local tensor rotation-invariant");
        for (int i = 0; i < narcade::kGlobalSummaryDim; ++i) {
            check(std::abs(enck.summary[i] - enc0.summary[i]) < 1e-5f,
                  "global summary rotation-invariant");
        }
    }
}

void test_group_leakage_guard() {
    narcade::SnakeEnv env(8, 8, 99);
    const auto st = narcade::state_from_env(env);
    std::vector<narcade::AugmentationSample> train = {{st, 0, "ep_1"}};
    std::vector<narcade::AugmentationSample> test_ok = {{st, 0, "ep_2"}};
    std::vector<narcade::AugmentationSample> test_bad = {{st, 0, "ep_1"}};

    const auto expanded_train = narcade::expand_augmentation(train, "dihedral");
    check(expanded_train.size() == 8, "dihedral expansion produces 8 copies");

    // Disjoint groups should pass.
    narcade::assert_no_group_leakage(expanded_train, test_ok);
    check(true, "disjoint groups pass leakage guard");

    bool threw = false;
    try {
        narcade::assert_no_group_leakage(expanded_train, test_bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "overlapping group throws leakage guard error");
}

void test_prioritized_replay_invariants() {
    narcade::PrioritizedReplayBuffer buf(32, 0.6, 1e-6);
    narcade::PythonRandom rng(2026);
    for (std::int64_t i = 0; i < 60; ++i) buf.add(i);
    check(buf.size() == 32, "ring buffer caps at capacity");

    const auto ids = buf.transition_ids();
    check(ids.front() == 28 && ids.back() == 59,
          "ring buffer keeps newest 32 oldest-first");

    std::vector<int> idx;
    std::vector<double> td;
    for (int i = 0; i < 32; ++i) {
        idx.push_back(i);
        td.push_back(static_cast<double>(i + 1) * 0.25);
    }
    buf.update_priorities(idx, td);

    const auto probs = buf.sampling_probabilities();
    double psum = 0.0;
    for (double p : probs) {
        check(p > 0.0 && p < 1.0, "sampling probability in (0, 1)");
        psum += p;
    }
    check(std::abs(psum - 1.0) < 1e-9, "sampling probabilities sum to 1");

    std::vector<double> draws(50);
    for (double& d : draws) d = rng.random();
    const auto sample = buf.sample_with_draws(draws, 0.5);
    check(sample.weights.size() == 50, "sample batch size matches draws");
    for (double w : sample.weights) {
        check(w > 0.0 && w <= 1.0 + 1e-12, "importance weight in (0, 1]");
    }

    // Validate-before-mutate atomicity: NaN TD error leaves buffer untouched.
    const auto prev_total = buf.total_scaled_priority();
    bool threw = false;
    try {
        buf.update_priorities({0, 1}, {1.0, std::numeric_limits<double>::quiet_NaN()});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "NaN TD error rejected");
    check(buf.total_scaled_priority() == prev_total,
          "rejected update preserves sum-tree total");
}

void test_nstep_accumulator_truncation() {
    narcade::NStepAccumulator acc(3, 0.5);
    check(acc.push({0, 0, 1.0, 1, false}).empty(), "step 1 buffered");
    check(acc.push({1, 1, 2.0, 2, false}).empty(), "step 2 buffered");
    const auto emit = acc.push({2, 2, 4.0, 3, true});
    check(emit.size() == 3, "terminal step flushes all 3 pending starts");
    check(emit[0].horizon == 3 && emit[0].done, "oldest start horizon 3");
    check(std::abs(emit[0].value - (1.0 + 0.5 * 2.0 + 0.25 * 4.0)) < 1e-12,
          "3-step return exact");
    check(emit[1].horizon == 2 && emit[1].done, "middle start horizon 2");
    check(std::abs(emit[1].value - (2.0 + 0.5 * 4.0)) < 1e-12,
          "2-step return exact");
    check(emit[2].horizon == 1 && emit[2].done, "last start horizon 1");
    check(std::abs(emit[2].value - 4.0) < 1e-12, "1-step return exact");
    check(acc.pending() == 0, "accumulator empty after terminal flush");
}

}  // namespace

int main() {
    test_dihedral_group_laws();
    test_egocentric_rotation_invariance();
    test_group_leakage_guard();
    test_prioritized_replay_invariants();
    test_nstep_accumulator_truncation();

    std::cout << "replay_transforms_property_test: " << g_checks
              << " checks, " << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
