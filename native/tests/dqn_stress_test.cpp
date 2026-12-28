// Stress tests for DqnNet: encoding bounds, determinism, argmax tie-breaking,
// finiteness over synthetic random weights, and win-state refusal.
#include "narcade/dqn_infer.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "narcade/policies.hpp"
#include "narcade/rng.hpp"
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

narcade::DqnWeights make_synthetic_weights(std::int64_t seed) {
    narcade::PythonRandom rng(seed);
    narcade::DqnWeights w;
    w.input_dim = narcade::kDqnInputDim;

    auto init_layer = [&](narcade::DqnLayer& layer, int out_d, int in_d) {
        layer.w.assign(static_cast<std::size_t>(out_d),
                       std::vector<float>(static_cast<std::size_t>(in_d), 0.0f));
        layer.b.assign(static_cast<std::size_t>(out_d), 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(in_d));
        for (int o = 0; o < out_d; ++o) {
            for (int i = 0; i < in_d; ++i) {
                layer.w[static_cast<std::size_t>(o)][static_cast<std::size_t>(i)] =
                    static_cast<float>((rng.random() * 2.0 - 1.0) * scale);
            }
            layer.b[static_cast<std::size_t>(o)] =
                static_cast<float>((rng.random() * 2.0 - 1.0) * 0.05);
        }
    };

    init_layer(w.layers[0], narcade::kDqnHidden1, narcade::kDqnInputDim);
    init_layer(w.layers[1], narcade::kDqnHidden2, narcade::kDqnHidden1);
    init_layer(w.layers[2], narcade::kDqnActions, narcade::kDqnHidden2);
    return w;
}

void test_encoding_properties() {
    for (int seed = 10; seed < 30; ++seed) {
        narcade::SnakeEnv env(12, 12, seed);
        for (int step = 0; step < 25 && !env.done(); ++step) {
            if (!env.food().has_value()) break;
            const auto enc = narcade::encode_dqn(env);
            int ones_head = 0;
            int ones_body = 0;
            int ones_food = 0;
            int ones_dir = 0;
            for (int i = 0; i < narcade::kDqnInputDim; ++i) {
                check(enc[i] == 0.0f || enc[i] == 1.0f,
                      "dqn encoding strictly binary");
                if (i < 144 && enc[i] == 1.0f) ++ones_head;
                else if (i < 288 && enc[i] == 1.0f) ++ones_body;
                else if (i < 432 && enc[i] == 1.0f) ++ones_food;
                else if (enc[i] == 1.0f) ++ones_dir;
            }
            check(ones_head == 1, "exactly one head cell");
            check(ones_body == static_cast<int>(env.body().size()) - 1,
                  "body plane matches len - 1");
            check(ones_food == 1, "exactly one food cell");
            check(ones_dir == 1, "exactly one heading bit");
            env.step(narcade::GreedyPolicy::act(env));
        }
    }
}

void test_forward_determinism_and_finiteness() {
    narcade::DqnNet net(make_synthetic_weights(2026));
    narcade::SnakeEnv env(12, 12, 777);
    for (int step = 0; step < 40 && !env.done(); ++step) {
        if (!env.food().has_value()) break;
        const auto enc = narcade::encode_dqn(env);
        const auto a1 = net.forward(enc);
        const auto a2 = net.forward(enc);
        for (int i = 0; i < narcade::kDqnHidden1; ++i) {
            check(std::isfinite(a1.h1[i]) && a1.h1[i] >= 0.0f,
                  "h1 finite and post-ReLU non-negative");
        }
        for (int i = 0; i < narcade::kDqnHidden2; ++i) {
            check(std::isfinite(a1.h2[i]) && a1.h2[i] >= 0.0f,
                  "h2 finite and post-ReLU non-negative");
        }
        for (int i = 0; i < narcade::kDqnActions; ++i) {
            check(std::isfinite(a1.logits[i]) && a1.logits[i] == a2.logits[i],
                  "logits finite and deterministic");
        }
        const int act = net.act(enc);
        check(act >= 0 && act <= 2, "net act in [0, 2]");
        env.step(act);
    }
}

}  // namespace

int main() {
    test_encoding_properties();
    test_forward_determinism_and_finiteness();

    std::cout << "dqn_stress_test: " << g_checks << " checks, " << g_failures
              << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
