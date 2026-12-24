// replay_unit_test: parity tests for the native prioritized replay
// and n-step returns (native/src/replay.cpp) against the Python
// reference in src/narcade/replay.py.
//
// Expected values come from the Python reference: n-step returns
// with and without terminal truncation, the accumulator's sliding
// window and terminal flush, ring overwrite order, priority updates
// from TD errors, and a sampled batch driven by the exact uniform
// draws NumPy's default_rng(42) produced for the Python sample, so
// indices and importance weights must match draw for draw.
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "narcade/replay.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cout << "FAIL: " << what << '\n';
        ++failures;
    }
}

void check_close(double got, double want, const std::string& what) {
    if (std::fabs(got - want) > 1e-12) {
        std::cout << "FAIL: " << what << ": got " << got << ", want "
                  << want << '\n';
        ++failures;
    }
}

template <typename Fn>
void check_throws(Fn&& fn, const std::string& what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, what);
}

}  // namespace

int main() {
    // n-step returns (Python): full window with bootstrap, terminal
    // truncation, and the empty window.
    const auto full = narcade::n_step_return(
        {1.0, 2.0, 3.0}, {false, false, false}, 0.9, 10.0);
    check_close(full.value, 12.520000000000001, "n-step full value");
    check(full.horizon == 3 && !full.truncated, "n-step full shape");
    const auto cut = narcade::n_step_return(
        {1.0, 2.0, 3.0}, {false, true, false}, 0.9, 10.0);
    check_close(cut.value, 2.8, "n-step truncated value");
    check(cut.horizon == 2 && cut.truncated, "n-step truncated shape");
    const auto empty = narcade::n_step_return({}, {}, 0.9, 5.0);
    check_close(empty.value, 5.0, "n-step empty bootstraps");
    check(empty.horizon == 0 && !empty.truncated, "n-step empty shape");

    // Accumulator (Python): sliding emission, then terminal flush.
    narcade::NStepAccumulator accumulator(3, 0.9);
    check(accumulator.push({0, 0, 1.0, 1, false}).empty(),
          "accumulator holds first");
    check(accumulator.push({1, 1, 2.0, 2, false}).empty(),
          "accumulator holds second");
    const auto emitted = accumulator.push({2, 2, 3.0, 3, false});
    check(emitted.size() == 1u, "accumulator emits at n");
    check(emitted[0].state == 0 && emitted[0].action == 0 &&
              emitted[0].next_state == 3 && !emitted[0].done &&
              emitted[0].horizon == 3,
          "accumulator emitted shape");
    check_close(emitted[0].value, 5.23, "accumulator emitted value");
    const auto flushed = accumulator.push({3, 0, 4.0, 4, true});
    check(flushed.size() == 3u, "terminal flush count");
    check_close(flushed[0].value, 7.94, "flush first value");
    check_close(flushed[1].value, 6.6, "flush second value");
    check_close(flushed[2].value, 4.0, "flush third value");
    check(flushed[0].horizon == 3 && flushed[1].horizon == 2 &&
              flushed[2].horizon == 1,
          "flush horizons truncate");
    check(flushed[0].done && flushed[1].done && flushed[2].done,
          "flush done flags");
    check(accumulator.pending() == 0u, "flush empties the window");
    check(accumulator.flush().empty(), "empty flush is empty");
    check_throws([] { narcade::NStepAccumulator(0, 0.9); },
                 "n below 1 refused");
    narcade::NStepAccumulator single(1, 0.99);
    const auto one = single.push({7, 2, 1.5, 8, false});
    check(one.size() == 1u && one[0].horizon == 1 &&
              one[0].value == 1.5,
          "n=1 emits immediately");

    // Ring buffer (Python): capacity 5, seven adds overwrite the
    // oldest two, priorities start at the running maximum.
    narcade::PrioritizedReplayBuffer buffer(5, 0.6, 1e-6);
    for (int i = 0; i < 7; ++i) {
        buffer.add(i);
    }
    check(buffer.size() == 5u, "buffer size caps at capacity");
    check(buffer.transition_ids() ==
              std::vector<std::int64_t>{2, 3, 4, 5, 6},
          "ring overwrite keeps newest, oldest first");
    check(buffer.priorities() ==
              std::vector<double>{1.0, 1.0, 1.0, 1.0, 1.0},
          "new transitions start at max priority");
    check_close(buffer.total_scaled_priority(), 5.0,
                "total scaled priority before update");

    buffer.update_priorities({0, 2}, {0.5, -2.0});
    const auto priorities = buffer.priorities();
    check_close(priorities[0], 0.500001, "priority from TD error");
    check_close(priorities[2], 2.000001, "priority uses absolute TD");
    check_close(buffer.total_scaled_priority(), 5.175471768316199,
                "total scaled priority after update");

    // Sampled batch (Python, default_rng(42) draws): indices,
    // transition ids and normalized weights match draw for draw.
    const auto sample = buffer.sample_with_draws(
        {0.7739560485559633, 0.4388784397520523, 0.8585979199113825,
         0.6973680290593639, 0.09417734788764953, 0.9756223516367559},
        0.4);
    check(sample.indices == std::vector<int>{2, 0, 2, 1, 3, 2},
          "sample indices match Python");
    check(sample.transition_ids ==
              std::vector<std::int64_t>{4, 2, 4, 3, 5, 4},
          "sample ids match Python");
    const std::vector<double> want_weights = {
        0.7169778821195821, 1.0, 0.7169778821195821,
        0.8467457187999682, 0.8467457187999682, 0.7169778821195821};
    for (std::size_t i = 0; i < want_weights.size(); ++i) {
        check_close(sample.weights[i], want_weights[i],
                    "sample weight " + std::to_string(i));
    }

    // Sampling probabilities are oldest-first and sum to one.
    const auto probs = buffer.sampling_probabilities();
    double prob_sum = 0.0;
    for (const double prob : probs) {
        prob_sum += prob;
    }
    check_close(prob_sum, 1.0, "probabilities sum to one");
    check(probs[2] > probs[1] && probs[1] > probs[0],
          "probability order follows priority order");

    // Validation refuses without mutating (the Dec 22 hardening).
    const auto before = buffer.priorities();
    check_throws([&] { buffer.update_priorities({5}, {1.0}); },
                 "index past stored count refused");
    check_throws([&] { buffer.update_priorities({-1}, {1.0}); },
                 "negative index refused");
    check_throws(
        [&] {
            buffer.update_priorities(
                {0}, {std::numeric_limits<double>::quiet_NaN()});
        },
        "NaN TD error refused");
    check_throws(
        [&] {
            buffer.update_priorities(
                {0}, {std::numeric_limits<double>::infinity()});
        },
        "infinite TD error refused");
    check_throws([&] { buffer.update_priorities({0, 1}, {1.0}); },
                 "parallel length mismatch refused");
    check(buffer.priorities() == before,
          "refused updates leave priorities untouched");
    buffer.update_priorities({}, {});
    check(buffer.priorities() == before, "empty update is a no-op");

    // Zero priorities everywhere: uniform fallback, unit weights.
    narcade::PrioritizedReplayBuffer zero(4, 1.0, 0.0);
    for (int i = 0; i < 4; ++i) {
        zero.add(i);
    }
    zero.update_priorities({0, 1, 2, 3}, {0.0, 0.0, 0.0, 0.0});
    check_close(zero.total_scaled_priority(), 0.0, "zero total");
    const auto uniform =
        zero.sample_with_draws({0.9, 0.6, 0.6, 0.9, 0.6});
    check(uniform.indices == std::vector<int>{3, 2, 2, 3, 2},
          "uniform fallback indices");
    check(uniform.weights ==
              std::vector<double>{1.0, 1.0, 1.0, 1.0, 1.0},
          "uniform fallback weights");
    check(zero.sampling_probabilities() ==
              std::vector<double>{0.25, 0.25, 0.25, 0.25},
          "uniform fallback probabilities");

    // Empty buffer and bad draws refuse; capacity validates.
    narcade::PrioritizedReplayBuffer empty_buffer(3);
    check_throws([&] { empty_buffer.sample_with_draws({0.5}); },
                 "empty buffer sample refused");
    check_throws([&] { buffer.sample_with_draws({1.0}); },
                 "draw of 1 refused");
    check_throws([&] { buffer.sample_with_draws({-0.1}); },
                 "negative draw refused");
    check_throws([] { narcade::PrioritizedReplayBuffer(0); },
                 "capacity below 1 refused");

    if (failures != 0) {
        std::cout << failures << " replay parity failure(s)\n";
        return 1;
    }
    std::cout << "replay parity: all checks passed\n";
    return 0;
}
