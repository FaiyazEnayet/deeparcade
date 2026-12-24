// Prioritized replay and n-step returns: a C++20 port of
// src/narcade/replay.py (the semantics authority, R-04).
//
// Two components, kept separate so each can be measured alone:
// proportional prioritized replay (Schaul et al. 2016), where a
// transition is sampled with probability proportional to its
// priority raised to alpha and importance weights (N * P(i)) ** -beta
// correct the bias, and n-step returns, where the target sums the
// next n discounted rewards and bootstraps from the state n steps
// ahead, truncating at a terminal step.
//
// Native shape: transitions cross this API as integer ids into
// storage the caller owns (a tensor store, a trajectory table),
// because the buffer never inspects transition contents, only
// priorities. That is the same separation the Python buffer keeps,
// and it lets a native training loop hold states wherever it likes
// while the sampling mathematics stays here. Sampling takes
// caller-supplied uniform draws in [0, 1) instead of owning an RNG,
// so a run is reproducible from its recorded draws and any RNG the
// caller trusts can drive it.
//
// The Python module remains the reference and the fallback; nothing
// activates by default. Parity is gated on
// native/tests/replay_unit_test.cpp, whose expected values come from
// the Python reference, including a sampled batch driven by the
// exact uniform draws NumPy produced for it.
#ifndef NARCADE_REPLAY_HPP
#define NARCADE_REPLAY_HPP

#include <cstdint>
#include <deque>
#include <vector>

namespace narcade {

// Result of n_step_return: the discounted value, how many steps
// were summed, and whether a terminal step cut the window short.
struct NStepReturn {
    double value = 0.0;
    int horizon = 0;
    bool truncated = false;
};

// Discounted n-step return over one window of rewards. `rewards`
// and `dones` are parallel sequences for consecutive steps. The
// return sums gamma**k * rewards[k] up to the first terminal step
// (inclusive) or the end of the window. When no step in the window
// is terminal, gamma**horizon * bootstrap_value is added. Pairing
// stops at the shorter sequence, exactly as Python's zip does.
NStepReturn n_step_return(const std::vector<double>& rewards,
                          const std::vector<bool>& dones, double gamma,
                          double bootstrap_value = 0.0);

// One 1-step transition by caller-owned ids: (state, action,
// reward, next_state, done), the Python tuple shape.
struct ReplayTransition {
    std::int64_t state = 0;
    int action = 0;
    double reward = 0.0;
    std::int64_t next_state = 0;
    bool done = false;
};

// One emitted n-step transition: (state, action, return,
// next_state, done, horizon).
struct NStepTransition {
    std::int64_t state = 0;
    int action = 0;
    double value = 0.0;
    std::int64_t next_state = 0;
    bool done = false;
    int horizon = 0;
};

// Collects 1-step transitions and emits n-step transitions. The
// window slides by one step: once it holds n transitions, each push
// emits the oldest start and keeps the rest, so every starting
// transition reaches the caller. A terminal step flushes every
// remaining start at once, each horizon truncated at the terminal
// transition, so no return or bootstrap reaches past it. flush()
// emits every start still pending, oldest first. With n = 1 each
// push emits exactly the transition it was given, horizon 1.
// Throws std::invalid_argument for n < 1.
class NStepAccumulator {
public:
    NStepAccumulator(int n, double gamma);

    std::vector<NStepTransition> push(
        const ReplayTransition& transition);
    std::vector<NStepTransition> flush();

    int n() const { return n_; }
    double gamma() const { return gamma_; }
    std::size_t pending() const { return window_.size(); }

private:
    NStepTransition transition_from(
        const std::vector<ReplayTransition>& window) const;

    int n_;
    double gamma_;
    std::deque<ReplayTransition> window_;
};

// One sampled batch: positions into the oldest-first ordering, the
// transition ids stored there, and importance weights in (0, 1].
struct ReplaySample {
    std::vector<int> indices;
    std::vector<std::int64_t> transition_ids;
    std::vector<double> weights;
};

// Fixed-capacity ring buffer with proportional prioritized sampling
// over caller-owned transition ids. Sampling probability is
// P(i) = priority[i] ** alpha / sum(priority ** alpha). A new
// transition starts at the current maximum priority, so it is
// sampled at least as often as anything already seen; priorities
// are only ever set from TD errors through update_priorities. When
// the buffer is full, the oldest transition is overwritten and its
// priority slot is reused. Sampling runs through a segment sum-tree
// over the ring slots, so a draw costs O(log capacity) instead of a
// scan over the whole buffer.
class PrioritizedReplayBuffer {
public:
    // Throws std::invalid_argument for capacity < 1, as Python does.
    explicit PrioritizedReplayBuffer(int capacity, double alpha = 0.6,
                                     double epsilon = 1e-6);

    std::size_t size() const { return size_; }
    int capacity() const { return capacity_; }
    double alpha() const { return alpha_; }
    double epsilon() const { return epsilon_; }

    // Priorities of the stored transitions, oldest first.
    std::vector<double> priorities() const;
    // Stored transition ids, oldest first.
    std::vector<std::int64_t> transition_ids() const;
    // Sampling probabilities, oldest first. Every priority zero
    // (only possible with epsilon 0) falls back to uniform rather
    // than dividing by zero, exactly as Python does.
    std::vector<double> sampling_probabilities() const;
    // Sum of priority ** alpha over stored transitions (tree root).
    double total_scaled_priority() const;

    void add(std::int64_t transition_id);

    // Draw one sample per uniform draw in `draws`, with replacement.
    // Indices are positions into the oldest-first ordering. Weights
    // follow w_i = (N * P(i)) ** -beta, normalized by the largest
    // weight, so every weight is in (0, 1]. When every priority is
    // zero the draw falls back to uniform slot selection,
    // floor(draw * size), with unit weights. Throws
    // std::invalid_argument for an empty buffer or a draw outside
    // [0, 1).
    ReplaySample sample_with_draws(const std::vector<double>& draws,
                                   double beta = 0.4) const;

    // Set priorities from absolute TD errors: |td| + epsilon.
    // Indices are positions into the oldest-first ordering. The
    // whole update is validated before anything mutates, so a
    // refused update leaves the buffer exactly as it was: indices
    // must name stored transitions (an index past the stored count
    // would write priority into an empty ring slot and sampling
    // would hand back phantom transitions), and TD errors must be
    // finite (a NaN priority poisons the sum-tree total and
    // collapses every draw onto one slot with NaN weights).
    void update_priorities(const std::vector<int>& indices,
                           const std::vector<double>& td_errors);

private:
    int slot_to_index(int slot) const;
    int index_to_slot(int index) const;
    void set_leaf(int slot, double scaled_value);
    int find_slot(double value) const;

    int capacity_;
    double alpha_;
    double epsilon_;
    std::vector<std::int64_t> storage_;
    std::vector<double> priorities_;
    int pos_ = 0;
    std::size_t size_ = 0;
    int tree_size_ = 1;
    std::vector<double> tree_;
};

}  // namespace narcade

#endif  // NARCADE_REPLAY_HPP
