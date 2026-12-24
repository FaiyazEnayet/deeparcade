// replay.cpp: C++20 port of src/narcade/replay.py. The Python
// module is the semantics authority; each function mirrors its
// namesake, including validation-before-mutation in
// update_priorities and the uniform fallback when every priority
// is zero.
#include "narcade/replay.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace narcade {

NStepReturn n_step_return(const std::vector<double>& rewards,
                          const std::vector<bool>& dones, double gamma,
                          double bootstrap_value) {
    NStepReturn out;
    double discount = 1.0;
    const std::size_t steps = std::min(rewards.size(), dones.size());
    for (std::size_t k = 0; k < steps; ++k) {
        out.value += discount * rewards[k];
        discount *= gamma;
        out.horizon += 1;
        if (dones[k]) {
            out.truncated = true;
            break;
        }
    }
    if (!out.truncated) {
        out.value += discount * bootstrap_value;
    }
    return out;
}

NStepAccumulator::NStepAccumulator(int n, double gamma)
    : n_(n), gamma_(gamma) {
    if (n < 1) {
        throw std::invalid_argument("n_step must be at least 1, got " +
                                    std::to_string(n));
    }
}

NStepTransition NStepAccumulator::transition_from(
    const std::vector<ReplayTransition>& window) const {
    std::vector<double> rewards;
    std::vector<bool> dones;
    rewards.reserve(window.size());
    dones.reserve(window.size());
    for (const ReplayTransition& transition : window) {
        rewards.push_back(transition.reward);
        dones.push_back(transition.done);
    }
    const NStepReturn result =
        n_step_return(rewards, dones, gamma_, 0.0);
    const ReplayTransition& last =
        window[static_cast<std::size_t>(result.horizon - 1)];
    return NStepTransition{window[0].state, window[0].action,
                           result.value, last.next_state, last.done,
                           result.horizon};
}

std::vector<NStepTransition> NStepAccumulator::push(
    const ReplayTransition& transition) {
    window_.push_back(transition);
    if (transition.done) {
        return flush();
    }
    if (static_cast<int>(window_.size()) < n_) {
        return {};
    }
    const std::vector<ReplayTransition> window(window_.begin(),
                                               window_.end());
    NStepTransition emitted = transition_from(window);
    window_.pop_front();
    return {emitted};
}

std::vector<NStepTransition> NStepAccumulator::flush() {
    const std::vector<ReplayTransition> window(window_.begin(),
                                               window_.end());
    window_.clear();
    std::vector<NStepTransition> out;
    out.reserve(window.size());
    for (std::size_t i = 0; i < window.size(); ++i) {
        out.push_back(transition_from(std::vector<ReplayTransition>(
            window.begin() + static_cast<std::ptrdiff_t>(i),
            window.end())));
    }
    return out;
}

PrioritizedReplayBuffer::PrioritizedReplayBuffer(int capacity,
                                                 double alpha,
                                                 double epsilon)
    : capacity_(capacity), alpha_(alpha), epsilon_(epsilon) {
    if (capacity < 1) {
        throw std::invalid_argument(
            "capacity must be at least 1, got " +
            std::to_string(capacity));
    }
    storage_.assign(static_cast<std::size_t>(capacity), 0);
    priorities_.assign(static_cast<std::size_t>(capacity), 0.0);
    while (tree_size_ < capacity) {
        tree_size_ *= 2;
    }
    tree_.assign(static_cast<std::size_t>(2 * tree_size_), 0.0);
}

int PrioritizedReplayBuffer::slot_to_index(int slot) const {
    if (size_ < static_cast<std::size_t>(capacity_)) {
        return slot;
    }
    return (slot - pos_ + capacity_) % capacity_;
}

int PrioritizedReplayBuffer::index_to_slot(int index) const {
    if (size_ < static_cast<std::size_t>(capacity_)) {
        return index;
    }
    return (pos_ + index) % capacity_;
}

void PrioritizedReplayBuffer::set_leaf(int slot, double scaled_value) {
    int node = tree_size_ + slot;
    tree_[static_cast<std::size_t>(node)] = scaled_value;
    node /= 2;
    while (node != 0) {
        tree_[static_cast<std::size_t>(node)] =
            tree_[static_cast<std::size_t>(2 * node)] +
            tree_[static_cast<std::size_t>(2 * node + 1)];
        node /= 2;
    }
}

int PrioritizedReplayBuffer::find_slot(double value) const {
    int node = 1;
    while (node < tree_size_) {
        const int left = 2 * node;
        if (value < tree_[static_cast<std::size_t>(left)]) {
            node = left;
        } else {
            value -= tree_[static_cast<std::size_t>(left)];
            node = left + 1;
        }
    }
    return node - tree_size_;
}

std::vector<double> PrioritizedReplayBuffer::priorities() const {
    std::vector<double> out;
    out.reserve(size_);
    for (std::size_t i = 0; i < size_; ++i) {
        out.push_back(priorities_[static_cast<std::size_t>(
            index_to_slot(static_cast<int>(i)))]);
    }
    return out;
}

std::vector<std::int64_t> PrioritizedReplayBuffer::transition_ids()
    const {
    std::vector<std::int64_t> out;
    out.reserve(size_);
    for (std::size_t i = 0; i < size_; ++i) {
        out.push_back(storage_[static_cast<std::size_t>(
            index_to_slot(static_cast<int>(i)))]);
    }
    return out;
}

std::vector<double>
PrioritizedReplayBuffer::sampling_probabilities() const {
    if (size_ == 0) {
        return {};
    }
    std::vector<double> scaled;
    scaled.reserve(size_);
    double total = 0.0;
    for (std::size_t i = 0; i < size_; ++i) {
        const double value =
            std::pow(priorities_[i], alpha_);
        scaled.push_back(value);
        total += value;
    }
    if (total <= 0.0) {
        return std::vector<double>(
            size_, 1.0 / static_cast<double>(size_));
    }
    std::vector<double> out(size_);
    for (std::size_t i = 0; i < size_; ++i) {
        out[static_cast<std::size_t>(
            slot_to_index(static_cast<int>(i)))] = scaled[i] / total;
    }
    return out;
}

double PrioritizedReplayBuffer::total_scaled_priority() const {
    return tree_[1];
}

void PrioritizedReplayBuffer::add(std::int64_t transition_id) {
    storage_[static_cast<std::size_t>(pos_)] = transition_id;
    double max_priority = 1.0;
    if (size_ != 0) {
        max_priority = *std::max_element(
            priorities_.begin(),
            priorities_.begin() + static_cast<std::ptrdiff_t>(size_));
    }
    priorities_[static_cast<std::size_t>(pos_)] = max_priority;
    set_leaf(pos_, std::pow(max_priority, alpha_));
    pos_ = (pos_ + 1) % capacity_;
    size_ = std::min(size_ + 1, static_cast<std::size_t>(capacity_));
}

ReplaySample PrioritizedReplayBuffer::sample_with_draws(
    const std::vector<double>& draws, double beta) const {
    if (size_ == 0) {
        throw std::invalid_argument(
            "cannot sample from an empty buffer");
    }
    for (const double draw : draws) {
        if (!std::isfinite(draw) || draw < 0.0 || draw >= 1.0) {
            throw std::invalid_argument(
                "uniform draws must lie in [0, 1)");
        }
    }
    ReplaySample out;
    out.indices.reserve(draws.size());
    out.transition_ids.reserve(draws.size());
    out.weights.reserve(draws.size());
    const double total = tree_[1];
    if (total <= 0.0) {
        // Every priority is zero: uniform fallback.
        for (const double draw : draws) {
            const int slot = std::min(
                static_cast<int>(size_) - 1,
                static_cast<int>(draw * static_cast<double>(size_)));
            out.indices.push_back(slot_to_index(slot));
            out.transition_ids.push_back(
                storage_[static_cast<std::size_t>(slot)]);
            out.weights.push_back(1.0);
        }
        return out;
    }
    // Largest importance weight over the whole buffer, for
    // normalization; non-finite weights (a zero-priority slot at
    // beta > 0) are excluded exactly as Python excludes them.
    double top = 1.0;
    bool have_finite = false;
    for (std::size_t i = 0; i < size_; ++i) {
        const double scaled = std::pow(priorities_[i], alpha_);
        const double weight =
            std::pow(static_cast<double>(size_) * scaled / total,
                     -beta);
        if (std::isfinite(weight) &&
            (!have_finite || weight > top)) {
            top = weight;
            have_finite = true;
        }
    }
    for (const double draw : draws) {
        const int slot = find_slot(draw * total);
        const double scaled =
            std::pow(priorities_[static_cast<std::size_t>(slot)],
                     alpha_);
        const double prob = scaled / total;
        out.indices.push_back(slot_to_index(slot));
        out.transition_ids.push_back(
            storage_[static_cast<std::size_t>(slot)]);
        out.weights.push_back(
            std::pow(static_cast<double>(size_) * prob, -beta) / top);
    }
    return out;
}

void PrioritizedReplayBuffer::update_priorities(
    const std::vector<int>& indices,
    const std::vector<double>& td_errors) {
    if (indices.size() != td_errors.size()) {
        throw std::invalid_argument(
            "indices and td_errors must be parallel 1-D sequences");
    }
    if (indices.empty()) {
        return;
    }
    for (const int index : indices) {
        if (index < 0 || index >= static_cast<int>(size_)) {
            throw std::invalid_argument(
                "indices must name stored transitions in [0, " +
                std::to_string(size_) + ")");
        }
    }
    for (const double td : td_errors) {
        if (!std::isfinite(td)) {
            throw std::invalid_argument("td_errors must be finite");
        }
    }
    std::vector<double> new_priorities;
    new_priorities.reserve(td_errors.size());
    for (const double td : td_errors) {
        const double priority = std::abs(td) + epsilon_;
        if (!std::isfinite(priority) || priority < 0.0) {
            throw std::invalid_argument(
                "priorities must be finite and non-negative");
        }
        new_priorities.push_back(priority);
    }
    // Validation is complete; only now mutate. Duplicate indices
    // resolve last-wins, matching Python's fancy assignment followed
    // by per-slot leaf updates in order.
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const int slot = index_to_slot(indices[i]);
        priorities_[static_cast<std::size_t>(slot)] =
            new_priorities[i];
        set_leaf(slot, std::pow(new_priorities[i], alpha_));
    }
}

}  // namespace narcade
