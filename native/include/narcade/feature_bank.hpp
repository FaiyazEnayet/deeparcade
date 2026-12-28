// Feature bank: tabular state decoding, rich geometric feature extraction,
// online Welford standardization, and empirical MDP transition matrix builder
// over SnakeEnv rollouts.
#ifndef NARCADE_FEATURE_BANK_HPP
#define NARCADE_FEATURE_BANK_HPP

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "narcade/snake.hpp"

namespace narcade {

inline constexpr int kFeatureVectorDim = 24;

// Decoded semantics of SnakeEnv's 32-state tabular representation.
struct DecodedTabularState {
    int state_id = 0;
    bool danger_straight = false;
    bool danger_left = false;
    bool danger_right = false;
    bool food_left = false;
    bool food_right = false;
    bool food_ahead = false;
    bool food_behind = false;
};

DecodedTabularState decode_tabular_state(int state_id);
std::string describe_tabular_state(int state_id);

// Extract a normalized 24-dim engineered feature vector from a live SnakeEnv:
//   [0..2]  immediate danger (straight, left, right)
//   [3..5]  food direction indicators (ahead, left, right)
//   [6..9]  heading one-hot (up, right, down, left)
//   [10..13] wall distances (ahead, left, right, behind), normalized
//   [14..16] post-action flood-fill space ratios (straight, left, right)
//   [17]    manhattan distance to food normalized by max board distance
//   [18]    body length ratio (len / area)
//   [19]    tail reachability flag (0 or 1)
//   [20]    food reachability flag (0 or 1)
//   [21]    safe action fraction (safe_count / 3)
//   [22]    food forward delta in heading frame
//   [23]    food right delta in heading frame
std::array<float, kFeatureVectorDim> extract_feature_vector(const SnakeEnv& env);

// Online feature normalizer using Welford's single-pass variance algorithm.
class WelfordNormalizer {
public:
    explicit WelfordNormalizer(std::size_t dim);

    void update(const std::vector<double>& x);
    std::vector<double> normalize(const std::vector<double>& x) const;
    std::vector<double> mean() const { return mean_; }
    std::vector<double> variance() const;
    std::vector<double> stddev() const;
    std::uint64_t count() const { return count_; }
    void reset();

private:
    std::size_t dim_;
    std::uint64_t count_ = 0;
    std::vector<double> mean_;
    std::vector<double> m2_;
};

// Empirical MDP statistics gathered over the 32 tabular states and 3 actions.
class EmpiricalMdpStats {
public:
    EmpiricalMdpStats();

    void observe(int s, int a, double r, int s_next, bool done);
    void reset();

    std::int64_t visit_count(int s, int a) const;
    double mean_reward(int s, int a) const;
    double terminal_prob(int s, int a) const;
    double transition_prob(int s, int a, int s_next) const;
    int total_transitions() const { return total_transitions_; }
    int visited_pairs() const;

    // Export empirical summary as JSON or CSV.
    std::string to_json() const;
    std::string to_csv() const;

private:
    std::array<std::int64_t, 32 * 3> sa_counts_{};
    std::array<std::int64_t, 32 * 3> term_counts_{};
    std::array<double, 32 * 3> reward_sums_{};
    std::array<std::int64_t, 32 * 3 * 32> sas_counts_{};
    int total_transitions_ = 0;
};

}  // namespace narcade

#endif  // NARCADE_FEATURE_BANK_HPP
