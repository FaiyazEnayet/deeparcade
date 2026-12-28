// Dataset: native offline-RL trajectory collector, episode-grouped train/val/
// test splitter, symmetry augmentation expander, and CSV/JSONL exporters.
#ifndef NARCADE_DATASET_HPP
#define NARCADE_DATASET_HPP

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "narcade/evaluate.hpp"
#include "narcade/snake.hpp"

namespace narcade {

struct TrajectoryRecord {
    std::int64_t episode_id = 0;
    std::int64_t seed = 0;
    int step_index = 0;
    int state = 0;
    int action = 0;
    double reward = 0.0;
    int next_state = 0;
    bool done = false;
    int score_after = 0;
    int heading = 1;
    std::size_t body_len = 0;
    int food_dist = -1;
    int safe_actions = 0;
    std::string reason;
};

struct EpisodeMeta {
    std::int64_t episode_id = 0;
    std::int64_t seed = 0;
    int final_score = 0;
    std::int64_t steps = 0;
    double total_reward = 0.0;
    std::string terminal_reason;
    std::size_t record_offset = 0;
    std::size_t record_count = 0;
};

struct DatasetSummary {
    std::size_t num_episodes = 0;
    std::size_t num_transitions = 0;
    double mean_episode_score = 0.0;
    double mean_episode_steps = 0.0;
    double mean_reward = 0.0;
    std::array<std::int64_t, 3> action_counts{};
    std::array<std::int64_t, 32> state_counts{};
    int unique_states_visited = 0;
    double state_entropy_bits = 0.0;
};

struct DatasetSplit {
    std::vector<std::int64_t> train_episodes;
    std::vector<std::int64_t> val_episodes;
    std::vector<std::int64_t> test_episodes;
};

class TrajectoryDataset {
public:
    TrajectoryDataset() = default;

    // Collect episodes by stepping `player` on each seed in `seeds`.
    void collect(Player& player, const std::vector<std::int64_t>& seeds,
                 int width = 12, int height = 12, bool double_reset = true);

    void add_record(const TrajectoryRecord& rec);
    void clear();

    std::size_t size() const { return records_.size(); }
    const std::vector<TrajectoryRecord>& records() const { return records_; }
    const std::vector<EpisodeMeta>& episodes() const { return episodes_; }

    DatasetSummary summarize() const;

    // Deterministic episode-grouped split enforcing zero leakage.
    DatasetSplit split_by_episode(double train_frac = 0.70,
                                  double val_frac = 0.15,
                                  std::int64_t seed = 42) const;

    // Return records belonging to a specific episode-id subset.
    std::vector<TrajectoryRecord> filter_by_episodes(
        const std::vector<std::int64_t>& episode_ids) const;

    // Deterministic reservoir sample of transitions.
    std::vector<TrajectoryRecord> sample_reservoir(std::size_t k,
                                                   std::int64_t seed = 42) const;

    // Export transitions as RFC-4180 CSV or newline-delimited JSON.
    std::string to_csv() const;
    std::string to_jsonl() const;
    std::string summary_json() const;

private:
    std::vector<TrajectoryRecord> records_;
    std::vector<EpisodeMeta> episodes_;
    std::int64_t next_episode_id_ = 0;
};

// Verify that train, validation, and test episode lists are pairwise disjoint.
bool verify_disjoint_splits(const DatasetSplit& split);

// Compute Shannon entropy (in bits) of a discrete histogram.
double histogram_entropy_bits(const std::vector<std::int64_t>& counts);

}  // namespace narcade

#endif  // NARCADE_DATASET_HPP
