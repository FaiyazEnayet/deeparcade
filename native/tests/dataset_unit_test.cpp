// Unit tests for narcade_dataset: collection, summaries, entropy, disjoint
// episode splits, filtering, reservoir sampling, and CSV/JSONL export.
#include "narcade/dataset.hpp"

#include <cmath>
#include <iostream>
#include <string>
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

void test_entropy() {
    check(narcade::histogram_entropy_bits({}) == 0.0, "empty entropy == 0");
    check(narcade::histogram_entropy_bits({10, 0, 0}) == 0.0,
          "single-bin entropy == 0");
    const double h4 = narcade::histogram_entropy_bits({5, 5, 5, 5});
    check(std::abs(h4 - 2.0) < 1e-9, "4-bin uniform entropy == 2 bits");
}

void test_collect_split_and_export() {
    narcade::TrajectoryDataset ds;
    narcade::GreedyPlayer greedy;
    std::vector<std::int64_t> seeds;
    for (std::int64_t s = 500; s < 512; ++s) seeds.push_back(s);
    ds.collect(greedy, seeds, 8, 8, false);

    check(ds.episodes().size() == 12, "collected 12 episodes");
    check(ds.size() > 50, "collected > 50 transitions");

    const auto sum = ds.summarize();
    check(sum.num_episodes == 12, "summary episode count matches");
    check(sum.num_transitions == ds.size(), "summary transition count matches");
    check(sum.unique_states_visited >= 1, "visited at least 1 state");
    check(sum.state_entropy_bits >= 0.0, "entropy non-negative");

    const auto split = ds.split_by_episode(0.6, 0.2, 42);
    check(narcade::verify_disjoint_splits(split), "splits strictly disjoint");
    check(split.train_episodes.size() + split.val_episodes.size() +
              split.test_episodes.size() ==
              12,
          "split covers all episodes");

    const auto train_recs = ds.filter_by_episodes(split.train_episodes);
    check(!train_recs.empty(), "train split non-empty");

    const auto sample = ds.sample_reservoir(15, 7);
    const auto sample2 = ds.sample_reservoir(15, 7);
    check(sample.size() == 15, "reservoir sample size exact");
    check(sample[0].episode_id == sample2[0].episode_id &&
              sample[0].step_index == sample2[0].step_index,
          "reservoir sample deterministic");

    const std::string csv = ds.to_csv();
    check(csv.find("episode_id,seed,step_index,state,action") == 0,
          "dataset csv header");
    const std::string jsonl = ds.to_jsonl();
    check(jsonl.find("\"episode_id\":0") != std::string::npos,
          "dataset jsonl has first episode");
    const std::string sjson = ds.summary_json();
    check(sjson.find("\"num_episodes\": 12") != std::string::npos,
          "dataset summary json has num_episodes");

    ds.clear();
    check(ds.size() == 0 && ds.episodes().empty(), "clear empties dataset");
}

}  // namespace

int main() {
    test_entropy();
    test_collect_split_and_export();

    std::cout << "dataset_unit_test: " << g_checks << " checks, " << g_failures
              << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
