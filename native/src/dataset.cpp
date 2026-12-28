#include "narcade/dataset.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include "narcade/diagnostics.hpp"
#include "narcade/rng.hpp"

namespace narcade {

namespace {

std::string fmt_double(double v, int prec = 4) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

}  // namespace

double histogram_entropy_bits(const std::vector<std::int64_t>& counts) {
    std::int64_t total = 0;
    for (std::int64_t c : counts) {
        if (c > 0) total += c;
    }
    if (total <= 0) return 0.0;
    double h = 0.0;
    const double dt = static_cast<double>(total);
    for (std::int64_t c : counts) {
        if (c <= 0) continue;
        const double p = static_cast<double>(c) / dt;
        h -= p * std::log2(p);
    }
    return h;
}

bool verify_disjoint_splits(const DatasetSplit& split) {
    std::unordered_set<std::int64_t> seen;
    auto check_insert = [&](const std::vector<std::int64_t>& ids) {
        for (std::int64_t id : ids) {
            if (!seen.insert(id).second) return false;
        }
        return true;
    };
    return check_insert(split.train_episodes) &&
           check_insert(split.val_episodes) &&
           check_insert(split.test_episodes);
}

void TrajectoryDataset::clear() {
    records_.clear();
    episodes_.clear();
    next_episode_id_ = 0;
}

void TrajectoryDataset::add_record(const TrajectoryRecord& rec) {
    records_.push_back(rec);
}

void TrajectoryDataset::collect(Player& player,
                                const std::vector<std::int64_t>& seeds,
                                int width, int height, bool double_reset) {
    for (std::int64_t seed : seeds) {
        SnakeEnv env(width, height, seed);
        if (double_reset) env.reset();

        const std::int64_t ep_id = next_episode_id_++;
        EpisodeMeta meta;
        meta.episode_id = ep_id;
        meta.seed = seed;
        meta.record_offset = records_.size();

        int step_idx = 0;
        while (!env.done()) {
            const int s_before = env.encode_state();
            const int heading_before = env.heading();
            const auto reach = analyze_reachability(env);
            const int food_dist = env.food().has_value()
                                      ? manhattan_distance(env.body().back(),
                                                           *env.food())
                                      : -1;
            const int action = player.act(env);
            const StepResult res = env.step(action);

            TrajectoryRecord rec;
            rec.episode_id = ep_id;
            rec.seed = seed;
            rec.step_index = step_idx++;
            rec.state = s_before;
            rec.action = action;
            rec.reward = res.reward;
            rec.next_state = res.state;
            rec.done = res.done;
            rec.score_after = env.score();
            rec.heading = heading_before;
            rec.body_len = env.body().size();
            rec.food_dist = food_dist;
            rec.safe_actions = reach.safe_action_count;
            rec.reason = res.reason.value_or("");
            records_.push_back(std::move(rec));
            meta.total_reward += res.reward;
            if (res.done) meta.terminal_reason = res.reason.value_or("unknown");
        }

        meta.final_score = env.score();
        meta.steps = env.steps();
        meta.record_count = records_.size() - meta.record_offset;
        episodes_.push_back(std::move(meta));
    }
}

DatasetSummary TrajectoryDataset::summarize() const {
    DatasetSummary sum;
    sum.num_episodes = episodes_.size();
    sum.num_transitions = records_.size();

    if (!episodes_.empty()) {
        double score_sum = 0.0;
        double step_sum = 0.0;
        for (const auto& ep : episodes_) {
            score_sum += static_cast<double>(ep.final_score);
            step_sum += static_cast<double>(ep.steps);
        }
        const double ne = static_cast<double>(episodes_.size());
        sum.mean_episode_score = score_sum / ne;
        sum.mean_episode_steps = step_sum / ne;
    }

    if (!records_.empty()) {
        double r_sum = 0.0;
        for (const auto& r : records_) {
            r_sum += r.reward;
            if (r.action >= 0 && r.action < 3) {
                sum.action_counts[static_cast<std::size_t>(r.action)] += 1;
            }
            if (r.state >= 0 && r.state < 32) {
                sum.state_counts[static_cast<std::size_t>(r.state)] += 1;
            }
        }
        sum.mean_reward = r_sum / static_cast<double>(records_.size());
    }

    std::vector<std::int64_t> sc(sum.state_counts.begin(),
                                 sum.state_counts.end());
    for (std::int64_t c : sc) {
        if (c > 0) ++sum.unique_states_visited;
    }
    sum.state_entropy_bits = histogram_entropy_bits(sc);
    return sum;
}

DatasetSplit TrajectoryDataset::split_by_episode(double train_frac,
                                                 double val_frac,
                                                 std::int64_t seed) const {
    if (train_frac < 0.0 || val_frac < 0.0 || train_frac + val_frac > 1.0) {
        throw std::invalid_argument("invalid split fractions");
    }
    std::vector<std::int64_t> ids;
    ids.reserve(episodes_.size());
    for (const auto& ep : episodes_) ids.push_back(ep.episode_id);

    // Deterministic Fisher-Yates shuffle using PythonRandom.
    PythonRandom rng(seed);
    for (std::size_t i = ids.size(); i > 1; --i) {
        const std::size_t j = static_cast<std::size_t>(rng.randbelow(i));
        std::swap(ids[i - 1], ids[j]);
    }

    const std::size_t n = ids.size();
    const std::size_t n_train =
        static_cast<std::size_t>(std::floor(train_frac * static_cast<double>(n)));
    const std::size_t n_val =
        static_cast<std::size_t>(std::floor(val_frac * static_cast<double>(n)));

    DatasetSplit split;
    for (std::size_t i = 0; i < n; ++i) {
        if (i < n_train) split.train_episodes.push_back(ids[i]);
        else if (i < n_train + n_val) split.val_episodes.push_back(ids[i]);
        else split.test_episodes.push_back(ids[i]);
    }
    return split;
}

std::vector<TrajectoryRecord> TrajectoryDataset::filter_by_episodes(
    const std::vector<std::int64_t>& episode_ids) const {
    std::unordered_set<std::int64_t> allow(episode_ids.begin(),
                                           episode_ids.end());
    std::vector<TrajectoryRecord> out;
    for (const auto& r : records_) {
        if (allow.count(r.episode_id) > 0) out.push_back(r);
    }
    return out;
}

std::vector<TrajectoryRecord> TrajectoryDataset::sample_reservoir(
    std::size_t k, std::int64_t seed) const {
    if (k >= records_.size()) return records_;
    std::vector<TrajectoryRecord> out(records_.begin(),
                                      records_.begin() + static_cast<std::ptrdiff_t>(k));
    PythonRandom rng(seed);
    for (std::size_t i = k; i < records_.size(); ++i) {
        const std::size_t j = static_cast<std::size_t>(rng.randbelow(i + 1));
        if (j < k) out[j] = records_[i];
    }
    return out;
}

std::string TrajectoryDataset::to_csv() const {
    CsvWriter cw;
    cw.header({"episode_id", "seed", "step_index", "state", "action", "reward",
               "next_state", "done", "score_after", "heading", "body_len",
               "food_dist", "safe_actions", "reason"});
    for (const auto& r : records_) {
        cw.row({std::to_string(r.episode_id), std::to_string(r.seed),
                std::to_string(r.step_index), std::to_string(r.state),
                std::to_string(r.action), fmt_double(r.reward, 4),
                std::to_string(r.next_state), r.done ? "1" : "0",
                std::to_string(r.score_after), std::to_string(r.heading),
                std::to_string(r.body_len), std::to_string(r.food_dist),
                std::to_string(r.safe_actions), r.reason});
    }
    return cw.str();
}

std::string TrajectoryDataset::to_jsonl() const {
    std::ostringstream out;
    for (const auto& r : records_) {
        JsonWriter jw(false);
        jw.begin_object()
            .kv_int("episode_id", r.episode_id)
            .kv_int("seed", r.seed)
            .kv_int("step_index", r.step_index)
            .kv_int("state", r.state)
            .kv_int("action", r.action)
            .kv_double("reward", r.reward, 4)
            .kv_int("next_state", r.next_state)
            .kv_bool("done", r.done)
            .kv_int("score_after", r.score_after)
            .kv_int("heading", r.heading)
            .kv_uint("body_len", r.body_len)
            .kv_int("food_dist", r.food_dist)
            .kv_int("safe_actions", r.safe_actions)
            .kv_string("reason", r.reason)
            .end_object();
        out << jw.str() << '\n';
    }
    return out.str();
}

std::string TrajectoryDataset::summary_json() const {
    const auto s = summarize();
    JsonWriter jw(true, 2);
    jw.begin_object()
        .kv_uint("num_episodes", s.num_episodes)
        .kv_uint("num_transitions", s.num_transitions)
        .kv_double("mean_episode_score", s.mean_episode_score, 3)
        .kv_double("mean_episode_steps", s.mean_episode_steps, 3)
        .kv_double("mean_reward", s.mean_reward, 4)
        .kv_int("unique_states_visited", s.unique_states_visited)
        .kv_double("state_entropy_bits", s.state_entropy_bits, 4)
        .key("action_counts")
        .begin_array()
        .int_value(s.action_counts[0])
        .int_value(s.action_counts[1])
        .int_value(s.action_counts[2])
        .end_array()
        .end_object();
    return jw.str();
}

}  // namespace narcade
