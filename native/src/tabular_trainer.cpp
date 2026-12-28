#include "narcade/tabular_trainer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "narcade/diagnostics.hpp"

namespace narcade {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kNumStates = 32;
constexpr int kNumActions = 3;

std::string fmt_val(double v, int prec = 4) {
    if (!std::isfinite(v)) return "0";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

int argmax_first(const std::vector<double>& row) {
    int best = 0;
    double best_v = row[0];
    for (int i = 1; i < static_cast<int>(row.size()); ++i) {
        if (row[static_cast<std::size_t>(i)] > best_v) {
            best_v = row[static_cast<std::size_t>(i)];
            best = i;
        }
    }
    return best;
}

double max_val(const std::vector<double>& row) {
    double best = row[0];
    for (std::size_t i = 1; i < row.size(); ++i) {
        if (row[i] > best) best = row[i];
    }
    return best;
}

int epsilon_greedy_action(const QTablePolicy::Table& q, int state,
                          double epsilon, PythonRandom& rng) {
    if (rng.random() < epsilon) {
        return static_cast<int>(rng.choice_index(kNumActions));
    }
    return argmax_first(q[static_cast<std::size_t>(state)]);
}

double expected_sarsa_target_value(const std::vector<double>& row,
                                   double epsilon) {
    const int best = argmax_first(row);
    const double base_p = epsilon / static_cast<double>(kNumActions);
    double ev = 0.0;
    for (int a = 0; a < kNumActions; ++a) {
        const double p = base_p + (a == best ? (1.0 - epsilon) : 0.0);
        ev += p * row[static_cast<std::size_t>(a)];
    }
    return ev;
}

double eval_policy_mean(const QTablePolicy::Table& q, int width, int height,
                        int episodes, std::int64_t seed0, double& max_score) {
    QTablePolicy pol(q);
    double sum = 0.0;
    max_score = 0.0;
    for (int i = 0; i < episodes; ++i) {
        SnakeEnv env(width, height, seed0 + i);
        while (!env.done()) {
            env.step(pol.act(env));
        }
        sum += static_cast<double>(env.score());
        if (env.score() > max_score) max_score = env.score();
    }
    return episodes > 0 ? sum / static_cast<double>(episodes) : 0.0;
}

double compute_q_l2_diff(const QTablePolicy::Table& a,
                         const QTablePolicy::Table& b) {
    double sq = 0.0;
    for (int s = 0; s < kNumStates; ++s) {
        for (int act = 0; act < kNumActions; ++act) {
            const double d = a[static_cast<std::size_t>(s)]
                              [static_cast<std::size_t>(act)] -
                             b[static_cast<std::size_t>(s)]
                              [static_cast<std::size_t>(act)];
            sq += d * d;
        }
    }
    return std::sqrt(sq);
}

double compute_policy_flip_rate(const QTablePolicy::Table& prev,
                                const QTablePolicy::Table& cur) {
    int flips = 0;
    for (int s = 0; s < kNumStates; ++s) {
        if (argmax_first(prev[static_cast<std::size_t>(s)]) !=
            argmax_first(cur[static_cast<std::size_t>(s)])) {
            ++flips;
        }
    }
    return static_cast<double>(flips) / static_cast<double>(kNumStates);
}

struct DynaTransition {
    double reward = 0.0;
    int next_state = 0;
    bool done = false;
};

}  // namespace

double ScalarSchedule::value_at(int step) const {
    const int s = std::max(0, step);
    switch (kind) {
        case ScheduleKind::Constant:
            return start;
        case ScheduleKind::Linear: {
            if (total_steps <= 1) return end;
            const double t =
                std::clamp(static_cast<double>(s) /
                               static_cast<double>(total_steps - 1),
                           0.0, 1.0);
            return start + t * (end - start);
        }
        case ScheduleKind::Exponential: {
            const double v = start * std::pow(decay_rate, static_cast<double>(s));
            return end <= start ? std::max(end, v) : std::min(end, v);
        }
        case ScheduleKind::Cosine: {
            if (total_steps <= 1) return end;
            const double t =
                std::clamp(static_cast<double>(s) /
                               static_cast<double>(total_steps - 1),
                           0.0, 1.0);
            return end + 0.5 * (start - end) * (1.0 + std::cos(kPi * t));
        }
    }
    return start;
}

TabularAlgorithm parse_tabular_algorithm(const std::string& name) {
    if (name == "qlearn" || name == "q-learning" || name == "qlearning") {
        return TabularAlgorithm::QLearning;
    }
    if (name == "sarsa") return TabularAlgorithm::Sarsa;
    if (name == "expected-sarsa" || name == "expected_sarsa") {
        return TabularAlgorithm::ExpectedSarsa;
    }
    if (name == "double-q" || name == "double_q") {
        return TabularAlgorithm::DoubleQLearning;
    }
    if (name == "dyna-q" || name == "dyna_q") return TabularAlgorithm::DynaQ;
    throw std::invalid_argument("unknown tabular algorithm: " + name);
}

std::string tabular_algorithm_name(TabularAlgorithm alg) {
    switch (alg) {
        case TabularAlgorithm::QLearning:
            return "qlearning";
        case TabularAlgorithm::Sarsa:
            return "sarsa";
        case TabularAlgorithm::ExpectedSarsa:
            return "expected_sarsa";
        case TabularAlgorithm::DoubleQLearning:
            return "double_q";
        case TabularAlgorithm::DynaQ:
            return "dyna_q";
    }
    return "unknown";
}

TabularTrainResult train_tabular_agent(const TabularTrainConfig& config) {
    if (config.episodes < 1 || config.width < 2 || config.height < 2) {
        throw std::invalid_argument("invalid tabular training config");
    }

    TabularTrainResult res;
    res.config = config;
    QTablePolicy::Table q1(kNumStates, std::vector<double>(kNumActions, 0.0));
    QTablePolicy::Table q2(kNumStates, std::vector<double>(kNumActions, 0.0));
    QTablePolicy::Table last_ckpt_q = q1;

    PythonRandom rng(config.seed);
    std::vector<std::pair<int, int>> observed_sa;
    std::unordered_map<int, DynaTransition> dyna_model;

    double td_abs_sum = 0.0;
    std::int64_t td_count = 0;
    double recent_score_sum = 0.0;
    int recent_score_count = 0;

    auto clip_r = [&](double r) {
        if (config.reward_clip <= 0.0) return r;
        return std::clamp(r, -config.reward_clip, config.reward_clip);
    };

    auto combined_q = [&]() {
        if (config.algorithm != TabularAlgorithm::DoubleQLearning) return q1;
        QTablePolicy::Table out(kNumStates, std::vector<double>(kNumActions, 0.0));
        for (int s = 0; s < kNumStates; ++s) {
            for (int a = 0; a < kNumActions; ++a) {
                out[static_cast<std::size_t>(s)][static_cast<std::size_t>(a)] =
                    0.5 * (q1[static_cast<std::size_t>(s)]
                             [static_cast<std::size_t>(a)] +
                           q2[static_cast<std::size_t>(s)]
                             [static_cast<std::size_t>(a)]);
            }
        }
        return out;
    };

    for (int ep = 0; ep < config.episodes; ++ep) {
        const double eps = config.epsilon_schedule.value_at(ep);
        const double alpha =
            config.alpha_schedule.kind == ScheduleKind::Constant
                ? config.alpha
                : config.alpha_schedule.value_at(ep);

        SnakeEnv env(config.width, config.height, config.seed + ep + 1);
        int state = env.encode_state();
        int action = epsilon_greedy_action(
            config.algorithm == TabularAlgorithm::DoubleQLearning ? combined_q()
                                                                  : q1,
            state, eps, rng);
        double ep_reward = 0.0;

        while (!env.done()) {
            const StepResult step = env.step(action);
            const double r = clip_r(step.reward);
            const int next_state = step.state;
            ep_reward += step.reward;
            ++res.total_transitions;

            int next_action = 0;
            if (!step.done) {
                next_action = epsilon_greedy_action(
                    config.algorithm == TabularAlgorithm::DoubleQLearning
                        ? combined_q()
                        : q1,
                    next_state, eps, rng);
            }

            double td_err = 0.0;
            const auto s_idx = static_cast<std::size_t>(state);
            const auto a_idx = static_cast<std::size_t>(action);
            const auto ns_idx = static_cast<std::size_t>(next_state);

            if (config.algorithm == TabularAlgorithm::QLearning ||
                config.algorithm == TabularAlgorithm::DynaQ) {
                const double target =
                    step.done ? r : r + config.gamma * max_val(q1[ns_idx]);
                td_err = target - q1[s_idx][a_idx];
                q1[s_idx][a_idx] += alpha * td_err;
            } else if (config.algorithm == TabularAlgorithm::Sarsa) {
                const double target =
                    step.done
                        ? r
                        : r + config.gamma *
                                  q1[ns_idx]
                                    [static_cast<std::size_t>(next_action)];
                td_err = target - q1[s_idx][a_idx];
                q1[s_idx][a_idx] += alpha * td_err;
            } else if (config.algorithm == TabularAlgorithm::ExpectedSarsa) {
                const double target =
                    step.done
                        ? r
                        : r + config.gamma *
                                  expected_sarsa_target_value(q1[ns_idx], eps);
                td_err = target - q1[s_idx][a_idx];
                q1[s_idx][a_idx] += alpha * td_err;
            } else if (config.algorithm == TabularAlgorithm::DoubleQLearning) {
                if (rng.randbelow(2) == 0) {
                    const int best_next = argmax_first(q1[ns_idx]);
                    const double target =
                        step.done
                            ? r
                            : r + config.gamma *
                                      q2[ns_idx]
                                        [static_cast<std::size_t>(best_next)];
                    td_err = target - q1[s_idx][a_idx];
                    q1[s_idx][a_idx] += alpha * td_err;
                } else {
                    const int best_next = argmax_first(q2[ns_idx]);
                    const double target =
                        step.done
                            ? r
                            : r + config.gamma *
                                      q1[ns_idx]
                                        [static_cast<std::size_t>(best_next)];
                    td_err = target - q2[s_idx][a_idx];
                    q2[s_idx][a_idx] += alpha * td_err;
                }
            }

            if (config.algorithm == TabularAlgorithm::DynaQ) {
                const int key = state * kNumActions + action;
                if (dyna_model.find(key) == dyna_model.end()) {
                    observed_sa.emplace_back(state, action);
                }
                dyna_model[key] = {r, next_state, step.done};
                for (int p = 0; p < config.dyna_planning_steps &&
                                !observed_sa.empty();
                     ++p) {
                    const auto [ps, pa] = observed_sa[static_cast<std::size_t>(
                        rng.randbelow(observed_sa.size()))];
                    const DynaTransition& tr =
                        dyna_model.at(ps * kNumActions + pa);
                    const double pt =
                        tr.done
                            ? tr.reward
                            : tr.reward +
                                  config.gamma *
                                      max_val(q1[static_cast<std::size_t>(
                                          tr.next_state)]);
                    q1[static_cast<std::size_t>(ps)]
                      [static_cast<std::size_t>(pa)] +=
                        alpha * (pt - q1[static_cast<std::size_t>(ps)]
                                        [static_cast<std::size_t>(pa)]);
                }
            }

            td_abs_sum += std::abs(td_err);
            ++td_count;
            state = next_state;
            action = next_action;
        }

        res.episode_rewards.push_back(ep_reward);
        res.episode_scores.push_back(env.score());
        res.episode_steps.push_back(env.steps());
        recent_score_sum += static_cast<double>(env.score());
        ++recent_score_count;

        const bool is_ckpt =
            (config.eval_every > 0 && ((ep + 1) % config.eval_every == 0)) ||
            (ep + 1 == config.episodes);
        if (is_ckpt) {
            const auto cur_q = combined_q();
            double eval_max = 0.0;
            const double eval_mean =
                eval_policy_mean(cur_q, config.width, config.height,
                                 config.eval_episodes, config.eval_seed0,
                                 eval_max);
            TrainingCheckpoint ckpt;
            ckpt.episode = ep + 1;
            ckpt.epsilon = eps;
            ckpt.alpha = alpha;
            ckpt.train_mean_score =
                recent_score_count > 0
                    ? recent_score_sum / static_cast<double>(recent_score_count)
                    : 0.0;
            ckpt.eval_mean_score = eval_mean;
            ckpt.eval_max_score = eval_max;
            ckpt.mean_abs_td_error =
                td_count > 0 ? td_abs_sum / static_cast<double>(td_count) : 0.0;
            ckpt.q_delta_l2 = compute_q_l2_diff(last_ckpt_q, cur_q);
            ckpt.greedy_policy_flip_rate =
                compute_policy_flip_rate(last_ckpt_q, cur_q);
            res.checkpoints.push_back(ckpt);

            last_ckpt_q = cur_q;
            recent_score_sum = 0.0;
            recent_score_count = 0;
            td_abs_sum = 0.0;
            td_count = 0;
            res.final_eval_mean_score = eval_mean;
        }
    }

    res.q_table = combined_q();
    return res;
}

std::vector<TabularTrainResult> compare_tabular_algorithms(
    const TabularTrainConfig& base_config) {
    const std::vector<TabularAlgorithm> algs = {
        TabularAlgorithm::QLearning,
        TabularAlgorithm::Sarsa,
        TabularAlgorithm::ExpectedSarsa,
        TabularAlgorithm::DoubleQLearning,
        TabularAlgorithm::DynaQ,
    };
    std::vector<TabularTrainResult> out;
    out.reserve(algs.size());
    for (TabularAlgorithm alg : algs) {
        TabularTrainConfig cfg = base_config;
        cfg.algorithm = alg;
        out.push_back(train_tabular_agent(cfg));
    }
    return out;
}

std::string tabular_result_to_json(const TabularTrainResult& result) {
    JsonWriter jw(true, 2);
    jw.begin_object()
        .kv_string("algorithm", tabular_algorithm_name(result.config.algorithm))
        .kv_int("episodes", result.config.episodes)
        .kv_int("total_transitions", result.total_transitions)
        .kv_double("final_eval_mean_score", result.final_eval_mean_score, 3);
    jw.key("checkpoints").begin_array();
    for (const auto& c : result.checkpoints) {
        jw.begin_object()
            .kv_int("episode", c.episode)
            .kv_double("epsilon", c.epsilon, 4)
            .kv_double("train_mean_score", c.train_mean_score, 3)
            .kv_double("eval_mean_score", c.eval_mean_score, 3)
            .kv_double("eval_max_score", c.eval_max_score, 1)
            .kv_double("mean_abs_td_error", c.mean_abs_td_error, 4)
            .kv_double("q_delta_l2", c.q_delta_l2, 4)
            .kv_double("policy_flip_rate", c.greedy_policy_flip_rate, 4)
            .end_object();
    }
    jw.end_array().end_object();
    return jw.str();
}

std::string tabular_comparison_to_csv(
    const std::vector<TabularTrainResult>& results) {
    CsvWriter cw;
    cw.header({"algorithm", "episodes", "total_transitions",
               "final_eval_mean_score", "final_td_error", "final_q_delta_l2"});
    for (const auto& r : results) {
        const double td =
            r.checkpoints.empty() ? 0.0 : r.checkpoints.back().mean_abs_td_error;
        const double qd =
            r.checkpoints.empty() ? 0.0 : r.checkpoints.back().q_delta_l2;
        cw.row({tabular_algorithm_name(r.config.algorithm),
                std::to_string(r.config.episodes),
                std::to_string(r.total_transitions),
                fmt_val(r.final_eval_mean_score, 3), fmt_val(td, 4),
                fmt_val(qd, 4)});
    }
    return cw.str();
}

}  // namespace narcade
