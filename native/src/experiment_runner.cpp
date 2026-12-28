#include "narcade/experiment_runner.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "narcade/diagnostics.hpp"
#include "narcade/mcts.hpp"
#include "narcade/policies.hpp"
#include "narcade/snake.hpp"

namespace narcade {

namespace {

using SteadyClock = std::chrono::steady_clock;

std::string fmt_f(double v, int prec = 3) {
    if (!std::isfinite(v)) return "0";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

}  // namespace

void mark_pareto_frontier(std::vector<SweepPointResult>& results) {
    for (std::size_t i = 0; i < results.size(); ++i) {
        bool dominated = false;
        const double si = results[i].score_stats.mean;
        const double li = results[i].action_ms_stats.p95;
        for (std::size_t j = 0; j < results.size(); ++j) {
            if (i == j) continue;
            const double sj = results[j].score_stats.mean;
            const double lj = results[j].action_ms_stats.p95;
            const bool ge_score = sj >= si;
            const bool le_lat = lj <= li;
            const bool strictly_better = sj > si || lj < li;
            if (ge_score && le_lat && strictly_better) {
                dominated = true;
                break;
            }
        }
        results[i].on_pareto_frontier = !dominated;
    }
}

MctsSweepReport run_mcts_sweep(int width, int height,
                               const std::vector<std::int64_t>& seeds,
                               const std::vector<MctsSweepPoint>& grid,
                               std::int64_t mcts_seed) {
    if (width < 2 || height < 2 || seeds.empty() || grid.empty()) {
        throw std::invalid_argument("invalid arguments to run_mcts_sweep");
    }

    const auto wall_t0 = SteadyClock::now();
    MctsSweepReport report;
    report.width = width;
    report.height = height;
    report.seeds = seeds;

    // Run shared GreedyPolicy baseline once over the paired seeds.
    std::vector<double> greedy_scores;
    greedy_scores.reserve(seeds.size());
    for (std::int64_t seed : seeds) {
        SnakeEnv env(width, height, seed);
        while (!env.done()) {
            env.step(GreedyPolicy::act(env));
        }
        greedy_scores.push_back(static_cast<double>(env.score()));
    }
    report.greedy_baseline_score = compute_descriptive_stats(greedy_scores);

    const MctsWalls empty_walls;
    for (const auto& pt : grid) {
        SweepPointResult row;
        row.config = pt;
        row.episodes = static_cast<int>(seeds.size());

        std::vector<double> scores;
        std::vector<double> steps;
        std::vector<double> act_ms;
        scores.reserve(seeds.size());
        steps.reserve(seeds.size());
        double wins = 0.0;

        MCTSPlayer player(pt.simulations, pt.rollout_steps, pt.exploration_c,
                          mcts_seed, pt.workers);

        for (std::size_t idx = 0; idx < seeds.size(); ++idx) {
            SnakeEnv env(width, height, seeds[idx]);
            while (!env.done()) {
                if (!env.food().has_value()) {
                    env.step(kStraight);
                    continue;
                }
                MctsState st;
                st.width = env.width();
                st.height = env.height();
                st.body.assign(env.body().begin(), env.body().end());
                st.food = *env.food();
                st.heading = env.heading();
                st.steps = env.steps();
                st.max_steps = env.max_steps();

                const auto t0 = SteadyClock::now();
                const int action = player.search(st, empty_walls);
                const auto t1 = SteadyClock::now();
                act_ms.push_back(
                    std::chrono::duration<double, std::milli>(t1 - t0).count());
                env.step(action);
            }
            const double sc = static_cast<double>(env.score());
            scores.push_back(sc);
            steps.push_back(static_cast<double>(env.steps()));
            if (sc > greedy_scores[idx]) wins += 1.0;
            else if (sc == greedy_scores[idx]) wins += 0.5;
        }

        row.score_stats = compute_descriptive_stats(scores);
        row.step_stats = compute_descriptive_stats(steps);
        row.action_ms_stats = compute_descriptive_stats(act_ms);
        row.score_ci = bootstrap_mean_ci(scores, 400, 0.95, 1234);
        row.win_rate_vs_greedy = wins / static_cast<double>(seeds.size());

        const auto perm =
            paired_permutation_test(scores, greedy_scores, 400, 5678);
        row.score_diff_vs_greedy = perm.statistic;
        row.p_value_vs_greedy = perm.p_value;
        report.results.push_back(std::move(row));
    }

    mark_pareto_frontier(report.results);
    const auto wall_t1 = SteadyClock::now();
    report.total_wall_seconds =
        std::chrono::duration<double>(wall_t1 - wall_t0).count();
    return report;
}

std::string sweep_report_to_json(const MctsSweepReport& report) {
    JsonWriter jw(true, 2);
    jw.begin_object()
        .kv_int("width", report.width)
        .kv_int("height", report.height)
        .kv_uint("episodes_per_config", report.seeds.size())
        .kv_double("greedy_baseline_mean", report.greedy_baseline_score.mean, 3)
        .kv_double("wall_seconds", report.total_wall_seconds, 4);
    jw.key("results").begin_array();
    for (const auto& r : report.results) {
        jw.begin_object()
            .kv_string("label", r.config.label)
            .kv_int("simulations", r.config.simulations)
            .kv_int("rollout_steps", r.config.rollout_steps)
            .kv_double("exploration_c", r.config.exploration_c, 3)
            .kv_int("workers", r.config.workers)
            .kv_double("mean_score", r.score_stats.mean, 3)
            .kv_double("ci_low", r.score_ci.low, 3)
            .kv_double("ci_high", r.score_ci.high, 3)
            .kv_double("mean_steps", r.step_stats.mean, 2)
            .kv_double("mean_action_ms", r.action_ms_stats.mean, 4)
            .kv_double("p95_action_ms", r.action_ms_stats.p95, 4)
            .kv_double("win_rate_vs_greedy", r.win_rate_vs_greedy, 4)
            .kv_double("score_diff_vs_greedy", r.score_diff_vs_greedy, 3)
            .kv_double("p_value_vs_greedy", r.p_value_vs_greedy, 5)
            .kv_bool("on_pareto_frontier", r.on_pareto_frontier)
            .end_object();
    }
    jw.end_array().end_object();
    return jw.str();
}

std::string sweep_report_to_csv(const MctsSweepReport& report) {
    CsvWriter cw;
    cw.header({"label", "simulations", "rollout_steps", "exploration_c",
               "workers", "mean_score", "ci_low", "ci_high", "mean_action_ms",
               "p95_action_ms", "win_rate_vs_greedy", "score_diff_vs_greedy",
               "p_value_vs_greedy", "pareto"});
    for (const auto& r : report.results) {
        cw.row({r.config.label, std::to_string(r.config.simulations),
                std::to_string(r.config.rollout_steps),
                fmt_f(r.config.exploration_c, 3),
                std::to_string(r.config.workers),
                fmt_f(r.score_stats.mean, 3), fmt_f(r.score_ci.low, 3),
                fmt_f(r.score_ci.high, 3), fmt_f(r.action_ms_stats.mean, 4),
                fmt_f(r.action_ms_stats.p95, 4),
                fmt_f(r.win_rate_vs_greedy, 4),
                fmt_f(r.score_diff_vs_greedy, 3),
                fmt_f(r.p_value_vs_greedy, 5),
                r.on_pareto_frontier ? "1" : "0"});
    }
    return cw.str();
}

std::string sweep_report_to_markdown(const MctsSweepReport& report) {
    std::ostringstream out;
    out << "| Config | Sims | Workers | Mean Score | 95% CI | p95 ms | vs Greedy | Pareto |\n";
    out << "| --- | ---: | ---: | ---: | --- | ---: | ---: | :---: |\n";
    for (const auto& r : report.results) {
        out << "| " << r.config.label << " | " << r.config.simulations << " | "
            << r.config.workers << " | " << fmt_f(r.score_stats.mean, 2)
            << " | [" << fmt_f(r.score_ci.low, 1) << ", "
            << fmt_f(r.score_ci.high, 1) << "] | "
            << fmt_f(r.action_ms_stats.p95, 3) << " | "
            << (r.score_diff_vs_greedy >= 0.0 ? "+" : "")
            << fmt_f(r.score_diff_vs_greedy, 2) << " | "
            << (r.on_pareto_frontier ? "yes" : "no") << " |\n";
    }
    return out.str();
}

}  // namespace narcade
