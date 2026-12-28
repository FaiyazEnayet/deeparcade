#include "narcade/arena.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "narcade/diagnostics.hpp"
#include "narcade/tournament.hpp"

namespace narcade {

namespace {

using SteadyClock = std::chrono::steady_clock;

std::string fmt_double(double v, int prec = 2) {
    if (!std::isfinite(v)) return "0";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

struct TimedEpisode {
    int score = 0;
    std::int64_t steps = 0;
    std::string cause = "none";
    std::vector<double> action_us;
};

TimedEpisode run_timed_episode(Player& player, std::int64_t seed, int width,
                               int height, bool double_reset) {
    SnakeEnv env(width, height, seed);
    if (double_reset) env.reset();

    TimedEpisode out;
    out.action_us.reserve(64);
    StepResult last;
    while (!env.done()) {
        const auto t0 = SteadyClock::now();
        const int action = player.act(env);
        const auto t1 = SteadyClock::now();
        const double us =
            std::chrono::duration<double, std::micro>(t1 - t0).count();
        out.action_us.push_back(us);

        const SnakeEnv before = env;
        last = env.step(action);
        if (last.done) {
            out.cause = classify_terminal_cause(before, action, last);
        }
    }
    out.score = env.score();
    out.steps = env.steps();
    return out;
}

ArenaMatch play_paired_match(int round_index, std::size_t idx_a,
                             std::size_t idx_b, Player& pa, Player& pb,
                             const std::vector<std::int64_t>& seeds,
                             const ArenaConfig& cfg,
                             std::vector<AgentStanding>& standings,
                             std::vector<std::vector<double>>& pair_scores_a,
                             std::vector<std::vector<double>>& pair_scores_b,
                             std::vector<std::vector<double>>& bt_wins,
                             std::vector<std::vector<Glicko2Match>>& glicko_log,
                             std::int64_t& total_episodes,
                             std::int64_t& total_steps,
                             std::vector<std::vector<double>>& all_scores,
                             std::vector<std::vector<double>>& all_steps,
                             std::vector<std::vector<double>>& all_action_us) {
    ArenaMatch match;
    match.round_index = round_index;
    match.idx_a = idx_a;
    match.idx_b = idx_b;

    double sum_a = 0.0;
    double sum_b = 0.0;
    const std::size_t n_agents = standings.size();

    for (std::int64_t seed : seeds) {
        const TimedEpisode ea = run_timed_episode(pa, seed, cfg.width,
                                                  cfg.height, cfg.double_reset);
        const TimedEpisode eb = run_timed_episode(pb, seed, cfg.width,
                                                  cfg.height, cfg.double_reset);
        total_episodes += 2;
        total_steps += ea.steps + eb.steps;

        const DescriptiveStats lat_a = compute_descriptive_stats(ea.action_us);
        const DescriptiveStats lat_b = compute_descriptive_stats(eb.action_us);

        MatchGameTelemetry gt;
        gt.seed = seed;
        gt.score_a = ea.score;
        gt.score_b = eb.score;
        gt.steps_a = ea.steps;
        gt.steps_b = eb.steps;
        gt.cause_a = ea.cause;
        gt.cause_b = eb.cause;
        gt.mean_us_a = lat_a.mean;
        gt.mean_us_b = lat_b.mean;
        gt.p95_us_a = lat_a.p95;
        gt.p95_us_b = lat_b.p95;
        match.games.push_back(std::move(gt));

        sum_a += static_cast<double>(ea.score);
        sum_b += static_cast<double>(eb.score);
        all_scores[idx_a].push_back(static_cast<double>(ea.score));
        all_scores[idx_b].push_back(static_cast<double>(eb.score));
        all_steps[idx_a].push_back(static_cast<double>(ea.steps));
        all_steps[idx_b].push_back(static_cast<double>(eb.steps));
        for (double u : ea.action_us) all_action_us[idx_a].push_back(u);
        for (double u : eb.action_us) all_action_us[idx_b].push_back(u);

        auto record_cause = [](AgentStanding& st, const std::string& c) {
            if (c == "wall") ++st.wall_deaths;
            else if (c == "self") ++st.self_deaths;
            else if (c == "timeout") ++st.timeouts;
            else if (c == "win") ++st.board_wins;
        };
        record_cause(standings[idx_a], ea.cause);
        record_cause(standings[idx_b], eb.cause);

        const double sa = match_result(ea.score, eb.score);
        const double sb = 1.0 - sa;
        if (sa == 1.0) {
            ++match.wins_a;
            ++standings[idx_a].wins;
            ++standings[idx_b].losses;
            standings[idx_a].points += 1.0;
        } else if (sa == 0.5) {
            ++match.draws;
            ++standings[idx_a].draws;
            ++standings[idx_b].draws;
            standings[idx_a].points += 0.5;
            standings[idx_b].points += 0.5;
        } else {
            ++match.wins_b;
            ++standings[idx_b].wins;
            ++standings[idx_a].losses;
            standings[idx_b].points += 1.0;
        }

        const double exp_a = elo_expected(standings[idx_a].elo,
                                          standings[idx_b].elo);
        standings[idx_a].elo += cfg.elo_k * (sa - exp_a);
        standings[idx_b].elo += cfg.elo_k * (sb - (1.0 - exp_a));

        bt_wins[idx_a][idx_b] += sa;
        bt_wins[idx_b][idx_a] += sb;
        glicko_log[idx_a].push_back({standings[idx_b].glicko2.rating,
                                     standings[idx_b].glicko2.rd, sa});
        glicko_log[idx_b].push_back({standings[idx_a].glicko2.rating,
                                     standings[idx_a].glicko2.rd, sb});

        const std::size_t flat_ab = idx_a * n_agents + idx_b;
        pair_scores_a[flat_ab].push_back(static_cast<double>(ea.score));
        pair_scores_b[flat_ab].push_back(static_cast<double>(eb.score));
    }

    if (!seeds.empty()) {
        match.mean_score_a = sum_a / static_cast<double>(seeds.size());
        match.mean_score_b = sum_b / static_cast<double>(seeds.size());
    }
    return match;
}

}  // namespace

ArenaFormat parse_arena_format(const std::string& name) {
    if (name == "round-robin" || name == "rr") return ArenaFormat::RoundRobin;
    if (name == "swiss") return ArenaFormat::Swiss;
    if (name == "elimination" || name == "elim") {
        return ArenaFormat::SingleElimination;
    }
    throw std::invalid_argument("unknown arena format: " + name);
}

std::string arena_format_name(ArenaFormat fmt) {
    switch (fmt) {
        case ArenaFormat::RoundRobin:
            return "round-robin";
        case ArenaFormat::Swiss:
            return "swiss";
        case ArenaFormat::SingleElimination:
            return "elimination";
    }
    return "unknown";
}

std::unique_ptr<Player> build_arena_player(
    const AgentSpec& spec, const ArenaConfig& cfg,
    const QTablePolicy::Table* qtable, const DqnWeights* dqn_weights) {
    if (spec.kind == "random") {
        const std::int64_t seed = spec.rng_seed != 0 ? spec.rng_seed : 999;
        return std::make_unique<RandomPlayer>(seed);
    }
    if (spec.kind == "greedy") {
        return std::make_unique<GreedyPlayer>();
    }
    if (spec.kind == "rookie" || spec.kind == "qtable") {
        if (!qtable) {
            throw std::invalid_argument("qtable required for agent: " + spec.id);
        }
        return std::make_unique<QTablePlayer>(*qtable);
    }
    if (spec.kind == "pro" || spec.kind == "dqn") {
        if (!dqn_weights) {
            throw std::invalid_argument(
                "dqn weights required for agent: " + spec.id);
        }
        return std::make_unique<DqnPlayer>(*dqn_weights);
    }
    if (spec.kind == "grandmaster" || spec.kind == "mcts") {
        const int sims = spec.mcts_sims > 0 ? spec.mcts_sims : cfg.mcts_sims;
        const int workers =
            spec.mcts_workers > 0 ? spec.mcts_workers : cfg.mcts_workers;
        const std::int64_t seed = spec.rng_seed != 0 ? spec.rng_seed : 31337;
        return std::make_unique<MctsPlayer>(sims, seed, workers);
    }
    throw std::invalid_argument("unknown agent kind: " + spec.kind);
}

std::vector<std::pair<std::size_t, std::size_t>> generate_swiss_pairings(
    const std::vector<double>& points,
    const std::vector<std::vector<int>>& played_counts) {
    const std::size_t n = points.size();
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) {
                         return points[a] > points[b];
                     });

    std::vector<bool> used(n, false);
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    pairs.reserve(n / 2);

    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t a = order[i];
        if (used[a]) continue;
        std::size_t best_b = n;
        int best_repeats = 1000000;
        for (std::size_t j = i + 1; j < n; ++j) {
            const std::size_t b = order[j];
            if (used[b]) continue;
            const int rep = played_counts[a][b];
            if (rep < best_repeats) {
                best_repeats = rep;
                best_b = b;
                if (rep == 0) break;
            }
        }
        if (best_b < n) {
            used[a] = true;
            used[best_b] = true;
            pairs.emplace_back(a, best_b);
        }
    }
    return pairs;
}

ArenaResult run_arena(const std::vector<AgentSpec>& specs,
                      const ArenaConfig& config,
                      const QTablePolicy::Table* qtable,
                      const DqnWeights* dqn_weights) {
    if (specs.size() < 2) {
        throw std::invalid_argument("run_arena requires at least 2 agents");
    }
    if (config.games_per_match < 1 || config.rounds < 1) {
        throw std::invalid_argument(
            "run_arena requires games_per_match >= 1 and rounds >= 1");
    }

    const auto wall_start = SteadyClock::now();
    const std::size_t n = specs.size();
    ArenaResult res;
    res.config = config;
    res.agents = specs;
    res.standings.resize(n);

    std::vector<std::unique_ptr<Player>> players;
    players.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        res.standings[i].index = i;
        res.standings[i].id = specs[i].id;
        res.standings[i].kind = specs[i].kind;
        res.standings[i].elo = config.initial_elo;
        res.standings[i].glicko2 = Glicko2Rating{1500.0, 350.0, 0.06};
        players.push_back(
            build_arena_player(specs[i], config, qtable, dqn_weights));
    }

    std::vector<std::vector<double>> bt_wins(n, std::vector<double>(n, 0.0));
    std::vector<std::vector<int>> played_counts(n, std::vector<int>(n, 0));
    std::vector<std::vector<double>> pair_scores_a(n * n);
    std::vector<std::vector<double>> pair_scores_b(n * n);
    std::vector<std::vector<double>> all_scores(n);
    std::vector<std::vector<double>> all_steps(n);
    std::vector<std::vector<double>> all_action_us(n);
    std::vector<std::vector<Glicko2Match>> glicko_log(n);

    std::int64_t next_seed = config.seed0;
    auto take_seeds = [&]() {
        std::vector<std::int64_t> seeds;
        seeds.reserve(static_cast<std::size_t>(config.games_per_match));
        for (int g = 0; g < config.games_per_match; ++g) {
            seeds.push_back(next_seed++);
        }
        return seeds;
    };

    if (config.format == ArenaFormat::RoundRobin) {
        for (int r = 0; r < config.rounds; ++r) {
            const std::vector<std::int64_t> seeds = take_seeds();
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = i + 1; j < n; ++j) {
                    res.matches.push_back(play_paired_match(
                        r, i, j, *players[i], *players[j], seeds, config,
                        res.standings, pair_scores_a, pair_scores_b, bt_wins,
                        glicko_log, res.total_episodes_played,
                        res.total_steps_played, all_scores, all_steps,
                        all_action_us));
                    ++played_counts[i][j];
                    ++played_counts[j][i];
                }
            }
            for (std::size_t i = 0; i < n; ++i) {
                res.standings[i].glicko2 =
                    glicko2_update(res.standings[i].glicko2, glicko_log[i]);
                glicko_log[i].clear();
            }
        }
    } else if (config.format == ArenaFormat::Swiss) {
        for (int r = 0; r < config.rounds; ++r) {
            std::vector<double> pts(n);
            for (std::size_t i = 0; i < n; ++i) pts[i] = res.standings[i].points;
            const auto pairs = generate_swiss_pairings(pts, played_counts);
            const std::vector<std::int64_t> seeds = take_seeds();
            for (const auto& pr : pairs) {
                const std::size_t i = pr.first;
                const std::size_t j = pr.second;
                res.matches.push_back(play_paired_match(
                    r, i, j, *players[i], *players[j], seeds, config,
                    res.standings, pair_scores_a, pair_scores_b, bt_wins,
                    glicko_log, res.total_episodes_played,
                    res.total_steps_played, all_scores, all_steps,
                    all_action_us));
                ++played_counts[i][j];
                ++played_counts[j][i];
            }
            for (std::size_t i = 0; i < n; ++i) {
                res.standings[i].glicko2 =
                    glicko2_update(res.standings[i].glicko2, glicko_log[i]);
                glicko_log[i].clear();
            }
        }
    } else {
        std::vector<std::size_t> bracket(n);
        std::iota(bracket.begin(), bracket.end(), 0);
        int r = 0;
        while (bracket.size() > 1) {
            std::vector<std::size_t> next_bracket;
            const std::vector<std::int64_t> seeds = take_seeds();
            for (std::size_t i = 0; i < bracket.size(); i += 2) {
                if (i + 1 >= bracket.size()) {
                    next_bracket.push_back(bracket[i]);
                    continue;
                }
                const std::size_t a = bracket[i];
                const std::size_t b = bracket[i + 1];
                ArenaMatch m = play_paired_match(
                    r, a, b, *players[a], *players[b], seeds, config,
                    res.standings, pair_scores_a, pair_scores_b, bt_wins,
                    glicko_log, res.total_episodes_played,
                    res.total_steps_played, all_scores, all_steps,
                    all_action_us);
                std::size_t winner = a;
                if (m.wins_b > m.wins_a ||
                    (m.wins_b == m.wins_a && m.mean_score_b > m.mean_score_a)) {
                    winner = b;
                }
                next_bracket.push_back(winner);
                res.matches.push_back(std::move(m));
            }
            for (std::size_t i = 0; i < n; ++i) {
                res.standings[i].glicko2 =
                    glicko2_update(res.standings[i].glicko2, glicko_log[i]);
                glicko_log[i].clear();
            }
            bracket = std::move(next_bracket);
            ++r;
        }
    }

    res.bradley_terry = fit_bradley_terry(bt_wins, 0.5);
    for (std::size_t i = 0; i < n; ++i) {
        res.standings[i].bt_elo = res.bradley_terry.elo_equivalent[i];
        res.standings[i].score_stats = compute_descriptive_stats(all_scores[i]);
        res.standings[i].step_stats = compute_descriptive_stats(all_steps[i]);
        res.standings[i].action_us_stats =
            compute_descriptive_stats(all_action_us[i]);
    }

    // Build pairwise comparison records and adjust p-values with Holm.
    std::vector<double> raw_ps;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const std::size_t flat = i * n + j;
            if (pair_scores_a[flat].empty()) continue;
            PairwiseComparison pc;
            pc.idx_a = i;
            pc.idx_b = j;
            pc.id_a = specs[i].id;
            pc.id_b = specs[j].id;
            pc.games = static_cast<int>(pair_scores_a[flat].size());
            for (int k = 0; k < pc.games; ++k) {
                const double sa = pair_scores_a[flat][k];
                const double sb = pair_scores_b[flat][k];
                if (sa > sb) ++pc.wins_a;
                else if (sa == sb) ++pc.draws;
                else ++pc.wins_b;
            }
            const std::int64_t eff_wins =
                static_cast<std::int64_t>(pc.wins_a) +
                static_cast<std::int64_t>(pc.draws / 2);
            pc.win_rate_ci = wilson_score_interval(eff_wins, pc.games, 0.95);
            const TestResult perm = paired_permutation_test(
                pair_scores_a[flat], pair_scores_b[flat],
                config.permutation_trials,
                config.stats_seed + static_cast<std::int64_t>(flat));
            pc.score_diff_mean = perm.statistic;
            pc.raw_p_value = perm.p_value;
            pc.effect_size_d = perm.effect_size;
            raw_ps.push_back(pc.raw_p_value);
            res.comparisons.push_back(std::move(pc));
        }
    }
    const std::vector<double> holm_ps = adjust_holm(raw_ps);
    for (std::size_t k = 0; k < res.comparisons.size(); ++k) {
        res.comparisons[k].holm_p_value = holm_ps[k];
    }

    std::sort(res.standings.begin(), res.standings.end(),
              [](const AgentStanding& a, const AgentStanding& b) {
                  if (a.elo != b.elo) return a.elo > b.elo;
                  if (a.points != b.points) return a.points > b.points;
                  if (a.score_stats.mean != b.score_stats.mean) {
                      return a.score_stats.mean > b.score_stats.mean;
                  }
                  return a.index < b.index;
              });
    for (std::size_t i = 0; i < res.standings.size(); ++i) {
        res.standings[i].rank = static_cast<int>(i + 1);
    }

    const auto wall_end = SteadyClock::now();
    res.total_wall_seconds =
        std::chrono::duration<double>(wall_end - wall_start).count();
    return res;
}

std::string arena_result_to_json(const ArenaResult& result) {
    JsonWriter jw(true, 2);
    jw.begin_object()
        .kv_string("format", arena_format_name(result.config.format))
        .kv_int("width", result.config.width)
        .kv_int("height", result.config.height)
        .kv_int("rounds", result.config.rounds)
        .kv_int("games_per_match", result.config.games_per_match)
        .kv_int("total_episodes", result.total_episodes_played)
        .kv_int("total_steps", result.total_steps_played)
        .kv_double("wall_seconds", result.total_wall_seconds, 6);

    jw.key("standings").begin_array();
    for (const auto& s : result.standings) {
        jw.begin_object()
            .kv_int("rank", s.rank)
            .kv_string("id", s.id)
            .kv_string("kind", s.kind)
            .kv_int("wins", s.wins)
            .kv_int("draws", s.draws)
            .kv_int("losses", s.losses)
            .kv_double("points", s.points, 2)
            .kv_double("elo", s.elo, 2)
            .kv_double("bt_elo", s.bt_elo, 2)
            .kv_double("glicko2_rating", s.glicko2.rating, 2)
            .kv_double("glicko2_rd", s.glicko2.rd, 2)
            .kv_double("mean_score", s.score_stats.mean, 3)
            .kv_double("median_score", s.score_stats.median, 3)
            .kv_double("std_score", s.score_stats.std_sample, 3)
            .kv_double("mean_steps", s.step_stats.mean, 2)
            .kv_double("mean_action_us", s.action_us_stats.mean, 3)
            .kv_double("p95_action_us", s.action_us_stats.p95, 3)
            .kv_int("wall_deaths", s.wall_deaths)
            .kv_int("self_deaths", s.self_deaths)
            .kv_int("timeouts", s.timeouts)
            .kv_int("board_wins", s.board_wins)
            .end_object();
    }
    jw.end_array();

    jw.key("comparisons").begin_array();
    for (const auto& c : result.comparisons) {
        jw.begin_object()
            .kv_string("id_a", c.id_a)
            .kv_string("id_b", c.id_b)
            .kv_int("games", c.games)
            .kv_int("wins_a", c.wins_a)
            .kv_int("draws", c.draws)
            .kv_int("wins_b", c.wins_b)
            .kv_double("win_rate_a", c.win_rate_ci.estimate, 4)
            .kv_double("win_ci_low", c.win_rate_ci.low, 4)
            .kv_double("win_ci_high", c.win_rate_ci.high, 4)
            .kv_double("score_diff_mean", c.score_diff_mean, 4)
            .kv_double("raw_p_value", c.raw_p_value, 6)
            .kv_double("holm_p_value", c.holm_p_value, 6)
            .kv_double("effect_size_d", c.effect_size_d, 4)
            .end_object();
    }
    jw.end_array();
    jw.end_object();
    return jw.str();
}

std::string arena_standings_to_csv(const ArenaResult& result) {
    CsvWriter cw;
    cw.header({"rank", "id", "kind", "wins", "draws", "losses", "points",
               "elo", "bt_elo", "glicko2_rating", "glicko2_rd", "mean_score",
               "std_score", "mean_steps", "mean_action_us", "p95_action_us",
               "wall_deaths", "self_deaths", "timeouts", "board_wins"});
    for (const auto& s : result.standings) {
        cw.row({std::to_string(s.rank), s.id, s.kind, std::to_string(s.wins),
                std::to_string(s.draws), std::to_string(s.losses),
                fmt_double(s.points, 1), fmt_double(s.elo, 2),
                fmt_double(s.bt_elo, 2), fmt_double(s.glicko2.rating, 2),
                fmt_double(s.glicko2.rd, 2),
                fmt_double(s.score_stats.mean, 3),
                fmt_double(s.score_stats.std_sample, 3),
                fmt_double(s.step_stats.mean, 2),
                fmt_double(s.action_us_stats.mean, 3),
                fmt_double(s.action_us_stats.p95, 3),
                std::to_string(s.wall_deaths), std::to_string(s.self_deaths),
                std::to_string(s.timeouts), std::to_string(s.board_wins)});
    }
    return cw.str();
}

std::string arena_comparisons_to_csv(const ArenaResult& result) {
    CsvWriter cw;
    cw.header({"id_a", "id_b", "games", "wins_a", "draws", "wins_b",
               "win_rate_a", "win_ci_low", "win_ci_high", "score_diff_mean",
               "raw_p_value", "holm_p_value", "effect_size_d"});
    for (const auto& c : result.comparisons) {
        cw.row({c.id_a, c.id_b, std::to_string(c.games),
                std::to_string(c.wins_a), std::to_string(c.draws),
                std::to_string(c.wins_b),
                fmt_double(c.win_rate_ci.estimate, 4),
                fmt_double(c.win_rate_ci.low, 4),
                fmt_double(c.win_rate_ci.high, 4),
                fmt_double(c.score_diff_mean, 4),
                fmt_double(c.raw_p_value, 6), fmt_double(c.holm_p_value, 6),
                fmt_double(c.effect_size_d, 4)});
    }
    return cw.str();
}

std::string arena_result_to_markdown(const ArenaResult& result) {
    std::ostringstream out;
    out << "| Rank | Agent | W-D-L | Elo | BT Elo | Glicko-2 | Mean Score | p95 Act (us) |\n";
    out << "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |\n";
    for (const auto& s : result.standings) {
        out << "| " << s.rank << " | " << s.id << " | " << s.wins << "-"
            << s.draws << "-" << s.losses << " | " << fmt_double(s.elo, 1)
            << " | " << fmt_double(s.bt_elo, 1) << " | "
            << fmt_double(s.glicko2.rating, 1) << " | "
            << fmt_double(s.score_stats.mean, 2) << " | "
            << fmt_double(s.action_us_stats.p95, 1) << " |\n";
    }
    return out.str();
}

}  // namespace narcade
