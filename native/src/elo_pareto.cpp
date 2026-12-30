#include "narcade/elo_pareto.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "narcade/diagnostics.hpp"
#include "narcade/tournament.hpp"

namespace narcade {

namespace {

using SteadyClock = std::chrono::steady_clock;

std::string detect_os_name() {
#if defined(__linux__)
    return "Linux";
#elif defined(__APPLE__)
    return "macOS";
#elif defined(_WIN32)
    return "Windows";
#else
    return "Unknown";
#endif
}

std::string detect_arch_name() {
#if defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#else
    return "unknown";
#endif
}

std::string detect_compiler_id() {
#if defined(__clang__)
    std::ostringstream oss;
    oss << "Clang " << __clang_major__ << "." << __clang_minor__ << "."
        << __clang_patchlevel__;
    return oss.str();
#elif defined(__GNUC__)
    std::ostringstream oss;
    oss << "GCC " << __GNUC__ << "." << __GNUC_MINOR__ << "."
        << __GNUC_PATCHLEVEL__;
    return oss.str();
#else
    return "Unknown";
#endif
}

std::string detect_build_type() {
#ifdef NDEBUG
    return "Release";
#else
    return "Debug";
#endif
}

std::string fmt_fixed(double v, int prec = 2) {
    if (!std::isfinite(v)) return "0";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

std::vector<std::int64_t> make_episode_seeds(std::int64_t seed0, int count) {
    std::vector<std::int64_t> seeds;
    seeds.reserve(static_cast<std::size_t>(std::max(0, count)));
    for (int i = 0; i < count; ++i) {
        seeds.push_back(seed0 + static_cast<std::int64_t>(i));
    }
    return seeds;
}

std::unique_ptr<Player> build_pareto_player(
    const ParetoArmSpec& spec, const ParetoConfig& cfg,
    const QTablePolicy::Table* qtable, const DqnWeights* dqn_weights) {
    const std::int64_t seed = spec.rng_seed != 0 ? spec.rng_seed : 31337;
    if (spec.kind == "mcts_budget") {
        return std::make_unique<BudgetedMctsPlayer>(
            spec.budget_ms,
            spec.max_sims > 0 ? spec.max_sims : cfg.mcts_max_sims,
            cfg.mcts_min_sims, cfg.mcts_chunk_sims,
            spec.workers > 0 ? spec.workers : cfg.mcts_workers, seed,
            cfg.deterministic_only);
    }
    if (spec.kind == "mcts_fixed") {
        const int sims = spec.fixed_sims > 0 ? spec.fixed_sims : 10;
        const int workers = spec.workers > 0 ? spec.workers : cfg.mcts_workers;
        return std::make_unique<MctsPlayer>(sims, seed, workers);
    }
    ArenaConfig acfg;
    acfg.width = cfg.width;
    acfg.height = cfg.height;
    acfg.mcts_workers = cfg.mcts_workers;
    AgentSpec aspec;
    aspec.id = spec.id;
    aspec.kind = spec.kind;
    aspec.mcts_sims = spec.fixed_sims;
    aspec.mcts_workers = spec.workers;
    aspec.rng_seed = spec.rng_seed;
    return build_arena_player(aspec, acfg, qtable, dqn_weights);
}

TradeoffRow run_arm_episode(Player& player, std::int64_t index,
                            std::int64_t seed, int width, int height,
                            bool double_reset, const std::string& kind,
                            int fixed_sims,
                            BudgetedMctsPlayer* budgeted_ptr) {
    SnakeEnv env(width, height, seed);
    if (double_reset) env.reset();

    TradeoffRow row;
    row.index = index;
    row.env_key = static_cast<std::uint64_t>(seed);
    row.policy_key = static_cast<std::uint64_t>(seed);
    row.decision_seconds.reserve(64);

    while (!env.done()) {
        const auto t0 = SteadyClock::now();
        const int action = player.act(env);
        const auto t1 = SteadyClock::now();
        const double sec = std::max(
            0.0, std::chrono::duration<double>(t1 - t0).count());
        row.decision_seconds.push_back(sec);
        ++row.decisions;

        if (budgeted_ptr != nullptr) {
            const BudgetedDecisionStats ds = budgeted_ptr->last_stats();
            row.simulations_completed += ds.simulations_completed;
            row.deadline_hits += ds.deadline_hits;
        } else if (kind == "mcts_fixed") {
            row.simulations_completed += fixed_sims;
        }

        env.step(action);
    }
    row.score = env.score();
    row.steps = env.steps();
    return row;
}

double compute_elo_per_ms(double bt_elo, double baseline_elo,
                            double mean_decision_ms) {
    const double delta = bt_elo - baseline_elo;
    const double denom = std::max(mean_decision_ms, 1e-4);
    return delta / denom;
}

}  // namespace

BudgetedMctsPlayer::BudgetedMctsPlayer(double budget_ms, int max_sims,
                                       int min_sims, int chunk_sims,
                                       int workers, std::int64_t seed,
                                       bool ignore_deadline)
    : budget_ms_(budget_ms),
      max_sims_(max_sims),
      min_sims_(min_sims),
      chunk_sims_(chunk_sims),
      workers_(workers),
      ignore_deadline_(ignore_deadline),
      rng_(seed) {
    if (!std::isfinite(budget_ms_) || budget_ms_ <= 0.0) {
        throw std::invalid_argument("budget_ms must be positive and finite");
    }
    if (max_sims_ < 1) {
        throw std::invalid_argument("max_sims must be >= 1");
    }
    if (min_sims_ < 1 || min_sims_ > max_sims_) {
        throw std::invalid_argument("min_sims must be in [1, max_sims]");
    }
    if (chunk_sims_ < 1) {
        throw std::invalid_argument("chunk_sims must be >= 1");
    }
    if (workers_ < 1 || workers_ > 32) {
        throw std::invalid_argument("workers must be in [1, 32]");
    }
}

int BudgetedMctsPlayer::act(SnakeEnv& env) {
    const auto food_opt = env.food();
    if (!food_opt.has_value() || food_opt->r < 0 || food_opt->c < 0) {
        last_stats_ = {};
        return kStraight;
    }

    MctsState state;
    state.width = env.width();
    state.height = env.height();
    state.body.assign(env.body().begin(), env.body().end());
    state.food = *food_opt;
    state.heading = env.heading();
    state.steps = env.steps();
    state.max_steps = env.max_steps();

    const MctsWalls walls;
    const auto t0 = SteadyClock::now();
    const double deadline_sec = budget_ms_ / 1000.0;

    std::array<long long, 3> visits = {0, 0, 0};
    std::array<double, 3> value_sum = {0.0, 0.0, 0.0};
    std::array<bool, 3> seen = {false, false, false};

    int sims_done = 0;
    bool hit_deadline = false;
    int last_action = kStraight;

    while (sims_done < max_sims_) {
        const int remaining = max_sims_ - sims_done;
        const int batch = std::min(chunk_sims_, remaining);
        const std::int64_t sub_seed =
            static_cast<std::int64_t>(rng_.getrandbits(31));
        MCTSPlayer sub_mcts(batch, /*rollout_steps=*/100, /*c=*/1.0, sub_seed,
                            workers_);
        const MctsSearchResult res = sub_mcts.search_with_stats(state, walls);
        last_action = res.action;
        sims_done += static_cast<int>(res.simulations_completed);

        for (const MctsRootChild& ch : res.root_children) {
            if (ch.action >= 0 && ch.action < 3) {
                visits[ch.action] += ch.visits;
                value_sum[ch.action] += ch.value * static_cast<double>(ch.visits);
                seen[ch.action] = true;
            }
        }

        if (!ignore_deadline_ && sims_done >= min_sims_) {
            const double elapsed_sec =
                std::chrono::duration<double>(SteadyClock::now() - t0).count();
            if (elapsed_sec >= deadline_sec) {
                hit_deadline = true;
                break;
            }
        }
    }

    const double total_ms =
        std::chrono::duration<double, std::milli>(SteadyClock::now() - t0)
            .count();

    int best_action = last_action;
    double best_score = -1e100;
    bool any_seen = false;
    for (int a = 0; a < 3; ++a) {
        if (!seen[a] || visits[a] <= 0) continue;
        const double mean_val = value_sum[a] / static_cast<double>(visits[a]);
        if (!any_seen || mean_val > best_score) {
            best_score = mean_val;
            best_action = a;
            any_seen = true;
        }
    }

    last_stats_.simulations_completed = sims_done;
    last_stats_.deadline_hits = hit_deadline ? 1 : 0;
    last_stats_.elapsed_ms = total_ms;
    total_simulations_ += sims_done;
    total_deadline_hits_ += last_stats_.deadline_hits;
    ++total_decisions_;
    return best_action;
}

std::vector<double> parse_pareto_budgets(const std::string& csv) {
    std::vector<double> budgets;
    std::stringstream ss(csv);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) continue;
        const double val = std::stod(token);
        if (!std::isfinite(val) || val <= 0.0) {
            throw std::invalid_argument("budget must be positive and finite: " +
                                        token);
        }
        budgets.push_back(val);
    }
    if (budgets.empty()) {
        throw std::invalid_argument("budgets list cannot be empty");
    }
    return budgets;
}

std::vector<ParetoArmSpec> build_default_pareto_arms(
    const ParetoConfig& cfg, bool has_qtable, bool has_dqn) {
    std::vector<ParetoArmSpec> arms;
    arms.push_back({"random", "random", 0.0, 0, 0, 1, 999});
    arms.push_back({"greedy", "greedy", 0.0, 0, 0, 1, 0});
    if (has_qtable) {
        arms.push_back({"rookie_qtable", "rookie", 0.0, 0, 0, 1, 0});
    }
    if (has_dqn) {
        arms.push_back({"pro_dqn", "pro", 0.0, 0, 0, 1, 0});
    }
    for (std::size_t i = 0; i < cfg.budgets_ms.size(); ++i) {
        const double b = cfg.budgets_ms[i];
        std::ostringstream id;
        id << "mcts_" << std::fixed << std::setprecision(2) << b << "ms";
        std::string s = id.str();
        const std::int64_t seed = 31337 + static_cast<std::int64_t>(i * 101);
        arms.push_back({s, "mcts_budget", b, 0, cfg.mcts_max_sims,
                        cfg.mcts_workers, seed});
    }
    return arms;
}

std::vector<ParetoFrontierEntry> extract_pareto_frontier(
    const std::vector<ParetoArmResult>& arms) {
    std::vector<const ParetoArmResult*> sorted;
    sorted.reserve(arms.size());
    for (const auto& a : arms) {
        sorted.push_back(&a);
    }
    std::sort(sorted.begin(), sorted.end(),
              [](const ParetoArmResult* a, const ParetoArmResult* b) {
                  if (a->mean_decision_ms != b->mean_decision_ms) {
                      return a->mean_decision_ms < b->mean_decision_ms;
                  }
                  if (a->bt_elo != b->bt_elo) {
                      return a->bt_elo > b->bt_elo;
                  }
                  return a->id < b->id;
              });

    std::vector<ParetoFrontierEntry> frontier;
    double best_elo = -1e100;
    for (const ParetoArmResult* arm : sorted) {
        if (arm->bt_elo > best_elo + 1e-12) {
            best_elo = arm->bt_elo;
            ParetoFrontierEntry e;
            e.arm_id = arm->id;
            e.bt_elo = arm->bt_elo;
            e.bt_elo_ci_low = arm->bt_elo_ci_low;
            e.bt_elo_ci_high = arm->bt_elo_ci_high;
            e.mean_decision_ms = arm->mean_decision_ms;
            e.p95_decision_ms = arm->p95_decision_ms;
            e.elo_per_ms = arm->elo_per_ms;
            frontier.push_back(std::move(e));
        }
    }
    return frontier;
}

std::vector<ConfidenceInterval> bootstrap_bradley_terry_elo_cis(
    const std::vector<ParetoMatchOutcome>& outcomes, std::size_t n_agents,
    int resamples, double confidence, std::int64_t seed,
    double prior_pseudo_games) {
    std::vector<ConfidenceInterval> cis(n_agents);
    if (n_agents == 0) return cis;

    std::vector<std::vector<double>> base_wins(
        n_agents, std::vector<double>(n_agents, 0.0));
    for (const auto& m : outcomes) {
        base_wins[m.idx_a][m.idx_b] += m.result_a;
        base_wins[m.idx_b][m.idx_a] += (1.0 - m.result_a);
    }
    const BradleyTerryResult base_bt =
        fit_bradley_terry(base_wins, prior_pseudo_games);

    if (outcomes.empty() || resamples <= 0) {
        for (std::size_t i = 0; i < n_agents; ++i) {
            cis[i].estimate = base_bt.elo_equivalent[i];
            cis[i].low = base_bt.elo_equivalent[i];
            cis[i].high = base_bt.elo_equivalent[i];
            cis[i].confidence = confidence;
        }
        return cis;
    }

    std::vector<std::vector<double>> samples(n_agents);
    for (std::size_t i = 0; i < n_agents; ++i) {
        samples[i].reserve(static_cast<std::size_t>(resamples));
    }

    PythonRandom rng(seed);
    const std::size_t m_count = outcomes.size();
    std::vector<std::vector<double>> boot_wins(
        n_agents, std::vector<double>(n_agents, 0.0));

    for (int r = 0; r < resamples; ++r) {
        for (auto& row : boot_wins) {
            std::fill(row.begin(), row.end(), 0.0);
        }
        for (std::size_t k = 0; k < m_count; ++k) {
            const std::size_t pick =
                static_cast<std::size_t>(rng.randrange(static_cast<long long>(m_count)));
            const auto& m = outcomes[pick];
            boot_wins[m.idx_a][m.idx_b] += m.result_a;
            boot_wins[m.idx_b][m.idx_a] += (1.0 - m.result_a);
        }
        const BradleyTerryResult bt =
            fit_bradley_terry(boot_wins, prior_pseudo_games, 250, 1e-8);
        for (std::size_t i = 0; i < n_agents; ++i) {
            samples[i].push_back(bt.elo_equivalent[i]);
        }
    }

    const double alpha = (1.0 - confidence) * 0.5;
    for (std::size_t i = 0; i < n_agents; ++i) {
        std::sort(samples[i].begin(), samples[i].end());
        cis[i].estimate = base_bt.elo_equivalent[i];
        cis[i].low = std::min(cis[i].estimate,
                              quantile_linear(samples[i], alpha));
        cis[i].high = std::max(cis[i].estimate,
                               quantile_linear(samples[i], 1.0 - alpha));
        cis[i].confidence = confidence;
    }
    return cis;
}

ParetoStudyResult run_elo_pareto_study(
    const ParetoConfig& cfg, const std::vector<ParetoArmSpec>& specs,
    const QTablePolicy::Table* qtable, const DqnWeights* dqn_weights) {
    if (specs.size() < 2) {
        throw std::invalid_argument("pareto study requires at least 2 arms");
    }
    if (cfg.episodes_per_pair < 1) {
        throw std::invalid_argument("episodes_per_pair must be >= 1");
    }

    const auto wall_t0 = SteadyClock::now();
    const std::size_t n = specs.size();

    ParetoStudyResult result;
    result.config = cfg;
    result.hardware_os = detect_os_name();
    result.hardware_arch = detect_arch_name();
    result.hardware_threads = std::thread::hardware_concurrency();
    result.compiler_id = detect_compiler_id();
    result.build_type = detect_build_type();
    result.arms.resize(n);

    std::vector<std::unique_ptr<Player>> players;
    std::vector<BudgetedMctsPlayer*> budgeted_ptrs(n, nullptr);
    players.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        auto p = build_pareto_player(specs[i], cfg, qtable, dqn_weights);
        if (specs[i].kind == "mcts_budget") {
            budgeted_ptrs[i] = dynamic_cast<BudgetedMctsPlayer*>(p.get());
        }
        players.push_back(std::move(p));
        result.arms[i].id = specs[i].id;
        result.arms[i].kind = specs[i].kind;
        result.arms[i].budget_ms = specs[i].budget_ms;
        result.arms[i].fixed_sims = specs[i].fixed_sims;
        result.arms[i].seq_elo = cfg.initial_elo;
    }

    const std::vector<std::int64_t> seeds =
        make_episode_seeds(cfg.seed0, cfg.episodes_per_pair);

    // Run each arm once on the shared paired seed list for clean timing
    // and tradeoff summaries, then pair outcomes across all (a, b).
    std::vector<std::vector<TradeoffRow>> arm_rows(n);
    for (std::size_t i = 0; i < n; ++i) {
        arm_rows[i].reserve(seeds.size());
    }

    for (std::size_t s_idx = 0; s_idx < seeds.size(); ++s_idx) {
        const std::int64_t seed = seeds[s_idx];
        for (std::size_t i = 0; i < n; ++i) {
            TradeoffRow row = run_arm_episode(
                *players[i], static_cast<std::int64_t>(s_idx), seed,
                cfg.width, cfg.height, cfg.double_reset, specs[i].kind,
                specs[i].fixed_sims, budgeted_ptrs[i]);
            result.total_episodes += 1;
            result.total_decisions += row.decisions;
            arm_rows[i].push_back(std::move(row));
        }
    }

    std::vector<std::vector<double>> bt_wins(
        n, std::vector<double>(n, 0.0));
    for (std::size_t s_idx = 0; s_idx < seeds.size(); ++s_idx) {
        for (std::size_t a = 0; a < n; ++a) {
            for (std::size_t b = a + 1; b < n; ++b) {
                const int sa_score = static_cast<int>(arm_rows[a][s_idx].score);
                const int sb_score = static_cast<int>(arm_rows[b][s_idx].score);
                const double ra = match_result(sa_score, sb_score);
                const double rb = 1.0 - ra;

                bt_wins[a][b] += ra;
                bt_wins[b][a] += rb;

                if (ra == 1.0) {
                    ++result.arms[a].wins;
                    ++result.arms[b].losses;
                } else if (ra == 0.5) {
                    ++result.arms[a].draws;
                    ++result.arms[b].draws;
                } else {
                    ++result.arms[b].wins;
                    ++result.arms[a].losses;
                }

                const double exp_a =
                    elo_expected(result.arms[a].seq_elo, result.arms[b].seq_elo);
                result.arms[a].seq_elo += cfg.elo_k * (ra - exp_a);
                result.arms[b].seq_elo += cfg.elo_k * (rb - (1.0 - exp_a));

                ParetoMatchOutcome out;
                out.idx_a = a;
                out.idx_b = b;
                out.seed = seeds[s_idx];
                out.score_a = sa_score;
                out.score_b = sb_score;
                out.result_a = ra;
                result.outcomes.push_back(out);
                ++result.total_paired_matches;
            }
        }
    }

    result.bradley_terry =
        fit_bradley_terry(bt_wins, cfg.bt_prior_pseudo_games);
    const std::vector<ConfidenceInterval> bt_cis =
        bootstrap_bradley_terry_elo_cis(
            result.outcomes, n, cfg.bootstrap_resamples,
            cfg.bootstrap_confidence, cfg.stats_seed,
            cfg.bt_prior_pseudo_games);

    std::map<std::string, ArmSummary> summaries;
    double baseline_elo = cfg.initial_elo;
    for (std::size_t i = 0; i < n; ++i) {
        if (specs[i].kind == "random") {
            baseline_elo = result.bradley_terry.elo_equivalent[i];
            break;
        }
    }
    if (n > 0 && specs[0].kind != "random") {
        baseline_elo = *std::min_element(
            result.bradley_terry.elo_equivalent.begin(),
            result.bradley_terry.elo_equivalent.end());
    }

    for (std::size_t i = 0; i < n; ++i) {
        const ArmSummary sum = summarize_arm_rows(arm_rows[i]);
        auto& arm = result.arms[i];
        arm.tradeoff_summary = sum;
        arm.episodes = static_cast<int>(sum.episodes);
        arm.bt_elo = result.bradley_terry.elo_equivalent[i];
        arm.bt_elo_ci_low = bt_cis[i].low;
        arm.bt_elo_ci_high = bt_cis[i].high;
        arm.mean_score = sum.mean_score;
        arm.mean_steps = sum.mean_steps;
        arm.decisions = sum.decisions;
        arm.mean_decision_ms = sum.mean_seconds * 1000.0;
        arm.p50_decision_ms = sum.p50_seconds * 1000.0;
        arm.p95_decision_ms = sum.p95_seconds * 1000.0;
        arm.simulations_per_decision = sum.simulations_per_decision;
        arm.deadline_hit_rate = sum.deadline_hit_rate;
        arm.elo_per_ms = compute_elo_per_ms(arm.bt_elo, baseline_elo,
                                              arm.mean_decision_ms);
        summaries[arm.id] = sum;
    }

    result.frontier = extract_pareto_frontier(result.arms);
    for (auto& arm : result.arms) {
        arm.on_pareto_frontier = std::any_of(
            result.frontier.begin(), result.frontier.end(),
            [&](const ParetoFrontierEntry& e) { return e.arm_id == arm.id; });
    }

    for (double b_ms : cfg.budgets_ms) {
        result.budget_selections.push_back(
            select_under_latency_budget(summaries, b_ms / 1000.0));
    }

    result.total_wall_seconds =
        std::chrono::duration<double>(SteadyClock::now() - wall_t0).count();
    return result;
}

std::string pareto_study_to_json(const ParetoStudyResult& result) {
    JsonWriter jw(true, 2);
    jw.begin_object();
    jw.kv_string("schema", "elo-ms-pareto-v1");

    jw.key("hardware").begin_object();
    jw.kv_string("os", result.hardware_os);
    jw.kv_string("arch", result.hardware_arch);
    jw.kv_uint("logical_threads", result.hardware_threads);
    jw.kv_string("compiler", result.compiler_id);
    jw.kv_string("build_type", result.build_type);
    jw.end_object();

    jw.key("config").begin_object();
    jw.kv_int("width", result.config.width);
    jw.kv_int("height", result.config.height);
    jw.kv_int("episodes_per_arm", result.config.episodes_per_pair);
    jw.kv_int("seed0", result.config.seed0);
    jw.key("budgets_ms").begin_array();
    for (double b : result.config.budgets_ms) jw.double_value(b, 4);
    jw.end_array();
    jw.kv_int("mcts_max_sims", result.config.mcts_max_sims);
    jw.kv_int("mcts_chunk_sims", result.config.mcts_chunk_sims);
    jw.kv_int("mcts_workers", result.config.mcts_workers);
    jw.kv_int("bootstrap_resamples", result.config.bootstrap_resamples);
    jw.kv_double("bootstrap_confidence", result.config.bootstrap_confidence, 4);
    jw.kv_int("stats_seed", result.config.stats_seed);
    jw.kv_bool("deterministic_only", result.config.deterministic_only);
    jw.end_object();

    jw.key("totals").begin_object();
    jw.kv_int("episodes", result.total_episodes);
    jw.kv_int("paired_matches", result.total_paired_matches);
    jw.kv_int("decisions", result.total_decisions);
    jw.kv_double("wall_seconds", result.total_wall_seconds, 6);
    jw.end_object();

    jw.key("arms").begin_array();
    for (const auto& a : result.arms) {
        jw.begin_object();
        jw.kv_string("id", a.id);
        jw.kv_string("kind", a.kind);
        jw.kv_double("budget_ms", a.budget_ms, 4);
        jw.kv_int("fixed_sims", a.fixed_sims);
        jw.kv_int("episodes", a.episodes);
        jw.kv_int("wins", a.wins);
        jw.kv_int("draws", a.draws);
        jw.kv_int("losses", a.losses);
        jw.kv_double("seq_elo", a.seq_elo, 4);
        jw.kv_double("bt_elo", a.bt_elo, 4);
        jw.kv_double("bt_elo_ci_low", a.bt_elo_ci_low, 4);
        jw.kv_double("bt_elo_ci_high", a.bt_elo_ci_high, 4);
        jw.kv_double("elo_per_ms", a.elo_per_ms, 4);
        jw.kv_double("mean_score", a.mean_score, 4);
        jw.kv_double("mean_steps", a.mean_steps, 4);
        jw.kv_int("decisions", a.decisions);
        jw.kv_double("mean_decision_ms", a.mean_decision_ms, 6);
        jw.kv_double("p50_decision_ms", a.p50_decision_ms, 6);
        jw.kv_double("p95_decision_ms", a.p95_decision_ms, 6);
        jw.kv_double("simulations_per_decision", a.simulations_per_decision, 4);
        jw.kv_double("deadline_hit_rate", a.deadline_hit_rate, 4);
        jw.kv_bool("on_pareto_frontier", a.on_pareto_frontier);
        jw.end_object();
    }
    jw.end_array();

    jw.key("pareto_frontier").begin_array();
    for (const auto& f : result.frontier) {
        jw.begin_object();
        jw.kv_string("arm_id", f.arm_id);
        jw.kv_double("bt_elo", f.bt_elo, 4);
        jw.kv_double("bt_elo_ci_low", f.bt_elo_ci_low, 4);
        jw.kv_double("bt_elo_ci_high", f.bt_elo_ci_high, 4);
        jw.kv_double("mean_decision_ms", f.mean_decision_ms, 6);
        jw.kv_double("p95_decision_ms", f.p95_decision_ms, 6);
        jw.kv_double("elo_per_ms", f.elo_per_ms, 4);
        jw.end_object();
    }
    jw.end_array();

    jw.key("budget_selections").begin_array();
    for (const auto& sel : result.budget_selections) {
        jw.begin_object();
        jw.kv_double("p95_budget_ms", sel.p95_budget_seconds * 1000.0, 4);
        jw.key("eligible").begin_array();
        for (const auto& name : sel.eligible) jw.string_value(name);
        jw.end_array();
        if (sel.selected.has_value()) {
            jw.kv_string("selected", *sel.selected);
        } else {
            jw.kv_null("selected");
        }
        jw.end_object();
    }
    jw.end_array();

    jw.end_object();
    return jw.str() + "\n";
}

std::string pareto_study_to_markdown(const ParetoStudyResult& result) {
    std::ostringstream out;
    out << "# Compute-Budget Elo/ms Pareto Study\n\n";
    out << "- Hardware: " << result.hardware_os << " " << result.hardware_arch
        << ", " << result.hardware_threads << " logical threads, "
        << result.compiler_id << " (" << result.build_type << ")\n";
    out << "- Board: " << result.config.width << "x" << result.config.height
        << ", paired episodes per arm: " << result.config.episodes_per_pair
        << " (seed0=" << result.config.seed0 << ")\n";
    out << "- Totals: " << result.total_episodes << " episodes, "
        << result.total_paired_matches << " paired matches, "
        << result.total_decisions << " decisions, "
        << fmt_fixed(result.total_wall_seconds, 2) << " s wall time\n";
    out << "- Uncertainty: Bradley-Terry MLE with "
        << result.config.bootstrap_resamples << " percentile bootstrap "
        << "resamples (confidence="
        << fmt_fixed(result.config.bootstrap_confidence * 100.0, 1)
        << "%, stats_seed=" << result.config.stats_seed << ")\n\n";

    out << "## Agent Results\n\n";
    out << "| Arm | Kind | BT Elo (95% CI) | Mean Score | Mean ms | p95 ms "
        << "| Sims/dec | Deadline % | Elo/ms | Pareto |\n";
    out << "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |\n";
    for (const auto& a : result.arms) {
        out << "| " << a.id << " | " << a.kind << " | "
            << fmt_fixed(a.bt_elo, 1) << " [" << fmt_fixed(a.bt_elo_ci_low, 1)
            << ", " << fmt_fixed(a.bt_elo_ci_high, 1) << "] | "
            << fmt_fixed(a.mean_score, 2) << " | "
            << fmt_fixed(a.mean_decision_ms, 4) << " | "
            << fmt_fixed(a.p95_decision_ms, 4) << " | "
            << fmt_fixed(a.simulations_per_decision, 1) << " | "
            << fmt_fixed(a.deadline_hit_rate * 100.0, 1) << " | "
            << fmt_fixed(a.elo_per_ms, 1) << " | "
            << (a.on_pareto_frontier ? "yes" : "no") << " |\n";
    }

    out << "\n## Pareto Frontier (Max BT Elo, Min Mean Decision ms)\n\n";
    out << "| Arm | BT Elo (95% CI) | Mean ms | p95 ms | Elo/ms |\n";
    out << "| --- | ---: | ---: | ---: | ---: |\n";
    for (const auto& f : result.frontier) {
        out << "| " << f.arm_id << " | " << fmt_fixed(f.bt_elo, 1) << " ["
            << fmt_fixed(f.bt_elo_ci_low, 1) << ", "
            << fmt_fixed(f.bt_elo_ci_high, 1) << "] | "
            << fmt_fixed(f.mean_decision_ms, 4) << " | "
            << fmt_fixed(f.p95_decision_ms, 4) << " | "
            << fmt_fixed(f.elo_per_ms, 1) << " |\n";
    }

    out << "\n## Latency-Budget Selections (p95 Budget First, Score Second)\n\n";
    out << "| p95 Budget (ms) | Selected | Eligible Arms |\n";
    out << "| ---: | --- | --- |\n";
    for (const auto& sel : result.budget_selections) {
        out << "| " << fmt_fixed(sel.p95_budget_seconds * 1000.0, 2) << " | "
            << (sel.selected.has_value() ? *sel.selected : "none") << " | ";
        for (std::size_t i = 0; i < sel.eligible.size(); ++i) {
            if (i > 0) out << ", ";
            out << sel.eligible[i];
        }
        out << " |\n";
    }

    return out.str();
}

}  // namespace narcade
