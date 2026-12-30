#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "narcade/elo_pareto.hpp"

namespace {

int failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++failures;
    }
}

void test_budget_parser() {
    const auto parsed = narcade::parse_pareto_budgets("0.1, 0.5,2.0");
    check(parsed.size() == 3, "parse_pareto_budgets returns 3 items");
    check(std::abs(parsed[0] - 0.1) < 1e-9, "first budget matches 0.1");
    check(std::abs(parsed[1] - 0.5) < 1e-9, "second budget matches 0.5");
    check(std::abs(parsed[2] - 2.0) < 1e-9, "third budget matches 2.0");

    bool threw = false;
    try {
        (void)narcade::parse_pareto_budgets("0.0,1.0");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "parse_pareto_budgets rejects zero budget");
}

void test_budgeted_mcts_enforcement() {
    narcade::SnakeEnv env(8, 8, 42);
    narcade::BudgetedMctsPlayer tiny(/*budget_ms=*/0.05, /*max_sims=*/200,
                                     /*min_sims=*/2, /*chunk_sims=*/2,
                                     /*workers=*/1, /*seed=*/1234,
                                     /*ignore_deadline=*/false);
    const int action = tiny.act(env);
    const auto st = tiny.last_stats();
    check(action >= 0 && action <= 2, "budgeted MCTS returns valid action");
    check(st.simulations_completed >= 2, "at least min_sims completed");
    check(st.simulations_completed <= 200, "never exceeds max_sims cap");
    check(st.elapsed_ms >= 0.0 && std::isfinite(st.elapsed_ms),
          "elapsed_ms finite and non-negative");
    check(tiny.total_decisions() == 1, "tracks total decisions");
    check(tiny.total_simulations() == st.simulations_completed,
          "tracks total simulations");

    // Deterministic cap mode hits exact max_sims with zero deadline hits.
    narcade::SnakeEnv env2(8, 8, 42);
    narcade::BudgetedMctsPlayer capped(/*budget_ms=*/1.0, /*max_sims=*/6,
                                       /*min_sims=*/1, /*chunk_sims=*/2,
                                       /*workers=*/1, /*seed=*/1234,
                                       /*ignore_deadline=*/true);
    const int a2 = capped.act(env2);
    check(a2 >= 0 && a2 <= 2, "capped deterministic MCTS returns valid action");
    check(capped.last_stats().simulations_completed == 6,
          "ignore_deadline runs exact max_sims");
    check(capped.last_stats().deadline_hits == 0,
          "ignore_deadline records zero deadline hits");
}

void test_pareto_frontier_extraction() {
    std::vector<narcade::ParetoArmResult> arms;

    narcade::ParetoArmResult a;
    a.id = "random";
    a.mean_decision_ms = 0.001;
    a.bt_elo = 900.0;
    arms.push_back(a);

    narcade::ParetoArmResult b;
    b.id = "dominated_slow_weak";
    b.mean_decision_ms = 0.5;
    b.bt_elo = 850.0;
    arms.push_back(b);

    narcade::ParetoArmResult c;
    c.id = "greedy";
    c.mean_decision_ms = 0.005;
    c.bt_elo = 1200.0;
    arms.push_back(c);

    narcade::ParetoArmResult d;
    d.id = "dominated_mid";
    d.mean_decision_ms = 0.1;
    d.bt_elo = 1150.0;
    arms.push_back(d);

    narcade::ParetoArmResult e;
    e.id = "mcts";
    e.mean_decision_ms = 1.0;
    e.bt_elo = 1400.0;
    arms.push_back(e);

    const auto frontier = narcade::extract_pareto_frontier(arms);
    check(frontier.size() == 3, "frontier has exactly 3 non-dominated arms");
    if (frontier.size() == 3) {
        check(frontier[0].arm_id == "random", "frontier[0] is random");
        check(frontier[1].arm_id == "greedy", "frontier[1] is greedy");
        check(frontier[2].arm_id == "mcts", "frontier[2] is mcts");
    }

    const auto empty_f = narcade::extract_pareto_frontier({});
    check(empty_f.empty(), "empty input yields empty frontier");
}

void test_bootstrap_bt_ci_determinism() {
    std::vector<narcade::ParetoMatchOutcome> outcomes;
    for (int i = 0; i < 12; ++i) {
        outcomes.push_back({0, 1, 100 + i, 1, 5, 0.0});
        outcomes.push_back({1, 2, 100 + i, 4, 4, 0.5});
        outcomes.push_back({0, 2, 100 + i, 0, 6, 0.0});
    }
    const auto ci1 = narcade::bootstrap_bradley_terry_elo_cis(
        outcomes, 3, 200, 0.95, 777);
    const auto ci2 = narcade::bootstrap_bradley_terry_elo_cis(
        outcomes, 3, 200, 0.95, 777);

    check(ci1.size() == 3, "returns CI per agent");
    for (std::size_t i = 0; i < ci1.size(); ++i) {
        check(ci1[i].low <= ci1[i].estimate && ci1[i].estimate <= ci1[i].high,
              "CI brackets estimate");
        check(std::abs(ci1[i].low - ci2[i].low) < 1e-12,
              "bootstrap CI low is deterministic");
        check(std::abs(ci1[i].high - ci2[i].high) < 1e-12,
              "bootstrap CI high is deterministic");
    }
    check(ci1[0].estimate < ci1[1].estimate, "weaker agent has lower BT Elo");
}

void test_study_determinism_and_reports() {
    narcade::ParetoConfig cfg;
    cfg.width = 8;
    cfg.height = 8;
    cfg.episodes_per_pair = 4;
    cfg.seed0 = 500;
    cfg.budgets_ms = {0.2, 1.0};
    cfg.mcts_max_sims = 4;
    cfg.mcts_chunk_sims = 2;
    cfg.bootstrap_resamples = 80;
    cfg.stats_seed = 4242;
    cfg.deterministic_only = true;

    std::vector<narcade::ParetoArmSpec> specs = {
        {"random", "random", 0.0, 0, 0, 1, 999},
        {"greedy", "greedy", 0.0, 0, 0, 1, 0},
        {"mcts_fixed_4", "mcts_fixed", 0.0, 4, 0, 1, 31337},
    };

    const auto r1 = narcade::run_elo_pareto_study(cfg, specs);
    const auto r2 = narcade::run_elo_pareto_study(cfg, specs);

    check(r1.arms.size() == 3, "study has 3 arms");
    check(r1.total_episodes == 12, "3 arms x 4 episodes = 12");
    check(r1.total_paired_matches == 12, "3 pairs x 4 episodes = 12 matches");
    check(!r1.frontier.empty(), "frontier is non-empty");
    check(r1.budget_selections.size() == 2, "2 latency budget selections");

    for (std::size_t i = 0; i < r1.arms.size(); ++i) {
        check(std::abs(r1.arms[i].bt_elo - r2.arms[i].bt_elo) < 1e-12,
              "deterministic BT Elo matches across runs");
        check(std::abs(r1.arms[i].bt_elo_ci_low - r2.arms[i].bt_elo_ci_low) < 1e-12,
              "deterministic CI low matches across runs");
        check(std::abs(r1.arms[i].mean_score - r2.arms[i].mean_score) < 1e-12,
              "deterministic mean score matches across runs");
    }

    const std::string json = narcade::pareto_study_to_json(r1);
    check(json.find("\"schema\": \"elo-ms-pareto-v1\"") != std::string::npos,
          "JSON contains schema tag");
    check(json.find("\"pareto_frontier\"") != std::string::npos,
          "JSON contains pareto_frontier");
    check(json.find("\"bt_elo_ci_low\"") != std::string::npos,
          "JSON contains bootstrap CI fields");

    const std::string md = narcade::pareto_study_to_markdown(r1);
    check(md.find("# Compute-Budget Elo/ms Pareto Study") != std::string::npos,
          "Markdown contains study header");
    check(md.find("## Pareto Frontier") != std::string::npos,
          "Markdown contains frontier section");
    check(md.find("\xe2\x80\x94") == std::string::npos,
          "Markdown contains zero em dashes");
}

}  // namespace

int main() {
    test_budget_parser();
    test_budgeted_mcts_enforcement();
    test_pareto_frontier_extraction();
    test_bootstrap_bt_ci_determinism();
    test_study_determinism_and_reports();

    if (failures > 0) {
        std::cerr << failures << " test failure(s)\n";
        return 1;
    }
    std::cout << "elo_pareto_unit_test: all checks passed\n";
    return 0;
}
