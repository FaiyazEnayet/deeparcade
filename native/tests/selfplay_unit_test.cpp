// Unit tests for narcade_selfplay: curriculum evaluation, league matchmaking,
// Elo conservation, and Q-table JSON serialization round-trip.
#include "narcade/selfplay.hpp"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "narcade/tabular_trainer.hpp"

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

void test_qtable_json_roundtrip() {
    narcade::QTablePolicy::Table tbl(32, std::vector<double>(3, 0.0));
    for (std::size_t s = 0; s < 32; ++s) {
        for (std::size_t a = 0; a < 3; ++a) {
            tbl[s][a] = static_cast<double>(s) * 0.25 - static_cast<double>(a);
        }
    }
    const std::string json = narcade::qtable_to_json(tbl, 6);
    const auto parsed = narcade::qtable_from_json(json);
    check(parsed.size() == 32 && parsed[0].size() == 3,
          "roundtrip shape 32x3");
    for (std::size_t s = 0; s < 32; ++s) {
        for (std::size_t a = 0; a < 3; ++a) {
            check(std::abs(parsed[s][a] - tbl[s][a]) < 1e-6,
                  "roundtrip entry matches");
        }
    }
}

void test_league_and_curriculum() {
    narcade::TabularTrainConfig cfg;
    cfg.width = 8;
    cfg.height = 8;
    cfg.episodes = 15;
    cfg.seed = 100;
    cfg.eval_every = 15;
    cfg.eval_episodes = 3;
    const auto gen1 = narcade::train_tabular_agent(cfg);

    cfg.algorithm = narcade::TabularAlgorithm::Sarsa;
    cfg.seed = 200;
    const auto gen2 = narcade::train_tabular_agent(cfg);

    cfg.algorithm = narcade::TabularAlgorithm::DoubleQLearning;
    cfg.seed = 300;
    const auto gen3 = narcade::train_tabular_agent(cfg);

    narcade::SelfPlayLeague league(32.0, 1200.0);
    league.add_member("gen1_q", 1, gen1.q_table);
    league.add_member("gen2_sarsa", 2, gen2.q_table);
    league.add_member("gen3_doubleq", 3, gen3.q_table);

    const std::size_t opp = league.matchmake_closest_elo(0);
    check(opp != 0 && opp < 3, "matchmake excludes self");

    league.run_rounds(2, 2, 8, 8, 9000);
    check(league.history().size() == 12, "3 pairs x 2 rounds x 2 games = 12");
    double elo_sum = 0.0;
    for (const auto& m : league.members()) elo_sum += m.elo;
    check(std::abs(elo_sum - 3600.0) < 1e-6, "league Elo sum conserved");

    const auto ranked = league.ranked_indices();
    check(ranked.size() == 3, "ranked size == 3");
    check(league.to_json().find("\"standings\"") != std::string::npos,
          "league json has standings");
    check(league.to_csv().find("rank,id,generation,elo") == 0,
          "league csv header");

    const auto stages = narcade::default_board_curriculum();
    const auto crep = narcade::evaluate_curriculum("gen3", gen3.q_table, stages,
                                                   8000, false);
    check(crep.evaluations.size() == stages.size(),
          "curriculum evaluated all stages");
    check(narcade::curriculum_report_to_json(crep).find("\"evaluations\"") !=
              std::string::npos,
          "curriculum json has evaluations");
    check(narcade::curriculum_report_to_markdown(crep).find(
              "| Stage | Board |") == 0,
          "curriculum markdown header");
}

}  // namespace

int main() {
    test_qtable_json_roundtrip();
    test_league_and_curriculum();

    std::cout << "selfplay_unit_test: " << g_checks << " checks, " << g_failures
              << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
