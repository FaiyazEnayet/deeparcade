// Unit tests for narcade_arena: format parsing, Swiss pairing invariants,
// round-robin / Swiss / elimination execution, determinism, and exporters.
#include "narcade/arena.hpp"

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

void test_format_and_swiss_pairings() {
    check(narcade::parse_arena_format("round-robin") ==
              narcade::ArenaFormat::RoundRobin,
          "parse round-robin");
    check(narcade::parse_arena_format("swiss") == narcade::ArenaFormat::Swiss,
          "parse swiss");
    check(narcade::parse_arena_format("elimination") ==
              narcade::ArenaFormat::SingleElimination,
          "parse elimination");

    const std::vector<double> pts = {3.0, 2.0, 2.0, 1.0};
    std::vector<std::vector<int>> played(4, std::vector<int>(4, 0));
    played[0][1] = played[1][0] = 1;  // avoid repeat between 0 and 1
    const auto pairs = narcade::generate_swiss_pairings(pts, played);
    check(pairs.size() == 2, "swiss produces 2 pairs for 4 players");
    check(!(pairs[0].first == 0 && pairs[0].second == 1),
          "swiss avoids already-played pair");
}

void test_round_robin_and_exporters() {
    std::vector<narcade::AgentSpec> specs = {
        {"random", "random", 0, 0, 999},
        {"greedy", "greedy", 0, 0, 0},
        {"mcts_fast", "grandmaster", 10, 1, 31337},
    };
    narcade::ArenaConfig cfg;
    cfg.format = narcade::ArenaFormat::RoundRobin;
    cfg.width = 8;
    cfg.height = 8;
    cfg.rounds = 1;
    cfg.games_per_match = 3;
    cfg.seed0 = 7000;
    cfg.bootstrap_resamples = 200;
    cfg.permutation_trials = 200;

    const auto res = narcade::run_arena(specs, cfg);
    check(res.matches.size() == 3, "rr 3 players -> 3 matches per round");
    check(res.total_episodes_played == 18, "rr 3 matches * 3 games * 2 = 18");
    check(res.standings.size() == 3, "3 standings rows");
    check(res.comparisons.size() == 3, "3 pairwise comparisons");
    check(res.bradley_terry.converged, "arena BT converged");
    check(res.standings[0].rank == 1 && res.standings[2].rank == 3,
          "standings ranks ordered 1..3");

    double elo_sum = 0.0;
    for (const auto& s : res.standings) elo_sum += s.elo;
    check(std::abs(elo_sum - 3600.0) < 1e-6, "elo sum conserved");

    const std::string json = narcade::arena_result_to_json(res);
    check(json.find("\"format\": \"round-robin\"") != std::string::npos,
          "arena json has format");
    const std::string csv = narcade::arena_standings_to_csv(res);
    check(csv.find("rank,id,kind,wins,draws,losses") == 0,
          "arena standings csv header");
    const std::string pcsv = narcade::arena_comparisons_to_csv(res);
    check(pcsv.find("id_a,id_b,games,wins_a") == 0,
          "arena comparisons csv header");
    const std::string md = narcade::arena_result_to_markdown(res);
    check(md.find("| Rank | Agent |") == 0, "arena markdown header");
}

void test_swiss_and_elimination() {
    std::vector<narcade::AgentSpec> specs = {
        {"r1", "random", 0, 0, 101},
        {"r2", "random", 0, 0, 202},
        {"g1", "greedy", 0, 0, 0},
        {"g2", "greedy", 0, 0, 0},
    };
    narcade::ArenaConfig swiss;
    swiss.format = narcade::ArenaFormat::Swiss;
    swiss.width = 8;
    swiss.height = 8;
    swiss.rounds = 2;
    swiss.games_per_match = 2;
    swiss.permutation_trials = 100;
    const auto sres = narcade::run_arena(specs, swiss);
    check(sres.matches.size() == 4, "swiss 4 players x 2 rounds = 4 matches");

    narcade::ArenaConfig elim;
    elim.format = narcade::ArenaFormat::SingleElimination;
    elim.width = 8;
    elim.height = 8;
    elim.rounds = 1;
    elim.games_per_match = 2;
    elim.permutation_trials = 100;
    const auto eres = narcade::run_arena(specs, elim);
    check(eres.matches.size() == 3, "elim 4 players = 3 matches");
}

}  // namespace

int main() {
    test_format_and_swiss_pairings();
    test_round_robin_and_exporters();
    test_swiss_and_elimination();

    std::cout << "arena_unit_test: " << g_checks << " checks, " << g_failures
              << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
