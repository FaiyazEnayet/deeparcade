// Edge-case and stress tests for narcade_statistics, narcade_diagnostics,
// and narcade_pathfinding covering boundary conditions and error paths.
#include "narcade/diagnostics.hpp"
#include "narcade/pathfinding.hpp"
#include "narcade/statistics.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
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

template <typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, msg);
}

void test_statistics_edge_cases() {
    expect_throws([] { (void)narcade::normal_inv_cdf(0.0); },
                  "normal_inv_cdf(0) throws");
    expect_throws([] { (void)narcade::normal_inv_cdf(1.0); },
                  "normal_inv_cdf(1) throws");
    expect_throws([] { (void)narcade::quantile_linear({}, 0.5); },
                  "quantile_linear empty throws");
    expect_throws([] { (void)narcade::wilson_score_interval(5, 4); },
                  "wilson successes > trials throws");
    expect_throws([] { (void)narcade::paired_t_test({1.0}, {1.0}); },
                  "paired_t len < 2 throws");
    expect_throws([] { (void)narcade::welch_t_test({1.0}, {2.0, 3.0}); },
                  "welch_t len < 2 throws");
    expect_throws([] { (void)narcade::fit_bradley_terry({}); },
                  "BT empty throws");
    expect_throws([] { (void)narcade::fit_bradley_terry({{0.0, 1.0}}); },
                  "BT non-square throws");

    // Constant vector should yield zero variance/skew/kurtosis.
    const auto cs = narcade::compute_descriptive_stats({7.0, 7.0, 7.0, 7.0});
    check(cs.variance_pop == 0.0 && cs.std_sample == 0.0,
          "constant vector zero variance");
    check(cs.skewness == 0.0 && cs.excess_kurtosis == 0.0,
          "constant vector zero skew/kurtosis");

    // Identical paired samples yield p == 1.0.
    const auto pt =
        narcade::paired_t_test({1.0, 2.0, 3.0}, {1.0, 2.0, 3.0});
    check(pt.p_value == 1.0 && pt.statistic == 0.0,
          "identical paired samples t=0, p=1");

    const auto wilc =
        narcade::wilcoxon_signed_rank_test({1.0, 2.0, 3.0}, {1.0, 2.0, 3.0});
    check(wilc.p_value == 1.0, "identical wilcoxon p=1");
}

void test_pathfinding_edge_cases() {
    std::vector<std::uint8_t> empty_mask(16, 0);
    const auto same =
        narcade::bfs_shortest_path(4, 4, {1, 1}, {1, 1}, empty_mask);
    check(same.found && same.cost == 0 && same.cells.size() == 1,
          "bfs start == goal cost 0");
    const auto same_a =
        narcade::astar_shortest_path(4, 4, {1, 1}, {1, 1}, empty_mask);
    check(same_a.found && same_a.cost == 0, "astar start == goal cost 0");

    expect_throws(
        [] {
            std::vector<std::uint8_t> bad(5, 0);
            (void)narcade::bfs_shortest_path(4, 4, {0, 0}, {3, 3}, bad);
        },
        "bfs mask mismatch throws");
    expect_throws([] { narcade::HamiltonianCycle(1, 4); },
                  "hamiltonian width < 2 throws");
    expect_throws([] { narcade::HamiltonianCycle(3, 3); },
                  "hamiltonian odd x odd throws");
}

void test_diagnostics_edge_cases() {
    narcade::JsonWriter jw(false);
    jw.begin_object().kv_string("ctrl", "\t\r\n\b\f").end_object();
    check(jw.balanced(), "json control escapes balanced");
    check(jw.str().find("\\t\\r\\n\\b\\f") != std::string::npos,
          "json control chars escaped");

    narcade::CsvWriter cw;
    cw.header({"a", "b"});
    cw.row({"plain", "line1\nline2"});
    check(cw.str().find("\"line1\nline2\"") != std::string::npos,
          "csv newline quoted");

    const auto bad_dim = narcade::replay_and_diagnose(0, 8, 1, {0});
    check(!bad_dim.valid, "replay rejects zero width");
}

}  // namespace

int main() {
    test_statistics_edge_cases();
    test_pathfinding_edge_cases();
    test_diagnostics_edge_cases();

    std::cout << "edge_case_stress_test: " << g_checks << " checks, "
              << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
