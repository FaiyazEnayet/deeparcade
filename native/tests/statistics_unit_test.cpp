// Unit tests for narcade_statistics: descriptive stats, normal/Student-t
// functions, binomial CIs, paired/unpaired tests, bootstrap, FDR,
// Bradley-Terry MLE, Glicko-2 updates, and calibration metrics.
#include "narcade/statistics.hpp"

#include <cmath>
#include <iostream>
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

bool approx(double a, double b, double tol = 1e-4) {
    return std::abs(a - b) <= tol;
}

void test_descriptive_and_quantiles() {
    const std::vector<double> xs = {2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0};
    const auto s = narcade::compute_descriptive_stats(xs);
    check(s.n == 8, "descriptive n == 8");
    check(approx(s.mean, 5.0, 1e-9), "mean == 5.0");
    check(approx(s.variance_pop, 4.0, 1e-9), "pop var == 4.0");
    check(approx(s.std_pop, 2.0, 1e-9), "pop std == 2.0");
    check(approx(s.median, 4.5, 1e-9), "median == 4.5");
    check(approx(s.min, 2.0, 1e-9), "min == 2.0");
    check(approx(s.max, 9.0, 1e-9), "max == 9.0");
    check(approx(s.skewness, 0.65625, 1e-4), "skewness == 0.65625");
    check(s.iqr >= 0.0, "iqr non-negative");
    check(s.mad >= 0.0, "mad non-negative");

    const auto empty = narcade::compute_descriptive_stats({});
    check(empty.n == 0, "empty sample n == 0");

    check(approx(narcade::quantile_nearest_rank(xs, 0.5), 4.0, 1e-9),
          "nearest rank median");
    check(approx(narcade::quantile_linear(xs, 0.0), 2.0, 1e-9), "q0 == min");
    check(approx(narcade::quantile_linear(xs, 1.0), 9.0, 1e-9), "q1 == max");
}

void test_normal_and_intervals() {
    check(approx(narcade::normal_cdf(0.0), 0.5, 1e-9), "Phi(0) == 0.5");
    check(approx(narcade::normal_cdf(1.9599639845), 0.975, 1e-6),
          "Phi(1.96) == 0.975");
    check(approx(narcade::normal_inv_cdf(0.5), 0.0, 1e-7), "Phi^-1(0.5) == 0");
    check(approx(narcade::normal_inv_cdf(0.975), 1.959964, 1e-5),
          "Phi^-1(0.975) == 1.96");
    check(approx(narcade::normal_inv_cdf(0.025), -1.959964, 1e-5),
          "Phi^-1(0.025) == -1.96");

    const auto w = narcade::wilson_score_interval(50, 100, 0.95);
    check(approx(w.estimate, 0.5, 1e-9), "wilson estimate == 0.5");
    check(w.low > 0.39 && w.low < 0.41, "wilson low near 0.40");
    check(w.high > 0.59 && w.high < 0.61, "wilson high near 0.60");

    const auto ac = narcade::agresti_coull_interval(0, 20, 0.95);
    check(ac.low >= 0.0 && ac.high <= 1.0 && ac.high > ac.low,
          "agresti-coull valid bounds at 0 successes");

    const auto w_full = narcade::wilson_score_interval(20, 20, 0.95);
    check(w_full.high == 1.0 && w_full.low > 0.8,
          "wilson bounds at 100%");
}

void test_hypothesis_tests() {
    const std::vector<double> a = {10, 12, 11, 13, 14, 15, 11, 12, 13, 14};
    const std::vector<double> b = {5, 6, 4, 7, 6, 8, 5, 6, 7, 6};

    const auto pt = narcade::paired_t_test(a, b);
    check(pt.statistic > 10.0, "paired t strongly positive");
    check(pt.p_value < 1e-5, "paired t p < 1e-5");
    check(pt.effect_size > 2.0, "paired Cohen d large");

    const auto wt = narcade::welch_t_test(a, b);
    check(wt.statistic > 10.0 && wt.p_value < 1e-5, "welch t significant");

    const auto wilc = narcade::wilcoxon_signed_rank_test(a, b);
    check(wilc.p_value < 0.01, "wilcoxon significant");
    check(approx(wilc.effect_size, 1.0, 1e-9), "wilcoxon rank-biserial == 1");

    const auto mwu = narcade::mann_whitney_u_test(a, b);
    check(mwu.p_value < 0.001, "mann-whitney significant");
    check(approx(mwu.effect_size, 1.0, 1e-9), "cliff delta == 1");

    const auto perm = narcade::paired_permutation_test(a, b, 500, 123);
    const auto perm2 = narcade::paired_permutation_test(a, b, 500, 123);
    check(perm.p_value == perm2.p_value, "permutation test deterministic");
    check(perm.p_value < 0.02, "permutation test significant");

    const auto boot = narcade::bootstrap_paired_diff_ci(a, b, 500, 0.95, 7);
    check(boot.low > 4.0 && boot.high < 9.0, "bootstrap diff CI reasonable");
}

void test_multiple_testing() {
    const std::vector<double> ps = {0.01, 0.04, 0.03, 0.20};
    const auto bonf = narcade::adjust_bonferroni(ps);
    check(approx(bonf[0], 0.04, 1e-9), "bonferroni[0]");
    check(approx(bonf[3], 0.80, 1e-9), "bonferroni[3]");

    const auto holm = narcade::adjust_holm(ps);
    check(approx(holm[0], 0.04, 1e-9), "holm[0]");
    check(approx(holm[2], 0.09, 1e-9), "holm[2]");
    check(holm[1] >= holm[2], "holm monotone in rank");

    const auto bh = narcade::adjust_benjamini_hochberg(ps);
    check(approx(bh[0], 0.04, 1e-9), "bh[0]");
    check(bh[1] <= 1.0 && bh[0] <= bh[2], "bh ordered correctly");
}

void test_bradley_terry_and_glicko2() {
    const std::vector<std::vector<double>> wins = {
        {0.0, 2.0, 1.0},
        {8.0, 0.0, 3.0},
        {9.0, 7.0, 0.0},
    };
    const auto bt = narcade::fit_bradley_terry(wins, 0.5, 500, 1e-10);
    check(bt.converged, "bradley-terry converged");
    check(bt.elo_equivalent[2] > bt.elo_equivalent[1] &&
              bt.elo_equivalent[1] > bt.elo_equivalent[0],
          "bradley-terry ordering matches win counts");
    check(approx(bt.log_strengths[0] + bt.log_strengths[1] +
                     bt.log_strengths[2],
                 0.0, 1e-9),
          "bradley-terry strengths centered at 0");

    // Standard Glicko-2 textbook example check.
    const narcade::Glicko2Rating player{1500.0, 200.0, 0.06};
    const std::vector<narcade::Glicko2Match> matches = {
        {1400.0, 30.0, 1.0},
        {1550.0, 100.0, 0.0},
        {1700.0, 300.0, 0.0},
    };
    const auto updated = narcade::glicko2_update(player, matches, 0.5);
    check(approx(updated.rating, 1464.06, 0.5), "glicko2 rating near 1464.06");
    check(approx(updated.rd, 151.52, 0.5), "glicko2 rd near 151.52");
    check(updated.volatility > 0.05 && updated.volatility < 0.07,
          "glicko2 volatility sane");

    const auto idle = narcade::glicko2_update(player, {}, 0.5);
    check(idle.rating == player.rating && idle.rd > player.rd,
          "glicko2 idle period increases RD only");
}

void test_calibration_metrics() {
    const std::vector<double> p = {0.9, 0.8, 0.2, 0.1};
    const std::vector<double> y = {1.0, 1.0, 0.0, 0.0};
    const auto m = narcade::compute_calibration_metrics(p, y, 5);
    check(m.n == 4, "calibration n == 4");
    check(m.brier_score < 0.03, "well-calibrated brier low");
    check(m.log_loss < 0.2, "well-calibrated log loss low");
    check(m.expected_calibration_error < 0.2, "ece low");
}

}  // namespace

int main() {
    test_descriptive_and_quantiles();
    test_normal_and_intervals();
    test_hypothesis_tests();
    test_multiple_testing();
    test_bradley_terry_and_glicko2();
    test_calibration_metrics();

    std::cout << "statistics_unit_test: " << g_checks << " checks, "
              << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
