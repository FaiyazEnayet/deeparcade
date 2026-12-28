// Statistics: dependency-free statistical inference, confidence intervals,
// nonparametric tests, bootstrap resampling, multiple-testing correction,
// Bradley-Terry MLE, and Glicko-2 ratings for agent evaluation.
#ifndef NARCADE_STATISTICS_HPP
#define NARCADE_STATISTICS_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace narcade {

// Descriptive summary of a numeric sample.
struct DescriptiveStats {
    std::size_t n = 0;
    double mean = 0.0;
    double variance_sample = 0.0;
    double variance_pop = 0.0;
    double std_sample = 0.0;
    double std_pop = 0.0;
    double stderr_mean = 0.0;
    double skewness = 0.0;
    double excess_kurtosis = 0.0;
    double min = 0.0;
    double q25 = 0.0;
    double median = 0.0;
    double q75 = 0.0;
    double p90 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double max = 0.0;
    double iqr = 0.0;
    double mad = 0.0;
    double trimmed_mean_10 = 0.0;
};

// Compute linear-interpolated (R-7) quantile for p in [0, 1].
// Throws std::invalid_argument on empty data or p outside [0, 1].
double quantile_linear(const std::vector<double>& sorted_values, double p);

// Compute nearest-rank quantile for p in [0, 1].
double quantile_nearest_rank(const std::vector<double>& sorted_values,
                             double p);

// Compute full descriptive statistics for a sample vector.
DescriptiveStats compute_descriptive_stats(const std::vector<double>& values);

// Confidence interval bounds [low, high].
struct ConfidenceInterval {
    double estimate = 0.0;
    double low = 0.0;
    double high = 0.0;
    double confidence = 0.95;
};

// Standard normal PDF, CDF, and inverse CDF (Acklam approximation).
double normal_pdf(double z);
double normal_cdf(double z);
double normal_inv_cdf(double p);

// Wilson score interval for a binomial proportion successes / trials.
ConfidenceInterval wilson_score_interval(std::int64_t successes,
                                         std::int64_t trials,
                                         double confidence = 0.95);

// Agresti-Coull interval for a binomial proportion successes / trials.
ConfidenceInterval agresti_coull_interval(std::int64_t successes,
                                          std::int64_t trials,
                                          double confidence = 0.95);

// Normal-approximation confidence interval for the sample mean.
ConfidenceInterval mean_normal_ci(const std::vector<double>& values,
                                  double confidence = 0.95);

// Hypothesis test result container.
struct TestResult {
    std::string test_name;
    double statistic = 0.0;
    double p_value = 1.0;
    double effect_size = 0.0;
    double df = 0.0;
};

// Paired t-test (H0: mean(a - b) == 0), with Cohen's d for paired diffs.
// Uses normal approximation for p-value when df >= 30 and a Student-t CDF
// via regularized incomplete beta for all df > 0.
TestResult paired_t_test(const std::vector<double>& a,
                         const std::vector<double>& b);

// Welch's two-sample t-test (unequal variances), with Hedges' g effect size.
TestResult welch_t_test(const std::vector<double>& a,
                        const std::vector<double>& b);

// Wilcoxon signed-rank test (paired, two-sided) with tie and continuity correction.
TestResult wilcoxon_signed_rank_test(const std::vector<double>& a,
                                     const std::vector<double>& b);

// Mann-Whitney U test (independent, two-sided) with Cliff's delta effect size.
TestResult mann_whitney_u_test(const std::vector<double>& a,
                               const std::vector<double>& b);

// Deterministic two-sided paired sign-flip permutation test using PythonRandom.
TestResult paired_permutation_test(const std::vector<double>& a,
                                   const std::vector<double>& b,
                                   int permutations = 2000,
                                   std::int64_t seed = 42);

// Deterministic bootstrap percentile confidence interval for the mean.
ConfidenceInterval bootstrap_mean_ci(const std::vector<double>& values,
                                     int resamples = 2000,
                                     double confidence = 0.95,
                                     std::int64_t seed = 42);

// Deterministic bootstrap CI for paired mean difference mean(a - b).
ConfidenceInterval bootstrap_paired_diff_ci(const std::vector<double>& a,
                                            const std::vector<double>& b,
                                            int resamples = 2000,
                                            double confidence = 0.95,
                                            std::int64_t seed = 42);

// Multiple-testing p-value adjustments (preserving input order).
std::vector<double> adjust_bonferroni(const std::vector<double>& p_values);
std::vector<double> adjust_holm(const std::vector<double>& p_values);
std::vector<double> adjust_benjamini_hochberg(
    const std::vector<double>& p_values);

// Exact regularized incomplete beta function I_x(a, b) and Student-t two-sided p.
double betai(double a, double b, double x);
double student_t_two_sided_p(double t_abs, double df);

// Pairwise matrix of effective wins (wins + 0.5 * draws) for Bradley-Terry.
struct BradleyTerryResult {
    std::vector<double> log_strengths;  // centered so mean == 0
    std::vector<double> elo_equivalent; // centered around 1200
    std::vector<double> win_probs_row_major;  // n x n expected win matrix
    int iterations = 0;
    double max_delta = 0.0;
    bool converged = false;
    double log_likelihood = 0.0;
};

// Fit Bradley-Terry strengths via minorization-maximization (MM) updates.
// Matrix `wins` is n x n where wins[i][j] = wins_ij + 0.5 * draws_ij.
// Adds optional Laplace prior smoothing (default 0.5) to prevent divergence
// when one player dominates all matches.
BradleyTerryResult fit_bradley_terry(
    const std::vector<std::vector<double>>& wins,
    double prior_pseudo_games = 0.5,
    int max_iterations = 500,
    double tolerance = 1e-10);

// Glicko-2 rating state for one player.
struct Glicko2Rating {
    double rating = 1500.0;
    double rd = 350.0;
    double volatility = 0.06;
};

// One opponent result in a Glicko-2 rating period.
struct Glicko2Match {
    double opponent_rating = 1500.0;
    double opponent_rd = 350.0;
    double score = 0.5;  // 1.0 win, 0.5 draw, 0.0 loss
};

// Update a player's Glicko-2 rating after one rating period using the
// Illinois algorithm to solve for the new volatility.
Glicko2Rating glicko2_update(const Glicko2Rating& player,
                             const std::vector<Glicko2Match>& matches,
                             double tau = 0.5);

// Calibration metrics over paired predicted probabilities and binary outcomes.
struct CalibrationMetrics {
    double brier_score = 0.0;
    double log_loss = 0.0;
    double expected_calibration_error = 0.0;
    std::size_t n = 0;
};

CalibrationMetrics compute_calibration_metrics(
    const std::vector<double>& probs,
    const std::vector<double>& outcomes,
    int num_bins = 10);

}  // namespace narcade

#endif  // NARCADE_STATISTICS_HPP
