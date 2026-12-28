#include "narcade/statistics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "narcade/rng.hpp"

namespace narcade {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kInvSqrt2Pi = 0.39894228040143267794;
constexpr double kSqrt2 = 1.41421356237309504880;
constexpr double kGlickoScale = 173.7178;

double betacf(double a, double b, double x) {
    constexpr int kMaxIter = 200;
    constexpr double kEps = 3.0e-12;
    constexpr double kFpMin = 1.0e-30;

    const double qab = a + b;
    const double qap = a + 1.0;
    const double qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::abs(d) < kFpMin) d = kFpMin;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= kMaxIter; ++m) {
        const double dm = static_cast<double>(m);
        const double m2 = 2.0 * dm;
        double aa = dm * (b - dm) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < kFpMin) d = kFpMin;
        c = 1.0 + aa / c;
        if (std::abs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        h *= d * c;

        aa = -(a + dm) * (qab + dm) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < kFpMin) d = kFpMin;
        c = 1.0 + aa / c;
        if (std::abs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) <= kEps) break;
    }
    return h;
}

double glicko_g(double phi) {
    return 1.0 / std::sqrt(1.0 + (3.0 * phi * phi) / (kPi * kPi));
}

double glicko_e(double mu, double mu_j, double phi_j) {
    return 1.0 / (1.0 + std::exp(-glicko_g(phi_j) * (mu - mu_j)));
}

}  // namespace

double normal_pdf(double z) {
    return kInvSqrt2Pi * std::exp(-0.5 * z * z);
}

double normal_cdf(double z) {
    return 0.5 * std::erfc(-z / kSqrt2);
}

double normal_inv_cdf(double p) {
    if (!(p > 0.0 && p < 1.0)) {
        throw std::invalid_argument("normal_inv_cdf requires p in (0, 1)");
    }
    // Acklam rational approximation (relative error < 1.15e-9).
    static constexpr double a[] = {
        -3.969683028665376e+01,  2.209460984245205e+02,
        -2.759285104469687e+02,  1.383577518672690e+02,
        -3.066479806614716e+01,  2.506628277459239e+00};
    static constexpr double b[] = {
        -5.447609879822406e+01,  1.615858368580409e+02,
        -1.556989798598866e+02,  6.680131188771972e+01,
        -1.328068155288572e+01};
    static constexpr double c[] = {
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00,  2.938163982698783e+00};
    static constexpr double d[] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00};

    constexpr double p_low = 0.02425;
    constexpr double p_high = 1.0 - p_low;
    if (p < p_low) {
        const double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q +
                c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    if (p <= p_high) {
        const double q = p - 0.5;
        const double r = q * q;
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r +
                a[5]) *
               q /
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r +
                1.0);
    }
    const double q = std::sqrt(-2.0 * std::log(1.0 - p));
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q +
             c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
}

double betai(double a, double b, double x) {
    if (x < 0.0 || x > 1.0) {
        throw std::invalid_argument("betai requires x in [0, 1]");
    }
    if (x == 0.0) return 0.0;
    if (x == 1.0) return 1.0;
    const double bt = std::exp(
        std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
        a * std::log(x) + b * std::log(1.0 - x));
    if (x < (a + 1.0) / (a + b + 2.0)) {
        return bt * betacf(a, b, x) / a;
    }
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

double student_t_two_sided_p(double t_abs, double df) {
    if (df <= 0.0) {
        throw std::invalid_argument("degrees of freedom must be positive");
    }
    if (!std::isfinite(t_abs)) return 0.0;
    if (t_abs == 0.0) return 1.0;
    const double x = df / (df + t_abs * t_abs);
    const double p = betai(0.5 * df, 0.5, x);
    return std::clamp(p, 0.0, 1.0);
}

double quantile_linear(const std::vector<double>& sorted_values, double p) {
    if (sorted_values.empty()) {
        throw std::invalid_argument("quantile_linear on empty vector");
    }
    if (!(p >= 0.0 && p <= 1.0)) {
        throw std::invalid_argument("quantile_linear requires p in [0, 1]");
    }
    if (sorted_values.size() == 1) return sorted_values[0];
    const double idx = p * static_cast<double>(sorted_values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(lo + 1, sorted_values.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac;
}

double quantile_nearest_rank(const std::vector<double>& sorted_values,
                             double p) {
    if (sorted_values.empty()) {
        throw std::invalid_argument("quantile_nearest_rank on empty vector");
    }
    if (!(p >= 0.0 && p <= 1.0)) {
        throw std::invalid_argument(
            "quantile_nearest_rank requires p in [0, 1]");
    }
    if (p <= 0.0) return sorted_values.front();
    const std::size_t n = sorted_values.size();
    const std::size_t rank =
        static_cast<std::size_t>(std::ceil(p * static_cast<double>(n)));
    const std::size_t idx = rank == 0 ? 0 : std::min(rank - 1, n - 1);
    return sorted_values[idx];
}

DescriptiveStats compute_descriptive_stats(const std::vector<double>& values) {
    DescriptiveStats s;
    if (values.empty()) return s;
    s.n = values.size();
    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());

    double sum = 0.0;
    for (double v : values) sum += v;
    s.mean = sum / static_cast<double>(s.n);

    double m2 = 0.0;
    double m3 = 0.0;
    double m4 = 0.0;
    for (double v : values) {
        const double d = v - s.mean;
        const double d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    const double n = static_cast<double>(s.n);
    s.variance_pop = m2 / n;
    s.std_pop = std::sqrt(std::max(0.0, s.variance_pop));
    if (s.n > 1) {
        s.variance_sample = m2 / (n - 1.0);
        s.std_sample = std::sqrt(std::max(0.0, s.variance_sample));
        s.stderr_mean = s.std_sample / std::sqrt(n);
    }
    if (s.variance_pop > 0.0) {
        const double inv_s = 1.0 / s.std_pop;
        s.skewness = (m3 / n) * inv_s * inv_s * inv_s;
        s.excess_kurtosis = (m4 / n) * inv_s * inv_s * inv_s * inv_s - 3.0;
    }

    s.min = sorted.front();
    s.q25 = quantile_linear(sorted, 0.25);
    s.median = quantile_linear(sorted, 0.50);
    s.q75 = quantile_linear(sorted, 0.75);
    s.p90 = quantile_linear(sorted, 0.90);
    s.p95 = quantile_linear(sorted, 0.95);
    s.p99 = quantile_linear(sorted, 0.99);
    s.max = sorted.back();
    s.iqr = s.q75 - s.q25;

    std::vector<double> abs_dev(s.n);
    for (std::size_t i = 0; i < s.n; ++i) {
        abs_dev[i] = std::abs(values[i] - s.median);
    }
    std::sort(abs_dev.begin(), abs_dev.end());
    s.mad = quantile_linear(abs_dev, 0.50);

    const std::size_t trim =
        static_cast<std::size_t>(std::floor(0.10 * static_cast<double>(s.n)));
    if (2 * trim < s.n) {
        double tsum = 0.0;
        for (std::size_t i = trim; i < s.n - trim; ++i) tsum += sorted[i];
        s.trimmed_mean_10 =
            tsum / static_cast<double>(s.n - 2 * trim);
    } else {
        s.trimmed_mean_10 = s.mean;
    }
    return s;
}

ConfidenceInterval wilson_score_interval(std::int64_t successes,
                                         std::int64_t trials,
                                         double confidence) {
    if (trials <= 0 || successes < 0 || successes > trials) {
        throw std::invalid_argument("invalid binomial counts for Wilson CI");
    }
    const double n = static_cast<double>(trials);
    const double p = static_cast<double>(successes) / n;
    const double z = normal_inv_cdf(0.5 + 0.5 * confidence);
    const double z2 = z * z;
    const double denom = 1.0 + z2 / n;
    const double center = (p + z2 / (2.0 * n)) / denom;
    const double half =
        z * std::sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom;
    return {p, std::clamp(center - half, 0.0, 1.0),
            std::clamp(center + half, 0.0, 1.0), confidence};
}

ConfidenceInterval agresti_coull_interval(std::int64_t successes,
                                          std::int64_t trials,
                                          double confidence) {
    if (trials <= 0 || successes < 0 || successes > trials) {
        throw std::invalid_argument(
            "invalid binomial counts for Agresti-Coull CI");
    }
    const double n = static_cast<double>(trials);
    const double p = static_cast<double>(successes) / n;
    const double z = normal_inv_cdf(0.5 + 0.5 * confidence);
    const double z2 = z * z;
    const double n_tilde = n + z2;
    const double p_tilde = (static_cast<double>(successes) + 0.5 * z2) / n_tilde;
    const double half = z * std::sqrt(p_tilde * (1.0 - p_tilde) / n_tilde);
    return {p, std::clamp(p_tilde - half, 0.0, 1.0),
            std::clamp(p_tilde + half, 0.0, 1.0), confidence};
}

ConfidenceInterval mean_normal_ci(const std::vector<double>& values,
                                  double confidence) {
    const DescriptiveStats s = compute_descriptive_stats(values);
    if (s.n == 0) return {0.0, 0.0, 0.0, confidence};
    if (s.n == 1) return {s.mean, s.mean, s.mean, confidence};
    const double z = normal_inv_cdf(0.5 + 0.5 * confidence);
    const double half = z * s.stderr_mean;
    return {s.mean, s.mean - half, s.mean + half, confidence};
}

TestResult paired_t_test(const std::vector<double>& a,
                         const std::vector<double>& b) {
    if (a.size() != b.size() || a.size() < 2) {
        throw std::invalid_argument(
            "paired_t_test requires equal vectors of length >= 2");
    }
    std::vector<double> diff(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) diff[i] = a[i] - b[i];
    const DescriptiveStats s = compute_descriptive_stats(diff);
    TestResult r;
    r.test_name = "paired_t";
    r.df = static_cast<double>(a.size() - 1);
    if (s.std_sample == 0.0) {
        r.statistic = s.mean == 0.0 ? 0.0
                      : (s.mean > 0.0 ? std::numeric_limits<double>::infinity()
                                      : -std::numeric_limits<double>::infinity());
        r.p_value = s.mean == 0.0 ? 1.0 : 0.0;
        r.effect_size = s.mean == 0.0 ? 0.0 : (s.mean > 0.0 ? 1.0 : -1.0);
        return r;
    }
    r.statistic = s.mean / s.stderr_mean;
    r.p_value = student_t_two_sided_p(std::abs(r.statistic), r.df);
    r.effect_size = s.mean / s.std_sample;
    return r;
}

TestResult welch_t_test(const std::vector<double>& a,
                        const std::vector<double>& b) {
    if (a.size() < 2 || b.size() < 2) {
        throw std::invalid_argument(
            "welch_t_test requires both vectors to have length >= 2");
    }
    const DescriptiveStats sa = compute_descriptive_stats(a);
    const DescriptiveStats sb = compute_descriptive_stats(b);
    const double na = static_cast<double>(sa.n);
    const double nb = static_cast<double>(sb.n);
    const double va = sa.variance_sample / na;
    const double vb = sb.variance_sample / nb;
    const double denom = std::sqrt(va + vb);

    TestResult r;
    r.test_name = "welch_t";
    if (denom == 0.0) {
        r.statistic = 0.0;
        r.p_value = sa.mean == sb.mean ? 1.0 : 0.0;
        r.df = na + nb - 2.0;
        r.effect_size = 0.0;
        return r;
    }
    r.statistic = (sa.mean - sb.mean) / denom;
    const double num_df = (va + vb) * (va + vb);
    const double den_df =
        (va * va) / (na - 1.0) + (vb * vb) / (nb - 1.0);
    r.df = den_df > 0.0 ? num_df / den_df : na + nb - 2.0;
    r.p_value = student_t_two_sided_p(std::abs(r.statistic), r.df);

    const double pooled_var =
        ((na - 1.0) * sa.variance_sample + (nb - 1.0) * sb.variance_sample) /
        (na + nb - 2.0);
    if (pooled_var > 0.0) {
        const double d = (sa.mean - sb.mean) / std::sqrt(pooled_var);
        const double j = 1.0 - 3.0 / (4.0 * (na + nb - 2.0) - 1.0);
        r.effect_size = d * j;
    }
    return r;
}

TestResult wilcoxon_signed_rank_test(const std::vector<double>& a,
                                     const std::vector<double>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument(
            "wilcoxon_signed_rank_test requires equal lengths");
    }
    struct Entry {
        double abs_d;
        double sign;
    };
    std::vector<Entry> nz;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        if (d != 0.0) nz.push_back({std::abs(d), d > 0.0 ? 1.0 : -1.0});
    }
    TestResult r;
    r.test_name = "wilcoxon_signed_rank";
    if (nz.empty()) {
        r.statistic = 0.0;
        r.p_value = 1.0;
        r.effect_size = 0.0;
        return r;
    }
    std::sort(nz.begin(), nz.end(),
              [](const Entry& x, const Entry& y) { return x.abs_d < y.abs_d; });
    double w_pos = 0.0;
    double w_neg = 0.0;
    double tie_corr = 0.0;
    std::size_t i = 0;
    while (i < nz.size()) {
        std::size_t j = i + 1;
        while (j < nz.size() && nz[j].abs_d == nz[i].abs_d) ++j;
        const double avg_rank =
            0.5 * (static_cast<double>(i + 1) + static_cast<double>(j));
        for (std::size_t k = i; k < j; ++k) {
            if (nz[k].sign > 0.0)
                w_pos += avg_rank;
            else
                w_neg += avg_rank;
        }
        const double t = static_cast<double>(j - i);
        if (t > 1.0) tie_corr += (t * t * t - t);
        i = j;
    }
    const double n = static_cast<double>(nz.size());
    const double w = std::min(w_pos, w_neg);
    const double mean_w = n * (n + 1.0) / 4.0;
    const double var_w =
        (n * (n + 1.0) * (2.0 * n + 1.0) - 0.5 * tie_corr) / 24.0;
    r.statistic = w;
    if (var_w > 0.0) {
        const double z =
            (std::abs(w - mean_w) - 0.5) / std::sqrt(var_w);
        r.p_value = std::clamp(2.0 * (1.0 - normal_cdf(std::max(0.0, z))),
                               0.0, 1.0);
    }
    const double total_rank = n * (n + 1.0) / 2.0;
    r.effect_size = (w_pos - w_neg) / total_rank;
    return r;
}

TestResult mann_whitney_u_test(const std::vector<double>& a,
                               const std::vector<double>& b) {
    if (a.empty() || b.empty()) {
        throw std::invalid_argument(
            "mann_whitney_u_test requires non-empty vectors");
    }
    struct Item {
        double value;
        bool in_a;
    };
    std::vector<Item> all;
    all.reserve(a.size() + b.size());
    for (double v : a) all.push_back({v, true});
    for (double v : b) all.push_back({v, false});
    std::sort(all.begin(), all.end(),
              [](const Item& x, const Item& y) { return x.value < y.value; });

    double rank_sum_a = 0.0;
    double tie_corr = 0.0;
    std::size_t i = 0;
    while (i < all.size()) {
        std::size_t j = i + 1;
        while (j < all.size() && all[j].value == all[i].value) ++j;
        const double avg_rank =
            0.5 * (static_cast<double>(i + 1) + static_cast<double>(j));
        for (std::size_t k = i; k < j; ++k) {
            if (all[k].in_a) rank_sum_a += avg_rank;
        }
        const double t = static_cast<double>(j - i);
        if (t > 1.0) tie_corr += (t * t * t - t);
        i = j;
    }

    const double na = static_cast<double>(a.size());
    const double nb = static_cast<double>(b.size());
    const double n = na + nb;
    const double ua = rank_sum_a - na * (na + 1.0) / 2.0;
    const double ub = na * nb - ua;
    const double u_min = std::min(ua, ub);
    const double mean_u = na * nb / 2.0;
    const double var_u =
        (na * nb / 12.0) *
        ((n + 1.0) - tie_corr / (n * (n - 1.0)));

    TestResult r;
    r.test_name = "mann_whitney_u";
    r.statistic = ua;
    r.effect_size = (2.0 * ua) / (na * nb) - 1.0;  // Cliff's delta
    if (var_u > 0.0) {
        const double z =
            (std::abs(u_min - mean_u) - 0.5) / std::sqrt(var_u);
        r.p_value = std::clamp(2.0 * (1.0 - normal_cdf(std::max(0.0, z))),
                               0.0, 1.0);
    }
    return r;
}

TestResult paired_permutation_test(const std::vector<double>& a,
                                   const std::vector<double>& b,
                                   int permutations,
                                   std::int64_t seed) {
    if (a.size() != b.size() || a.empty() || permutations < 1) {
        throw std::invalid_argument(
            "invalid arguments to paired_permutation_test");
    }
    std::vector<double> diff(a.size());
    double obs_sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        diff[i] = a[i] - b[i];
        obs_sum += diff[i];
    }
    const double obs_abs = std::abs(obs_sum);
    PythonRandom rng(seed);
    int ge = 0;
    for (int p = 0; p < permutations; ++p) {
        double perm_sum = 0.0;
        for (double d : diff) {
            perm_sum += (rng.randbelow(2) == 0 ? d : -d);
        }
        if (std::abs(perm_sum) >= obs_abs - 1e-12) ++ge;
    }
    TestResult r;
    r.test_name = "paired_permutation";
    r.statistic = obs_sum / static_cast<double>(diff.size());
    r.p_value =
        static_cast<double>(ge + 1) / static_cast<double>(permutations + 1);
    const DescriptiveStats s = compute_descriptive_stats(diff);
    r.effect_size = s.std_sample > 0.0 ? s.mean / s.std_sample : 0.0;
    return r;
}

ConfidenceInterval bootstrap_mean_ci(const std::vector<double>& values,
                                     int resamples,
                                     double confidence,
                                     std::int64_t seed) {
    if (values.empty() || resamples < 1 ||
        !(confidence > 0.0 && confidence < 1.0)) {
        throw std::invalid_argument("invalid arguments to bootstrap_mean_ci");
    }
    const std::size_t n = values.size();
    double obs_sum = 0.0;
    for (double v : values) obs_sum += v;
    const double obs_mean = obs_sum / static_cast<double>(n);

    PythonRandom rng(seed);
    std::vector<double> boot_means(static_cast<std::size_t>(resamples));
    for (int r = 0; r < resamples; ++r) {
        double s = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            s += values[static_cast<std::size_t>(rng.randbelow(n))];
        }
        boot_means[static_cast<std::size_t>(r)] = s / static_cast<double>(n);
    }
    std::sort(boot_means.begin(), boot_means.end());
    const double alpha = 1.0 - confidence;
    return {obs_mean, quantile_linear(boot_means, 0.5 * alpha),
            quantile_linear(boot_means, 1.0 - 0.5 * alpha), confidence};
}

ConfidenceInterval bootstrap_paired_diff_ci(const std::vector<double>& a,
                                            const std::vector<double>& b,
                                            int resamples,
                                            double confidence,
                                            std::int64_t seed) {
    if (a.size() != b.size() || a.empty()) {
        throw std::invalid_argument(
            "bootstrap_paired_diff_ci requires equal non-empty vectors");
    }
    std::vector<double> diff(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) diff[i] = a[i] - b[i];
    return bootstrap_mean_ci(diff, resamples, confidence, seed);
}

std::vector<double> adjust_bonferroni(const std::vector<double>& p_values) {
    const double m = static_cast<double>(p_values.size());
    std::vector<double> out(p_values.size());
    for (std::size_t i = 0; i < p_values.size(); ++i) {
        out[i] = std::min(1.0, std::max(0.0, p_values[i]) * m);
    }
    return out;
}

std::vector<double> adjust_holm(const std::vector<double>& p_values) {
    const std::size_t m = p_values.size();
    std::vector<std::size_t> order(m);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](std::size_t i, std::size_t j) {
                  return p_values[i] < p_values[j];
              });
    std::vector<double> out(m, 1.0);
    double running_max = 0.0;
    for (std::size_t k = 0; k < m; ++k) {
        const double factor = static_cast<double>(m - k);
        const double adj = std::min(1.0, std::max(0.0, p_values[order[k]]) * factor);
        running_max = std::max(running_max, adj);
        out[order[k]] = running_max;
    }
    return out;
}

std::vector<double> adjust_benjamini_hochberg(
    const std::vector<double>& p_values) {
    const std::size_t m = p_values.size();
    if (m == 0) return {};
    std::vector<std::size_t> order(m);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](std::size_t i, std::size_t j) {
                  return p_values[i] < p_values[j];
              });
    std::vector<double> out(m, 1.0);
    double running_min = 1.0;
    for (std::size_t idx = m; idx > 0; --idx) {
        const std::size_t k = idx - 1;
        const double adj =
            std::max(0.0, p_values[order[k]]) *
            (static_cast<double>(m) / static_cast<double>(k + 1));
        running_min = std::min(running_min, adj);
        out[order[k]] = std::min(1.0, running_min);
    }
    return out;
}

BradleyTerryResult fit_bradley_terry(
    const std::vector<std::vector<double>>& wins,
    double prior_pseudo_games,
    int max_iterations,
    double tolerance) {
    const std::size_t n = wins.size();
    if (n == 0) {
        throw std::invalid_argument("Bradley-Terry requires at least 1 player");
    }
    for (const auto& row : wins) {
        if (row.size() != n) {
            throw std::invalid_argument("Bradley-Terry matrix must be square");
        }
    }
    BradleyTerryResult res;
    std::vector<double> p(n, 1.0);
    std::vector<double> w_total(n, 0.0);
    std::vector<std::vector<double>> games(n, std::vector<double>(n, 0.0));

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const double wij = std::max(0.0, wins[i][j]) + 0.5 * prior_pseudo_games;
            const double wji = std::max(0.0, wins[j][i]) + 0.5 * prior_pseudo_games;
            w_total[i] += wij;
            games[i][j] = wij + wji;
        }
    }

    for (int iter = 1; iter <= max_iterations; ++iter) {
        res.iterations = iter;
        double max_delta = 0.0;
        std::vector<double> next_p(n, 1.0);
        double log_sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double denom = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                if (i == j || games[i][j] <= 0.0) continue;
                denom += games[i][j] / (p[i] + p[j]);
            }
            next_p[i] = denom > 0.0 ? w_total[i] / denom : p[i];
            log_sum += std::log(std::max(1e-18, next_p[i]));
        }
        const double scale = std::exp(-log_sum / static_cast<double>(n));
        for (std::size_t i = 0; i < n; ++i) {
            next_p[i] *= scale;
            const double d = std::abs(std::log(next_p[i]) - std::log(p[i]));
            if (d > max_delta) max_delta = d;
        }
        p = std::move(next_p);
        res.max_delta = max_delta;
        if (max_delta < tolerance) {
            res.converged = true;
            break;
        }
    }

    res.log_strengths.resize(n);
    res.elo_equivalent.resize(n);
    res.win_probs_row_major.assign(n * n, 0.5);
    const double elo_factor = 400.0 / std::log(10.0);
    for (std::size_t i = 0; i < n; ++i) {
        res.log_strengths[i] = std::log(p[i]);
        res.elo_equivalent[i] = 1200.0 + elo_factor * res.log_strengths[i];
        for (std::size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const double prob = p[i] / (p[i] + p[j]);
            res.win_probs_row_major[i * n + j] = prob;
            if (wins[i][j] > 0.0) {
                res.log_likelihood += wins[i][j] * std::log(std::max(1e-18, prob));
            }
        }
    }
    return res;
}

Glicko2Rating glicko2_update(const Glicko2Rating& player,
                             const std::vector<Glicko2Match>& matches,
                             double tau) {
    const double mu = (player.rating - 1500.0) / kGlickoScale;
    const double phi = player.rd / kGlickoScale;
    const double sigma = player.volatility;

    if (matches.empty()) {
        const double phi_star = std::sqrt(phi * phi + sigma * sigma);
        return {player.rating, phi_star * kGlickoScale, sigma};
    }

    double v_inv = 0.0;
    double delta_num = 0.0;
    for (const auto& m : matches) {
        const double mu_j = (m.opponent_rating - 1500.0) / kGlickoScale;
        const double phi_j = m.opponent_rd / kGlickoScale;
        const double g_j = glicko_g(phi_j);
        const double e_j = glicko_e(mu, mu_j, phi_j);
        v_inv += g_j * g_j * e_j * (1.0 - e_j);
        delta_num += g_j * (m.score - e_j);
    }
    const double v = 1.0 / std::max(1e-12, v_inv);
    const double delta = v * delta_num;
    const double a = std::log(sigma * sigma);

    auto f = [&](double x) {
        const double ex = std::exp(x);
        const double t1 =
            ex * (delta * delta - phi * phi - v - ex) /
            (2.0 * (phi * phi + v + ex) * (phi * phi + v + ex));
        const double t2 = (x - a) / (tau * tau);
        return t1 - t2;
    };

    double A = a;
    double B = 0.0;
    if (delta * delta > phi * phi + v) {
        B = std::log(delta * delta - phi * phi - v);
    } else {
        int k = 1;
        while (f(a - static_cast<double>(k) * tau) < 0.0 && k < 100) ++k;
        B = a - static_cast<double>(k) * tau;
    }

    double fA = f(A);
    double fB = f(B);
    constexpr double kEps = 1e-6;
    for (int iter = 0; iter < 100 && std::abs(B - A) > kEps; ++iter) {
        const double C = A + (A - B) * fA / (fB - fA);
        const double fC = f(C);
        if (fC * fB <= 0.0) {
            A = B;
            fA = fB;
        } else {
            fA *= 0.5;
        }
        B = C;
        fB = fC;
    }

    const double sigma_prime = std::exp(A / 2.0);
    const double phi_star = std::sqrt(phi * phi + sigma_prime * sigma_prime);
    const double phi_prime =
        1.0 / std::sqrt(1.0 / (phi_star * phi_star) + 1.0 / v);
    const double mu_prime = mu + phi_prime * phi_prime * delta_num;
    return {kGlickoScale * mu_prime + 1500.0, phi_prime * kGlickoScale,
            sigma_prime};
}

CalibrationMetrics compute_calibration_metrics(
    const std::vector<double>& probs,
    const std::vector<double>& outcomes,
    int num_bins) {
    if (probs.size() != outcomes.size() || probs.empty() || num_bins < 1) {
        throw std::invalid_argument(
            "invalid arguments to compute_calibration_metrics");
    }
    CalibrationMetrics m;
    m.n = probs.size();
    std::vector<int> bin_count(static_cast<std::size_t>(num_bins), 0);
    std::vector<double> bin_prob(static_cast<std::size_t>(num_bins), 0.0);
    std::vector<double> bin_out(static_cast<std::size_t>(num_bins), 0.0);

    for (std::size_t i = 0; i < probs.size(); ++i) {
        const double p = std::clamp(probs[i], 1e-12, 1.0 - 1e-12);
        const double y = outcomes[i];
        const double diff = p - y;
        m.brier_score += diff * diff;
        m.log_loss -= y * std::log(p) + (1.0 - y) * std::log(1.0 - p);

        int b = static_cast<int>(std::floor(probs[i] * num_bins));
        b = std::clamp(b, 0, num_bins - 1);
        bin_count[static_cast<std::size_t>(b)] += 1;
        bin_prob[static_cast<std::size_t>(b)] += probs[i];
        bin_out[static_cast<std::size_t>(b)] += y;
    }
    const double n = static_cast<double>(m.n);
    m.brier_score /= n;
    m.log_loss /= n;
    for (int b = 0; b < num_bins; ++b) {
        const auto idx = static_cast<std::size_t>(b);
        if (bin_count[idx] == 0) continue;
        const double w = static_cast<double>(bin_count[idx]) / n;
        const double mp = bin_prob[idx] / static_cast<double>(bin_count[idx]);
        const double mo = bin_out[idx] / static_cast<double>(bin_count[idx]);
        m.expected_calibration_error += w * std::abs(mp - mo);
    }
    return m;
}

}  // namespace narcade
