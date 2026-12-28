// Property-based test suite for PythonRandom: uniformity (chi-square),
// bit balance for getrandbits(1..64), save/restore exactness, negative/zero/
// large seeds, range bounds, lag-1 correlation, and exception contracts.
#include "narcade/rng.hpp"

#include <array>
#include <cmath>
#include <cstdint>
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

void test_random_uniformity_and_bounds() {
    narcade::PythonRandom rng(2026);
    constexpr int kBins = 16;
    constexpr int kDraws = 32000;
    std::array<int, kBins> counts{};
    double sum = 0.0;
    double prev = 0.0;
    double cross = 0.0;
    double sq_sum = 0.0;

    for (int i = 0; i < kDraws; ++i) {
        const double u = rng.random();
        check(u >= 0.0 && u < 1.0, "random() strictly in [0, 1)");
        const int b = static_cast<int>(u * kBins);
        counts[static_cast<std::size_t>(b)] += 1;
        sum += u;
        const double centered = u - 0.5;
        sq_sum += centered * centered;
        if (i > 0) cross += centered * (prev - 0.5);
        prev = u;
    }

    const double mean = sum / kDraws;
    check(std::abs(mean - 0.5) < 0.01, "random() mean near 0.5");

    // Chi-square statistic for kBins-1 = 15 degrees of freedom.
    // Critical value at alpha=0.001 is ~37.7.
    const double expected = static_cast<double>(kDraws) / kBins;
    double chi2 = 0.0;
    for (int c : counts) {
        const double d = static_cast<double>(c) - expected;
        chi2 += (d * d) / expected;
    }
    check(chi2 < 45.0, "random() chi-square uniformity");

    const double autocorr = cross / sq_sum;
    check(std::abs(autocorr) < 0.03, "random() lag-1 autocorrelation near 0");
}

void test_getrandbits_balance_and_limits() {
    narcade::PythonRandom rng(777);
    check(rng.getrandbits(0) == 0, "getrandbits(0) == 0");

    for (int k : {1, 2, 7, 16, 31, 32, 33, 48, 63, 64}) {
        const std::uint64_t mask =
            (k == 64) ? ~std::uint64_t{0} : ((std::uint64_t{1} << k) - 1);
        int bit0_ones = 0;
        constexpr int kN = 4000;
        for (int i = 0; i < kN; ++i) {
            const std::uint64_t v = rng.getrandbits(k);
            check((v & ~mask) == 0, "getrandbits respects bit width");
            if (v & 1ULL) ++bit0_ones;
        }
        const double frac = static_cast<double>(bit0_ones) / kN;
        check(frac > 0.45 && frac < 0.55, "getrandbits LSB balanced");
    }

    for (int bad : {-1, 65, 128}) {
        bool threw = false;
        try {
            (void)rng.getrandbits(bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "getrandbits out of range throws");
    }
}

void test_randbelow_and_randint() {
    narcade::PythonRandom rng(1337);
    for (std::uint64_t n : {1ULL, 2ULL, 3ULL, 7ULL, 10ULL, 100ULL}) {
        for (int i = 0; i < 500; ++i) {
            const auto v = rng.randbelow(n);
            check(v < n, "randbelow strictly less than n");
        }
    }

    // Uniformity check on randbelow(3) (action sampling).
    std::array<int, 3> c3{};
    for (int i = 0; i < 9000; ++i) c3[rng.choice_index(3)] += 1;
    for (int k = 0; k < 3; ++k) {
        check(c3[k] > 2700 && c3[k] < 3300, "choice_index(3) balanced");
    }

    // randint inclusive bounds including negatives.
    bool saw_lo = false;
    bool saw_hi = false;
    for (int i = 0; i < 500; ++i) {
        const auto v = rng.randint(-5, 5);
        check(v >= -5 && v <= 5, "randint in [-5, 5]");
        if (v == -5) saw_lo = true;
        if (v == 5) saw_hi = true;
    }
    check(saw_lo && saw_hi, "randint hits both inclusive endpoints");

    bool threw = false;
    try {
        (void)rng.randbelow(0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "randbelow(0) throws");

    threw = false;
    try {
        (void)rng.randint(5, 4);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "randint(a > b) throws");
}

void test_save_restore_and_seeds() {
    for (std::int64_t seed :
         {0LL, -1LL, -42LL, 42LL, 31337LL, 1000000007LL,
          static_cast<long long>(std::numeric_limits<std::int64_t>::max())}) {
        narcade::PythonRandom rng(seed);
        for (int i = 0; i < 50; ++i) (void)rng.random();
        const auto snap = rng.save();
        std::vector<double> seq1(100);
        for (double& x : seq1) x = rng.random();

        rng.restore(snap);
        for (int i = 0; i < 100; ++i) {
            check(rng.random() == seq1[static_cast<std::size_t>(i)],
                  "save/restore reproduces exact sequence");
        }
    }

    // CPython uses abs(seed), so seed and -seed produce identical streams.
    narcade::PythonRandom pos(424242);
    narcade::PythonRandom neg(-424242);
    for (int i = 0; i < 20; ++i) {
        check(pos.random() == neg.random(), "abs(seed) parity for +s and -s");
    }
}

}  // namespace

int main() {
    test_random_uniformity_and_bounds();
    test_getrandbits_balance_and_limits();
    test_randbelow_and_randint();
    test_save_restore_and_seeds();

    std::cout << "rng_property_test: " << g_checks << " checks, " << g_failures
              << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
