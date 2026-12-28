// Unit tests for narcade_profiler: histogram quantiles, IQR outliers,
// Amdahl law fitting, footprints, microbenchmark smoke, and regression diffs.
#include "narcade/profiler.hpp"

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

void test_histogram() {
    narcade::LatencyHistogram hist(1.0, 1e6, 64);
    for (int i = 1; i <= 1000; ++i) {
        hist.record_ns(static_cast<double>(i));
    }
    check(hist.count() == 1000, "hist count == 1000");
    check(hist.min_ns() == 1.0 && hist.max_ns() == 1000.0,
          "hist min/max exact");
    check(hist.percentile_ns(0.5) >= 400.0 && hist.percentile_ns(0.5) <= 750.0,
          "hist p50 in expected bucket range");
    check(!hist.non_empty_buckets().empty(), "hist has non-empty buckets");
    hist.reset();
    check(hist.count() == 0, "hist reset clears count");
}

void test_amdahl_and_outliers() {
    // True serial fraction s = 0.25 -> S(p) = 1 / (0.25 + 0.75 / p)
    std::vector<narcade::ScalingPoint> pts;
    for (int p : {1, 2, 4, 8}) {
        narcade::ScalingPoint sp;
        sp.workers = p;
        sp.speedup = 1.0 / (0.25 + 0.75 / static_cast<double>(p));
        pts.push_back(sp);
    }
    const auto fit = narcade::fit_amdahl_law(pts);
    check(std::abs(fit.serial_fraction - 0.25) < 0.01,
          "amdahl fit recovers serial fraction");
    check(std::abs(fit.theoretical_max_speedup - 4.0) < 0.2,
          "amdahl max speedup near 4x");
    check(fit.rms_error < 0.01, "amdahl rms error near zero");

    const std::vector<double> vals = {10, 11, 10, 12, 11, 10, 100};
    check(narcade::count_iqr_outliers(vals, 1.5) == 1,
          "iqr detects single extreme outlier");
}

void test_footprints_and_smoke_benches() {
    const auto fp = narcade::compute_engine_footprints();
    check(fp.cell_bytes > 0 && fp.snake_env_bytes > 0, "footprints positive");
    check(fp.est_replay_100k_bytes > 1000000, "replay 100k > 1 MB");

    const auto mem = narcade::read_process_memory();
#ifdef __linux__
    check(mem.available && mem.vm_rss_bytes > 0, "linux proc memory readable");
#else
    (void)mem;
#endif

    const auto b_rng = narcade::bench_rng_draws(2000, 1, 2);
    const auto b_env = narcade::bench_env_steps(8, 8, 500, 1, 2);
    const auto b_mcts = narcade::bench_mcts_searches(8, 8, 10, 1, 1, 0, 2);
    const auto b_rep = narcade::bench_replay_ops(256, 100, 0, 2);
    check(b_rng.ops_per_second > 0.0, "rng bench throughput > 0");
    check(b_env.ops_per_second > 0.0, "env bench throughput > 0");
    check(b_mcts.ops_per_second > 0.0, "mcts bench throughput > 0");
    check(b_rep.ops_per_second > 0.0, "replay bench throughput > 0");

    // Regression comparison.
    auto slower = b_rng;
    slower.ops_per_second *= 0.75;
    const auto diffs = narcade::compare_benchmarks({b_rng}, {slower}, 10.0);
    check(diffs.size() == 1 && diffs[0].regressed,
          "regression detector flags 25% drop");

    const auto json = narcade::profiler_report_to_json(
        {b_rng, b_env, b_mcts, b_rep}, {}, {}, fp, mem);
    check(json.find("\"benchmarks\"") != std::string::npos,
          "profiler json has benchmarks");
    check(narcade::benchmarks_to_csv({b_rng}).find("name,unit,ops_per_sample") == 0,
          "benchmarks csv header");
}

}  // namespace

int main() {
    test_histogram();
    test_amdahl_and_outliers();
    test_footprints_and_smoke_benches();

    std::cout << "profiler_unit_test: " << g_checks << " checks, "
              << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
