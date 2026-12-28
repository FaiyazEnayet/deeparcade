// Profiler: native latency histogramming, benchmark harness, MCTS scaling
// analysis (Amdahl serial-fraction fit), memory footprint estimation, and
// baseline regression comparison utilities.
#ifndef NARCADE_PROFILER_HPP
#define NARCADE_PROFILER_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "narcade/statistics.hpp"

namespace narcade {

// Compact log-scaled latency histogram (nanoseconds) for profiling tails.
class LatencyHistogram {
public:
    explicit LatencyHistogram(double min_ns = 1.0, double max_ns = 1e10,
                              int num_buckets = 64);

    void record_ns(double ns);
    void reset();

    std::uint64_t count() const { return count_; }
    double min_ns() const { return min_ns_; }
    double max_ns() const { return max_ns_; }
    double sum_ns() const { return sum_ns_; }
    double mean_ns() const { return count_ > 0 ? sum_ns_ / count_ : 0.0; }
    double percentile_ns(double p) const;

    struct Bucket {
        double lo_ns = 0.0;
        double hi_ns = 0.0;
        std::uint64_t count = 0;
    };
    std::vector<Bucket> non_empty_buckets() const;

private:
    double base_min_;
    double base_max_;
    double log_min_;
    double log_max_;
    int num_buckets_;
    std::vector<std::uint64_t> counts_;
    std::uint64_t count_ = 0;
    double min_ns_ = 0.0;
    double max_ns_ = 0.0;
    double sum_ns_ = 0.0;
};

// One benchmark measurement entry.
struct BenchmarkResult {
    std::string name;
    std::string unit;
    std::int64_t ops_per_sample = 0;
    int warmup_runs = 0;
    int samples = 0;
    DescriptiveStats latency_us_stats;
    double ops_per_second = 0.0;
    double ops_per_second_ci_low = 0.0;
    double ops_per_second_ci_high = 0.0;
    int outlier_count = 0;
    std::uint64_t checksum = 0;
};

// Strong-scaling data point for parallel MCTS evaluation.
struct ScalingPoint {
    int workers = 1;
    int sims = 0;
    double mean_ms = 0.0;
    double speedup = 1.0;
    double efficiency = 1.0;
    double searches_per_second = 0.0;
};

struct AmdahlFit {
    double serial_fraction = 1.0;
    double parallel_fraction = 0.0;
    double theoretical_max_speedup = 1.0;
    double rms_error = 0.0;
};

// Fit Amdahl's law S(p) = 1 / (s + (1 - s) / p) by scanning/refining s in [0, 1].
AmdahlFit fit_amdahl_law(const std::vector<ScalingPoint>& points);

// Count IQR outliers (values outside [Q1 - k*IQR, Q3 + k*IQR]).
int count_iqr_outliers(const std::vector<double>& values, double k = 1.5);

// Platform memory snapshot (reads /proc/self/status on Linux).
struct MemorySnapshot {
    bool available = false;
    std::uint64_t vm_rss_bytes = 0;
    std::uint64_t vm_peak_bytes = 0;
    std::uint64_t vm_size_bytes = 0;
};

MemorySnapshot read_process_memory();

// Static footprint estimates for core engine types.
struct FootprintReport {
    std::size_t cell_bytes = 0;
    std::size_t step_result_bytes = 0;
    std::size_t snake_env_bytes = 0;
    std::size_t mcts_state_bytes = 0;
    std::size_t mcts_root_child_bytes = 0;
    std::size_t python_random_bytes = 0;
    std::size_t replay_transition_bytes = 0;
    std::size_t est_mcts_tree_100_sims_bytes = 0;
    std::size_t est_replay_100k_bytes = 0;
};

FootprintReport compute_engine_footprints();

// Run deterministic microbenchmarks.
BenchmarkResult bench_rng_draws(std::int64_t draws_per_sample, int warmup,
                                int samples);
BenchmarkResult bench_env_steps(int width, int height,
                                std::int64_t steps_per_sample, int warmup,
                                int samples);
BenchmarkResult bench_mcts_searches(int width, int height, int sims,
                                    int workers, int searches_per_sample,
                                    int warmup, int samples);
BenchmarkResult bench_replay_ops(int capacity, int ops_per_sample, int warmup,
                                 int samples);

// Sweep MCTS scaling over worker counts for a fixed simulation budget.
std::vector<ScalingPoint> measure_mcts_scaling(
    int width, int height, int sims, const std::vector<int>& worker_counts,
    int searches_per_point = 10);

// Compare current benchmark results against a baseline using relative threshold.
struct RegressionEntry {
    std::string name;
    double baseline_ops_s = 0.0;
    double current_ops_s = 0.0;
    double ratio = 1.0;
    double delta_pct = 0.0;
    bool regressed = false;
    bool improved = false;
};

std::vector<RegressionEntry> compare_benchmarks(
    const std::vector<BenchmarkResult>& baseline,
    const std::vector<BenchmarkResult>& current,
    double regression_threshold_pct = 10.0);

// Serialization helpers.
std::string profiler_report_to_json(
    const std::vector<BenchmarkResult>& benches,
    const std::vector<ScalingPoint>& scaling,
    const AmdahlFit& fit,
    const FootprintReport& footprints,
    const MemorySnapshot& mem);

std::string benchmarks_to_csv(const std::vector<BenchmarkResult>& benches);
std::string scaling_to_csv(const std::vector<ScalingPoint>& scaling);

}  // namespace narcade

#endif  // NARCADE_PROFILER_HPP
