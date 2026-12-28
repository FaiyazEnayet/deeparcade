#include "narcade/profiler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "narcade/diagnostics.hpp"
#include "narcade/mcts.hpp"
#include "narcade/policies.hpp"
#include "narcade/replay.hpp"
#include "narcade/rng.hpp"
#include "narcade/snake.hpp"

namespace narcade {

namespace {

using SteadyClock = std::chrono::steady_clock;

std::string fmt_num(double v, int prec = 3) {
    if (!std::isfinite(v)) return "0";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

MctsState make_midgame_state(int width, int height) {
    SnakeEnv env(width, height, 4242);
    for (int i = 0; i < 60 && !env.done(); ++i) {
        env.step(GreedyPolicy::act(env));
    }
    MctsState st;
    st.width = env.width();
    st.height = env.height();
    st.body.assign(env.body().begin(), env.body().end());
    st.food = env.food().value_or(Cell{-1, -1});
    st.heading = env.heading();
    st.steps = env.steps();
    st.max_steps = env.max_steps();
    return st;
}

BenchmarkResult summarize_benchmark(const std::string& name,
                                    const std::string& unit,
                                    std::int64_t ops_per_sample,
                                    int warmup_runs,
                                    const std::vector<double>& sample_us,
                                    std::uint64_t checksum) {
    BenchmarkResult res;
    res.name = name;
    res.unit = unit;
    res.ops_per_sample = ops_per_sample;
    res.warmup_runs = warmup_runs;
    res.samples = static_cast<int>(sample_us.size());
    res.latency_us_stats = compute_descriptive_stats(sample_us);
    res.outlier_count = count_iqr_outliers(sample_us, 1.5);
    res.checksum = checksum;
    if (res.latency_us_stats.mean > 0.0) {
        res.ops_per_second =
            static_cast<double>(ops_per_sample) /
            (res.latency_us_stats.mean * 1e-6);
    }
    const ConfidenceInterval ci = mean_normal_ci(sample_us, 0.95);
    if (ci.high > 0.0) {
        res.ops_per_second_ci_low =
            static_cast<double>(ops_per_sample) / (ci.high * 1e-6);
    }
    if (ci.low > 0.0) {
        res.ops_per_second_ci_high =
            static_cast<double>(ops_per_sample) / (ci.low * 1e-6);
    }
    return res;
}

}  // namespace

// ---- LatencyHistogram --------------------------------------------------

LatencyHistogram::LatencyHistogram(double min_ns, double max_ns,
                                   int num_buckets)
    : base_min_(std::max(1e-3, min_ns)),
      base_max_(std::max(base_min_ * 2.0, max_ns)),
      log_min_(std::log(base_min_)),
      log_max_(std::log(base_max_)),
      num_buckets_(std::max(2, num_buckets)),
      counts_(static_cast<std::size_t>(std::max(2, num_buckets)), 0) {}

void LatencyHistogram::reset() {
    std::fill(counts_.begin(), counts_.end(), 0);
    count_ = 0;
    min_ns_ = 0.0;
    max_ns_ = 0.0;
    sum_ns_ = 0.0;
}

void LatencyHistogram::record_ns(double ns) {
    const double clamped = std::max(0.0, ns);
    if (count_ == 0) {
        min_ns_ = clamped;
        max_ns_ = clamped;
    } else {
        if (clamped < min_ns_) min_ns_ = clamped;
        if (clamped > max_ns_) max_ns_ = clamped;
    }
    sum_ns_ += clamped;
    ++count_;

    int idx = 0;
    if (clamped <= base_min_) {
        idx = 0;
    } else if (clamped >= base_max_) {
        idx = num_buckets_ - 1;
    } else {
        const double frac =
            (std::log(clamped) - log_min_) / (log_max_ - log_min_);
        idx = static_cast<int>(std::floor(frac * num_buckets_));
        idx = std::clamp(idx, 0, num_buckets_ - 1);
    }
    counts_[static_cast<std::size_t>(idx)] += 1;
}

double LatencyHistogram::percentile_ns(double p) const {
    if (count_ == 0) return 0.0;
    if (p <= 0.0) return min_ns_;
    if (p >= 1.0) return max_ns_;
    const std::uint64_t target = static_cast<std::uint64_t>(
        std::ceil(p * static_cast<double>(count_)));
    std::uint64_t cum = 0;
    for (int i = 0; i < num_buckets_; ++i) {
        cum += counts_[static_cast<std::size_t>(i)];
        if (cum >= target) {
            const double hi_frac =
                static_cast<double>(i + 1) / static_cast<double>(num_buckets_);
            return std::exp(log_min_ + hi_frac * (log_max_ - log_min_));
        }
    }
    return max_ns_;
}

std::vector<LatencyHistogram::Bucket>
LatencyHistogram::non_empty_buckets() const {
    std::vector<Bucket> out;
    for (int i = 0; i < num_buckets_; ++i) {
        const std::uint64_t c = counts_[static_cast<std::size_t>(i)];
        if (c == 0) continue;
        const double lo_frac =
            static_cast<double>(i) / static_cast<double>(num_buckets_);
        const double hi_frac =
            static_cast<double>(i + 1) / static_cast<double>(num_buckets_);
        out.push_back({std::exp(log_min_ + lo_frac * (log_max_ - log_min_)),
                       std::exp(log_min_ + hi_frac * (log_max_ - log_min_)),
                       c});
    }
    return out;
}

// ---- Statistics & Amdahl Fit -------------------------------------------

int count_iqr_outliers(const std::vector<double>& values, double k) {
    if (values.size() < 4) return 0;
    const DescriptiveStats s = compute_descriptive_stats(values);
    const double lo = s.q25 - k * s.iqr;
    const double hi = s.q75 + k * s.iqr;
    int count = 0;
    for (double v : values) {
        if (v < lo || v > hi) ++count;
    }
    return count;
}

AmdahlFit fit_amdahl_law(const std::vector<ScalingPoint>& points) {
    AmdahlFit fit;
    if (points.empty()) return fit;

    auto rmse = [&](double s) {
        double sum_sq = 0.0;
        for (const auto& pt : points) {
            if (pt.workers <= 0) continue;
            const double p = static_cast<double>(pt.workers);
            const double pred = 1.0 / (s + (1.0 - s) / p);
            const double err = pt.speedup - pred;
            sum_sq += err * err;
        }
        return std::sqrt(sum_sq / static_cast<double>(points.size()));
    };

    double best_s = 1.0;
    double best_err = rmse(1.0);
    for (int i = 0; i <= 1000; ++i) {
        const double s = static_cast<double>(i) / 1000.0;
        const double e = rmse(s);
        if (e < best_err) {
            best_err = e;
            best_s = s;
        }
    }
    fit.serial_fraction = best_s;
    fit.parallel_fraction = 1.0 - best_s;
    fit.theoretical_max_speedup =
        best_s > 1e-6 ? 1.0 / best_s : std::numeric_limits<double>::infinity();
    fit.rms_error = best_err;
    return fit;
}

// ---- Memory & Footprints -----------------------------------------------

MemorySnapshot read_process_memory() {
    MemorySnapshot snap;
    std::ifstream in("/proc/self/status");
    if (!in) return snap;
    snap.available = true;
    std::string line;
    while (std::getline(in, line)) {
        auto parse_kb = [&](const char* prefix) -> std::uint64_t {
            const std::size_t plen = std::char_traits<char>::length(prefix);
            if (line.compare(0, plen, prefix) != 0) return 0;
            std::istringstream iss(line.substr(plen));
            std::uint64_t kb = 0;
            iss >> kb;
            return kb * 1024ULL;
        };
        if (const auto v = parse_kb("VmRSS:"); v > 0) snap.vm_rss_bytes = v;
        if (const auto v = parse_kb("VmPeak:"); v > 0) snap.vm_peak_bytes = v;
        if (const auto v = parse_kb("VmSize:"); v > 0) snap.vm_size_bytes = v;
    }
    return snap;
}

FootprintReport compute_engine_footprints() {
    FootprintReport rep;
    rep.cell_bytes = sizeof(Cell);
    rep.step_result_bytes = sizeof(StepResult);
    rep.snake_env_bytes = sizeof(SnakeEnv);
    rep.mcts_state_bytes = sizeof(MctsState);
    rep.mcts_root_child_bytes = sizeof(MctsRootChild);
    rep.python_random_bytes = sizeof(PythonRandom);
    rep.replay_transition_bytes = sizeof(ReplayTransition);
    rep.est_mcts_tree_100_sims_bytes =
        100 * (sizeof(MctsRootChild) + 64 + 8 * sizeof(Cell));
    rep.est_replay_100k_bytes =
        100000 * (sizeof(std::int64_t) + sizeof(double)) +
        (262144 * sizeof(double));
    return rep;
}

// ---- Microbenchmarks ---------------------------------------------------

BenchmarkResult bench_rng_draws(std::int64_t draws_per_sample, int warmup,
                                int samples) {
    auto run_once = [&](std::int64_t seed) -> std::uint64_t {
        PythonRandom rng(seed);
        double acc = 0.0;
        for (std::int64_t i = 0; i < draws_per_sample; ++i) {
            acc += rng.random();
        }
        return static_cast<std::uint64_t>(acc * 1e6);
    };
    for (int w = 0; w < warmup; ++w) {
        volatile auto sink = run_once(100 + w);
        (void)sink;
    }
    std::vector<double> us_samples;
    std::uint64_t checksum = 0;
    for (int s = 0; s < samples; ++s) {
        const auto t0 = SteadyClock::now();
        checksum ^= run_once(12345 + s);
        const auto t1 = SteadyClock::now();
        us_samples.push_back(
            std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    return summarize_benchmark("rng_draws", "draws/s", draws_per_sample,
                               warmup, us_samples, checksum);
}

BenchmarkResult bench_env_steps(int width, int height,
                                std::int64_t steps_per_sample, int warmup,
                                int samples) {
    auto run_once = [&](std::int64_t seed_base) -> std::uint64_t {
        std::int64_t done_steps = 0;
        std::uint64_t score_sum = 0;
        std::int64_t seed = seed_base;
        while (done_steps < steps_per_sample) {
            SnakeEnv env(width, height, seed++);
            while (!env.done() && done_steps < steps_per_sample) {
                env.step(GreedyPolicy::act(env));
                ++done_steps;
            }
            score_sum += static_cast<std::uint64_t>(env.score());
        }
        return score_sum;
    };
    for (int w = 0; w < warmup; ++w) {
        volatile auto sink = run_once(500 + w * 10);
        (void)sink;
    }
    std::vector<double> us_samples;
    std::uint64_t checksum = 0;
    for (int s = 0; s < samples; ++s) {
        const auto t0 = SteadyClock::now();
        checksum += run_once(1000 + s * 17);
        const auto t1 = SteadyClock::now();
        us_samples.push_back(
            std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    return summarize_benchmark(
        "env_steps_" + std::to_string(width) + "x" + std::to_string(height),
        "steps/s", steps_per_sample, warmup, us_samples, checksum);
}

BenchmarkResult bench_mcts_searches(int width, int height, int sims,
                                    int workers, int searches_per_sample,
                                    int warmup, int samples) {
    const MctsState state = make_midgame_state(width, height);
    const MctsWalls empty_walls;
    auto run_once = [&]() -> std::uint64_t {
        std::uint64_t act_sum = 0;
        for (int i = 0; i < searches_per_sample; ++i) {
            MCTSPlayer player(sims, 100, 1.0, 31337 + i, workers);
            const int action = player.search(state, empty_walls);
            act_sum += static_cast<std::uint64_t>(action);
        }
        return act_sum;
    };
    for (int w = 0; w < warmup; ++w) {
        volatile auto sink = run_once();
        (void)sink;
    }
    std::vector<double> us_samples;
    std::uint64_t checksum = 0;
    for (int s = 0; s < samples; ++s) {
        const auto t0 = SteadyClock::now();
        checksum += run_once();
        const auto t1 = SteadyClock::now();
        us_samples.push_back(
            std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    return summarize_benchmark(
        "mcts_s" + std::to_string(sims) + "_w" + std::to_string(workers),
        "searches/s", searches_per_sample, warmup, us_samples, checksum);
}

BenchmarkResult bench_replay_ops(int capacity, int ops_per_sample, int warmup,
                                 int samples) {
    auto run_once = [&](std::int64_t seed) -> std::uint64_t {
        PrioritizedReplayBuffer buf(capacity, 0.6, 1e-6);
        PythonRandom rng(seed);
        const int preload = std::min(capacity, 256);
        for (int i = 0; i < preload; ++i) buf.add(i);
        std::vector<double> draws(16);
        std::uint64_t acc = 0;
        for (int op = 0; op < ops_per_sample; ++op) {
            buf.add(preload + op);
            for (double& d : draws) d = rng.random();
            const ReplaySample s = buf.sample_with_draws(draws, 0.4);
            acc += static_cast<std::uint64_t>(s.transition_ids.front());
        }
        return acc;
    };
    for (int w = 0; w < warmup; ++w) {
        volatile auto sink = run_once(77 + w);
        (void)sink;
    }
    std::vector<double> us_samples;
    std::uint64_t checksum = 0;
    for (int s = 0; s < samples; ++s) {
        const auto t0 = SteadyClock::now();
        checksum ^= run_once(900 + s);
        const auto t1 = SteadyClock::now();
        us_samples.push_back(
            std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    return summarize_benchmark("replay_add_sample16", "ops/s", ops_per_sample,
                               warmup, us_samples, checksum);
}

std::vector<ScalingPoint> measure_mcts_scaling(
    int width, int height, int sims, const std::vector<int>& worker_counts,
    int searches_per_point) {
    std::vector<ScalingPoint> pts;
    double base_ms = 0.0;
    for (int w : worker_counts) {
        const BenchmarkResult b =
            bench_mcts_searches(width, height, sims, w, searches_per_point,
                                /*warmup=*/1, /*samples=*/3);
        const double mean_ms =
            (b.latency_us_stats.mean / 1000.0) /
            static_cast<double>(std::max(1, searches_per_point));
        if (pts.empty()) base_ms = mean_ms;
        ScalingPoint sp;
        sp.workers = w;
        sp.sims = sims;
        sp.mean_ms = mean_ms;
        sp.speedup = mean_ms > 0.0 ? base_ms / mean_ms : 1.0;
        sp.efficiency = w > 0 ? sp.speedup / static_cast<double>(w) : 0.0;
        sp.searches_per_second = b.ops_per_second;
        pts.push_back(sp);
    }
    return pts;
}

std::vector<RegressionEntry> compare_benchmarks(
    const std::vector<BenchmarkResult>& baseline,
    const std::vector<BenchmarkResult>& current,
    double regression_threshold_pct) {
    std::vector<RegressionEntry> out;
    for (const auto& cur : current) {
        for (const auto& base : baseline) {
            if (cur.name != base.name || base.ops_per_second <= 0.0) continue;
            RegressionEntry e;
            e.name = cur.name;
            e.baseline_ops_s = base.ops_per_second;
            e.current_ops_s = cur.ops_per_second;
            e.ratio = cur.ops_per_second / base.ops_per_second;
            e.delta_pct = (e.ratio - 1.0) * 100.0;
            e.regressed = e.delta_pct < -regression_threshold_pct;
            e.improved = e.delta_pct > regression_threshold_pct;
            out.push_back(std::move(e));
            break;
        }
    }
    return out;
}

// ---- Exporters ---------------------------------------------------------

std::string profiler_report_to_json(
    const std::vector<BenchmarkResult>& benches,
    const std::vector<ScalingPoint>& scaling,
    const AmdahlFit& fit,
    const FootprintReport& footprints,
    const MemorySnapshot& mem) {
    JsonWriter jw(true, 2);
    jw.begin_object();
    jw.key("benchmarks").begin_array();
    for (const auto& b : benches) {
        jw.begin_object()
            .kv_string("name", b.name)
            .kv_string("unit", b.unit)
            .kv_int("ops_per_sample", b.ops_per_sample)
            .kv_int("samples", b.samples)
            .kv_double("mean_us", b.latency_us_stats.mean, 3)
            .kv_double("p95_us", b.latency_us_stats.p95, 3)
            .kv_double("ops_per_second", b.ops_per_second, 2)
            .kv_double("ci_low_ops_s", b.ops_per_second_ci_low, 2)
            .kv_double("ci_high_ops_s", b.ops_per_second_ci_high, 2)
            .kv_int("outliers", b.outlier_count)
            .kv_uint("checksum", b.checksum)
            .end_object();
    }
    jw.end_array();

    jw.key("scaling").begin_array();
    for (const auto& s : scaling) {
        jw.begin_object()
            .kv_int("workers", s.workers)
            .kv_int("sims", s.sims)
            .kv_double("mean_ms", s.mean_ms, 4)
            .kv_double("speedup", s.speedup, 4)
            .kv_double("efficiency", s.efficiency, 4)
            .kv_double("searches_per_second", s.searches_per_second, 3)
            .end_object();
    }
    jw.end_array();

    jw.key("amdahl_fit")
        .begin_object()
        .kv_double("serial_fraction", fit.serial_fraction, 4)
        .kv_double("parallel_fraction", fit.parallel_fraction, 4)
        .kv_double("theoretical_max_speedup", fit.theoretical_max_speedup, 3)
        .kv_double("rms_error", fit.rms_error, 5)
        .end_object();

    jw.key("footprints")
        .begin_object()
        .kv_uint("cell_bytes", footprints.cell_bytes)
        .kv_uint("step_result_bytes", footprints.step_result_bytes)
        .kv_uint("snake_env_bytes", footprints.snake_env_bytes)
        .kv_uint("mcts_state_bytes", footprints.mcts_state_bytes)
        .kv_uint("python_random_bytes", footprints.python_random_bytes)
        .kv_uint("est_mcts_tree_100_sims_bytes",
                 footprints.est_mcts_tree_100_sims_bytes)
        .kv_uint("est_replay_100k_bytes", footprints.est_replay_100k_bytes)
        .end_object();

    jw.key("memory")
        .begin_object()
        .kv_bool("available", mem.available)
        .kv_uint("vm_rss_bytes", mem.vm_rss_bytes)
        .kv_uint("vm_peak_bytes", mem.vm_peak_bytes)
        .kv_uint("vm_size_bytes", mem.vm_size_bytes)
        .end_object();
    jw.end_object();
    return jw.str();
}

std::string benchmarks_to_csv(const std::vector<BenchmarkResult>& benches) {
    CsvWriter cw;
    cw.header({"name", "unit", "ops_per_sample", "samples", "mean_us",
               "p95_us", "ops_per_second", "outliers", "checksum"});
    for (const auto& b : benches) {
        cw.row({b.name, b.unit, std::to_string(b.ops_per_sample),
                std::to_string(b.samples),
                fmt_num(b.latency_us_stats.mean, 3),
                fmt_num(b.latency_us_stats.p95, 3),
                fmt_num(b.ops_per_second, 2),
                std::to_string(b.outlier_count),
                std::to_string(b.checksum)});
    }
    return cw.str();
}

std::string scaling_to_csv(const std::vector<ScalingPoint>& scaling) {
    CsvWriter cw;
    cw.header({"workers", "sims", "mean_ms", "speedup", "efficiency",
               "searches_per_second"});
    for (const auto& s : scaling) {
        cw.row({std::to_string(s.workers), std::to_string(s.sims),
                fmt_num(s.mean_ms, 4), fmt_num(s.speedup, 4),
                fmt_num(s.efficiency, 4),
                fmt_num(s.searches_per_second, 3)});
    }
    return cw.str();
}

}  // namespace narcade
