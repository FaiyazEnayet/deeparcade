// profile_main: CLI entrypoint for the native benchmark and scaling profiler.
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "narcade/profiler.hpp"

namespace {

void write_file(const std::string& path, const std::string& content) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write file: " + path);
    out << content;
}

void print_usage() {
    std::cout
        << "Usage: narcade_profiler [options]\n"
        << "  --suite NAME       smoke | full | scaling (default smoke)\n"
        << "  --warmup N         warmup iterations (default 1)\n"
        << "  --samples N        timed samples per benchmark (default 3)\n"
        << "  --sims N           MCTS simulations for scaling (default 40)\n"
        << "  --out-json PATH    write JSON report\n"
        << "  --out-csv PATH     write benchmark CSV\n"
        << "  --out-scaling PATH write scaling CSV\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string suite = "smoke";
        int warmup = 1;
        int samples = 3;
        int sims = 40;
        std::string out_json;
        std::string out_csv;
        std::string out_scaling;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next = [&](const char* flag) -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument(
                        std::string("missing value for ") + flag);
                }
                return argv[++i];
            };
            if (arg == "--help" || arg == "-h") {
                print_usage();
                return 0;
            } else if (arg == "--suite") {
                suite = next("--suite");
            } else if (arg == "--warmup") {
                warmup = std::stoi(next("--warmup"));
            } else if (arg == "--samples") {
                samples = std::stoi(next("--samples"));
            } else if (arg == "--sims") {
                sims = std::stoi(next("--sims"));
            } else if (arg == "--out-json") {
                out_json = next("--out-json");
            } else if (arg == "--out-csv") {
                out_csv = next("--out-csv");
            } else if (arg == "--out-scaling") {
                out_scaling = next("--out-scaling");
            } else {
                throw std::invalid_argument("unknown argument: " + arg);
            }
        }

        std::vector<narcade::BenchmarkResult> benches;
        std::vector<narcade::ScalingPoint> scaling;

        if (suite == "smoke") {
            benches.push_back(narcade::bench_rng_draws(10000, warmup, samples));
            benches.push_back(
                narcade::bench_env_steps(12, 12, 2000, warmup, samples));
            benches.push_back(
                narcade::bench_mcts_searches(12, 12, 20, 1, 2, warmup, samples));
            benches.push_back(
                narcade::bench_replay_ops(1024, 500, warmup, samples));
            scaling = narcade::measure_mcts_scaling(12, 12, 20, {1, 2}, 2);
        } else if (suite == "full") {
            benches.push_back(
                narcade::bench_rng_draws(100000, warmup, samples));
            benches.push_back(
                narcade::bench_env_steps(8, 8, 20000, warmup, samples));
            benches.push_back(
                narcade::bench_env_steps(12, 12, 20000, warmup, samples));
            benches.push_back(
                narcade::bench_env_steps(20, 20, 20000, warmup, samples));
            benches.push_back(narcade::bench_mcts_searches(12, 12, sims, 1, 5,
                                                           warmup, samples));
            benches.push_back(
                narcade::bench_replay_ops(4096, 2000, warmup, samples));
            scaling =
                narcade::measure_mcts_scaling(12, 12, sims, {1, 2, 4}, 5);
        } else if (suite == "scaling") {
            scaling =
                narcade::measure_mcts_scaling(12, 12, sims, {1, 2, 4, 8}, 5);
        } else {
            throw std::invalid_argument("unknown suite: " + suite);
        }

        const auto fit = narcade::fit_amdahl_law(scaling);
        const auto footprints = narcade::compute_engine_footprints();
        const auto mem = narcade::read_process_memory();

        const std::string json = narcade::profiler_report_to_json(
            benches, scaling, fit, footprints, mem);
        if (!out_json.empty()) write_file(out_json, json);
        if (!out_csv.empty()) {
            write_file(out_csv, narcade::benchmarks_to_csv(benches));
        }
        if (!out_scaling.empty()) {
            write_file(out_scaling, narcade::scaling_to_csv(scaling));
        }
        if (out_json.empty()) std::cout << json << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
