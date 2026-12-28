// sweep_main: CLI entrypoint for native MCTS hyperparameter sweeps and
// multi-algorithm tabular RL comparisons.
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "narcade/experiment_runner.hpp"
#include "narcade/tabular_trainer.hpp"

namespace {

void write_file(const std::string& path, const std::string& content) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write file: " + path);
    out << content;
}

void print_usage() {
    std::cout
        << "Usage: narcade_sweep [options]\n"
        << "  --mode NAME        mcts | tabular (default mcts)\n"
        << "  --board WxH        board dimensions (default 10x10)\n"
        << "  --episodes N       episodes per config (default 10)\n"
        << "  --seed0 N          starting seed (default 5000)\n"
        << "  --out-json PATH    write JSON report\n"
        << "  --out-csv PATH     write CSV summary\n"
        << "  --markdown         print Markdown table\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string mode = "mcts";
        int width = 10;
        int height = 10;
        int episodes = 10;
        std::int64_t seed0 = 5000;
        std::string out_json;
        std::string out_csv;
        bool print_md = false;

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
            } else if (arg == "--mode") {
                mode = next("--mode");
            } else if (arg == "--board") {
                const std::string spec = next("--board");
                const auto x = spec.find('x');
                if (x == std::string::npos) {
                    throw std::invalid_argument("board must be WxH");
                }
                width = std::stoi(spec.substr(0, x));
                height = std::stoi(spec.substr(x + 1));
            } else if (arg == "--episodes") {
                episodes = std::stoi(next("--episodes"));
            } else if (arg == "--seed0") {
                seed0 = std::stoll(next("--seed0"));
            } else if (arg == "--out-json") {
                out_json = next("--out-json");
            } else if (arg == "--out-csv") {
                out_csv = next("--out-csv");
            } else if (arg == "--markdown") {
                print_md = true;
            } else {
                throw std::invalid_argument("unknown argument: " + arg);
            }
        }

        if (mode == "mcts") {
            std::vector<std::int64_t> seeds;
            for (int i = 0; i < episodes; ++i) seeds.push_back(seed0 + i);
            const std::vector<narcade::MctsSweepPoint> grid = {
                {"s20_r40_c1.0_w1", 20, 40, 1.0, 1},
                {"s40_r60_c1.0_w1", 40, 60, 1.0, 1},
                {"s40_r60_c1.4_w2", 40, 60, 1.4, 2},
                {"s60_r80_c1.0_w2", 60, 80, 1.0, 2},
            };
            const auto rep =
                narcade::run_mcts_sweep(width, height, seeds, grid, 31337);
            if (!out_json.empty()) {
                write_file(out_json, narcade::sweep_report_to_json(rep));
            }
            if (!out_csv.empty()) {
                write_file(out_csv, narcade::sweep_report_to_csv(rep));
            }
            if (print_md || (out_json.empty() && out_csv.empty())) {
                std::cout << narcade::sweep_report_to_markdown(rep);
            }
        } else if (mode == "tabular") {
            narcade::TabularTrainConfig cfg;
            cfg.width = width;
            cfg.height = height;
            cfg.episodes = episodes;
            cfg.seed = seed0;
            cfg.eval_every = std::max(1, episodes / 4);
            cfg.eval_episodes = 8;
            const auto results = narcade::compare_tabular_algorithms(cfg);
            const std::string csv = narcade::tabular_comparison_to_csv(results);
            if (!out_csv.empty()) write_file(out_csv, csv);
            if (!out_json.empty()) {
                write_file(out_json,
                           narcade::tabular_result_to_json(results.front()));
            }
            std::cout << csv;
        } else {
            throw std::invalid_argument("unknown mode: " + mode);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
