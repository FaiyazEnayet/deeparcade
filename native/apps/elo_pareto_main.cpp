// elo_pareto_main: CLI entrypoint for the compute-budget Elo/ms Pareto study.
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "narcade/elo_pareto.hpp"

namespace {

void write_file(const std::string& path, const std::string& content) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("cannot write file: " + path);
    }
    out << content;
}

void print_usage() {
    std::cout
        << "Usage: narcade_elo_pareto [options]\n"
        << "  --board WxH          board dimensions (default 12x12)\n"
        << "  --episodes N         paired episodes per arm (default 16)\n"
        << "  --seed0 N            starting episode seed (default 9000)\n"
        << "  --budgets MS,...     CPU-ms deadlines for MCTS (default 0.1,0.25,0.5,1.0,2.0,5.0)\n"
        << "  --max-sims N         simulation cap for budgeted MCTS (default 256)\n"
        << "  --chunk-sims N       simulations per deadline chunk (default 2)\n"
        << "  --mcts-workers N     batch-parallel workers for MCTS (default 1)\n"
        << "  --bootstrap N        Bradley-Terry bootstrap resamples (default 400)\n"
        << "  --stats-seed N       bootstrap RNG seed (default 20261229)\n"
        << "  --qtable PATH        path to runs/qtable.json\n"
        << "  --dqn PATH           path to runs/dqn_weights.json\n"
        << "  --out-json PATH      write deterministic JSON report\n"
        << "  --out-md PATH        write Markdown summary report\n"
        << "  --markdown           print Markdown summary to stdout\n"
        << "  --deterministic-only ignore wall-clock deadline (for CI determinism checks)\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        narcade::ParetoConfig cfg;
        std::string qtable_path;
        std::string dqn_path;
        std::string out_json;
        std::string out_md;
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
            } else if (arg == "--board") {
                const std::string spec = next("--board");
                const auto x = spec.find('x');
                if (x == std::string::npos) {
                    throw std::invalid_argument("board must be WxH");
                }
                cfg.width = std::stoi(spec.substr(0, x));
                cfg.height = std::stoi(spec.substr(x + 1));
            } else if (arg == "--episodes") {
                cfg.episodes_per_pair = std::stoi(next("--episodes"));
            } else if (arg == "--seed0") {
                cfg.seed0 = std::stoll(next("--seed0"));
            } else if (arg == "--budgets") {
                cfg.budgets_ms = narcade::parse_pareto_budgets(next("--budgets"));
            } else if (arg == "--max-sims") {
                cfg.mcts_max_sims = std::stoi(next("--max-sims"));
            } else if (arg == "--chunk-sims") {
                cfg.mcts_chunk_sims = std::stoi(next("--chunk-sims"));
            } else if (arg == "--mcts-workers") {
                cfg.mcts_workers = std::stoi(next("--mcts-workers"));
            } else if (arg == "--bootstrap") {
                cfg.bootstrap_resamples = std::stoi(next("--bootstrap"));
            } else if (arg == "--stats-seed") {
                cfg.stats_seed = std::stoll(next("--stats-seed"));
            } else if (arg == "--qtable") {
                qtable_path = next("--qtable");
            } else if (arg == "--dqn") {
                dqn_path = next("--dqn");
            } else if (arg == "--out-json") {
                out_json = next("--out-json");
            } else if (arg == "--out-md") {
                out_md = next("--out-md");
            } else if (arg == "--markdown") {
                print_md = true;
            } else if (arg == "--deterministic-only") {
                cfg.deterministic_only = true;
            } else {
                throw std::invalid_argument("unknown argument: " + arg);
            }
        }

        narcade::QTablePolicy::Table qtable;
        const narcade::QTablePolicy::Table* qptr = nullptr;
        if (!qtable_path.empty()) {
            qtable = narcade::load_qtable_json(qtable_path);
            qptr = &qtable;
        }

        narcade::DqnWeights dqn_weights;
        const narcade::DqnWeights* dptr = nullptr;
        if (!dqn_path.empty()) {
            dqn_weights = narcade::load_dqn_weights(dqn_path);
            dptr = &dqn_weights;
        }

        const auto specs = narcade::build_default_pareto_arms(
            cfg, qptr != nullptr, dptr != nullptr);
        const narcade::ParetoStudyResult result =
            narcade::run_elo_pareto_study(cfg, specs, qptr, dptr);

        if (!out_json.empty()) {
            write_file(out_json, narcade::pareto_study_to_json(result));
        }
        const std::string md = narcade::pareto_study_to_markdown(result);
        if (!out_md.empty()) {
            write_file(out_md, md);
        }
        if (print_md || (out_json.empty() && out_md.empty())) {
            std::cout << md;
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
