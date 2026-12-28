// arena_main: CLI entrypoint for the native multi-format agent arena.
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "narcade/arena.hpp"

namespace {

void write_file(const std::string& path, const std::string& content) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write file: " + path);
    out << content;
}

void print_usage() {
    std::cout
        << "Usage: narcade_arena [options]\n"
        << "  --format NAME      round-robin | swiss | elimination\n"
        << "  --rounds N         number of rounds (default 2)\n"
        << "  --games N          paired games per match (default 4)\n"
        << "  --board WxH        board dimensions (default 12x12)\n"
        << "  --seed0 N          starting episode seed (default 7000)\n"
        << "  --mcts-sims N      default MCTS simulations (default 40)\n"
        << "  --mcts-workers N   default MCTS batch workers (default 1)\n"
        << "  --qtable PATH      path to runs/qtable.json\n"
        << "  --dqn PATH         path to runs/dqn_weights.json\n"
        << "  --out-json PATH    write JSON report\n"
        << "  --out-csv PATH     write standings CSV\n"
        << "  --out-pairs PATH   write pairwise comparisons CSV\n"
        << "  --markdown         print Markdown leaderboard table\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        narcade::ArenaConfig cfg;
        std::string qtable_path;
        std::string dqn_path;
        std::string out_json;
        std::string out_csv;
        std::string out_pairs;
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
            } else if (arg == "--format") {
                cfg.format = narcade::parse_arena_format(next("--format"));
            } else if (arg == "--rounds") {
                cfg.rounds = std::stoi(next("--rounds"));
            } else if (arg == "--games") {
                cfg.games_per_match = std::stoi(next("--games"));
            } else if (arg == "--board") {
                const std::string spec = next("--board");
                const auto x = spec.find('x');
                if (x == std::string::npos) {
                    throw std::invalid_argument("board must be WxH");
                }
                cfg.width = std::stoi(spec.substr(0, x));
                cfg.height = std::stoi(spec.substr(x + 1));
            } else if (arg == "--seed0") {
                cfg.seed0 = std::stoll(next("--seed0"));
            } else if (arg == "--mcts-sims") {
                cfg.mcts_sims = std::stoi(next("--mcts-sims"));
            } else if (arg == "--mcts-workers") {
                cfg.mcts_workers = std::stoi(next("--mcts-workers"));
            } else if (arg == "--qtable") {
                qtable_path = next("--qtable");
            } else if (arg == "--dqn") {
                dqn_path = next("--dqn");
            } else if (arg == "--out-json") {
                out_json = next("--out-json");
            } else if (arg == "--out-csv") {
                out_csv = next("--out-csv");
            } else if (arg == "--out-pairs") {
                out_pairs = next("--out-pairs");
            } else if (arg == "--markdown") {
                print_md = true;
            } else {
                throw std::invalid_argument("unknown argument: " + arg);
            }
        }

        std::vector<narcade::AgentSpec> specs = {
            {"random", "random", 0, 0, 999},
            {"greedy", "greedy", 0, 0, 0},
        };
        narcade::QTablePolicy::Table qtable;
        const narcade::QTablePolicy::Table* qptr = nullptr;
        if (!qtable_path.empty()) {
            qtable = narcade::load_qtable_json(qtable_path);
            qptr = &qtable;
            specs.push_back({"rookie", "rookie", 0, 0, 0});
        }
        narcade::DqnWeights dqn_weights;
        const narcade::DqnWeights* dptr = nullptr;
        if (!dqn_path.empty()) {
            dqn_weights = narcade::load_dqn_weights(dqn_path);
            dptr = &dqn_weights;
            specs.push_back({"pro", "pro", 0, 0, 0});
        }
        specs.push_back(
            {"grandmaster", "grandmaster", cfg.mcts_sims, cfg.mcts_workers, 31337});

        const narcade::ArenaResult result =
            narcade::run_arena(specs, cfg, qptr, dptr);

        if (!out_json.empty()) {
            write_file(out_json, narcade::arena_result_to_json(result));
        }
        if (!out_csv.empty()) {
            write_file(out_csv, narcade::arena_standings_to_csv(result));
        }
        if (!out_pairs.empty()) {
            write_file(out_pairs, narcade::arena_comparisons_to_csv(result));
        }

        if (print_md || (out_json.empty() && out_csv.empty())) {
            std::cout << narcade::arena_result_to_markdown(result);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
