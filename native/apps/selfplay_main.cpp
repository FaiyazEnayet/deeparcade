// selfplay_main: CLI entrypoint to train a multi-generation tabular league
// and evaluate the top agent across the board-size curriculum.
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "narcade/selfplay.hpp"
#include "narcade/tabular_trainer.hpp"

int main(int argc, char** argv) {
    try {
        int episodes = 40;
        int rounds = 2;
        int width = 10;
        int height = 10;
        std::string out_qtable;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next = [&](const char* flag) -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument(
                        std::string("missing value for ") + flag);
                }
                return argv[++i];
            };
            if (arg == "--episodes") episodes = std::stoi(next("--episodes"));
            else if (arg == "--rounds") rounds = std::stoi(next("--rounds"));
            else if (arg == "--size") {
                width = height = std::stoi(next("--size"));
            } else if (arg == "--out-qtable") {
                out_qtable = next("--out-qtable");
            }
        }

        narcade::TabularTrainConfig cfg;
        cfg.width = width;
        cfg.height = height;
        cfg.episodes = episodes;
        cfg.eval_every = episodes;
        cfg.eval_episodes = 5;

        const auto results = narcade::compare_tabular_algorithms(cfg);
        narcade::SelfPlayLeague league;
        for (std::size_t i = 0; i < results.size(); ++i) {
            league.add_member(
                narcade::tabular_algorithm_name(results[i].config.algorithm),
                static_cast<int>(i + 1), results[i].q_table);
        }
        league.run_rounds(rounds, 2, width, height, 9000);
        std::cout << league.to_csv();

        const auto top_idx = league.ranked_indices().front();
        const auto& top = league.members()[top_idx];
        const auto crep = narcade::evaluate_curriculum(
            top.id, top.q_table, narcade::default_board_curriculum(), 8000,
            false);
        std::cout << "\n" << narcade::curriculum_report_to_markdown(crep);

        if (!out_qtable.empty()) {
            std::ofstream out(out_qtable);
            if (!out) throw std::runtime_error("cannot write " + out_qtable);
            out << narcade::qtable_to_json(top.q_table, 6);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
