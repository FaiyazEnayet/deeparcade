#include "narcade/selfplay.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "narcade/diagnostics.hpp"
#include "narcade/snake.hpp"
#include "narcade/tournament.hpp"

namespace narcade {

namespace {

std::string fmt_d(double v, int prec = 3) {
    if (!std::isfinite(v)) return "0";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

}  // namespace

std::vector<CurriculumStage> default_board_curriculum() {
    return {
        {"stage1_6x6", 6, 6, 1.0, 0.25, 10},
        {"stage2_8x8", 8, 8, 2.0, 0.40, 10},
        {"stage3_10x10", 10, 10, 3.0, 0.50, 10},
        {"stage4_12x12", 12, 12, 4.0, 0.60, 10},
    };
}

CurriculumReport evaluate_curriculum(
    const std::string& agent_name,
    const QTablePolicy::Table& q_table,
    const std::vector<CurriculumStage>& stages,
    std::int64_t seed0,
    bool stop_on_fail) {
    CurriculumReport rep;
    rep.agent_name = agent_name;
    QTablePolicy policy(q_table);

    for (std::size_t si = 0; si < stages.size(); ++si) {
        const auto& st = stages[si];
        StageEvaluation ev;
        ev.stage = st;
        std::vector<double> scores;
        std::vector<double> steps;
        scores.reserve(static_cast<std::size_t>(st.eval_episodes));
        steps.reserve(static_cast<std::size_t>(st.eval_episodes));
        int survived_50 = 0;

        for (int e = 0; e < st.eval_episodes; ++e) {
            SnakeEnv env(st.width, st.height,
                         seed0 + static_cast<std::int64_t>(si) * 1000 + e);
            StepResult last;
            while (!env.done()) {
                last = env.step(policy.act(env));
            }
            scores.push_back(static_cast<double>(env.score()));
            steps.push_back(static_cast<double>(env.steps()));
            if (env.steps() >= 50) ++survived_50;
            if (last.reason.has_value() && *last.reason == "win") {
                ++ev.board_wins;
            }
        }
        ev.score_stats = compute_descriptive_stats(scores);
        ev.step_stats = compute_descriptive_stats(steps);
        ev.survival_rate_50 =
            st.eval_episodes > 0
                ? static_cast<double>(survived_50) /
                      static_cast<double>(st.eval_episodes)
                : 0.0;
        ev.promoted = ev.score_stats.mean >= st.promote_mean_score &&
                      ev.survival_rate_50 >= st.promote_survival_50;
        if (ev.promoted) {
            rep.highest_stage_passed = static_cast<int>(si);
        }
        rep.evaluations.push_back(ev);
        if (!ev.promoted && stop_on_fail) break;
    }

    rep.completed_all_stages =
        !stages.empty() &&
        rep.highest_stage_passed == static_cast<int>(stages.size()) - 1;
    return rep;
}

// ---- SelfPlayLeague ----------------------------------------------------

SelfPlayLeague::SelfPlayLeague(double elo_k, double initial_elo)
    : elo_k_(elo_k), initial_elo_(initial_elo) {}

std::size_t SelfPlayLeague::add_member(const std::string& id, int generation,
                                       QTablePolicy::Table q_table) {
    if (q_table.size() != 32) {
        throw std::invalid_argument("league Q-table must have 32 rows");
    }
    LeagueMember m;
    m.id = id;
    m.generation = generation;
    m.q_table = std::move(q_table);
    m.elo = initial_elo_;
    m.glicko2 = Glicko2Rating{1500.0, 350.0, 0.06};
    members_.push_back(std::move(m));
    return members_.size() - 1;
}

std::size_t SelfPlayLeague::matchmake_closest_elo(
    std::size_t member_idx) const {
    if (members_.size() < 2 || member_idx >= members_.size()) {
        throw std::invalid_argument("invalid matchmake request");
    }
    const double target = members_[member_idx].elo;
    std::size_t best = member_idx == 0 ? 1 : 0;
    double best_gap = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < members_.size(); ++i) {
        if (i == member_idx) continue;
        const double gap = std::abs(members_[i].elo - target);
        if (gap < best_gap) {
            best_gap = gap;
            best = i;
        }
    }
    return best;
}

void SelfPlayLeague::run_rounds(int rounds, int games_per_pair, int width,
                                int height, std::int64_t seed0) {
    if (members_.size() < 2 || rounds < 1 || games_per_pair < 1) {
        throw std::invalid_argument("invalid league run arguments");
    }

    std::int64_t next_seed = seed0;
    for (int r = 0; r < rounds; ++r) {
        std::vector<std::vector<Glicko2Match>> glog(members_.size());
        for (std::size_t i = 0; i < members_.size(); ++i) {
            QTablePolicy pi(members_[i].q_table);
            for (std::size_t j = i + 1; j < members_.size(); ++j) {
                QTablePolicy pj(members_[j].q_table);
                for (int g = 0; g < games_per_pair; ++g) {
                    const std::int64_t seed = next_seed++;
                    SnakeEnv ea(width, height, seed);
                    while (!ea.done()) ea.step(pi.act(ea));
                    SnakeEnv eb(width, height, seed);
                    while (!eb.done()) eb.step(pj.act(eb));

                    history_.push_back({r, i, j, ea.score(), eb.score(), seed});
                    const double sa = match_result(ea.score(), eb.score());
                    const double sb = 1.0 - sa;
                    if (sa == 1.0) {
                        ++members_[i].wins;
                        ++members_[j].losses;
                    } else if (sa == 0.5) {
                        ++members_[i].draws;
                        ++members_[j].draws;
                    } else {
                        ++members_[j].wins;
                        ++members_[i].losses;
                    }
                    const double exp_a =
                        elo_expected(members_[i].elo, members_[j].elo);
                    members_[i].elo += elo_k_ * (sa - exp_a);
                    members_[j].elo += elo_k_ * (sb - (1.0 - exp_a));
                    glog[i].push_back({members_[j].glicko2.rating,
                                       members_[j].glicko2.rd, sa});
                    glog[j].push_back({members_[i].glicko2.rating,
                                       members_[i].glicko2.rd, sb});
                }
            }
        }
        for (std::size_t i = 0; i < members_.size(); ++i) {
            members_[i].glicko2 = glicko2_update(members_[i].glicko2, glog[i]);
        }
    }
}

std::vector<std::size_t> SelfPlayLeague::ranked_indices() const {
    std::vector<std::size_t> order(members_.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) {
                         if (members_[a].elo != members_[b].elo) {
                             return members_[a].elo > members_[b].elo;
                         }
                         return members_[a].generation > members_[b].generation;
                     });
    return order;
}

std::string SelfPlayLeague::to_json() const {
    JsonWriter jw(true, 2);
    jw.begin_object().kv_uint("members", members_.size())
        .kv_uint("matches_played", history_.size());
    jw.key("standings").begin_array();
    const auto order = ranked_indices();
    for (std::size_t r = 0; r < order.size(); ++r) {
        const auto& m = members_[order[r]];
        jw.begin_object()
            .kv_uint("rank", r + 1)
            .kv_string("id", m.id)
            .kv_int("generation", m.generation)
            .kv_double("elo", m.elo, 2)
            .kv_double("glicko2_rating", m.glicko2.rating, 2)
            .kv_double("glicko2_rd", m.glicko2.rd, 2)
            .kv_int("wins", m.wins)
            .kv_int("draws", m.draws)
            .kv_int("losses", m.losses)
            .end_object();
    }
    jw.end_array().end_object();
    return jw.str();
}

std::string SelfPlayLeague::to_csv() const {
    CsvWriter cw;
    cw.header({"rank", "id", "generation", "elo", "glicko2_rating",
               "glicko2_rd", "wins", "draws", "losses"});
    const auto order = ranked_indices();
    for (std::size_t r = 0; r < order.size(); ++r) {
        const auto& m = members_[order[r]];
        cw.row({std::to_string(r + 1), m.id, std::to_string(m.generation),
                fmt_d(m.elo, 2), fmt_d(m.glicko2.rating, 2),
                fmt_d(m.glicko2.rd, 2), std::to_string(m.wins),
                std::to_string(m.draws), std::to_string(m.losses)});
    }
    return cw.str();
}

// ---- Q-table JSON round-trip -------------------------------------------

std::string qtable_to_json(const QTablePolicy::Table& table, int precision) {
    if (table.size() != 32) {
        throw std::invalid_argument("qtable_to_json expects 32 rows");
    }
    JsonWriter jw(true, 2);
    jw.begin_array();
    for (const auto& row : table) {
        if (row.size() != 3) {
            throw std::invalid_argument("qtable_to_json expects 3 columns");
        }
        jw.begin_array()
            .double_value(row[0], precision)
            .double_value(row[1], precision)
            .double_value(row[2], precision)
            .end_array();
    }
    jw.end_array();
    return jw.str();
}

QTablePolicy::Table qtable_from_json(const std::string& json_text) {
    std::vector<double> nums;
    nums.reserve(96);
    const char* p = json_text.c_str();
    while (*p) {
        const char c = *p;
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.') {
            char* end = nullptr;
            const double v = std::strtod(p, &end);
            if (end == p) {
                ++p;
                continue;
            }
            nums.push_back(v);
            p = end;
        } else {
            ++p;
        }
    }
    if (nums.size() != 96) {
        throw std::runtime_error("qtable_from_json expected 96 numbers");
    }
    QTablePolicy::Table table(32, std::vector<double>(3, 0.0));
    for (std::size_t s = 0; s < 32; ++s) {
        for (std::size_t a = 0; a < 3; ++a) {
            table[s][a] = nums[s * 3 + a];
        }
    }
    return table;
}

std::string curriculum_report_to_json(const CurriculumReport& report) {
    JsonWriter jw(true, 2);
    jw.begin_object()
        .kv_string("agent_name", report.agent_name)
        .kv_int("highest_stage_passed", report.highest_stage_passed)
        .kv_bool("completed_all_stages", report.completed_all_stages);
    jw.key("evaluations").begin_array();
    for (const auto& e : report.evaluations) {
        jw.begin_object()
            .kv_string("stage", e.stage.name)
            .kv_int("width", e.stage.width)
            .kv_int("height", e.stage.height)
            .kv_double("mean_score", e.score_stats.mean, 3)
            .kv_double("mean_steps", e.step_stats.mean, 2)
            .kv_double("survival_rate_50", e.survival_rate_50, 4)
            .kv_int("board_wins", e.board_wins)
            .kv_bool("promoted", e.promoted)
            .end_object();
    }
    jw.end_array().end_object();
    return jw.str();
}

std::string curriculum_report_to_markdown(const CurriculumReport& report) {
    std::ostringstream out;
    out << "| Stage | Board | Mean Score | Surv@50 | Promoted |\n";
    out << "| --- | --- | ---: | ---: | :---: |\n";
    for (const auto& e : report.evaluations) {
        out << "| " << e.stage.name << " | " << e.stage.width << "x"
            << e.stage.height << " | " << fmt_d(e.score_stats.mean, 2) << " | "
            << fmt_d(e.survival_rate_50 * 100.0, 1) << "% | "
            << (e.promoted ? "yes" : "no") << " |\n";
    }
    return out.str();
}

}  // namespace narcade
