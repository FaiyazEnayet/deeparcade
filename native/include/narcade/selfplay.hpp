// Self-play league and curriculum evaluator: manages versioned Q-table
// policy snapshots, closest-Elo matchmaking, multi-stage board curriculum
// promotion gates, and dependency-free 32x3 JSON Q-table serialization.
#ifndef NARCADE_SELFPLAY_HPP
#define NARCADE_SELFPLAY_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "narcade/policies.hpp"
#include "narcade/statistics.hpp"

namespace narcade {

struct CurriculumStage {
    std::string name;
    int width = 8;
    int height = 8;
    double promote_mean_score = 1.0;
    double promote_survival_50 = 0.5;
    int eval_episodes = 8;
};

struct StageEvaluation {
    CurriculumStage stage;
    DescriptiveStats score_stats;
    DescriptiveStats step_stats;
    double survival_rate_50 = 0.0;
    int board_wins = 0;
    bool promoted = false;
};

struct CurriculumReport {
    std::string agent_name;
    int highest_stage_passed = -1;
    bool completed_all_stages = false;
    std::vector<StageEvaluation> evaluations;
};

// Default 4-stage board-size curriculum (6x6 -> 8x8 -> 10x10 -> 12x12).
std::vector<CurriculumStage> default_board_curriculum();

// Evaluate a Q-table policy across ordered curriculum stages. Stops at the
// first stage not cleared when `stop_on_fail` is true.
CurriculumReport evaluate_curriculum(
    const std::string& agent_name,
    const QTablePolicy::Table& q_table,
    const std::vector<CurriculumStage>& stages,
    std::int64_t seed0 = 8000,
    bool stop_on_fail = false);

struct LeagueMember {
    std::string id;
    int generation = 0;
    QTablePolicy::Table q_table;
    double elo = 1200.0;
    Glicko2Rating glicko2;
    int wins = 0;
    int draws = 0;
    int losses = 0;
};

struct LeagueMatchRecord {
    int round = 0;
    std::size_t idx_a = 0;
    std::size_t idx_b = 0;
    int score_a = 0;
    int score_b = 0;
    std::int64_t seed = 0;
};

class SelfPlayLeague {
public:
    explicit SelfPlayLeague(double elo_k = 32.0, double initial_elo = 1200.0);

    std::size_t add_member(const std::string& id, int generation,
                           QTablePolicy::Table q_table);
    std::size_t size() const { return members_.size(); }
    const std::vector<LeagueMember>& members() const { return members_; }
    const std::vector<LeagueMatchRecord>& history() const { return history_; }

    // Select opponent index with closest Elo to `member_idx` (excluding self).
    std::size_t matchmake_closest_elo(std::size_t member_idx) const;

    // Run `rounds` of paired self-play matches across the league pool.
    void run_rounds(int rounds, int games_per_pair, int width, int height,
                    std::int64_t seed0 = 9000);

    // Return member indices sorted by descending Elo.
    std::vector<std::size_t> ranked_indices() const;

    // Serialize league leaderboard as JSON or CSV.
    std::string to_json() const;
    std::string to_csv() const;

private:
    double elo_k_;
    double initial_elo_;
    std::vector<LeagueMember> members_;
    std::vector<LeagueMatchRecord> history_;
};

// Serialize a 32x3 Q-table to JSON matching runs/qtable.json layout.
std::string qtable_to_json(const QTablePolicy::Table& table, int precision = 6);

// Parse a 32x3 Q-table JSON string produced by qtable_to_json or Python.
QTablePolicy::Table qtable_from_json(const std::string& json_text);

// Serialize a CurriculumReport as JSON or Markdown.
std::string curriculum_report_to_json(const CurriculumReport& report);
std::string curriculum_report_to_markdown(const CurriculumReport& report);

}  // namespace narcade

#endif  // NARCADE_SELFPLAY_HPP
