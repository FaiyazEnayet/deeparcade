// Learned value-guided tree search remainder: see
// value_search.hpp for the contract. The Python module
// src/narcade/value_search.py is the semantics authority; the
// oracle half lives in value_oracle.cpp and is not repeated here.
#include "narcade/value_search.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <utility>

namespace narcade {
namespace {

// DIRS (snake.py): 0=up, 1=right, 2=down, 3=left.
constexpr int kDirs[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
constexpr int kActions[3] = {kStraight, kLeft, kRight};

std::int64_t checked_add(std::int64_t a, std::int64_t b,
                         const char* what) {
    std::int64_t out = 0;
    if (__builtin_add_overflow(a, b, &out)) {
        throw ValueSearchError(std::string(what) +
                               " overflows int64");
    }
    return out;
}

std::int64_t checked_mul(std::int64_t a, std::int64_t b,
                         const char* what) {
    std::int64_t out = 0;
    if (__builtin_mul_overflow(a, b, &out)) {
        throw ValueSearchError(std::string(what) +
                               " overflows int64");
    }
    return out;
}

std::int64_t checked_sub(std::int64_t a, std::int64_t b,
                         const char* what) {
    std::int64_t out = 0;
    if (__builtin_sub_overflow(a, b, &out)) {
        throw ValueSearchError(std::string(what) +
                               " overflows int64");
    }
    return out;
}

bool is_sha256_hex(const std::string& digest) {
    if (digest.size() != 64) {
        return false;
    }
    bool all_zero = true;
    for (const char ch : digest) {
        const bool hex = (ch >= '0' && ch <= '9') ||
                         (ch >= 'a' && ch <= 'f');
        if (!hex) {
            return false;
        }
        if (ch != '0') {
            all_zero = false;
        }
    }
    return !all_zero;
}

std::vector<double> all_latencies(
    const std::vector<ValueEpisodeRow>& rows) {
    std::vector<double> latencies;
    for (const ValueEpisodeRow& row : rows) {
        latencies.insert(latencies.end(),
                         row.decision_seconds.begin(),
                         row.decision_seconds.end());
    }
    return latencies;
}

void require_summary_field(double stored, double recomputed,
                           const std::string& where,
                           const std::string& key) {
    // Python: abs(actual - expected) > 1e-12 refuses. The same
    // expression keeps the same boundary behavior here.
    if (std::fabs(stored - recomputed) > 1e-12) {
        throw ValueSearchError(where + " summary " + key + " is " +
                               std::to_string(stored) +
                               ", recomputes to " +
                               std::to_string(recomputed));
    }
}

void require_summary_field(std::int64_t stored,
                           std::int64_t recomputed,
                           const std::string& where,
                           const std::string& key) {
    if (stored != recomputed) {
        throw ValueSearchError(where + " summary " + key + " is " +
                               std::to_string(stored) +
                               ", recomputes to " +
                               std::to_string(recomputed));
    }
}

void require_summary_field(bool stored, bool recomputed,
                           const std::string& where,
                           const std::string& key) {
    if (stored != recomputed) {
        throw ValueSearchError(where + " summary " + key +
                               " does not recompute");
    }
}

void require_baseline_summary(const BaselineSummary& stored,
                              const BaselineSummary& recomputed,
                              const std::string& where) {
    require_summary_field(stored.episodes, recomputed.episodes,
                          where, "episodes");
    require_summary_field(stored.mean_score, recomputed.mean_score,
                          where, "mean_score");
    require_summary_field(stored.mean_steps, recomputed.mean_steps,
                          where, "mean_steps");
    require_summary_field(stored.total_simulator_calls,
                          recomputed.total_simulator_calls, where,
                          "total_simulator_calls");
    require_summary_field(stored.decisions, recomputed.decisions,
                          where, "decisions");
    require_summary_field(stored.p50_decision_seconds,
                          recomputed.p50_decision_seconds, where,
                          "p50_decision_seconds");
    require_summary_field(stored.p95_decision_seconds,
                          recomputed.p95_decision_seconds, where,
                          "p95_decision_seconds");
    require_summary_field(stored.meets_wall_ceiling,
                          recomputed.meets_wall_ceiling, where,
                          "meets_wall_ceiling");
}

void require_arm_summary(const ValueArmSummary& stored,
                         const ValueArmSummary& recomputed,
                         const std::string& where) {
    require_summary_field(stored.episodes, recomputed.episodes,
                          where, "episodes");
    require_summary_field(stored.mean_score, recomputed.mean_score,
                          where, "mean_score");
    require_summary_field(stored.mean_steps, recomputed.mean_steps,
                          where, "mean_steps");
    require_summary_field(stored.total_simulator_calls,
                          recomputed.total_simulator_calls, where,
                          "total_simulator_calls");
    require_summary_field(stored.total_value_evaluations,
                          recomputed.total_value_evaluations, where,
                          "total_value_evaluations");
    require_summary_field(stored.decisions, recomputed.decisions,
                          where, "decisions");
    require_summary_field(stored.simulator_calls_per_decision,
                          recomputed.simulator_calls_per_decision,
                          where, "simulator_calls_per_decision");
    require_summary_field(stored.value_evaluations_per_decision,
                          recomputed.value_evaluations_per_decision,
                          where, "value_evaluations_per_decision");
    require_summary_field(stored.p50_decision_seconds,
                          recomputed.p50_decision_seconds, where,
                          "p50_decision_seconds");
    require_summary_field(stored.p95_decision_seconds,
                          recomputed.p95_decision_seconds, where,
                          "p95_decision_seconds");
    require_summary_field(stored.meets_wall_ceiling,
                          recomputed.meets_wall_ceiling, where,
                          "meets_wall_ceiling");
}

AblationArmEntry make_arm_entry(
    std::int64_t budget, std::vector<ValueEpisodeRow> rows) {
    AblationArmEntry entry;
    entry.simulations_per_decision = budget;
    entry.summary = summarize_value_arm_rows(rows);
    entry.rows = std::move(rows);
    return entry;
}

// Assemble one split: rows, recomputed summaries, paired diffs
// (Python _split_document).
AblationSplit split_document(const SplitArmRows& arm_rows) {
    AblationSplit split;
    for (const std::int64_t budget : kSimulationBudgets) {
        const auto pure = arm_rows.pure_search.find(budget);
        const auto hybrid = arm_rows.hybrid.find(budget);
        if (pure == arm_rows.pure_search.end() ||
            hybrid == arm_rows.hybrid.end()) {
            throw ValueSearchError(
                "ablation split is missing rows for budget " +
                std::to_string(budget));
        }
        split.pure_search[budget] =
            make_arm_entry(budget, pure->second);
        split.hybrid[budget] =
            make_arm_entry(budget, hybrid->second);
    }
    split.value_only = make_arm_entry(0, arm_rows.value_only);
    for (const std::int64_t budget : kSimulationBudgets) {
        split.paired["hybrid_minus_pure_search_" +
                     std::to_string(budget)] =
            paired_value_differences(arm_rows.hybrid.at(budget),
                                     arm_rows.pure_search.at(budget));
    }
    split.paired["value_only_minus_pure_search_40"] =
        paired_value_differences(arm_rows.value_only,
                                 arm_rows.pure_search.at(40));
    split.paired["hybrid_40_minus_value_only"] =
        paired_value_differences(arm_rows.hybrid.at(40),
                                 arm_rows.value_only);
    return split;
}

void validate_arm_rows(const std::vector<ValueEpisodeRow>& rows,
                       const std::string& split,
                       const std::string& arm, std::int64_t budget,
                       std::int64_t episodes) {
    const std::int64_t start =
        split == "validation" ? kValidationStart : kTestStart;
    const std::int64_t reserved =
        split == "validation" ? kValidationCount : kTestCount;
    if (static_cast<std::int64_t>(rows.size()) != episodes ||
        episodes > reserved) {
        throw ValueSearchError(split + " " + arm + " must hold " +
                               std::to_string(episodes) +
                               " rows inside the reserved " +
                               std::to_string(reserved) + ", got " +
                               std::to_string(rows.size()));
    }
    for (std::size_t offset = 0; offset < rows.size(); ++offset) {
        const ValueEpisodeRow& row = rows[offset];
        const std::string where = split + " " + arm + " row " +
                                  std::to_string(offset);
        if (row.index != start + static_cast<std::int64_t>(offset)) {
            throw ValueSearchError(
                where + " must be index " +
                std::to_string(start +
                               static_cast<std::int64_t>(offset)) +
                ", got " + std::to_string(row.index));
        }
        if (row.decisions != row.steps) {
            throw ValueSearchError(where + ": decisions != steps");
        }
        if (row.simulator_calls !=
            checked_mul(row.decisions, budget, "simulator_calls")) {
            throw ValueSearchError(where +
                                   ": simulator_calls must be "
                                   "decisions * " +
                                   std::to_string(budget));
        }
        const std::int64_t evaluations = row.value_evaluations;
        if (arm == "pure_search" && evaluations != 0) {
            throw ValueSearchError(
                where +
                ": pure search spends no value evaluations");
        }
        if (arm == "hybrid" &&
            !(0 <= evaluations &&
              evaluations <= checked_mul(row.decisions, budget,
                                         "value_evaluations"))) {
            throw ValueSearchError(
                where + ": hybrid value evaluations out of range");
        }
        if (arm == "value_only" &&
            !(0 <= evaluations &&
              evaluations <= checked_mul(3, row.decisions,
                                         "value_evaluations"))) {
            throw ValueSearchError(
                where +
                ": value-only evaluations out of range");
        }
        if (static_cast<std::int64_t>(row.decision_seconds.size()) !=
            row.decisions) {
            throw ValueSearchError(
                where +
                ": decision_seconds must hold one timing per "
                "decision");
        }
        if (row.score < 0 || !(0 < row.steps &&
                               row.steps <= kEpisodeMaxSteps)) {
            throw ValueSearchError(where + ": not a played episode");
        }
    }
}

int rel_heading(int heading, int action) {
    if (action == kLeft) {
        return (heading + 3) % 4;
    }
    if (action == kRight) {
        return (heading + 1) % 4;
    }
    return heading;
}

enum class StepOutcome { kLive, kDeath, kWin, kTimeout };

struct ValueStepResult {
    std::vector<Cell> body;
    Cell food;
    int heading = 1;
    bool ate = false;
    bool dead = false;
    StepOutcome outcome = StepOutcome::kLive;
};

// One exact simulator transition (Python MCTSPlayer._step_state,
// which ValueOnlyPlayer steps through): the tail vacates unless
// the move eats, moving into the tail cell while eating is lethal,
// walls and bounds kill, eating the last food on a full board is a
// win reported with the (-1, -1) sentinel, and the timeout is
// modeled from the step count. Death is checked before the win
// and the timeout, and the win before the timeout. A food respawn
// is sampled from the caller's stream, as the open-loop tree
// samples it, so a fixed seed reproduces the same scores.
ValueStepResult step_state(const std::vector<Cell>& body, Cell food,
                      int heading, const MctsWalls& walls, int w,
                      int h, int action, PythonRandom& rng,
                      std::int64_t steps, std::int64_t max_steps) {
    heading = rel_heading(heading, action);
    const int nr = body.back().r + kDirs[heading][0];
    const int nc = body.back().c + kDirs[heading][1];
    const bool ate = nr == food.r && nc == food.c;
    std::set<std::int64_t> occupied;
    for (const Cell& cell : body) {
        occupied.insert(mcts_cell_key(cell.r, cell.c));
    }
    if (!ate) {
        occupied.erase(mcts_cell_key(body.front().r, body.front().c));
    }
    const std::int64_t head_key = mcts_cell_key(nr, nc);
    if (!(0 <= nr && nr < h && 0 <= nc && nc < w) ||
        occupied.count(head_key) != 0 || walls.count(head_key) != 0) {
        return {body, food, heading, false, true,
                StepOutcome::kDeath};
    }
    std::vector<Cell> new_body = body;
    new_body.push_back(Cell{nr, nc});
    Cell new_food = food;
    if (ate) {
        std::set<std::int64_t> filled;
        for (const Cell& cell : new_body) {
            filled.insert(mcts_cell_key(cell.r, cell.c));
        }
        std::vector<Cell> free_cells;
        for (int r = 0; r < h; ++r) {
            for (int c = 0; c < w; ++c) {
                const std::int64_t key = mcts_cell_key(r, c);
                if (filled.count(key) == 0 &&
                    walls.count(key) == 0) {
                    free_cells.push_back(Cell{r, c});
                }
            }
        }
        if (free_cells.empty()) {
            return {new_body, Cell{-1, -1}, heading, true, false,
                    StepOutcome::kWin};
        }
        new_food = free_cells[rng.choice_index(free_cells.size())];
    } else {
        new_body.erase(new_body.begin());
    }
    if (max_steps >= 0 && steps + 1 >= max_steps) {
        return {new_body, new_food, heading, ate, false,
                StepOutcome::kTimeout};
    }
    return {new_body, new_food, heading, ate, false,
            StepOutcome::kLive};
}

}  // namespace

// ------------------------------------------------------- compute budgets

namespace {

void validate_budget(const ComputeBudget& budget) {
    const std::int64_t simulator_calls = budget.simulator_calls;
    const double wall_seconds = budget.wall_seconds;
    const std::int64_t rollout_steps = budget.rollout_steps;
    if (simulator_calls <= 0) {
        throw ValueSearchError(
            "simulator_calls must be a positive int, got " +
            std::to_string(simulator_calls));
    }
    if (!std::isfinite(wall_seconds) || wall_seconds <= 0.0) {
        throw ValueSearchError("wall_seconds must be positive");
    }
    if (rollout_steps <= 0) {
        throw ValueSearchError("rollout_steps must be positive, got " +
                               std::to_string(rollout_steps));
    }
}

}  // namespace

ComputeBudget::ComputeBudget(std::int64_t simulator_calls_,
                             double wall_seconds_,
                             std::int64_t rollout_steps_)
    : simulator_calls(simulator_calls_),
      wall_seconds(wall_seconds_),
      rollout_steps(rollout_steps_) {
    validate_budget(*this);
}

ComputeBudget require_matched_budgets(
    const std::map<std::string, ComputeBudget>& budgets) {
    std::vector<std::string> missing;
    for (const char* arm : kValueArms) {
        if (budgets.count(arm) == 0) {
            missing.push_back(arm);
        }
    }
    if (!missing.empty()) {
        std::string joined;
        for (const std::string& arm : missing) {
            joined += (joined.empty() ? "" : ", ") + arm;
        }
        throw ValueSearchError("ablation is missing arms [" + joined +
                               "]");
    }
    for (const auto& [arm, budget] : budgets) {
        (void)budget;
        bool known = false;
        for (const char* known_arm : kValueArms) {
            known = known || arm == known_arm;
        }
        if (!known) {
            throw ValueSearchError("unknown ablation arms [" + arm +
                                   "]");
        }
    }
    for (const auto& [arm, budget] : budgets) {
        (void)arm;
        validate_budget(budget);
    }
    const ComputeBudget& reference = budgets.at(kValueArms[0]);
    for (std::size_t i = 1; i < kValueArms.size(); ++i) {
        if (!(budgets.at(kValueArms[i]) == reference)) {
            throw ValueSearchError(
                std::string("unmatched budgets: ") + kValueArms[0] +
                " and " + kValueArms[i] + " differ");
        }
    }
    return reference;
}

void ComputeLedger::record_decision(std::int64_t simulator_calls_,
                                    std::int64_t value_evaluations_) {
    if (simulator_calls_ < 0 || value_evaluations_ < 0) {
        throw ValueSearchError(
            "compute counts must not be negative");
    }
    decisions = checked_add(decisions, 1, "decisions");
    simulator_calls =
        checked_add(simulator_calls, simulator_calls_,
                    "simulator_calls");
    value_evaluations = checked_add(value_evaluations,
                                    value_evaluations_,
                                    "value_evaluations");
}

void ComputeLedger::check_decision(const ComputeBudget& budget,
                                   std::int64_t simulator_calls_,
                                   double elapsed_seconds) const {
    validate_budget(budget);
    if (simulator_calls_ > budget.simulator_calls) {
        throw ValueSearchError(
            "decision used " + std::to_string(simulator_calls_) +
            " simulator calls, budget is " +
            std::to_string(budget.simulator_calls));
    }
    if (elapsed_seconds > budget.wall_seconds) {
        throw ValueSearchError("decision took " +
                               std::to_string(elapsed_seconds) +
                               "s, ceiling is " +
                               std::to_string(budget.wall_seconds) +
                               "s");
    }
}

// ------------------------------------------------------------- manifest

ValueManifest validate_value_manifest(const ValueManifest& manifest) {
    if (manifest.kind != kValueManifestKind) {
        throw ValueSearchError(
            std::string("value manifest kind must be ") +
            kValueManifestKind + ", got " + manifest.kind);
    }
    if (manifest.schema_version != kValueManifestSchemaVersion) {
        throw ValueSearchError(
            "unsupported value manifest schema_version " +
            std::to_string(manifest.schema_version));
    }
    if (manifest.label != kHybridLabel) {
        throw ValueSearchError(
            std::string("value manifest label must be ") +
            kHybridLabel + ", got " + manifest.label);
    }
    if (!manifest.frozen) {
        throw ValueSearchError(
            "value estimator must be frozen before held-out "
            "evaluation");
    }
    if (manifest.value_units != kValueUnits) {
        throw ValueSearchError(
            std::string("value_units must be ") + kValueUnits +
            ", got " + manifest.value_units);
    }
    if (manifest.gamma != kValueGamma) {
        throw ValueSearchError("gamma must be 0.95");
    }
    bool encoder_known = false;
    for (const char* variant : kEncoderVariants) {
        encoder_known = encoder_known ||
                        manifest.encoder_variant == variant;
    }
    if (!encoder_known) {
        throw ValueSearchError(
            "encoder_variant must be one of base, tail, age, crop, "
            "got " +
            manifest.encoder_variant);
    }
    if (manifest.board !=
        std::array<std::int64_t, 2>{kValueBoard, kValueBoard}) {
        throw ValueSearchError("board must be [12, 12]");
    }
    if (!is_sha256_hex(manifest.checkpoint_sha256)) {
        throw ValueSearchError(
            "checkpoint_sha256 must be a real SHA-256 hex digest");
    }
    if (!is_sha256_hex(manifest.training_data_sha256)) {
        throw ValueSearchError(
            "training_data_sha256 must be a real SHA-256 hex "
            "digest");
    }
    if (manifest.training_namespace != kTrainNamespace) {
        throw ValueSearchError(
            std::string("training namespace must be ") +
            kTrainNamespace + ", got " +
            manifest.training_namespace +
            "; validation and test episodes never train the "
            "estimator");
    }
    if (manifest.training_start < 0 || manifest.training_count <= 0) {
        throw ValueSearchError(
            "training start/count must be start >= 0 and count > 0");
    }
    return manifest;
}

// -------------------------------------------------------------- contract

AblationContract build_ablation_contract() {
    AblationContract contract;
    contract.study = kValueStudyId;
    contract.label = kHybridLabel;
    contract.question =
        "Can a frozen CNN value estimator, trained on training "
        "trajectories, guide tree search more efficiently than "
        "greedy rollouts under matched simulator calls and a "
        "matched wall-clock ceiling?";
    contract.arms = {"pure_search", "value_only", "hybrid"};
    contract.arm_definitions = {
        {"pure_search",
         "UCT search with greedy rollouts, the shipped "
         "Grandmaster mechanics, no learned component."},
        {"value_only",
         "One-step lookahead over the three relative actions, "
         "scored by the frozen value estimator, no tree and "
         "no rollouts."},
        {"hybrid",
         "UCT search whose leaf evaluation (and, if the "
         "budget allows, expansion prior) comes from the "
         "frozen value estimator instead of a greedy rollout: "
         "a trained-value-guided search hybrid."},
    };
    contract.value_units = kValueUnits;
    contract.gamma = kValueGamma;
    contract.simulation_budgets = {kSimulationBudgets[0],
                                   kSimulationBudgets[1]};
    contract.wall_seconds_ceiling = kWallSecondsCeiling;
    contract.rollout_steps = kFixedRolloutSteps;
    contract.board = {kValueBoard, kValueBoard};
    contract.episode_max_steps = kEpisodeMaxSteps;
    contract.training_namespace = kTrainNamespace;
    contract.validation = {kValidationStart, kValidationCount};
    contract.test = {kTestStart, kTestCount};
    contract.compute_normalization =
        "Arms share simulator calls per decision and the "
        "wall-clock ceiling per decision. Value evaluations are "
        "counted and reported separately in the compute ledger.";
    contract.negative_results_retained = true;
    contract.browser_inference =
        "Only after an approved integration; no browser change "
        "is part of this study until then.";
    contract.status = AblationContractStatus{};
    return contract;
}

AblationContract validate_ablation_contract(
    const AblationContract& contract) {
    const AblationContract expected = build_ablation_contract();
    if (!(contract == expected)) {
        std::vector<std::string> differing;
        if (contract.study != expected.study) {
            differing.push_back("study");
        }
        if (contract.label != expected.label) {
            differing.push_back("label");
        }
        if (contract.question != expected.question) {
            differing.push_back("question");
        }
        if (contract.arms != expected.arms) {
            differing.push_back("arms");
        }
        if (contract.arm_definitions != expected.arm_definitions) {
            differing.push_back("arm_definitions");
        }
        if (contract.value_units != expected.value_units) {
            differing.push_back("value_units");
        }
        if (contract.gamma != expected.gamma) {
            differing.push_back("gamma");
        }
        if (contract.simulation_budgets !=
            expected.simulation_budgets) {
            differing.push_back("simulation_budgets");
        }
        if (contract.wall_seconds_ceiling !=
            expected.wall_seconds_ceiling) {
            differing.push_back("wall_seconds_ceiling");
        }
        if (contract.rollout_steps != expected.rollout_steps) {
            differing.push_back("rollout_steps");
        }
        if (contract.board != expected.board) {
            differing.push_back("board");
        }
        if (contract.episode_max_steps !=
            expected.episode_max_steps) {
            differing.push_back("episode_max_steps");
        }
        if (contract.training_namespace !=
            expected.training_namespace) {
            differing.push_back("training_namespace");
        }
        if (!(contract.validation == expected.validation) ||
            !(contract.test == expected.test)) {
            differing.push_back("splits");
        }
        if (contract.compute_normalization !=
            expected.compute_normalization) {
            differing.push_back("compute_normalization");
        }
        if (contract.negative_results_retained !=
            expected.negative_results_retained) {
            differing.push_back("negative_results_retained");
        }
        if (contract.browser_inference !=
            expected.browser_inference) {
            differing.push_back("browser_inference");
        }
        if (!(contract.status == expected.status)) {
            differing.push_back("status");
        }
        std::sort(differing.begin(), differing.end());
        std::string joined;
        for (const std::string& key : differing) {
            joined += (joined.empty() ? "" : ", ") + key;
        }
        throw ValueSearchError(
            "ablation contract differs from the R-08 design in [" +
            joined + "]");
    }
    return contract;
}

// -------------------------------------------------------------- baseline

double value_percentile(const std::vector<double>& values, double q) {
    if (values.empty()) {
        throw ValueSearchError(
            "percentile of an empty list is undefined");
    }
    if (!(0.0 <= q && q <= 1.0)) {
        throw ValueSearchError("percentile q must be in [0, 1]");
    }
    for (const double value : values) {
        if (!std::isfinite(value)) {
            throw ValueSearchError(
                "percentile values must be finite");
        }
    }
    std::vector<double> ordered = values;
    std::sort(ordered.begin(), ordered.end());
    const std::size_t index = std::min(
        ordered.size() - 1,
        static_cast<std::size_t>(
            q * static_cast<double>(ordered.size())));
    return ordered[index];
}

BaselineSummary summarize_baseline_rows(
    const std::vector<ValueEpisodeRow>& rows) {
    if (rows.empty()) {
        throw ValueSearchError("baseline document has no episode rows");
    }
    const std::vector<double> latencies = all_latencies(rows);
    std::int64_t score_total = 0;
    std::int64_t steps_total = 0;
    std::int64_t simulator_total = 0;
    std::int64_t decisions_total = 0;
    for (const ValueEpisodeRow& row : rows) {
        score_total = checked_add(score_total, row.score, "score");
        steps_total = checked_add(steps_total, row.steps, "steps");
        simulator_total = checked_add(simulator_total,
                                      row.simulator_calls,
                                      "simulator_calls");
        decisions_total =
            checked_add(decisions_total, row.decisions, "decisions");
    }
    const double episodes = static_cast<double>(rows.size());
    BaselineSummary summary;
    summary.episodes = static_cast<std::int64_t>(rows.size());
    summary.mean_score = static_cast<double>(score_total) / episodes;
    summary.mean_steps = static_cast<double>(steps_total) / episodes;
    summary.total_simulator_calls = simulator_total;
    summary.decisions = decisions_total;
    summary.p50_decision_seconds = value_percentile(latencies, 0.5);
    summary.p95_decision_seconds = value_percentile(latencies, 0.95);
    summary.meets_wall_ceiling =
        summary.p95_decision_seconds <= kWallSecondsCeiling;
    return summary;
}

BaselineDocument build_baseline_document(
    std::vector<ValueEpisodeRow> rows, std::int64_t simulations,
    std::optional<std::string> code_commit,
    std::optional<std::string> platform) {
    BaselineDocument document;
    document.schema_version = kBaselineSchemaVersion;
    document.study = kValueStudyId;
    document.arm = "pure_search";
    document.contract = build_ablation_contract();
    document.config.board = {kValueBoard, kValueBoard};
    document.config.episode_max_steps = kEpisodeMaxSteps;
    document.config.simulations_per_decision = simulations;
    document.config.rollout = "greedy";
    document.config.rollout_steps = kFixedRolloutSteps;
    document.config.ns = "validation";
    document.config.validation_start = kValidationStart;
    document.config.episodes =
        static_cast<std::int64_t>(rows.size());
    document.summary = summarize_baseline_rows(rows);
    document.rows = std::move(rows);
    document.code_commit = std::move(code_commit);
    document.platform = std::move(platform);
    document.notes =
        "Pure-search baseline only. The value-only and hybrid "
        "arms are not run in part 1, no value estimator is "
        "trained here, the reserved test range is not read, and "
        "no performance promotion follows from this document.";
    validate_baseline_document(document);
    return document;
}

BaselineDocument validate_baseline_document(
    const BaselineDocument& document) {
    if (document.schema_version != kBaselineSchemaVersion) {
        throw ValueSearchError(
            "unsupported baseline schema_version " +
            std::to_string(document.schema_version));
    }
    if (document.study != kValueStudyId ||
        document.arm != "pure_search") {
        throw ValueSearchError(
            "baseline document must be the R-08 pure_search arm");
    }
    validate_ablation_contract(document.contract);
    const BaselineConfig& config = document.config;
    if (config.board !=
        std::array<std::int64_t, 2>{kValueBoard, kValueBoard}) {
        throw ValueSearchError("baseline config board must be "
                               "[12, 12]");
    }
    if (config.episode_max_steps != kEpisodeMaxSteps) {
        throw ValueSearchError(
            "baseline config episode_max_steps must be 300");
    }
    if (config.rollout != "greedy") {
        throw ValueSearchError(
            "baseline config rollout must be greedy");
    }
    if (config.rollout_steps != kFixedRolloutSteps) {
        throw ValueSearchError(
            "baseline config rollout_steps must be 100");
    }
    if (config.ns != "validation") {
        throw ValueSearchError(
            "baseline config namespace must be validation");
    }
    if (config.validation_start != kValidationStart) {
        throw ValueSearchError(
            "baseline config validation_start must be 700");
    }
    const std::int64_t simulations =
        config.simulations_per_decision;
    if (simulations != kSimulationBudgets[0] &&
        simulations != kSimulationBudgets[1]) {
        throw ValueSearchError(
            "simulations_per_decision must be one of 40, 80, got " +
            std::to_string(simulations));
    }
    if (config.episodes !=
            static_cast<std::int64_t>(document.rows.size()) ||
        document.rows.empty()) {
        throw ValueSearchError(
            "baseline config episodes must match the stored rows");
    }
    for (std::size_t offset = 0; offset < document.rows.size();
         ++offset) {
        const ValueEpisodeRow& row = document.rows[offset];
        if (row.index !=
            kValidationStart + static_cast<std::int64_t>(offset)) {
            throw ValueSearchError(
                "baseline row " + std::to_string(offset) +
                " must be validation index " +
                std::to_string(kValidationStart +
                               static_cast<std::int64_t>(offset)) +
                ", got " + std::to_string(row.index));
        }
        if (row.decisions != row.steps) {
            throw ValueSearchError(
                "baseline row " + std::to_string(offset) +
                ": decisions != steps");
        }
        if (row.simulator_calls !=
            checked_mul(row.decisions, simulations,
                        "simulator_calls")) {
            throw ValueSearchError(
                "baseline row " + std::to_string(offset) +
                ": simulator_calls != decisions * " +
                std::to_string(simulations));
        }
        if (static_cast<std::int64_t>(row.decision_seconds.size()) !=
            row.decisions) {
            throw ValueSearchError(
                "baseline row " + std::to_string(offset) +
                ": decision_seconds must hold one timing per "
                "decision");
        }
        if (row.score < 0 || row.steps <= 0) {
            throw ValueSearchError(
                "baseline row " + std::to_string(offset) +
                ": score and steps must be a played episode");
        }
        if (row.steps > kEpisodeMaxSteps) {
            throw ValueSearchError(
                "baseline row " + std::to_string(offset) +
                ": steps exceed the episode cap");
        }
    }
    require_baseline_summary(
        document.summary, summarize_baseline_rows(document.rows),
        "baseline");
    return document;
}

// ------------------------------------------------------------ part 2 arms

namespace {

// The players step through body.back() and the heading table, so a
// state Python would refuse with an index error is refused here
// with a value error instead of reading out of bounds.
void validate_player_state(const MctsState& state) {
    if (state.width <= 0 || state.height <= 0) {
        throw ValueSearchError("board must be positive");
    }
    if (state.body.empty()) {
        throw ValueSearchError("body must not be empty");
    }
    if (state.heading < 0 || state.heading > 3) {
        throw ValueSearchError("heading must be 0-3, got " +
                               std::to_string(state.heading));
    }
}

std::int64_t checked_simulations(std::int64_t simulations) {
    if (simulations < 1 ||
        simulations > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(
            "simulations must be an int >= 1");
    }
    return simulations;
}

}  // namespace

ValueOnlyPlayer::ValueOnlyPlayer(ValueFunction value_fn,
                                 std::int64_t seed)
    : value_fn_(std::move(value_fn)), rng_(seed) {
    if (!value_fn_) {
        throw std::invalid_argument("value_fn must be callable");
    }
}

std::array<double, 3> ValueOnlyPlayer::action_values(
    const MctsState& state, const MctsWalls& walls) {
    validate_player_state(state);
    if ((state.food.r == -1 && state.food.c == -1) ||
        (state.max_steps >= 0 && state.steps >= state.max_steps)) {
        throw std::runtime_error(
            "action_values() called on finished episode; "
            "call reset() first");
    }
    std::int64_t evaluations = 0;
    std::array<double, 3> scores = {0.0, 0.0, 0.0};
    for (const int action : kActions) {
        const ValueStepResult result = step_state(
            state.body, state.food, state.heading, walls,
            state.width, state.height, action, rng_, state.steps,
            state.max_steps);
        const double immediate = result.ate ? 1.0 : 0.0;
        double score = 0.0;
        if (result.dead) {
            score = 0.0;
        } else if (result.outcome == StepOutcome::kWin ||
                   result.outcome == StepOutcome::kTimeout) {
            score = immediate;
        } else {
            evaluations += 1;
            score = immediate +
                    kValueGamma *
                        clip_value(value_fn_(
                            result.body, result.food,
                            result.heading, walls, state.width,
                            state.height));
        }
        scores[static_cast<std::size_t>(action)] = score;
    }
    last_value_evaluations_ = evaluations;
    return scores;
}

int ValueOnlyPlayer::act(const MctsState& state,
                         const MctsWalls& walls) {
    const std::array<double, 3> scores = action_values(state, walls);
    int best = kActions[0];
    for (std::size_t i = 1; i < 3; ++i) {
        if (scores[static_cast<std::size_t>(kActions[i])] >
            scores[static_cast<std::size_t>(best)]) {
            best = kActions[i];
        }
    }
    return best;
}

HybridPlayer::HybridPlayer(std::int64_t simulations,
                           ValueFunction value_fn,
                           std::int64_t seed, double c)
    : player_(static_cast<int>(checked_simulations(simulations)),
              static_cast<int>(kFixedRolloutSteps), c, seed,
              [value_fn](const std::vector<Cell>& body, Cell food,
                         int heading, const MctsWalls& walls,
                         int width, int height) {
                  return clip_value(value_fn(body, food, heading,
                                             walls, width, height));
              }) {
    if (!value_fn) {
        throw std::invalid_argument("value_fn must be callable");
    }
}

int HybridPlayer::act(const MctsState& state,
                      const MctsWalls& walls) {
    validate_player_state(state);
    return player_.search(state, walls);
}

MctsSearchResult HybridPlayer::search_with_stats(
    const MctsState& state, const MctsWalls& walls) {
    validate_player_state(state);
    return player_.search_with_stats(state, walls);
}

std::int64_t HybridPlayer::last_value_evaluations() const {
    return player_.last_leaf_evaluations();
}

// ------------------------------------------------------- ablation document

ValueArmSummary summarize_value_arm_rows(
    const std::vector<ValueEpisodeRow>& rows) {
    if (rows.empty()) {
        throw ValueSearchError("ablation arm has no episode rows");
    }
    const std::vector<double> latencies = all_latencies(rows);
    std::int64_t score_total = 0;
    std::int64_t steps_total = 0;
    std::int64_t simulator_total = 0;
    std::int64_t evaluations_total = 0;
    std::int64_t decisions_total = 0;
    for (const ValueEpisodeRow& row : rows) {
        score_total = checked_add(score_total, row.score, "score");
        steps_total = checked_add(steps_total, row.steps, "steps");
        simulator_total = checked_add(simulator_total,
                                      row.simulator_calls,
                                      "simulator_calls");
        evaluations_total = checked_add(evaluations_total,
                                        row.value_evaluations,
                                        "value_evaluations");
        decisions_total =
            checked_add(decisions_total, row.decisions, "decisions");
    }
    if (decisions_total == 0) {
        throw ValueSearchError(
            "ablation arm rows record no decisions");
    }
    const double episodes = static_cast<double>(rows.size());
    ValueArmSummary summary;
    summary.episodes = static_cast<std::int64_t>(rows.size());
    summary.mean_score = static_cast<double>(score_total) / episodes;
    summary.mean_steps = static_cast<double>(steps_total) / episodes;
    summary.total_simulator_calls = simulator_total;
    summary.total_value_evaluations = evaluations_total;
    summary.decisions = decisions_total;
    summary.simulator_calls_per_decision =
        static_cast<double>(simulator_total) /
        static_cast<double>(decisions_total);
    summary.value_evaluations_per_decision =
        static_cast<double>(evaluations_total) /
        static_cast<double>(decisions_total);
    summary.p50_decision_seconds = value_percentile(latencies, 0.5);
    summary.p95_decision_seconds = value_percentile(latencies, 0.95);
    summary.meets_wall_ceiling =
        summary.p95_decision_seconds <= kWallSecondsCeiling;
    return summary;
}

ValuePairedDifference paired_value_differences(
    const std::vector<ValueEpisodeRow>& rows_a,
    const std::vector<ValueEpisodeRow>& rows_b) {
    bool same_indices = rows_a.size() == rows_b.size();
    if (same_indices) {
        for (std::size_t i = 0; i < rows_a.size(); ++i) {
            same_indices =
                same_indices && rows_a[i].index == rows_b[i].index;
        }
    }
    if (!same_indices) {
        throw ValueSearchError(
            "paired rows must cover the same episode indices in "
            "order");
    }
    if (rows_a.empty()) {
        throw ValueSearchError("paired rows must not be empty");
    }
    ValuePairedDifference paired;
    paired.episodes = static_cast<std::int64_t>(rows_a.size());
    std::int64_t total = 0;
    for (std::size_t i = 0; i < rows_a.size(); ++i) {
        const std::int64_t diff =
            checked_sub(rows_a[i].score, rows_b[i].score,
                        "score_differences");
        paired.score_differences.push_back(diff);
        total = checked_add(total, diff, "score_differences");
        if (diff > 0) {
            paired.episodes_ahead += 1;
        } else if (diff == 0) {
            paired.episodes_tied += 1;
        } else {
            paired.episodes_behind += 1;
        }
    }
    paired.mean_score_difference =
        static_cast<double>(total) /
        static_cast<double>(paired.score_differences.size());
    return paired;
}

AblationDocument build_ablation_document(
    const std::map<std::string, SplitArmRows>& split_rows,
    const ValueManifest& manifest,
    std::optional<std::string> code_commit,
    std::optional<std::string> platform, std::string notes) {
    validate_value_manifest(manifest);
    AblationDocument document;
    for (const char* split : {"validation", "test"}) {
        const auto found = split_rows.find(split);
        if (found == split_rows.end()) {
            throw ValueSearchError(
                std::string("ablation document is missing ") +
                split);
        }
        document.splits[split] = split_document(found->second);
    }
    const std::int64_t episodes = static_cast<std::int64_t>(
        split_rows.at("validation").value_only.size());
    document.schema_version = kAblationSchemaVersion;
    document.study = kValueStudyId;
    document.label = kHybridLabel;
    document.contract = build_ablation_contract();
    document.status = AblationStatus{};
    document.manifest = manifest;
    document.config.board = {kValueBoard, kValueBoard};
    document.config.episode_max_steps = kEpisodeMaxSteps;
    document.config.simulation_budgets = {kSimulationBudgets[0],
                                          kSimulationBudgets[1]};
    document.config.wall_seconds_ceiling = kWallSecondsCeiling;
    document.config.rollout_steps = kFixedRolloutSteps;
    document.config.episodes_per_split = episodes;
    document.config.validation = {kValidationStart, episodes};
    document.config.test = {kTestStart, episodes};
    document.config.pairing =
        "Every arm plays the same episode indices from the "
        "constructor opening, fresh player per episode seeded "
        "with the episode policy key, arms interleaved per "
        "episode so latency is measured under shared machine "
        "conditions.";
    document.config.compute_normalization =
        "Pure search and the hybrid share simulator calls "
        "per decision at each budget and the wall-clock "
        "ceiling; value evaluations are counted separately. "
        "Value-only spends no simulator calls and at most "
        "three value evaluations per decision.";
    document.code_commit = std::move(code_commit);
    document.platform = std::move(platform);
    document.notes = std::move(notes);
    validate_ablation_document(document);
    return document;
}

AblationDocument validate_ablation_document(
    const AblationDocument& document) {
    if (document.schema_version != kAblationSchemaVersion) {
        throw ValueSearchError(
            "unsupported ablation schema_version " +
            std::to_string(document.schema_version));
    }
    if (document.study != kValueStudyId ||
        document.label != kHybridLabel) {
        throw ValueSearchError(
            "ablation document must be the R-08 "
            "trained-value-guided search hybrid study");
    }
    validate_ablation_contract(document.contract);
    validate_value_manifest(document.manifest);
    const AblationStatus& status = document.status;
    if (status.part != 2 || status.test_reads != 1 ||
        status.tuning_on_test || status.performance_promotion) {
        throw ValueSearchError(
            "ablation status must record part 2, one test read, "
            "no tuning on test and no promotion");
    }
    const AblationConfig& config = document.config;
    const std::int64_t episodes = config.episodes_per_split;
    if (episodes <= 0) {
        throw ValueSearchError(
            "episodes_per_split must be positive, got " +
            std::to_string(episodes));
    }
    if (config.board !=
        std::array<std::int64_t, 2>{kValueBoard, kValueBoard}) {
        throw ValueSearchError("ablation config board must be "
                               "[12, 12]");
    }
    if (config.episode_max_steps != kEpisodeMaxSteps) {
        throw ValueSearchError(
            "ablation config episode_max_steps must be 300");
    }
    if (config.simulation_budgets !=
        std::vector<std::int64_t>{kSimulationBudgets[0],
                                  kSimulationBudgets[1]}) {
        throw ValueSearchError(
            "ablation config simulation_budgets must be [40, 80]");
    }
    if (config.wall_seconds_ceiling != kWallSecondsCeiling) {
        throw ValueSearchError(
            "ablation config wall_seconds_ceiling must be 0.1");
    }
    if (config.rollout_steps != kFixedRolloutSteps) {
        throw ValueSearchError(
            "ablation config rollout_steps must be 100");
    }
    if (!(config.validation ==
          SplitRange{kValidationStart, episodes})) {
        throw ValueSearchError(
            "ablation config validation range drifted");
    }
    if (!(config.test == SplitRange{kTestStart, episodes})) {
        throw ValueSearchError("ablation config test range drifted");
    }
    for (const char* split_name : {"validation", "test"}) {
        const auto split_found = document.splits.find(split_name);
        if (split_found == document.splits.end()) {
            throw ValueSearchError(
                std::string("ablation document is missing ") +
                split_name);
        }
        const AblationSplit& split = split_found->second;
        SplitArmRows arm_rows;
        for (const std::int64_t budget : kSimulationBudgets) {
            for (const std::string arm :
                 {"pure_search", "hybrid"}) {
                const std::map<std::int64_t, AblationArmEntry>&
                    entries = arm == "pure_search"
                                  ? split.pure_search
                                  : split.hybrid;
                const auto entry_found = entries.find(budget);
                if (entry_found == entries.end() ||
                    entry_found->second.simulations_per_decision !=
                        budget) {
                    throw ValueSearchError(
                        std::string(split_name) + " " + arm +
                        " budget entry " + std::to_string(budget) +
                        " is mislabeled");
                }
                const AblationArmEntry& entry = entry_found->second;
                validate_arm_rows(entry.rows, split_name, arm,
                                  budget, episodes);
                if (arm == "pure_search") {
                    arm_rows.pure_search[budget] = entry.rows;
                } else {
                    arm_rows.hybrid[budget] = entry.rows;
                }
                require_arm_summary(
                    entry.summary,
                    summarize_value_arm_rows(entry.rows),
                    std::string(split_name) + " " + arm + " " +
                        std::to_string(budget));
            }
        }
        if (split.value_only.simulations_per_decision != 0) {
            throw ValueSearchError(
                std::string(split_name) +
                " value_only must spend no simulator calls");
        }
        validate_arm_rows(split.value_only.rows, split_name,
                          "value_only", 0, episodes);
        arm_rows.value_only = split.value_only.rows;
        require_arm_summary(
            split.value_only.summary,
            summarize_value_arm_rows(split.value_only.rows),
            std::string(split_name) + " value_only");
        const std::map<std::string, ValuePairedDifference>
            expected_paired = split_document(arm_rows).paired;
        if (!(split.paired == expected_paired)) {
            throw ValueSearchError(
                std::string(split_name) +
                " paired differences do not recompute from the "
                "rows");
        }
    }
    return document;
}

}  // namespace narcade
