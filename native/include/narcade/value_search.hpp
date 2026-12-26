// Learned value-guided tree search, remainder: a C++20 port of the
// part of src/narcade/value_search.py that the exact value oracle
// (value_oracle.hpp) did not cover, namely the compute budgets and
// ledger, the frozen-estimator manifest validation, the R-08
// ablation contract, the pure-search baseline document, the
// value-only and hybrid arm players, and the ablation document
// with its recomputed summaries and paired differences.
//
// The Python module is the semantics authority and stays the
// reference. Documents cross this API as typed structs instead of
// JSON objects, so JSON file IO and estimator training stay with
// their Python owners, exactly as the planning tradeoff and split
// registry ports left document IO in Python. Nothing here activates
// by default: the shipped tiers do not use these players, and the
// hybrid is the trained-value-guided search hybrid, never a purely
// trained Grandmaster label.
//
// Value definition (the contract every arm shares): the discounted
// count of future food at gamma 0.95. Death, a full-board win and
// the step-limit timeout end the return; food eaten on the timeout
// step still counts, matching the engine. Estimator predictions are
// clipped to the contract range [0, 20] before they can guide
// search.
//
// Parity is gated on native/tests/value_search_unit_test.cpp, whose
// expected values come from the Python reference: value-only action
// values on fixture, walled, tail-vacating, timeout, near-full and
// one-column boards at two seeds, hybrid actions, root visits and
// leaf-evaluation counts at budgets 1, 3, 10, 40 and 80, and the
// baseline and ablation summaries recomputed from the committed
// R-08 documents.
#ifndef NARCADE_VALUE_SEARCH_HPP
#define NARCADE_VALUE_SEARCH_HPP

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "narcade/mcts.hpp"
#include "narcade/value_oracle.hpp"  // kValueGamma, clip_value

namespace narcade {

// A contract, manifest, budget or document violation (Python
// ValueSearchError, a ValueError). Raised instead of silently
// accepting a comparison that is not matched, a manifest that is
// not frozen, or a document that does not recompute.
class ValueSearchError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

// value_search.py module constants.
inline constexpr const char* kValueStudyId = "R-08";
inline constexpr const char* kHybridLabel =
    "trained-value-guided search hybrid";
inline constexpr const char* kValueUnits =
    "discounted future food count";
inline constexpr std::array<const char*, 3> kValueArms = {
    "pure_search", "value_only", "hybrid"};
inline constexpr std::array<std::int64_t, 2> kSimulationBudgets = {40,
                                                                    80};
// mcts.py PLAYABLE_LATENCY_BUDGET_S and FIXED_ROLLOUT_STEPS.
inline constexpr double kWallSecondsCeiling = 0.10;
inline constexpr std::int64_t kFixedRolloutSteps = 100;
inline constexpr std::int64_t kValueBoard = 12;
inline constexpr std::int64_t kEpisodeMaxSteps = 300;
inline constexpr const char* kTrainNamespace = "train";
inline constexpr std::int64_t kValidationStart = 700;
inline constexpr std::int64_t kValidationCount = 60;
inline constexpr std::int64_t kTestStart = 4100;
inline constexpr std::int64_t kTestCount = 60;
inline constexpr std::int64_t kBaselineEpisodes = 6;
inline constexpr std::int64_t kBaselineSimulations = 40;
inline constexpr const char* kValueManifestKind =
    "deeparcade-value-estimator-manifest";
inline constexpr std::int64_t kValueManifestSchemaVersion = 1;
// Mirrors the encoder variant registry in narcade.models.
inline constexpr std::array<const char*, 4> kEncoderVariants = {
    "base", "tail", "age", "crop"};
inline constexpr std::int64_t kTrainFitStart = 0;
inline constexpr std::int64_t kTrainFitCount = 1200;
inline constexpr std::int64_t kTrainHoldoutStart = 1200;
inline constexpr std::int64_t kTrainHoldoutCount = 200;
inline constexpr std::int64_t kAblationEpisodes = 10;
inline constexpr std::int64_t kBaselineSchemaVersion = 1;
inline constexpr std::int64_t kAblationSchemaVersion = 1;

// ------------------------------------------------------- compute budgets

// The per-decision budget every arm is held to. simulator_calls
// counts MCTS simulations (one selection, expansion and rollout
// each). wall_seconds is the per-decision ceiling. Value
// evaluations are not in the budget because the arms spend them
// differently by design; they are counted in the ledger and
// reported, never hidden. Construction validates as Python does.
struct ComputeBudget {
    std::int64_t simulator_calls = 0;
    double wall_seconds = kWallSecondsCeiling;
    std::int64_t rollout_steps = kFixedRolloutSteps;

    ComputeBudget() = default;
    explicit ComputeBudget(
        std::int64_t simulator_calls_,
        double wall_seconds_ = kWallSecondsCeiling,
        std::int64_t rollout_steps_ = kFixedRolloutSteps);

    bool operator==(const ComputeBudget& other) const {
        return simulator_calls == other.simulator_calls &&
               wall_seconds == other.wall_seconds &&
               rollout_steps == other.rollout_steps;
    }
};

// Refuse an ablation whose arms do not share one budget. Every arm
// in kValueArms must be present and every budget must be equal; a
// missing arm or a larger budget for the hybrid is a contract
// violation, not a result. Returns the shared budget.
ComputeBudget require_matched_budgets(
    const std::map<std::string, ComputeBudget>& budgets);

// What one arm actually spent, counted as it spends it.
struct ComputeLedger {
    std::int64_t simulator_calls = 0;
    std::int64_t value_evaluations = 0;
    std::int64_t decisions = 0;

    void record_decision(std::int64_t simulator_calls_ = 0,
                         std::int64_t value_evaluations_ = 0);
    // Refuse a single decision that overran its budget. Checked per
    // decision, not on average, so one slow arm cannot hide behind
    // fast ones.
    void check_decision(const ComputeBudget& budget,
                        std::int64_t simulator_calls_,
                        double elapsed_seconds) const;
    double simulator_calls_per_decision() const {
        return decisions ? static_cast<double>(simulator_calls) /
                               static_cast<double>(decisions)
                         : 0.0;
    }
    double value_evaluations_per_decision() const {
        return decisions ? static_cast<double>(value_evaluations) /
                               static_cast<double>(decisions)
                         : 0.0;
    }
};

// ------------------------------------------------------------- manifest

// A frozen value-estimator artifact manifest, typed. Extra record
// fields a Python manifest may carry (the training record detail)
// are not part of the validation contract and stay in Python.
struct ValueManifest {
    std::string kind;
    std::int64_t schema_version = 0;
    std::string label;
    bool frozen = false;
    std::string value_units;
    double gamma = 0.0;
    std::string encoder_variant;
    std::array<std::int64_t, 2> board = {0, 0};
    std::string checkpoint_sha256;
    std::string training_data_sha256;
    std::string training_namespace;
    std::int64_t training_start = 0;
    std::int64_t training_count = 0;

    bool operator==(const ValueManifest& other) const = default;
};

// Validate a frozen value-estimator artifact manifest. The
// estimator is trained on training trajectories only, frozen before
// any held-out read, and predicts the contract value in the
// contract units. Anything else fails closed: a manifest that
// trained on validation or test, is not frozen, predicts a
// different quantity, or carries a placeholder hash is refused
// before it can enter the ablation. Returns the manifest.
ValueManifest validate_value_manifest(const ValueManifest& manifest);

// -------------------------------------------------------------- contract

struct AblationContractStatus {
    std::int64_t part = 1;
    bool baseline_captured = true;
    bool value_estimator_trained = false;
    bool value_only_run = false;
    bool hybrid_run = false;
    bool test_read = false;
    bool performance_promotion = false;

    bool operator==(const AblationContractStatus& other) const =
        default;
};

struct SplitRange {
    std::int64_t start = 0;
    std::int64_t count = 0;

    bool operator==(const SplitRange& other) const = default;
};

// The R-08 source contract, as data. Part 1 records the contract
// and the pure-search baseline; the status block says so in the
// document itself, so a reader of the baseline cannot mistake it
// for the ablation result.
struct AblationContract {
    std::string study;
    std::string label;
    std::string question;
    std::vector<std::string> arms;
    std::map<std::string, std::string> arm_definitions;
    std::string value_units;
    double gamma = 0.0;
    std::vector<std::int64_t> simulation_budgets;
    double wall_seconds_ceiling = 0.0;
    std::int64_t rollout_steps = 0;
    std::array<std::int64_t, 2> board = {0, 0};
    std::int64_t episode_max_steps = 0;
    std::string training_namespace;
    SplitRange validation;
    SplitRange test;
    std::string compute_normalization;
    bool negative_results_retained = false;
    std::string browser_inference;
    AblationContractStatus status;

    bool operator==(const AblationContract& other) const = default;
};

AblationContract build_ablation_contract();

// Refuse a contract document that drifts from the study design: a
// renamed hybrid, a dropped arm, a moved split, a test read claimed
// in part 1, or a promotion the baseline cannot support. Returns
// the contract.
AblationContract validate_ablation_contract(
    const AblationContract& contract);

// -------------------------------------------------------------- baseline

// q-th percentile, nearest-rank style, matching the R-07
// benchmark: sorted ascending, index min(n - 1, int(q * n)).
// Throws ValueSearchError for an empty list, q outside [0, 1], or a
// non-finite value (sorting NaN has no defined order in C++).
double value_percentile(const std::vector<double>& values, double q);

// One measured episode row. The baseline rows carry no value
// evaluations; the ablation rows do. decision_seconds holds one
// timing per decision.
struct ValueEpisodeRow {
    std::int64_t index = 0;
    std::int64_t score = 0;
    std::int64_t steps = 0;
    std::int64_t decisions = 0;
    std::int64_t simulator_calls = 0;
    std::int64_t value_evaluations = 0;
    std::vector<double> decision_seconds;

    bool operator==(const ValueEpisodeRow& other) const = default;
};

struct BaselineSummary {
    std::int64_t episodes = 0;
    double mean_score = 0.0;
    double mean_steps = 0.0;
    std::int64_t total_simulator_calls = 0;
    std::int64_t decisions = 0;
    double p50_decision_seconds = 0.0;
    double p95_decision_seconds = 0.0;
    bool meets_wall_ceiling = false;

    bool operator==(const BaselineSummary& other) const = default;
};

// Recompute the baseline summary from stored per-episode rows.
BaselineSummary summarize_baseline_rows(
    const std::vector<ValueEpisodeRow>& rows);

struct BaselineConfig {
    std::array<std::int64_t, 2> board = {0, 0};
    std::int64_t episode_max_steps = 0;
    std::int64_t simulations_per_decision = 0;
    std::string rollout;
    std::int64_t rollout_steps = 0;
    std::string ns;
    std::int64_t validation_start = 0;
    std::int64_t episodes = 0;

    bool operator==(const BaselineConfig& other) const = default;
};

struct BaselineDocument {
    std::int64_t schema_version = 0;
    std::string study;
    std::string arm;
    AblationContract contract;
    BaselineConfig config;
    std::vector<ValueEpisodeRow> rows;
    BaselineSummary summary;
    std::optional<std::string> code_commit;
    std::optional<std::string> platform;
    std::string notes;

    bool operator==(const BaselineDocument& other) const = default;
};

// Assemble the part 1 baseline document from measured rows and
// validate it before returning, as Python does.
BaselineDocument build_baseline_document(
    std::vector<ValueEpisodeRow> rows,
    std::int64_t simulations = kBaselineSimulations,
    std::optional<std::string> code_commit = std::nullopt,
    std::optional<std::string> platform = std::nullopt);

// Recompute a baseline document from its rows and refuse drift:
// every stored summary value must recompute, the rows must be the
// declared validation episodes in order, each row's simulator
// calls must equal decisions times the per-decision budget, and
// the embedded contract must be the R-08 contract. Timings are
// checked for shape and consistency with the stored percentiles,
// not re-measured. Returns the document.
BaselineDocument validate_baseline_document(
    const BaselineDocument& document);

// ------------------------------------------------------------ part 2 arms

// A value function over a live state, in contract units: the
// estimator-agnostic hook both arm players take, so the search
// logic stays free of the torch-backed estimator and is testable
// with known-answer value functions. Python signature:
// value_fn(body, food, heading, walls, width, height).
using ValueFunction = std::function<double(
    const std::vector<Cell>& body, Cell food, int heading,
    const MctsWalls& walls, int width, int height)>;

// The value_only arm: one-step lookahead, no tree, no rollouts.
// Each relative action is stepped once through the exact simulator
// transition (a food respawn after an eat is sampled from the
// player's seeded stream, as the open-loop tree samples it) and
// scored in contract units: food eaten on the step, plus gamma
// times the frozen estimator's value of the successor. Death scores
// exactly 0 future food, a win or timeout scores only the food
// eaten on the step, matching the oracle. Ties break in the fixed
// action order. The arm spends no simulator calls in the contract
// sense; its cost is the value evaluations, counted per decision.
class ValueOnlyPlayer {
public:
    ValueOnlyPlayer(ValueFunction value_fn, std::int64_t seed);

    // Contract-unit score of each relative action, indexed by
    // action (kStraight, kLeft, kRight). Throws std::runtime_error
    // on a finished episode (won board or step limit reached),
    // matching Python.
    std::array<double, 3> action_values(
        const MctsState& state, const MctsWalls& walls = {});
    int act(const MctsState& state, const MctsWalls& walls = {});
    std::int64_t last_value_evaluations() const {
        return last_value_evaluations_;
    }

private:
    ValueFunction value_fn_;
    PythonRandom rng_;
    std::int64_t last_value_evaluations_ = 0;
};

// The hybrid arm: UCT search with learned leaf evaluation.
// Identical selection, expansion and backpropagation to pure search
// at the same simulation budget; the one change is that a live leaf
// is scored by the frozen estimator (clipped to the contract range)
// instead of a greedy rollout. This is the trained-value-guided
// search hybrid: the search is untrained, the leaf value is
// trained, and the label says both.
class HybridPlayer {
public:
    HybridPlayer(std::int64_t simulations, ValueFunction value_fn,
                 std::int64_t seed, double c = 1.0);

    int act(const MctsState& state, const MctsWalls& walls = {});
    // act() plus the root's children in insertion order, for
    // differential comparison against the Python reference.
    MctsSearchResult search_with_stats(const MctsState& state,
                                       const MctsWalls& walls = {});
    std::int64_t last_value_evaluations() const;

private:
    MCTSPlayer player_;
};

// ------------------------------------------------------- ablation document

struct ValueArmSummary {
    std::int64_t episodes = 0;
    double mean_score = 0.0;
    double mean_steps = 0.0;
    std::int64_t total_simulator_calls = 0;
    std::int64_t total_value_evaluations = 0;
    std::int64_t decisions = 0;
    double simulator_calls_per_decision = 0.0;
    double value_evaluations_per_decision = 0.0;
    double p50_decision_seconds = 0.0;
    double p95_decision_seconds = 0.0;
    bool meets_wall_ceiling = false;

    bool operator==(const ValueArmSummary& other) const = default;
};

// Recompute one ablation arm's summary from its per-episode rows
// (Python summarize_arm_rows in value_search.py; the planning
// tradeoff module has a same-named summary over different rows).
ValueArmSummary summarize_value_arm_rows(
    const std::vector<ValueEpisodeRow>& rows);

// Per-episode score differences a - b on paired indices, with the
// ahead/tied/behind split (Python _paired_differences).
struct ValuePairedDifference {
    std::int64_t episodes = 0;
    std::vector<std::int64_t> score_differences;
    double mean_score_difference = 0.0;
    std::int64_t episodes_ahead = 0;
    std::int64_t episodes_tied = 0;
    std::int64_t episodes_behind = 0;

    bool operator==(const ValuePairedDifference& other) const =
        default;
};

ValuePairedDifference paired_value_differences(
    const std::vector<ValueEpisodeRow>& rows_a,
    const std::vector<ValueEpisodeRow>& rows_b);

struct AblationArmEntry {
    std::int64_t simulations_per_decision = 0;
    std::vector<ValueEpisodeRow> rows;
    ValueArmSummary summary;

    bool operator==(const AblationArmEntry& other) const = default;
};

// One split: rows, recomputed summaries and paired differences.
// Pure search and the hybrid are keyed by simulation budget;
// value-only spends neither budget, so it is played once per split
// and reported once, with its value evaluations as its compute.
struct AblationSplit {
    std::map<std::int64_t, AblationArmEntry> pure_search;
    std::map<std::int64_t, AblationArmEntry> hybrid;
    AblationArmEntry value_only;
    std::map<std::string, ValuePairedDifference> paired;

    bool operator==(const AblationSplit& other) const = default;
};

// Measured rows for one split, before assembly.
struct SplitArmRows {
    std::map<std::int64_t, std::vector<ValueEpisodeRow>> pure_search;
    std::map<std::int64_t, std::vector<ValueEpisodeRow>> hybrid;
    std::vector<ValueEpisodeRow> value_only;
};

struct AblationStatus {
    std::int64_t part = 2;
    bool value_estimator_trained = true;
    bool value_estimator_frozen_before_held_out = true;
    bool value_only_run = true;
    bool hybrid_run = true;
    bool test_read = true;
    std::int64_t test_reads = 1;
    bool tuning_on_test = false;
    bool performance_promotion = false;

    bool operator==(const AblationStatus& other) const = default;
};

struct AblationConfig {
    std::array<std::int64_t, 2> board = {0, 0};
    std::int64_t episode_max_steps = 0;
    std::vector<std::int64_t> simulation_budgets;
    double wall_seconds_ceiling = 0.0;
    std::int64_t rollout_steps = 0;
    std::int64_t episodes_per_split = 0;
    SplitRange validation;
    SplitRange test;
    std::string pairing;
    std::string compute_normalization;

    bool operator==(const AblationConfig& other) const = default;
};

struct AblationDocument {
    std::int64_t schema_version = 0;
    std::string study;
    std::string label;
    AblationContract contract;
    AblationStatus status;
    ValueManifest manifest;
    AblationConfig config;
    std::map<std::string, AblationSplit> splits;
    std::optional<std::string> code_commit;
    std::optional<std::string> platform;
    std::string notes;

    bool operator==(const AblationDocument& other) const = default;
};

// Assemble the part 2 ablation document from measured rows.
// split_rows maps each split name ("validation", "test") to its
// arm rows. The embedded part 1 contract is the design the study
// was declared under; its status block describes part 1 and is
// superseded by status here, which records what part 2 actually
// ran. The manifest is validated before it can enter the document,
// so an unfrozen or wrongly trained estimator cannot be reported
// as the study's estimator. The document is validated before
// returning, as Python does.
AblationDocument build_ablation_document(
    const std::map<std::string, SplitArmRows>& split_rows,
    const ValueManifest& manifest,
    std::optional<std::string> code_commit = std::nullopt,
    std::optional<std::string> platform = std::nullopt,
    std::string notes = "");

// Recompute an ablation document from its rows and refuse drift:
// every summary and paired difference must recompute from the
// stored rows, rows must be the declared split episodes in order
// with exact simulator-call accounting, the manifest must pass the
// frozen-estimator validation, and the status must record exactly
// one test read with no tuning on it. Returns the document.
AblationDocument validate_ablation_document(
    const AblationDocument& document);

}  // namespace narcade

#endif  // NARCADE_VALUE_SEARCH_HPP
