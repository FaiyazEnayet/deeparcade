// value_search_unit_test: parity tests for the native value-search
// remainder (native/src/value_search.cpp) against the Python
// reference in src/narcade/value_search.py.
//
// Expected values come from the Python reference: value-only
// action values on fixture, walled, tail-vacating, timeout,
// near-full and one-column boards at seeds 0 and 7 (the seeded
// food-respawn draw after an eat is part of the score), hybrid
// actions, root visits and leaf-evaluation counts at budgets 1, 3,
// 10 and 40 on the same boards and 40/80 on 12x12, and baseline
// and arm summaries for hand-built rows. The value function is the
// known-answer estimator max(0, 6 - manhattan(head, food)) +
// 0.01 * length on both sides. Tolerance is 1e-12: both sides do
// the same arithmetic in the same order.
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "narcade/value_search.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cout << "FAIL: " << what << '\n';
        ++failures;
    }
}

void check_close(double got, double want, const std::string& what) {
    if (std::fabs(got - want) > 1e-12) {
        std::cout << "FAIL: " << what << ": got " << got << ", want "
                  << want << '\n';
        ++failures;
    }
}

template <typename Fn>
void check_throws(Fn&& fn, const std::string& what) {
    bool threw = false;
    try {
        fn();
    } catch (const narcade::ValueSearchError&) {
        threw = true;
    }
    check(threw, what);
}

double known_value(const std::vector<narcade::Cell>& body,
                   narcade::Cell food, int, const narcade::MctsWalls&,
                   int, int) {
    const int distance = std::abs(body.back().r - food.r) +
                         std::abs(body.back().c - food.c);
    return std::max(0.0, 6.0 - distance) +
           0.01 * static_cast<double>(body.size());
}

narcade::MctsState state(int width, int height,
                        std::vector<narcade::Cell> body,
                        narcade::Cell food, int heading,
                        std::int64_t steps = 0,
                        std::int64_t max_steps = -1) {
    narcade::MctsState out;
    out.width = width;
    out.height = height;
    out.body = std::move(body);
    out.food = food;
    out.heading = heading;
    out.steps = steps;
    out.max_steps = max_steps;
    return out;
}

void check_value_only(const narcade::MctsState& board,
                      std::int64_t seed,
                      std::array<double, 3> want,
                      std::int64_t want_evaluations,
                      const std::string& what,
                      const narcade::MctsWalls& walls = {}) {
    narcade::ValueOnlyPlayer player(known_value, seed);
    const std::array<double, 3> got =
        player.action_values(board, walls);
    for (int action = 0; action < 3; ++action) {
        check_close(got[static_cast<std::size_t>(action)],
                    want[static_cast<std::size_t>(action)],
                    what + " action " + std::to_string(action));
    }
    check(player.last_value_evaluations() == want_evaluations,
          what + " value evaluations");
}

void check_hybrid(const narcade::MctsState& board,
                  std::int64_t simulations, std::int64_t seed,
                  int want_action, std::int64_t want_evaluations,
                  std::map<int, long long> want_visits,
                  const std::string& what) {
    narcade::HybridPlayer player(simulations, known_value, seed);
    const narcade::MctsSearchResult result =
        player.search_with_stats(board);
    check(result.action == want_action, what + " action");
    check(player.last_value_evaluations() == want_evaluations,
          what + " leaf evaluations");
    std::map<int, long long> visits;
    for (const narcade::MctsRootChild& child : result.root_children) {
        visits[child.action] = child.visits;
    }
    check(visits == want_visits, what + " root visits");
}

narcade::ValueEpisodeRow row(std::int64_t index, std::int64_t score,
                             std::int64_t steps,
                             std::int64_t budget,
                             std::int64_t evaluations) {
    narcade::ValueEpisodeRow out;
    out.index = index;
    out.score = score;
    out.steps = steps;
    out.decisions = steps;
    out.simulator_calls = steps * budget;
    out.value_evaluations = evaluations;
    for (std::int64_t i = 0; i < steps; ++i) {
        out.decision_seconds.push_back(0.01 * (i % 7 + 1));
    }
    return out;
}

std::vector<narcade::ValueEpisodeRow> split_rows(
    std::int64_t start, std::int64_t budget,
    std::int64_t evaluations_per_decision, std::int64_t episodes) {
    std::vector<narcade::ValueEpisodeRow> rows;
    for (std::int64_t i = 0; i < episodes; ++i) {
        rows.push_back(row(start + i, 20 + i, 10, budget,
                           10 * evaluations_per_decision));
    }
    return rows;
}

narcade::ValueManifest good_manifest() {
    narcade::ValueManifest manifest;
    manifest.kind = narcade::kValueManifestKind;
    manifest.schema_version = 1;
    manifest.label = narcade::kHybridLabel;
    manifest.frozen = true;
    manifest.value_units = narcade::kValueUnits;
    manifest.gamma = 0.95;
    manifest.encoder_variant = "age";
    manifest.board = {12, 12};
    // The committed runs/r08_value_estimator_manifest.json hashes.
    manifest.checkpoint_sha256 =
        "ce48dbab6ca4040049f4dd3bde7760595fc2168a132022618e30ea5c4e02"
        "70da";
    manifest.training_data_sha256 =
        "dfaf59d11188dc19a37ad911ea3a33b7ed30bb11f1924112bc7ab33bf7e"
        "36a7f";
    manifest.training_namespace = "train";
    manifest.training_start = 0;
    manifest.training_count = 1200;
    return manifest;
}

}  // namespace

int main() {
    using namespace narcade;

    const MctsState food_ahead =
        state(5, 5, {{2, 0}, {2, 1}, {2, 2}}, {2, 3}, 1);
    const MctsState food_left =
        state(5, 5, {{2, 0}, {2, 1}, {2, 2}}, {1, 2}, 1);
    const MctsState wall_ahead =
        state(5, 5, {{2, 2}, {2, 3}, {2, 4}}, {0, 4}, 1);
    const MctsState tail_vacates = state(
        5, 5, {{2, 0}, {1, 0}, {1, 1}, {1, 2}, {2, 2}, {2, 1}},
        {4, 4}, 3);
    const MctsState timeout_eat = state(
        5, 5, {{2, 0}, {2, 1}, {2, 2}}, {2, 3}, 1, 9, 10);
    const MctsState timeout_noeat = state(
        5, 5, {{2, 0}, {2, 1}, {2, 2}}, {0, 0}, 1, 9, 10);
    const MctsState near_full =
        state(2, 2, {{0, 0}, {0, 1}, {1, 1}}, {1, 0}, 2);
    const MctsState one_column = state(1, 3, {{0, 0}}, {2, 0}, 2);

    // Value-only frozen Python action values. The seed changes the
    // sampled respawn after the food_ahead eat, and the score with
    // it, exactly as Python.
    check_value_only(food_ahead, 0, {3.888, 3.8285, 3.8285}, 3,
                     "food_ahead seed 0");
    check_value_only(food_ahead, 7, {5.788, 3.8285, 3.8285}, 3,
                     "food_ahead seed 7");
    check_value_only(food_left, 0, {3.8285, 3.888, 3.8285}, 3,
                     "food_left");
    check_value_only(wall_ahead, 0, {0.0, 4.7785, 2.8785}, 2,
                     "wall_ahead");
    check_value_only(tail_vacates, 0, {0.057, 1.957, 0.0}, 2,
                     "tail_vacates");
    check_value_only(timeout_eat, 0, {1.0, 0.0, 0.0}, 0,
                     "timeout eat counts, no future value");
    check_value_only(timeout_noeat, 0, {0.0, 0.0, 0.0}, 0,
                     "timeout without eat");
    check_value_only(near_full, 0, {0.0, 0.0, 1.0}, 0,
                     "full-board win scores the eat only");
    check_value_only(one_column, 0, {4.7595, 0.0, 0.0}, 1,
                     "one-column board");
    MctsWalls walls;
    walls.insert(mcts_cell_key(2, 3));
    check_value_only(state(5, 5, {{2, 0}, {2, 1}, {2, 2}}, {2, 4}, 1),
                     0, {0.0, 2.8785, 2.8785}, 2, "walled ahead",
                     walls);

    // Predictions clip to the contract range before scoring.
    {
        ValueOnlyPlayer high(
            [](const std::vector<Cell>&, Cell, int,
               const MctsWalls&, int, int) { return 100.0; },
            3);
        const std::array<double, 3> got =
            high.action_values(food_ahead);
        check_close(got[0], 19.999999999999982, "clip high eat");
        check_close(got[1], 18.999999999999982, "clip high turn");
        ValueOnlyPlayer low(
            [](const std::vector<Cell>&, Cell, int,
               const MctsWalls&, int, int) { return -5.0; },
            3);
        const std::array<double, 3> low_got =
            low.action_values(food_ahead);
        check_close(low_got[0], 1.0, "clip low eat");
        check_close(low_got[1], 0.0, "clip low turn");
    }

    // A finished episode is refused, and a non-finite prediction
    // is refused instead of poisoning the scores.
    {
        ValueOnlyPlayer player(known_value, 0);
        bool threw = false;
        try {
            player.action_values(
                state(5, 5, {{2, 0}, {2, 1}, {2, 2}}, {-1, -1}, 1));
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "value-only refuses a won board");
        threw = false;
        try {
            player.action_values(state(5, 5,
                                       {{2, 0}, {2, 1}, {2, 2}},
                                       {2, 3}, 1, 10, 10));
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "value-only refuses the step limit");
        ValueOnlyPlayer nan_player(
            [](const std::vector<Cell>&, Cell, int,
               const MctsWalls&, int, int) {
                return std::numeric_limits<double>::quiet_NaN();
            },
            0);
        threw = false;
        try {
            nan_player.action_values(food_ahead);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "value-only refuses a NaN prediction");
    }

    // Hybrid frozen Python actions, root visits and leaf counts.
    check_hybrid(food_ahead, 1, 0, 1, 1, {{1, 1}},
                 "hybrid food_ahead 1");
    check_hybrid(food_ahead, 3, 11, 1, 3, {{1, 1}, {2, 1}, {0, 1}},
                 "hybrid food_ahead 3");
    check_hybrid(food_ahead, 10, 0, 2, 10, {{1, 3}, {2, 4}, {0, 3}},
                 "hybrid food_ahead 10");
    check_hybrid(food_ahead, 40, 11, 0, 34,
                 {{1, 10}, {2, 11}, {0, 19}},
                 "hybrid food_ahead 40");
    check_hybrid(food_left, 40, 0, 1, 35, {{1, 17}, {0, 16}, {2, 7}},
                 "hybrid food_left 40");
    check_hybrid(wall_ahead, 40, 0, 1, 28, {{1, 34}, {2, 5}, {0, 1}},
                 "hybrid wall_ahead 40");
    check_hybrid(tail_vacates, 40, 0, 1, 25,
                 {{1, 37}, {2, 1}, {0, 2}}, "hybrid tail 40");
    check_hybrid(timeout_eat, 40, 0, 0, 0,
                 {{1, 3}, {2, 3}, {0, 34}},
                 "hybrid timeout eat spends no leaf value");
    check_hybrid(timeout_noeat, 40, 0, 1, 0,
                 {{1, 14}, {2, 13}, {0, 13}},
                 "hybrid timeout noeat");
    check_hybrid(near_full, 10, 2, 2, 3, {{0, 1}, {1, 1}, {2, 8}},
                 "hybrid near-full win board");
    const MctsState board12 = state(12, 12, {{6, 4}, {6, 5}, {6, 6}},
                                    {6, 9}, 1, 0, 300);
    check_hybrid(board12, 40, 5, 0, 40, {{2, 2}, {1, 2}, {0, 36}},
                 "hybrid 12x12 40");
    check_hybrid(board12, 80, 5, 0, 80, {{2, 3}, {1, 3}, {0, 74}},
                 "hybrid 12x12 80");

    // Malformed states are refused instead of read out of bounds.
    {
        ValueOnlyPlayer player(known_value, 0);
        check_throws(
            [&] { player.action_values(state(5, 5, {}, {2, 3}, 1)); },
            "value-only refuses an empty body");
        check_throws(
            [&] {
                player.action_values(
                    state(5, 5, {{2, 2}}, {2, 3}, 7));
            },
            "value-only refuses a bad heading");
        HybridPlayer hybrid(10, known_value, 0);
        check_throws([&] { hybrid.act(state(5, 5, {}, {2, 3}, 1)); },
                     "hybrid refuses an empty body");
    }

    // Compute budgets and ledger.
    {
        const ComputeBudget budget(40);
        check(budget.wall_seconds == 0.10 &&
                  budget.rollout_steps == 100,
              "budget defaults");
        check_throws([] { ComputeBudget(0); }, "budget zero calls");
        check_throws([] { ComputeBudget(40, 0.0); },
                     "budget zero wall");
        check_throws(
            [] {
                ComputeBudget(40,
                              std::numeric_limits<double>::infinity());
            },
            "budget infinite wall");
        check_throws([] { ComputeBudget(40, 0.1, 0); },
                     "budget zero rollout steps");
        const std::map<std::string, ComputeBudget> matched = {
            {"pure_search", ComputeBudget(40)},
            {"value_only", ComputeBudget(40)},
            {"hybrid", ComputeBudget(40)}};
        check(require_matched_budgets(matched) == ComputeBudget(40),
              "matched budgets");
        std::map<std::string, ComputeBudget> unmatched = matched;
        unmatched["hybrid"] = ComputeBudget(80);
        check_throws([&] { require_matched_budgets(unmatched); },
                     "unmatched budgets refused");
        std::map<std::string, ComputeBudget> missing = matched;
        missing.erase("hybrid");
        check_throws([&] { require_matched_budgets(missing); },
                     "missing arm refused");
        const std::map<std::string, ComputeBudget> unbuilt = {
            {"pure_search", ComputeBudget{}},
            {"value_only", ComputeBudget{}},
            {"hybrid", ComputeBudget{}}};
        check_throws([&] { require_matched_budgets(unbuilt); },
                     "default budgets refused");
        std::map<std::string, ComputeBudget> extra = matched;
        extra["other"] = ComputeBudget(40);
        check_throws([&] { require_matched_budgets(extra); },
                     "unknown arm refused");

        ComputeLedger ledger;
        ledger.record_decision(40, 3);
        ledger.record_decision(40, 5);
        check(ledger.decisions == 2 &&
                  ledger.simulator_calls == 80 &&
                  ledger.value_evaluations == 8,
              "ledger totals");
        check_close(ledger.simulator_calls_per_decision(), 40.0,
                    "ledger simulator rate");
        check_close(ledger.value_evaluations_per_decision(), 4.0,
                    "ledger value rate");
        check_throws([&] { ledger.record_decision(-1, 0); },
                     "ledger negative refused");
        ledger.check_decision(budget, 40, 0.10);
        check_throws([&] { ledger.check_decision(budget, 41, 0.01); },
                     "ledger over-budget calls refused");
        check_throws([&] { ledger.check_decision(budget, 40, 0.11); },
                     "ledger over-ceiling time refused");
    }

    // Manifest validation fails closed on every drift.
    {
        validate_value_manifest(good_manifest());
        ValueManifest manifest = good_manifest();
        manifest.frozen = false;
        check_throws([&] { validate_value_manifest(manifest); },
                     "unfrozen manifest refused");
        manifest = good_manifest();
        manifest.training_namespace = "validation";
        check_throws([&] { validate_value_manifest(manifest); },
                     "validation-trained manifest refused");
        manifest = good_manifest();
        manifest.gamma = 0.9;
        check_throws([&] { validate_value_manifest(manifest); },
                     "wrong gamma refused");
        manifest = good_manifest();
        manifest.checkpoint_sha256 = std::string(64, '0');
        check_throws([&] { validate_value_manifest(manifest); },
                     "placeholder hash refused");
        manifest = good_manifest();
        manifest.checkpoint_sha256 = std::string(63, 'a');
        check_throws([&] { validate_value_manifest(manifest); },
                     "short hash refused");
        manifest = good_manifest();
        manifest.encoder_variant = "wide";
        check_throws([&] { validate_value_manifest(manifest); },
                     "unknown encoder refused");
        manifest = good_manifest();
        manifest.label = "trained Grandmaster";
        check_throws([&] { validate_value_manifest(manifest); },
                     "renamed hybrid refused");
        manifest = good_manifest();
        manifest.training_count = 0;
        check_throws([&] { validate_value_manifest(manifest); },
                     "empty training range refused");
    }

    // Contract build and drift refusal.
    {
        const AblationContract contract = build_ablation_contract();
        validate_ablation_contract(contract);
        check(contract.study == "R-08" &&
                  contract.arms.size() == 3 &&
                  contract.validation.start == 700 &&
                  contract.test.start == 4100 &&
                  !contract.status.test_read,
              "contract shape");
        AblationContract drifted = contract;
        drifted.status.test_read = true;
        check_throws([&] { validate_ablation_contract(drifted); },
                     "part 1 test read refused");
        drifted = contract;
        drifted.arms = {"pure_search", "hybrid"};
        check_throws([&] { validate_ablation_contract(drifted); },
                     "dropped arm refused");
        drifted = contract;
        drifted.test.start = 4000;
        check_throws([&] { validate_ablation_contract(drifted); },
                     "moved split refused");
    }

    // Percentile nearest-rank rule.
    check_close(value_percentile({0.03, 0.01, 0.02, 0.05, 0.04}, 0.0),
                0.01, "percentile q0");
    check_close(value_percentile({0.03, 0.01, 0.02, 0.05, 0.04}, 0.5),
                0.03, "percentile q50");
    check_close(
        value_percentile({0.03, 0.01, 0.02, 0.05, 0.04}, 0.95), 0.05,
        "percentile q95");
    check_throws([] { value_percentile({}, 0.5); },
                 "percentile empty refused");
    check_throws([] { value_percentile({0.01}, 1.5); },
                 "percentile q refused");

    // Baseline summary and document round-trip.
    {
        const std::vector<ValueEpisodeRow> rows = {
            row(700, 32, 10, 40, 0), row(701, 25, 8, 40, 0),
            row(702, 28, 9, 40, 0)};
        const BaselineSummary summary = summarize_baseline_rows(rows);
        check(summary.episodes == 3 &&
                  summary.total_simulator_calls == 1080 &&
                  summary.decisions == 27 &&
                  summary.meets_wall_ceiling,
              "baseline summary counts");
        check_close(summary.mean_score, 28.333333333333332,
                    "baseline mean score");
        check_close(summary.mean_steps, 9.0, "baseline mean steps");
        check_close(summary.p50_decision_seconds, 0.03,
                    "baseline p50");
        check_close(summary.p95_decision_seconds, 0.07,
                    "baseline p95");

        BaselineDocument document = build_baseline_document(rows);
        validate_baseline_document(document);
        BaselineDocument tampered = document;
        tampered.summary.mean_score += 1.0;
        check_throws([&] { validate_baseline_document(tampered); },
                     "tampered baseline summary refused");
        tampered = document;
        tampered.rows[0].simulator_calls += 40;
        check_throws([&] { validate_baseline_document(tampered); },
                     "tampered baseline calls refused");
        tampered = document;
        tampered.rows[1].index = 705;
        check_throws([&] { validate_baseline_document(tampered); },
                     "wrong baseline index refused");
        tampered = document;
        tampered.config.simulations_per_decision = 50;
        check_throws([&] { validate_baseline_document(tampered); },
                     "unbudgeted baseline refused");
    }

    // Ablation summaries, paired differences and document
    // round-trip over both splits.
    {
        std::vector<ValueEpisodeRow> rows = {
            row(700, 32, 10, 40, 20), row(701, 25, 8, 40, 16),
            row(702, 28, 9, 40, 18)};
        const ValueArmSummary summary = summarize_value_arm_rows(rows);
        check(summary.total_value_evaluations == 54 &&
                  summary.decisions == 27,
              "arm summary counts");
        check_close(summary.simulator_calls_per_decision, 40.0,
                    "arm simulator rate");
        check_close(summary.value_evaluations_per_decision, 2.0,
                    "arm value rate");

        std::vector<ValueEpisodeRow> other = rows;
        other[0].score += 1;
        other[1].score -= 2;
        const ValuePairedDifference paired =
            paired_value_differences(rows, other);
        check(paired.score_differences ==
                  std::vector<std::int64_t>({-1, 2, 0}) &&
                  paired.episodes_ahead == 1 &&
                  paired.episodes_tied == 1 &&
                  paired.episodes_behind == 1,
              "paired split");
        check_close(paired.mean_score_difference, 1.0 / 3.0,
                    "paired mean");
        other[0].index = 999;
        check_throws([&] { paired_value_differences(rows, other); },
                     "unpaired indices refused");

        std::map<std::string, SplitArmRows> splits;
        for (const auto& [name, start] :
             std::map<std::string, std::int64_t>{
                 {"validation", 700}, {"test", 4100}}) {
            SplitArmRows arm_rows;
            arm_rows.pure_search[40] = split_rows(start, 40, 0, 3);
            arm_rows.pure_search[80] = split_rows(start, 80, 0, 3);
            arm_rows.hybrid[40] = split_rows(start, 40, 2, 3);
            arm_rows.hybrid[80] = split_rows(start, 80, 4, 3);
            arm_rows.value_only = split_rows(start, 0, 2, 3);
            splits[name] = arm_rows;
        }
        AblationDocument document =
            build_ablation_document(splits, good_manifest());
        validate_ablation_document(document);
        check(document.config.episodes_per_split == 3 &&
                  document.splits.at("test")
                          .paired.at("hybrid_minus_pure_search_40")
                          .episodes == 3,
              "ablation document shape");

        AblationDocument tampered = document;
        tampered.splits["validation"]
            .hybrid[40]
            .summary.mean_score += 1.0;
        check_throws([&] { validate_ablation_document(tampered); },
                     "tampered ablation summary refused");
        tampered = document;
        tampered.splits["test"].pure_search[40].rows[0]
            .value_evaluations = 1;
        check_throws([&] { validate_ablation_document(tampered); },
                     "pure search value evaluations refused");
        tampered = document;
        tampered.status.test_reads = 2;
        check_throws([&] { validate_ablation_document(tampered); },
                     "second test read refused");
        tampered = document;
        tampered.splits["validation"]
            .paired["hybrid_minus_pure_search_40"]
            .episodes_ahead += 1;
        check_throws([&] { validate_ablation_document(tampered); },
                     "tampered paired difference refused");
        std::map<std::string, SplitArmRows> missing = splits;
        missing.erase("test");
        check_throws(
            [&] { build_ablation_document(missing, good_manifest()); },
            "missing split refused");
    }

    if (failures == 0) {
        std::cout << "value_search_unit_test: all checks passed\n";
        return 0;
    }
    std::cout << "value_search_unit_test: " << failures
              << " failures\n";
    return 1;
}
