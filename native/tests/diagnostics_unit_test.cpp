// Unit tests for narcade_diagnostics: JsonWriter, CsvWriter, BFS reachability,
// state integrity checks, terminal cause classification, hashing, and replay.
#include "narcade/diagnostics.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "narcade/policies.hpp"
#include "narcade/snake.hpp"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::cerr << "FAIL: " << msg << "\n";
    }
}

void test_json_writer() {
    narcade::JsonWriter jw(false);
    jw.begin_object()
        .kv_string("name", "a\"b\\c\nd")
        .kv_int("count", -42)
        .kv_uint("u", 99)
        .kv_bool("ok", true)
        .kv_null("empty")
        .kv_double("pi", 3.1415926, 4)
        .kv_double("nan", std::numeric_limits<double>::quiet_NaN(), 2)
        .key("arr")
        .begin_array()
        .int_value(1)
        .double_value(2.50, 2)
        .string_value("x")
        .end_array()
        .end_object();
    check(jw.balanced(), "json writer balanced");
    const std::string s = jw.str();
    check(s.find("\"name\":\"a\\\"b\\\\c\\nd\"") != std::string::npos,
          "json escaping");
    check(s.find("\"nan\":null") != std::string::npos, "json nan -> null");
    check(s.find("\"pi\":3.1416") != std::string::npos, "json double rounding");
    check(s.find("\"arr\":[1,2.5,\"x\"]") != std::string::npos,
          "json array trimmed trailing zeros");

    bool threw = false;
    try {
        narcade::JsonWriter bad(false);
        bad.begin_object().end_array();
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "json mismatched scope throws");

    threw = false;
    try {
        narcade::JsonWriter bad(false);
        bad.begin_object().key("k").end_object();
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "json dangling key throws");
}

void test_csv_writer() {
    narcade::CsvWriter cw;
    cw.header({"id", "note", "score"});
    cw.row({"alpha", "simple", "10"});
    cw.row({"beta", "has, comma and \"quote\"", "20"});
    const std::string out = cw.str();
    check(out.find("id,note,score\n") == 0, "csv header present");
    check(out.find("\"has, comma and \"\"quote\"\"\"") != std::string::npos,
          "csv quotes escaped");

    bool threw = false;
    try {
        cw.row({"only_two", "cols"});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "csv column mismatch throws");
}

void test_reachability_and_integrity() {
    narcade::SnakeEnv env(10, 10, 123);
    const auto integ = narcade::check_env_integrity(env);
    check(integ.ok, "fresh env passes integrity");
    check(integ.violations.empty(), "fresh env has no violations");

    const auto reach = narcade::analyze_reachability(env);
    check(reach.total_cells == 100, "reach total_cells == 100");
    check(reach.occupied_cells == static_cast<int>(env.body().size()),
          "reach occupied matches body length");
    check(reach.free_cells == 100 - reach.occupied_cells,
          "reach free_cells exact");
    check(reach.reachable_from_head == reach.free_cells,
          "fresh open board fully reachable");
    check(reach.food_reachable, "fresh board food reachable");
    check(reach.connected_components == 1, "fresh board single component");
    check(reach.safe_action_count == 3, "fresh board all 3 actions safe");
    check(!reach.is_trap_state, "fresh board not trapped");

    const std::string rjson = narcade::reachability_to_json(reach);
    check(rjson.find("\"total_cells\": 100") != std::string::npos,
          "reachability json has total_cells");

    const auto h1 = narcade::hash_env_state(env);
    narcade::SnakeEnv env_copy(10, 10, 123);
    check(h1 == narcade::hash_env_state(env_copy),
          "identical states produce identical hash");
    env_copy.step(narcade::kStraight);
    check(h1 != narcade::hash_env_state(env_copy),
          "step changes state hash");
}

void test_body_path_validator() {
    check(narcade::is_valid_body_path({{2, 2}, {2, 3}, {2, 4}}, 6, 6),
          "valid horizontal path accepted");
    check(!narcade::is_valid_body_path({{2, 2}, {2, 4}}, 6, 6),
          "gap in path rejected");
    check(!narcade::is_valid_body_path({{2, 2}, {2, 3}, {2, 2}}, 6, 6),
          "duplicate cell rejected");
    check(!narcade::is_valid_body_path({{-1, 0}}, 6, 6),
          "out of bounds rejected");
    check(!narcade::is_valid_body_path({}, 6, 6), "empty body rejected");
}

void test_replay_and_diagnose() {
    narcade::SnakeEnv sim(10, 10, 777);
    std::vector<int> actions;
    while (!sim.done() && actions.size() < 200) {
        const int a = narcade::GreedyPolicy::act(sim);
        actions.push_back(a);
        sim.step(a);
    }

    const auto rep =
        narcade::replay_and_diagnose(10, 10, 777, actions, /*double_reset=*/false);
    check(rep.valid, "valid greedy trace passes replay");
    check(rep.final_score == sim.score(), "replay score matches live env");
    check(rep.total_steps == sim.steps(), "replay steps match live env");
    check(rep.steps.size() == actions.size(), "replay step count matches");
    check(rep.board_coverage_peak > 0.0 && rep.board_coverage_peak <= 1.0,
          "coverage peak in (0, 1]");

    const std::string json = narcade::trace_report_to_json(rep, true);
    check(json.find("\"valid\": true") != std::string::npos,
          "trace report json valid");

    // Invalid action should be caught cleanly.
    const auto bad =
        narcade::replay_and_diagnose(10, 10, 777, {0, 9, 0}, false);
    check(!bad.valid, "invalid action fails replay");
    check(!bad.error.empty(), "invalid action populates error");

    // Wall death classification.
    narcade::SnakeEnv wall_env(6, 6, 42);
    narcade::StepResult last;
    std::string cause;
    for (int i = 0; i < 20 && !wall_env.done(); ++i) {
        const auto before = wall_env;
        last = wall_env.step(narcade::kStraight);
        if (last.done) {
            cause = narcade::classify_terminal_cause(before, narcade::kStraight,
                                                     last);
        }
    }
    check(wall_env.done(), "straight moves terminate on small board");
    check(cause == "wall", "straight run terminates via wall");
}

}  // namespace

int main() {
    test_json_writer();
    test_csv_writer();
    test_reachability_and_integrity();
    test_body_path_validator();
    test_replay_and_diagnose();

    std::cout << "diagnostics_unit_test: " << g_checks << " checks, "
              << g_failures << " failures\n";
    return g_failures == 0 ? 0 : 1;
}
