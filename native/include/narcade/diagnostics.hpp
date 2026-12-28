// Diagnostics: structured JSON/CSV writers, episode replay validation,
// and reachability/hazard graph analysis over SnakeEnv states.
#ifndef NARCADE_DIAGNOSTICS_HPP
#define NARCADE_DIAGNOSTICS_HPP

#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "narcade/snake.hpp"

namespace narcade {

// Deterministic RFC-8259 JSON serializer with no external dependencies.
// Handles nested objects/arrays, string escaping, finite-float guards,
// and configurable decimal precision.
class JsonWriter {
public:
    explicit JsonWriter(bool pretty = true, int indent_width = 2);

    JsonWriter& begin_object();
    JsonWriter& end_object();
    JsonWriter& begin_array();
    JsonWriter& end_array();

    JsonWriter& key(const std::string& k);
    JsonWriter& null_value();
    JsonWriter& bool_value(bool v);
    JsonWriter& int_value(std::int64_t v);
    JsonWriter& uint_value(std::uint64_t v);
    JsonWriter& double_value(double v, int precision = 6);
    JsonWriter& string_value(const std::string& v);

    JsonWriter& kv_null(const std::string& k);
    JsonWriter& kv_bool(const std::string& k, bool v);
    JsonWriter& kv_int(const std::string& k, std::int64_t v);
    JsonWriter& kv_uint(const std::string& k, std::uint64_t v);
    JsonWriter& kv_double(const std::string& k, double v, int precision = 6);
    JsonWriter& kv_string(const std::string& k, const std::string& v);

    std::string str() const { return out_.str(); }
    bool balanced() const { return stack_.empty() && !expect_value_; }

    static std::string escape_string(const std::string& input);

private:
    enum class Scope { Object, Array };
    struct Frame {
        Scope scope;
        std::size_t count = 0;
    };

    void write_indent();
    void before_value();

    bool pretty_;
    int indent_width_;
    bool expect_value_ = false;
    std::vector<Frame> stack_;
    std::ostringstream out_;
};

// RFC-4180 CSV serializer with proper quoting for commas, quotes, and newlines.
class CsvWriter {
public:
    CsvWriter() = default;

    CsvWriter& header(const std::vector<std::string>& cols);
    CsvWriter& row(const std::vector<std::string>& fields);
    std::string str() const { return out_.str(); }

    static std::string escape_field(const std::string& field);

private:
    std::size_t expected_cols_ = 0;
    bool has_header_ = false;
    std::ostringstream out_;
};

// Reachability and local hazard summary for a single SnakeEnv state.
struct BoardReachability {
    int total_cells = 0;
    int occupied_cells = 0;
    int free_cells = 0;
    int reachable_from_head = 0;
    double reachable_fraction = 0.0;
    bool food_reachable = false;
    bool tail_reachable = false;
    int safe_action_count = 0;
    int straight_space = 0;
    int left_space = 0;
    int right_space = 0;
    int connected_components = 0;
    int min_wall_distance = 0;
    bool is_trap_state = false;
};

// Compute exact BFS flood-fill reachability from the snake's head.
// Tail cell is treated as passable when checking moves that do not eat food.
BoardReachability analyze_reachability(const SnakeEnv& env);

// Compute flood-fill free area after hypothetically taking a single relative
// action (kStraight, kLeft, kRight). Returns 0 if the action causes instant death.
int post_action_space(const SnakeEnv& env, int action);

// Return the Manhattan distance between two board cells.
int manhattan_distance(const Cell& a, const Cell& b);

// Check structural integrity invariants of a live SnakeEnv snapshot.
struct StateIntegrityReport {
    bool ok = true;
    std::vector<std::string> violations;
};

StateIntegrityReport check_env_integrity(const SnakeEnv& env);

// Detailed per-step diagnostic trace produced during episode replay validation.
struct EpisodeStepDiagnostic {
    std::int64_t step_index = 0;
    int state_before = 0;
    int action = 0;
    double reward = 0.0;
    bool done = false;
    std::optional<std::string> reason;
    int score_after = 0;
    std::size_t body_len_after = 0;
    int safe_actions_before = 0;
    int chosen_post_space = 0;
    int food_dist_before = -1;
    int food_dist_after = -1;
    bool ate_food = false;
    bool was_trap_move = false;
};

// Summary metrics from validating a full action trace against SnakeEnv.
struct EpisodeTraceReport {
    bool valid = true;
    std::string error;
    int width = 0;
    int height = 0;
    std::int64_t seed = 0;
    int final_score = 0;
    std::int64_t total_steps = 0;
    double total_reward = 0.0;
    std::string terminal_reason;
    int food_events = 0;
    double mean_steps_per_food = 0.0;
    int max_steps_between_food = 0;
    int trap_moves = 0;
    int forced_moves = 0;
    int closest_food_misses = 0;
    double mean_safe_actions = 0.0;
    double board_coverage_peak = 0.0;
    std::vector<EpisodeStepDiagnostic> steps;
};

// Replay an explicit action sequence on a fresh SnakeEnv(width, height, seed)
// and compute full step-by-step integrity and hazard metrics.
// Mirrors evaluate.py's double-reset convention when `double_reset` is true.
EpisodeTraceReport replay_and_diagnose(int width, int height,
                                       std::int64_t seed,
                                       const std::vector<int>& actions,
                                       bool double_reset = false,
                                       std::int64_t max_steps = -1);

// Serialize an EpisodeTraceReport as JSON.
std::string trace_report_to_json(const EpisodeTraceReport& report,
                                 bool include_steps = true);

// Serialize a BoardReachability summary as JSON.
std::string reachability_to_json(const BoardReachability& reach);

// Check whether a sequence of board cells forms a valid simple path where
// consecutive cells are orthogonally adjacent and within bounds.
bool is_valid_body_path(const std::vector<Cell>& body, int width, int height);

// Classify the terminal death mode when an action causes termination.
// Returns "wall", "self", "win", "timeout", or "none".
std::string classify_terminal_cause(const SnakeEnv& env_before, int action,
                                    const StepResult& result);

// Compute a deterministic FNV-1a 64-bit digest over a SnakeEnv snapshot
// (dimensions, heading, score, steps, done, food, ordered body).
std::uint64_t hash_env_state(const SnakeEnv& env);

}  // namespace narcade

#endif  // NARCADE_DIAGNOSTICS_HPP
