#include "narcade/diagnostics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_set>

namespace narcade {

namespace {

// Matches snake.py DIRS: 0=up, 1=right, 2=down, 3=left.
constexpr std::array<int, 4> kDirR = {-1, 0, 1, 0};
constexpr std::array<int, 4> kDirC = {0, 1, 0, -1};

int next_heading_for(int heading, int action) {
    if (action == kStraight) return heading;
    if (action == kLeft) return (heading + 3) % 4;
    if (action == kRight) return (heading + 1) % 4;
    throw std::invalid_argument("action must be 0, 1, or 2");
}

bool in_bounds(int r, int c, int width, int height) {
    return r >= 0 && r < height && c >= 0 && c < width;
}

int cell_idx(int r, int c, int width) { return r * width + c; }

void fnv1a_mix(std::uint64_t& h, std::uint64_t value) {
    constexpr std::uint64_t kPrime = 1099511628211ULL;
    for (int i = 0; i < 8; ++i) {
        h ^= (value >> (i * 8)) & 0xFFULL;
        h *= kPrime;
    }
}

}  // namespace

// ---- JsonWriter --------------------------------------------------------

JsonWriter::JsonWriter(bool pretty, int indent_width)
    : pretty_(pretty), indent_width_(indent_width < 0 ? 0 : indent_width) {}

std::string JsonWriter::escape_string(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 2);
    for (unsigned char ch : input) {
        switch (ch) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (ch < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", ch);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

void JsonWriter::write_indent() {
    if (!pretty_) return;
    const int spaces = static_cast<int>(stack_.size()) * indent_width_;
    for (int i = 0; i < spaces; ++i) out_.put(' ');
}

void JsonWriter::before_value() {
    if (stack_.empty()) return;
    Frame& top = stack_.back();
    if (top.scope == Scope::Array) {
        if (top.count > 0) out_.put(',');
        if (pretty_) {
            out_.put('\n');
            write_indent();
        }
        ++top.count;
    } else if (expect_value_) {
        expect_value_ = false;
    } else {
        throw std::logic_error("JsonWriter object value without preceding key");
    }
}

JsonWriter& JsonWriter::begin_object() {
    before_value();
    out_.put('{');
    stack_.push_back({Scope::Object, 0});
    return *this;
}

JsonWriter& JsonWriter::end_object() {
    if (stack_.empty() || stack_.back().scope != Scope::Object) {
        throw std::logic_error("JsonWriter unmatched end_object");
    }
    if (expect_value_) {
        throw std::logic_error("JsonWriter key missing value at end_object");
    }
    const std::size_t count = stack_.back().count;
    stack_.pop_back();
    if (pretty_ && count > 0) {
        out_.put('\n');
        write_indent();
    }
    out_.put('}');
    return *this;
}

JsonWriter& JsonWriter::begin_array() {
    before_value();
    out_.put('[');
    stack_.push_back({Scope::Array, 0});
    return *this;
}

JsonWriter& JsonWriter::end_array() {
    if (stack_.empty() || stack_.back().scope != Scope::Array) {
        throw std::logic_error("JsonWriter unmatched end_array");
    }
    const std::size_t count = stack_.back().count;
    stack_.pop_back();
    if (pretty_ && count > 0) {
        out_.put('\n');
        write_indent();
    }
    out_.put(']');
    return *this;
}

JsonWriter& JsonWriter::key(const std::string& k) {
    if (stack_.empty() || stack_.back().scope != Scope::Object) {
        throw std::logic_error("JsonWriter key outside object");
    }
    if (expect_value_) {
        throw std::logic_error("JsonWriter consecutive keys without value");
    }
    Frame& top = stack_.back();
    if (top.count > 0) out_.put(',');
    if (pretty_) {
        out_.put('\n');
        write_indent();
    }
    ++top.count;
    out_.put('"');
    out_ << escape_string(k);
    out_ << (pretty_ ? "\": " : "\":");
    expect_value_ = true;
    return *this;
}

JsonWriter& JsonWriter::null_value() {
    before_value();
    out_ << "null";
    return *this;
}

JsonWriter& JsonWriter::bool_value(bool v) {
    before_value();
    out_ << (v ? "true" : "false");
    return *this;
}

JsonWriter& JsonWriter::int_value(std::int64_t v) {
    before_value();
    out_ << v;
    return *this;
}

JsonWriter& JsonWriter::uint_value(std::uint64_t v) {
    before_value();
    out_ << v;
    return *this;
}

JsonWriter& JsonWriter::double_value(double v, int precision) {
    before_value();
    if (!std::isfinite(v)) {
        out_ << "null";
        return *this;
    }
    if (v == 0.0) v = 0.0;  // avoid "-0"
    std::ostringstream tmp;
    tmp << std::fixed << std::setprecision(precision < 0 ? 0 : precision) << v;
    std::string s = tmp.str();
    if (s.find('.') != std::string::npos) {
        while (s.size() > 1 && s.back() == '0') s.pop_back();
        if (s.back() == '.') s.pop_back();
    }
    if (s == "-0") s = "0";
    out_ << s;
    return *this;
}

JsonWriter& JsonWriter::string_value(const std::string& v) {
    before_value();
    out_.put('"');
    out_ << escape_string(v);
    out_.put('"');
    return *this;
}

JsonWriter& JsonWriter::kv_null(const std::string& k) {
    return key(k).null_value();
}

JsonWriter& JsonWriter::kv_bool(const std::string& k, bool v) {
    return key(k).bool_value(v);
}

JsonWriter& JsonWriter::kv_int(const std::string& k, std::int64_t v) {
    return key(k).int_value(v);
}

JsonWriter& JsonWriter::kv_uint(const std::string& k, std::uint64_t v) {
    return key(k).uint_value(v);
}

JsonWriter& JsonWriter::kv_double(const std::string& k, double v,
                                  int precision) {
    return key(k).double_value(v, precision);
}

JsonWriter& JsonWriter::kv_string(const std::string& k, const std::string& v) {
    return key(k).string_value(v);
}

// ---- CsvWriter ---------------------------------------------------------

std::string CsvWriter::escape_field(const std::string& field) {
    bool needs_quote = false;
    for (char c : field) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            needs_quote = true;
            break;
        }
    }
    if (!needs_quote) return field;
    std::string out;
    out.reserve(field.size() + 2);
    out.push_back('"');
    for (char c : field) {
        if (c == '"') out.push_back('"');
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

CsvWriter& CsvWriter::header(const std::vector<std::string>& cols) {
    if (has_header_) {
        throw std::logic_error("CsvWriter header already written");
    }
    expected_cols_ = cols.size();
    has_header_ = true;
    for (std::size_t i = 0; i < cols.size(); ++i) {
        if (i > 0) out_.put(',');
        out_ << escape_field(cols[i]);
    }
    out_.put('\n');
    return *this;
}

CsvWriter& CsvWriter::row(const std::vector<std::string>& fields) {
    if (has_header_ && fields.size() != expected_cols_) {
        throw std::invalid_argument("CsvWriter row column count mismatch");
    }
    for (std::size_t i = 0; i < fields.size(); ++i) {
        if (i > 0) out_.put(',');
        out_ << escape_field(fields[i]);
    }
    out_.put('\n');
    return *this;
}

// ---- Geometry & Reachability -------------------------------------------

int manhattan_distance(const Cell& a, const Cell& b) {
    return std::abs(a.r - b.r) + std::abs(a.c - b.c);
}

bool is_valid_body_path(const std::vector<Cell>& body, int width, int height) {
    if (body.empty() || width <= 0 || height <= 0) return false;
    std::unordered_set<std::int64_t> seen;
    seen.reserve(body.size() * 2);
    for (std::size_t i = 0; i < body.size(); ++i) {
        const Cell& cur = body[i];
        if (!in_bounds(cur.r, cur.c, width, height)) return false;
        const std::int64_t key =
            (static_cast<std::int64_t>(cur.r) << 32) |
            static_cast<std::uint32_t>(cur.c);
        if (!seen.insert(key).second) return false;
        if (i > 0 && manhattan_distance(body[i - 1], cur) != 1) return false;
    }
    return true;
}

namespace {

int bfs_space_from(int start_r, int start_c, int width, int height,
                   const std::vector<std::uint8_t>& blocked) {
    if (!in_bounds(start_r, start_c, width, height)) return 0;
    const int start_i = cell_idx(start_r, start_c, width);
    if (blocked[start_i]) return 0;

    std::vector<std::uint8_t> vis(static_cast<std::size_t>(width * height), 0);
    std::queue<Cell> q;
    vis[start_i] = 1;
    q.push({start_r, start_c});
    int count = 0;
    while (!q.empty()) {
        const Cell cur = q.front();
        q.pop();
        ++count;
        for (int d = 0; d < 4; ++d) {
            const int nr = cur.r + kDirR[d];
            const int nc = cur.c + kDirC[d];
            if (!in_bounds(nr, nc, width, height)) continue;
            const int ni = cell_idx(nr, nc, width);
            if (blocked[ni] || vis[ni]) continue;
            vis[ni] = 1;
            q.push({nr, nc});
        }
    }
    return count;
}

}  // namespace

int post_action_space(const SnakeEnv& env, int action) {
    if (env.body().empty()) return 0;
    const int width = env.width();
    const int height = env.height();
    const Cell head = env.body().back();
    const int nh = next_heading_for(env.heading(), action);
    const int nr = head.r + kDirR[nh];
    const int nc = head.c + kDirC[nh];
    if (!in_bounds(nr, nc, width, height)) return 0;

    const bool will_eat = env.food().has_value() &&
                          env.food()->r == nr && env.food()->c == nc;
    std::vector<std::uint8_t> blocked(static_cast<std::size_t>(width * height),
                                      0);
    const std::size_t skip_tail = (!will_eat && env.body().size() > 1) ? 1 : 0;
    for (std::size_t i = skip_tail; i < env.body().size(); ++i) {
        const Cell& seg = env.body()[i];
        if (in_bounds(seg.r, seg.c, width, height)) {
            blocked[cell_idx(seg.r, seg.c, width)] = 1;
        }
    }
    return bfs_space_from(nr, nc, width, height, blocked);
}

BoardReachability analyze_reachability(const SnakeEnv& env) {
    BoardReachability out;
    const int width = env.width();
    const int height = env.height();
    if (width <= 0 || height <= 0 || env.body().empty()) return out;

    const int total = width * height;
    out.total_cells = total;
    out.occupied_cells = static_cast<int>(env.body().size());
    out.free_cells = std::max(0, total - out.occupied_cells);

    std::vector<std::uint8_t> blocked(static_cast<std::size_t>(total), 0);
    for (const Cell& seg : env.body()) {
        if (in_bounds(seg.r, seg.c, width, height)) {
            blocked[cell_idx(seg.r, seg.c, width)] = 1;
        }
    }

    const Cell head = env.body().back();
    const Cell tail = env.body().front();
    out.min_wall_distance = std::min(
        {head.r, head.c, height - 1 - head.r, width - 1 - head.c});

    // BFS from head allowing traversal through free cells (and tail).
    std::vector<std::uint8_t> vis(static_cast<std::size_t>(total), 0);
    std::queue<Cell> q;
    q.push(head);
    vis[cell_idx(head.r, head.c, width)] = 1;
    int reachable_free = 0;
    while (!q.empty()) {
        const Cell cur = q.front();
        q.pop();
        for (int d = 0; d < 4; ++d) {
            const int nr = cur.r + kDirR[d];
            const int nc = cur.c + kDirC[d];
            if (!in_bounds(nr, nc, width, height)) continue;
            const int ni = cell_idx(nr, nc, width);
            if (vis[ni]) continue;
            const bool is_tail = (nr == tail.r && nc == tail.c);
            if (is_tail) {
                out.tail_reachable = true;
                vis[ni] = 1;
                continue;
            }
            if (blocked[ni]) continue;
            vis[ni] = 1;
            ++reachable_free;
            if (env.food().has_value() && env.food()->r == nr &&
                env.food()->c == nc) {
                out.food_reachable = true;
            }
            q.push({nr, nc});
        }
    }
    out.reachable_from_head = reachable_free;
    out.reachable_fraction =
        out.free_cells > 0
            ? static_cast<double>(reachable_free) /
                  static_cast<double>(out.free_cells)
            : 1.0;

    // Count connected components of free cells.
    std::vector<std::uint8_t> comp_vis(static_cast<std::size_t>(total), 0);
    int components = 0;
    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            const int idx = cell_idx(r, c, width);
            if (blocked[idx] || comp_vis[idx]) continue;
            ++components;
            std::queue<Cell> cq;
            comp_vis[idx] = 1;
            cq.push({r, c});
            while (!cq.empty()) {
                const Cell cur = cq.front();
                cq.pop();
                for (int d = 0; d < 4; ++d) {
                    const int nr = cur.r + kDirR[d];
                    const int nc = cur.c + kDirC[d];
                    if (!in_bounds(nr, nc, width, height)) continue;
                    const int ni = cell_idx(nr, nc, width);
                    if (blocked[ni] || comp_vis[ni]) continue;
                    comp_vis[ni] = 1;
                    cq.push({nr, nc});
                }
            }
        }
    }
    out.connected_components = components;

    out.straight_space = post_action_space(env, kStraight);
    out.left_space = post_action_space(env, kLeft);
    out.right_space = post_action_space(env, kRight);
    out.safe_action_count = (out.straight_space > 0 ? 1 : 0) +
                            (out.left_space > 0 ? 1 : 0) +
                            (out.right_space > 0 ? 1 : 0);
    out.is_trap_state =
        out.free_cells > 0 && !out.tail_reachable &&
        out.reachable_from_head < static_cast<int>(env.body().size());
    return out;
}

// ---- Integrity & Replay Validation -------------------------------------

StateIntegrityReport check_env_integrity(const SnakeEnv& env) {
    StateIntegrityReport rep;
    const int w = env.width();
    const int h = env.height();
    if (w <= 0 || h <= 0) {
        rep.ok = false;
        rep.violations.push_back("board dimensions must be positive");
        return rep;
    }
    if (env.heading() < 0 || env.heading() > 3) {
        rep.ok = false;
        rep.violations.push_back("heading out of range [0, 3]");
    }
    if (env.steps() < 0) {
        rep.ok = false;
        rep.violations.push_back("negative step counter");
    }
    if (env.score() < 0) {
        rep.ok = false;
        rep.violations.push_back("negative score");
    }
    if (env.body().empty()) {
        rep.ok = false;
        rep.violations.push_back("empty snake body");
        return rep;
    }
    std::vector<Cell> body_vec(env.body().begin(), env.body().end());
    if (!is_valid_body_path(body_vec, w, h)) {
        rep.ok = false;
        rep.violations.push_back("body violates bounds, uniqueness, or adjacency");
    }
    if (env.food().has_value()) {
        const Cell food = *env.food();
        if (!in_bounds(food.r, food.c, w, h)) {
            rep.ok = false;
            rep.violations.push_back("food cell out of bounds");
        }
        for (const Cell& seg : env.body()) {
            if (seg == food) {
                rep.ok = false;
                rep.violations.push_back("food overlaps snake body");
                break;
            }
        }
    } else if (!env.done() &&
               static_cast<int>(env.body().size()) < w * h) {
        rep.ok = false;
        rep.violations.push_back("missing food on non-full active board");
    }
    return rep;
}

std::string classify_terminal_cause(const SnakeEnv& env_before, int action,
                                    const StepResult& result) {
    if (!result.done) return "none";
    if (!result.reason.has_value()) return "unknown";
    if (*result.reason != "death") return *result.reason;
    const Cell head = env_before.body().back();
    const int nh = next_heading_for(env_before.heading(), action);
    const int nr = head.r + kDirR[nh];
    const int nc = head.c + kDirC[nh];
    if (!in_bounds(nr, nc, env_before.width(), env_before.height())) {
        return "wall";
    }
    return "self";
}

std::uint64_t hash_env_state(const SnakeEnv& env) {
    std::uint64_t h = 14695981039346656037ULL;
    fnv1a_mix(h, static_cast<std::uint64_t>(env.width()));
    fnv1a_mix(h, static_cast<std::uint64_t>(env.height()));
    fnv1a_mix(h, static_cast<std::uint64_t>(env.heading()));
    fnv1a_mix(h, static_cast<std::uint64_t>(env.score()));
    fnv1a_mix(h, static_cast<std::uint64_t>(env.steps()));
    fnv1a_mix(h, env.done() ? 1ULL : 0ULL);
    if (env.food().has_value()) {
        fnv1a_mix(h, 1ULL);
        fnv1a_mix(h, static_cast<std::uint64_t>(env.food()->r));
        fnv1a_mix(h, static_cast<std::uint64_t>(env.food()->c));
    } else {
        fnv1a_mix(h, 0ULL);
    }
    fnv1a_mix(h, static_cast<std::uint64_t>(env.body().size()));
    for (const Cell& c : env.body()) {
        fnv1a_mix(h, static_cast<std::uint64_t>(c.r));
        fnv1a_mix(h, static_cast<std::uint64_t>(c.c));
    }
    return h;
}

EpisodeTraceReport replay_and_diagnose(int width, int height,
                                       std::int64_t seed,
                                       const std::vector<int>& actions,
                                       bool double_reset,
                                       std::int64_t max_steps) {
    EpisodeTraceReport rep;
    rep.width = width;
    rep.height = height;
    rep.seed = seed;
    if (width <= 0 || height <= 0) {
        rep.valid = false;
        rep.error = "board dimensions must be positive";
        return rep;
    }

    SnakeEnv env = max_steps > 0 ? SnakeEnv(width, height, seed, max_steps)
                                 : SnakeEnv(width, height, seed);
    if (double_reset) env.reset();

    const int area = width * height;
    int steps_since_food = 0;
    int safe_sum = 0;
    int prev_score = env.score();
    rep.board_coverage_peak =
        static_cast<double>(env.body().size()) / static_cast<double>(area);

    for (std::size_t i = 0; i < actions.size(); ++i) {
        if (env.done()) {
            rep.valid = false;
            rep.error = "action supplied after episode terminated";
            break;
        }
        const int action = actions[i];
        if (action < 0 || action > 2) {
            rep.valid = false;
            rep.error = "invalid action value outside {0, 1, 2}";
            break;
        }

        const auto integrity_before = check_env_integrity(env);
        if (!integrity_before.ok) {
            rep.valid = false;
            rep.error = integrity_before.violations.front();
            break;
        }

        const BoardReachability reach_before = analyze_reachability(env);
        const int chosen_space =
            action == kStraight ? reach_before.straight_space
            : action == kLeft   ? reach_before.left_space
                                : reach_before.right_space;
        const int dist_before = env.food().has_value()
                                    ? manhattan_distance(env.body().back(),
                                                         *env.food())
                                    : -1;
        const int state_before = env.encode_state();
        const int best_space = std::max(
            {reach_before.straight_space, reach_before.left_space,
             reach_before.right_space});

        const bool was_trap = chosen_space > 0 && best_space > 0 &&
                              chosen_space < static_cast<int>(env.body().size()) &&
                              best_space >= static_cast<int>(env.body().size());

        const StepResult res = env.step(action);
        ++steps_since_food;
        safe_sum += reach_before.safe_action_count;
        if (reach_before.safe_action_count == 1) ++rep.forced_moves;
        if (was_trap) ++rep.trap_moves;

        const bool ate = env.score() > prev_score;
        prev_score = env.score();
        const int dist_after = env.food().has_value()
                                   ? manhattan_distance(env.body().back(),
                                                        *env.food())
                                   : -1;
        if (!ate && dist_before >= 0 && dist_after >= 0 &&
            dist_after > dist_before && reach_before.safe_action_count > 1) {
            ++rep.closest_food_misses;
        }
        if (ate) {
            ++rep.food_events;
            if (steps_since_food > rep.max_steps_between_food) {
                rep.max_steps_between_food = steps_since_food;
            }
            steps_since_food = 0;
        }

        const double cov =
            static_cast<double>(env.body().size()) / static_cast<double>(area);
        if (cov > rep.board_coverage_peak) rep.board_coverage_peak = cov;

        EpisodeStepDiagnostic sd;
        sd.step_index = static_cast<std::int64_t>(i);
        sd.state_before = state_before;
        sd.action = action;
        sd.reward = res.reward;
        sd.done = res.done;
        sd.reason = res.reason;
        sd.score_after = env.score();
        sd.body_len_after = env.body().size();
        sd.safe_actions_before = reach_before.safe_action_count;
        sd.chosen_post_space = chosen_space;
        sd.food_dist_before = dist_before;
        sd.food_dist_after = dist_after;
        sd.ate_food = ate;
        sd.was_trap_move = was_trap;
        rep.steps.push_back(std::move(sd));
        rep.total_reward += res.reward;

        if (res.done) {
            rep.terminal_reason = res.reason.value_or("unknown");
        }
    }

    rep.final_score = env.score();
    rep.total_steps = env.steps();
    if (rep.total_steps > 0) {
        rep.mean_safe_actions =
            static_cast<double>(safe_sum) / static_cast<double>(rep.steps.size());
    }
    if (rep.food_events > 0) {
        rep.mean_steps_per_food = static_cast<double>(rep.total_steps) /
                                  static_cast<double>(rep.food_events);
    }
    return rep;
}

std::string reachability_to_json(const BoardReachability& reach) {
    JsonWriter jw(true, 2);
    jw.begin_object()
        .kv_int("total_cells", reach.total_cells)
        .kv_int("occupied_cells", reach.occupied_cells)
        .kv_int("free_cells", reach.free_cells)
        .kv_int("reachable_from_head", reach.reachable_from_head)
        .kv_double("reachable_fraction", reach.reachable_fraction, 6)
        .kv_bool("food_reachable", reach.food_reachable)
        .kv_bool("tail_reachable", reach.tail_reachable)
        .kv_int("safe_action_count", reach.safe_action_count)
        .kv_int("straight_space", reach.straight_space)
        .kv_int("left_space", reach.left_space)
        .kv_int("right_space", reach.right_space)
        .kv_int("connected_components", reach.connected_components)
        .kv_int("min_wall_distance", reach.min_wall_distance)
        .kv_bool("is_trap_state", reach.is_trap_state)
        .end_object();
    return jw.str();
}

std::string trace_report_to_json(const EpisodeTraceReport& report,
                                 bool include_steps) {
    JsonWriter jw(true, 2);
    jw.begin_object()
        .kv_bool("valid", report.valid)
        .kv_string("error", report.error)
        .kv_int("width", report.width)
        .kv_int("height", report.height)
        .kv_int("seed", report.seed)
        .kv_int("final_score", report.final_score)
        .kv_int("total_steps", report.total_steps)
        .kv_double("total_reward", report.total_reward, 4)
        .kv_string("terminal_reason", report.terminal_reason)
        .kv_int("food_events", report.food_events)
        .kv_double("mean_steps_per_food", report.mean_steps_per_food, 4)
        .kv_int("max_steps_between_food", report.max_steps_between_food)
        .kv_int("trap_moves", report.trap_moves)
        .kv_int("forced_moves", report.forced_moves)
        .kv_int("closest_food_misses", report.closest_food_misses)
        .kv_double("mean_safe_actions", report.mean_safe_actions, 4)
        .kv_double("board_coverage_peak", report.board_coverage_peak, 6);
    if (include_steps) {
        jw.key("steps").begin_array();
        for (const auto& s : report.steps) {
            jw.begin_object()
                .kv_int("step", s.step_index)
                .kv_int("state_before", s.state_before)
                .kv_int("action", s.action)
                .kv_double("reward", s.reward, 4)
                .kv_bool("done", s.done);
            if (s.reason.has_value()) {
                jw.kv_string("reason", *s.reason);
            } else {
                jw.kv_null("reason");
            }
            jw.kv_int("score_after", s.score_after)
                .kv_uint("body_len_after", s.body_len_after)
                .kv_int("safe_actions_before", s.safe_actions_before)
                .kv_int("chosen_post_space", s.chosen_post_space)
                .kv_int("food_dist_before", s.food_dist_before)
                .kv_int("food_dist_after", s.food_dist_after)
                .kv_bool("ate_food", s.ate_food)
                .kv_bool("was_trap_move", s.was_trap_move)
                .end_object();
        }
        jw.end_array();
    }
    jw.end_object();
    return jw.str();
}

}  // namespace narcade
