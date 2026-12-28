#include "narcade/pathfinding.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <queue>
#include <stdexcept>
#include <unordered_set>

#include "narcade/diagnostics.hpp"
#include "narcade/policies.hpp"

namespace narcade {

namespace {

constexpr std::array<int, 4> kDirR = {-1, 0, 1, 0};
constexpr std::array<int, 4> kDirC = {0, 1, 0, -1};

bool in_bounds(int r, int c, int width, int height) {
    return r >= 0 && r < height && c >= 0 && c < width;
}

int cell_idx(int r, int c, int width) { return r * width + c; }

int heading_between(Cell from, Cell to) {
    const int dr = to.r - from.r;
    const int dc = to.c - from.c;
    if (dr == -1 && dc == 0) return 0;
    if (dr == 0 && dc == 1) return 1;
    if (dr == 1 && dc == 0) return 2;
    if (dr == 0 && dc == -1) return 3;
    return -1;
}

int relative_action(int from_heading, int to_heading) {
    const int diff = (to_heading - from_heading + 4) % 4;
    if (diff == 0) return kStraight;
    if (diff == 3) return kLeft;
    if (diff == 1) return kRight;
    return -1;  // reversal not legal in one step
}

PathResult reconstruct_path(int width, Cell start, Cell goal,
                            const std::vector<int>& parent,
                            int initial_heading, int nodes_expanded) {
    PathResult res;
    res.nodes_expanded = nodes_expanded;
    const int start_i = cell_idx(start.r, start.c, width);
    const int goal_i = cell_idx(goal.r, goal.c, width);
    int cur = goal_i;
    while (cur != -1) {
        res.cells.push_back({cur / width, cur % width});
        if (cur == start_i) break;
        cur = parent[static_cast<std::size_t>(cur)];
    }
    if (res.cells.empty() || !(res.cells.back() == start)) {
        res.cells.clear();
        return res;
    }
    std::reverse(res.cells.begin(), res.cells.end());
    res.found = true;
    res.cost = static_cast<int>(res.cells.size()) - 1;

    int cur_heading = initial_heading;
    for (std::size_t i = 1; i < res.cells.size(); ++i) {
        const int h = heading_between(res.cells[i - 1], res.cells[i]);
        res.headings.push_back(h);
        if (cur_heading >= 0 && cur_heading <= 3) {
            res.actions.push_back(relative_action(cur_heading, h));
            cur_heading = h;
        }
    }
    return res;
}

}  // namespace

std::vector<std::uint8_t> build_occupancy_mask(const SnakeEnv& env,
                                               bool ignore_tail,
                                               const MctsWalls* walls) {
    const int w = env.width();
    const int h = env.height();
    std::vector<std::uint8_t> mask(static_cast<std::size_t>(w * h), 0);
    const std::size_t start_i =
        (ignore_tail && env.body().size() > 1) ? 1 : 0;
    for (std::size_t i = start_i; i < env.body().size(); ++i) {
        const Cell& seg = env.body()[i];
        if (in_bounds(seg.r, seg.c, w, h)) {
            mask[static_cast<std::size_t>(cell_idx(seg.r, seg.c, w))] = 1;
        }
    }
    if (walls != nullptr) {
        for (int r = 0; r < h; ++r) {
            for (int c = 0; c < w; ++c) {
                if (walls->count(mcts_cell_key(r, c)) > 0) {
                    mask[static_cast<std::size_t>(cell_idx(r, c, w))] = 1;
                }
            }
        }
    }
    return mask;
}

PathResult bfs_shortest_path(int width, int height, Cell start, Cell goal,
                             const std::vector<std::uint8_t>& blocked,
                             int initial_heading) {
    PathResult empty;
    if (width <= 0 || height <= 0 || !in_bounds(start.r, start.c, width, height) ||
        !in_bounds(goal.r, goal.c, width, height)) {
        return empty;
    }
    const int total = width * height;
    if (static_cast<int>(blocked.size()) != total) {
        throw std::invalid_argument("blocked mask size mismatch");
    }
    const int start_i = cell_idx(start.r, start.c, width);
    const int goal_i = cell_idx(goal.r, goal.c, width);
    if (start_i == goal_i) {
        empty.found = true;
        empty.cells.push_back(start);
        return empty;
    }
    if (blocked[static_cast<std::size_t>(goal_i)]) return empty;

    std::vector<int> parent(static_cast<std::size_t>(total), -1);
    std::vector<std::uint8_t> vis(static_cast<std::size_t>(total), 0);
    std::queue<Cell> q;
    vis[static_cast<std::size_t>(start_i)] = 1;
    q.push(start);
    int expanded = 0;

    while (!q.empty()) {
        const Cell cur = q.front();
        q.pop();
        ++expanded;
        const int cur_i = cell_idx(cur.r, cur.c, width);
        for (int d = 0; d < 4; ++d) {
            const int nr = cur.r + kDirR[d];
            const int nc = cur.c + kDirC[d];
            if (!in_bounds(nr, nc, width, height)) continue;
            const int ni = cell_idx(nr, nc, width);
            if (vis[static_cast<std::size_t>(ni)] ||
                blocked[static_cast<std::size_t>(ni)]) {
                continue;
            }
            vis[static_cast<std::size_t>(ni)] = 1;
            parent[static_cast<std::size_t>(ni)] = cur_i;
            if (ni == goal_i) {
                return reconstruct_path(width, start, goal, parent,
                                        initial_heading, expanded);
            }
            q.push({nr, nc});
        }
    }
    empty.nodes_expanded = expanded;
    return empty;
}

PathResult astar_shortest_path(int width, int height, Cell start, Cell goal,
                               const std::vector<std::uint8_t>& blocked,
                               int initial_heading) {
    PathResult empty;
    if (width <= 0 || height <= 0 || !in_bounds(start.r, start.c, width, height) ||
        !in_bounds(goal.r, goal.c, width, height)) {
        return empty;
    }
    const int total = width * height;
    if (static_cast<int>(blocked.size()) != total) {
        throw std::invalid_argument("blocked mask size mismatch");
    }
    const int start_i = cell_idx(start.r, start.c, width);
    const int goal_i = cell_idx(goal.r, goal.c, width);
    if (start_i == goal_i) {
        empty.found = true;
        empty.cells.push_back(start);
        return empty;
    }
    if (blocked[static_cast<std::size_t>(goal_i)]) return empty;

    struct Node {
        int f;
        int g;
        int idx;
        bool operator>(const Node& o) const {
            return f != o.f ? f > o.f : g > o.g;
        }
    };
    std::vector<int> g_score(static_cast<std::size_t>(total), 1000000000);
    std::vector<int> parent(static_cast<std::size_t>(total), -1);
    std::vector<std::uint8_t> closed(static_cast<std::size_t>(total), 0);
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;

    g_score[static_cast<std::size_t>(start_i)] = 0;
    pq.push({manhattan_distance(start, goal), 0, start_i});
    int expanded = 0;

    while (!pq.empty()) {
        const Node cur = pq.top();
        pq.pop();
        if (closed[static_cast<std::size_t>(cur.idx)]) continue;
        closed[static_cast<std::size_t>(cur.idx)] = 1;
        ++expanded;
        if (cur.idx == goal_i) {
            return reconstruct_path(width, start, goal, parent, initial_heading,
                                    expanded);
        }
        const int r = cur.idx / width;
        const int c = cur.idx % width;
        for (int d = 0; d < 4; ++d) {
            const int nr = r + kDirR[d];
            const int nc = c + kDirC[d];
            if (!in_bounds(nr, nc, width, height)) continue;
            const int ni = cell_idx(nr, nc, width);
            if (closed[static_cast<std::size_t>(ni)] ||
                blocked[static_cast<std::size_t>(ni)]) {
                continue;
            }
            const int ng = cur.g + 1;
            if (ng < g_score[static_cast<std::size_t>(ni)]) {
                g_score[static_cast<std::size_t>(ni)] = ng;
                parent[static_cast<std::size_t>(ni)] = cur.idx;
                const int h = manhattan_distance({nr, nc}, goal);
                pq.push({ng + h, ng, ni});
            }
        }
    }
    empty.nodes_expanded = expanded;
    return empty;
}

bool is_path_tail_safe(const SnakeEnv& env, const std::vector<int>& actions) {
    if (actions.empty()) return false;
    SnakeEnv sim = env;
    for (int a : actions) {
        if (a < 0 || a > 2 || sim.done()) return false;
        const auto res = sim.step(a);
        if (res.done) {
            return res.reason.has_value() && *res.reason == "win";
        }
    }
    const auto mask = build_occupancy_mask(sim, /*ignore_tail=*/true);
    const Cell head = sim.body().back();
    const Cell tail = sim.body().front();
    return bfs_shortest_path(sim.width(), sim.height(), head, tail, mask).found;
}

// ---- HamiltonianCycle --------------------------------------------------

HamiltonianCycle::HamiltonianCycle(int width, int height)
    : width_(width), height_(height) {
    if (width < 2 || height < 2 || (width % 2 != 0 && height % 2 != 0)) {
        throw std::invalid_argument(
            "HamiltonianCycle requires dimensions >= 2 with at least one even side");
    }
    cycle_.reserve(static_cast<std::size_t>(width * height));

    if (height % 2 == 0) {
        // Row 0..height-1 zig-zag returning via column 0.
        for (int c = 0; c < width; ++c) cycle_.push_back({0, c});
        for (int r = 1; r < height; ++r) {
            if (r % 2 == 1) {
                for (int c = width - 1; c >= 1; --c) cycle_.push_back({r, c});
            } else {
                for (int c = 1; c < width; ++c) cycle_.push_back({r, c});
            }
        }
        for (int r = height - 1; r >= 1; --r) cycle_.push_back({r, 0});
    } else {
        // Width is even: column zig-zag returning via row 0.
        for (int r = 0; r < height; ++r) cycle_.push_back({r, 0});
        for (int c = 1; c < width; ++c) {
            if (c % 2 == 1) {
                for (int r = height - 1; r >= 1; --r) cycle_.push_back({r, c});
            } else {
                for (int r = 1; r < height; ++r) cycle_.push_back({r, c});
            }
        }
        for (int c = width - 1; c >= 1; --c) cycle_.push_back({0, c});
    }

    index_map_.assign(static_cast<std::size_t>(width * height), -1);
    for (std::size_t i = 0; i < cycle_.size(); ++i) {
        index_map_[static_cast<std::size_t>(
            cell_idx(cycle_[i].r, cycle_[i].c, width_))] =
            static_cast<int>(i);
    }
}

int HamiltonianCycle::index_of(Cell c) const {
    if (!in_bounds(c.r, c.c, width_, height_)) return -1;
    return index_map_[static_cast<std::size_t>(cell_idx(c.r, c.c, width_))];
}

Cell HamiltonianCycle::next_cell(Cell c) const {
    const int idx = index_of(c);
    if (idx < 0) {
        throw std::invalid_argument("cell outside HamiltonianCycle");
    }
    return cycle_[static_cast<std::size_t>((idx + 1) % length())];
}

int HamiltonianCycle::cycle_distance(Cell from, Cell to) const {
    const int a = index_of(from);
    const int b = index_of(to);
    if (a < 0 || b < 0) return -1;
    return (b - a + length()) % length();
}

int HamiltonianCycle::follow_action(const SnakeEnv& env) const {
    const Cell head = env.body().back();
    const Cell nxt = next_cell(head);
    const int h = heading_between(head, nxt);
    const int act = relative_action(env.heading(), h);
    return act >= 0 ? act : SafetyPlanner::choose_action(env);
}

int HamiltonianCycle::shortcut_action(const SnakeEnv& env, int max_skip) const {
    if (!env.food().has_value()) return follow_action(env);
    const Cell head = env.body().back();
    const Cell tail = env.body().front();
    const Cell food = *env.food();
    const int n = length();
    const int head_idx = index_of(head);
    const int food_dist = cycle_distance(head, food);
    const int tail_dist = cycle_distance(head, tail);
    if (head_idx < 0 || food_dist <= 1 || tail_dist <= 2) {
        return follow_action(env);
    }

    int best_act = follow_action(env);
    int best_dist = food_dist;
    for (int act : {kStraight, kLeft, kRight}) {
        int nh = env.heading();
        if (act == kLeft) nh = (nh + 3) % 4;
        else if (act == kRight) nh = (nh + 1) % 4;
        const Cell cand{head.r + kDirR[nh], head.c + kDirC[nh]};
        if (!in_bounds(cand.r, cand.c, width_, height_)) continue;
        if (post_action_space(env, act) <= 0) continue;
        const int cd = cycle_distance(head, cand);
        if (cd >= 1 && cd <= max_skip && cd < tail_dist - 1 &&
            cd <= food_dist) {
            const int rem = (food_dist - cd + n) % n;
            if (rem < best_dist) {
                best_dist = rem;
                best_act = act;
            }
        }
    }
    return best_act;
}

bool HamiltonianCycle::validate() const {
    const int expected = width_ * height_;
    if (static_cast<int>(cycle_.size()) != expected) return false;
    std::unordered_set<std::int64_t> seen;
    seen.reserve(static_cast<std::size_t>(expected) * 2);
    for (int i = 0; i < expected; ++i) {
        const Cell& cur = cycle_[static_cast<std::size_t>(i)];
        const Cell& nxt =
            cycle_[static_cast<std::size_t>((i + 1) % expected)];
        if (!in_bounds(cur.r, cur.c, width_, height_)) return false;
        const std::int64_t key = mcts_cell_key(cur.r, cur.c);
        if (!seen.insert(key).second) return false;
        if (manhattan_distance(cur, nxt) != 1) return false;
    }
    return true;
}

// ---- SafetyPlanner -----------------------------------------------------

int SafetyPlanner::choose_action(const SnakeEnv& env) {
    if (env.body().empty()) return kStraight;
    const Cell head = env.body().back();
    const Cell tail = env.body().front();

    if (env.food().has_value()) {
        const auto mask = build_occupancy_mask(env, /*ignore_tail=*/true);
        const auto path = astar_shortest_path(env.width(), env.height(), head,
                                              *env.food(), mask, env.heading());
        if (path.found && !path.actions.empty() && path.actions[0] >= 0 &&
            is_path_tail_safe(env, path.actions)) {
            return path.actions[0];
        }
    }

    // Fallback: pick safe move maximizing flood-fill space, breaking ties by
    // proximity to tail.
    int best_act = kStraight;
    int best_space = -1;
    int best_tail_dist = 1000000;
    for (int act : {kStraight, kLeft, kRight}) {
        const int space = post_action_space(env, act);
        if (space <= 0) continue;
        int nh = env.heading();
        if (act == kLeft) nh = (nh + 3) % 4;
        else if (act == kRight) nh = (nh + 1) % 4;
        const Cell next_head{head.r + kDirR[nh], head.c + kDirC[nh]};
        const int td = manhattan_distance(next_head, tail);
        if (space > best_space ||
            (space == best_space && td < best_tail_dist)) {
            best_space = space;
            best_tail_dist = td;
            best_act = act;
        }
    }
    return best_act;
}

PlannerComparisonRow benchmark_planner(const std::string& name, int width,
                                       int height,
                                       const std::vector<std::int64_t>& seeds) {
    PlannerComparisonRow row;
    row.planner_name = name;
    row.episodes = static_cast<int>(seeds.size());
    if (seeds.empty()) return row;

    double score_sum = 0.0;
    double step_sum = 0.0;
    int survived_50 = 0;

    std::unique_ptr<HamiltonianCycle> cycle;
    if ((name == "hamiltonian" || name == "ham_shortcut") &&
        width >= 2 && height >= 2 && (width % 2 == 0 || height % 2 == 0)) {
        cycle = std::make_unique<HamiltonianCycle>(width, height);
    }

    for (std::int64_t seed : seeds) {
        SnakeEnv env(width, height, seed);
        StepResult last;
        while (!env.done()) {
            int action = kStraight;
            if (name == "greedy") {
                action = GreedyPolicy::act(env);
            } else if (name == "safety") {
                action = SafetyPlanner::choose_action(env);
            } else if (name == "hamiltonian" && cycle) {
                action = cycle->follow_action(env);
            } else if (name == "ham_shortcut" && cycle) {
                action = cycle->shortcut_action(env);
            } else {
                throw std::invalid_argument("unknown planner: " + name);
            }
            last = env.step(action);
        }
        score_sum += static_cast<double>(env.score());
        step_sum += static_cast<double>(env.steps());
        if (env.score() > row.max_score) row.max_score = env.score();
        if (env.steps() >= 50) ++survived_50;
        if (last.reason.has_value() && *last.reason == "win") ++row.board_wins;
    }

    const double n = static_cast<double>(seeds.size());
    row.mean_score = score_sum / n;
    row.mean_steps = step_sum / n;
    row.survival_rate_at_50 = static_cast<double>(survived_50) / n;
    return row;
}

}  // namespace narcade
