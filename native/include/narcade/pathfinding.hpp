// Pathfinding: BFS/A* shortest-path solvers, safety-constrained tail-chase
// planning, and guaranteed Hamiltonian cycle construction for SnakeEnv boards.
#ifndef NARCADE_PATHFINDING_HPP
#define NARCADE_PATHFINDING_HPP

#include <cstdint>
#include <optional>
#include <vector>

#include "narcade/mcts.hpp"
#include "narcade/snake.hpp"

namespace narcade {

struct PathResult {
    bool found = false;
    std::vector<Cell> cells;     // includes start and goal when found
    std::vector<int> headings;   // heading taken for each transition
    std::vector<int> actions;    // relative actions if initial heading supplied
    int cost = 0;
    int nodes_expanded = 0;
};

// Shortest path on a grid from `start` to `goal` avoiding blocked cells.
// If `initial_heading` is in [0, 3], populates `actions` relative to it.
PathResult bfs_shortest_path(int width, int height, Cell start, Cell goal,
                             const std::vector<std::uint8_t>& blocked,
                             int initial_heading = -1);

// A* shortest path using Manhattan heuristic (identical optimal cost to BFS,
// typically fewer expanded nodes on open boards).
PathResult astar_shortest_path(int width, int height, Cell start, Cell goal,
                               const std::vector<std::uint8_t>& blocked,
                               int initial_heading = -1);

// Build an occupancy mask for a live SnakeEnv snapshot (optionally freeing
// the tail cell for non-eating moves and merging optional MCTS wall cells).
std::vector<std::uint8_t> build_occupancy_mask(const SnakeEnv& env,
                                               bool ignore_tail = true,
                                               const MctsWalls* walls = nullptr);

// Verify whether simulating `actions` along a path from `env` leaves the
// snake's tail reachable from its new head (classic survival oracle).
bool is_path_tail_safe(const SnakeEnv& env, const std::vector<int>& actions);

// Guaranteed spanning cycle over all cells of an even-dimension grid.
class HamiltonianCycle {
public:
    HamiltonianCycle(int width, int height);

    int width() const { return width_; }
    int height() const { return height_; }
    int length() const { return static_cast<int>(cycle_.size()); }
    const std::vector<Cell>& cells() const { return cycle_; }

    int index_of(Cell c) const;
    Cell next_cell(Cell c) const;
    int cycle_distance(Cell from, Cell to) const;

    // Return the exact relative action needed to follow the cycle from `env`.
    int follow_action(const SnakeEnv& env) const;

    // Return a safe relative action that may shortcut forward along the cycle
    // toward food without overtaking the tail or leaving the cycle order.
    int shortcut_action(const SnakeEnv& env, int max_skip = 8) const;

    // Verify every adjacency, uniqueness, bounds, and closing-edge invariant.
    bool validate() const;

private:
    int width_;
    int height_;
    std::vector<Cell> cycle_;
    std::vector<int> index_map_;
};

// Safety-constrained planner: chooses the shortest path to food if it keeps
// the tail reachable; otherwise follows the longest safe path toward the tail
// or picks the action maximizing post-move flood-fill space.
class SafetyPlanner {
public:
    static int choose_action(const SnakeEnv& env);
};

// Compare two policies' survival and score statistics over paired seeds.
struct PlannerComparisonRow {
    std::string planner_name;
    int episodes = 0;
    double mean_score = 0.0;
    double max_score = 0.0;
    double mean_steps = 0.0;
    double survival_rate_at_50 = 0.0;
    int board_wins = 0;
};

PlannerComparisonRow benchmark_planner(const std::string& name, int width,
                                       int height,
                                       const std::vector<std::int64_t>& seeds);

}  // namespace narcade

#endif  // NARCADE_PATHFINDING_HPP
