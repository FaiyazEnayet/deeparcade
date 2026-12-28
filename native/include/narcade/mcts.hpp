// MCTSPlayer: a C++20 port of src/narcade/mcts.py (the semantics
// authority). UCT search with greedy rollouts over lightweight state
// (body list, food, heading) — deliberately independent of SnakeEnv,
// exactly as in Python, including the places where _step_state's
// transition rules differ from SnakeEnv.step (walls, (-1,-1) food on a
// full board). Behavioral parity is gated on native/golden/
// mcts_oracle.json plus the frozen session corpus
// native/golden/mcts_cases.txt (>= 1,000 seeded searches, exact
// action agreement, root-child values bit-exact). Maze-mode (wall)
// searches are gated on native/golden/mcts_wall_cases.txt, which
// replays searches under the browser game's maze wall layouts.
//
// Batch-parallel search (workers > 1) is a native-only, opt-in
// extension with no Python counterpart. Simulations run in batches
// of up to `workers` over ONE shared tree: selection and expansion
// for the whole batch run sequentially in batch order with virtual
// loss applied to each pending path, the batch rollouts run on
// worker threads with seeds spawned from the master RNG stream in
// batch order, and backpropagation applies in batch order. Sharing
// the tree keeps the UCT statistics the single-tree search uses
// (independent root-parallel trees measured far weaker per
// simulation on paired episodes), while fixing every observable
// order makes the result a pure function of the player seed and
// the state, independent of thread scheduling. workers = 1 (the
// default) runs the shipped search above with its RNG stream
// untouched, so every recorded parity claim is unchanged.
#ifndef NARCADE_MCTS_HPP
#define NARCADE_MCTS_HPP

#include <cstdint>
#include <functional>
#include <unordered_set>
#include <vector>

#include "narcade/rng.hpp"
#include "narcade/snake.hpp"  // Cell

namespace narcade {

// Wall cells for search, encoded as (r << 32) | (uint32)c. Python
// passes a set of (r, c) tuples; membership is all that is queried.
using MctsWalls = std::unordered_set<std::int64_t>;

inline std::int64_t mcts_cell_key(int r, int c) {
    return (static_cast<std::int64_t>(r) << 32) |
           static_cast<std::uint32_t>(c);
}

// Lightweight search state: the pieces of the env that
// MCTSPlayer.search reads (width, height, body tuple, food, heading,
// steps, max_steps). `body` is tail-first, head-last, like
// tuple(env.body) in Python. `food` is (-1, -1) only as the no-food
// sentinel: a root state carrying it is a finished (won) episode and
// search refuses it, exactly as Python refuses env.food is None.
// `steps` counts the steps already taken in the episode and
// `max_steps` is the episode step limit, so the search stops valuing
// food it can no longer reach before the limit, mirroring Python.
// max_steps < 0 means no time limit; that is the default for states
// constructed without an env (benchmark and corpus states), whose
// recorded searches ran with the limit far beyond the horizon.
struct MctsState {
    int width = 0;
    int height = 0;
    std::vector<Cell> body;
    Cell food{-1, -1};
    int heading = 1;
    std::int64_t steps = 0;
    std::int64_t max_steps = -1;
};

// One root child in insertion order (Python dict order).
struct MctsRootChild {
    int action = 0;
    long long visits = 0;
    double value = 0.0;
};

struct MctsSearchResult {
    int action = 0;  // kStraight when the root has no children
    std::vector<MctsRootChild> root_children;
    // Batch width that actually ran (1 for the shipped search;
    // capped at the simulation budget) and simulations completed.
    // Root visits sum to simulations_completed.
    int workers_used = 1;
    std::int64_t simulations_completed = 0;
};

// Optional learned leaf evaluation (R-08, Python leaf_evaluator):
// scores a live leaf state in discounted future food units instead
// of a greedy rollout. The default empty evaluator keeps the
// shipped search exactly as it was, RNG stream included: it is
// never called and no extra draw is made.
using MctsLeafEvaluator = std::function<double(
    const std::vector<Cell>& body, Cell food, int heading,
    const MctsWalls& walls, int width, int height)>;

class MCTSPlayer {
public:
    // Mirrors MCTSPlayer(simulations=300, rollout_steps=100, c=1.0,
    // seed=...). The single PythonRandom is shared by selection,
    // expansion, and rollouts, and across search() calls (the Python
    // RNG lifecycle); it is never reseeded per call. Construction
    // validates as Python does: simulations and rollout_steps at
    // least 1, c finite and at least 0.
    MCTSPlayer(int simulations, int rollout_steps, double c,
               std::int64_t seed, int workers = 1);
    // The same player with a learned leaf evaluator (Python
    // leaf_evaluator=...). A win inside the tree then stops at the
    // path value instead of running the historical sentinel
    // rollout, exactly as Python does when the hook is set. A leaf
    // evaluator is not required to be thread-safe, so combining one
    // with workers > 1 is refused at construction.
    MCTSPlayer(int simulations, int rollout_steps, double c,
               std::int64_t seed, MctsLeafEvaluator leaf_evaluator,
               int workers = 1);

    // Configured batch-parallel worker count, 1 to 32 (1 = shipped
    // search). One player instance is not thread-safe: concurrent
    // searches need one player per thread, as with the Python
    // player and its shared RNG stream.
    int workers() const { return workers_; }
    // Workers that ran in the most recent search (0 before the
    // first search).
    int last_workers_used() const { return last_workers_used_; }

    // Evaluator calls in the most recent search (Python
    // last_leaf_evaluations), so a compute ledger can report them
    // separately from simulator calls. Always 0 without a leaf
    // evaluator.
    std::int64_t last_leaf_evaluations() const {
        return last_leaf_evaluations_;
    }

    // Best relative action from the given state (Python search()).
    int search(const MctsState& state, const MctsWalls& walls);
    int act(const MctsState& state, const MctsWalls& walls) {
        return search(state, walls);
    }

    // search() plus the root's children, for differential
    // comparison against the Python reference. Children are in
    // insertion order (Python dict order) on both paths, since
    // parallel batches share one tree. A
    // malformed state (empty or duplicated body, out-of-board
    // cells or walls, heading outside 0-3, negative steps) throws
    // std::invalid_argument before any search work.
    MctsSearchResult search_with_stats(const MctsState& state,
                                       const MctsWalls& walls);

private:
    // Mirrors the outcome strings of Python _step_state: None for a
    // live step, "death", "win", and "timeout" when the step reaches
    // max_steps (death first, then win, then timeout, as in Python).
    enum class Outcome { kLive, kDeath, kWin, kTimeout };

    struct StepStateResult {
        std::vector<Cell> body;
        Cell food;
        int heading = 1;
        bool ate = false;
        bool dead = false;
        Outcome outcome = Outcome::kLive;
    };

    // steps counts the steps already taken, so this call performs
    // step steps + 1; max_steps < 0 means no time limit.
    StepStateResult step_state(const std::vector<Cell>& body, Cell food,
                               int heading, const MctsWalls& walls,
                               int w, int h, int action,
                               std::int64_t steps,
                               std::int64_t max_steps,
                               PythonRandom& rng);
    double rollout(std::vector<Cell> body, Cell food, int heading,
                   const MctsWalls& walls, int w, int h, double disc0,
                   double gamma, std::int64_t steps,
                   std::int64_t max_steps, PythonRandom& rng);

    // The shipped search and its batch-parallel form.
    // search_with_stats validates the state, then dispatches here
    // (workers = 1) or to the batch-parallel search (workers > 1).
    MctsSearchResult search_single_tree(const MctsState& state,
                                        const MctsWalls& walls);
    MctsSearchResult search_batch_parallel(const MctsState& state,
                                           const MctsWalls& walls);

    int simulations_;
    int rollout_steps_;
    double c_;
    PythonRandom rng_;
    MctsLeafEvaluator leaf_evaluator_;
    int workers_ = 1;
    std::int64_t last_leaf_evaluations_ = 0;
    int last_workers_used_ = 0;
};

}  // namespace narcade

#endif  // NARCADE_MCTS_HPP
