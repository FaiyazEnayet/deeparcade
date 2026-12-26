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
               std::int64_t seed);
    // The same player with a learned leaf evaluator (Python
    // leaf_evaluator=...). A win inside the tree then stops at the
    // path value instead of running the historical sentinel
    // rollout, exactly as Python does when the hook is set.
    MCTSPlayer(int simulations, int rollout_steps, double c,
               std::int64_t seed, MctsLeafEvaluator leaf_evaluator);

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

    // search() plus the root's children in insertion order, for
    // differential comparison against the Python reference.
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
                               std::int64_t max_steps);
    double rollout(std::vector<Cell> body, Cell food, int heading,
                   const MctsWalls& walls, int w, int h, double disc0,
                   double gamma, std::int64_t steps,
                   std::int64_t max_steps);

    int simulations_;
    int rollout_steps_;
    double c_;
    PythonRandom rng_;
    MctsLeafEvaluator leaf_evaluator_;
    std::int64_t last_leaf_evaluations_ = 0;
};

}  // namespace narcade

#endif  // NARCADE_MCTS_HPP
