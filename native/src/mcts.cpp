// MCTSPlayer port: line-by-line mirror of src/narcade/mcts.py.
// Line references below are to mcts.py. Where Python builds a set or a
// list per call, the C++ builds the equivalent container; only
// membership and order are observable, and both are preserved.
#include "narcade/mcts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
#include <condition_variable>
#endif
#include <exception>
#include <functional>
#include <memory>
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
#include <mutex>
#endif
#include <optional>
#include <stdexcept>
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
#include <thread>
#endif
#include <utility>

namespace narcade {
namespace {

// DIRS (snake.py, imported by mcts.py): 0=up, 1=right, 2=down, 3=left.
constexpr int kDirs[4][2] = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};

// ACTIONS (mcts.py line 15): (STRAIGHT, LEFT, RIGHT).
constexpr int kActions[3] = {kStraight, kLeft, kRight};

// _rel_heading (mcts.py lines 18-23).
int rel_heading(int heading, int action) {
    if (action == kLeft) {
        return (heading + 3) % 4;
    }
    if (action == kRight) {
        return (heading + 1) % 4;
    }
    return heading;
}

// _blocked (mcts.py lines 42-46): static helper in Python; the two call
// sites inline the same predicate there, and do so here via this
// function. `body_set` holds cell keys.
bool blocked(const std::unordered_set<std::int64_t>& body_set,
             const MctsWalls& walls, int w, int h, int r, int c) {
    if (!(0 <= r && r < h && 0 <= c && c < w)) {
        return true;
    }
    const std::int64_t key = mcts_cell_key(r, c);
    return body_set.count(key) != 0 || walls.count(key) != 0;
}

std::unordered_set<std::int64_t> body_set_of(
    const std::vector<Cell>& body) {
    std::unordered_set<std::int64_t> set;
    set.reserve(body.size());
    for (const Cell& cell : body) {
        set.insert(mcts_cell_key(cell.r, cell.c));
    }
    return set;
}

// _Node (mcts.py lines 26-35). Python children is a dict keyed by
// action; iteration order is insertion order. Here child_order records
// that order and children[] indexes by action (actions are 0..2).
struct Node {
    Node* parent = nullptr;
    int action = -1;
    std::array<std::unique_ptr<Node>, 3> children{};
    std::vector<int> child_order;
    std::vector<int> untried{kStraight, kLeft, kRight};
    long long visits = 0;
    double value = 0.0;

    Node(Node* parent_, int action_) : parent(parent_), action(action_) {}
};

// _uct (mcts.py lines 144-154): iterate children in insertion order,
// strictly-greater replacement (first wins ties).
int uct(const Node& node, double c) {
    int best = -1;
    double best_v = -1e18;
    for (const int a : node.child_order) {
        const Node& ch = *node.children[a];
        double v = 0.0;
        if (ch.visits == 0) {
            v = 1e17;
        } else {
            v = (ch.value / static_cast<double>(ch.visits) +
                 c * std::sqrt(std::log(static_cast<double>(node.visits)) /
                               static_cast<double>(ch.visits)));
        }
        if (v > best_v) {
            best_v = v;
            best = a;
        }
    }
    return best;
}

// Refuse malformed root states before any search work. The core
// search indexes the body back, the heading table and board cells
// without checks, so an empty body, a heading outside 0-3 or an
// out-of-board cell used to reach undefined behavior instead of an
// error (the value-guided players already validate the same fields
// in value_search.cpp; the core player now does too). Only
// unreachable-in-play shapes are refused: food may sit on the tail
// cell, which the transition rules handle, and the (-1, -1) food
// sentinel keeps its finished-episode meaning in the caller.
void validate_search_state(const MctsState& state,
                           const MctsWalls& walls) {
    if (state.width <= 0 || state.height <= 0) {
        throw std::invalid_argument("board must be positive");
    }
    if (state.body.empty()) {
        throw std::invalid_argument("body must not be empty");
    }
    if (state.heading < 0 || state.heading > 3) {
        throw std::invalid_argument("heading must be 0-3");
    }
    if (state.steps < 0) {
        throw std::invalid_argument("steps must be >= 0");
    }
    const auto in_board = [&state](int r, int c) {
        return 0 <= r && r < state.height && 0 <= c && c < state.width;
    };
    std::unordered_set<std::int64_t> seen;
    seen.reserve(state.body.size());
    for (const Cell& cell : state.body) {
        if (!in_board(cell.r, cell.c)) {
            throw std::invalid_argument("body cell outside the board");
        }
        if (!seen.insert(mcts_cell_key(cell.r, cell.c)).second) {
            throw std::invalid_argument("body cells must be unique");
        }
    }
    const bool no_food = state.food.r == -1 && state.food.c == -1;
    if (!no_food && !in_board(state.food.r, state.food.c)) {
        throw std::invalid_argument("food outside the board");
    }
    for (const std::int64_t key : walls) {
        const int r = static_cast<int>(key >> 32);
        const int c =
            static_cast<int>(static_cast<std::uint32_t>(key));
        if (!in_board(r, c)) {
            throw std::invalid_argument("wall cell outside the board");
        }
    }
}

}  // namespace

MCTSPlayer::MCTSPlayer(int simulations, int rollout_steps, double c,
                       std::int64_t seed, int workers)
    : MCTSPlayer(simulations, rollout_steps, c, seed,
                 MctsLeafEvaluator{}, workers) {}

MCTSPlayer::MCTSPlayer(int simulations, int rollout_steps, double c,
                       std::int64_t seed,
                       MctsLeafEvaluator leaf_evaluator, int workers)
    : simulations_(simulations),
      rollout_steps_(rollout_steps),
      c_(c),
      rng_(seed),
      leaf_evaluator_(std::move(leaf_evaluator)),
      workers_(workers) {
    // Python validates the core search parameters at construction
    // so a recorded search always ran the search it claims.
    if (simulations_ < 1) {
        throw std::invalid_argument(
            "simulations must be an int >= 1");
    }
    if (rollout_steps_ < 1) {
        throw std::invalid_argument(
            "rollout_steps must be an int >= 1");
    }
    if (!std::isfinite(c_) || c_ < 0.0) {
        throw std::invalid_argument(
            "c must be a finite number >= 0");
    }
    if (workers_ < 1 || workers_ > 32) {
        // The cap is a fixed constant, not hardware_concurrency, so
        // a seeded parallel search reproduces identically on every
        // machine; past a batch of 32 the virtual-loss distortion
        // and spawn costs dominate a Snake search budget anyway.
        throw std::invalid_argument(
            "workers must be an int between 1 and 32");
    }
    if (workers_ > 1 && leaf_evaluator_) {
        // The evaluator is arbitrary caller code and is not
        // required to be thread-safe; refusing the combination is
        // safer than calling it from worker threads.
        throw std::invalid_argument(
            "workers > 1 cannot combine with a leaf evaluator");
    }
}

// _step_state (mcts.py): death is checked before the win and the
// timeout, and the win before the timeout, in Python's order. The
// timeout is modeled from the environment step count: this call
// performs step steps + 1 and reports kTimeout when that reaches
// max_steps, so the search never values food past the time left.
// Food eaten on the timeout step itself still counts (ate is set),
// exactly as the engine pays it.
MCTSPlayer::StepStateResult MCTSPlayer::step_state(
    const std::vector<Cell>& body, Cell food, int heading,
    const MctsWalls& walls, int w, int h, int action,
    std::int64_t steps, std::int64_t max_steps, PythonRandom& rng) {
    heading = rel_heading(heading, action);
    const int hr = body.back().r;
    const int hc = body.back().c;
    const int nr = hr + kDirs[heading][0];
    const int nc = hc + kDirs[heading][1];
    const bool ate = (nr == food.r && nc == food.c);
    std::unordered_set<std::int64_t> occ = body_set_of(body);
    if (!ate) {
        occ.erase(mcts_cell_key(body.front().r, body.front().c));
    }
    if (blocked(occ, walls, w, h, nr, nc)) {
        // Python returns the original body and food with the new
        // heading kept and outcome "death".
        return {body, food, heading, false, true, Outcome::kDeath};
    }
    std::vector<Cell> new_body = body;
    new_body.push_back(Cell{nr, nc});
    Cell new_food = food;
    if (ate) {
        const std::unordered_set<std::int64_t> occ2 = body_set_of(new_body);
        std::vector<Cell> free_cells;
        for (int r = 0; r < h; ++r) {
            for (int c = 0; c < w; ++c) {
                const std::int64_t key = mcts_cell_key(r, c);
                if (occ2.count(key) == 0 && walls.count(key) == 0) {
                    free_cells.push_back(Cell{r, c});
                }
            }
        }
        if (free_cells.empty()) {
            // Board completely filled: win, reported with the
            // historical (-1, -1) sentinel as in Python.
            return {new_body, Cell{-1, -1}, heading, true, false,
                    Outcome::kWin};
        }
        new_food = free_cells[rng.choice_index(free_cells.size())];
    } else {
        new_body.erase(new_body.begin());
    }
    if (max_steps >= 0 && steps + 1 >= max_steps) {
        return {new_body, new_food, heading, ate, false,
                Outcome::kTimeout};
    }
    return {new_body, new_food, heading, ate, false, Outcome::kLive};
}

// _rollout (mcts.py), with _greedy_rollout_action inlined at its
// single call site. The rollout stops at the step limit, mirroring
// the engine timeout, so it never values food past the time left;
// food eaten on the timeout step itself still counts.
double MCTSPlayer::rollout(std::vector<Cell> body, Cell food, int heading,
                           const MctsWalls& walls, int w, int h,
                           double disc0, double gamma,
                           std::int64_t steps, std::int64_t max_steps,
                           PythonRandom& rng) {
    double disc = disc0;
    double value = 0.0;
    for (int i = 0; i < rollout_steps_; ++i) {
        // --- _greedy_rollout_action (mcts.py lines 53-82), inlined ---
        const int hr = body.back().r;
        const int hc = body.back().c;
        const std::unordered_set<std::int64_t> body_set =
            body_set_of(body);
        std::optional<std::array<int, 4>> best;
        std::optional<int> best_d;
        std::vector<std::array<int, 4>> safe;
        for (const int a : kActions) {
            const int hh = rel_heading(heading, a);
            const int nr = hr + kDirs[hh][0];
            const int nc = hc + kDirs[hh][1];
            std::unordered_set<std::int64_t> occ = body_set;
            // The tail vacates only when this move does not eat; a
            // move onto the tail cell that eats is lethal, so the
            // tail stays occupied exactly when the target cell holds
            // the food (Python _greedy_rollout_action).
            if (nr != food.r || nc != food.c) {
                occ.erase(mcts_cell_key(body.front().r, body.front().c));
            }
            if (blocked(occ, walls, w, h, nr, nc)) {
                continue;
            }
            safe.push_back({a, hh, nr, nc});
            const int d = std::abs(nr - food.r) + std::abs(nc - food.c);
            if (!best_d.has_value() || d < *best_d) {
                best_d = d;
                best = {a, hh, nr, nc};
            }
        }
        std::optional<std::array<int, 4>> mv;
        if (best.has_value()) {
            mv = best;
        } else if (!safe.empty()) {
            mv = safe[rng.choice_index(safe.size())];
        }
        if (!mv.has_value()) {
            break;
        }
        // --- _step_state with the chosen action ---
        const StepStateResult res = step_state(
            body, food, heading, walls, w, h, (*mv)[0], steps, max_steps,
            rng);
        body = res.body;
        food = res.food;
        heading = res.heading;
        ++steps;
        if (res.dead) {
            break;
        }
        if (res.ate) {
            value += disc;
        }
        if (res.outcome == Outcome::kTimeout) {
            break;
        }
        disc *= gamma;
    }
    return value;
}

MctsSearchResult MCTSPlayer::search_single_tree(const MctsState& state,
                                               const MctsWalls& walls) {
    // search (mcts.py). The search is refused on a finished episode,
    // matching Python, which raises when env.done or env.food is
    // None: the (-1, -1) root food is the won-board sentinel, and a
    // step count at the limit is the timeout ending.
    if ((state.food.r == -1 && state.food.c == -1) ||
        (state.max_steps >= 0 && state.steps >= state.max_steps)) {
        throw std::runtime_error(
            "search() called on finished episode; call reset() first");
    }
    const int w = state.width;
    const int h = state.height;
    const std::vector<Cell> root_body = state.body;
    const Cell root_food = state.food;
    const int root_heading = state.heading;

    Node root(nullptr, -1);
    constexpr double gamma = 0.95;
    std::int64_t leaf_evaluations = 0;
    for (int sim = 0; sim < simulations_; ++sim) {
        // --- selection ---
        // Every simulation replays from the root state, so the step
        // count restarts at the environment step count.
        std::int64_t steps = state.steps;
        Node* node = &root;
        std::vector<Cell> body = root_body;
        Cell food = root_food;
        int heading = root_heading;
        bool dead = false;
        Outcome outcome = Outcome::kLive;
        double path_value = 0.0;
        double disc = 1.0;
        while (!node->child_order.empty() && node->untried.empty() &&
               !dead && outcome != Outcome::kTimeout) {
            const int a = uct(*node, c_);
            node = node->children[a].get();
            const StepStateResult res = step_state(
                body, food, heading, walls, w, h, a, steps,
                state.max_steps, rng_);
            body = res.body;
            food = res.food;
            heading = res.heading;
            dead = res.dead;
            outcome = res.outcome;
            ++steps;
            if (res.ate) {
                path_value += disc;
            }
            disc *= gamma;
        }
        // --- expansion ---
        if (!dead && outcome != Outcome::kTimeout &&
            !node->untried.empty()) {
            const std::uint64_t idx =
                rng_.randrange(node->untried.size());
            const int a = node->untried[static_cast<std::size_t>(idx)];
            node->untried.erase(node->untried.begin() +
                                 static_cast<std::ptrdiff_t>(idx));
            auto child = std::make_unique<Node>(node, a);
            Node* child_ptr = child.get();
            node->children[a] = std::move(child);
            node->child_order.push_back(a);
            node = child_ptr;
            const StepStateResult res = step_state(
                body, food, heading, walls, w, h, a, steps,
                state.max_steps, rng_);
            body = res.body;
            food = res.food;
            heading = res.heading;
            dead = res.dead;
            outcome = res.outcome;
            ++steps;
            if (res.ate) {
                path_value += disc;
            }
            disc *= gamma;
        }
        // --- simulation ---
        double value = 0.0;
        if (dead || outcome == Outcome::kTimeout ||
            (outcome == Outcome::kWin && leaf_evaluator_)) {
            // A win has no future food to value, so learned leaf
            // scoring stops at the path value. The rollout path
            // keeps its historical sentinel behavior (and RNG draw
            // pattern) exactly as recorded.
            value = path_value;
        } else if (leaf_evaluator_) {
            leaf_evaluations += 1;
            const double leaf_value =
                leaf_evaluator_(body, food, heading, walls, w, h);
            if (!std::isfinite(leaf_value)) {
                throw std::invalid_argument(
                    "leaf_evaluator returned a non-finite value; "
                    "predictions must be finite");
            }
            value = path_value + disc * leaf_value;
        } else {
            // A win inside the tree keeps the historical no-food
            // sentinel, so the rollout runs exactly as it always has
            // (it can score nothing further on a full board).
            value = path_value +
                    rollout(body, food, heading, walls, w, h, disc, gamma,
                            steps, state.max_steps, rng_);
        }
        // --- backprop ---
        for (Node* n = node; n != nullptr; n = n->parent) {
            n->visits += 1;
            n->value += value;
        }
    }

    last_leaf_evaluations_ = leaf_evaluations;

    // Most-visited root child wins (mcts.py lines 200-206).
    MctsSearchResult result;
    int best_a = kStraight;
    long long best_v = -1;
    for (const int a : root.child_order) {
        const Node& ch = *root.children[a];
        result.root_children.push_back(
            MctsRootChild{a, ch.visits, ch.value});
        if (ch.visits > best_v) {
            best_v = ch.visits;
            best_a = a;
        }
    }
    result.action = best_a;
    result.workers_used = 1;
    result.simulations_completed = simulations_;
    return result;
}

MctsSearchResult MCTSPlayer::search_batch_parallel(
    const MctsState& state, const MctsWalls& walls) {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    return search_single_tree(state, walls);
#else
    // Batch-parallel shared-tree search. Each batch runs up to
    // `workers` simulations: selection and expansion for the batch
    // run sequentially in batch order on the master RNG stream,
    // with virtual loss on every pending path so later selections
    // in the batch are pushed away from paths already in flight;
    // the batch rollouts then run on worker threads, each on a
    // seed spawned from the master stream in batch order before
    // any thread starts; backpropagation applies in batch order,
    // removing the virtual loss. Every observable order is fixed,
    // so scheduling cannot change the result, and the master
    // stream advances deterministically, which keeps repeated
    // searches on one player reproducible.
    //
    // Virtual loss is one discounted food unit, the scale of the
    // values being averaged: strong enough to diversify a batch,
    // small enough not to distort the statistics it temporarily
    // offsets. It is removed exactly on backpropagation, so final
    // visits and values carry no trace of it.
    constexpr double kVirtualLoss = 1.0;
    constexpr double gamma = 0.95;
    const int effective = std::min(workers_, simulations_);
    const int w = state.width;
    const int h = state.height;

    struct Pending {
        std::vector<Node*> path;
        std::vector<Cell> body;
        Cell food{-1, -1};
        int heading = 1;
        std::int64_t steps = 0;
        double path_value = 0.0;
        double disc = 1.0;
        bool dead = false;
        Outcome outcome = Outcome::kLive;
        double value = 0.0;
    };

    // A small persistent pool for the whole search: spawning
    // threads per batch measured slower than the single-tree
    // search at width 2, because a 320-simulation search is 160
    // batches. Pool threads only execute the current batch's
    // rollout by index; every order that affects the result is
    // fixed by the batch protocol above, never by which thread
    // wakes first. The main thread runs index 0 itself.
    std::mutex pool_mutex;
    std::condition_variable pool_start;
    std::condition_variable pool_finished;
    std::function<void(int)> run_batch;
    std::vector<std::exception_ptr> errors;
    int pool_generation = 0;
    int pool_done = 0;
    bool pool_stop = false;
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(effective - 1));
    try {
        for (int i = 1; i < effective; ++i) {
            pool.emplace_back([&, i] {
                int seen_generation = 0;
                for (;;) {
                    std::function<void(int)> task;
                    {
                        std::unique_lock<std::mutex> lock(pool_mutex);
                        pool_start.wait(lock, [&] {
                            return pool_stop ||
                                   pool_generation != seen_generation;
                        });
                        if (pool_stop) {
                            return;
                        }
                        seen_generation = pool_generation;
                        task = run_batch;
                    }
                    task(i);
                    {
                        std::lock_guard<std::mutex> lock(pool_mutex);
                        ++pool_done;
                    }
                    pool_finished.notify_one();
                }
            });
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(pool_mutex);
            pool_stop = true;
        }
        pool_start.notify_all();
        for (std::thread& thread : pool) {
            thread.join();
        }
        throw;
    }
    // The pool shuts down on every exit path below, including a
    // rollout exception rethrown from a batch.
    struct PoolGuard {
        std::mutex& mutex;
        std::condition_variable& start;
        bool& stop;
        std::vector<std::thread>& threads;
        ~PoolGuard() {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stop = true;
            }
            start.notify_all();
            for (std::thread& thread : threads) {
                thread.join();
            }
        }
    };
    PoolGuard pool_guard{pool_mutex, pool_start, pool_stop, pool};

    Node root(nullptr, -1);
    int completed = 0;
    while (completed < simulations_) {
        const int batch_size =
            std::min(effective, simulations_ - completed);
        std::vector<Pending> batch;
        batch.reserve(static_cast<std::size_t>(batch_size));
        // Spawn rollout seeds for the whole batch in batch order,
        // before selection, so the master stream layout of a batch
        // does not depend on which simulations turn out to need a
        // rollout.
        std::vector<std::int64_t> seeds;
        seeds.reserve(static_cast<std::size_t>(batch_size));
        for (int i = 0; i < batch_size; ++i) {
            seeds.push_back(
                static_cast<std::int64_t>(rng_.getrandbits(63)));
        }
        // Selection and expansion, sequentially in batch order.
        for (int i = 0; i < batch_size; ++i) {
            Pending pending;
            pending.steps = state.steps;
            pending.body = state.body;
            pending.food = state.food;
            pending.heading = state.heading;
            Node* node = &root;
            pending.path.push_back(node);
            while (!node->child_order.empty() &&
                   node->untried.empty() && !pending.dead &&
                   pending.outcome != Outcome::kTimeout) {
                const int a = uct(*node, c_);
                node = node->children[a].get();
                pending.path.push_back(node);
                const StepStateResult res = step_state(
                    pending.body, pending.food, pending.heading, walls,
                    w, h, a, pending.steps, state.max_steps, rng_);
                pending.body = res.body;
                pending.food = res.food;
                pending.heading = res.heading;
                pending.dead = res.dead;
                pending.outcome = res.outcome;
                ++pending.steps;
                if (res.ate) {
                    pending.path_value += pending.disc;
                }
                pending.disc *= gamma;
            }
            if (!pending.dead &&
                pending.outcome != Outcome::kTimeout &&
                !node->untried.empty()) {
                const std::uint64_t idx =
                    rng_.randrange(node->untried.size());
                const int a =
                    node->untried[static_cast<std::size_t>(idx)];
                node->untried.erase(
                    node->untried.begin() +
                    static_cast<std::ptrdiff_t>(idx));
                auto child = std::make_unique<Node>(node, a);
                Node* child_ptr = child.get();
                node->children[a] = std::move(child);
                node->child_order.push_back(a);
                node = child_ptr;
                pending.path.push_back(node);
                const StepStateResult res = step_state(
                    pending.body, pending.food, pending.heading, walls,
                    w, h, a, pending.steps, state.max_steps, rng_);
                pending.body = res.body;
                pending.food = res.food;
                pending.heading = res.heading;
                pending.dead = res.dead;
                pending.outcome = res.outcome;
                ++pending.steps;
                if (res.ate) {
                    pending.path_value += pending.disc;
                }
                pending.disc *= gamma;
            }
            // Virtual loss: count the visit now and offset the
            // value, so the next selection in this batch sees the
            // path as already explored and temporarily worse.
            for (Node* n : pending.path) {
                n->visits += 1;
                n->value -= kVirtualLoss;
            }
            batch.push_back(std::move(pending));
        }
        // Rollouts in parallel on the pool below. A leaf
        // evaluator cannot be set on this path (refused at
        // construction), so a win keeps the historical sentinel
        // rollout exactly as the single-tree search runs it.
        errors.assign(static_cast<std::size_t>(batch_size), nullptr);
        run_batch = [this, &batch, &errors, &walls, &seeds, batch_size,
                     w, h, max_steps = state.max_steps](int i) {
            if (i >= batch_size) {
                return;
            }
            Pending& pending = batch[static_cast<std::size_t>(i)];
            try {
                if (pending.dead ||
                    pending.outcome == Outcome::kTimeout) {
                    pending.value = pending.path_value;
                } else {
                    PythonRandom rollout_rng(
                        seeds[static_cast<std::size_t>(i)]);
                    pending.value =
                        pending.path_value +
                        rollout(pending.body, pending.food,
                                pending.heading, walls, w, h,
                                pending.disc, gamma, pending.steps,
                                max_steps, rollout_rng);
                }
            } catch (...) {
                errors[static_cast<std::size_t>(i)] =
                    std::current_exception();
            }
        };
        {
            std::lock_guard<std::mutex> lock(pool_mutex);
            ++pool_generation;
            pool_done = 0;
        }
        pool_start.notify_all();
        run_batch(0);
        {
            std::unique_lock<std::mutex> lock(pool_mutex);
            pool_finished.wait(lock, [&] {
                return pool_done == effective - 1;
            });
        }
        for (const std::exception_ptr& error : errors) {
            if (error) {
                std::rethrow_exception(error);
            }
        }
        // Backpropagation in batch order: add the real value and
        // remove the virtual loss; visits were counted at
        // selection time.
        for (const Pending& pending : batch) {
            for (Node* n : pending.path) {
                n->value += pending.value + kVirtualLoss;
            }
        }
        completed += batch_size;
    }

    MctsSearchResult result;
    result.workers_used = effective;
    result.simulations_completed = simulations_;
    int best_a = kStraight;
    long long best_v = -1;
    for (const int a : root.child_order) {
        const Node& ch = *root.children[a];
        result.root_children.push_back(
            MctsRootChild{a, ch.visits, ch.value});
        if (ch.visits > best_v) {
            best_v = ch.visits;
            best_a = a;
        }
    }
    result.action = best_a;
    return result;
#endif
}

MctsSearchResult MCTSPlayer::search_with_stats(const MctsState& state,
                                               const MctsWalls& walls) {
    validate_search_state(state, walls);
    if ((state.food.r == -1 && state.food.c == -1) ||
        (state.max_steps >= 0 && state.steps >= state.max_steps)) {
        // Refuse before spawning rollout seeds, so a refused search
        // consumes nothing from the master stream on either path.
        throw std::runtime_error(
            "search() called on finished episode; call reset() first");
    }
    MctsSearchResult result = workers_ > 1
                                  ? search_batch_parallel(state, walls)
                                  : search_single_tree(state, walls);
    last_workers_used_ = result.workers_used;
    if (workers_ > 1) {
        last_leaf_evaluations_ = 0;
    }
    return result;
}

int MCTSPlayer::search(const MctsState& state, const MctsWalls& walls) {
    return search_with_stats(state, walls).action;
}

}  // namespace narcade
