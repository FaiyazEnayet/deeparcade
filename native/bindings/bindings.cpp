// bindings.cpp: the pybind11 module `narcade_native` (CPP-04).
//
// A thin conversion layer over the verified C++ core in
// native/include/narcade/*.hpp (PythonRandom, SnakeEnv, QLearningAgent,
// policies, MCTSPlayer). It contains NO game or search logic: every method
// converts arguments, calls the C++ API, and converts the result back.
// Behavioral parity with the Python package is inherited from the core,
// whose parity is gated on the golden fixtures and differential fuzzers
// under native/golden/ and tools/native_*_fuzz.py.
//
// Documented API gaps bridged here (core headers are not modified):
//  1. narcade::MCTSPlayer::search takes a lightweight MctsState snapshot,
//     not a SnakeEnv. The binding snapshots any env-like object (the
//     Python SnakeEnv, this module's SnakeEnv, or the optional_backend
//     wrapper) by reading its width/height/body/food/heading/steps/
//     max_steps attributes, exactly the attributes
//     narcade.mcts.MCTSPlayer.search reads, so the native search stops
//     valuing food past the episode step limit just as Python does.
//     A finished episode (done, or food None on a terminal full board)
//     is refused with RuntimeError, matching Python search.
//  2. The C++ classes require an explicit integer seed; CPython's
//     seed=None (OS entropy) has no native counterpart. The bindings
//     default the seed to 0; callers wanting Python's unseeded behavior
//     should stay on the Python classes (see
//     src/narcade/optional_backend.py, which draws an entropy seed before
//     delegating when seed=None is passed with the native backend on).
//  3. PythonRandom::getrandbits is limited to k <= 64 (uint64_t result);
//     the core throws std::invalid_argument outside that range, which
//     pybind11 surfaces as ValueError, matching CPython's exception type
//     for negative k.

#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "narcade/replay.hpp"
#include "narcade/mcts.hpp"
#include "narcade/experiment_seeds.hpp"
#include "narcade/policies.hpp"
#include "narcade/planning_tradeoff.hpp"
#include "narcade/qlearn.hpp"
#include "narcade/rng.hpp"
#include "narcade/snake.hpp"
#include "narcade/transforms.hpp"
#include "narcade/value_estimator.hpp"
#include "narcade/value_search.hpp"

namespace py = pybind11;

namespace {

using namespace narcade;

// (row, col) tuple for one cell, mirroring the Python body/food shape.
py::tuple cell_tuple(const Cell& cell) { return py::make_tuple(cell.r, cell.c); }

// env.food: a tuple, or None exactly when the Python env's food is None.
py::object food_object(const SnakeEnv& env) {
    const std::optional<Cell> food = env.food();
    if (!food.has_value()) {
        return py::none();
    }
    return cell_tuple(*food);
}

// env.body: a tuple of (row, col) tuples, tail first, like tuple(env.body).
py::tuple body_tuple(const SnakeEnv& env) {
    const std::deque<Cell>& body = env.body();
    py::tuple out(static_cast<py::ssize_t>(body.size()));
    py::ssize_t i = 0;
    for (const Cell& cell : body) {
        out[i++] = cell_tuple(cell);
    }
    return out;
}

// SnakeEnv.step's Python contract: (state, reward, done, info) where info
// is {"reason": ...} or {}. The core returns the reason as an optional
// string instead, so the binding returns it in info's place: reason string
// or None. Callers wanting the exact dict shape use optional_backend.
py::tuple step_tuple(const StepResult& result) {
    py::object reason = py::none();
    if (result.reason.has_value()) {
        reason = py::str(*result.reason);
    }
    return py::make_tuple(result.state, result.reward, result.done, reason);
}

// Read one (row, col) pair out of any Python 2-sequence of ints.
Cell parse_cell(const py::handle& item) {
    const auto pair = py::cast<std::pair<int, int>>(item);
    return Cell{pair.first, pair.second};
}

// Snapshot the attributes MCTSPlayer.search reads into an MctsState.
MctsState snapshot_state(const py::object& env) {
    // Python search refuses a finished episode before searching;
    // the core refuses the won-board sentinel and the timeout
    // ending, and this check covers a death ending, whose food and
    // step count alone do not mark it finished.
    if (py::hasattr(env, "done") && py::cast<bool>(env.attr("done"))) {
        throw std::runtime_error(
            "search() called on finished episode; call reset() first");
    }
    MctsState state;
    state.width = py::cast<int>(env.attr("width"));
    state.height = py::cast<int>(env.attr("height"));
    state.heading = py::cast<int>(env.attr("heading"));
    for (const py::handle item : env.attr("body")) {
        state.body.push_back(parse_cell(item));
    }
    const py::object food = env.attr("food");
    state.food = food.is_none() ? Cell{-1, -1} : parse_cell(food);
    if (py::hasattr(env, "steps")) {
        state.steps = py::cast<std::int64_t>(env.attr("steps"));
    }
    if (py::hasattr(env, "max_steps")) {
        state.max_steps = py::cast<std::int64_t>(env.attr("max_steps"));
    }
    return state;
}

// Walls: an iterable of (row, col) pairs (a Python frozenset by default).
MctsWalls parse_walls(const py::object& walls) {
    MctsWalls out;
    if (walls.is_none()) {
        return out;
    }
    for (const py::handle item : walls) {
        const Cell cell = parse_cell(item);
        out.insert(mcts_cell_key(cell.r, cell.c));
    }
    return out;
}

int mcts_search(MCTSPlayer& player, const py::object& env,
                const py::object& walls) {
    const MctsState state = snapshot_state(env);
    const MctsWalls wall_set = parse_walls(walls);
    // The search itself touches no Python objects, so release the
    // GIL for its duration: batch-parallel worker threads then run
    // without blocking other Python threads, and a long
    // single-tree search stops freezing the interpreter too.
    py::gil_scoped_release release;
    return player.search(state, wall_set);
}

// Adapt a Python value_fn(body, food, heading, walls, width,
// height) to the native ValueFunction: body crosses as a tuple of
// (row, col) tuples and walls as a frozenset, the shapes the
// Python value_search players pass.
ValueFunction value_function_from_py(const py::function& value_fn) {
    return [value_fn](const std::vector<Cell>& body, Cell food,
                      int heading, const MctsWalls& walls, int width,
                      int height) {
        py::tuple body_tuple(static_cast<py::ssize_t>(body.size()));
        py::ssize_t i = 0;
        for (const Cell& cell : body) {
            body_tuple[i++] = cell_tuple(cell);
        }
        py::set wall_set;
        for (const std::int64_t key : walls) {
            const int r = static_cast<int>(key >> 32);
            const int c = static_cast<int>(
                static_cast<std::uint32_t>(key));
            wall_set.add(cell_tuple(Cell{r, c}));
        }
        const py::object result = value_fn(
            body_tuple, cell_tuple(food), heading,
            py::frozenset(wall_set), width, height);
        return py::cast<double>(result);
    };
}


// Frozen value estimator checkpoint document conversion: the
// Python document dict crosses as the typed ValueCheckpoint. The
// caller validates the document first with
// narcade.value_estimator.validate_value_checkpoint, which
// recomputes the weights SHA-256 over the canonical layers
// payload; the native validator then re-checks the structure,
// shapes and finiteness before any weight is stored. Nested
// layer values flatten row-major, with the nested shape checked
// against the declared shape at every level, so a ragged
// document refuses here exactly as the Python validator's
// shape check refuses it.
void flatten_layer_values(const py::handle& values,
                          const std::vector<std::int64_t>& shape,
                          std::size_t depth,
                          std::vector<double>& out,
                          const std::string& name) {
    if (depth == shape.size()) {
        if (py::isinstance<py::bool_>(values) ||
            (!py::isinstance<py::int_>(values) &&
             !py::isinstance<py::float_>(values))) {
            throw ValueEstimatorError(
                "layer '" + name + "' shape or values are invalid");
        }
        out.push_back(py::cast<double>(values));
        return;
    }
    if (!py::isinstance<py::list>(values) ||
        static_cast<std::int64_t>(py::len(values)) != shape[depth]) {
        throw ValueEstimatorError(
            "layer '" + name + "' shape or values are invalid");
    }
    for (const py::handle item : py::cast<py::list>(values)) {
        flatten_layer_values(item, shape, depth + 1, out, name);
    }
}

template <typename T>
T checkpoint_field(const py::dict& doc, const char* key) {
    if (!doc.contains(key)) {
        throw ValueEstimatorError(
            std::string("value checkpoint is missing '") + key + "'");
    }
    return py::cast<T>(doc[key]);
}

ValueCheckpoint value_checkpoint_from_py(const py::dict& doc) {
    ValueCheckpoint checkpoint;
    checkpoint.schema_version =
        checkpoint_field<std::int64_t>(doc, "schema_version");
    checkpoint.kind = checkpoint_field<std::string>(doc, "kind");
    checkpoint.label = checkpoint_field<std::string>(doc, "label");
    checkpoint.value_units =
        checkpoint_field<std::string>(doc, "value_units");
    checkpoint.gamma = checkpoint_field<double>(doc, "gamma");
    const py::dict config =
        checkpoint_field<py::dict>(doc, "config");
    checkpoint.encoder_variant =
        checkpoint_field<std::string>(config, "encoder_variant");
    checkpoint.channels =
        checkpoint_field<std::vector<int>>(config, "channels");
    checkpoint.pool_size =
        checkpoint_field<int>(config, "pool_size");
    checkpoint.hidden = checkpoint_field<int>(config, "hidden");
    checkpoint.weights_sha256 =
        checkpoint_field<std::string>(doc, "weights_sha256");
    const py::list layers =
        checkpoint_field<py::list>(doc, "layers");
    for (const py::handle item : layers) {
        if (!py::isinstance<py::dict>(item)) {
            throw ValueEstimatorError(
                "value checkpoint layers must be objects");
        }
        const py::dict layer_doc = py::cast<py::dict>(item);
        if (py::len(layer_doc) != 3 || !layer_doc.contains("name") ||
            !layer_doc.contains("shape") ||
            !layer_doc.contains("values")) {
            throw ValueEstimatorError(
                "each value checkpoint layer must hold exactly "
                "keys 'name', 'shape', 'values'");
        }
        ValueLayer layer;
        layer.name = py::cast<std::string>(layer_doc["name"]);
        layer.shape =
            py::cast<std::vector<std::int64_t>>(layer_doc["shape"]);
        flatten_layer_values(layer_doc["values"], layer.shape, 0,
                             layer.values, layer.name);
        checkpoint.layers.push_back(std::move(layer));
    }
    return checkpoint;
}

std::vector<Cell> cells_from_py(
    const std::vector<std::pair<int, int>>& body) {
    std::vector<Cell> cells;
    cells.reserve(body.size());
    for (const auto& cell : body) {
        cells.push_back(Cell{cell.first, cell.second});
    }
    return cells;
}

}  // namespace


// GeometricState conversion for the transforms bindings: a state
// crosses the boundary as (body, heading, food, width, height),
// where body is a sequence of (row, col) pairs and food is a pair
// or None, matching narcade.transforms.GeometricState fields.
GeometricState geometric_state_from_py(
    const std::vector<std::pair<int, int>>& body, int heading,
    const std::optional<std::pair<int, int>>& food, int width,
    int height) {
    std::vector<Cell> cells;
    cells.reserve(body.size());
    for (const auto& cell : body) {
        cells.push_back(Cell{cell.first, cell.second});
    }
    std::optional<Cell> food_cell;
    if (food.has_value()) {
        food_cell = Cell{food->first, food->second};
    }
    return GeometricState(std::move(cells), heading, food_cell, width,
                          height);
}

py::tuple geometric_state_to_py(const GeometricState& state) {
    py::list body;
    for (const Cell cell : state.body) {
        body.append(cell_tuple(cell));
    }
    py::object food = state.food.has_value()
                          ? py::object(cell_tuple(*state.food))
                          : py::object(py::none());
    return py::make_tuple(body, state.heading, food, state.width,
                          state.height);
}

// One augmentation sample crosses as (state, action, group_id),
// where state is the (body, heading, food, width, height) tuple
// above, matching the Python (GeometricState, action, group_id)
// triples expand_augmentation and assert_no_group_leakage take.
using GeometricStateTuple =
    std::tuple<std::vector<std::pair<int, int>>, int,
               std::optional<std::pair<int, int>>, int, int>;
using AugmentationSampleTuple =
    std::tuple<GeometricStateTuple, int, std::string>;

std::vector<AugmentationSample> augmentation_samples_from_py(
    const std::vector<AugmentationSampleTuple>& samples) {
    std::vector<AugmentationSample> out;
    out.reserve(samples.size());
    for (const auto& [state, action, group_id] : samples) {
        const auto& [body, heading, food, width, height] = state;
        out.push_back(AugmentationSample{
            geometric_state_from_py(body, heading, food, width,
                                    height),
            action, group_id});
    }
    return out;
}

py::list augmentation_samples_to_py(
    const std::vector<AugmentationSample>& samples) {
    py::list out;
    for (const AugmentationSample& sample : samples) {
        out.append(py::make_tuple(
            geometric_state_to_py(sample.state), sample.action,
            sample.group_id));
    }
    return out;
}

PYBIND11_MODULE(narcade_native, m) {
    m.doc() = "Native DeepArcade core (C++20) exposed via pybind11. "
              "Thin bindings over the fixture-verified implementations "
              "in native/; the Python package remains the default.";

    py::class_<PythonRandom>(m, "PythonRandom")
        .def(py::init<std::int64_t>(), py::arg("seed") = 0)
        .def("random", &PythonRandom::random)
        .def("getrandbits", &PythonRandom::getrandbits, py::arg("k"))
        .def("randrange", &PythonRandom::randrange, py::arg("n"))
        .def("randint", &PythonRandom::randint, py::arg("a"), py::arg("b"))
        .def("choice_index", &PythonRandom::choice_index, py::arg("len"))
        .def("randbelow", &PythonRandom::randbelow, py::arg("n"));

    // Planning versus inference tradeoff contract
    // (narcade.planning_tradeoff port): summaries recompute from
    // rows, selection is judged p95 first and score second.
    m.def("tradeoff_percentile", &tradeoff_percentile,
          py::arg("values"), py::arg("q"));
    m.def("select_under_latency_budget",
          [](const std::vector<std::tuple<std::string, double,
                                          double>>& arms,
             double p95_budget_seconds) {
              std::map<std::string, ArmSummary> summaries;
              for (const auto& [name, mean_score, p95] : arms) {
                  ArmSummary summary;
                  summary.mean_score = mean_score;
                  summary.p95_seconds = p95;
                  summaries[name] = summary;
              }
              const LatencySelection selection =
                  select_under_latency_budget(summaries,
                                              p95_budget_seconds);
              py::object selected =
                  selection.selected.has_value()
                      ? py::object(py::str(*selection.selected))
                      : py::object(py::none());
              return py::make_tuple(selection.p95_budget_seconds,
                                    selection.eligible, selected);
          },
          py::arg("arms"), py::arg("p95_budget_seconds"));
    m.def("summarize_arm_rows",
          [](const std::vector<
                 std::tuple<std::int64_t, std::int64_t, std::int64_t,
                            std::vector<double>, std::int64_t,
                            std::int64_t, std::int64_t, std::int64_t,
                            std::int64_t, std::int64_t>>& rows) {
              std::vector<TradeoffRow> native_rows;
              native_rows.reserve(rows.size());
              for (const auto& row : rows) {
                  TradeoffRow native_row;
                  native_row.index = std::get<0>(row);
                  native_row.score = std::get<1>(row);
                  native_row.steps = std::get<2>(row);
                  native_row.decision_seconds = std::get<3>(row);
                  native_row.decisions = static_cast<std::int64_t>(
                      native_row.decision_seconds.size());
                  native_row.simulations_completed = std::get<4>(row);
                  native_row.nodes_created_total = std::get<5>(row);
                  native_row.nodes_created_max = std::get<6>(row);
                  native_row.deadline_hits = std::get<7>(row);
                  native_row.node_budget_hits = std::get<8>(row);
                  native_row.value_evaluations = std::get<9>(row);
                  native_rows.push_back(std::move(native_row));
              }
              const ArmSummary summary =
                  summarize_arm_rows(native_rows);
              py::dict out;
              out["episodes"] = summary.episodes;
              out["mean_score"] = summary.mean_score;
              out["mean_steps"] = summary.mean_steps;
              out["decisions"] = summary.decisions;
              out["mean_seconds"] = summary.mean_seconds;
              out["p50_seconds"] = summary.p50_seconds;
              out["p95_seconds"] = summary.p95_seconds;
              out["simulations_per_decision"] =
                  summary.simulations_per_decision;
              out["nodes_per_decision"] = summary.nodes_per_decision;
              out["nodes_max"] = summary.nodes_max;
              out["deadline_hit_rate"] = summary.deadline_hit_rate;
              out["node_budget_hit_rate"] =
                  summary.node_budget_hit_rate;
              out["value_evaluations_per_decision"] =
                  summary.value_evaluations_per_decision;
              return out;
          },
          py::arg("rows"));

    py::class_<SnakeEnv>(m, "SnakeEnv")
        .def(py::init<int, int, std::int64_t>(), py::arg("width") = 12,
             py::arg("height") = 12, py::arg("seed") = 0)
        .def(py::init<int, int, std::int64_t, std::int64_t>(),
             py::arg("width"), py::arg("height"), py::arg("seed"),
             py::arg("max_steps"))
        .def("reset", &SnakeEnv::reset)
        .def("step",
             [](SnakeEnv& env, int action) { return step_tuple(env.step(action)); },
             py::arg("action"))
        .def("encode_state", &SnakeEnv::encode_state)
        .def_property_readonly("width", &SnakeEnv::width)
        .def_property_readonly("height", &SnakeEnv::height)
        .def_property_readonly("body", &body_tuple)
        .def_property_readonly("food", &food_object)
        .def_property_readonly("heading", &SnakeEnv::heading)
        .def_property_readonly("score", &SnakeEnv::score)
        .def_property_readonly("steps", &SnakeEnv::steps)
        .def_property_readonly("done", &SnakeEnv::done)
        .def_property_readonly("max_steps", &SnakeEnv::max_steps);

    py::class_<QLearningAgent>(m, "QLearningAgent")
        .def(py::init<int, int, double, double, double, std::int64_t>(),
             py::arg("n_states") = 32, py::arg("n_actions") = 3,
             py::arg("alpha") = 0.15, py::arg("gamma") = 0.9,
             py::arg("epsilon") = 1.0, py::arg("seed") = 0)
        .def("act", &QLearningAgent::act, py::arg("state"))
        .def("greedy", &QLearningAgent::greedy, py::arg("state"))
        .def("update", &QLearningAgent::update, py::arg("s"), py::arg("a"),
             py::arg("r"), py::arg("s_next"), py::arg("done"))
        .def_property(
            "q",
            [](const QLearningAgent& agent) { return agent.q(); },
            [](QLearningAgent& agent, const QLearningAgent::Table& q) {
                agent.set_q(q);
            })
        .def_property_readonly("n_states", &QLearningAgent::n_states)
        .def_property_readonly("n_actions", &QLearningAgent::n_actions)
        .def_property_readonly("alpha", &QLearningAgent::alpha)
        .def_property_readonly("gamma", &QLearningAgent::gamma)
        .def_property_readonly("epsilon", &QLearningAgent::epsilon);

    // Split registry and episode keys (narcade.experiment_seeds
    // port): derived keys are identical to the Python registry, so
    // native and Python runners address the same episodes.
    m.def("derive_key", &derive_key, py::arg("namespace"),
          py::arg("index"), py::arg("domain"));
    m.def("episode_keys",
          [](const std::string& split_namespace, std::int64_t start,
             std::int64_t count) {
              py::list out;
              for (const EpisodeKey& key :
                   episode_keys(split_namespace, start, count)) {
                  out.append(py::make_tuple(key.split_namespace,
                                            key.index, key.env_key,
                                            key.policy_key));
              }
              return out;
          },
          py::arg("namespace"), py::arg("start"), py::arg("count"));
    m.def("check_split_use", &check_split_use, py::arg("namespace"),
          py::arg("purpose"));
    m.def("check_split_allocation", &check_split_allocation,
          py::arg("namespace"), py::arg("start"), py::arg("count"),
          py::arg("study"));
    m.def("legacy_training_seed_range", &legacy_training_seed_range,
          py::arg("seed") = 7, py::arg("episodes") = 30000);
    m.def("legacy_eval_seed_range", &legacy_eval_seed_range,
          py::arg("n") = 500);

    py::class_<RandomPolicy>(m, "RandomPolicy")
        .def(py::init<std::int64_t>(), py::arg("seed") = 0)
        // The Python RandomPolicy.act(env) ignores the env; the native
        // signature takes no env at all.
        .def("act", [](RandomPolicy& policy) { return policy.act(); });

    py::class_<GreedyPolicy>(m, "GreedyPolicy")
        .def(py::init<>())
        .def_static("act",
                    [](const SnakeEnv& env) { return GreedyPolicy::act(env); },
                    py::arg("env"));

    py::class_<QTablePolicy>(m, "QTablePolicy")
        .def(py::init<QTablePolicy::Table>(), py::arg("qtable"))
        .def("act", &QTablePolicy::act, py::arg("env"))
        .def("best_action", &QTablePolicy::best_action)
        .def_property_readonly("qtable", &QTablePolicy::qtable);

    // Prioritized replay and n-step returns (narcade.replay port).
    // Transitions cross as caller-owned integer ids; sampling takes
    // uniform draws so a batch reproduces from its recorded draws.
    m.def("n_step_return",
          [](const std::vector<double>& rewards,
             const std::vector<bool>& dones, double gamma,
             double bootstrap_value) {
              const NStepReturn result =
                  n_step_return(rewards, dones, gamma, bootstrap_value);
              return py::make_tuple(result.value, result.horizon,
                                    result.truncated);
          },
          py::arg("rewards"), py::arg("dones"), py::arg("gamma"),
          py::arg("bootstrap_value") = 0.0);
    py::class_<NStepAccumulator>(m, "NStepAccumulator")
        .def(py::init<int, double>(), py::arg("n"), py::arg("gamma"))
        .def("push",
             [](NStepAccumulator& accumulator, std::int64_t state,
                int action, double reward, std::int64_t next_state,
                bool done) {
                 py::list out;
                 for (const NStepTransition& emitted :
                      accumulator.push(ReplayTransition{
                          state, action, reward, next_state, done})) {
                     out.append(py::make_tuple(
                         emitted.state, emitted.action, emitted.value,
                         emitted.next_state, emitted.done,
                         emitted.horizon));
                 }
                 return out;
             },
             py::arg("state"), py::arg("action"), py::arg("reward"),
             py::arg("next_state"), py::arg("done"))
        .def("flush", [](NStepAccumulator& accumulator) {
            py::list out;
            for (const NStepTransition& emitted :
                 accumulator.flush()) {
                out.append(py::make_tuple(
                    emitted.state, emitted.action, emitted.value,
                    emitted.next_state, emitted.done, emitted.horizon));
            }
            return out;
        })
        .def_property_readonly("pending",
                               &NStepAccumulator::pending);
    py::class_<PrioritizedReplayBuffer>(m, "PrioritizedReplayBuffer")
        .def(py::init<int, double, double>(), py::arg("capacity"),
             py::arg("alpha") = 0.6, py::arg("epsilon") = 1e-6)
        .def("add", &PrioritizedReplayBuffer::add,
             py::arg("transition_id"))
        .def("sample_with_draws",
             [](const PrioritizedReplayBuffer& buffer,
                const std::vector<double>& draws, double beta) {
                 const ReplaySample sample =
                     buffer.sample_with_draws(draws, beta);
                 return py::make_tuple(sample.indices,
                                       sample.transition_ids,
                                       sample.weights);
             },
             py::arg("draws"), py::arg("beta") = 0.4)
        .def("update_priorities",
             &PrioritizedReplayBuffer::update_priorities,
             py::arg("indices"), py::arg("td_errors"))
        .def_property_readonly("priorities",
                               &PrioritizedReplayBuffer::priorities)
        .def_property_readonly(
            "transition_ids",
            &PrioritizedReplayBuffer::transition_ids)
        .def_property_readonly(
            "sampling_probabilities",
            &PrioritizedReplayBuffer::sampling_probabilities)
        .def("total_scaled_priority",
             &PrioritizedReplayBuffer::total_scaled_priority)
        .def("__len__", &PrioritizedReplayBuffer::size);


    // Free-function forms of the policy actions, for callers that hold a
    // bare Q-table instead of a QTablePolicy object.
    m.def("greedy_policy_act",
          [](const SnakeEnv& env) { return GreedyPolicy::act(env); },
          py::arg("env"));
    m.def("qtable_policy_act",
          [](const QTablePolicy::Table& qtable, const SnakeEnv& env) {
              return QTablePolicy(qtable).act(env);
          },
          py::arg("qtable"), py::arg("env"));

    py::class_<MCTSPlayer>(m, "MCTSPlayer")
        .def(py::init<int, int, double, std::int64_t, int>(),
             py::arg("simulations") = 300, py::arg("rollout_steps") = 100,
             py::arg("c") = 1.0, py::arg("seed") = 0,
             py::arg("workers") = 1)
        .def("search", &mcts_search, py::arg("env"),
             py::arg("walls") = py::none())
        .def("act", &mcts_search, py::arg("env"),
             py::arg("walls") = py::none())
        .def_property_readonly("workers", &MCTSPlayer::workers)
        .def_property_readonly("last_workers_used",
                               &MCTSPlayer::last_workers_used);

    // Geometric transforms (narcade.transforms port): dihedral
    // state/action transforms, egocentric encoding with its global
    // summary, and symmetry augmentation with the leakage guard.
    m.def("transform_geometric_state",
          [](const std::vector<std::pair<int, int>>& body, int heading,
             const std::optional<std::pair<int, int>>& food, int width,
             int height, int quarter_turns, bool reflect) {
              return geometric_state_to_py(transform_state(
                  geometric_state_from_py(body, heading, food, width,
                                          height),
                  quarter_turns, reflect));
          },
          py::arg("body"), py::arg("heading"), py::arg("food"),
          py::arg("width") = 12, py::arg("height") = 12,
          py::arg("quarter_turns") = 0, py::arg("reflect") = false);
    m.def("transform_action", &transform_action, py::arg("action"),
          py::arg("quarter_turns") = 0, py::arg("reflect") = false);
    m.def("global_summary",
          [](const std::vector<std::pair<int, int>>& body, int heading,
             const std::optional<std::pair<int, int>>& food, int width,
             int height) {
              const auto summary = global_summary(
                  geometric_state_from_py(body, heading, food, width,
                                          height));
              return std::vector<float>(summary.begin(),
                                        summary.end());
          },
          py::arg("body"), py::arg("heading"), py::arg("food"),
          py::arg("width") = 12, py::arg("height") = 12);
    m.def("encode_egocentric",
          [](const std::vector<std::pair<int, int>>& body, int heading,
             const std::optional<std::pair<int, int>>& food, int width,
             int height, int window) {
              const EgocentricEncoding encoding = encode_egocentric(
                  geometric_state_from_py(body, heading, food, width,
                                          height),
                  window);
              return py::make_tuple(
                  encoding.local,
                  std::vector<float>(encoding.summary.begin(),
                                     encoding.summary.end()),
                  encoding.window);
          },
          py::arg("body"), py::arg("heading"), py::arg("food"),
          py::arg("width") = 12, py::arg("height") = 12,
          py::arg("window") = kEgocentricWindow);
    m.def("inverse_transform_geometric_state",
          [](const std::vector<std::pair<int, int>>& body, int heading,
             const std::optional<std::pair<int, int>>& food, int width,
             int height, int quarter_turns, bool reflect) {
              return geometric_state_to_py(inverse_transform_state(
                  geometric_state_from_py(body, heading, food, width,
                                          height),
                  quarter_turns, reflect));
          },
          py::arg("body"), py::arg("heading"), py::arg("food"),
          py::arg("width") = 12, py::arg("height") = 12,
          py::arg("quarter_turns") = 0, py::arg("reflect") = false);
    m.def("encode_absolute",
          [](const std::vector<std::pair<int, int>>& body, int heading,
             const std::optional<std::pair<int, int>>& food, int width,
             int height) {
              const AbsoluteEncoding encoding = encode_absolute(
                  geometric_state_from_py(body, heading, food, width,
                                          height));
              return py::make_tuple(
                  encoding.spatial,
                  std::vector<float>(encoding.heading.begin(),
                                     encoding.heading.end()),
                  encoding.width, encoding.height);
          },
          py::arg("body"), py::arg("heading"), py::arg("food"),
          py::arg("width") = 12, py::arg("height") = 12);
    m.def("expand_augmentation",
          [](const std::vector<AugmentationSampleTuple>& samples,
             const std::string& mode) {
              return augmentation_samples_to_py(expand_augmentation(
                  augmentation_samples_from_py(samples), mode));
          },
          py::arg("samples"), py::arg("mode"));
    // Value-guided search remainder (narcade.value_search port):
    // the value-only and hybrid arm players over a Python
    // value_fn, plus the compute budget and ledger they are
    // judged under. Nothing activates by default; the Python
    // players remain the reference.
    m.def("value_percentile", &value_percentile, py::arg("values"),
          py::arg("q"));
    m.def("clip_value", &clip_value, py::arg("value"));
    py::class_<ComputeBudget>(m, "ComputeBudget")
        .def(py::init<std::int64_t, double, std::int64_t>(),
             py::arg("simulator_calls"),
             py::arg("wall_seconds") = kWallSecondsCeiling,
             py::arg("rollout_steps") = kFixedRolloutSteps)
        .def_readonly("simulator_calls",
                      &ComputeBudget::simulator_calls)
        .def_readonly("wall_seconds", &ComputeBudget::wall_seconds)
        .def_readonly("rollout_steps",
                      &ComputeBudget::rollout_steps);
    m.def("require_matched_budgets",
          [](const std::map<std::string, ComputeBudget>& budgets) {
              return require_matched_budgets(budgets);
          },
          py::arg("budgets"));
    py::class_<ComputeLedger>(m, "ComputeLedger")
        .def(py::init<>())
        .def("record_decision", &ComputeLedger::record_decision,
             py::arg("simulator_calls") = 0,
             py::arg("value_evaluations") = 0)
        .def("check_decision", &ComputeLedger::check_decision,
             py::arg("budget"), py::arg("simulator_calls"),
             py::arg("elapsed_seconds"))
        .def_readonly("simulator_calls",
                      &ComputeLedger::simulator_calls)
        .def_readonly("value_evaluations",
                      &ComputeLedger::value_evaluations)
        .def_readonly("decisions", &ComputeLedger::decisions)
        .def_property_readonly(
            "simulator_calls_per_decision",
            &ComputeLedger::simulator_calls_per_decision)
        .def_property_readonly(
            "value_evaluations_per_decision",
            &ComputeLedger::value_evaluations_per_decision);
    py::class_<ValueOnlyPlayer>(m, "ValueOnlyPlayer")
        .def(py::init([](const py::function& value_fn,
                         std::int64_t seed) {
                 return ValueOnlyPlayer(
                     value_function_from_py(value_fn), seed);
             }),
             py::arg("value_fn"), py::arg("seed") = 0)
        .def("action_values",
             [](ValueOnlyPlayer& player, const py::object& env,
                const py::object& walls) {
                 const std::array<double, 3> scores =
                     player.action_values(snapshot_state(env),
                                          parse_walls(walls));
                 py::dict out;
                 out[py::int_(0)] = scores[0];
                 out[py::int_(1)] = scores[1];
                 out[py::int_(2)] = scores[2];
                 return out;
             },
             py::arg("env"), py::arg("walls") = py::none())
        .def("act",
             [](ValueOnlyPlayer& player, const py::object& env,
                const py::object& walls) {
                 return player.act(snapshot_state(env),
                                   parse_walls(walls));
             },
             py::arg("env"), py::arg("walls") = py::none())
        .def_property_readonly(
            "last_value_evaluations",
            &ValueOnlyPlayer::last_value_evaluations);
    py::class_<HybridPlayer>(m, "HybridPlayer")
        .def(py::init([](std::int64_t simulations,
                         const py::function& value_fn,
                         std::int64_t seed, double c) {
                 return HybridPlayer(
                     simulations, value_function_from_py(value_fn),
                     seed, c);
             }),
             py::arg("simulations"), py::arg("value_fn"),
             py::arg("seed") = 0, py::arg("c") = 1.0)
        .def("act",
             [](HybridPlayer& player, const py::object& env,
                const py::object& walls) {
                 return player.act(snapshot_state(env),
                                   parse_walls(walls));
             },
             py::arg("env"), py::arg("walls") = py::none())
        .def_property_readonly(
            "last_value_evaluations",
            &HybridPlayer::last_value_evaluations);


    // Frozen value estimator inference (narcade.value_estimator
    // port): the quantized age encoding and the estimator
    // callable over a validated checkpoint document. The caller
    // validates the document with the Python
    // validate_value_checkpoint first (that is where the weights
    // hash is recomputed); construction re-validates the typed
    // document natively. Nothing activates by default.
    m.def("encode_value_state",
          [](const std::vector<std::pair<int, int>>& body,
             const std::optional<std::pair<int, int>>& food,
             int heading) {
              std::optional<Cell> food_cell;
              if (food.has_value()) {
                  food_cell = Cell{food->first, food->second};
              }
              const ValueEncoding encoding = encode_value_state(
                  cells_from_py(body), food_cell, heading);
              return py::make_tuple(
                  std::vector<int>(encoding.spatial.begin(),
                                   encoding.spatial.end()),
                  std::vector<float>(encoding.heading.begin(),
                                     encoding.heading.end()));
          },
          py::arg("body"), py::arg("food"), py::arg("heading"));
    py::class_<FrozenValueEstimator>(m, "FrozenValueEstimator")
        .def(py::init([](const py::dict& doc) {
                 return FrozenValueEstimator(
                     value_checkpoint_from_py(doc));
             }),
             py::arg("checkpoint"))
        .def("__call__",
             [](const FrozenValueEstimator& estimator,
                const std::vector<std::pair<int, int>>& body,
                const std::optional<std::pair<int, int>>& food,
                int heading, const py::object& walls, int width,
                int height) {
                 (void)walls;  // ignored, as in Python
                 std::optional<Cell> food_cell;
                 if (food.has_value()) {
                     food_cell = Cell{food->first, food->second};
                 }
                 return estimator(cells_from_py(body), food_cell,
                                  heading, width, height);
             },
             py::arg("body"), py::arg("food"), py::arg("heading"),
             py::arg("walls"), py::arg("width"), py::arg("height"))
        .def_property_readonly("weights_sha256",
                               &FrozenValueEstimator::weights_sha256);

    m.def("assert_no_group_leakage",
          [](const std::vector<AugmentationSampleTuple>& train_samples,
             const std::vector<AugmentationSampleTuple>&
                 held_out_samples) {
              assert_no_group_leakage(
                  augmentation_samples_from_py(train_samples),
                  augmentation_samples_from_py(held_out_samples));
          },
          py::arg("train_samples"), py::arg("held_out_samples"));
}
