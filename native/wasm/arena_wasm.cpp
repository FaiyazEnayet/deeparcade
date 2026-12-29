// Implementation of the C ABI WASM bridge for DeepArcade.
#include "arena_wasm.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "narcade/dqn_infer.hpp"
#include "narcade/mcts.hpp"
#include "narcade/snake.hpp"

namespace {

struct LastSearchStats {
    bool valid = false;
    int chosen_action = 0;
    int simulations = 0;
    int rollout_steps = 0;
    double exploration_c = 1.0;
    std::int64_t simulations_completed = 0;
    std::array<long long, 3> visits{0, 0, 0};
    std::array<double, 3> values{0.0, 0.0, 0.0};
    std::array<bool, 3> present{false, false, false};
};

struct LastDqnStats {
    bool loaded = false;
    bool valid = false;
    int chosen_action = 0;
    std::array<float, narcade::kDqnActions> logits{0.0f, 0.0f, 0.0f};
};

narcade::MctsState to_mcts_state(const narcade::SnakeEnv& env) {
    narcade::MctsState st;
    st.width = env.width();
    st.height = env.height();
    st.body.assign(env.body().begin(), env.body().end());
    st.food = env.food().has_value() ? *env.food() : narcade::Cell{-1, -1};
    st.heading = env.heading();
    st.steps = env.steps();
    st.max_steps = env.max_steps();
    return st;
}

std::string json_escape(const std::string& input) {
    std::ostringstream oss;
    for (const char ch : input) {
        switch (ch) {
            case '"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default: oss << ch; break;
        }
    }
    return oss.str();
}

void write_finite_double(std::ostringstream& oss, double value) {
    if (std::isfinite(value)) {
        oss << std::setprecision(6) << value;
    } else {
        oss << "null";
    }
}

void copy_layer_weights(narcade::DqnLayer& dst,
                        const float* w_src,
                        const float* b_src,
                        int out_dim,
                        int in_dim) {
    dst.w.assign(static_cast<std::size_t>(out_dim),
                 std::vector<float>(static_cast<std::size_t>(in_dim), 0.0f));
    for (int j = 0; j < out_dim; ++j) {
        const std::size_t row_off = static_cast<std::size_t>(j) *
                                    static_cast<std::size_t>(in_dim);
        for (int i = 0; i < in_dim; ++i) {
            const float val = w_src[row_off + static_cast<std::size_t>(i)];
            if (!std::isfinite(val)) {
                throw std::invalid_argument("DQN weight contains non-finite value");
            }
            dst.w[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = val;
        }
    }
    dst.b.resize(static_cast<std::size_t>(out_dim));
    for (int j = 0; j < out_dim; ++j) {
        const float val = b_src[j];
        if (!std::isfinite(val)) {
            throw std::invalid_argument("DQN bias contains non-finite value");
        }
        dst.b[static_cast<std::size_t>(j)] = val;
    }
}

}  // namespace

struct NarcadeArenaHandle {
    narcade::SnakeEnv env;
    narcade::MctsWalls walls;
    std::vector<narcade::Cell> wall_list;
    std::unique_ptr<narcade::DqnNet> dqn;
    double last_reward = 0.0;
    std::string last_reason;
    LastSearchStats last_mcts;
    LastDqnStats last_dqn;
    std::string snapshot_cache;
    std::string last_error;

    NarcadeArenaHandle(int width, int height, std::int32_t seed)
        : env(width, height, static_cast<std::int64_t>(seed)) {
        env.reset();
    }

    void set_error(const std::string& msg) { last_error = msg; }
    void clear_error() { last_error.clear(); }
};

extern "C" {

NARCADE_WASM_API NarcadeArenaHandle* narcade_arena_create(
    int width, int height, std::int32_t seed) {
    if (width < 4 || width > 32 || height < 4 || height > 32) {
        return nullptr;
    }
    try {
        return new NarcadeArenaHandle(width, height, seed);
    } catch (...) {
        return nullptr;
    }
}

NARCADE_WASM_API void narcade_arena_destroy(NarcadeArenaHandle* handle) {
    delete handle;
}

NARCADE_WASM_API int narcade_arena_reset(
    NarcadeArenaHandle* handle, int width, int height, std::int32_t seed) {
    if (!handle) {
        return -1;
    }
    if (width < 4 || width > 32 || height < 4 || height > 32) {
        handle->set_error("board dimensions must be between 4 and 32");
        return -1;
    }
    try {
        handle->env = narcade::SnakeEnv(width, height,
                                        static_cast<std::int64_t>(seed));
        handle->env.reset();
        handle->walls.clear();
        handle->wall_list.clear();
        handle->last_reward = 0.0;
        handle->last_reason.clear();
        handle->last_mcts = LastSearchStats{};
        handle->last_dqn.valid = false;
        handle->clear_error();
        return 0;
    } catch (const std::exception& ex) {
        handle->set_error(ex.what());
        return -1;
    }
}

NARCADE_WASM_API int narcade_arena_step(
    NarcadeArenaHandle* handle, int action) {
    if (!handle) {
        return -1;
    }
    try {
        const narcade::StepResult res = handle->env.step(action);
        handle->last_reward = res.reward;
        handle->last_reason = res.reason.value_or("");
        handle->clear_error();
        return 0;
    } catch (const std::exception& ex) {
        handle->set_error(ex.what());
        return -1;
    }
}

NARCADE_WASM_API int narcade_arena_set_walls(
    NarcadeArenaHandle* handle, const std::int32_t* coords, int pair_count) {
    if (!handle) {
        return -1;
    }
    if (pair_count < 0 || (pair_count > 0 && !coords)) {
        handle->set_error("invalid wall coordinate buffer");
        return -1;
    }
    try {
        narcade::MctsWalls next_walls;
        std::vector<narcade::Cell> next_list;
        next_list.reserve(static_cast<std::size_t>(pair_count));
        const int w = handle->env.width();
        const int h = handle->env.height();
        for (int i = 0; i < pair_count; ++i) {
            const int r = coords[2 * i];
            const int c = coords[2 * i + 1];
            if (r < 0 || r >= h || c < 0 || c >= w) {
                throw std::invalid_argument("wall coordinate out of bounds");
            }
            const std::int64_t key = narcade::mcts_cell_key(r, c);
            if (next_walls.insert(key).second) {
                next_list.push_back(narcade::Cell{r, c});
            }
        }
        handle->walls = std::move(next_walls);
        handle->wall_list = std::move(next_list);
        handle->clear_error();
        return 0;
    } catch (const std::exception& ex) {
        handle->set_error(ex.what());
        return -1;
    }
}

NARCADE_WASM_API int narcade_arena_mcts_search(
    NarcadeArenaHandle* handle, int simulations, int rollout_steps,
    double exploration_c, std::int32_t seed) {
    if (!handle) {
        return -1;
    }
    try {
        narcade::MCTSPlayer player(
            simulations, rollout_steps, exploration_c,
            static_cast<std::int64_t>(seed), 1);
        const narcade::MctsState state = to_mcts_state(handle->env);
        const narcade::MctsSearchResult res =
            player.search_with_stats(state, handle->walls);

        LastSearchStats stats;
        stats.valid = true;
        stats.chosen_action = res.action;
        stats.simulations = simulations;
        stats.rollout_steps = rollout_steps;
        stats.exploration_c = exploration_c;
        stats.simulations_completed = res.simulations_completed;
        for (const narcade::MctsRootChild& ch : res.root_children) {
            if (ch.action >= 0 && ch.action < 3) {
                const std::size_t idx = static_cast<std::size_t>(ch.action);
                stats.present[idx] = true;
                stats.visits[idx] = ch.visits;
                stats.values[idx] = ch.value;
            }
        }
        handle->last_mcts = stats;
        handle->clear_error();
        return res.action;
    } catch (const std::exception& ex) {
        handle->set_error(ex.what());
        return -1;
    }
}

NARCADE_WASM_API int narcade_arena_dqn_load(
    NarcadeArenaHandle* handle,
    const float* w0, const float* b0,
    const float* w1, const float* b1,
    const float* w2, const float* b2) {
    if (!handle) {
        return -1;
    }
    if (!w0 || !b0 || !w1 || !b1 || !w2 || !b2) {
        handle->set_error("null DQN weight buffer");
        return -1;
    }
    try {
        narcade::DqnWeights weights;
        weights.input_dim = narcade::kDqnInputDim;
        copy_layer_weights(weights.layers[0], w0, b0,
                           narcade::kDqnHidden1, narcade::kDqnInputDim);
        copy_layer_weights(weights.layers[1], w1, b1,
                           narcade::kDqnHidden2, narcade::kDqnHidden1);
        copy_layer_weights(weights.layers[2], w2, b2,
                           narcade::kDqnActions, narcade::kDqnHidden2);
        handle->dqn = std::make_unique<narcade::DqnNet>(std::move(weights));
        handle->last_dqn.loaded = true;
        handle->last_dqn.valid = false;
        handle->clear_error();
        return 0;
    } catch (const std::exception& ex) {
        handle->set_error(ex.what());
        return -1;
    }
}

NARCADE_WASM_API int narcade_arena_dqn_act(NarcadeArenaHandle* handle) {
    if (!handle) {
        return -1;
    }
    if (!handle->dqn) {
        handle->set_error("DQN weights are not loaded");
        return -1;
    }
    if (handle->env.width() != 12 || handle->env.height() != 12) {
        handle->set_error("DQN inference requires a 12x12 board");
        return -1;
    }
    try {
        const auto input = narcade::encode_dqn(handle->env);
        const narcade::DqnActivations out = handle->dqn->forward(input);
        int best = 0;
        for (int a = 1; a < narcade::kDqnActions; ++a) {
            if (out.logits[static_cast<std::size_t>(a)] >
                out.logits[static_cast<std::size_t>(best)]) {
                best = a;
            }
        }
        handle->last_dqn.valid = true;
        handle->last_dqn.chosen_action = best;
        handle->last_dqn.logits = out.logits;
        handle->clear_error();
        return best;
    } catch (const std::exception& ex) {
        handle->set_error(ex.what());
        return -1;
    }
}

NARCADE_WASM_API const char* narcade_arena_snapshot_json(
    NarcadeArenaHandle* handle) {
    if (!handle) {
        return "{}";
    }
    std::ostringstream oss;
    oss << "{";
    oss << "\"width\":" << handle->env.width()
        << ",\"height\":" << handle->env.height()
        << ",\"heading\":" << handle->env.heading()
        << ",\"score\":" << handle->env.score()
        << ",\"steps\":" << handle->env.steps()
        << ",\"maxSteps\":" << handle->env.max_steps()
        << ",\"done\":" << (handle->env.done() ? "true" : "false")
        << ",\"reward\":";
    write_finite_double(oss, handle->last_reward);
    oss << ",\"reason\":\"" << json_escape(handle->last_reason) << "\"";

    oss << ",\"food\":";
    if (handle->env.food().has_value()) {
        oss << "[" << handle->env.food()->r << "," << handle->env.food()->c << "]";
    } else {
        oss << "null";
    }

    oss << ",\"body\":[";
    bool first = true;
    for (const narcade::Cell& cell : handle->env.body()) {
        if (!first) oss << ",";
        first = false;
        oss << "[" << cell.r << "," << cell.c << "]";
    }
    oss << "]";

    oss << ",\"walls\":[";
    for (std::size_t i = 0; i < handle->wall_list.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "[" << handle->wall_list[i].r << ","
            << handle->wall_list[i].c << "]";
    }
    oss << "]";

    oss << ",\"mcts\":";
    if (handle->last_mcts.valid) {
        oss << "{\"action\":" << handle->last_mcts.chosen_action
            << ",\"simulations\":" << handle->last_mcts.simulations
            << ",\"completed\":" << handle->last_mcts.simulations_completed
            << ",\"rolloutSteps\":" << handle->last_mcts.rollout_steps
            << ",\"c\":";
        write_finite_double(oss, handle->last_mcts.exploration_c);
        oss << ",\"children\":[";
        for (int a = 0; a < 3; ++a) {
            if (a > 0) oss << ",";
            const std::size_t idx = static_cast<std::size_t>(a);
            const long long v = handle->last_mcts.visits[idx];
            const double val = handle->last_mcts.values[idx];
            const double mean = v > 0 ? (val / static_cast<double>(v)) : 0.0;
            oss << "{\"action\":" << a
                << ",\"present\":" << (handle->last_mcts.present[idx] ? "true" : "false")
                << ",\"visits\":" << v
                << ",\"value\":";
            write_finite_double(oss, val);
            oss << ",\"meanValue\":";
            write_finite_double(oss, mean);
            oss << "}";
        }
        oss << "]}";
    } else {
        oss << "null";
    }

    oss << ",\"dqn\":{\"loaded\":" << (handle->last_dqn.loaded ? "true" : "false")
        << ",\"valid\":" << (handle->last_dqn.valid ? "true" : "false")
        << ",\"action\":" << handle->last_dqn.chosen_action
        << ",\"logits\":[";
    for (int a = 0; a < narcade::kDqnActions; ++a) {
        if (a > 0) oss << ",";
        write_finite_double(oss, handle->last_dqn.logits[static_cast<std::size_t>(a)]);
    }
    oss << "]}}";

    handle->snapshot_cache = oss.str();
    return handle->snapshot_cache.c_str();
}

NARCADE_WASM_API const char* narcade_arena_last_error(
    const NarcadeArenaHandle* handle) {
    if (!handle) {
        return "null handle";
    }
    return handle->last_error.c_str();
}

}  // extern "C"
