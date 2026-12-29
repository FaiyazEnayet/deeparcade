// Lightweight C ABI bridge exposing SnakeEnv, MCTSPlayer, and DqnNet
// for Emscripten WebAssembly builds and native host verification tests.
#ifndef NARCADE_ARENA_WASM_HPP
#define NARCADE_ARENA_WASM_HPP

#include <cstdint>

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#define NARCADE_WASM_API EMSCRIPTEN_KEEPALIVE
#else
#define NARCADE_WASM_API
#endif

extern "C" {

// Opaque handle holding an arena instance (env, walls, MCTS, optional DQN).
struct NarcadeArenaHandle;

// Allocate a new arena with board dimensions (width x height) and RNG seed.
NARCADE_WASM_API NarcadeArenaHandle* narcade_arena_create(
    int width, int height, std::int32_t seed);

// Free an arena handle allocated by narcade_arena_create.
NARCADE_WASM_API void narcade_arena_destroy(NarcadeArenaHandle* handle);

// Reset the board with a new seed. Returns 0 on success, -1 on error.
NARCADE_WASM_API int narcade_arena_reset(
    NarcadeArenaHandle* handle, int width, int height, std::int32_t seed);

// Advance SnakeEnv by one relative action (0=straight, 1=left, 2=right).
// Returns 0 on success, -1 on error (inspect narcade_arena_last_error).
NARCADE_WASM_API int narcade_arena_step(
    NarcadeArenaHandle* handle, int action);

// Replace active maze walls using flat [r0, c0, r1, c1, ...] pairs.
// Pass count == 0 to clear all walls. Returns 0 on success, -1 on error.
NARCADE_WASM_API int narcade_arena_set_walls(
    NarcadeArenaHandle* handle, const std::int32_t* coords, int pair_count);

// Run MCTS on the current state and store per-action visit stats.
// Returns chosen relative action (0..2), or -1 on error.
NARCADE_WASM_API int narcade_arena_mcts_search(
    NarcadeArenaHandle* handle, int simulations, int rollout_steps,
    double exploration_c, std::int32_t seed);

// Load DQN weights from flat row-major float32 buffers matching
// Linear(436, 128) -> ReLU -> Linear(128, 64) -> ReLU -> Linear(64, 3).
// Returns 0 on success, -1 on error.
NARCADE_WASM_API int narcade_arena_dqn_load(
    NarcadeArenaHandle* handle,
    const float* w0, const float* b0,
    const float* w1, const float* b1,
    const float* w2, const float* b2);

// Run DQN inference on the current 12x12 board state.
// Requires DQN weights loaded via narcade_arena_dqn_load.
// Returns chosen relative action (0..2), or -1 on error.
NARCADE_WASM_API int narcade_arena_dqn_act(NarcadeArenaHandle* handle);

// Returns a null-terminated JSON string describing board state, snake body,
// food, heading, score, steps, done, last reason, MCTS root visit stats, and
// DQN logits (when loaded). Pointer remains valid until the next call.
NARCADE_WASM_API const char* narcade_arena_snapshot_json(
    NarcadeArenaHandle* handle);

// Returns the last error message recorded on this handle, or "".
NARCADE_WASM_API const char* narcade_arena_last_error(
    const NarcadeArenaHandle* handle);

}  // extern "C"

#endif  // NARCADE_ARENA_WASM_HPP
