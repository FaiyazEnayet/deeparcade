# DeepArcade WASM Arena

This directory contains the C ABI bridge that compiles the native C++20 Snake, MCTS, and DQN inference engine (`rng.cpp`, `snake.cpp`, `mcts.cpp`, `dqn_infer.cpp`) to WebAssembly via Emscripten for browser playback in `web/wasm/`.

## Build with Emscripten

Install and activate `emsdk`, then run:

```bash
bash native/wasm/build.sh
```

This generates:

- `web/wasm/narcade_arena.js` (ES6 module loader)
- `web/wasm/narcade_arena.wasm` (compact single-threaded WASM binary)

Single-threaded Emscripten builds automatically route `MCTSPlayer` through the deterministic single-tree path, so no COOP/COEP headers or `SharedArrayBuffer` flags are required to serve the page.

## Native Host Verification (no Emscripten required)

Verify the exact same C ABI bridge compiles cleanly and passes unit tests with `g++`:

```bash
bash native/wasm/build.sh --native-test
```

## Serve Locally

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000/web/wasm/`. You can also load `runs/dqn_weights.json` from the UI file picker to compare DQN logits against live MCTS visit counts.

## Exported C ABI

- `narcade_arena_create(width, height, seed)`
- `narcade_arena_destroy(handle)`
- `narcade_arena_reset(handle, width, height, seed)`
- `narcade_arena_step(handle, action)`
- `narcade_arena_set_walls(handle, coords, pair_count)`
- `narcade_arena_mcts_search(handle, simulations, rollout_steps, exploration_c, seed)`
- `narcade_arena_dqn_load(handle, w0, b0, w1, b1, w2, b2)`
- `narcade_arena_dqn_act(handle)`
- `narcade_arena_snapshot_json(handle)`
- `narcade_arena_last_error(handle)`
