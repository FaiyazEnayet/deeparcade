#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${ROOT_DIR}/web/wasm"
MODE="${1:-wasm}"

SOURCES=(
  "${ROOT_DIR}/native/src/rng.cpp"
  "${ROOT_DIR}/native/src/snake.cpp"
  "${ROOT_DIR}/native/src/mcts.cpp"
  "${ROOT_DIR}/native/src/dqn_infer.cpp"
  "${ROOT_DIR}/native/wasm/arena_wasm.cpp"
)

if [[ "${MODE}" == "--native-test" ]]; then
  TMP_BIN="$(mktemp /tmp/narcade_wasm_bridge_test.XXXXXX)"
  trap 'rm -f "${TMP_BIN}"' EXIT
  g++ -std=c++20 -O2 -Wall -Wextra -ffp-contract=off \
    -I"${ROOT_DIR}/native/include" \
    -I"${ROOT_DIR}/native/wasm" \
    "${SOURCES[@]}" \
    "${ROOT_DIR}/native/wasm/wasm_bridge_test.cpp" \
    -pthread -o "${TMP_BIN}"
  "${TMP_BIN}"
  exit 0
fi

if ! command -v em++ >/dev/null 2>&1; then
  echo "error: em++ not found in PATH." >&2
  echo "Install Emscripten (emsdk) or run: $0 --native-test" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

EXPORTED_FUNCS='["_malloc","_free","_narcade_arena_create","_narcade_arena_destroy","_narcade_arena_reset","_narcade_arena_step","_narcade_arena_set_walls","_narcade_arena_mcts_search","_narcade_arena_dqn_load","_narcade_arena_dqn_act","_narcade_arena_snapshot_json","_narcade_arena_last_error"]'

em++ -std=c++20 -O3 -ffp-contract=off \
  -Wall -Wextra \
  -I"${ROOT_DIR}/native/include" \
  -I"${ROOT_DIR}/native/wasm" \
  "${SOURCES[@]}" \
  -sMODULARIZE=1 \
  -sEXPORT_ES6=1 \
  -sEXPORT_NAME=createDeepArcadeWasm \
  -sENVIRONMENT=web,worker \
  -sALLOW_MEMORY_GROWTH=1 \
  -sNO_EXIT_RUNTIME=1 \
  -sEXPORTED_FUNCTIONS="${EXPORTED_FUNCS}" \
  -sEXPORTED_RUNTIME_METHODS='["UTF8ToString","HEAPF32","HEAP32"]' \
  -o "${OUT_DIR}/narcade_arena.js"

ls -lh "${OUT_DIR}/narcade_arena.js" "${OUT_DIR}/narcade_arena.wasm"
