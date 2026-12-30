cmake_minimum_required(VERSION 3.16)
project(narcade_native CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The differential tests compare floating-point results against the frozen
# golden corpora bit for bit. FMA contraction changes the rounding of the
# Q-update arithmetic by 1 ULP depending on the compiler and CPU, which broke
# policies_fixture / policies_fuzz when CI moved to a newer runner image.
# Keep contraction off so results are identical on every toolchain.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-ffp-contract=off)
endif()

add_library(narcade_rng src/rng.cpp)
target_include_directories(narcade_rng PUBLIC include)
target_compile_options(narcade_rng PRIVATE -Wall -Wextra)

add_executable(rng_trace_test tests/rng_trace_test.cpp)
target_link_libraries(rng_trace_test PRIVATE narcade_rng)
target_compile_options(rng_trace_test PRIVATE -Wall -Wextra)

add_library(narcade_snake src/snake.cpp)
target_include_directories(narcade_snake PUBLIC include)
target_link_libraries(narcade_snake PUBLIC narcade_rng)
target_compile_options(narcade_snake PRIVATE -Wall -Wextra)

add_executable(snake_diff_runner tests/snake_diff_runner.cpp)
target_link_libraries(snake_diff_runner PRIVATE narcade_snake)
target_compile_options(snake_diff_runner PRIVATE -Wall -Wextra)

add_library(narcade_qlearn src/qlearn.cpp)
target_include_directories(narcade_qlearn PUBLIC include)
target_link_libraries(narcade_qlearn PUBLIC narcade_rng)
target_compile_options(narcade_qlearn PRIVATE -Wall -Wextra)

add_library(narcade_policies src/policies.cpp)
target_include_directories(narcade_policies PUBLIC include)
target_link_libraries(narcade_policies PUBLIC narcade_snake)
target_compile_options(narcade_policies PRIVATE -Wall -Wextra)

add_executable(policies_diff_runner tests/policies_diff_runner.cpp)
target_link_libraries(policies_diff_runner PRIVATE narcade_qlearn
                      narcade_policies narcade_snake)
target_compile_options(policies_diff_runner PRIVATE -Wall -Wextra)

add_library(narcade_mcts src/mcts.cpp)
target_include_directories(narcade_mcts PUBLIC include)
target_link_libraries(narcade_mcts PUBLIC narcade_rng)
target_compile_options(narcade_mcts PRIVATE -Wall -Wextra)
# Batch-parallel search (workers > 1, opt-in) runs independent trees
# on std::thread workers; the thread library is part of the mcts
# library's public link interface so every consumer links it.
find_package(Threads REQUIRED)
target_link_libraries(narcade_mcts PUBLIC Threads::Threads)

add_executable(mcts_diff_runner tests/mcts_diff_runner.cpp)
target_link_libraries(mcts_diff_runner PRIVATE narcade_mcts narcade_snake)
target_compile_options(mcts_diff_runner PRIVATE -Wall -Wextra)

enable_testing()
add_test(NAME rng_trace_test
         COMMAND rng_trace_test ${CMAKE_CURRENT_SOURCE_DIR}/golden/rng_traces.txt)

# Frozen differential corpora (CPP-07): the runners replay the golden
# session files in batch mode and compare every output field in-process;
# no Python driver runs at test time. policies_fixture / policies_fuzz
# and mcts_oracle / mcts_fuzz share one corpus file each (the fixture /
# oracle session is the file's first section).
add_test(NAME snake_replay
         COMMAND snake_diff_runner
                 ${CMAKE_CURRENT_SOURCE_DIR}/golden/snake_corpus.txt)
add_test(NAME policies_fixture
         COMMAND policies_diff_runner
                 ${CMAKE_CURRENT_SOURCE_DIR}/golden/policies_corpus.txt)
add_test(NAME policies_fuzz
         COMMAND policies_diff_runner
                 ${CMAKE_CURRENT_SOURCE_DIR}/golden/policies_corpus.txt)
add_test(NAME mcts_oracle
         COMMAND mcts_diff_runner
                 ${CMAKE_CURRENT_SOURCE_DIR}/golden/mcts_cases.txt)
add_test(NAME mcts_fuzz
         COMMAND mcts_diff_runner
                 ${CMAKE_CURRENT_SOURCE_DIR}/golden/mcts_cases.txt)
# Maze-mode (wall) MCTS corpus (golden-v3): same runner, WALLS
# protocol overlay; thresholds sit just under the frozen counts
# (404 searches / 977 root children) so a truncated corpus fails.
add_test(NAME mcts_wall
         COMMAND mcts_diff_runner
                 ${CMAKE_CURRENT_SOURCE_DIR}/golden/mcts_wall_cases.txt
                 400 900)

# Step-limit parity: native search must stop valuing food past the
# episode limit exactly as Python does, credit an eat on the timeout
# step, and refuse a finished episode. Known answers are Python's.
add_executable(mcts_timeout_test tests/mcts_timeout_test.cpp)
target_link_libraries(mcts_timeout_test PRIVATE narcade_mcts)
target_compile_options(mcts_timeout_test PRIVATE -Wall -Wextra)
add_test(NAME mcts_timeout COMMAND mcts_timeout_test)

# Batch-parallel MCTS: deterministic seed spawning and merge, budget
# split and capping, construction refusals, and malformed-state
# refusal on both paths. No timing assertions; speedup is measured
# with narcade_bench (mcts --workers), never gated in CTest.
add_executable(mcts_parallel_unit_test tests/mcts_parallel_unit_test.cpp)
target_link_libraries(mcts_parallel_unit_test PRIVATE narcade_mcts)
target_compile_options(mcts_parallel_unit_test PRIVATE -Wall -Wextra)
add_test(NAME mcts_parallel_unit COMMAND mcts_parallel_unit_test)

find_program(NARCADE_PYTHON3 NAMES python3)
if(NARCADE_PYTHON3)
  # Live-reference guard: regenerating the goldens from the current
  # Python sources must reproduce every committed golden data file
  # byte-for-byte (meta.json is excluded; it records the HEAD sha at
  # generation time).
  add_test(NAME regen_check
           COMMAND ${CMAKE_COMMAND}
                   -DREGEN_PYTHON=${NARCADE_PYTHON3}
                   -DGENERATOR=${CMAKE_CURRENT_SOURCE_DIR}/../tools/native_reference.py
                   -DGOLDEN_DIR=${CMAKE_CURRENT_SOURCE_DIR}/golden
                   -DSCRATCH=${CMAKE_CURRENT_BINARY_DIR}/regen_scratch
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/regen_check.cmake)
endif()

# meta_check: integrity of the golden metadata regen_check excludes.
# Verifies the fixture version, the recorded counts (exactly the
# expected key set, every value positive), and each golden file's
# SHA-256 against native/golden/meta.json. Pure CMake; no Python
# needed, so it is registered unconditionally.
add_test(NAME meta_check
         COMMAND ${CMAKE_COMMAND}
                 -DGOLDEN_DIR=${CMAKE_CURRENT_SOURCE_DIR}/golden
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/meta_check.cmake)

# corpus_stats_check: independent recount of the golden corpora.
# meta_check validates the recorded counts structurally; this check
# re-derives every count from the corpus files themselves (same record
# definitions the C++ runners parse) and compares against meta.json,
# so a wrong-but-positive count fails. Native tool; no Python needed,
# so it is registered unconditionally.
add_executable(corpus_stats_check tests/corpus_stats_check.cpp)
target_compile_options(corpus_stats_check PRIVATE -Wall -Wextra)

add_test(NAME corpus_stats_check
         COMMAND corpus_stats_check ${CMAKE_CURRENT_SOURCE_DIR}/golden)

# ---- CPP-04: pybind11 bindings (optional) ----
# Builds the `narcade_native` Python extension from bindings/bindings.cpp.
# Entirely optional: if pybind11 is not installed the native libraries and
# runners still configure and build exactly as before. Locate pybind11 via
# the interpreter, per the documented `python3 -m pybind11 --cmakedir`.
find_program(NARCADE_BINDINGS_PYTHON3 NAMES python3)
if(NARCADE_BINDINGS_PYTHON3)
  execute_process(
    COMMAND ${NARCADE_BINDINGS_PYTHON3} -m pybind11 --cmakedir
    OUTPUT_VARIABLE NARCADE_PYBIND11_CMAKEDIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
endif()
if(NARCADE_PYBIND11_CMAKEDIR)
  list(APPEND CMAKE_PREFIX_PATH "${NARCADE_PYBIND11_CMAKEDIR}")
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 CONFIG QUIET)
endif()
if(pybind11_FOUND)
  # The core libraries above are static; a Python extension is a shared
  # object, so their objects must be position-independent. Setting the
  # property here keeps the append self-contained (the runners that also
  # link these libraries are unaffected semantically).
  set_target_properties(narcade_rng narcade_snake narcade_qlearn
                        narcade_policies narcade_mcts
                        PROPERTIES POSITION_INDEPENDENT_CODE ON)
  pybind11_add_module(narcade_native bindings/bindings.cpp)
  target_link_libraries(narcade_native PRIVATE narcade_mcts narcade_policies
                        narcade_qlearn narcade_snake narcade_rng)
  target_compile_options(narcade_native PRIVATE -Wall -Wextra)
else()
  message(STATUS "pybind11 not found: skipping the narcade_native extension")
endif()

# --- CPP-06c: native benchmark suite -------------------------------------
# Fixed deterministic workloads (env steps/s, RNG draws/s, MCTS
# searches/s at 80 sims, full evaluate-protocol episodes/s). Numbers
# are for the record only; no claim is published from them.
add_executable(narcade_bench apps/bench_main.cpp)
target_link_libraries(narcade_bench PRIVATE narcade_mcts narcade_policies
                      narcade_snake)
target_compile_options(narcade_bench PRIVATE -Wall -Wextra)

add_test(NAME bench_smoke
         COMMAND narcade_bench all --steps 2000 --draws 10000 --searches 3
                 --episodes 3
                 --qtable ${CMAKE_CURRENT_SOURCE_DIR}/../runs/qtable.json)

# --- CPP-06d: native DQN inference ----------------------------------------
# Float32 inference over the exported runs/dqn_weights.json (inference
# only; training stays in PyTorch). Gated on tools/native_dqn_check.py
# against the PyTorch reference.
add_library(narcade_dqn src/dqn_infer.cpp)
target_include_directories(narcade_dqn PUBLIC include)
target_link_libraries(narcade_dqn PUBLIC narcade_snake)
target_compile_options(narcade_dqn PRIVATE -Wall -Wextra)

add_executable(dqn_diff_runner tests/dqn_diff_runner.cpp)
target_link_libraries(dqn_diff_runner PRIVATE narcade_dqn)
target_compile_options(dqn_diff_runner PRIVATE -Wall -Wextra)

# The check driver needs torch for the reference; register it only
# when a Python interpreter with torch is available (it is run
# manually regardless as the packet gate).
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import torch"
    RESULT_VARIABLE NARCADE_DQN_TORCH_RC
    OUTPUT_QUIET ERROR_QUIET)
  if(NARCADE_DQN_TORCH_RC EQUAL 0)
    add_test(NAME dqn_check
             COMMAND "${Python3_EXECUTABLE}"
                     ${CMAKE_CURRENT_SOURCE_DIR}/../tools/native_dqn_check.py
                     --runner $<TARGET_FILE:dqn_diff_runner> --states 3000)
  else()
    message(STATUS
      "dqn_check skipped: Python3 interpreter has no torch available")
  endif()
else()
  message(STATUS "dqn_check skipped: Python3 not found")
endif()

# --- CPP-05: native evaluation engine (appended; self-contained) ---
add_library(narcade_evaluate src/evaluate.cpp)
target_include_directories(narcade_evaluate PUBLIC include)
target_link_libraries(narcade_evaluate PUBLIC narcade_snake narcade_policies
                      narcade_mcts)
target_compile_options(narcade_evaluate PRIVATE -Wall -Wextra)

add_executable(narcade_evaluate_app apps/evaluate_main.cpp)
set_target_properties(narcade_evaluate_app PROPERTIES
                      OUTPUT_NAME narcade_evaluate)
target_link_libraries(narcade_evaluate_app PRIVATE narcade_evaluate)
target_compile_options(narcade_evaluate_app PRIVATE -Wall -Wextra)

if(NARCADE_PYTHON3)
  add_test(NAME eval_fuzz
           COMMAND ${NARCADE_PYTHON3}
                   ${CMAKE_CURRENT_SOURCE_DIR}/../tools/native_eval_fuzz.py
                   --runner $<TARGET_FILE:narcade_evaluate_app>)
endif()

# --- FIX-J: frozen evaluator regression for hosted CI ------------------
# eval_fuzz above is a live differential check against the Python
# reference over 200 paired episodes; its Python pass takes tens of
# minutes, so hosted CI excludes it (ctest -E eval_fuzz, see the Native
# workflow) and it remains the local gate for native evaluation
# changes. eval_regression freezes the Python reference results for a
# 12-episode subset (seeds 5000-5002, all four players) in
# golden/eval_regression.json and replays them through the native
# evaluator, so hosted CI still guards evaluation parity on every run.
# The frozen file is deliberately outside meta.json's corpus
# accounting (meta_check / corpus_stats_check cover the eight corpus
# files) and outside regen_check (its regeneration needs the
# evaluation protocol's Python pass); it is regenerated manually with
# tools/native_reference.py --eval-regression. Native tool; no Python
# needed, so it is registered unconditionally.
add_executable(eval_regression_check tests/eval_regression_check.cpp)
target_link_libraries(eval_regression_check PRIVATE narcade_evaluate)
target_compile_options(eval_regression_check PRIVATE -Wall -Wextra)

add_test(NAME eval_regression
         COMMAND eval_regression_check
                 ${CMAKE_CURRENT_SOURCE_DIR}/golden/eval_regression.json
                 ${CMAKE_CURRENT_SOURCE_DIR}/../runs/qtable.json)

# --- CPP-06a: native Q-learning trainer (scripts/train.py port). ---
add_library(narcade_trainer src/trainer.cpp)
target_include_directories(narcade_trainer PUBLIC include)
target_link_libraries(narcade_trainer PUBLIC narcade_qlearn narcade_policies
                      narcade_snake)
target_compile_options(narcade_trainer PRIVATE -Wall -Wextra)

add_executable(train_main apps/train_main.cpp)
target_link_libraries(train_main PRIVATE narcade_trainer)
target_compile_options(train_main PRIVATE -Wall -Wextra)

if(NARCADE_PYTHON3)
  add_test(NAME trainer_check
           COMMAND ${NARCADE_PYTHON3}
                   ${CMAKE_CURRENT_SOURCE_DIR}/../tools/native_trainer_check.py
                   --trainer $<TARGET_FILE:train_main> --small-only)
endif()

# --- CPP-06b: native move-level trace instrumentation (analyze.py). ---
add_library(narcade_trace src/trace.cpp)
target_include_directories(narcade_trace PUBLIC include)
target_link_libraries(narcade_trace PUBLIC narcade_snake)
target_compile_options(narcade_trace PRIVATE -Wall -Wextra)

add_executable(analyze_main apps/analyze_main.cpp)
target_link_libraries(analyze_main PRIVATE narcade_trace narcade_policies
                      narcade_mcts)
target_compile_options(analyze_main PRIVATE -Wall -Wextra)

if(NARCADE_PYTHON3)
  add_test(NAME analyze_check
           COMMAND ${NARCADE_PYTHON3}
                   ${CMAKE_CURRENT_SOURCE_DIR}/../tools/native_analyze_check.py
                   --analyzer $<TARGET_FILE:analyze_main> --fast)
endif()

# --- Native tournament and Elo runner --------------------------------
# Repeated round-robin rounds of paired episodes between all five
# players (pro included, through narcade_dqn) with Elo carried
# across rounds. The shared match/Elo rules reuse narcade_evaluate;
# the tournament structure is new. See tournament.hpp for the scope
# declaration and the parity account.
add_library(narcade_tournament src/tournament.cpp)
target_include_directories(narcade_tournament PUBLIC include)
target_link_libraries(narcade_tournament PUBLIC narcade_evaluate narcade_dqn)
target_compile_options(narcade_tournament PRIVATE -Wall -Wextra)

add_executable(tournament_app apps/tournament_main.cpp)
set_target_properties(tournament_app PROPERTIES
                      OUTPUT_NAME narcade_tournament)
target_link_libraries(tournament_app PRIVATE narcade_tournament)
target_compile_options(tournament_app PRIVATE -Wall -Wextra)

add_executable(tournament_unit_test tests/tournament_unit_test.cpp)
target_link_libraries(tournament_unit_test PRIVATE narcade_tournament)
target_compile_options(tournament_unit_test PRIVATE -Wall -Wextra)

add_test(NAME tournament_unit COMMAND tournament_unit_test)

# Frozen regression + Python spot parity (see the check's header):
# the frozen standings file stands outside meta.json's corpus
# accounting, like eval_regression.json. Native tool; no Python
# needed, so it is registered unconditionally.
add_executable(tournament_regression_check
               tests/tournament_regression_check.cpp)
target_link_libraries(tournament_regression_check PRIVATE narcade_tournament)
target_compile_options(tournament_regression_check PRIVATE -Wall -Wextra)

add_test(NAME tournament_regression
         COMMAND tournament_regression_check
                 ${CMAKE_CURRENT_SOURCE_DIR}/golden/tournament_standings.json
                 ${CMAKE_CURRENT_SOURCE_DIR}/../runs/qtable.json
                 ${CMAKE_CURRENT_SOURCE_DIR}/../runs/dqn_weights.json
                 ${CMAKE_CURRENT_SOURCE_DIR}/../runs/eval.json)

# --- Native CNN inference (DA8 follow-up) -----------------------------
# Inference for the DA8 convolutional DQN over its committed JSON
# exports (inference only; training stays in PyTorch). The strict
# loader mirrors narcade.models.load_cnn_checkpoint, including the
# weights SHA-256 over the canonical layers payload. Parity is gated
# on tools/native_cnn_check.py against the PyTorch policy, and the
# frozen fixture golden/cnn_parity.json guards parity in hosted CI
# without a live reference; the fixture stands outside meta.json's
# corpus accounting, like eval_regression.json.
add_library(narcade_cnn src/cnn_infer.cpp)
target_include_directories(narcade_cnn PUBLIC include)
target_link_libraries(narcade_cnn PUBLIC narcade_snake)
target_compile_options(narcade_cnn PRIVATE -Wall -Wextra)

add_executable(cnn_diff_runner tests/cnn_diff_runner.cpp)
target_link_libraries(cnn_diff_runner PRIVATE narcade_cnn)
target_compile_options(cnn_diff_runner PRIVATE -Wall -Wextra)

add_executable(cnn_infer_unit_test tests/cnn_infer_unit_test.cpp)
target_link_libraries(cnn_infer_unit_test PRIVATE narcade_cnn)
target_compile_options(cnn_infer_unit_test PRIVATE -Wall -Wextra)

add_test(NAME cnn_infer_unit
         COMMAND cnn_infer_unit_test
                 ${CMAKE_CURRENT_SOURCE_DIR}/../runs)

if(NARCADE_PYTHON3)
  add_test(NAME cnn_parity_frozen
           COMMAND ${NARCADE_PYTHON3}
                   ${CMAKE_CURRENT_SOURCE_DIR}/../tools/native_cnn_check.py
                   --frozen
                   ${CMAKE_CURRENT_SOURCE_DIR}/golden/cnn_parity.json
                   --runner $<TARGET_FILE:cnn_diff_runner>)
endif()

# The live check needs torch for the reference; it reuses the
# interpreter detection from the CPP-06d DQN check above and is
# registered only when that interpreter has torch (it is run manually
# regardless as the packet gate).
if(Python3_FOUND AND NARCADE_DQN_TORCH_RC EQUAL 0)
  add_test(NAME cnn_check
           COMMAND "${Python3_EXECUTABLE}"
                   ${CMAKE_CURRENT_SOURCE_DIR}/../tools/native_cnn_check.py
                   --runner $<TARGET_FILE:cnn_diff_runner> --states 1500)
endif()

# --- Native exact value oracle ---------------------------------------
# C++20 port of the oracle half of src/narcade/value_search.py:
# SearchState validation, fixture states, exact discounted-return
# recursion over the food-respawn chance node, clip_value and
# discounted returns. The study contract, manifests and value-guided
# players are ported below as narcade_value_search. Parity is gated
# on frozen Python-reference
# values in the unit test; no Python needed at test time.
add_library(narcade_value_oracle src/value_oracle.cpp)
target_include_directories(narcade_value_oracle PUBLIC include)
target_link_libraries(narcade_value_oracle PUBLIC narcade_snake)
target_compile_options(narcade_value_oracle PRIVATE -Wall -Wextra)

add_executable(value_oracle_unit_test tests/value_oracle_unit_test.cpp)
target_link_libraries(value_oracle_unit_test PRIVATE narcade_value_oracle)
target_compile_options(value_oracle_unit_test PRIVATE -Wall -Wextra)

add_test(NAME value_oracle_unit COMMAND value_oracle_unit_test)

# --- Native cause-specific failure labels ----------------------------
# C++20 port of src/narcade/risk_labels.py minus record_episode:
# escape volume, trace validation, cause labeling, summaries, risk
# features and the auxiliary terminal-risk head. Diagnostic only;
# no policy reads it. Parity is gated on frozen Python-reference
# values in the unit test; no Python needed at test time.
add_library(narcade_risk_labels src/risk_labels.cpp)
target_include_directories(narcade_risk_labels PUBLIC include)
target_link_libraries(narcade_risk_labels PUBLIC narcade_snake)
target_compile_options(narcade_risk_labels PRIVATE -Wall -Wextra)

add_executable(risk_labels_unit_test tests/risk_labels_unit_test.cpp)
target_link_libraries(risk_labels_unit_test PRIVATE narcade_risk_labels)
target_compile_options(risk_labels_unit_test PRIVATE -Wall -Wextra)

add_test(NAME risk_labels_unit COMMAND risk_labels_unit_test)

# --- Native geometric transforms -------------------------------------
# C++20 port of src/narcade/transforms.py: dihedral state/action
# transforms, absolute and egocentric encodings, the global summary,
# symmetry augmentation expansion and the group-leakage guard.
# Study and augmentation tooling only; nothing activates by default
# and the Python module stays the reference. Parity is gated on
# frozen Python-reference values in the unit test; no Python needed
# at test time. When the pybind11 extension is built, the same
# library is linked into it so Python callers can opt in.
add_library(narcade_transforms src/transforms.cpp)
target_include_directories(narcade_transforms PUBLIC include)
target_link_libraries(narcade_transforms PUBLIC narcade_snake)
target_compile_options(narcade_transforms PRIVATE -Wall -Wextra)

add_executable(transforms_unit_test tests/transforms_unit_test.cpp)
target_link_libraries(transforms_unit_test PRIVATE narcade_transforms)
target_compile_options(transforms_unit_test PRIVATE -Wall -Wextra)

add_test(NAME transforms_unit COMMAND transforms_unit_test)

if(TARGET narcade_native)
  set_target_properties(narcade_transforms
                        PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(narcade_native PRIVATE narcade_transforms)
endif()

# --- Native prioritized replay and n-step returns --------------------
# C++20 port of src/narcade/replay.py: proportional prioritized
# replay over caller-owned transition ids (segment sum-tree,
# importance weights, validate-before-mutate priority updates) and
# n-step returns with the sliding accumulator. Sampling takes
# caller-supplied uniform draws, so runs reproduce from recorded
# draws. Python stays the reference; nothing activates by default.
# Parity is gated on frozen Python-reference values in the unit
# test, including a batch sampled from NumPy's exact draws.
add_library(narcade_replay src/replay.cpp)
target_include_directories(narcade_replay PUBLIC include)
target_compile_options(narcade_replay PRIVATE -Wall -Wextra)

add_executable(replay_unit_test tests/replay_unit_test.cpp)
target_link_libraries(replay_unit_test PRIVATE narcade_replay)
target_compile_options(replay_unit_test PRIVATE -Wall -Wextra)

add_test(NAME replay_unit COMMAND replay_unit_test)

if(TARGET narcade_native)
  set_target_properties(narcade_replay
                        PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(narcade_native PRIVATE narcade_replay)
endif()

# --- Native split registry and episode keys --------------------------
# C++20 port of src/narcade/experiment_seeds.py minus manifest file
# IO: SHA-256 key derivation with namespace and domain separation,
# episode keys, the split-use protocol gate, and the allocation
# overlap guard, so a native runner derives exactly the keys the
# Python registry derives. Parity is gated on frozen
# Python-reference keys across all namespaces and domains.
add_library(narcade_experiment_seeds src/experiment_seeds.cpp)
target_include_directories(narcade_experiment_seeds PUBLIC include)
target_compile_options(narcade_experiment_seeds PRIVATE -Wall -Wextra)

add_executable(experiment_seeds_unit_test
               tests/experiment_seeds_unit_test.cpp)
target_link_libraries(experiment_seeds_unit_test
                      PRIVATE narcade_experiment_seeds)
target_compile_options(experiment_seeds_unit_test
                       PRIVATE -Wall -Wextra)

add_test(NAME experiment_seeds_unit COMMAND experiment_seeds_unit_test)

if(TARGET narcade_native)
  set_target_properties(narcade_experiment_seeds
                        PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(narcade_native
                        PRIVATE narcade_experiment_seeds)
endif()

# --- Native planning versus inference tradeoff contract --------------
# C++20 port of the measurement contract in
# src/narcade/planning_tradeoff.py minus JSON document IO: row
# validation, summary recomputation from per-episode rows,
# nearest-rank percentiles, latency-budget selection judged p95
# first and score second, and paired differences. Parity is gated
# on frozen Python-reference values in the unit test.
add_library(narcade_planning_tradeoff src/planning_tradeoff.cpp)
target_include_directories(narcade_planning_tradeoff PUBLIC include)
target_compile_options(narcade_planning_tradeoff
                       PRIVATE -Wall -Wextra)

add_executable(planning_tradeoff_unit_test
               tests/planning_tradeoff_unit_test.cpp)
target_link_libraries(planning_tradeoff_unit_test
                      PRIVATE narcade_planning_tradeoff)
target_compile_options(planning_tradeoff_unit_test
                       PRIVATE -Wall -Wextra)

add_test(NAME planning_tradeoff_unit
         COMMAND planning_tradeoff_unit_test)

if(TARGET narcade_native)
  set_target_properties(narcade_planning_tradeoff
                        PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(narcade_native
                        PRIVATE narcade_planning_tradeoff)
endif()

# --- Native value-guided search remainder ------------------------------
# C++20 port of the remainder of src/narcade/value_search.py after
# the exact value oracle above: compute budgets and ledger, frozen
# manifest validation, the R-08 ablation contract, the baseline
# document, the value-only and hybrid arm players (the hybrid runs
# on the native MCTS leaf-evaluator hook, default off), and the
# ablation document with recomputed summaries and paired
# differences. Documents cross as typed structs, so JSON file IO
# and estimator training stay in Python; nothing activates by
# default. Parity is gated on frozen Python-reference values in
# the unit test; no Python needed at test time.
add_library(narcade_value_search src/value_search.cpp)
target_include_directories(narcade_value_search PUBLIC include)
target_link_libraries(narcade_value_search PUBLIC narcade_mcts
                      narcade_value_oracle)
target_compile_options(narcade_value_search PRIVATE -Wall -Wextra)

add_executable(value_search_unit_test tests/value_search_unit_test.cpp)
target_link_libraries(value_search_unit_test
                      PRIVATE narcade_value_search)
target_compile_options(value_search_unit_test PRIVATE -Wall -Wextra)

add_test(NAME value_search_unit COMMAND value_search_unit_test)

if(TARGET narcade_native)
  set_target_properties(narcade_value_search narcade_value_oracle
                        PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(narcade_native PRIVATE narcade_value_search)
endif()

# --- Native frozen value estimator inference -------------------------
# C++20 port of the inference half of src/narcade/value_estimator.py:
# the quantized age-encoder state encoding, the ValueNet forward
# pass, checkpoint validation over a typed document, and the
# FrozenValueEstimator callable. This is the R-08 hybrid arm's
# leaf-evaluation hot path, so the estimator plugs into the native
# value-guided players with no Python call per leaf. Training,
# trajectory generation and checkpoint JSON file IO (including the
# weights SHA-256 recomputation) stay in Python; nothing activates
# by default. Parity is gated on frozen Python-reference values in
# the unit test, and on the committed frozen checkpoint through
# the pybind11 binding in tests/test_native_backend.py.
add_library(narcade_value_estimator src/value_estimator.cpp)
target_include_directories(narcade_value_estimator PUBLIC include)
target_link_libraries(narcade_value_estimator PUBLIC narcade_mcts
                      narcade_value_oracle)
target_compile_options(narcade_value_estimator PRIVATE -Wall -Wextra)

add_executable(value_estimator_unit_test
               tests/value_estimator_unit_test.cpp)
target_link_libraries(value_estimator_unit_test
                      PRIVATE narcade_value_estimator
                      narcade_value_search)
target_compile_options(value_estimator_unit_test PRIVATE -Wall -Wextra)

add_test(NAME value_estimator_unit COMMAND value_estimator_unit_test)

if(TARGET narcade_native)
  set_target_properties(narcade_value_estimator
                        PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(narcade_native
                        PRIVATE narcade_value_estimator)
endif()

# --- Native diagnostics, JSON/CSV writers, and reachability analysis ---
add_library(narcade_diagnostics src/diagnostics.cpp)
target_include_directories(narcade_diagnostics PUBLIC include)
target_link_libraries(narcade_diagnostics PUBLIC narcade_snake)
target_compile_options(narcade_diagnostics PRIVATE -Wall -Wextra)

add_executable(diagnostics_unit_test tests/diagnostics_unit_test.cpp)
target_link_libraries(diagnostics_unit_test
                      PRIVATE narcade_diagnostics narcade_policies)
target_compile_options(diagnostics_unit_test PRIVATE -Wall -Wextra)
add_test(NAME diagnostics_unit COMMAND diagnostics_unit_test)

# --- Native statistical inference and rating diagnostics ---
add_library(narcade_statistics src/statistics.cpp)
target_include_directories(narcade_statistics PUBLIC include)
target_link_libraries(narcade_statistics PUBLIC narcade_rng)
target_compile_options(narcade_statistics PRIVATE -Wall -Wextra)

add_executable(statistics_unit_test tests/statistics_unit_test.cpp)
target_link_libraries(statistics_unit_test PRIVATE narcade_statistics)
target_compile_options(statistics_unit_test PRIVATE -Wall -Wextra)
add_test(NAME statistics_unit COMMAND statistics_unit_test)

# --- Native multi-format agent arena (round-robin, Swiss, elimination) ---
add_library(narcade_arena src/arena.cpp)
target_include_directories(narcade_arena PUBLIC include)
target_link_libraries(narcade_arena
                      PUBLIC narcade_tournament narcade_statistics
                             narcade_diagnostics)
target_compile_options(narcade_arena PRIVATE -Wall -Wextra)

add_executable(narcade_arena_app apps/arena_main.cpp)
set_target_properties(narcade_arena_app PROPERTIES OUTPUT_NAME narcade_arena)
target_link_libraries(narcade_arena_app PRIVATE narcade_arena)
target_compile_options(narcade_arena_app PRIVATE -Wall -Wextra)

add_executable(arena_unit_test tests/arena_unit_test.cpp)
target_link_libraries(arena_unit_test PRIVATE narcade_arena)
target_compile_options(arena_unit_test PRIVATE -Wall -Wextra)
add_test(NAME arena_unit COMMAND arena_unit_test)

# --- Native benchmark, scaling, and footprint profiler ---
add_library(narcade_profiler src/profiler.cpp)
target_include_directories(narcade_profiler PUBLIC include)
target_link_libraries(narcade_profiler
                      PUBLIC narcade_mcts narcade_policies narcade_replay
                             narcade_statistics narcade_diagnostics)
target_compile_options(narcade_profiler PRIVATE -Wall -Wextra)

add_executable(narcade_profiler_app apps/profile_main.cpp)
set_target_properties(narcade_profiler_app PROPERTIES OUTPUT_NAME narcade_profiler)
target_link_libraries(narcade_profiler_app PRIVATE narcade_profiler)
target_compile_options(narcade_profiler_app PRIVATE -Wall -Wextra)

add_executable(profiler_unit_test tests/profiler_unit_test.cpp)
target_link_libraries(profiler_unit_test PRIVATE narcade_profiler)
target_compile_options(profiler_unit_test PRIVATE -Wall -Wextra)
add_test(NAME profiler_unit COMMAND profiler_unit_test)

# --- Native pathfinding, Hamiltonian cycles, and safety planner ---
add_library(narcade_pathfinding src/pathfinding.cpp)
target_include_directories(narcade_pathfinding PUBLIC include)
target_link_libraries(narcade_pathfinding
                      PUBLIC narcade_diagnostics narcade_policies narcade_mcts)
target_compile_options(narcade_pathfinding PRIVATE -Wall -Wextra)

add_executable(pathfinding_unit_test tests/pathfinding_unit_test.cpp)
target_link_libraries(pathfinding_unit_test PRIVATE narcade_pathfinding)
target_compile_options(pathfinding_unit_test PRIVATE -Wall -Wextra)
add_test(NAME pathfinding_unit COMMAND pathfinding_unit_test)

# --- Native offline-RL trajectory dataset collector ---
add_library(narcade_dataset src/dataset.cpp)
target_include_directories(narcade_dataset PUBLIC include)
target_link_libraries(narcade_dataset
                      PUBLIC narcade_evaluate narcade_diagnostics narcade_rng)
target_compile_options(narcade_dataset PRIVATE -Wall -Wextra)

add_executable(dataset_unit_test tests/dataset_unit_test.cpp)
target_link_libraries(dataset_unit_test PRIVATE narcade_dataset)
target_compile_options(dataset_unit_test PRIVATE -Wall -Wextra)
add_test(NAME dataset_unit COMMAND dataset_unit_test)

# --- Native multi-algorithm tabular trainer ---
add_library(narcade_tabular_trainer src/tabular_trainer.cpp)
target_include_directories(narcade_tabular_trainer PUBLIC include)
target_link_libraries(narcade_tabular_trainer
                      PUBLIC narcade_policies narcade_diagnostics narcade_rng)
target_compile_options(narcade_tabular_trainer PRIVATE -Wall -Wextra)

add_executable(tabular_trainer_unit_test tests/tabular_trainer_unit_test.cpp)
target_link_libraries(tabular_trainer_unit_test PRIVATE narcade_tabular_trainer)
target_compile_options(tabular_trainer_unit_test PRIVATE -Wall -Wextra)
add_test(NAME tabular_trainer_unit COMMAND tabular_trainer_unit_test)

# --- Native MCTS hyperparameter sweep runner ---
add_library(narcade_experiment_runner src/experiment_runner.cpp)
target_include_directories(narcade_experiment_runner PUBLIC include)
target_link_libraries(narcade_experiment_runner
                      PUBLIC narcade_mcts narcade_policies narcade_statistics
                             narcade_diagnostics)
target_compile_options(narcade_experiment_runner PRIVATE -Wall -Wextra)

add_executable(narcade_sweep_app apps/sweep_main.cpp)
set_target_properties(narcade_sweep_app PROPERTIES OUTPUT_NAME narcade_sweep)
target_link_libraries(narcade_sweep_app
                      PRIVATE narcade_experiment_runner narcade_tabular_trainer)
target_compile_options(narcade_sweep_app PRIVATE -Wall -Wextra)

add_executable(experiment_runner_unit_test tests/experiment_runner_unit_test.cpp)
target_link_libraries(experiment_runner_unit_test
                      PRIVATE narcade_experiment_runner)
target_compile_options(experiment_runner_unit_test PRIVATE -Wall -Wextra)
add_test(NAME experiment_runner_unit COMMAND experiment_runner_unit_test)

# --- Native self-play league and curriculum evaluator ---
add_library(narcade_selfplay src/selfplay.cpp)
target_include_directories(narcade_selfplay PUBLIC include)
target_link_libraries(narcade_selfplay
                      PUBLIC narcade_tournament narcade_statistics
                             narcade_diagnostics)
target_compile_options(narcade_selfplay PRIVATE -Wall -Wextra)

add_executable(narcade_selfplay_app apps/selfplay_main.cpp)
set_target_properties(narcade_selfplay_app PROPERTIES OUTPUT_NAME narcade_selfplay)
target_link_libraries(narcade_selfplay_app
                      PRIVATE narcade_selfplay narcade_tabular_trainer)
target_compile_options(narcade_selfplay_app PRIVATE -Wall -Wextra)

add_executable(selfplay_unit_test tests/selfplay_unit_test.cpp)
target_link_libraries(selfplay_unit_test
                      PRIVATE narcade_selfplay narcade_tabular_trainer)
target_compile_options(selfplay_unit_test PRIVATE -Wall -Wextra)
add_test(NAME selfplay_unit COMMAND selfplay_unit_test)

# --- Native feature bank and empirical MDP stats ---
add_library(narcade_feature_bank src/feature_bank.cpp)
target_include_directories(narcade_feature_bank PUBLIC include)
target_link_libraries(narcade_feature_bank
                      PUBLIC narcade_diagnostics narcade_snake)
target_compile_options(narcade_feature_bank PRIVATE -Wall -Wextra)

add_executable(feature_bank_unit_test tests/feature_bank_unit_test.cpp)
target_link_libraries(feature_bank_unit_test
                      PRIVATE narcade_feature_bank narcade_policies)
target_compile_options(feature_bank_unit_test PRIVATE -Wall -Wextra)
add_test(NAME feature_bank_unit COMMAND feature_bank_unit_test)

# --- Property-based, stress, and end-to-end integration test suites ---
add_executable(snake_property_test tests/snake_property_test.cpp)
target_link_libraries(snake_property_test PRIVATE narcade_policies narcade_snake)
target_compile_options(snake_property_test PRIVATE -Wall -Wextra)
add_test(NAME snake_property COMMAND snake_property_test)

add_executable(rng_property_test tests/rng_property_test.cpp)
target_link_libraries(rng_property_test PRIVATE narcade_rng)
target_compile_options(rng_property_test PRIVATE -Wall -Wextra)
add_test(NAME rng_property COMMAND rng_property_test)

add_executable(mcts_property_test tests/mcts_property_test.cpp)
target_link_libraries(mcts_property_test PRIVATE narcade_mcts narcade_policies)
target_compile_options(mcts_property_test PRIVATE -Wall -Wextra)
add_test(NAME mcts_property COMMAND mcts_property_test)

add_executable(policies_qlearn_property_test tests/policies_qlearn_property_test.cpp)
target_link_libraries(policies_qlearn_property_test
                      PRIVATE narcade_qlearn narcade_policies narcade_snake)
target_compile_options(policies_qlearn_property_test PRIVATE -Wall -Wextra)
add_test(NAME policies_qlearn_property COMMAND policies_qlearn_property_test)

add_executable(replay_transforms_property_test tests/replay_transforms_property_test.cpp)
target_link_libraries(replay_transforms_property_test
                      PRIVATE narcade_replay narcade_transforms narcade_snake)
target_compile_options(replay_transforms_property_test PRIVATE -Wall -Wextra)
add_test(NAME replay_transforms_property COMMAND replay_transforms_property_test)

add_executable(dqn_stress_test tests/dqn_stress_test.cpp)
target_link_libraries(dqn_stress_test
                      PRIVATE narcade_dqn narcade_policies narcade_snake)
target_compile_options(dqn_stress_test PRIVATE -Wall -Wextra)
add_test(NAME dqn_stress COMMAND dqn_stress_test)

add_executable(edge_case_stress_test tests/edge_case_stress_test.cpp)
target_link_libraries(edge_case_stress_test
                      PRIVATE narcade_statistics narcade_pathfinding
                              narcade_diagnostics)
target_compile_options(edge_case_stress_test PRIVATE -Wall -Wextra)
add_test(NAME edge_case_stress COMMAND edge_case_stress_test)

add_executable(arena_profiler_e2e_test tests/arena_profiler_e2e_test.cpp)
target_link_libraries(arena_profiler_e2e_test
                      PRIVATE narcade_arena narcade_dataset narcade_diagnostics
                              narcade_pathfinding narcade_profiler
                              narcade_statistics)
target_compile_options(arena_profiler_e2e_test PRIVATE -Wall -Wextra)
add_test(NAME arena_profiler_e2e COMMAND arena_profiler_e2e_test)

# --- Compute-budget Elo/ms Pareto study -------------------------------
# Reuses narcade_arena, narcade_planning_tradeoff, narcade_statistics,
# narcade_tournament, and narcade_diagnostics to evaluate fixed-inference
# and deadline-budgeted MCTS policies across CPU-millisecond budgets with
# Bradley-Terry bootstrap 95% Elo confidence intervals.
add_library(narcade_elo_pareto src/elo_pareto.cpp)
target_include_directories(narcade_elo_pareto PUBLIC include)
target_link_libraries(narcade_elo_pareto
                      PUBLIC narcade_arena narcade_planning_tradeoff
                             narcade_statistics narcade_diagnostics)
target_compile_options(narcade_elo_pareto PRIVATE -Wall -Wextra)

add_executable(narcade_elo_pareto_app apps/elo_pareto_main.cpp)
set_target_properties(narcade_elo_pareto_app PROPERTIES
                      OUTPUT_NAME narcade_elo_pareto)
target_link_libraries(narcade_elo_pareto_app PRIVATE narcade_elo_pareto)
target_compile_options(narcade_elo_pareto_app PRIVATE -Wall -Wextra)

add_executable(elo_pareto_unit_test tests/elo_pareto_unit_test.cpp)
target_link_libraries(elo_pareto_unit_test PRIVATE narcade_elo_pareto)
target_compile_options(elo_pareto_unit_test PRIVATE -Wall -Wextra)
add_test(NAME elo_pareto_unit COMMAND elo_pareto_unit_test)
