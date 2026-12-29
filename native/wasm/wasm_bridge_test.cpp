// Native host verification suite for the WASM arena C ABI bridge.
#include "arena_wasm.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "narcade/dqn_infer.hpp"

static void test_lifecycle_and_step() {
    assert(narcade_arena_create(2, 2, 1) == nullptr);
    NarcadeArenaHandle* h = narcade_arena_create(12, 12, 7);
    assert(h != nullptr);

    const std::string initial = narcade_arena_snapshot_json(h);
    assert(initial.find("\"width\":12") != std::string::npos);
    assert(initial.find("\"score\":0") != std::string::npos);
    assert(initial.find("\"done\":false") != std::string::npos);

    // Invalid action fails without corrupting state.
    assert(narcade_arena_step(h, 99) == -1);
    assert(std::string(narcade_arena_last_error(h)).size() > 0);

    // Valid step clears error and advances step counter.
    assert(narcade_arena_step(h, 0) == 0);
    assert(std::string(narcade_arena_last_error(h)).empty());
    const std::string after_step = narcade_arena_snapshot_json(h);
    assert(after_step.find("\"steps\":1") != std::string::npos);

    narcade_arena_destroy(h);
}

static void test_mcts_and_walls() {
    NarcadeArenaHandle* h = narcade_arena_create(12, 12, 42);
    assert(h != nullptr);

    const int sims = 48;
    const int action = narcade_arena_mcts_search(h, sims, 30, 1.0, 123);
    assert(action >= 0 && action <= 2);

    const std::string snap = narcade_arena_snapshot_json(h);
    assert(snap.find("\"completed\":48") != std::string::npos);
    assert(snap.find("\"children\":[") != std::string::npos);

    // Wall bounds check and valid maze update.
    const std::int32_t bad_wall[2] = {12, 0};
    assert(narcade_arena_set_walls(h, bad_wall, 1) == -1);
    const std::int32_t valid_walls[4] = {2, 2, 2, 3};
    assert(narcade_arena_set_walls(h, valid_walls, 2) == 0);
    const int wall_action = narcade_arena_mcts_search(h, 24, 20, 1.0, 99);
    assert(wall_action >= 0 && wall_action <= 2);
    const std::string wall_snap = narcade_arena_snapshot_json(h);
    assert(wall_snap.find("\"walls\":[[2,2],[2,3]]") != std::string::npos);

    // Clear walls cleanly.
    assert(narcade_arena_set_walls(h, nullptr, 0) == 0);
    assert(narcade_arena_reset(h, 10, 10, 5) == 0);
    const std::string reset_snap = narcade_arena_snapshot_json(h);
    assert(reset_snap.find("\"width\":10") != std::string::npos);
    assert(reset_snap.find("\"mcts\":null") != std::string::npos);

    narcade_arena_destroy(h);
}

static void test_dqn_flat_load_and_act() {
    NarcadeArenaHandle* h = narcade_arena_create(12, 12, 11);
    assert(h != nullptr);

    // Calling before load reports error cleanly.
    assert(narcade_arena_dqn_act(h) == -1);

    std::vector<float> w0(narcade::kDqnHidden1 * narcade::kDqnInputDim, 0.0f);
    std::vector<float> b0(narcade::kDqnHidden1, 0.0f);
    std::vector<float> w1(narcade::kDqnHidden2 * narcade::kDqnHidden1, 0.0f);
    std::vector<float> b1(narcade::kDqnHidden2, 0.0f);
    std::vector<float> w2(narcade::kDqnActions * narcade::kDqnHidden2, 0.0f);
    std::vector<float> b2{0.25f, 1.50f, -0.75f};

    assert(narcade_arena_dqn_load(
               h, w0.data(), b0.data(), w1.data(), b1.data(),
               w2.data(), b2.data()) == 0);

    // Zero weights leave logits equal to b2, so action 1 wins strictly.
    assert(narcade_arena_dqn_act(h) == 1);
    const std::string snap = narcade_arena_snapshot_json(h);
    assert(snap.find("\"loaded\":true") != std::string::npos);
    assert(snap.find("\"valid\":true") != std::string::npos);
    assert(snap.find("\"action\":1") != std::string::npos);

    // Non-12x12 board rejects DQN inference safely.
    assert(narcade_arena_reset(h, 8, 8, 11) == 0);
    assert(narcade_arena_dqn_act(h) == -1);

    narcade_arena_destroy(h);
}

int main() {
    test_lifecycle_and_step();
    test_mcts_and_walls();
    test_dqn_flat_load_and_act();
    std::cout << "wasm_bridge_test: all checks passed\n";
    return 0;
}
