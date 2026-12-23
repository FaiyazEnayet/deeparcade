// Regression test: native MCTS must model the episode step limit
// exactly as Python narcade.mcts.MCTSPlayer.search does. Python reads
// env.steps / env.max_steps and stops valuing food the snake can no
// longer reach before the limit; the native state used to drop both,
// so near the limit the native Grandmaster searched a longer episode
// than the one being played and picked different moves (26 of 40
// seeded searches on the state below, with root values averaging
// 1.67 where Python's are identically 0).
//
// Known answers below are Python's, from the same state and seeds:
// body (6,1)..(6,5) heading right, food (6,11), 80 simulations.
#include <cstdio>
#include <stdexcept>

#include "narcade/mcts.hpp"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

narcade::MctsState far_food_state() {
    narcade::MctsState state;
    state.width = 12;
    state.height = 12;
    state.heading = 1;  // right
    state.body = {{6, 1}, {6, 2}, {6, 3}, {6, 4}, {6, 5}};
    state.food = {6, 11};
    return state;
}

}  // namespace

int main() {
    // Two steps left and the food six cells away: no simulation can
    // eat, so every root value is exactly 0 and the action is the
    // most-visited child under pure UCT exploration. Python seed 0
    // visits {LEFT: 27, RIGHT: 27, STRAIGHT: 26} and returns LEFT.
    {
        narcade::MctsState state = far_food_state();
        state.steps = 98;
        state.max_steps = 100;
        narcade::MCTSPlayer player(80, 100, 1.0, 0);
        const narcade::MctsSearchResult res =
            player.search_with_stats(state, narcade::MctsWalls{});
        check(res.action == narcade::kLeft,
              "near-timeout action matches Python (LEFT)");
        check(res.root_children.size() == 3, "three root children");
        long long visits = 0;
        for (const narcade::MctsRootChild& child : res.root_children) {
            visits += child.visits;
            check(child.value == 0.0,
                  "near-timeout root value is exactly 0");
        }
        check(visits == 80, "all 80 simulations reach a root child");
    }

    // The same state with no step limit keeps the long-horizon
    // search: rollouts reach the food and root values are positive.
    // This pins the default (max_steps < 0) to the recorded corpus
    // behavior for states constructed without an env.
    {
        narcade::MctsState state = far_food_state();
        narcade::MCTSPlayer player(80, 100, 1.0, 0);
        const narcade::MctsSearchResult res =
            player.search_with_stats(state, narcade::MctsWalls{});
        check(res.action == narcade::kStraight,
              "no-limit action heads for the food (STRAIGHT)");
        double mean_sum = 0.0;
        for (const narcade::MctsRootChild& child : res.root_children) {
            mean_sum += child.value / static_cast<double>(child.visits);
        }
        check(mean_sum / 3.0 > 1.0,
              "no-limit root values credit reachable food");
    }

    // Food eaten on the timeout step itself still counts, exactly as
    // the engine pays it: one step left, food straight ahead, so the
    // STRAIGHT child is worth 1 per visit and the turns are worth 0.
    {
        narcade::MctsState state = far_food_state();
        state.food = {6, 6};
        state.steps = 99;
        state.max_steps = 100;
        narcade::MCTSPlayer player(80, 100, 1.0, 0);
        const narcade::MctsSearchResult res =
            player.search_with_stats(state, narcade::MctsWalls{});
        check(res.action == narcade::kStraight,
              "timeout-step eat is chosen (STRAIGHT)");
        for (const narcade::MctsRootChild& child : res.root_children) {
            const double expected =
                child.action == narcade::kStraight
                    ? static_cast<double>(child.visits)
                    : 0.0;
            check(child.value == expected,
                  "timeout-step eat credited exactly once per visit");
        }
    }

    // A finished episode is refused, matching Python search: the
    // won-board sentinel food, and a step count at the limit.
    {
        narcade::MctsState won = far_food_state();
        won.food = {-1, -1};
        narcade::MCTSPlayer player(80, 100, 1.0, 0);
        bool threw = false;
        try {
            player.search(won, narcade::MctsWalls{});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "search on a won board is refused");

        narcade::MctsState timed_out = far_food_state();
        timed_out.steps = 100;
        timed_out.max_steps = 100;
        threw = false;
        try {
            player.search(timed_out, narcade::MctsWalls{});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "search at the step limit is refused");
    }

    if (failures != 0) {
        std::printf("mcts_timeout_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("mcts_timeout_test: ok\n");
    return 0;
}
