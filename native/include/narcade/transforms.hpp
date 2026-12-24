// Geometric transforms and egocentric observations: a C++20 port of
// src/narcade/transforms.py (the semantics authority, Stage 3 R-02).
//
// Snake actions are relative (straight, left, right), so the game has
// exact geometric symmetry. Rotating the whole board, heading
// included, leaves every relative action label unchanged. Mirroring
// the board left-right swaps left and right while straight stays
// straight. This module makes that algebra explicit and testable in
// native code, and builds the egocentric observation the symmetry
// suggests: a heading-aligned local tensor (the board rotated so the
// heading points up, cropped around the head) plus a global summary
// that carries what the crop drops, such as a far-away food cell.
//
// Nothing here is active by default. The shipped encoders stay as
// they are; these transforms and encodings are study inputs and
// augmentation tooling until a measured result earns them a place in
// a policy. The Python module remains the reference and the fallback;
// this port exists so augmentation, symmetry checks and egocentric
// encoding can run inside a native training or evaluation loop
// without a Python process per transition.
//
// One boundary is worth stating plainly, exactly as in Python: food
// respawn after an eating step is an RNG draw over free cells, not a
// geometric operation, so trajectory consistency holds step for step
// on non-eating and death steps, and the eating step itself matches
// in body, heading, score and reward while the new food cell is a
// fresh draw in both frames.
//
// Parity is gated on native/tests/transforms_unit_test.cpp, whose
// expected values come from the Python reference for all eight
// dihedral transforms on square and rectangular boards and on a
// filled 3x2 board (no food), a length-1 snake, float32-exact
// global summaries, and the egocentric tensor layout cell for cell.
// The fields below are public, so every entry point re-validates
// the state and raises std::invalid_argument on a default-built or
// mutated state instead of reading past an empty body.
#ifndef NARCADE_TRANSFORMS_HPP
#define NARCADE_TRANSFORMS_HPP

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "narcade/snake.hpp"  // Cell, SnakeEnv, kStraight, kLeft, kRight

namespace narcade {

// Egocentric local window side; the head sits at its centre
// (transforms.py EGOCENTRIC_WINDOW).
inline constexpr int kEgocentricWindow = 9;
// Global summary width; see global_summary for the layout
// (transforms.py GLOBAL_SUMMARY_DIM).
inline constexpr int kGlobalSummaryDim = 10;

// One immutable Snake position: ordered body, heading, food.
// `body` is tail-first, head last, as stored on SnakeEnv. `food` is
// nullopt on a filled board. Transforms return new states; the
// original is never mutated, which is what makes augmentation over a
// stored transition safe. Construction validates exactly as the
// Python dataclass does and throws std::invalid_argument (Python
// ValueError) on the first inconsistency found. The default
// constructor leaves an empty body; passing such a state (or one
// mutated after construction) to any function below raises the same
// std::invalid_argument rather than invoking undefined behavior.
struct GeometricState {
    std::vector<Cell> body;
    int heading = 1;
    std::optional<Cell> food;
    int width = 12;
    int height = 12;

    GeometricState() = default;
    GeometricState(std::vector<Cell> body_, int heading_,
                   std::optional<Cell> food_, int width_ = 12,
                   int height_ = 12);

    bool operator==(const GeometricState& other) const {
        return body == other.body && heading == other.heading &&
               food == other.food && width == other.width &&
               height == other.height;
    }
};

// Snapshot an environment as a GeometricState (state_from_env).
GeometricState state_from_env(const SnakeEnv& env);

// Rotate `quarter_turns` clockwise, then optionally mirror
// left-right. Body order, food placement and occupancy travel with
// the cells, so the vacancy schedule and every count derived from
// them are preserved exactly. The transform is reversible: see
// inverse_transform_state. Quarter turns wrap modulo 4, including
// negative counts and INT_MIN, exactly as Python's
// range(quarter_turns % 4).
GeometricState transform_state(const GeometricState& state,
                               int quarter_turns = 0,
                               bool reflect = false);

// Undo transform_state with the same parameters. A pure rotation
// inverts by rotating back. A reflected transform is its own
// inverse: mirroring, rotating and mirroring again reverses the
// rotation, so applying the same reflected transform twice returns
// the original state.
GeometricState inverse_transform_state(const GeometricState& state,
                                       int quarter_turns = 0,
                                       bool reflect = false);

// Relative labels are rotation-invariant; this pins that fact and
// validates the action, throwing std::invalid_argument otherwise.
int rotate_action(int action, int quarter_turns = 0);

// Mirroring swaps left and right; straight stays straight.
int reflect_action(int action);

// The label a transformed state must carry for the same move.
int transform_action(int action, int quarter_turns = 0,
                     bool reflect = false);

// Full-board planes plus heading (encode_absolute). `spatial` is
// row-major (4, height, width) float with planes head, body without
// head, food, tail; `heading` is a float one-hot of width 4. On the
// standard 12x12 board this is exactly the Python tail encoder for
// the same position.
struct AbsoluteEncoding {
    std::vector<float> spatial;
    std::array<float, 4> heading{};
    int width = 0;
    int height = 0;
};
AbsoluteEncoding encode_absolute(const GeometricState& state);

// What the egocentric crop drops, as a float vector of width 10.
// Layout: food forward and right components in the heading frame
// (normalized by the longer board side minus one), food Manhattan
// distance over width + height - 2, body length over board area,
// tail forward and right components, then wall distances ahead,
// left, right and behind the head in the heading frame. A filled
// board has no food; its food components read zero. Signed lateral
// components flip under reflection, matching the left/right swap.
// Throws std::invalid_argument when either board side is below 2:
// the normalizers vanish on a 1x1 board (Python raises
// ZeroDivisionError there) and a one-cell-wide board has no wall
// or food geometry to summarize.
std::array<float, kGlobalSummaryDim> global_summary(
    const GeometricState& state);

// Heading-aligned local tensor plus the global summary
// (encode_egocentric). `local` is row-major (5, window, window):
// the board rotated so the heading points up, cropped to a square
// centred on the head. Channels are head, body without head, food,
// tail, and wall: cells that fall outside the board are marked in
// the wall channel rather than reading as empty, and cells outside
// the window are dropped, with the global summary carrying the far
// food and tail directions. The same relative situation at any
// absolute heading gives the identical tensor and summary; a
// mirrored situation gives the mirrored tensor with signed summary
// components flipped. Throws std::invalid_argument unless `window`
// is a positive odd integer, and on boards below 2x2 through the
// embedded global summary.
struct EgocentricEncoding {
    std::vector<float> local;
    std::array<float, kGlobalSummaryDim> summary{};
    int window = 0;
};
EgocentricEncoding encode_egocentric(const GeometricState& state,
                                     int window = kEgocentricWindow);

// The (quarter_turns, reflect) list for a named augmentation mode:
// "none", "rotation", "reflection" or "dihedral"
// (transforms.py AUGMENTATION_MODES, in the same order). Throws
// std::invalid_argument for any other mode.
std::vector<std::pair<int, bool>> augmentation_transforms(
    const std::string& mode);

// One augmentation sample: a state, its relative action label, and
// the source group id that fold hygiene is checked against. Python
// accepts any hashable group id; the native API uses strings, which
// covers episode and study identifiers.
struct AugmentationSample {
    GeometricState state;
    int action = kStraight;
    std::string group_id;
};

// Expand samples under a symmetry (expand_augmentation). Rotation
// copies keep the action label; reflection copies swap left and
// right. Every copy keeps its source group id, so the caller can
// prove no source episode crosses a fold boundary. Expansion happens
// inside one fold only: augmenting before a split would put
// transforms of an evaluation episode into training, which is
// exactly the leakage the group ids expose.
std::vector<AugmentationSample> expand_augmentation(
    const std::vector<AugmentationSample>& samples,
    const std::string& mode);

// Raise std::invalid_argument if any source group appears in both
// folds (assert_no_group_leakage). Samples may be expanded or not.
// Because augmentation preserves group ids, this also catches a
// transformed copy of a held-out episode inside the training fold.
void assert_no_group_leakage(
    const std::vector<AugmentationSample>& train_samples,
    const std::vector<AugmentationSample>& held_out_samples);

}  // namespace narcade

#endif  // NARCADE_TRANSFORMS_HPP
