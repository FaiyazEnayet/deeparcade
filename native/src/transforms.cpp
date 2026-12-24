// transforms.cpp: C++20 port of src/narcade/transforms.py. The
// Python module is the semantics authority; each function below
// mirrors its namesake, including validation order and the float32
// rounding of the encodings (Python builds float32 arrays, so every
// stored component is the float32 rounding of the exact quotient).
#include "narcade/transforms.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_set>

namespace narcade {
namespace {

// snake.py DIRS: up, right, down, left as (drow, dcol).
constexpr std::array<Cell, 4> kDirs = {Cell{-1, 0}, Cell{0, 1},
                                       Cell{1, 0}, Cell{0, -1}};


// The struct fields are public, so a default-constructed or mutated
// state can reach the entry points below without passing the
// validating constructor. Re-check the constructor invariants at
// every entry point so an empty body, an out-of-range heading or an
// off-board cell raises std::invalid_argument instead of reading
// past the body or indexing a direction table out of bounds. The
// checks and messages match the constructor (and Python) exactly.
void validate_state(const GeometricState& state) {
    if (state.body.empty()) {
        throw std::invalid_argument(
            "body must hold at least the head cell");
    }
    if (state.heading < 0 || state.heading > 3) {
        throw std::invalid_argument("heading must be 0..3, got " +
                                    std::to_string(state.heading));
    }
    for (const Cell cell : state.body) {
        if (!(0 <= cell.r && cell.r < state.height && 0 <= cell.c &&
              cell.c < state.width)) {
            throw std::invalid_argument(
                "body cell (" + std::to_string(cell.r) + ", " +
                std::to_string(cell.c) + ") is off the board");
        }
    }
    if (state.food.has_value() &&
        !(0 <= state.food->r && state.food->r < state.height &&
          0 <= state.food->c && state.food->c < state.width)) {
        throw std::invalid_argument(
            "food cell (" + std::to_string(state.food->r) + ", " +
            std::to_string(state.food->c) + ") is off the board");
    }
}

Cell rotate_cell_cw(Cell cell, int height) {
    return Cell{cell.c, height - 1 - cell.r};
}

GeometricState rotate_state_cw(const GeometricState& state) {
    std::vector<Cell> body;
    body.reserve(state.body.size());
    for (const Cell cell : state.body) {
        body.push_back(rotate_cell_cw(cell, state.height));
    }
    std::optional<Cell> food;
    if (state.food.has_value()) {
        food = rotate_cell_cw(*state.food, state.height);
    }
    return GeometricState(std::move(body), (state.heading + 1) % 4,
                          food, state.height, state.width);
}

// Mirror left-right: column c becomes width - 1 - c. Headings mirror
// with the board: up stays up, right becomes left, down stays down,
// left becomes right, which is (-heading) mod 4.
GeometricState reflect_state_lr(const GeometricState& state) {
    const auto mirror = [&state](Cell cell) {
        return Cell{cell.r, state.width - 1 - cell.c};
    };
    std::vector<Cell> body;
    body.reserve(state.body.size());
    for (const Cell cell : state.body) {
        body.push_back(mirror(cell));
    }
    std::optional<Cell> food;
    if (state.food.has_value()) {
        food = mirror(*state.food);
    }
    return GeometricState(std::move(body), (4 - state.heading) % 4,
                          food, state.width, state.height);
}

// (forward, right) components of head-to-cell in the heading frame.
// Differences are computed in int64 so extreme (but validated) board
// sizes cannot overflow int on the way to the double summary math.
std::pair<std::int64_t, std::int64_t> heading_frame(
    const GeometricState& state, Cell cell) {
    const Cell head = state.body.back();
    const std::int64_t dr =
        static_cast<std::int64_t>(cell.r) - head.r;
    const std::int64_t dc =
        static_cast<std::int64_t>(cell.c) - head.c;
    const Cell forward = kDirs[static_cast<std::size_t>(state.heading)];
    const Cell right =
        kDirs[static_cast<std::size_t>((state.heading + 1) % 4)];
    return {dr * forward.r + dc * forward.c,
            dr * right.r + dc * right.c};
}

}  // namespace

GeometricState::GeometricState(std::vector<Cell> body_, int heading_,
                               std::optional<Cell> food_, int width_,
                               int height_)
    : body(std::move(body_)),
      heading(heading_),
      food(food_),
      width(width_),
      height(height_) {
    validate_state(*this);
}

GeometricState state_from_env(const SnakeEnv& env) {
    return GeometricState(
        std::vector<Cell>(env.body().begin(), env.body().end()),
        env.heading(), env.food(), env.width(), env.height());
}

GeometricState transform_state(const GeometricState& state,
                               int quarter_turns, bool reflect) {
    validate_state(state);
    GeometricState out = state;
    const int turns = ((quarter_turns % 4) + 4) % 4;
    for (int i = 0; i < turns; ++i) {
        out = rotate_state_cw(out);
    }
    if (reflect) {
        out = reflect_state_lr(out);
    }
    return out;
}

GeometricState inverse_transform_state(const GeometricState& state,
                                       int quarter_turns,
                                       bool reflect) {
    if (reflect) {
        return transform_state(state, quarter_turns, true);
    }
    // Normalize before inverting instead of negating the raw count:
    // -quarter_turns overflows for INT_MIN, whose normalized turn
    // count is 0 and whose inverse is itself.
    const int turns = ((quarter_turns % 4) + 4) % 4;
    return transform_state(state, (4 - turns) % 4, false);
}

int rotate_action(int action, int /*quarter_turns*/) {
    if (action != kStraight && action != kLeft && action != kRight) {
        throw std::invalid_argument("bad action " +
                                    std::to_string(action));
    }
    return action;
}

int reflect_action(int action) {
    if (action == kStraight) {
        return kStraight;
    }
    if (action == kLeft) {
        return kRight;
    }
    if (action == kRight) {
        return kLeft;
    }
    throw std::invalid_argument("bad action " +
                                std::to_string(action));
}

int transform_action(int action, int quarter_turns, bool reflect) {
    const int rotated = rotate_action(action, quarter_turns);
    return reflect ? reflect_action(rotated) : rotated;
}

AbsoluteEncoding encode_absolute(const GeometricState& state) {
    validate_state(state);
    AbsoluteEncoding out;
    out.width = state.width;
    out.height = state.height;
    // Plane size in size_t: 4 * height * width overflows int for
    // very large (but individually valid) board dimensions.
    const std::size_t plane_size =
        static_cast<std::size_t>(state.height) *
        static_cast<std::size_t>(state.width);
    out.spatial.assign(4 * plane_size, 0.0f);
    const auto at = [&out, &state, plane_size](int plane, int r,
                                                int c) -> float& {
        return out.spatial[static_cast<std::size_t>(plane) *
                               plane_size +
                           static_cast<std::size_t>(r) *
                               static_cast<std::size_t>(state.width) +
                           static_cast<std::size_t>(c)];
    };
    const Cell head = state.body.back();
    at(0, head.r, head.c) = 1.0f;
    for (std::size_t i = 0; i + 1 < state.body.size(); ++i) {
        at(1, state.body[i].r, state.body[i].c) = 1.0f;
    }
    if (state.food.has_value()) {
        at(2, state.food->r, state.food->c) = 1.0f;
    }
    const Cell tail = state.body.front();
    at(3, tail.r, tail.c) = 1.0f;
    out.heading.fill(0.0f);
    out.heading[static_cast<std::size_t>(state.heading)] = 1.0f;
    return out;
}

std::array<float, kGlobalSummaryDim> global_summary(
    const GeometricState& state) {
    validate_state(state);
    // The normalizers are max(width, height) - 1 and
    // width + height - 2. On a 1x1 board both are zero and the
    // summary would read NaN where Python raises ZeroDivisionError;
    // a one-cell-wide board has no meaningful wall or food geometry
    // either, so refuse any board narrower than 2 on either side.
    if (state.width < 2 || state.height < 2) {
        throw std::invalid_argument(
            "global summary needs a board at least 2x2, got " +
            std::to_string(state.width) + "x" +
            std::to_string(state.height));
    }
    const double scale =
        static_cast<double>(std::max(state.width, state.height) - 1);
    std::array<float, kGlobalSummaryDim> out{};
    out.fill(0.0f);
    const Cell head = state.body.back();
    if (state.food.has_value()) {
        const auto [forward, right] =
            heading_frame(state, *state.food);
        out[0] = static_cast<float>(
            static_cast<double>(forward) / scale);
        out[1] = static_cast<float>(
            static_cast<double>(right) / scale);
        const std::int64_t manhattan =
            std::llabs(static_cast<std::int64_t>(state.food->r) -
                       head.r) +
            std::llabs(static_cast<std::int64_t>(state.food->c) -
                       head.c);
        out[2] = static_cast<float>(
            static_cast<double>(manhattan) /
            (static_cast<double>(state.width) + state.height - 2));
    }
    out[3] = static_cast<float>(
        static_cast<double>(state.body.size()) /
        (static_cast<double>(state.width) * state.height));
    const auto [tail_forward, tail_right] =
        heading_frame(state, state.body.front());
    out[4] = static_cast<float>(
        static_cast<double>(tail_forward) / scale);
    out[5] = static_cast<float>(
        static_cast<double>(tail_right) / scale);
    // Cells from the head to each wall, in absolute directions first:
    // up, right, down, left; then read them in the heading frame.
    const std::array<int, 4> wall = {head.r, state.width - 1 - head.c,
                                     state.height - 1 - head.r,
                                     head.c};
    const int h = state.heading;
    out[6] = static_cast<float>(wall[static_cast<std::size_t>(h)] /
                                scale);  // ahead
    out[7] = static_cast<float>(
        wall[static_cast<std::size_t>((h + 3) % 4)] / scale);  // left
    out[8] = static_cast<float>(
        wall[static_cast<std::size_t>((h + 1) % 4)] / scale);  // right
    out[9] = static_cast<float>(
        wall[static_cast<std::size_t>((h + 2) % 4)] / scale);  // behind
    return out;
}

EgocentricEncoding encode_egocentric(const GeometricState& state,
                                     int window) {
    if (window <= 0 || window % 2 == 0) {
        throw std::invalid_argument(
            "window must be a positive odd int, got " +
            std::to_string(window));
    }
    validate_state(state);
    const GeometricState aligned =
        transform_state(state, (4 - state.heading) % 4, false);
    const AbsoluteEncoding planes = encode_absolute(aligned);
    const Cell head = aligned.body.back();
    const int radius = window / 2;
    EgocentricEncoding out;
    out.window = window;
    // Window and plane sizes in size_t, crop coordinates in int64:
    // 5 * window * window and head + i - radius overflow int for
    // very large (but positive odd) windows.
    const std::size_t window_size =
        static_cast<std::size_t>(window);
    out.local.assign(5 * window_size * window_size, 0.0f);
    const auto local_at = [&out, window_size](int plane, int i,
                                               int j) -> float& {
        return out.local[(static_cast<std::size_t>(plane) *
                              window_size +
                          static_cast<std::size_t>(i)) *
                             window_size +
                         static_cast<std::size_t>(j)];
    };
    const std::size_t aligned_plane =
        static_cast<std::size_t>(aligned.height) *
        static_cast<std::size_t>(aligned.width);
    for (int i = 0; i < window; ++i) {
        for (int j = 0; j < window; ++j) {
            const std::int64_t r =
                static_cast<std::int64_t>(head.r) + i - radius;
            const std::int64_t c =
                static_cast<std::int64_t>(head.c) + j - radius;
            if (0 <= r && r < aligned.height && 0 <= c &&
                c < aligned.width) {
                for (int plane = 0; plane < 4; ++plane) {
                    local_at(plane, i, j) = planes.spatial
                        [static_cast<std::size_t>(plane) *
                             aligned_plane +
                         static_cast<std::size_t>(r) *
                             static_cast<std::size_t>(aligned.width) +
                         static_cast<std::size_t>(c)];
                }
            } else {
                local_at(4, i, j) = 1.0f;
            }
        }
    }
    out.summary = global_summary(state);
    return out;
}

std::vector<std::pair<int, bool>> augmentation_transforms(
    const std::string& mode) {
    if (mode == "none") {
        return {{0, false}};
    }
    if (mode == "rotation") {
        return {{0, false}, {1, false}, {2, false}, {3, false}};
    }
    if (mode == "reflection") {
        return {{0, false}, {0, true}};
    }
    if (mode == "dihedral") {
        std::vector<std::pair<int, bool>> out;
        for (const bool reflect : {false, true}) {
            for (int k = 0; k < 4; ++k) {
                out.emplace_back(k, reflect);
            }
        }
        return out;
    }
    throw std::invalid_argument(
        "unknown augmentation mode '" + mode +
        "'; expected one of ('none', 'rotation', 'reflection', "
        "'dihedral')");
}

std::vector<AugmentationSample> expand_augmentation(
    const std::vector<AugmentationSample>& samples,
    const std::string& mode) {
    const auto transforms = augmentation_transforms(mode);
    std::vector<AugmentationSample> expanded;
    if (samples.size() >
        expanded.max_size() / transforms.size()) {
        throw std::length_error(
            "augmentation expansion exceeds the maximum sample "
            "count");
    }
    expanded.reserve(samples.size() * transforms.size());
    for (const AugmentationSample& sample : samples) {
        for (const auto& [quarter_turns, reflect] : transforms) {
            expanded.push_back(AugmentationSample{
                transform_state(sample.state, quarter_turns, reflect),
                transform_action(sample.action, quarter_turns, reflect),
                sample.group_id});
        }
    }
    return expanded;
}

void assert_no_group_leakage(
    const std::vector<AugmentationSample>& train_samples,
    const std::vector<AugmentationSample>& held_out_samples) {
    std::unordered_set<std::string> train_groups;
    for (const AugmentationSample& sample : train_samples) {
        train_groups.insert(sample.group_id);
    }
    std::vector<std::string> overlap;
    std::unordered_set<std::string> seen;
    for (const AugmentationSample& sample : held_out_samples) {
        if (train_groups.count(sample.group_id) != 0 &&
            seen.insert(sample.group_id).second) {
            overlap.push_back(sample.group_id);
        }
    }
    if (!overlap.empty()) {
        std::sort(overlap.begin(), overlap.end());
        std::string message = "group leakage across folds: [";
        for (std::size_t i = 0; i < overlap.size(); ++i) {
            if (i != 0) {
                message += ", ";
            }
            message += "'" + overlap[i] + "'";
        }
        message += "] appear in both training and held-out samples";
        throw std::invalid_argument(message);
    }
}

}  // namespace narcade
