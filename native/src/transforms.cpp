// transforms.cpp: C++20 port of src/narcade/transforms.py. The
// Python module is the semantics authority; each function below
// mirrors its namesake, including validation order and the float32
// rounding of the encodings (Python builds float32 arrays, so every
// stored component is the float32 rounding of the exact quotient).
#include "narcade/transforms.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace narcade {
namespace {

// snake.py DIRS: up, right, down, left as (drow, dcol).
constexpr std::array<Cell, 4> kDirs = {Cell{-1, 0}, Cell{0, 1},
                                       Cell{1, 0}, Cell{0, -1}};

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
    return GeometricState(std::move(body), (-state.heading) % 4 < 0
                                               ? (-state.heading) % 4 + 4
                                               : (-state.heading) % 4,
                          food, state.width, state.height);
}

// (forward, right) components of head-to-cell in the heading frame.
std::pair<int, int> heading_frame(const GeometricState& state,
                                  Cell cell) {
    const Cell head = state.body.back();
    const int dr = cell.r - head.r;
    const int dc = cell.c - head.c;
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
    if (body.empty()) {
        throw std::invalid_argument(
            "body must hold at least the head cell");
    }
    if (heading < 0 || heading > 3) {
        throw std::invalid_argument("heading must be 0..3, got " +
                                    std::to_string(heading));
    }
    for (const Cell cell : body) {
        if (!(0 <= cell.r && cell.r < height && 0 <= cell.c &&
              cell.c < width)) {
            throw std::invalid_argument(
                "body cell (" + std::to_string(cell.r) + ", " +
                std::to_string(cell.c) + ") is off the board");
        }
    }
    if (food.has_value() &&
        !(0 <= food->r && food->r < height && 0 <= food->c &&
          food->c < width)) {
        throw std::invalid_argument(
            "food cell (" + std::to_string(food->r) + ", " +
            std::to_string(food->c) + ") is off the board");
    }
}

GeometricState state_from_env(const SnakeEnv& env) {
    return GeometricState(
        std::vector<Cell>(env.body().begin(), env.body().end()),
        env.heading(), env.food(), env.width(), env.height());
}

GeometricState transform_state(const GeometricState& state,
                               int quarter_turns, bool reflect) {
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
    return transform_state(state, -quarter_turns, false);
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
    AbsoluteEncoding out;
    out.width = state.width;
    out.height = state.height;
    out.spatial.assign(
        static_cast<std::size_t>(4 * state.height * state.width),
        0.0f);
    const auto at = [&out, &state](int plane, int r, int c) -> float& {
        return out.spatial[static_cast<std::size_t>(
            (plane * state.height + r) * state.width + c)];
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
    const double scale =
        static_cast<double>(std::max(state.width, state.height) - 1);
    std::array<float, kGlobalSummaryDim> out{};
    out.fill(0.0f);
    const Cell head = state.body.back();
    if (state.food.has_value()) {
        const auto [forward, right] =
            heading_frame(state, *state.food);
        out[0] = static_cast<float>(forward / scale);
        out[1] = static_cast<float>(right / scale);
        out[2] = static_cast<float>(
            static_cast<double>(std::abs(state.food->r - head.r) +
                                std::abs(state.food->c - head.c)) /
            static_cast<double>(state.width + state.height - 2));
    }
    out[3] = static_cast<float>(
        static_cast<double>(state.body.size()) /
        static_cast<double>(state.width * state.height));
    const auto [tail_forward, tail_right] =
        heading_frame(state, state.body.front());
    out[4] = static_cast<float>(tail_forward / scale);
    out[5] = static_cast<float>(tail_right / scale);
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
    const GeometricState aligned =
        transform_state(state, (-state.heading) % 4, false);
    const AbsoluteEncoding planes = encode_absolute(aligned);
    const Cell head = aligned.body.back();
    const int radius = window / 2;
    EgocentricEncoding out;
    out.window = window;
    out.local.assign(static_cast<std::size_t>(5 * window * window),
                     0.0f);
    const auto local_at = [&out, window](int plane, int i,
                                         int j) -> float& {
        return out.local[static_cast<std::size_t>(
            (plane * window + i) * window + j)];
    };
    for (int i = 0; i < window; ++i) {
        for (int j = 0; j < window; ++j) {
            const int r = head.r + i - radius;
            const int c = head.c + j - radius;
            if (0 <= r && r < aligned.height && 0 <= c &&
                c < aligned.width) {
                for (int plane = 0; plane < 4; ++plane) {
                    local_at(plane, i, j) =
                        planes.spatial[static_cast<std::size_t>(
                            (plane * aligned.height + r) *
                                aligned.width +
                            c)];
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
    expanded.reserve(samples.size() * transforms.size());
    for (const AugmentationSample& sample : samples) {
        for (const auto [quarter_turns, reflect] : transforms) {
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
