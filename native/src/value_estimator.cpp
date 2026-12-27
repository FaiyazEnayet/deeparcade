// Frozen value estimator inference: see value_estimator.hpp for
// the scope declaration and the parity account. The Python module
// src/narcade/value_estimator.py is the semantics authority.
#include "narcade/value_estimator.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace narcade {
namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw ValueEstimatorError(msg);
}

bool is_hex_digest(const std::string& text) {
    if (text.size() != 64) {
        return false;
    }
    return std::all_of(text.begin(), text.end(), [](char ch) {
        return ('0' <= ch && ch <= '9') || ('a' <= ch && ch <= 'f');
    });
}

// The layer names and shapes ValueNet(config).state_dict() holds,
// in state-dict order: one 3x3 convolution per recorded channel
// width over the age encoder's five input planes, then the head.
std::vector<ValueLayer> expected_layers(
    const ValueCheckpoint& checkpoint) {
    std::vector<ValueLayer> expected;
    std::int64_t in_channels = kValueInputChannels;
    for (std::size_t i = 0; i < checkpoint.channels.size(); ++i) {
        const std::int64_t out_channels = checkpoint.channels[i];
        const std::string prefix = "convs." + std::to_string(i) + ".";
        expected.push_back(ValueLayer{
            prefix + "weight", {out_channels, in_channels, 3, 3}, {}});
        expected.push_back(
            ValueLayer{prefix + "bias", {out_channels}, {}});
        in_channels = out_channels;
    }
    // Checked: a recorded pool size near INT_MAX must refuse, not
    // overflow into a small expected shape a tampered document
    // could then match.
    const std::int64_t pool = checkpoint.pool_size;
    if (pool > 0 && in_channels > (std::numeric_limits<std::int64_t>::max() - 4) / pool / pool) {
        fail("invalid value checkpoint config: pooled feature "
             "count overflows");
    }
    const std::int64_t features = in_channels * pool * pool + 4;
    expected.push_back(ValueLayer{
        "head1.weight", {checkpoint.hidden, features}, {}});
    expected.push_back(
        ValueLayer{"head1.bias", {checkpoint.hidden}, {}});
    expected.push_back(
        ValueLayer{"head2.weight", {1, checkpoint.hidden}, {}});
    expected.push_back(ValueLayer{"head2.bias", {1}, {}});
    return expected;
}

std::int64_t numel(const std::vector<std::int64_t>& shape) {
    std::int64_t total = 1;
    for (const std::int64_t dim : shape) {
        total *= dim;
    }
    return total;
}

void require_inside(Cell cell, const char* what) {
    if (cell.r < 0 || cell.r >= kValueBoardSize || cell.c < 0 ||
        cell.c >= kValueBoardSize) {
        fail(std::string(what) + " cell (" + std::to_string(cell.r) +
             ", " + std::to_string(cell.c) + ") is outside the " +
             std::to_string(kValueBoardSize) + "x" +
             std::to_string(kValueBoardSize) + " board");
    }
}

std::size_t plane_index(int channel, Cell cell) {
    return static_cast<std::size_t>(
        (channel * kValueBoardSize + cell.r) * kValueBoardSize +
        cell.c);
}

}  // namespace

ValueCheckpoint validate_value_checkpoint(
    const ValueCheckpoint& checkpoint) {
    if (checkpoint.schema_version != kValueCheckpointSchemaVersion) {
        fail("unsupported value checkpoint schema_version " +
             std::to_string(checkpoint.schema_version));
    }
    if (checkpoint.kind != kValueCheckpointKind) {
        fail("value checkpoint kind '" + checkpoint.kind + "' != '" +
             kValueCheckpointKind + "'");
    }
    if (checkpoint.label != kValueEstimatorLabel) {
        fail(std::string("value checkpoint label must be '") +
             kValueEstimatorLabel + "'");
    }
    if (checkpoint.value_units != kValueEstimatorUnits ||
        checkpoint.gamma != kValueGamma) {
        fail("value checkpoint must predict the contract value at "
             "gamma 0.95");
    }
    if (checkpoint.encoder_variant != kValueEncoderVariant) {
        fail("value checkpoint encoder_variant must be '" +
             std::string(kValueEncoderVariant) + "', got '" +
             checkpoint.encoder_variant + "'");
    }
    // The config must construct a ValueNet: at least one
    // convolution, positive widths, pool and hidden sizes. Python
    // reaches the same refusal through the torch constructors.
    if (checkpoint.channels.empty() ||
        std::any_of(checkpoint.channels.begin(),
                    checkpoint.channels.end(),
                    [](int width) { return width <= 0; }) ||
        checkpoint.pool_size <= 0 || checkpoint.hidden <= 0) {
        fail("invalid value checkpoint config: channels must be "
             "non-empty and positive, pool_size and hidden positive");
    }
    const std::vector<ValueLayer> expected =
        expected_layers(checkpoint);
    if (checkpoint.layers.size() != expected.size()) {
        fail("value checkpoint layer names do not match its config");
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const ValueLayer& layer = checkpoint.layers[i];
        if (layer.name != expected[i].name) {
            fail("value checkpoint layer names do not match its "
                 "config");
        }
        if (layer.shape != expected[i].shape ||
            static_cast<std::int64_t>(layer.values.size()) !=
                numel(layer.shape)) {
            fail("layer '" + layer.name +
                 "' shape or values are invalid");
        }
        if (!std::all_of(layer.values.begin(), layer.values.end(),
                         [](double value) {
                             return std::isfinite(value);
                         })) {
            fail("layer '" + layer.name +
                 "' shape or values are invalid");
        }
    }
    if (!is_hex_digest(checkpoint.weights_sha256)) {
        fail("value checkpoint weights_sha256 is not a SHA-256 "
             "digest; validate the document with "
             "narcade.value_estimator.validate_value_checkpoint, "
             "which recomputes it");
    }
    return checkpoint;
}

ValueEncoding encode_value_state(const std::vector<Cell>& body,
                                 std::optional<Cell> food,
                                 int heading) {
    if (body.empty()) {
        fail("value estimator state body must be non-empty");
    }
    if (heading < 0 || heading > 3) {
        fail("value estimator heading must be in 0..3, got " +
             std::to_string(heading));
    }
    for (const Cell cell : body) {
        require_inside(cell, "body");
    }
    if (food.has_value()) {
        require_inside(*food, "food");
    }
    ValueEncoding out;
    out.spatial.fill(0);
    out.heading.fill(0.0f);
    // Plane order and overwrite order mirror encode_cnn_dqn_age:
    // head, body without the head, food, tail, then the vacancy
    // schedule in body order (a repeated cell keeps its last,
    // largest time-to-vacate, as the Python dict does).
    out.spatial[plane_index(0, body.back())] = 255;
    for (std::size_t i = 0; i + 1 < body.size(); ++i) {
        out.spatial[plane_index(1, body[i])] = 255;
    }
    if (food.has_value()) {
        out.spatial[plane_index(2, *food)] = 255;
    }
    out.spatial[plane_index(3, body.front())] = 255;
    const float length = static_cast<float>(body.size());
    for (std::size_t i = 0; i < body.size(); ++i) {
        // float32 arithmetic then round-half-to-even, mirroring
        // numpy.rint on the float32 age plane times 255.
        const float age =
            static_cast<float>(i + 1) / length * 255.0f;
        out.spatial[plane_index(4, body[i])] =
            static_cast<std::uint8_t>(std::nearbyint(age));
    }
    out.heading[static_cast<std::size_t>(heading)] = 1.0f;
    return out;
}

FrozenValueEstimator::FrozenValueEstimator(ValueCheckpoint checkpoint)
    : checkpoint_(validate_value_checkpoint(std::move(checkpoint))) {}

double FrozenValueEstimator::forward(const ValueEncoding& input) const {
    // Dequantize exactly as Python does: uint8 grid back to
    // float32 by dividing by 255.
    std::vector<double> x(kValueSpatialDim);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<double>(
            static_cast<float>(input.spatial[i]) / 255.0f);
    }
    int in_channels = kValueInputChannels;
    const int side = kValueBoardSize;
    std::size_t layer = 0;
    for (const int out_channels : checkpoint_.channels) {
        const std::vector<double>& weight =
            checkpoint_.layers[layer].values;
        const std::vector<double>& bias =
            checkpoint_.layers[layer + 1].values;
        layer += 2;
        std::vector<double> next(
            static_cast<std::size_t>(out_channels) * side * side);
        for (int oc = 0; oc < out_channels; ++oc) {
            for (int r = 0; r < side; ++r) {
                for (int c = 0; c < side; ++c) {
                    double acc = bias[static_cast<std::size_t>(oc)];
                    for (int ic = 0; ic < in_channels; ++ic) {
                        for (int kr = 0; kr < 3; ++kr) {
                            const int sr = r + kr - 1;
                            if (sr < 0 || sr >= side) {
                                continue;
                            }
                            for (int kc = 0; kc < 3; ++kc) {
                                const int sc = c + kc - 1;
                                if (sc < 0 || sc >= side) {
                                    continue;
                                }
                                const std::size_t w_index =
                                    ((static_cast<std::size_t>(oc) *
                                          in_channels +
                                      ic) *
                                         3 +
                                     kr) *
                                        3 +
                                    kc;
                                acc += x[(static_cast<std::size_t>(ic) *
                                              side +
                                          sr) *
                                             side +
                                         sc] *
                                       weight[w_index];
                            }
                        }
                    }
                    next[(static_cast<std::size_t>(oc) * side + r) *
                             side +
                         c] = static_cast<double>(static_cast<float>(
                        std::max(acc, 0.0)));
                }
            }
        }
        x = std::move(next);
        in_channels = out_channels;
    }
    // Adaptive average pooling to pool_size x pool_size, with the
    // window rule of torch.nn.functional.adaptive_avg_pool2d:
    // output cell i averages input rows [floor(i*side/pool),
    // ceil((i+1)*side/pool)).
    const int pool = checkpoint_.pool_size;
    std::vector<double> features;
    features.reserve(static_cast<std::size_t>(in_channels) * pool *
                         pool +
                     4);
    for (int channel = 0; channel < in_channels; ++channel) {
        for (int pr = 0; pr < pool; ++pr) {
            const int r_begin = pr * side / pool;
            const int r_end = ((pr + 1) * side + pool - 1) / pool;
            for (int pc = 0; pc < pool; ++pc) {
                const int c_begin = pc * side / pool;
                const int c_end = ((pc + 1) * side + pool - 1) / pool;
                double acc = 0.0;
                for (int r = r_begin; r < r_end; ++r) {
                    for (int c = c_begin; c < c_end; ++c) {
                        acc += x[(static_cast<std::size_t>(channel) *
                                      side +
                                  r) *
                                     side +
                                 c];
                    }
                }
                const double count =
                    static_cast<double>(r_end - r_begin) *
                    static_cast<double>(c_end - c_begin);
                features.push_back(acc / count);
            }
        }
    }
    for (const float component : input.heading) {
        features.push_back(static_cast<double>(component));
    }
    const std::vector<double>& head1_weight =
        checkpoint_.layers[layer].values;
    const std::vector<double>& head1_bias =
        checkpoint_.layers[layer + 1].values;
    const std::vector<double>& head2_weight =
        checkpoint_.layers[layer + 2].values;
    const std::vector<double>& head2_bias =
        checkpoint_.layers[layer + 3].values;
    double prediction = head2_bias[0];
    for (int unit = 0; unit < checkpoint_.hidden; ++unit) {
        double acc = head1_bias[static_cast<std::size_t>(unit)];
        const std::size_t row =
            static_cast<std::size_t>(unit) * features.size();
        for (std::size_t i = 0; i < features.size(); ++i) {
            acc += head1_weight[row + i] * features[i];
        }
        const double hidden = static_cast<double>(
            static_cast<float>(std::max(acc, 0.0)));
        prediction +=
            head2_weight[static_cast<std::size_t>(unit)] * hidden;
    }
    return prediction;
}

double FrozenValueEstimator::operator()(const std::vector<Cell>& body,
                                        std::optional<Cell> food,
                                        int heading, int width,
                                        int height) const {
    if (width != kValueBoardSize || height != kValueBoardSize) {
        fail("value estimator was trained on " +
             std::to_string(kValueBoardSize) + "x" +
             std::to_string(kValueBoardSize) + ", got " +
             std::to_string(width) + "x" + std::to_string(height));
    }
    if (!food.has_value()) {
        return 0.0;
    }
    const double prediction =
        forward(encode_value_state(body, food, heading));
    if (!std::isfinite(prediction)) {
        fail("value estimator predicted a non-finite value");
    }
    return clip_value(prediction);
}

double FrozenValueEstimator::operator()(const std::vector<Cell>& body,
                                        Cell food, int heading,
                                        const MctsWalls& /*walls*/,
                                        int width, int height) const {
    return (*this)(body, std::optional<Cell>(food), heading, width,
                   height);
}

}  // namespace narcade
