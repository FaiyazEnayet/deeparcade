// Frozen CNN value estimator inference: a C++20 port of the
// inference half of src/narcade/value_estimator.py (the semantics
// authority), namely encode_value_state, the ValueNet forward pass,
// validate_value_checkpoint over a typed checkpoint document, and
// the FrozenValueEstimator callable. This is the leaf-evaluation
// hot path of the R-08 hybrid arm: the Python estimator runs a
// PyTorch forward pass per leaf, while this port scores a leaf
// with no Python process and no tensor runtime, and plugs straight
// into the native value-guided players (value_search.hpp) through
// the same value-function signature.
//
// Scope, stated plainly: estimator training, trajectory generation
// and checkpoint JSON file IO stay in Python, exactly as the
// value_search port left document IO and training with their
// Python owners. The checkpoint crosses this API as a typed
// struct; the caller validates the JSON document first with
// narcade.value_estimator.validate_value_checkpoint, which is
// where the weights SHA-256 over the canonical layers payload is
// recomputed. The native validator re-checks everything else the
// Python validator checks (schema, kind, label, units, gamma,
// encoder variant, exact layer names and shapes for the recorded
// config, finite values) and requires the carried hash to be a
// 64-digit lowercase hex digest, so a structurally tampered
// document still fails closed here. Nothing activates by default
// and no shipped tier uses the estimator.
//
// Value definition: the R-08 contract value, the discounted
// future food count at gamma 0.95, clipped to [0, 20] by the
// callable exactly as Python clips it. The encoding is the R-01
// age encoder (head, body, food, tail position and normalized
// time-to-vacate planes plus heading one-hot) quantized to the
// 1/255 grid in training and inference alike, so the frozen
// estimator sees the same encoding it was trained on.
//
// Float regime: the forward pass accumulates in double over the
// stored float32 weights and the quantized input, rounding hidden
// activations to float32 after each ReLU, the same declared
// regime as the native CNN inference module. Parity is gated on
// native/tests/value_estimator_unit_test.cpp, whose expected
// values come from the Python reference encoding and a NumPy
// mirror of the forward pass for a formula-built checkpoint on
// opening, coiled, single-segment, long-body and board-edge
// states, plus checkpoint tamper refusal; the pybind11 binding is
// checked against the committed frozen checkpoint and the Python
// FrozenValueEstimator in tests/test_native_backend.py.
#ifndef NARCADE_VALUE_ESTIMATOR_HPP
#define NARCADE_VALUE_ESTIMATOR_HPP

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "narcade/mcts.hpp"         // Cell, MctsWalls
#include "narcade/value_oracle.hpp" // kValueGamma, clip_value

namespace narcade {

// Counterpart of narcade.value_estimator.ValueEstimatorError: a
// checkpoint document is malformed, unsupported or corrupt, or a
// state cannot be encoded for the estimator. A
// std::invalid_argument subclass (Python ValueEstimatorError is a
// ValueError), raised before any prediction is produced, so a bad
// artifact fails closed instead of guiding search with wrong
// weights.
class ValueEstimatorError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

// value_estimator.py module constants.
inline constexpr const char* kValueEncoderVariant = "age";
inline constexpr int kValueBoardSize = 12;
inline constexpr int kValueInputChannels = 5;
inline constexpr int kValueSpatialDim =
    kValueInputChannels * kValueBoardSize * kValueBoardSize;
inline constexpr const char* kValueCheckpointKind =
    "deeparcade-value-estimator-checkpoint";
inline constexpr std::int64_t kValueCheckpointSchemaVersion = 1;
// The hybrid label and contract units, as in value_search.hpp.
inline constexpr const char* kValueEstimatorLabel =
    "trained-value-guided search hybrid";
inline constexpr const char* kValueEstimatorUnits =
    "discounted future food count";

// One checkpoint tensor, typed: declared shape and row-major flat
// values, the shape the Python document's nested lists flatten to.
struct ValueLayer {
    std::string name;
    std::vector<std::int64_t> shape;
    std::vector<double> values;
};

// A frozen value-estimator checkpoint document, typed. Extra
// top-level fields a Python document may carry are not part of
// the validation contract and stay in Python.
struct ValueCheckpoint {
    std::int64_t schema_version = 0;
    std::string kind;
    std::string label;
    std::string value_units;
    double gamma = 0.0;
    std::string encoder_variant;
    std::vector<int> channels;
    int pool_size = 0;
    int hidden = 0;
    std::vector<ValueLayer> layers;
    std::string weights_sha256;
};

// Validate a checkpoint before any prediction is built from it:
// schema, kind, label, units and gamma, the age encoder variant,
// a constructible config, exact layer names and shapes for that
// config, finite values, and a well-formed weights hash (the hash
// itself is recomputed by the Python document owner; see the
// header comment). Throws ValueEstimatorError on the first
// defect. Returns the checkpoint.
ValueCheckpoint validate_value_checkpoint(
    const ValueCheckpoint& checkpoint);

// One encoded live state: the quantized age-encoder planes
// (channel order head, body, food, tail, time-to-vacate, each
// plane cell index r*12 + c, values on the 1/255 grid) and the
// heading one-hot.
struct ValueEncoding {
    std::array<std::uint8_t, kValueSpatialDim> spatial{};
    std::array<float, 4> heading{};
};

// Port of narcade.value_estimator.encode_value_state. `body` is
// tail-first, head-last, exactly like env.body in Python; `food`
// is the food cell, or std::nullopt when there is none (the food
// plane then stays empty, as in Python). The age plane carries
// (i + 1) / len(body) on segment i, quantized with
// round-half-to-even on the 1/255 grid, mirroring
// numpy.rint(spatial * 255). One deliberate strengthening over
// the Python encoder, which would wrap or index past the board:
// an empty body, a cell outside the 12x12 board or a heading
// outside 0..3 raises ValueEstimatorError instead of encoding a
// state the estimator was never trained on.
ValueEncoding encode_value_state(const std::vector<Cell>& body,
                                 std::optional<Cell> food,
                                 int heading);

// The frozen estimator as a callable value function over live
// states, from a validated checkpoint. Read-only: it holds the
// frozen weights and no training state, so calling it during
// held-out play cannot change it.
class FrozenValueEstimator {
public:
    // Validates the checkpoint (validate_value_checkpoint) before
    // storing any weight.
    explicit FrozenValueEstimator(ValueCheckpoint checkpoint);

    // The ValueNet forward pass on an encoded state: the raw,
    // unclipped contract-value prediction. Convolutions are 3x3
    // with unit padding and ReLU, then adaptive average pooling
    // to pool_size x pool_size, the heading one-hot concatenated,
    // and a two-layer head to one value, mirroring
    // narcade.value_estimator.ValueNet.forward.
    double forward(const ValueEncoding& input) const;

    // Port of FrozenValueEstimator.__call__: the board must be
    // 12x12, a won board (no food) is worth exactly 0, and the
    // prediction is clipped to the contract range. A non-finite
    // prediction raises ValueEstimatorError.
    double operator()(const std::vector<Cell>& body,
                      std::optional<Cell> food, int heading,
                      int width, int height) const;

    // The value-function signature the native value-guided
    // players take (value_search.hpp ValueFunction), so the
    // estimator plugs into ValueOnlyPlayer and HybridPlayer with
    // no Python call per leaf. Walls are accepted and ignored,
    // exactly as the Python callable ignores them: the estimator
    // was trained on the open board.
    double operator()(const std::vector<Cell>& body, Cell food,
                      int heading, const MctsWalls& walls, int width,
                      int height) const;

    const std::string& weights_sha256() const {
        return checkpoint_.weights_sha256;
    }
    const ValueCheckpoint& checkpoint() const { return checkpoint_; }

private:
    ValueCheckpoint checkpoint_;
};

}  // namespace narcade

#endif  // NARCADE_VALUE_ESTIMATOR_HPP
