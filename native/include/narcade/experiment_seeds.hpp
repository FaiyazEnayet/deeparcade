// Hard split registry and RNG lifecycle: a C++20 port of
// src/narcade/experiment_seeds.py (the semantics authority,
// Stage 3 P0-06), minus the JSON manifest file IO, which stays with
// the Python owners of runs/splits_manifest.json.
//
// Every episode gets an immutable episode identity and an
// environment key sampled from a named disjoint namespace. Keys are
// derived, never drawn from a shared stream, so no two namespaces
// can intersect and no episode can inherit unknown RNG state from
// an earlier episode.
//
// Namespaces and their protocol (enforced by check_split_use):
// - "train": training only.
// - "validation": development tuning reads validation only.
// - "test": final evaluation only. The test split is
//   write-protected as a protocol: it is sealed from optimization,
//   not from the user. Nothing here hides test data; the seal is
//   the rule that tuning must never read it, enforced by raising
//   instead of silently allowing it.
//
// Derivation: derive_key hashes "deeparcade-v1:<namespace>:<index>:
// <domain>" with SHA-256 and takes the first 8 bytes as an unsigned
// big-endian integer. The namespace and the domain ("env" vs
// "policy") are part of the hashed input, so keys from different
// namespaces or domains are disjoint by construction, not by hoping
// two ranges do not overlap. The SHA-256 below is a self-contained
// FIPS 180-4 implementation, so a native runner derives exactly the
// keys the Python registry derives, with no crypto dependency.
//
// Legacy conventions, kept for the historical record: train.py
// numbers training episodes from 1, so with its defaults (seed 7,
// 30000 episodes) it uses environment seeds 8..30007, and
// scripts/evaluate.py uses independent seeds 5000..5499 by default,
// inside the legacy training range. Those old results carry
// training-seed overlap and must not be compared with keyed
// episodes; the helpers below name the legacy ranges so native code
// can reason about them without changing any past value.
//
// Parity is gated on native/tests/experiment_seeds_unit_test.cpp,
// whose expected keys come from the Python reference across all
// three namespaces and both domains. Python integers do not
// overflow; a native range whose end would leave the int64 domain
// (episode keys, legacy seed ranges, split allocations, the legacy
// training key) raises std::invalid_argument instead of invoking
// signed-overflow undefined behavior.
#ifndef NARCADE_EXPERIMENT_SEEDS_HPP
#define NARCADE_EXPERIMENT_SEEDS_HPP

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace narcade {

// SHA-256 digest (FIPS 180-4) of a byte string. Exposed because
// key derivation is defined in terms of it and native callers
// verifying manifests or artifacts need the same primitive.
std::array<std::uint8_t, 32> sha256(std::string_view input);

// The split namespaces and key domains, in Python's order.
const std::vector<std::string>& split_namespaces();
const std::vector<std::string>& key_domains();

// Deterministic RNG key for one (namespace, index, domain) triple.
// Domain separation is in the hashed input: "env" keys and "policy"
// keys for the same episode can never coincide, and neither can
// keys from two namespaces. Throws std::invalid_argument for an
// unknown namespace or domain or a negative index, as Python does.
std::uint64_t derive_key(const std::string& split_namespace,
                         std::int64_t index,
                         const std::string& domain);

// Immutable identity of one episode: its namespace, index, and the
// two independent RNG keys (environment stream, policy stream).
struct EpisodeKey {
    std::string split_namespace;
    std::int64_t index = 0;
    std::uint64_t env_key = 0;
    std::uint64_t policy_key = 0;

    std::string label() const {
        return split_namespace + ":" + std::to_string(index);
    }
    bool operator==(const EpisodeKey& other) const {
        return split_namespace == other.split_namespace &&
               index == other.index && env_key == other.env_key &&
               policy_key == other.policy_key;
    }
};

// `count` episode keys starting at `start` in `split_namespace`.
// Throws std::invalid_argument for a negative count, a negative
// start with count > 0, or a range ending past INT64_MAX.
std::vector<EpisodeKey> episode_keys(const std::string& split_namespace,
                                     std::int64_t start,
                                     std::int64_t count);

// Legacy training environment seed, centralized without changing
// it: base_seed + episode_index, episodes numbered from 1. Throws
// std::invalid_argument if the sum leaves the int64 range.
std::int64_t training_env_key(std::int64_t base_seed,
                              std::int64_t episode_index);

// Environment seed range of train.py at the given defaults:
// episodes numbered from 1, so seed + 1 through seed + episodes.
// Throws std::invalid_argument if either end leaves int64.
std::pair<std::int64_t, std::int64_t> legacy_training_seed_range(
    std::int64_t seed = 7, std::int64_t episodes = 30000);

// Independent evaluation seed range of scripts/evaluate.py: 5000
// through 5000 + n - 1. Throws std::invalid_argument if the end
// leaves the int64 range.
std::pair<std::int64_t, std::int64_t> legacy_eval_seed_range(
    std::int64_t n = 500);

// Protocol gate: tuning reads validation only, final reads test
// only, training reads train only. Any other pairing throws
// std::invalid_argument instead of silently letting tuning touch
// the test split.
void check_split_use(const std::string& split_namespace,
                     const std::string& purpose);

// One recorded index allocation: `count` indices from `start`
// inside one namespace, owned by one study.
struct SplitAllocation {
    std::string study;
    std::string split_namespace;
    std::int64_t start = 0;
    std::int64_t count = 0;
};

// Index allocations per study, so a new study can prove its ranges
// are fresh instead of re-reading episodes an earlier study already
// used for selection or final evaluation. Training episodes are not
// allocated here. Same table, same order as Python.
const std::vector<SplitAllocation>& split_allocations();

// Refuse an index range that overlaps another study's allocation in
// the same namespace. A study may re-check its own recorded range;
// anything else that intersects a recorded range throws, so
// final-test episodes are never silently re-read as fresh. A range
// ending past INT64_MAX throws std::invalid_argument as well.
void check_split_allocation(const std::string& split_namespace,
                            std::int64_t start, std::int64_t count,
                            const std::string& study);

}  // namespace narcade

#endif  // NARCADE_EXPERIMENT_SEEDS_HPP
