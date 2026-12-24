// experiment_seeds.cpp: C++20 port of
// src/narcade/experiment_seeds.py (manifest file IO excluded; see
// the header). The Python module is the semantics authority,
// including error cases and the allocation table.
#include "narcade/experiment_seeds.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace narcade {
namespace {

// SHA-256 round constants: the fractional parts of the cube roots
// of the first 64 primes (FIPS 180-4 section 4.2.2).
constexpr std::array<std::uint32_t, 64> kRoundConstants = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

std::uint32_t rotate_right(std::uint32_t value, int bits) {
    return (value >> bits) | (value << (32 - bits));
}


// Checked int64 addition for the range arithmetic below. Python
// integers do not overflow, so a range whose end leaves the int64
// domain has no native counterpart: refuse it with
// std::invalid_argument instead of invoking signed-overflow
// undefined behavior on start + count - 1 and its siblings.
std::int64_t checked_add(std::int64_t lhs, std::int64_t rhs,
                         const char* what) {
    constexpr std::int64_t kMax =
        std::numeric_limits<std::int64_t>::max();
    constexpr std::int64_t kMin =
        std::numeric_limits<std::int64_t>::min();
    if ((rhs > 0 && lhs > kMax - rhs) ||
        (rhs < 0 && lhs < kMin - rhs)) {
        throw std::invalid_argument(
            std::string(what) + " leaves the int64 range: " +
            std::to_string(lhs) + " + " + std::to_string(rhs));
    }
    return lhs + rhs;
}

// Inclusive end of a `count`-long range starting at `start`
// (count > 0), checked: start + count - 1 without overflow.
std::int64_t checked_range_end(std::int64_t start,
                               std::int64_t count, const char* what) {
    return checked_add(start, count - 1, what);
}

bool is_namespace(const std::string& name) {
    const auto& namespaces = split_namespaces();
    return std::find(namespaces.begin(), namespaces.end(), name) !=
           namespaces.end();
}

bool is_domain(const std::string& name) {
    const auto& domains = key_domains();
    return std::find(domains.begin(), domains.end(), name) !=
           domains.end();
}

}  // namespace

std::array<std::uint8_t, 32> sha256(std::string_view input) {
    // Initial hash values: fractional parts of the square roots of
    // the first 8 primes (FIPS 180-4 section 5.3.3).
    std::array<std::uint32_t, 8> state = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

    // Padding: append 0x80, zeros, then the 64-bit big-endian bit
    // length, to a multiple of 64 bytes (section 5.1.1).
    std::vector<std::uint8_t> message(input.begin(), input.end());
    const std::uint64_t bit_length =
        static_cast<std::uint64_t>(input.size()) * 8u;
    message.push_back(0x80u);
    while (message.size() % 64 != 56) {
        message.push_back(0u);
    }
    for (int shift = 56; shift >= 0; shift -= 8) {
        message.push_back(
            static_cast<std::uint8_t>(bit_length >> shift));
    }

    std::array<std::uint32_t, 64> schedule{};
    for (std::size_t block = 0; block < message.size(); block += 64) {
        for (int i = 0; i < 16; ++i) {
            const std::size_t at = block + static_cast<std::size_t>(4 * i);
            schedule[static_cast<std::size_t>(i)] =
                (static_cast<std::uint32_t>(message[at]) << 24) |
                (static_cast<std::uint32_t>(message[at + 1]) << 16) |
                (static_cast<std::uint32_t>(message[at + 2]) << 8) |
                static_cast<std::uint32_t>(message[at + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t w15 =
                schedule[static_cast<std::size_t>(i - 15)];
            const std::uint32_t w2 =
                schedule[static_cast<std::size_t>(i - 2)];
            const std::uint32_t s0 = rotate_right(w15, 7) ^
                                     rotate_right(w15, 18) ^
                                     (w15 >> 3);
            const std::uint32_t s1 = rotate_right(w2, 17) ^
                                     rotate_right(w2, 19) ^ (w2 >> 10);
            schedule[static_cast<std::size_t>(i)] =
                schedule[static_cast<std::size_t>(i - 16)] + s0 +
                schedule[static_cast<std::size_t>(i - 7)] + s1;
        }
        std::array<std::uint32_t, 8> work = state;
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t big_s1 = rotate_right(work[4], 6) ^
                                         rotate_right(work[4], 11) ^
                                         rotate_right(work[4], 25);
            const std::uint32_t choose =
                (work[4] & work[5]) ^ (~work[4] & work[6]);
            const std::uint32_t temp1 =
                work[7] + big_s1 + choose +
                kRoundConstants[static_cast<std::size_t>(i)] +
                schedule[static_cast<std::size_t>(i)];
            const std::uint32_t big_s0 = rotate_right(work[0], 2) ^
                                         rotate_right(work[0], 13) ^
                                         rotate_right(work[0], 22);
            const std::uint32_t majority =
                (work[0] & work[1]) ^ (work[0] & work[2]) ^
                (work[1] & work[2]);
            const std::uint32_t temp2 = big_s0 + majority;
            work[7] = work[6];
            work[6] = work[5];
            work[5] = work[4];
            work[4] = work[3] + temp1;
            work[3] = work[2];
            work[2] = work[1];
            work[1] = work[0];
            work[0] = temp1 + temp2;
        }
        for (int i = 0; i < 8; ++i) {
            state[static_cast<std::size_t>(i)] +=
                work[static_cast<std::size_t>(i)];
        }
    }

    std::array<std::uint8_t, 32> digest{};
    for (int i = 0; i < 8; ++i) {
        for (int byte = 0; byte < 4; ++byte) {
            digest[static_cast<std::size_t>(4 * i + byte)] =
                static_cast<std::uint8_t>(
                    state[static_cast<std::size_t>(i)] >>
                    (24 - 8 * byte));
        }
    }
    return digest;
}

const std::vector<std::string>& split_namespaces() {
    static const std::vector<std::string> namespaces = {
        "train", "validation", "test"};
    return namespaces;
}

const std::vector<std::string>& key_domains() {
    static const std::vector<std::string> domains = {"env", "policy"};
    return domains;
}

std::uint64_t derive_key(const std::string& split_namespace,
                         std::int64_t index,
                         const std::string& domain) {
    if (!is_namespace(split_namespace)) {
        throw std::invalid_argument("unknown split namespace '" +
                                    split_namespace + "'");
    }
    if (!is_domain(domain)) {
        throw std::invalid_argument("unknown key domain '" + domain +
                                    "'");
    }
    if (index < 0) {
        throw std::invalid_argument(
            "episode index must be a non-negative int, got " +
            std::to_string(index));
    }
    const std::string payload = "deeparcade-v1:" + split_namespace +
                                ":" + std::to_string(index) + ":" +
                                domain;
    const auto digest = sha256(payload);
    std::uint64_t key = 0;
    for (int i = 0; i < 8; ++i) {
        key = (key << 8) | digest[static_cast<std::size_t>(i)];
    }
    return key;
}

std::vector<EpisodeKey> episode_keys(
    const std::string& split_namespace, std::int64_t start,
    std::int64_t count) {
    if (!is_namespace(split_namespace)) {
        throw std::invalid_argument("unknown split namespace '" +
                                    split_namespace + "'");
    }
    if (count < 0) {
        throw std::invalid_argument(
            "episode count must be non-negative, got " +
            std::to_string(count));
    }
    if (count == 0) {
        return {};
    }
    if (start < 0) {
        // derive_key refuses the first index, as Python does.
        throw std::invalid_argument(
            "episode index must be a non-negative int, got " +
            std::to_string(start));
    }
    // The last index must stay inside int64; checking it up front
    // also keeps the loop bound and the reserve below honest.
    (void)checked_range_end(start, count, "episode key range");
    std::vector<EpisodeKey> keys;
    keys.reserve(static_cast<std::size_t>(count));
    for (std::int64_t offset = 0; offset < count; ++offset) {
        const std::int64_t i = start + offset;
        keys.push_back(EpisodeKey{split_namespace, i,
                                  derive_key(split_namespace, i, "env"),
                                  derive_key(split_namespace, i,
                                             "policy")});
    }
    return keys;
}

std::int64_t training_env_key(std::int64_t base_seed,
                              std::int64_t episode_index) {
    return checked_add(base_seed, episode_index, "training env key");
}

std::pair<std::int64_t, std::int64_t> legacy_training_seed_range(
    std::int64_t seed, std::int64_t episodes) {
    return {checked_add(seed, 1, "legacy training seed range"),
            checked_add(seed, episodes,
                        "legacy training seed range")};
}

std::pair<std::int64_t, std::int64_t> legacy_eval_seed_range(
    std::int64_t n) {
    // 5000 + n - 1, associated so the checked addition is the only
    // arithmetic that can leave the int64 range.
    return {5000, checked_add(4999, n, "legacy eval seed range")};
}

void check_split_use(const std::string& split_namespace,
                     const std::string& purpose) {
    std::string allowed;
    if (purpose == "training") {
        allowed = "train";
    } else if (purpose == "tuning") {
        allowed = "validation";
    } else if (purpose == "final") {
        allowed = "test";
    } else {
        throw std::invalid_argument("unknown split purpose '" +
                                    purpose + "'");
    }
    if (!is_namespace(split_namespace)) {
        throw std::invalid_argument("unknown split namespace '" +
                                    split_namespace + "'");
    }
    if (split_namespace != allowed) {
        throw std::invalid_argument(
            "split protocol violation: purpose '" + purpose +
            "' may only read the '" + allowed + "' split, not '" +
            split_namespace + "'");
    }
}

const std::vector<SplitAllocation>& split_allocations() {
    static const std::vector<SplitAllocation> allocations = {
        {"DA8", "test", 0, 500},       {"R-09", "validation", 0, 200},
        {"R-09", "test", 500, 200},    {"R-01", "validation", 200, 100},
        {"R-01", "test", 700, 200},    {"R-07", "validation", 300, 6},
        {"DA6", "test", 2000, 200},    {"R-05", "validation", 400, 100},
        {"R-05", "test", 900, 100},    {"R-05-OOD", "validation", 500, 50},
        {"R-02", "validation", 600, 60}, {"R-02", "test", 4000, 60},
        {"R-06", "test", 5000, 100},   {"R-08", "validation", 700, 60},
        {"R-08", "test", 4100, 60},    {"DA5", "validation", 800, 8},
    };
    return allocations;
}

void check_split_allocation(const std::string& split_namespace,
                            std::int64_t start, std::int64_t count,
                            const std::string& study) {
    if (!is_namespace(split_namespace)) {
        throw std::invalid_argument("unknown split namespace '" +
                                    split_namespace + "'");
    }
    if (start < 0 || count <= 0) {
        throw std::invalid_argument(
            "allocation must start at >= 0 with count > 0, got start=" +
            std::to_string(start) +
            " count=" + std::to_string(count));
    }
    const std::int64_t end =
        checked_range_end(start, count, "split allocation range");
    for (const SplitAllocation& alloc : split_allocations()) {
        if (alloc.split_namespace != split_namespace ||
            alloc.study == study) {
            continue;
        }
        const std::int64_t lo = alloc.start;
        const std::int64_t hi = checked_range_end(
            alloc.start, alloc.count, "split allocation range");
        if (start <= hi && lo <= end) {
            throw std::invalid_argument(
                "split allocation overlap: " + study + " " +
                split_namespace + " " + std::to_string(start) + "-" +
                std::to_string(end) + " intersects " + alloc.study +
                " " + split_namespace + " " + std::to_string(lo) +
                "-" + std::to_string(hi));
        }
    }
}

}  // namespace narcade
