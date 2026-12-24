// experiment_seeds_unit_test: parity tests for the native split
// registry (native/src/experiment_seeds.cpp) against the Python
// reference in src/narcade/experiment_seeds.py.
//
// Every expected key below was produced by the Python derive_key
// (SHA-256 of "deeparcade-v1:<namespace>:<index>:<domain>", first 8
// bytes big-endian) across all three namespaces, both domains, and
// indices spanning the recorded allocations. The SHA-256 itself is
// also checked against the FIPS 180-4 "abc" example digest. The
// overflow regressions at the end pin the checked int64 range
// arithmetic: every one of those calls was signed-overflow
// undefined behavior before the checks existed.
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "narcade/experiment_seeds.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cout << "FAIL: " << what << '\n';
        ++failures;
    }
}

template <typename Fn>
void check_throws(Fn&& fn, const std::string& what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, what);
}

void check_key(const std::string& split_namespace, std::int64_t index,
               const std::string& domain, std::uint64_t want) {
    const std::uint64_t got =
        narcade::derive_key(split_namespace, index, domain);
    if (got != want) {
        std::cout << "FAIL: derive_key(" << split_namespace << ", "
                  << index << ", " << domain << "): got " << got
                  << ", want " << want << '\n';
        ++failures;
    }
}

}  // namespace

int main() {
    // FIPS 180-4 example: SHA-256("abc").
    const auto digest = narcade::sha256("abc");
    const std::array<std::uint8_t, 32> want_digest = {
        0xbau, 0x78u, 0x16u, 0xbfu, 0x8fu, 0x01u, 0xcfu, 0xeau,
        0x41u, 0x41u, 0x40u, 0xdeu, 0x5du, 0xaeu, 0x22u, 0x23u,
        0xb0u, 0x03u, 0x61u, 0xa3u, 0x96u, 0x17u, 0x7au, 0x9cu,
        0xb4u, 0x10u, 0xffu, 0x61u, 0xf2u, 0x00u, 0x15u, 0xadu};
    check(digest == want_digest, "sha256 FIPS abc vector");
    // Empty input and a multi-block input (1000 bytes) stay stable
    // across calls and differ from each other.
    check(narcade::sha256("") == narcade::sha256(""),
          "sha256 empty deterministic");
    check(narcade::sha256(std::string(1000, 'a')) !=
              narcade::sha256(std::string(999, 'a')),
          "sha256 multi-block distinguishes length");

    // Derived keys (Python) for every namespace and domain.
    check_key("train", 0, "env", 1954249824366723543ull);
    check_key("train", 0, "policy", 4535589914640840164ull);
    check_key("train", 1, "env", 13491622915868346817ull);
    check_key("train", 1, "policy", 6115947424472859080ull);
    check_key("train", 2, "env", 18040485427453286610ull);
    check_key("train", 2, "policy", 2409848848781647489ull);
    check_key("train", 499, "env", 1329461537723910545ull);
    check_key("train", 5000, "policy", 8451613621619201727ull);
    check_key("validation", 0, "env", 8920476898096851569ull);
    check_key("validation", 0, "policy", 7193228995726497218ull);
    check_key("validation", 1, "env", 18016459083162828426ull);
    check_key("validation", 2, "policy", 49918114539495290ull);
    check_key("validation", 499, "env", 16206202411133337788ull);
    check_key("validation", 5000, "policy", 4066885569620064494ull);
    check_key("test", 0, "env", 3527836880188986150ull);
    check_key("test", 0, "policy", 3379772865564305964ull);
    check_key("test", 1, "env", 7354120546887579229ull);
    check_key("test", 2, "policy", 8734058569459215440ull);
    check_key("test", 499, "env", 3665812567779910209ull);
    check_key("test", 5000, "env", 9383362670111234080ull);

    // Domain and namespace separation at the same index.
    check(narcade::derive_key("test", 7, "env") !=
              narcade::derive_key("test", 7, "policy"),
          "env and policy keys differ");
    check(narcade::derive_key("train", 7, "env") !=
              narcade::derive_key("test", 7, "env"),
          "namespace keys differ");

    // Validation mirrors Python.
    check_throws([] { narcade::derive_key("dev", 0, "env"); },
                 "unknown namespace refused");
    check_throws([] { narcade::derive_key("test", 0, "food"); },
                 "unknown domain refused");
    check_throws([] { narcade::derive_key("test", -1, "env"); },
                 "negative index refused");

    // Episode keys (Python): the DA5 validation block start.
    const auto keys = narcade::episode_keys("validation", 800, 3);
    check(keys.size() == 3u, "episode_keys count");
    check(keys[0].label() == "validation:800", "episode label");
    check(keys[0].env_key == 13008281405756139212ull &&
              keys[0].policy_key == 2363082993443194836ull,
          "episode 800 keys");
    check(keys[1].env_key == 1626857626936469307ull &&
              keys[1].policy_key == 7901527879159702540ull,
          "episode 801 keys");
    check(keys[2].env_key == 77760847636570060ull &&
              keys[2].policy_key == 89019427519244562ull,
          "episode 802 keys");
    check(narcade::episode_keys("test", 0, 0).empty(),
          "zero count is empty");
    check_throws([] { narcade::episode_keys("test", 0, -1); },
                 "negative count refused");

    // Legacy conventions, unchanged values.
    check(narcade::training_env_key(7, 1) == 8, "legacy training key");
    check(narcade::legacy_training_seed_range() ==
              std::pair<std::int64_t, std::int64_t>{8, 30007},
          "legacy training range");
    check(narcade::legacy_eval_seed_range() ==
              std::pair<std::int64_t, std::int64_t>{5000, 5499},
          "legacy eval range");

    // Protocol gate: each purpose reads exactly one split.
    narcade::check_split_use("train", "training");
    narcade::check_split_use("validation", "tuning");
    narcade::check_split_use("test", "final");
    check_throws([] { narcade::check_split_use("test", "tuning"); },
                 "tuning on test refused");
    check_throws(
        [] { narcade::check_split_use("validation", "final"); },
        "final on validation refused");
    check_throws([] { narcade::check_split_use("train", "peek"); },
                 "unknown purpose refused");
    check_throws([] { narcade::check_split_use("dev", "tuning"); },
                 "unknown namespace in gate refused");

    // Allocation table and overlap guard.
    check(narcade::split_allocations().size() == 16u,
          "allocation table size");
    check(narcade::split_allocations().front().study == "DA8" &&
              narcade::split_allocations().back().study == "DA5",
          "allocation table order");
    // A study may re-check its own recorded range.
    narcade::check_split_allocation("validation", 800, 8, "DA5");
    // Fresh ranges pass; overlaps with another study refuse,
    // including a one-index intersection at the boundary.
    narcade::check_split_allocation("test", 10000, 50, "NEW");
    check_throws(
        [] {
            narcade::check_split_allocation("test", 499, 2, "NEW");
        },
        "overlap with DA8 refused");
    check_throws(
        [] {
            narcade::check_split_allocation("validation", 807, 1,
                                            "NEW");
        },
        "boundary overlap with DA5 refused");
    check_throws(
        [] {
            narcade::check_split_allocation("test", -1, 10, "NEW");
        },
        "negative allocation start refused");
    check_throws(
        [] {
            narcade::check_split_allocation("test", 10000, 0, "NEW");
        },
        "zero allocation count refused");


    // Overflow regressions: ranges ending past INT64_MAX (and sums
    // leaving int64 at either end) refuse with
    // std::invalid_argument instead of overflowing. Each call
    // below was signed-overflow UB under UBSan before the checked
    // arithmetic landed.
    constexpr std::int64_t kMax =
        std::numeric_limits<std::int64_t>::max();
    constexpr std::int64_t kMin =
        std::numeric_limits<std::int64_t>::min();
    check_throws(
        [] {
            narcade::check_split_allocation(
                "test", std::numeric_limits<std::int64_t>::max(), 2,
                "NEW");
        },
        "allocation ending past INT64_MAX refused");
    check_throws(
        [] {
            narcade::check_split_allocation(
                "test", std::numeric_limits<std::int64_t>::max() - 4,
                6, "NEW");
        },
        "allocation crossing INT64_MAX refused");
    // The widest allocation that still fits passes the overlap
    // guard (it intersects no recorded range).
    narcade::check_split_allocation("test", kMax - 4, 5, "NEW");
    check_throws(
        [] { narcade::episode_keys("test", kMax, 2); },
        "episode keys ending past INT64_MAX refused");
    check_throws(
        [] { narcade::episode_keys("test", kMax - 1, 3); },
        "episode keys crossing INT64_MAX refused");
    check_throws([] { narcade::episode_keys("test", -1, 1); },
                 "negative episode start refused");
    check(narcade::episode_keys("test", -1, 0).empty(),
          "zero count with negative start is empty");
    // A single key at INT64_MAX itself is in range.
    const auto last_key = narcade::episode_keys("test", kMax, 1);
    check(last_key.size() == 1u && last_key[0].index == kMax,
          "episode key at INT64_MAX");
    check_throws([] { narcade::training_env_key(kMax, 1); },
                 "training key past INT64_MAX refused");
    check_throws([] { narcade::training_env_key(kMin, -1); },
                 "training key past INT64_MIN refused");
    check(narcade::training_env_key(kMax, 0) == kMax,
          "training key at INT64_MAX");
    check_throws(
        [] { narcade::legacy_training_seed_range(kMax, 1); },
        "legacy training range past INT64_MAX refused");
    check_throws(
        [] { narcade::legacy_training_seed_range(7, kMax); },
        "legacy training episodes past INT64_MAX refused");
    check_throws(
        [] { narcade::legacy_training_seed_range(kMin, -1); },
        "legacy training range past INT64_MIN refused");
    check_throws([] { narcade::legacy_eval_seed_range(kMax); },
                 "legacy eval range past INT64_MAX refused");
    check(narcade::legacy_eval_seed_range(kMax - 4999) ==
              std::pair<std::int64_t, std::int64_t>{5000, kMax},
          "legacy eval range ending at INT64_MAX");

    if (failures != 0) {
        std::cout << failures
                  << " experiment seeds parity failure(s)\n";
        return 1;
    }
    std::cout << "experiment seeds parity: all checks passed\n";
    return 0;
}
