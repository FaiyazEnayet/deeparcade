#include "narcade/feature_bank.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "narcade/diagnostics.hpp"

namespace narcade {

namespace {

constexpr std::array<int, 4> kDirR = {-1, 0, 1, 0};
constexpr std::array<int, 4> kDirC = {0, 1, 0, -1};

int ray_wall_distance(Cell head, int dir, int width, int height) {
    int r = head.r;
    int c = head.c;
    int dist = 0;
    while (true) {
        r += kDirR[dir];
        c += kDirC[dir];
        if (r < 0 || r >= height || c < 0 || c >= width) break;
        ++dist;
    }
    return dist;
}

std::string fmt_r(double v, int prec = 4) {
    if (!std::isfinite(v)) return "0";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

}  // namespace

DecodedTabularState decode_tabular_state(int state_id) {
    if (state_id < 0 || state_id >= 32) {
        throw std::invalid_argument("tabular state_id must be in [0, 31]");
    }
    DecodedTabularState d;
    d.state_id = state_id;
    d.danger_straight = (state_id & 1) != 0;
    d.danger_left = (state_id & 2) != 0;
    d.danger_right = (state_id & 4) != 0;
    d.food_left = (state_id & 8) != 0;
    d.food_right = (state_id & 16) != 0;
    d.food_ahead = !d.food_left && !d.food_right;
    return d;
}

std::string describe_tabular_state(int state_id) {
    const auto d = decode_tabular_state(state_id);
    std::ostringstream out;
    out << "s=" << state_id << " danger[S=" << d.danger_straight
        << ",L=" << d.danger_left << ",R=" << d.danger_right << "]"
        << " food[L=" << d.food_left << ",R=" << d.food_right << "]";
    return out.str();
}

std::array<float, kFeatureVectorDim> extract_feature_vector(
    const SnakeEnv& env) {
    std::array<float, kFeatureVectorDim> f{};
    if (env.body().empty() || env.width() <= 0 || env.height() <= 0) return f;

    const int w = env.width();
    const int h = env.height();
    const int area = w * h;
    const float max_side = static_cast<float>(std::max(1, std::max(w, h) - 1));
    const float max_manhattan = static_cast<float>(std::max(1, w + h - 2));

    const auto reach = analyze_reachability(env);
    const Cell head = env.body().back();
    const int hdg = env.heading();

    f[0] = reach.straight_space == 0 ? 1.0f : 0.0f;
    f[1] = reach.left_space == 0 ? 1.0f : 0.0f;
    f[2] = reach.right_space == 0 ? 1.0f : 0.0f;

    const int d_ahead = hdg;
    const int d_left = (hdg + 3) % 4;
    const int d_right = (hdg + 1) % 4;
    const int d_behind = (hdg + 2) % 4;

    if (hdg >= 0 && hdg < 4) {
        f[6 + hdg] = 1.0f;
    }

    f[10] = static_cast<float>(ray_wall_distance(head, d_ahead, w, h)) / max_side;
    f[11] = static_cast<float>(ray_wall_distance(head, d_left, w, h)) / max_side;
    f[12] = static_cast<float>(ray_wall_distance(head, d_right, w, h)) / max_side;
    f[13] = static_cast<float>(ray_wall_distance(head, d_behind, w, h)) / max_side;

    const float free_denom = static_cast<float>(std::max(1, reach.free_cells));
    f[14] = static_cast<float>(reach.straight_space) / free_denom;
    f[15] = static_cast<float>(reach.left_space) / free_denom;
    f[16] = static_cast<float>(reach.right_space) / free_denom;

    if (env.food().has_value()) {
        const Cell food = *env.food();
        const int dr = food.r - head.r;
        const int dc = food.c - head.c;
        const int forward = dr * kDirR[d_ahead] + dc * kDirC[d_ahead];
        const int right = dr * kDirR[d_right] + dc * kDirC[d_right];
        f[3] = forward > 0 ? 1.0f : 0.0f;
        f[4] = right < 0 ? 1.0f : 0.0f;
        f[5] = right > 0 ? 1.0f : 0.0f;
        f[17] = static_cast<float>(manhattan_distance(head, food)) / max_manhattan;
        f[22] = static_cast<float>(forward) / max_side;
        f[23] = static_cast<float>(right) / max_side;
    }

    f[18] = static_cast<float>(env.body().size()) /
            static_cast<float>(std::max(1, area));
    f[19] = reach.tail_reachable ? 1.0f : 0.0f;
    f[20] = reach.food_reachable ? 1.0f : 0.0f;
    f[21] = static_cast<float>(reach.safe_action_count) / 3.0f;
    return f;
}

// ---- WelfordNormalizer -------------------------------------------------

WelfordNormalizer::WelfordNormalizer(std::size_t dim)
    : dim_(dim), mean_(dim, 0.0), m2_(dim, 0.0) {
    if (dim == 0) {
        throw std::invalid_argument("WelfordNormalizer dim must be > 0");
    }
}

void WelfordNormalizer::reset() {
    count_ = 0;
    std::fill(mean_.begin(), mean_.end(), 0.0);
    std::fill(m2_.begin(), m2_.end(), 0.0);
}

void WelfordNormalizer::update(const std::vector<double>& x) {
    if (x.size() != dim_) {
        throw std::invalid_argument("WelfordNormalizer dimension mismatch");
    }
    ++count_;
    const double n = static_cast<double>(count_);
    for (std::size_t i = 0; i < dim_; ++i) {
        const double delta = x[i] - mean_[i];
        mean_[i] += delta / n;
        const double delta2 = x[i] - mean_[i];
        m2_[i] += delta * delta2;
    }
}

std::vector<double> WelfordNormalizer::variance() const {
    std::vector<double> v(dim_, 0.0);
    if (count_ < 2) return v;
    const double denom = static_cast<double>(count_ - 1);
    for (std::size_t i = 0; i < dim_; ++i) v[i] = m2_[i] / denom;
    return v;
}

std::vector<double> WelfordNormalizer::stddev() const {
    auto v = variance();
    for (double& x : v) x = std::sqrt(std::max(0.0, x));
    return v;
}

std::vector<double> WelfordNormalizer::normalize(
    const std::vector<double>& x) const {
    if (x.size() != dim_) {
        throw std::invalid_argument("WelfordNormalizer dimension mismatch");
    }
    const auto sd = stddev();
    std::vector<double> out(dim_, 0.0);
    for (std::size_t i = 0; i < dim_; ++i) {
        out[i] = sd[i] > 1e-12 ? (x[i] - mean_[i]) / sd[i] : 0.0;
    }
    return out;
}

// ---- EmpiricalMdpStats -------------------------------------------------

EmpiricalMdpStats::EmpiricalMdpStats() { reset(); }

void EmpiricalMdpStats::reset() {
    sa_counts_.fill(0);
    term_counts_.fill(0);
    reward_sums_.fill(0.0);
    sas_counts_.fill(0);
    total_transitions_ = 0;
}

void EmpiricalMdpStats::observe(int s, int a, double r, int s_next, bool done) {
    if (s < 0 || s >= 32 || s_next < 0 || s_next >= 32 || a < 0 || a >= 3) {
        throw std::invalid_argument("MDP state or action out of range");
    }
    const std::size_t sa = static_cast<std::size_t>(s * 3 + a);
    const std::size_t sas = static_cast<std::size_t>((s * 3 + a) * 32 + s_next);
    sa_counts_[sa] += 1;
    reward_sums_[sa] += r;
    if (done) term_counts_[sa] += 1;
    sas_counts_[sas] += 1;
    ++total_transitions_;
}

std::int64_t EmpiricalMdpStats::visit_count(int s, int a) const {
    return sa_counts_[static_cast<std::size_t>(s * 3 + a)];
}

double EmpiricalMdpStats::mean_reward(int s, int a) const {
    const std::size_t sa = static_cast<std::size_t>(s * 3 + a);
    return sa_counts_[sa] > 0
               ? reward_sums_[sa] / static_cast<double>(sa_counts_[sa])
               : 0.0;
}

double EmpiricalMdpStats::terminal_prob(int s, int a) const {
    const std::size_t sa = static_cast<std::size_t>(s * 3 + a);
    return sa_counts_[sa] > 0
               ? static_cast<double>(term_counts_[sa]) /
                     static_cast<double>(sa_counts_[sa])
               : 0.0;
}

double EmpiricalMdpStats::transition_prob(int s, int a, int s_next) const {
    const std::size_t sa = static_cast<std::size_t>(s * 3 + a);
    const std::size_t sas = static_cast<std::size_t>((s * 3 + a) * 32 + s_next);
    return sa_counts_[sa] > 0
               ? static_cast<double>(sas_counts_[sas]) /
                     static_cast<double>(sa_counts_[sa])
               : 0.0;
}

int EmpiricalMdpStats::visited_pairs() const {
    int count = 0;
    for (std::int64_t c : sa_counts_) {
        if (c > 0) ++count;
    }
    return count;
}

std::string EmpiricalMdpStats::to_json() const {
    JsonWriter jw(true, 2);
    jw.begin_object()
        .kv_int("total_transitions", total_transitions_)
        .kv_int("visited_state_action_pairs", visited_pairs());
    jw.key("pairs").begin_array();
    for (int s = 0; s < 32; ++s) {
        for (int a = 0; a < 3; ++a) {
            const auto c = visit_count(s, a);
            if (c == 0) continue;
            jw.begin_object()
                .kv_int("state", s)
                .kv_int("action", a)
                .kv_int("visits", c)
                .kv_double("mean_reward", mean_reward(s, a), 4)
                .kv_double("terminal_prob", terminal_prob(s, a), 4)
                .end_object();
        }
    }
    jw.end_array().end_object();
    return jw.str();
}

std::string EmpiricalMdpStats::to_csv() const {
    CsvWriter cw;
    cw.header({"state", "action", "visits", "mean_reward", "terminal_prob"});
    for (int s = 0; s < 32; ++s) {
        for (int a = 0; a < 3; ++a) {
            const auto c = visit_count(s, a);
            if (c == 0) continue;
            cw.row({std::to_string(s), std::to_string(a), std::to_string(c),
                    fmt_r(mean_reward(s, a), 4),
                    fmt_r(terminal_prob(s, a), 4)});
        }
    }
    return cw.str();
}

}  // namespace narcade
