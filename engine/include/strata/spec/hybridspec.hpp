#pragma once
// include/strata/spec/hybridspec.hpp
//
// Throughput-aware dynamic verify-window controller for hybrid GDN-MoE speculative
// decoding (inspired by HybridSpec: Renewal-Reward / Dinkelbach optimization).
//
// Instead of a static cumulative-probability cutoff (--draft-conf), this controller:
//   1. Tracks the non-linear per-width GPU round latency curve T(W) (W = 1..cap),
//      seeded from steady-state startup warm-up runs and refined via outlier-clamped EMA.
//      This captures GDN-MoE expert-union / tile cliffs (e.g., W=6 -> W=7) automatically.
//   2. Online-calibrates DFlash2's raw selector probabilities into empirical conditional
//      acceptance probabilities p_hat(dprob) via 10 smoothed decile buckets.
//   3. Tracks the live workload's EMA throughput R = ema_tok / ema_ms and chooses
//      on every round:
//         W* = argmax_{W in 1..cap} ( E_cal[tokens(W)] - R * T(W) )
//      (Dinkelbach's theorem for maximizing long-run renewal-reward throughput).
//
// Draft policy only: target greedy/sampling verification is untouched, so greedy outputs
// remain bit-for-bit identical to stock Strata.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::spec {

class HybridSpecController {
public:
    static constexpr int kMaxW = 16;
    static constexpr int kBins = 10;

    HybridSpecController() { reset(); }

    void reset() {
        // Monotonic fallback latency curve (overwritten by real GPU warm-up timings).
        for (int w = 1; w <= kMaxW; ++w) {
            t_ms_[w] = 8.0 + 1.15 * (double) (w - 1);
            t_n_[w] = 0;
        }
        // Gentle Beta prior centered slightly below diagonal (reflecting typical DFlash2
        // slight overconfidence below 0.85 and strong precision >= 0.90), weight = 10.
        static constexpr double kPriorP[kBins] = {
            0.03, 0.08, 0.18, 0.27, 0.37, 0.48, 0.57, 0.67, 0.78, 0.94
        };
        static constexpr double kPriorW = 10.0;
        for (int b = 0; b < kBins; ++b) {
            bin_acc_[b] = kPriorP[b] * kPriorW;
            bin_tot_[b] = kPriorW;
        }
        ema_tok_ = 2.30;
        ema_ms_ = 10.70;
        draft_overhead_ms_ = 0.0;
        total_rounds_ = 0;
        w_hist_.fill(0);
    }

    /// Seed T(w) from a steady-state post-capture GPU warm-up run of width w.
    void seed_width(int w, double ms) {
        if (w < 1 || w > kMaxW || !std::isfinite(ms) || ms <= 0.1 || ms > 500.0) return;
        t_ms_[w] = ms;
        t_n_[w] = 1;
        enforce_monotone();
    }

    /// Add measured DFlash2 draft pass overhead (included in non-W=1 or all steady rounds).
    void set_draft_overhead(double ms) {
        if (std::isfinite(ms) && ms >= 0.0 && ms < 50.0) draft_overhead_ms_ = ms;
    }

    /// Interpolated empirical conditional acceptance probability for raw dprob in [0, 1].
    double calibrated_prob(double raw_p) const {
        const double p = std::clamp(raw_p, 0.0, 0.9999);
        const double x = p * (double) kBins - 0.5;
        const int i0 = std::clamp((int) std::floor(x), 0, kBins - 2);
        const double frac = std::clamp(x - (double) i0, 0.0, 1.0);
        const double p0 = bin_acc_[i0] / std::max(1.0, bin_tot_[i0]);
        const double p1 = bin_acc_[i0 + 1] / std::max(1.0, bin_tot_[i0 + 1]);
        return std::clamp(p0 * (1.0 - frac) + p1 * frac, 0.005, 0.995);
    }

    /// Choose verify width W* in [1, cap] maximizing E_cal[tokens(W)] - R * T(W).
    int choose(const float* dprob, int cap) const {
        if (dprob == nullptr || cap <= 1) return 1;
        const int max_w = std::min(cap, kMaxW);
        // Running throughput R in tokens / ms (clamped to sane range to avoid startup oscillation).
        const double R = std::clamp(ema_tok_ / std::max(1.0, ema_ms_), 0.02, 2.0);

        int best_w = 1;
        double best_score = 1.0 - R * t_ms_[1];
        double e_tok = 1.0;
        double chain = 1.0;

        for (int w = 2; w <= max_w; ++w) {
            const double pk = calibrated_prob((double) dprob[w - 2]);
            chain *= pk;
            e_tok += chain;
            const double score = e_tok - R * t_ms_[w];
            if (score > best_score) {
                best_score = score;
                best_w = w;
            }
        }
        return best_w;
    }

    /// Update per-width latency T(W), empirical probability calibration, and live R after a round.
    void observe(int w, int accepted, const float* dprob, double round_ms) {
        if (w < 1 || w > kMaxW) return;
        ++total_rounds_;
        ++w_hist_[w];

        // 1. Update T(w) with outlier clamping (ignore GC/OS spikes > 2.0x current estimate).
        if (std::isfinite(round_ms) && round_ms > 0.2 && round_ms < 250.0) {
            if (t_n_[w] == 0) {
                t_ms_[w] = round_ms;
                t_n_[w] = 1;
            } else if (round_ms <= 2.2 * t_ms_[w] && round_ms >= 0.45 * t_ms_[w]) {
                const double alpha = t_n_[w] < 16 ? 0.15 : 0.06;
                t_ms_[w] = (1.0 - alpha) * t_ms_[w] + alpha * round_ms;
                ++t_n_[w];
            }
            enforce_monotone();

            // 2. Update live workload throughput R = ema_tok / ema_ms (adapts across code/prose/reasoning).
            const double r_alpha = 0.04;
            ema_tok_ = (1.0 - r_alpha) * ema_tok_ + r_alpha * (double) (accepted + 1);
            ema_ms_ = (1.0 - r_alpha) * ema_ms_ + r_alpha * std::min(round_ms, 2.2 * t_ms_[w]);
        }

        // 3. Update conditional acceptance calibration for every draft position reached.
        if (dprob != nullptr && w >= 2) {
            const int n_drafts = w - 1;
            const int reached = std::min(accepted + 1, n_drafts);
            for (int j = 0; j < reached; ++j) {
                const int b = std::clamp((int) (std::clamp((double) dprob[j], 0.0, 0.9999) * kBins), 0, kBins - 1);
                // Mild exponential decay so calibration adapts smoothly if workload changes.
                constexpr double kMaxWeight = 400.0;
                if (bin_tot_[b] >= kMaxWeight) {
                    bin_acc_[b] *= 0.98;
                    bin_tot_[b] *= 0.98;
                }
                bin_tot_[b] += 1.0;
                if (j < accepted) bin_acc_[b] += 1.0;
            }
        }
    }

    double t_ms(int w) const { return (w >= 1 && w <= kMaxW) ? t_ms_[w] : 0.0; }
    double rate_tps() const { return 1000.0 * ema_tok_ / std::max(1.0, ema_ms_); }

    void log_summary(int cap) const {
        const int max_w = std::min(cap, kMaxW);
        std::fprintf(stderr, "strata hybridspec: rounds=%lld R=%.1f tok/s T_ms=[",
                     (long long) total_rounds_, rate_tps());
        for (int w = 1; w <= max_w; ++w)
            std::fprintf(stderr, "%s%d:%.2f", w == 1 ? "" : " ", w, t_ms_[w]);
        std::fprintf(stderr, "] hist=[");
        bool first = true;
        for (int w = 1; w <= max_w; ++w) {
            if (w_hist_[w] > 0) {
                std::fprintf(stderr, "%s%d:%lld", first ? "" : " ", w, (long long) w_hist_[w]);
                first = false;
            }
        }
        std::fprintf(stderr, "]\n");
    }

private:
    void enforce_monotone() {
        for (int w = 2; w <= kMaxW; ++w) {
            if (t_ms_[w] < t_ms_[w - 1]) t_ms_[w] = t_ms_[w - 1];
        }
    }

    std::array<double, kMaxW + 1> t_ms_{};
    std::array<int, kMaxW + 1> t_n_{};
    std::array<double, kBins> bin_acc_{};
    std::array<double, kBins> bin_tot_{};
    std::array<int64_t, kMaxW + 1> w_hist_{};
    double ema_tok_ = 2.3;
    double ema_ms_ = 10.7;
    double draft_overhead_ms_ = 0.0;
    int64_t total_rounds_ = 0;
};

inline bool hybridspec_env_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HYBRIDSPEC");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

inline bool hybridspec_log_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HYBRIDSPEC_LOG");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

}  // namespace strata::spec
