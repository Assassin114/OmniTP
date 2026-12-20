// sFNX batched drafts: how a window's rows are shared out among the decoding lanes (src/batch.cpp). Host arithmetic
// only, so tools/batch_plan_test.cpp checks it without a card.
#pragma once

#ifndef FNX_27B
#error "FNX_27B is unset: build through the Makefile (make FNX_MODEL=fnx or 27b)"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace fnx {

// Only sampled MTP continuations use this cutoff; the first draft always goes to verification.
inline bool keep_sampled_draft(bool sampling, float min_p, double probability) {
    return !sampling || min_p == 0.f || probability >= min_p;
}

// a batched window's cost (Q4, lab, 2026-10-25, bdecode with fixed drafts over 1-5 lanes of code1 and edit1): a window
// of one row costs about round_ms; each row more, whichever lane it is, row_lo up to the knee'th row of the window and
// row_hi past it (verify 10.45 ms at 1 row, ~1.5 ms a row to 8 rows, ~1.75-1.9 past: a wide window's rows cost more,
// any lane count); every lane's first draft-layer call call_ms (in the round), each chain draft after a lane's first
// chain_ms (0.59 measured). Each row count more than one among the lanes costs group_ms (the recurrent core runs once
// per count in each of the 36 recurrent layers; plan windows of mixed counts measured ~1.5-2 ms over the rest of this
// model with 2-3 counts). A window whose layout (each lane's rows) has no graph held pays a capture as well (8-11 ms;
// the engine's last_capture_ms)
// The 27B's rows (make FNX_MODEL=27b; s27_run S27_BENCH=1, 2026-10-29): verify 16.1 ms at 1 row, 24.8 at 8 (~1.24 a row),
// 42.8 at 16 (~2.25 a row past 8); its draft-layer calls and groups are Flash-Next's numbers, not measured on it
struct RowCost {
#if FNX_27B
    static constexpr double default_row_lo() { return 1.24; }
    static constexpr double default_row_hi() { return 2.25; }
    double round_ms = 16.5, row_lo = 1.24, row_hi = 2.25, call_ms = 0.7, chain_ms = 0.6, group_ms = 0.8;
#else
    static constexpr double default_row_lo() { return 1.5; }
    static constexpr double default_row_hi() { return 1.8; }
    double round_ms = 10.8, row_lo = 1.5, row_hi = 1.8, call_ms = 0.7, chain_ms = 0.6, group_ms = 0.8;
#endif
    int knee = 8;
    bool online = true;
    double df2_ms = 2.5;
    bool df2_cost_v2 = false;      // FNX_DF2_COST_V2=1: df2_base_ms + (active_lanes - 1) * df2_per_lane_ms
    double df2_base_ms = 2.5;      // 1-lane DFlash2 round cost (ms)
    double df2_per_lane_ms = 0.5;  // marginal DFlash2 cost per additional active lane (> 1)
    bool cold_fit = false;
    int verify_rounds = 0;         // F-11: cold-start rounds with relaxed [0.25x, 4.0x] EMA clamp (first 8 rounds)
    int direct_obs = 0;
    bool in_verify_ = false;
    // F-11: Cold-expert initial slope from live expert residency ratio r and per-slot MiB.
    // Fully resident models (r == 1.0) keep default row_lo/row_hi bit-identically.
    void init_cold(double residency, double slot_mib, int n_layers, int topk, double bw_pcie_mib_per_ms = 12.0) {
        if (!std::isfinite(residency) || !std::isfinite(slot_mib) || !std::isfinite(bw_pcie_mib_per_ms) || bw_pcie_mib_per_ms <= 0.0)
            return;
        const double r = std::clamp(residency, 0.0, 1.0);
        if (r >= 1.0 - 1e-9 || slot_mib <= 0.0 || n_layers <= 0 || topk <= 0) return;
        cold_fit = true;
        const double cold_ms = (1.0 - r) * (double) n_layers * (double) topk * slot_mib / bw_pcie_mib_per_ms;
        row_lo = default_row_lo() + cold_ms;
        row_hi = std::max(default_row_hi(), row_lo);
    }
    // Clamp each sample before the EMA so a single host stall moves the cost by at most 20%
    // in steady state ([0.5x, 2.0x]), while allowing faster convergence ([0.25x, 4.0x]) in the first 8 cold-start rounds.
    void observe(double& cost, double sample, double low, double high) {
        if (!online || !std::isfinite(sample) || sample <= 0.) return;
        const bool cold = cold_fit && (in_verify_ ? verify_rounds < 8 : verify_rounds == 0 && direct_obs < 8);
        const double lo_mul = cold ? 0.25 : 0.5;
        const double hi_mul = cold ? 4.0 : 2.0;
        sample = std::clamp(sample, std::max(low, cost * lo_mul), std::min(high, cost * hi_mul));
        cost += 0.2 * (sample - cost);
        if (cold_fit && !in_verify_ && direct_obs < 8) ++direct_obs;
    }
    double df2_round_ms(int active_lanes) const {
        if (active_lanes <= 0) return 0.0;
        if (!df2_cost_v2) return active_lanes * df2_ms;
        return df2_base_ms + (active_lanes - 1) * df2_per_lane_ms;
    }
    void observe_df2(int active_lanes, double total_ms) {
        if (!online || active_lanes <= 0 || !std::isfinite(total_ms) || total_ms <= 0.) return;
        if (!df2_cost_v2) {
            observe(df2_ms, total_ms / active_lanes, .01, 100.);
            return;
        }
        if (active_lanes == 1) {
            observe(df2_base_ms, total_ms, .01, 100.);
            df2_ms = df2_base_ms;
        } else {
            const double marginal = (total_ms - df2_base_ms) / (active_lanes - 1);
            if (marginal > 0.0) {
                observe(df2_per_lane_ms, marginal, .05, 50.);
            } else {
                observe(df2_base_ms, total_ms, .01, 100.);
                observe(df2_per_lane_ms, .05, .05, 50.);
            }
        }
    }
    std::array<double, 17> window_ms{};
    double verify_est_ms(int rows) const {
        if (rows >= 1 && rows < int(window_ms.size()) && window_ms[rows] > 0.0)
            return window_ms[rows];
        return round_ms + rows_ms(rows);
    }
    void verify(int rows, double ms) {
        if (!online || rows < 1 || rows >= int(window_ms.size()) || !std::isfinite(ms) || ms <= 0.) return;
        struct VerifyGuard {
            RowCost& self;
            explicit VerifyGuard(RowCost& s) : self(s) { self.in_verify_ = true; }
            ~VerifyGuard() {
                self.in_verify_ = false;
                if (self.verify_rounds < 1000000) ++self.verify_rounds;
            }
        } guard(*this);
        double& observed = window_ms[rows];
        if (!observed) observed = round_ms + rows_ms(rows);
        observe(observed, ms, .01, cold_fit ? 4000. : 1050.);
        const double slope_cap = cold_fit ? 150. : 50.;
        if (rows == 1) {
            observe(round_ms, ms, .1, 250.);
            return;
        }
        // Multi-lane batches rarely run T=1. Fit intercept and slope from any two distinct observed widths,
        // preferring a pair within [2, knee] when available and otherwise falling back to cross-knee or >knee pairs.
        if (!window_ms[1] && (cold_fit || rows <= knee)) {
            int other = 0;
            if (rows <= knee) {
                for (int t = 2; t <= knee && t < int(window_ms.size()); ++t)
                    if (t != rows && window_ms[t] && (!other || std::abs(t - rows) > std::abs(other - rows))) other = t;
                if (other) {
                    observe(row_lo, (observed - window_ms[other]) / (rows - other), .01, slope_cap);
                    observe(round_ms, observed - (rows - 1) * row_lo, .1, 250.);
                    return;
                }
            }
            if (cold_fit) {
                for (int t = 2; t < int(window_ms.size()); ++t)
                    if (t != rows && window_ms[t] && (!other || std::abs(t - rows) > std::abs(other - rows))) other = t;
            }
            if (other) {
                const double slope = (observed - window_ms[other]) / (double) (rows - other);
                if (rows > knee && other > knee) {
                    observe(row_hi, slope, .01, slope_cap);
                    bool any_lo = false;
                    for (int t = 2; t <= knee && t < int(window_ms.size()); ++t)
                        if (window_ms[t] > 0.0) { any_lo = true; break; }
                    if (!any_lo) observe(row_lo, slope, .01, slope_cap);
                    observe(round_ms, observed - (knee - 1) * row_lo - (rows - knee) * row_hi, .1, 250.);
                } else {
                    observe(row_lo, slope, .01, slope_cap);
                    observe(row_hi, slope, .01, slope_cap);
                    const int lo_t = std::min(rows, other);
                    const double lo_ms = lo_t == rows ? observed : window_ms[other];
                    observe(round_ms, lo_ms - (lo_t - 1) * row_lo, .1, 250.);
                }
                return;
            }
        }
        if (rows <= knee) observe(row_lo, (ms - round_ms) / (rows - 1), .01, slope_cap);
        else observe(row_hi, (ms - round_ms - row_lo * (knee - 1)) / (rows - knee), .01, slope_cap);
    }
    double row(int t) const { return t <= knee ? row_lo : row_hi; }   // the window's t'th row (t >= 2)
    double rows_ms(int T) const {   // rows 2 .. T
        double ms = 0.0;
        for (int t = 2; t <= T; ++t) ms += row(t);
        return ms;
    }
};

// F-11: Back off chain exploration from every 4th chain to every 16th round when >= 2 consecutive optimal plans are all-zero.
inline bool should_explore_chain(int chains, int zero_plan_streak) {
    if (zero_plan_streak >= 2) return (zero_plan_streak + 1) % 16 == 0;
    return (chains + 1) % 4 == 0;
}

// a lane's drafts on offer: up to avail; reach[j] the chance that drafts 0 .. j all stand (non-increasing in j); chain:
// a draft-layer chain (each draft after the first costs a call); explore: one more than the plan gives when there is
// room, so the position past the chosen length stays measured
struct RowOffer {
    int avail = 0;
    std::vector<double> reach;
    bool chain = false, explore = false;
    double first_ms = 0.0;   // what a lane's first draft costs beyond its row (legacy DFlash2: its drafter round; a lane with no drafts needs none)
    bool df2 = false;        // true when drafted by DFlash2 (uses two-segment RowCost::df2_round_ms when RowCost::df2_cost_v2 is true)
};

// the drafts each lane puts in a window of at most max_rows rows (every lane has its own first row) with the most
// expected tokens per ms (base_ms: the round's cost with one row a lane; rows cost by the window's row count, chain
// drafts their calls). Exact: for a rate lam, a DP over the lanes and the drafts so far takes each lane's best count for
// tokens - lam * ms; lam then becomes that plan's own rate, until no plan beats it (Dinkelbach; a few rounds). Explorers
// are explore_rows'
inline std::vector<int> plan_rows(const std::vector<RowOffer>& lanes, int max_rows, double base_ms, const RowCost& c = {}) {
    const int n = (int) lanes.size();
    if (n > max_rows) throw std::runtime_error("plan_rows: more lanes than rows");
    for (const RowOffer& o : lanes)
        if (o.avail < 0 || (int) o.reach.size() < o.avail) throw std::runtime_error("plan_rows: a lane offers drafts without their reach");
    const int room = max_rows - n;   // drafts in all, at most
    // per lane and count k: the expected tokens of its first k drafts and their per-lane calls' ms (rows are priced by total;
    // when c.df2_cost_v2 is enabled, df2 lanes share (df2_base_ms - df2_per_lane_ms) once if any df2 lane drafts >= 1)
    std::vector<std::vector<double>> gain((size_t) n), calls((size_t) n);
    bool any_df2_lane = false;
    for (int i = 0; i < n; ++i) {
        const RowOffer& o = lanes[(size_t) i];
        const bool use_v2 = c.df2_cost_v2 && o.df2;
        if (use_v2) any_df2_lane = true;
        const int most = std::min(o.avail, room);
        gain[(size_t) i].assign((size_t) most + 1, 0.0);
        calls[(size_t) i].assign((size_t) most + 1, 0.0);
        for (int k = 1; k <= most; ++k) {
            gain[(size_t) i][(size_t) k] = gain[(size_t) i][(size_t) k - 1] + o.reach[(size_t) k - 1];
            calls[(size_t) i][(size_t) k] = (o.chain ? (k - 1) * c.chain_ms : 0.0) + (use_v2 ? c.df2_per_lane_ms : o.first_ms);
        }
    }
    const double df2_shared_ms = any_df2_lane ? (c.df2_base_ms - c.df2_per_lane_ms) : 0.0;
    auto rate_of = [&](const std::vector<int>& d) {
        double tokens = n, ms = base_ms;
        int t = 0, active_df2 = 0;
        for (int i = 0; i < n; ++i) {
            const int di = d[(size_t) i];
            tokens += gain[(size_t) i][(size_t) di];
            if (c.df2_cost_v2 && lanes[(size_t) i].df2) {
                if (di > 0) ++active_df2;
            } else {
                ms += calls[(size_t) i][(size_t) di];
            }
            t += di;
        }
        if (active_df2 > 0) ms += c.df2_round_ms(active_df2);
        return tokens / (ms + c.rows_ms(n + t) - c.rows_ms(n));
    };
    std::vector<int> best((size_t) n, 0);
    double lam = rate_of(best);
    constexpr double NEG = -1e300;
    const int nstates = any_df2_lane ? 2 : 1;
    for (int round = 0; round < 32; ++round) {
        // f[i][t][a]: best sum over lanes 0..i-1 holding t drafts with df2-active flag a in {0, 1}
        std::vector<std::vector<std::array<double, 2>>> f((size_t) n + 1, std::vector<std::array<double, 2>>((size_t) room + 1, {NEG, NEG}));
        std::vector<std::vector<std::array<int, 2>>> pick((size_t) n + 1, std::vector<std::array<int, 2>>((size_t) room + 1, {0, 0}));
        std::vector<std::vector<std::array<int, 2>>> prev_a((size_t) n + 1, std::vector<std::array<int, 2>>((size_t) room + 1, {0, 0}));
        f[0][0][0] = 0.0;
        for (int i = 0; i < n; ++i) {
            const bool is_v2_lane = c.df2_cost_v2 && lanes[(size_t) i].df2;
            for (int t = 0; t <= room; ++t) {
                for (int a = 0; a < nstates; ++a) {
                    if (f[(size_t) i][(size_t) t][(size_t) a] == NEG) continue;
                    for (int k = 0; k < (int) gain[(size_t) i].size() && t + k <= room; ++k) {
                        const int na = (is_v2_lane && k > 0) ? 1 : a;
                        const double v = f[(size_t) i][(size_t) t][(size_t) a] + gain[(size_t) i][(size_t) k] - lam * calls[(size_t) i][(size_t) k];
                        if (v > f[(size_t) i + 1][(size_t) (t + k)][(size_t) na]) {
                            f[(size_t) i + 1][(size_t) (t + k)][(size_t) na] = v;
                            pick[(size_t) i + 1][(size_t) (t + k)][(size_t) na] = k;
                            prev_a[(size_t) i + 1][(size_t) (t + k)][(size_t) na] = a;
                        }
                    }
                }
            }
        }
        int bt = -1, ba = 0;
        double bv = NEG;
        for (int t = 0; t <= room; ++t) {
            for (int a = 0; a < nstates; ++a) {
                if (f[(size_t) n][(size_t) t][(size_t) a] == NEG) continue;
                const double extra = a ? df2_shared_ms : 0.0;
                const double v = n + f[(size_t) n][(size_t) t][(size_t) a] - lam * (base_ms + c.rows_ms(n + t) - c.rows_ms(n) + extra);
                if (v > bv) bv = v, bt = t, ba = a;
            }
        }
        std::vector<int> d((size_t) n);
        for (int i = n, t = bt, a = ba; i > 0; --i) {
            const int k = pick[(size_t) i][(size_t) t][(size_t) a];
            const int pa = prev_a[(size_t) i][(size_t) t][(size_t) a];
            d[(size_t) i - 1] = k;
            t -= k;
            a = pa;
        }
        const double r = rate_of(d);
        if (r <= lam * (1.0 + 1e-12)) break;
        best = d;
        lam = r;
    }
    return best;
}

// d with each explorer one draft more while rows remain (so the position past its chosen length stays measured)
inline std::vector<int> explore_rows(const std::vector<RowOffer>& lanes, std::vector<int> d, int max_rows) {
    int rows = (int) lanes.size();
    for (int x : d) rows += x;
    for (size_t i = 0; i < lanes.size() && rows < max_rows; ++i)
        if (lanes[i].explore && d[i] < lanes[i].avail) ++d[i], ++rows;
    return d;
}

// a window's expected tokens per ms with d drafts a lane (capture_ms more when its layout has no graph held)
inline double plan_rate(const std::vector<RowOffer>& lanes, const std::vector<int>& d, double base_ms, const RowCost& c, double capture_ms) {
    double tokens = (double) lanes.size(), ms = base_ms + capture_ms;
    int rows = (int) lanes.size();
    int active_df2 = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        if (d[i] > 0) {
            if (c.df2_cost_v2 && lanes[i].df2) ++active_df2;
            else ms += lanes[i].first_ms;
        }
        for (int j = 0; j < d[i]; ++j) {
            tokens += lanes[i].reach[(size_t) j];
            ms += c.row(++rows) + (lanes[i].chain && j >= 1 ? c.chain_ms : 0.0);
        }
    }
    if (active_df2 > 0) ms += c.df2_round_ms(active_df2);
    std::vector<int> counts(d);
    std::sort(counts.begin(), counts.end());
    ms += c.group_ms * (double) std::max<std::ptrdiff_t>(0, std::unique(counts.begin(), counts.end()) - counts.begin() - 1);
    return tokens / ms;
}

// the drafts a lane for the next window, given the layouts held (each a row count a lane, drafts + 1) that cost no
// capture: plan_rows' plan, the uniform plans (k drafts a lane, fewer where a lane offers fewer) and each held layout
// within the offers and max_rows, each charged capture_ms (this window's share of a capture) unless held; the most
// expected tokens per ms (plan_rate: row counts and groups) wins. Explorers get their draft more where that layout is
// held too or the window captures anyway
inline std::vector<int> choose_rows(const std::vector<RowOffer>& lanes, int max_rows, double base_ms, const RowCost& c,
                                    const std::vector<std::vector<int>>& held, double capture_ms) {
    const size_t n = lanes.size();
    // a held layout's drafts, if it fits these offers (else empty)
    auto drafts_of = [&](const std::vector<int>& counts) {
        std::vector<int> d;
        if (counts.size() != n) return d;
        int rows = 0;
        for (size_t i = 0; i < n; ++i) {
            if (counts[i] < 1 || counts[i] - 1 > lanes[i].avail) return std::vector<int>{};
            d.push_back(counts[i] - 1);
            rows += counts[i];
        }
        return rows <= max_rows ? d : std::vector<int>{};
    };
    auto is_held = [&](const std::vector<int>& d) {
        for (const std::vector<int>& h : held)
            if (drafts_of(h) == d) return true;
        return false;
    };
    std::vector<int> best = plan_rows(lanes, max_rows, base_ms, c);
    bool best_held = is_held(best);
    double best_rate = plan_rate(lanes, best, base_ms, c, best_held ? 0.0 : capture_ms);
    int most = 0;
    for (const RowOffer& o : lanes) most = std::max(most, o.avail);
    for (int k = 0; k <= most; ++k) {
        std::vector<int> d;
        int rows = (int) n;
        for (const RowOffer& o : lanes) {
            d.push_back(std::min(k, o.avail));
            rows += d.back();
        }
        if (rows > max_rows) break;
        const bool h = is_held(d);
        const double r = plan_rate(lanes, d, base_ms, c, h ? 0.0 : capture_ms);
        if (r > best_rate) best = d, best_rate = r, best_held = h;
    }
    for (const std::vector<int>& h : held) {
        const std::vector<int> d = drafts_of(h);
        if (d.empty()) continue;
        const double r = plan_rate(lanes, d, base_ms, c, 0.0);
        if (r > best_rate) best = d, best_rate = r, best_held = true;
    }
    const std::vector<int> x = explore_rows(lanes, best, max_rows);
    return !best_held || is_held(x) ? x : best;
}

// V3-08: True when every lane after lane 0 starts on a 4-row boundary (sg.r0[i] % 4 == 0),
// preserving engine.cu:1860's grouped 256K QSA selection fast path.
inline bool layout_qsa_aligned(const std::vector<int>& drafts) {
    int r0 = 0;
    for (size_t i = 0; i < drafts.size(); ++i) {
        if (i > 0 && (r0 % 4) != 0) return false;
        r0 += drafts[i] + 1;
    }
    return true;
}

// O-12.3 / V3-08: Multi-lane structured DFlash2 cutoff (FNX_DF2_LAYOUT_CUTOFF=1 / FNX_DF2_LONG_CTX_ALIGN4=1).
// Evaluates uniform [k,..,k], held cached graph layouts, 2-tier high/low templates, and (when prefer_align4 is true
// on long contexts >= 32K) 4-row-aligned templates that protect sg.r0[i] % 4 == 0 grouped QSA selection.
inline std::vector<int> choose_df2_layout(const std::vector<std::vector<double>>& reach,
                                          const std::vector<int>& caps,
                                          const std::vector<int>& fixed_k,
                                          int max_rows,
                                          double base_ms,
                                          const RowCost& c,
                                          const std::vector<std::vector<int>>& held,
                                          double capture_ms,
                                          bool prefer_align4 = false,
                                          double unaligned_penalty_ms = 0.0) {
    const size_t n = reach.size();
    if (n == 0) return {};
    if ((int) n > max_rows || caps.size() != n || fixed_k.size() != n)
        throw std::runtime_error("choose_df2_layout: mismatched lane dimensions");
    auto is_valid = [&](const std::vector<int>& d) -> bool {
        if (d.size() != n) return false;
        int rows = (int) n;
        for (size_t i = 0; i < n; ++i) {
            if (fixed_k[i] >= 0) {
                if (d[i] != fixed_k[i]) return false;
            } else {
                const int lim = std::min(caps[i], (int) reach[i].size());
                if (d[i] < 0 || d[i] > lim) return false;
            }
            rows += d[i];
        }
        return rows <= max_rows;
    };
    auto is_held = [&](const std::vector<int>& d) -> bool {
        for (const std::vector<int>& h : held) {
            if (h.size() != n) continue;
            bool ok = true;
            for (size_t i = 0; i < n; ++i)
                if (h[i] != d[i] + 1) { ok = false; break; }
            if (ok) return true;
        }
        return false;
    };
    auto eval = [&](const std::vector<int>& d, bool h) -> double {
        double tokens = (double) n;
        double ms = base_ms + (h ? 0.0 : capture_ms);
        if (prefer_align4 && !layout_qsa_aligned(d)) ms += unaligned_penalty_ms;
        int rows = (int) n;
        for (size_t i = 0; i < n; ++i) {
            for (int j = 0; j < d[i]; ++j) {
                if ((size_t) j < reach[i].size()) tokens += reach[i][(size_t) j];
                ms += c.row(++rows);
            }
        }
        std::vector<int> counts(d);
        std::sort(counts.begin(), counts.end());
        ms += c.group_ms * (double) std::max<std::ptrdiff_t>(0, std::unique(counts.begin(), counts.end()) - counts.begin() - 1);
        return tokens / std::max(1e-6, ms);
    };
    std::vector<int> best(n, 0);
    for (size_t i = 0; i < n; ++i)
        if (fixed_k[i] >= 0) best[i] = fixed_k[i];
    bool best_held = is_held(best);
    bool best_aligned = layout_qsa_aligned(best);
    double best_rate = is_valid(best) ? eval(best, best_held) : -1.0;
    auto consider = [&](const std::vector<int>& cand) {
        if (!is_valid(cand)) return;
        const bool h = is_held(cand);
        const bool a = layout_qsa_aligned(cand);
        const double r = eval(cand, h);
        const bool better_tie = std::abs(r - best_rate) <= 1e-12 &&
                                ((prefer_align4 && a != best_aligned) ? a : (h && !best_held));
        if (r > best_rate + 1e-12 || better_tie) {
            best = cand;
            best_rate = r;
            best_held = h;
            best_aligned = a;
        }
    };
    int max_cap = 0;
    std::vector<size_t> adj;
    for (size_t i = 0; i < n; ++i) {
        if (fixed_k[i] < 0) {
            adj.push_back(i);
            max_cap = std::max(max_cap, std::min(caps[i], (int) reach[i].size()));
        }
    }
    // 1. Uniform [k, k, ..., k] templates (zero group penalty, precaptured by warm_graphs)
    for (int k = 0; k <= max_cap; ++k) {
        std::vector<int> d(n, 0);
        for (size_t i = 0; i < n; ++i)
            d[i] = fixed_k[i] >= 0 ? fixed_k[i] : std::min({k, caps[i], (int) reach[i].size()});
        consider(d);
    }
    // 2. Held (already cached) layouts: zero capture overhead
    for (const std::vector<int>& h : held) {
        if (h.size() != n) continue;
        std::vector<int> d(n, 0);
        for (size_t i = 0; i < n; ++i) d[i] = h[i] - 1;
        consider(d);
    }
    // 3. Structured 2-tier high/low templates ranked by expected draft yield per adjustable lane
    if (adj.size() >= 2 && max_cap >= 1) {
        std::vector<double> score(n, 0.0);
        for (size_t i : adj) {
            const int lim = std::min(caps[i], (int) reach[i].size());
            for (int j = 0; j < lim; ++j) score[i] += reach[i][(size_t) j];
        }
        std::stable_sort(adj.begin(), adj.end(), [&](size_t a, size_t b) { return score[a] > score[b]; });
        for (int hi = 1; hi <= max_cap; ++hi) {
            for (int lo = 0; lo < hi; ++lo) {
                for (size_t m = 1; m < adj.size(); ++m) {
                    std::vector<int> d(n, 0);
                    for (size_t i = 0; i < n; ++i)
                        if (fixed_k[i] >= 0) d[i] = fixed_k[i];
                    for (size_t r = 0; r < adj.size(); ++r) {
                        const size_t idx = adj[r];
                        const int target = r < m ? hi : lo;
                        d[idx] = std::min({target, caps[idx], (int) reach[idx].size()});
                    }
                    consider(d);
                }
            }
        }
    }
    // 4. V3-08: Explicit 4-row-aligned templates for long contexts (>=32K) to protect sg.r0[i] % 4 == 0.
    // Every prefix lane i < n - 1 takes 4 (d=3) or 8 (d=7) rows; the final lane may take any valid draft count.
    if (prefer_align4 && n >= 2) {
        const int last_lim = fixed_k[n - 1] >= 0 ? fixed_k[n - 1] : std::min(caps[n - 1], (int) reach[n - 1].size());
        const int last_lo = fixed_k[n - 1] >= 0 ? fixed_k[n - 1] : 0;
        for (int prefix_d : {3, 7}) {
            std::vector<int> d(n, 0);
            bool prefix_ok = true;
            for (size_t i = 0; i + 1 < n; ++i) {
                if (fixed_k[i] >= 0) {
                    d[i] = fixed_k[i];
                } else {
                    const int lim = std::min(caps[i], (int) reach[i].size());
                    if (prefix_d > lim) { prefix_ok = false; break; }
                    d[i] = prefix_d;
                }
            }
            if (!prefix_ok) continue;
            for (int ld = last_lo; ld <= last_lim; ++ld) {
                d[n - 1] = ld;
                if (layout_qsa_aligned(d)) consider(d);
            }
        }
    }
    return best;
}

// O-12.4: Single-lane DFlash2 marginal expected throughput cutoff (FNX_DRAFT_MARGINAL=1).
// Uses per-position calibration ratio cal[i] = clamp(obs[i] / pred[i], 0.25, 2.0) and online verify_est_ms(k + 1)
// to choose k in 0..limit maximizing score(k).
inline int choose_df2_marginal(const float* probs,
                               int limit,
                               const double* df2_pred,
                               const double* df2_obs,
                               const RowCost& cost,
                               double fixed_round_ms,
                               double fixed_row_ms) {
    auto round_ms = [&](int k) {
        if (cost.online) return cost.verify_est_ms(k + 1) + cost.df2_ms;
        return fixed_round_ms + k * fixed_row_ms;
    };
    int best_k = 0;
    double best_score = 1.0 / std::max(1e-6, round_ms(0));
    double reach = 1.0, expect = 1.0;
    for (int k = 1; k <= limit; ++k) {
        const double pred = std::max(1e-6, df2_pred[k - 1]);
        const double cal = std::clamp(df2_obs[k - 1] / pred, 0.25, 2.0);
        const double p_cal = std::clamp((double) probs[k - 1] * cal, 0.0, 1.0);
        reach *= p_cal;
        expect += reach;
        const double score = expect / std::max(1e-6, round_ms(k));
        if (score > best_score) {
            best_score = score;
            best_k = k;
        }
    }
    return best_k;
}

}  // namespace fnx
