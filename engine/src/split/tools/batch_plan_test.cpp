// The batched drafts' row plan (src/batch_plan.hpp) on the CPU: it stays within the rows and each lane's offer, it finds
// the most tokens per ms a brute force finds over every split (random offers of 1..6 lanes), and for one lane it picks
// the chain length Session::generate's chain_len picks alone.
//
//   batch_plan_test   (make bin/batch_plan_test; no card, no model)
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>

#include "../src/batch_plan.hpp"
#include "../src/df2_bridge.hpp"

namespace {
constexpr int ROWS = 16;   // MAXT

double rate(const std::vector<fnx::RowOffer>& L, const std::vector<int>& d, double base, const fnx::RowCost& c) {
    double tok = (double) L.size(), ms = base;
    int rows = (int) L.size();
    for (size_t i = 0; i < L.size(); ++i)
        for (int j = 0; j < d[i]; ++j) {
            tok += L[i].reach[(size_t) j];
            ms += c.row(++rows) + (L[i].chain && j >= 1 ? c.chain_ms : 0.0);
        }
    return tok / ms;
}

double best_rate(const std::vector<fnx::RowOffer>& L, double base, const fnx::RowCost& c) {
    std::vector<int> d(L.size(), 0);
    double best = 0.0;
    std::function<void(size_t, int)> go = [&](size_t i, int left) {
        if (i == L.size()) {
            best = std::max(best, rate(L, d, base, c));
            return;
        }
        for (int k = 0; k <= std::min(L[i].avail, left); ++k) {
            d[i] = k;
            go(i + 1, left - k);
        }
        d[i] = 0;
    };
    go(0, ROWS - (int) L.size());
    return best;
}
}  // namespace

int main() {
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const fnx::RowCost c;
    int fails = 0, cases = 0;
    if (!fnx::keep_sampled_draft(false, 0.4f, 0.1) || !fnx::keep_sampled_draft(true, 0.f, 0.0) ||
        fnx::keep_sampled_draft(true, 0.4f, 0.39) || !fnx::keep_sampled_draft(true, 0.4f, 0.4f) ||
        !fnx::keep_sampled_draft(true, 0.4f, 0.41)) {
        std::printf("sampled draft cutoff failed\n");
        ++fails;
    }
    for (int it = 0; it < 4000; ++it) {
        const int n = 1 + (int) (rng() % 6);
        std::vector<fnx::RowOffer> L((size_t) n);
        for (auto& o : L) {
            o.chain = rng() % 2;
            o.avail = (int) (rng() % (o.chain ? 7 : 16));
            const double p = u(rng);   // per-position acceptance, non-increasing reach
            double r = 1.0;
            for (int j = 0; j < o.avail; ++j) o.reach.push_back(r *= p * (0.8 + 0.2 * u(rng)));
        }
        const double base = c.round_ms + c.rows_ms(n) + c.call_ms * n;
        const std::vector<int> d = fnx::plan_rows(L, ROWS, base, c);
        int rows = n;
        for (int i = 0; i < n; ++i) {
            rows += d[(size_t) i];
            if (d[(size_t) i] < 0 || d[(size_t) i] > L[(size_t) i].avail) {
                std::printf("case %d: lane %d gets %d drafts of %d offered\n", it, i, d[(size_t) i], L[(size_t) i].avail);
                ++fails;
            }
        }
        if (rows > ROWS) {
            std::printf("case %d: %d rows\n", it, rows);
            ++fails;
        }
        const double got = rate(L, d, base, c), best = best_rate(L, base, c);
        if (got < best * (1.0 - 1e-9)) {
            std::printf("case %d (%d lanes): %.6f tokens/ms, the best split %.6f\n", it, n, got, best);
            ++fails;
        }
        ++cases;
    }
    // one lane, a chain: chain_len's choice (k drafts, at least 1) where the first draft pays at all
    for (int it = 0; it < 2000; ++it) {
        fnx::RowOffer o;
        o.chain = true;
        o.avail = 1 + (int) (rng() % 6);
        double r = 1.0;
        const double p = 0.2 + 0.8 * u(rng);
        for (int j = 0; j < o.avail; ++j) o.reach.push_back(r *= p * (0.8 + 0.2 * u(rng)));
        int best = 1;
        double best_rate = -1.0, expect = 1.0;
        for (int k = 1; k <= o.avail; ++k) {
            expect += o.reach[(size_t) k - 1];
            const double rt = expect / (c.round_ms + c.rows_ms(k + 1) + std::max(0, k - 1) * c.chain_ms);
            if (rt > best_rate) best_rate = rt, best = k;
        }
        const int d = fnx::plan_rows({o}, ROWS, c.round_ms, c)[0];
        if (d != best) {
            std::printf("one lane: plan %d drafts, chain_len %d (avail %d, reach0 %.3f)\n", d, best, o.avail, o.reach[0]);
            ++fails;
        }
        ++cases;
    }
    // choose_rows: within the offers and rows; the best of plan_rows' plan, the uniform plans (each charged the capture
    // unless held) and the held layouts that fit; an explorer's draft never adds a capture
    for (int it = 0; it < 4000; ++it) {
        const int n = 1 + (int) (rng() % 6);
        std::vector<fnx::RowOffer> L((size_t) n);
        for (auto& o : L) {
            o.chain = rng() % 2;
            o.avail = (int) (rng() % (o.chain ? 7 : 16));
            o.explore = rng() % 4 == 0;
            const double p = u(rng);
            double r = 1.0;
            for (int j = 0; j < o.avail; ++j) o.reach.push_back(r *= p * (0.8 + 0.2 * u(rng)));
        }
        const double base = c.round_ms + c.rows_ms(n) + c.call_ms * n, cap = 10.0 * u(rng);
        std::vector<std::vector<int>> held;
        for (int h = (int) (rng() % 4); h > 0; --h) {
            std::vector<int> counts((size_t) n);
            for (int& k : counts) k = 1 + (int) (rng() % 5);
            held.push_back(counts);
        }
        auto fits = [&](const std::vector<int>& d) {
            int rows = n;
            for (int i = 0; i < n; ++i) {
                if (d[(size_t) i] < 0 || d[(size_t) i] > L[(size_t) i].avail) return false;
                rows += d[(size_t) i];
            }
            return rows <= ROWS;
        };
        auto held_d = [&](const std::vector<int>& d) {
            for (const auto& h : held) {
                bool same = true;
                for (int i = 0; i < n; ++i) same = same && h[(size_t) i] == d[(size_t) i] + 1;
                if (same) return true;
            }
            return false;
        };
        auto bare = [&](std::vector<fnx::RowOffer> o) {
            for (auto& x : o) x.explore = false;
            return o;
        };
        const std::vector<int> d = fnx::choose_rows(L, ROWS, base, c, held, cap);
        const std::vector<int> d0 = fnx::choose_rows(bare(L), ROWS, base, c, held, cap);
        if (!fits(d) || !fits(d0)) {
            std::printf("choose case %d: a plan past the offers or the rows\n", it);
            ++fails;
            continue;
        }
        // d0's rate (charged as chosen) is the best of every candidate's: plan_rows' plan, the uniform plans, the held
        const auto Lb = bare(L);
        const std::vector<int> p = fnx::plan_rows(Lb, ROWS, base, c);
        double best = fnx::plan_rate(Lb, p, base, c, held_d(p) ? 0.0 : cap);
        for (int k = 0; k <= 15; ++k) {
            std::vector<int> u;
            for (const auto& o : Lb) u.push_back(std::min(k, o.avail));
            if (fits(u)) best = std::max(best, fnx::plan_rate(Lb, u, base, c, held_d(u) ? 0.0 : cap));
        }
        for (const auto& h : held) {
            std::vector<int> hd;
            for (int k : h) hd.push_back(k - 1);
            if (fits(hd)) best = std::max(best, fnx::plan_rate(Lb, hd, base, c, 0.0));
        }
        const double got = fnx::plan_rate(Lb, d0, base, c, held_d(d0) ? 0.0 : cap);
        if (got < best * (1.0 - 1e-9)) {
            std::printf("choose case %d: %.6f tokens/ms, the best candidate %.6f\n", it, got, best);
            ++fails;
        }
        if (held_d(d0) && !held_d(d)) {
            std::printf("choose case %d: an explorer's draft made a held layout capture\n", it);
            ++fails;
        }
        cases += 1;
    }
    for (size_t vocab : {32u, 67u, 106299u}) {
        constexpr size_t stride = 2560 / 32 * 34;
        auto left = fnx::df2::head_slice(vocab,0), right = fnx::df2::head_slice(vocab,1);
        if (left.first || left.count != vocab/2 || right.first != left.count ||
            right.offset(stride) + right.count*stride != vocab*stride) ++fails;
        ++cases;
    }
    for (double base : {9., 17.}) {
        fnx::RowCost learned;
        for (int i = 0; i < 150; ++i) {
            learned.verify(1, base);
            learned.verify(5, base + 4.);
            learned.verify(12, base + 7. + 8.);
            learned.observe(learned.df2_ms, base / 4, .01, 100.);
        }
        if (std::abs(learned.round_ms - base) > 1e-6 || std::abs(learned.row_lo - 1.) > 1e-6 ||
            std::abs(learned.row_hi - 2.) > 1e-6 || std::abs(learned.df2_ms - base / 4) > 1e-6) ++fails;
        std::vector<fnx::RowOffer> offers(2, {3, {.98, .95, .90}});
        auto plan = fnx::choose_rows(offers, ROWS, base, learned, {}, 0.);
        learned.verify(5, 1e8);
        if (learned.row_lo > 1.200001 || plan != fnx::choose_rows(offers, ROWS, base, learned, {}, 0.)) ++fails;
        learned.online = false;
        learned.verify(1, base * 2);
        if (std::abs(learned.round_ms - base) > 1e-6) ++fails;
        fnx::RowCost batch_only;
        for (int i=0;i<300;++i) {
            batch_only.verify(3,base+2*1.8);
            batch_only.verify(7,base+6*1.8);
        }
        if (std::abs(batch_only.round_ms-base)>1e-5 || std::abs(batch_only.row_lo-1.8)>1e-5) ++fails;
        cases += 4;
    }
    fnx::RowCost noisy;
    double measured = 1.;
    for (double invalid : {0., -1., std::nan(""), double(INFINITY)})
        noisy.observe(measured, invalid, .01, 100.);
    if (measured != 1.) ++fails;
    for (int i=0; i<500; ++i) noisy.observe(measured, 1e12, .01, 100.);
    if (std::abs(measured-100.) > 1e-8) ++fails;
    for (int i=0; i<500; ++i) noisy.observe(measured, 1e-12, .01, 100.);
    if (std::abs(measured-.01) > 1e-8) ++fails;
    cases += 3;
    bool threw = false;
    try {
        fnx::RowOffer o;
        o.avail = 2;
        fnx::plan_rows({o}, ROWS, c.round_ms, c);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    if (!threw) {
        std::printf("an offer without its reach was taken\n");
        ++fails;
    }
    // O-12.1: Two-segment DFlash2 cost model (FNX_DF2_COST_V2): separate EMA for 1 lane vs >1 lanes,
    // no 4 * df2_ms positive-feedback starvation, and exact DP optimality against brute force.
    {
        fnx::RowCost v2;
        v2.round_ms = 10.8;
        v2.row_lo = 1.5;
        v2.row_hi = 1.8;
        v2.df2_cost_v2 = true;
        for (int i = 0; i < 150; ++i) {
            v2.observe_df2(1, 3.0);
            v2.observe_df2(4, 4.5);   // 3.0 base + 3 * 0.5 per extra lane
        }
        if (std::abs(v2.df2_base_ms - 3.0) > 1e-4 || std::abs(v2.df2_per_lane_ms - 0.5) > 1e-4 ||
            std::abs(v2.df2_round_ms(4) - 4.5) > 1e-4 || v2.df2_round_ms(0) != 0.0) {
            std::printf("df2 cost v2 EMA failed: base=%.4f per_lane=%.4f round4=%.4f\n",
                        v2.df2_base_ms, v2.df2_per_lane_ms, v2.df2_round_ms(4));
            ++fails;
        }
        ++cases;

        // 4 lanes with moderate reach: legacy 4 * 3.0 = 12 ms starves to 0, while V2 (4.5 ms) drafts actively.
        std::vector<fnx::RowOffer> df2_offers(4);
        for (auto& o : df2_offers) {
            o.avail = 3;
            o.reach = {0.75, 0.55, 0.35};
            o.chain = false;
            o.first_ms = 3.0;
            o.df2 = true;
        }
        const double base4 = v2.round_ms + v2.rows_ms(4);
        fnx::RowCost legacy = v2;
        legacy.df2_cost_v2 = false;
        legacy.df2_ms = 3.0;
        const std::vector<int> legacy_plan = fnx::plan_rows(df2_offers, ROWS, base4, legacy);
        const std::vector<int> v2_plan = fnx::plan_rows(df2_offers, ROWS, base4, v2);
        int legacy_sum = 0, v2_sum = 0;
        for (int x : legacy_plan) legacy_sum += x;
        for (int x : v2_plan) v2_sum += x;
        if (legacy_sum != 0 || v2_sum < 4) {
            std::printf("df2 starvation check failed: legacy_sum=%d v2_sum=%d\n", legacy_sum, v2_sum);
            ++fails;
        }
        ++cases;

        // Exact DP check for random DFlash2 V2 multi-lane cases against brute force.
        auto rate_v2 = [&](const std::vector<fnx::RowOffer>& L, const std::vector<int>& d, double base_ms) {
            double tok = (double) L.size(), ms = base_ms;
            int rows = (int) L.size(), act = 0;
            for (size_t i = 0; i < L.size(); ++i) {
                if (d[i] > 0 && L[i].df2) ++act;
                for (int j = 0; j < d[i]; ++j) {
                    tok += L[i].reach[(size_t) j];
                    ms += v2.row(++rows);
                }
            }
            if (act > 0) ms += v2.df2_round_ms(act);
            return tok / ms;
        };
        for (int it = 0; it < 500; ++it) {
            const int n = 1 + (int) (rng() % 5);
            std::vector<fnx::RowOffer> L((size_t) n);
            for (auto& o : L) {
                o.df2 = true;
                o.avail = (int) (rng() % 5);
                const double p = u(rng);
                double r = 1.0;
                for (int j = 0; j < o.avail; ++j) o.reach.push_back(r *= p * (0.8 + 0.2 * u(rng)));
            }
            const double base_ms = v2.round_ms + v2.rows_ms(n);
            const std::vector<int> d = fnx::plan_rows(L, ROWS, base_ms, v2);
            double best = 0.0;
            std::vector<int> cur((size_t) n, 0);
            std::function<void(size_t, int)> go = [&](size_t i, int left) {
                if (i == L.size()) { best = std::max(best, rate_v2(L, cur, base_ms)); return; }
                for (int k = 0; k <= std::min(L[i].avail, left); ++k) { cur[i] = k; go(i + 1, left - k); }
                cur[i] = 0;
            };
            go(0, ROWS - n);
            const double got = rate_v2(L, d, base_ms);
            if (got < best * (1.0 - 1e-9)) {
                std::printf("df2 v2 DP case %d: got=%.6f best=%.6f\n", it, got, best);
                ++fails;
            }
            ++cases;
        }
    }
    // O-12.3: Multi-lane structured DFlash2 layout cutoff prefers cached uniform/2-tier layouts over jagged splits.
    {
        fnx::RowCost v2;
        v2.round_ms = 10.8;
        v2.row_lo = 1.5;
        v2.row_hi = 1.8;
        v2.df2_cost_v2 = true;
        const std::vector<std::vector<double>> reach = {
            {0.95, 0.90, 0.85},
            {0.95, 0.90, 0.85},
            {0.95, 0.90, 0.85},
            {0.92, 0.88, 0.34},
        };
        const std::vector<int> caps = {3, 3, 3, 3};
        const std::vector<int> fixed_k = {-1, -1, -1, -1};
        const std::vector<std::vector<int>> held = {{4, 4, 4, 4}, {1, 1, 1, 1}};
        const double base_ms = v2.round_ms + v2.rows_ms(4) + v2.df2_round_ms(4);
        const std::vector<int> picked = fnx::choose_df2_layout(reach, caps, fixed_k, ROWS, base_ms, v2, held, 2.5);
        if (picked != std::vector<int>{3, 3, 3, 3}) {
            std::printf("choose_df2_layout held alignment failed: [%d,%d,%d,%d]\n", picked[0], picked[1], picked[2], picked[3]);
            ++fails;
        }
        ++cases;

        // 2 high-confidence lanes + 2 dead lanes should pick a clean 2-tier layout rather than wasting rows on dead lanes.
        const std::vector<std::vector<double>> skewed = {
            {0.96, 0.92, 0.88},
            {0.95, 0.90, 0.85},
            {0.03, 0.01, 0.00},
            {0.02, 0.01, 0.00},
        };
        const std::vector<int> skew_pick = fnx::choose_df2_layout(skewed, caps, fixed_k, ROWS, base_ms, v2, {}, 0.0);
        if (skew_pick[0] < 2 || skew_pick[1] < 2 || skew_pick[2] != 0 || skew_pick[3] != 0) {
            std::printf("choose_df2_layout 2-tier skewed failed: [%d,%d,%d,%d]\n",
                        skew_pick[0], skew_pick[1], skew_pick[2], skew_pick[3]);
            ++fails;
        }
        ++cases;
    }
    // O-12.4: Single-lane calibrated marginal throughput score(k).
    {
        fnx::RowCost mc;
        mc.round_ms = 10.0;
        mc.row_lo = mc.row_hi = 1.5;
        mc.df2_ms = 2.0;
        const float high_p[7] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        double pred1[7] = {1, 1, 1, 1, 1, 1, 1}, obs1[7] = {1, 1, 1, 1, 1, 1, 1};
        const int k_high = fnx::choose_df2_marginal(high_p, 7, pred1, obs1, mc, 11.2, 1.3);
        double obs_overconf[7] = {0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2};
        const int k_cal = fnx::choose_df2_marginal(high_p, 7, pred1, obs_overconf, mc, 11.2, 1.3);
        if (k_high < 5 || k_cal >= k_high) {
            std::printf("choose_df2_marginal calibration failed: k_high=%d k_cal=%d\n", k_high, k_cal);
            ++fails;
        }
        ++cases;
    }
    // O-14.1: 5..8 lanes 1-draft light speculation fits MAXT=16 and is gated by cost model.
    {
        fnx::RowCost v2;
        v2.round_ms = 10.8;
        v2.row_lo = 1.5;
        v2.row_hi = 1.8;
        v2.df2_cost_v2 = true;
        v2.df2_base_ms = 2.0;
        v2.df2_per_lane_ms = 0.25;
        for (int n = 5; n <= 8; ++n) {
            std::vector<fnx::RowOffer> hi((size_t) n);
            std::vector<fnx::RowOffer> lo((size_t) n);
            for (int i = 0; i < n; ++i) {
                hi[(size_t) i].avail = 1;
                hi[(size_t) i].reach = {0.90};
                hi[(size_t) i].df2 = true;
                lo[(size_t) i].avail = 1;
                lo[(size_t) i].reach = {0.03};
                lo[(size_t) i].df2 = true;
            }
            const double base_n = v2.round_ms + v2.rows_ms(n);
            const auto p_hi = fnx::plan_rows(hi, ROWS, base_n, v2);
            const auto p_lo = fnx::plan_rows(lo, ROWS, base_n, v2);
            int rows_hi = n, sum_hi = 0, sum_lo = 0;
            for (int x : p_hi) rows_hi += x, sum_hi += x;
            for (int x : p_lo) sum_lo += x;
            if (rows_hi > ROWS || sum_hi != n || sum_lo != 0) {
                std::printf("5..8 lane light draft failed (n=%d): rows=%d sum_hi=%d sum_lo=%d\n", n, rows_hi, sum_hi, sum_lo);
                ++fails;
            }
            ++cases;
        }
    }
    // F-11: Cold-expert RowCost initialization, r == 1.0 regression, non-knee 2-point fit convergence,
    // cold-start [0.25x, 4.0x] clamp relaxation, and zero-plan exploration backoff (4 -> 16).
    {
        // 1. r == 1.0 bit-identical regression
        fnx::RowCost resident, baseline;
        resident.init_cold(1.0, 1.38, 48, 10, 12.0);
        if (resident.row_lo != baseline.row_lo || resident.row_hi != baseline.row_hi || resident.round_ms != baseline.round_ms) {
            std::printf("F-11 r==1.0 regression failed: row_lo=%.6f row_hi=%.6f\n", resident.row_lo, resident.row_hi);
            ++fails;
        }
        ++cases;

        // 2. Low-residency cold init (UD-Q4_K_XL: r=0.416, slot=1.38 MiB, NL=48, TOPK=10)
        fnx::RowCost cold;
        cold.init_cold(0.416, 1.38, 48, 10, 12.0);
        const double expected_lo = fnx::RowCost::default_row_lo() + (1.0 - 0.416) * 48.0 * 10.0 * 1.38 / 12.0;
        if (std::abs(cold.row_lo - expected_lo) > 1e-6 || cold.row_hi < cold.row_lo) {
            std::printf("F-11 cold init failed: got row_lo=%.4f expected=%.4f row_hi=%.4f\n", cold.row_lo, expected_lo, cold.row_hi);
            ++fails;
        }
        // Under high cold row cost, 4 lanes with moderate acceptance should choose 0 drafts rather than thrashing cold experts.
        std::vector<fnx::RowOffer> cold_offers(4);
        for (auto& o : cold_offers) {
            o.avail = 3;
            o.reach = {0.60, 0.35, 0.20};
            o.chain = true;
        }
        const double cold_base = cold.round_ms + cold.rows_ms(4) + cold.call_ms * 4;
        const auto cold_plan = fnx::plan_rows(cold_offers, ROWS, cold_base, cold);
        int cold_sum = 0;
        for (int x : cold_plan) cold_sum += x;
        if (cold_sum != 0) {
            std::printf("F-11 cold planner expected 0 drafts, got sum=%d\n", cold_sum);
            ++fails;
        }
        ++cases;

        // 3. Cross-knee 2-point fit without T=1 (T=4 and T=16 alternating: previously deadlocked)
        fnx::RowCost cross_fit;
        cross_fit.cold_fit = true;
        const double true_base = 12.0, true_slope = 25.0;
        for (int i = 0; i < 200; ++i) {
            cross_fit.verify(4, true_base + 3.0 * true_slope);
            cross_fit.verify(16, true_base + 15.0 * true_slope);
        }
        if (std::abs(cross_fit.row_lo - true_slope) > 1e-3 || std::abs(cross_fit.row_hi - true_slope) > 1e-3 ||
            std::abs(cross_fit.round_ms - true_base) > 1e-2) {
            std::printf("F-11 cross-knee fit failed: round=%.4f row_lo=%.4f row_hi=%.4f\n",
                        cross_fit.round_ms, cross_fit.row_lo, cross_fit.row_hi);
            ++fails;
        }
        ++cases;

        // 4. Above-knee 2-point fit without T=1 (T=10 and T=16 alternating: previously deadlocked)
        fnx::RowCost hi_fit;
        hi_fit.cold_fit = true;
        const double hi_base = 14.0, hi_slope = 18.0;
        for (int i = 0; i < 200; ++i) {
            hi_fit.verify(10, hi_base + 9.0 * hi_slope);
            hi_fit.verify(16, hi_base + 15.0 * hi_slope);
        }
        if (std::abs(hi_fit.row_hi - hi_slope) > 1e-3 || std::abs(hi_fit.row_lo - hi_slope) > 1e-3 ||
            std::abs(hi_fit.round_ms - hi_base) > 1e-2) {
            std::printf("F-11 above-knee fit failed: round=%.4f row_lo=%.4f row_hi=%.4f\n",
                        hi_fit.round_ms, hi_fit.row_lo, hi_fit.row_hi);
            ++fails;
        }
        ++cases;

        // 5. Cold-start [0.25x, 4.0x] clamp relaxation moves >20% per step in first 8 rounds, then returns to 20% cap
        fnx::RowCost clamp_rc;
        clamp_rc.cold_fit = true;
        double v_cold = 10.0;
        clamp_rc.observe(v_cold, 100.0, 0.01, 200.0);   // 4x clamp -> 40 -> 10 + 0.2*(40-10) = 16.0
        for (int i = 0; i < 8; ++i) {
            double tmp = 10.0;
            clamp_rc.observe(tmp, 10.0, 0.01, 200.0);
        }
        double v_warm = 10.0;
        clamp_rc.observe(v_warm, 100.0, 0.01, 200.0);   // 2x clamp -> 20 -> 10 + 0.2*(20-10) = 12.0
        double unchanged = 10.0;
        resident.observe(unchanged, 100.0, 0.01, 200.0);
        if (resident.cold_fit || std::abs(unchanged - 12.) > 1e-6 || std::abs(v_cold - 16.0) > 1e-6 || std::abs(v_warm - 12.0) > 1e-6) {
            std::printf("F-11 cold/warm clamp check failed: v_cold=%.4f v_warm=%.4f\n", v_cold, v_warm);
            ++fails;
        }
        ++cases;

        // 6. Exploration backoff: every 4th chain normally, every 16th round after >= 2 consecutive all-zero plans
        if (!fnx::should_explore_chain(3, 0) || fnx::should_explore_chain(2, 0) ||
            fnx::should_explore_chain(3, 2) || fnx::should_explore_chain(3, 14) ||
            !fnx::should_explore_chain(3, 15)) {
            std::printf("F-11 exploration backoff check failed\n");
            ++fails;
        }
        ++cases;
    }
    std::printf("%d cases, %d failures: %s\n", cases, fails, fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
