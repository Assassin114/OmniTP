#include "batch.hpp"
#include "env.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace fnx {
#if FNX_DF2
namespace df2 { void set_greedy_hint(bool greedy); }
#endif

namespace {
constexpr double DECAY = 0.99;   // the acceptance statistics follow the text (Session::generate's is 0.97)
// priors: a chain draft stands 70% of the time (as alone), a lookup 80% (a match tends to run on)
constexpr double CHAIN_PRIOR = 0.7, LOOKUP_PRIOR = 0.8;
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
std::vector<int> tail(const std::vector<int>& v, int n) {
    return std::vector<int>(v.size() > (size_t) n ? v.end() - n : v.begin(), v.end());
}
// reach[j]: the chance that drafts 0 .. j all stand, from the decayed counts. A position never reached yet (its counts
// still the prior's: tried exactly 1) follows the trend of the two before it, q_last * min(1, q_last / q_before):
// a lane whose drafts all stand (a code edit) is not held short by the prior until something drafts that deep, and one
// whose drafts stand less the deeper they go (new code's chains) is not drafted deeper than that falling rate pays
std::vector<double> reach_of(const std::vector<double>& tried, const std::vector<double>& stood, int n) {
    std::vector<double> r((size_t) n);
    double p = 1.0, q1 = -1.0, q2 = -1.0;   // the last two positions' rates (q1 the last), -1 before any
    for (int j = 0; j < n; ++j) {
        double q = stood[(size_t) j] / tried[(size_t) j];
        if (tried[(size_t) j] == 1.0 && q1 >= 0.0) q = q2 > 0.0 ? q1 * std::min(1.0, q1 / q2) : q1;
        r[(size_t) j] = p *= q;
        q2 = q1;
        q1 = q;
    }
    return r;
}
}  // namespace

void BatchLane::start(int lane_, const Sampling& s_, const std::mt19937_64& rng_, std::vector<int> ctx_) {
    if (ctx_.empty()) throw std::runtime_error("batch lane: no next token");
    lane = lane_;
    s = s_;
    rng = rng_;
    ctx = std::move(ctx_);
    suffix_start = true;
    drafts.clear();
    qs.clear();
    chain = false;
    chains = 0;
    shadow = -1;
    shadow_q = Dist{};
    idle = 0;
    tried.assign(MAXT, 1.0);
    stood.assign(MAXT, CHAIN_PRIOR);
    lk_tried.assign(MAXT, 1.0);
    lk_stood.assign(MAXT, LOOKUP_PRIOR);
    offered = accepted = 0;
}

void BatchLane::cut(int rows) {
    const size_t d = (size_t) std::max(0, rows - 1);
    if (drafts.size() > d) drafts.resize(d), qs.resize(d);
}

BatchDecoder::BatchDecoder(Engine& e, int K, int lookup_k, std::vector<int> eos, BatchDrafts mode, std::shared_ptr<RollingSuffix> suffix)
    : e_(e), K_(K), LK_(lookup_k), eos_(std::move(eos)), mode_(mode) {
    if (mode_ == BatchDrafts::off) throw std::runtime_error("batch decoder: FNX_BATCH_DRAFTS is off");
    if (K_ < 1 || K_ + 1 > MAXT) throw std::runtime_error("batch decoder: K must be 1.." + std::to_string(MAXT - 1));
    if (LK_ < 0 || LK_ + 1 > MAXT) throw std::runtime_error("batch decoder: lookup drafts must be 0.." + std::to_string(MAXT - 1));
    // as Session::generate reads them: whole numbers, a bad value an error here (at start) rather than read as on
    if (RollingSuffix::enabled(LK_)) {
        shared_suffix_ = bool(suffix);
        suffix_ = suffix ? std::move(suffix) : std::make_shared<RollingSuffix>();
    }
    pen_drafts_ = env_int("FNX_DRAFT_PEN", 1) != 0;
    batched_draft_ = env_int("FNX_BATCH_DRAFT", 1) != 0;
    samp_drafts_ = env_int("FNX_DRAFT_SAMPLE", 1) != 0;
    // FNX_BATCH_FIXED=k (sweeps): every lane gets min(k, what it has on offer) drafts, no plan and no exploring
    const long long fixed = env_int("FNX_BATCH_FIXED", -1);
    if (fixed < -1 || fixed + 1 > MAXT) throw std::runtime_error("FNX_BATCH_FIXED: -1 (the plan) or 0.." + std::to_string(MAXT - 1));
    fixed_ = (int) fixed;
    cost_.online = fixed_ < 0 && env_int("FNX_EMA_PLANNER", 1);
    df2_cost_v2_ = env_int("FNX_DF2_COST_V2", 0) != 0;
    df2_layout_cutoff_ = env_int("FNX_DF2_LAYOUT_CUTOFF", 0) != 0;
    mtp_graph_chain_ = env_int("FNX_MTP_GRAPH_CHAIN", 0) != 0;
    rowcost_cold_init_ = env_int("FNX_ROWCOST_COLD_INIT", 0) != 0;
    df2_ema_pure_ = env_int("FNX_DF2_EMA_PURE", 1) != 0;
    const bool df2_cold_adapt = e_.df2_on() && e_.has_spilled_experts() &&
                                env_int("FNX_DF2_COLD_ADAPT", 1) != 0 &&
                                (!std::getenv("FNX_ROWCOST_COLD_INIT") || rowcost_cold_init_);
    if (rowcost_cold_init_ || df2_cold_adapt)
        cost_.init_cold(e_.expert_residency_ratio(), e_.expert_slot_mib(), NL, TOPK);
    df2_conf_ = env_num("FNX_DF2_CONF", 0.35);
    df2_refresh_ = (int) std::max<long long>(1, env_int("FNX_DF2_REFRESH", 8));
    df2_defer_ = env_int("FNX_DF2_DEFER", 1) != 0;
    cost_.df2_cost_v2 = df2_cost_v2_;
    if (std::getenv("FNX_DF2_CALL_MS")) {
        const double v = env_num("FNX_DF2_CALL_MS", cost_.df2_base_ms);
        cost_.df2_ms = cost_.df2_base_ms = v;
    }
    if (std::getenv("FNX_DF2_PER_LANE_MS"))
        cost_.df2_per_lane_ms = env_num("FNX_DF2_PER_LANE_MS", cost_.df2_per_lane_ms);
    const long long horizon = env_int("FNX_BATCH_HORIZON", 4);
    if (horizon < 1 || horizon > 1000) throw std::runtime_error("FNX_BATCH_HORIZON: 1 to 1000 windows");
    horizon_ = (double) horizon;
    if (e_.warm_capture_ms > 0.0) capture_ms_ = e_.warm_capture_ms;   // FNX_PRECAP: the capture's measured cost, not the default
    trace_ = env_int("FNX_BATCH_TRACE", 0) != 0;
}

bool BatchDecoder::is_eos(int t) const { return std::find(eos_.begin(), eos_.end(), t) != eos_.end(); }

void BatchDecoder::fit(const std::vector<BatchLane*>& lanes) {
    if ((int) lanes.size() > MAXT) throw std::runtime_error("batch decoder: more lanes than a window's rows");
    for (;;) {
        int rows = 0;
        BatchLane* most = nullptr;
        for (BatchLane* L : lanes) {
            rows += L->rows();
            if (!most || L->drafts.size() > most->drafts.size()) most = L;
        }
        if (rows <= MAXT) return;
        most->cut(most->rows() - 1);
    }
}

int BatchDecoder::draft_one(BatchLane& L, int T, bool from_main, int src_row, const std::vector<int>& toks, int pos0,
                            const std::vector<int>& pen_seq, Dist& q) {
    const bool pen = pen_drafts_ && penalizes(L.s), samp = samp_drafts_ && L.s.temperature > 0.f;
    Engine::Penalties::Row row;
    if (pen) row = penalty_row(pen_seq, L.s);
    int d = e_.draft(T, from_main, src_row, toks, pos0, pen ? &row : nullptr, samp);
    cost_.observe(from_main ? cost_.call_ms : cost_.chain_ms, e_.last_draft_ms, .01, 100.);
    ++last_calls;
    q = Dist{};
    if (samp) {
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        q = make_dist(e_.last_draft_cands, L.s);
        d = draw(q, unif(L.rng));
    }
    return d;
}

std::vector<BatchDecoder::Emitted> BatchDecoder::window(const std::vector<BatchLane*>& lanes, const std::vector<int>& limit,
                                                        const std::function<void(int, int)>& emit) {
    const auto t0 = std::chrono::steady_clock::now();
    const int n = (int) lanes.size();
    if (n < 1 || (int) limit.size() != n) throw std::runtime_error("batch decoder: one lane or more, a limit each");
    std::vector<int> ids, counts, rows, r0;
    for (int i = 0; i < n; ++i) {
        const BatchLane& L = *lanes[(size_t) i];
        if (L.ctx.empty() || limit[(size_t) i] < 1) throw std::runtime_error("batch decoder: a lane without its next token or room for one");
        if (L.qs.size() != L.drafts.size()) throw std::runtime_error("batch decoder: a lane's drafts without their distributions");
        ids.push_back(L.lane);
        counts.push_back(L.rows());
        r0.push_back((int) rows.size());
        rows.push_back(L.ctx.back());
        rows.insert(rows.end(), L.drafts.begin(), L.drafts.end());
    }
    const int T = (int) rows.size();
    const auto tv = std::chrono::steady_clock::now();
    bool sample = false, pen = false;
    for (const BatchLane* L : lanes) {
        sample = sample || L->s.temperature > 0.f;
        pen = pen || penalizes(L->s);
    }
    std::vector<std::vector<std::pair<float, int>>> cand;
    std::vector<int> o;
    if (sample) {
        // each row's penalties as the lane alone would apply them: its window, then its rows before this one
        Engine::Penalties P;
        if (pen)
            for (int i = 0; i < n; ++i) {
                const BatchLane& L = *lanes[(size_t) i];
                const bool p = penalizes(L.s);
                std::vector<int> seq;
                if (p) seq = tail(L.ctx, L.s.pen_last_n);
                for (int j = 0; j < counts[(size_t) i]; ++j) {
                    if (p && j > 0) seq.push_back(rows[(size_t) (r0[(size_t) i] + j)]);
                    P.rows.push_back(p ? penalty_row(seq, L.s) : Engine::Penalties::Row{});
                }
            }
        if (e_.graph_sample_on()) {
            const bool need_best = std::any_of(lanes.begin(), lanes.end(), [](const BatchLane* l) { return l->s.temperature <= 0.f; });
            o = e_.verify_rows_sample(ids, counts, rows, P, cand, need_best);
        } else {
            o = e_.verify_rows(ids, counts, rows);
            cand = e_.top_tokens(T, P);
        }
    } else o = e_.verify_rows(ids, counts, rows);
    last_verify_ms = ms_since(tv);
    if (e_.last_capture_ms == 0.) cost_.verify(T, last_verify_ms);
    last_rows = T;
    if (e_.last_capture_ms > 0.0) capture_ms_ = 0.8 * capture_ms_ + 0.2 * e_.last_capture_ms;
    std::vector<int> keep((size_t) n), going;
    std::vector<Emitted> out((size_t) n);
    std::vector<std::vector<int>> got((size_t) n);
    for (int i = 0; i < n; ++i) {
        BatchLane& L = *lanes[(size_t) i];
        const int k = counts[(size_t) i], b = r0[(size_t) i];
        std::vector<int> oi(o.begin() + b, o.begin() + b + k);
        if (L.shadow >= 0) {   // no drafts this window: the draft layer's unverified first draft, scored as it would have stood
            double stand;
            if (L.s.temperature <= 0.f) {
                stand = L.shadow == oi[0] ? 1.0 : 0.0;
            } else {
                const Dist pd = make_dist(cand[(size_t) b], L.s);
                stand = L.shadow_q.ids.empty() ? pd.prob(L.shadow) : std::min(1.0, pd.prob(L.shadow) / L.shadow_q.prob(L.shadow));
            }
            L.tried[0] = L.tried[0] * DECAY + 1.0;
            L.stood[0] = L.stood[0] * DECAY + stand;
            L.shadow = -1;
            L.shadow_q = Dist{};
        }
        int a = 1;
        if (L.s.temperature <= 0.f) {
            while (a < k && rows[(size_t) (b + a)] == oi[(size_t) a - 1]) ++a;
        } else {
            // speculative sampling as Session::generate: draft j + 1, drawn from q_j (fixed: all on it), stands with
            // probability min(1, p_j / q_j); else row j's token is drawn from max(0, p_j - q_j) normalized and the lane's
            // rows end there. All standing: one more from its last row
            std::uniform_real_distribution<double> unif(0.0, 1.0);
            for (a = 0; a < k; ++a) {
                Dist d = make_dist(cand[(size_t) (b + a)], L.s);
                if (a + 1 < k) {
                    const int dr = rows[(size_t) (b + a + 1)];
                    const Dist& q = L.qs[(size_t) a];
                    const bool fixed = q.ids.empty();
                    if (unif(L.rng) * (fixed ? 1.0 : q.prob(dr)) < d.prob(dr)) {
                        oi[(size_t) a] = dr;
                        continue;
                    }
                    const Dist p0 = d;
                    double rest = 0.0;
                    for (size_t m = 0; m < d.ids.size(); ++m) {
                        const double qm = fixed ? (d.ids[m] == dr ? 1.0 : 0.0) : q.prob(d.ids[m]);
                        d.p[m] = std::max(0.0, d.p[m] - qm);
                        rest += d.p[m];
                    }
                    // p <= q everywhere means p == q, where a draft is never rejected but by rounding: draw from p
                    if (rest > 1e-12) for (double& v : d.p) v /= rest;
                    else d = p0;
                }
                oi[(size_t) a] = draw(d, unif(L.rng));
                ++a;
                break;
            }
        }
        if (!L.drafts.empty()) {   // draft position j was reached if every draft before it stood
            std::vector<double>& tr = L.chain ? L.tried : L.lk_tried;
            std::vector<double>& sd = L.chain ? L.stood : L.lk_stood;
            const int acc = a - 1;
            for (int j = 0; j < (int) L.drafts.size() && j <= acc; ++j) {
                tr[(size_t) j] = tr[(size_t) j] * DECAY + 1.0;
                sd[(size_t) j] = sd[(size_t) j] * DECAY + (j < acc ? 1.0 : 0.0);
            }
        }
        int used = 0;
        for (int j = 0; j < a; ++j) {
            emit(i, oi[(size_t) j]);
            ++used;
            if (is_eos(oi[(size_t) j])) {
                out[(size_t) i].eos = true;
                break;
            }
            if (used >= limit[(size_t) i]) break;
        }
        keep[(size_t) i] = used;
        out[(size_t) i].n = used;
        L.offered += (long) L.drafts.size();
        L.accepted += used - 1;
        if (trace_) std::fprintf(stderr, "batch verify: index=%d lane=%d accepted=%d offered=%zu\n",
                                 i, L.lane, used - 1, L.drafts.size());
        got[(size_t) i].assign(oi.begin(), oi.begin() + used);
        L.ctx.insert(L.ctx.end(), got[(size_t) i].begin(), got[(size_t) i].end());
        L.drafts.clear();
        L.qs.clear();
        L.chain = false;
        if (!out[(size_t) i].eos && used < limit[(size_t) i]) going.push_back(i);
    }
    e_.commit_rows(keep);
    if (suffix_) {
        for (size_t i = 0; i < lanes.size(); ++i) {
            BatchLane& lane = *lanes[i];
            const size_t prefix = lane.ctx.size() - got[i].size();
            if (!shared_suffix_ && lane.suffix_start)
                suffix_->record(lane.lane, lane.ctx, 0, lane.ctx.data(), lane.ctx.size(), true);
            else
                suffix_->record(lane.lane, lane.ctx, prefix, got[i].data(), got[i].size());
            lane.suffix_start = false;
        }
    }
    for (int i = 0; i < n; ++i)
        if (out[(size_t) i].eos || keep[(size_t) i] >= limit[(size_t) i] || mode_ == BatchDrafts::lookup) {
            const int lane = lanes[(size_t) i]->lane;
            e_.invalidate_mtp_from(lane, e_.lane_pos(lane) - keep[(size_t) i]);
        }
    const int was = e_.lane();
    const auto td = std::chrono::steady_clock::now();
    last_calls = 0;
    draft_next(lanes, going, r0, got);
    last_draft_ms = ms_since(td);
    e_.use_lane(was);
    last_ms = ms_since(t0);
    return out;
}

// the drafts of the lanes still going for their next window: their lookups, the plan, then per lane the draft layer
// (it reads the lane's kept rows either way, so its cells stay current) and its chain where no lookup stands
void BatchDecoder::draft_next(const std::vector<BatchLane*>& lanes, const std::vector<int>& going, const std::vector<int>& r0,
                              const std::vector<std::vector<int>>& got) {
    if (going.empty()) return;
    const bool mtp = mode_ == BatchDrafts::mtp;
    const bool df2 = mtp && e_.df2_on();   // the draft source of the 'mtp' mode is DFlash2 when it is attached
    std::vector<std::vector<int>> look(going.size());
    std::vector<int> chain_room(going.size());
    std::vector<RowOffer> offers(going.size());
    const int ng = (int) going.size();
    const bool light_draft = ng >= 5 && fixed_ < 0;   // O-14.1: 5..8 lanes use K_eff=1 light speculation inside MAXT=16, gated by cost model
    const double live_residency = (LK_ > 0 && (suffix_ || RollingSuffix::cold_cap_enabled())) ? e_.expert_residency_ratio() : 1.;
    for (size_t g = 0; g < going.size(); ++g) {
        BatchLane& L = *lanes[(size_t) going[g]];
        if (suffix_ && RollingSuffix::should_use(L.ctx.size())) suffix_->query(L.ctx, LK_, -1, look[g], live_residency);
        else look[g] = lookup_drafts_capped(L.ctx, LK_, -1, live_residency, RollingSuffix::cold_cap_enabled(), Engine::IMAGE_TOK);
        // a chain's draft j writes the draft layer's cell at the lane's position - 1 + j: within the pages the lane holds
        // (taking a page here could find the pool empty; the next window's own pages come before it runs). Either way
        // the window's rows take positions pos .. pos + drafts, inside the context (as Session::generate clamps them)
        const int pos = e_.lane_pos(L.lane), ctx_room = std::max(0, e_.max_ctx() - pos - 1);
        chain_room[g] = std::min({K_, e_.lane_pages(L.lane) * KVP_POS - pos, ctx_room});
        if (df2) chain_room[g] = std::min({K_, df2::kDrafts, ctx_room});   // DFlash2 writes no cells of the draft layer: only the context bounds its drafts
        if (light_draft) chain_room[g] = std::min(chain_room[g], 1);
        RowOffer& of = offers[g];
        if (!look[g].empty() || !mtp) {
            of.avail = std::min({(int) look[g].size(), MAXT - 1, ctx_room});
            if (light_draft) of.avail = std::min(of.avail, 1);
            of.reach = reach_of(L.lk_tried, L.lk_stood, of.avail);
        } else {
            of.avail = chain_room[g];
            of.reach = reach_of(L.tried, L.stood, of.avail);
            of.chain = !df2;   // (a DFlash2 draft costs no call of its own after the lane's round)
            of.explore = should_explore_chain(L.chains, zero_plan_streak_);
        }
    }
    RowCost plan_cost = cost_;
    if (df2 && std::getenv("FNX_DF2_CALL_MS")) {
        const double v = env_num("FNX_DF2_CALL_MS", cost_.df2_ms);
        plan_cost.df2_ms = v;
        plan_cost.df2_base_ms = v;
    }
    for (RowOffer& of : offers) {
        of.df2 = df2;
        of.first_ms = df2 ? plan_cost.df2_ms : 0.0;   // legacy per-lane fallback when FNX_DF2_COST_V2=0
    }
    const double base = plan_cost.round_ms + plan_cost.rows_ms(ng) + (mtp && !df2 ? plan_cost.call_ms * ng : 0.0);
    std::vector<int> ids;
    ids.reserve(going.size());
    for (int i : going) ids.push_back(lanes[(size_t) i]->lane);
    const bool long_ctx_align4 = env_int("FNX_DF2_LONG_CTX_ALIGN4", 1) != 0;
    const int long_ctx_pos = (int) std::max<long long>(1024, env_int("FNX_DF2_LONG_CTX_POS", 32768));
    int max_lane_pos = 0;
    if (df2 && long_ctx_align4)
        for (int i : going) max_lane_pos = std::max(max_lane_pos, e_.lane_pos(lanes[(size_t) i]->lane));
    const bool need_df2_held = df2 && (df2_layout_cutoff_ || (long_ctx_align4 && max_lane_pos >= long_ctx_pos));
    const std::vector<std::vector<int>> held = (fixed_ < 0 || need_df2_held) ? e_.held_layouts(ids) : std::vector<std::vector<int>>{};
    std::vector<int> plan;
    if (fixed_ >= 0) {
        for (const RowOffer& of : offers) plan.push_back(std::min(fixed_, of.avail));
    } else {
        plan = choose_rows(offers, MAXT, base, plan_cost, held, capture_ms_ / horizon_);
        // what the plan would be with captures free: the same one blocked by the capture's charge SWITCH_AFTER windows
        // in a row is a lasting preference (the first windows' priors can hold a layout that never pays), so it goes in
        // and the capture is paid once
        const std::vector<int> free_plan = choose_rows(offers, MAXT, base, plan_cost, held, 0.0);
        if (free_plan != plan) {
            blocked_streak_ = free_plan == blocked_ ? blocked_streak_ + 1 : 1;
            blocked_ = free_plan;
            if (blocked_streak_ >= SWITCH_AFTER) {
                plan = free_plan;
                blocked_streak_ = 0;
            }
        } else {
            blocked_streak_ = 0;
        }
        if (cost_.cold_fit) {
            const auto opt_plan = plan_rows(offers, MAXT, base, plan_cost);
            const bool all_zero = std::all_of(opt_plan.begin(), opt_plan.end(), [](int x) { return x == 0; });
            zero_plan_streak_ = all_zero ? zero_plan_streak_ + 1 : 0;
        }
    }
    if (trace_) {   // FNX_BATCH_TRACE: each lane's offer (chain or lookup, reach by position) and its plan
        std::string s = "batch plan:";
        for (size_t g = 0; g < offers.size(); ++g) {
            char buf[64];
            std::snprintf(buf, sizeof buf, " | %s d=%d", offers[g].chain ? "chain" : "look", plan[g]);
            s += buf;
            for (size_t j = 0; j < offers[g].reach.size() && j < 6; ++j) {
                std::snprintf(buf, sizeof buf, " %.2f", offers[g].reach[j]);
                s += buf;
            }
        }
        std::fprintf(stderr, "%s\n", s.c_str());
    }
    if (df2) {
        draft_df2(lanes, going, r0, got, look, plan, chain_room, offers, held);
        return;
    }
    if (mtp && batched_draft_) {
        draft_batched(lanes, going, r0, got, look, plan, chain_room);
        return;
    }
    for (size_t g = 0; g < going.size(); ++g) {
        const int i = going[g];
        BatchLane& L = *lanes[(size_t) i];
        const int used = (int) got[(size_t) i].size(), d = plan[g];
        if (!mtp) {
            L.drafts.assign(look[g].begin(), look[g].begin() + d);
            L.qs.assign((size_t) d, Dist{});
            continue;
        }
        e_.use_lane(L.lane);
        const int p = e_.pos() - used;   // the lane's position before the window
        std::vector<int> pen_seq;
        if (pen_drafts_ && penalizes(L.s)) pen_seq = tail(L.ctx, L.s.pen_last_n);
        Dist q1;
        const int d1 = draft_one(L, used, true, r0[(size_t) i], got[(size_t) i], p, pen_seq, q1);
        if (d == 0) {
            L.shadow = d1;
            L.shadow_q = q1;
        }
        if (!look[g].empty() && look[g][0] == d1) {   // the lookup stands behind the draft layer's d1, as alone
            L.drafts.assign(look[g].begin(), look[g].begin() + d);
            L.qs.assign((size_t) d, Dist{});
            if (d > 0) L.qs[0] = std::move(q1);
            continue;
        }
        // the chain: each draft from the draft layer's own row for the one before (a lookup that missed d1 gives way to
        // a chain as long as the plan gave it, within the chain's room)
        const int k = std::min(d, chain_room[g]);
        if (k == 0) continue;
        ++L.chains;
        L.chain = true;
        L.drafts = {d1};
        L.qs.clear();
        L.qs.push_back(std::move(q1));
        for (int j = 1; j < k; ++j) {
            if (pen_drafts_ && penalizes(L.s)) pen_seq.push_back(L.drafts.back());
            Dist q;
            const int next = draft_one(L, 1, false, j == 1 ? used - 1 : 0, {L.drafts.back()}, p + used - 1 + j, pen_seq, q);
            if (!keep_sampled_draft(samp_drafts_ && L.s.temperature > 0.f, L.s.spec_min_p, q.prob(next))) break;
            L.drafts.push_back(next);
            L.qs.push_back(std::move(q));
        }
    }
}


void BatchDecoder::draft_batched(const std::vector<BatchLane*>& lanes, const std::vector<int>& going, const std::vector<int>& r0, const std::vector<std::vector<int>>& got,
                                 const std::vector<std::vector<int>>& look, const std::vector<int>& plan, const std::vector<int>& chain_room) {
    const size_t ng = going.size();
    std::vector<int> used(ng), p(ng), prev_row(ng, 0), k(ng, 0);
    std::vector<std::vector<int>> pen_seq(ng);
    std::vector<char> pen(ng), samp(ng);
    for (size_t g = 0; g < ng; ++g) {
        BatchLane& L = *lanes[(size_t) going[g]];
        pen[g] = pen_drafts_ && penalizes(L.s);
        samp[g] = samp_drafts_ && L.s.temperature > 0.f;
        if (pen[g]) pen_seq[g] = tail(L.ctx, L.s.pen_last_n);
    }
    // as draft_one does for one lane: the penalty row, the draft layer's argmax or (sampling) a draw from its candidates under the lane's sampler and rng
    auto finish = [&](size_t g, int d, Dist& q) {
        BatchLane& L = *lanes[(size_t) going[g]];
        q = Dist{};
        if (samp[g]) {
            std::uniform_real_distribution<double> unif(0.0, 1.0);
            q = make_dist(e_.last_lane_cands[g], L.s);
            d = draw(q, unif(L.rng));
        }
        return d;
    };
    std::vector<Engine::Penalties::Row> prow(ng);
    std::vector<Engine::DraftReq> rq(ng);
    int off = 0;
    for (size_t g = 0; g < ng; ++g) {
        BatchLane& L = *lanes[(size_t) going[g]];
        used[g] = (int) got[(size_t) going[g]].size();
        p[g] = e_.lane_pos(L.lane) - used[g];   // the lane's position before the window
        Engine::DraftReq& q = rq[g];
        q.lane = L.lane, q.T = used[g], q.from_main = true, q.src_row = r0[(size_t) going[g]], q.pos0 = p[g], q.tokens = got[(size_t) going[g]];
        if (pen[g]) {
            prow[g] = penalty_row(pen_seq[g], L.s);
            q.pen = &prow[g];
        }
        q.cands = samp[g];
        prev_row[g] = off + used[g] - 1;
        off += used[g];
    }
    // O-13.3: When all lanes are greedy without penalties and no lookup candidate needs step-0 inspection,
    // run the entire K-step MTP chain in a single device-side cudaGraphLaunch with one D2H & sync at the end.
    bool full_greedy_chain = mtp_graph_chain_;
    int full_deepest = 0;
    std::vector<int> full_steps(ng, 1);
    for (size_t g = 0; g < ng; ++g) {
        if (samp[g] || pen[g] || !look[g].empty()) {
            full_greedy_chain = false;
            break;
        }
        const int kg = std::min(plan[g], chain_room[g]);
        full_steps[g] = std::max(1, kg);
        full_deepest = std::max(full_deepest, full_steps[g]);
    }
    full_greedy_chain = full_greedy_chain && full_deepest >= 2;
    std::vector<int> d1;
    if (full_greedy_chain) {
        std::vector<std::vector<int>> chain_out;
        bool chain_ran = false;
        {
            MtpChainGuard guard(full_steps.data(), (int) full_steps.size());
            d1 = e_.draft_lanes(rq);
            chain_ran = mtp_chain_take(chain_out);
        }
        if (chain_ran && chain_out.size() == ng) {
            int total_lane_steps = 0;
            for (int st : full_steps) total_lane_steps += st;
            const double per_step = e_.last_draft_ms / std::max(1, total_lane_steps);
            cost_.observe(cost_.call_ms, per_step, .01, 100.);
            cost_.observe(cost_.chain_ms, per_step, .01, 100.);
            ++last_calls;
            for (size_t g = 0; g < ng; ++g) {
                BatchLane& L = *lanes[(size_t) going[g]];
                const int d = plan[g];
                if (d == 0) {
                    L.shadow = chain_out[g][0];
                    L.shadow_q = Dist{};
                    continue;
                }
                const int kg = std::min(d, chain_room[g]);
                if (kg == 0) continue;
                ++L.chains;
                L.chain = true;
                L.drafts.assign(chain_out[g].begin(), chain_out[g].begin() + kg);
                L.qs.assign((size_t) kg, Dist{});
            }
            return;
        }
    } else {
        d1 = e_.draft_lanes(rq);
    }
    cost_.observe(cost_.call_ms, e_.last_draft_ms / rq.size(), .01, 100.);
    ++last_calls;
    int deepest = 0;
    for (size_t g = 0; g < ng; ++g) {
        BatchLane& L = *lanes[(size_t) going[g]];
        const int d = plan[g];
        Dist q1;
        d1[g] = finish(g, d1[g], q1);
        if (d == 0) {
            L.shadow = d1[g];
            L.shadow_q = q1;
        }
        if (!look[g].empty() && look[g][0] == d1[g]) {   // the lookup stands behind the draft layer's d1, as alone
            L.drafts.assign(look[g].begin(), look[g].begin() + d);
            L.qs.assign((size_t) d, Dist{});
            if (d > 0) L.qs[0] = std::move(q1);
            continue;
        }
        k[g] = std::min(d, chain_room[g]);
        if (k[g] == 0) continue;
        ++L.chains;
        L.chain = true;
        L.drafts = {d1[g]};
        L.qs.clear();
        L.qs.push_back(std::move(q1));
        deepest = std::max(deepest, k[g]);
    }
    // O-13.3 tail chain fast path: when lookup candidates forced step 0 to run first, execute all remaining
    // greedy steps j = 1 .. deepest - 1 in a single cudaGraphLaunch when deepest >= 3.
    int start_j = 1;
    if (mtp_graph_chain_ && deepest >= 3) {
        std::vector<size_t> who;
        std::vector<Engine::DraftReq> cr;
        std::vector<int> tail_steps;
        bool tail_greedy = true;
        for (size_t g = 0; g < ng; ++g) {
            if (k[g] <= 1) continue;
            if (samp[g] || pen[g]) {
                tail_greedy = false;
                break;
            }
            BatchLane& L = *lanes[(size_t) going[g]];
            Engine::DraftReq q;
            q.lane = L.lane, q.T = 1, q.from_main = false, q.src_row = prev_row[g], q.pos0 = p[g] + used[g], q.tokens = {L.drafts.back()};
            q.cands = false;
            cr.push_back(std::move(q));
            who.push_back(g);
            tail_steps.push_back(k[g] - 1);
        }
        if (tail_greedy && !cr.empty()) {
            std::vector<std::vector<int>> tail_out;
            std::vector<int> dj;
            bool tail_ran = false;
            {
                MtpChainGuard guard(tail_steps.data(), (int) tail_steps.size());
                dj = e_.draft_lanes(cr);
                tail_ran = mtp_chain_take(tail_out);
            }
            if (tail_ran && tail_out.size() == who.size()) {
                int total_steps = 0;
                for (int st : tail_steps) total_steps += st;
                cost_.observe(cost_.chain_ms, e_.last_draft_ms / std::max(1, total_steps), .01, 100.);
                ++last_calls;
                for (size_t n = 0; n < who.size(); ++n) {
                    BatchLane& L = *lanes[(size_t) going[who[n]]];
                    L.drafts.insert(L.drafts.end(), tail_out[n].begin(), tail_out[n].end());
                    L.qs.resize(L.drafts.size());
                }
                return;
            }
            // Fell back to single-step execution of j = 1: apply dj so step 1 is not duplicated.
            cost_.observe(cost_.chain_ms, e_.last_draft_ms / cr.size(), .01, 100.);
            ++last_calls;
            for (size_t n = 0; n < who.size(); ++n) {
                const size_t g = who[n];
                BatchLane& L = *lanes[(size_t) going[g]];
                L.drafts.push_back(dj[n]);
                L.qs.push_back(Dist{});
                prev_row[g] = (int) n;
            }
            start_j = 2;
        }
    }
    for (int j = start_j; j < deepest; ++j) {   // chain step j for the lanes whose chain goes that far
        std::vector<size_t> who;
        std::vector<Engine::DraftReq> cr;
        std::vector<Engine::Penalties::Row> crow;
        crow.reserve(ng);   // (the requests point into it)
        for (size_t g = 0; g < ng; ++g) {
            if (k[g] <= j) continue;
            BatchLane& L = *lanes[(size_t) going[g]];
            Engine::DraftReq q;
            q.lane = L.lane, q.T = 1, q.from_main = false, q.src_row = prev_row[g], q.pos0 = p[g] + used[g] - 1 + j, q.tokens = {L.drafts.back()};
            if (pen[g]) {
                pen_seq[g].push_back(L.drafts.back());
                crow.push_back(penalty_row(pen_seq[g], L.s));
                q.pen = &crow.back();
            }
            q.cands = samp[g];
            cr.push_back(std::move(q));
            who.push_back(g);
        }
        if (cr.empty()) break;
        std::vector<int> dj = e_.draft_lanes(cr);
        cost_.observe(cost_.chain_ms, e_.last_draft_ms / cr.size(), .01, 100.);
        ++last_calls;
        for (size_t n = 0; n < who.size(); ++n) {
            const size_t g = who[n];
            BatchLane& L = *lanes[(size_t) going[g]];
            Dist q;
            // the candidates of request n are last_lane_cands[n]: finish() indexes by lane position in going, so map it
            if (samp[g]) {
                std::uniform_real_distribution<double> unif(0.0, 1.0);
                q = make_dist(e_.last_lane_cands[n], L.s);
                dj[n] = draw(q, unif(L.rng));
            }
            if (!keep_sampled_draft(samp[g], L.s.spec_min_p, q.prob(dj[n]))) {
                k[g] = j;
                continue;
            }
            L.drafts.push_back(dj[n]);
            L.qs.push_back(std::move(q));
            prev_row[g] = (int) n;   // this lane's row in the window just run
        }
    }
}

// the drafts of the lanes still going from DFlash2: one drafter round for each (launched together), then as draft_batched sorts them out: a lookup that
// begins with the round's first draft stands, else the round's drafts up to the plan (and the selector's confidence or structured multi-lane cutoff)
void BatchDecoder::draft_df2(const std::vector<BatchLane*>& lanes, const std::vector<int>& going, const std::vector<int>& r0, const std::vector<std::vector<int>>& got,
                             const std::vector<std::vector<int>>& look, const std::vector<int>& plan, const std::vector<int>& chain_room,
                             const std::vector<RowOffer>& offers, const std::vector<std::vector<int>>& held) {
    const int eff_refresh = (df2_cost_v2_ && df2_defer_) ? std::min(df2_refresh_, 4) : df2_refresh_;
    std::vector<Engine::Df2Req> rq;
    std::vector<size_t> who;   // index into going of each request
    for (size_t g = 0; g < going.size(); ++g) {
        const int i = going[g];
        BatchLane& L = *lanes[(size_t) i];
        Engine::Df2Req q;
        q.lane = L.lane, q.row0 = r0[(size_t) i], q.used = (int) got[(size_t) i].size(), q.pos0 = e_.lane_pos(L.lane) - q.used, q.anchor = L.ctx.back();
        if (df2_defer_ && plan[g] == 0 && ++L.idle < eff_refresh) {
            e_.df2_defer(q);   // the rows' taps are kept for the drafter's next round
            continue;
        }
        L.idle = 0;
        rq.push_back(q);
        who.push_back(g);
    }
    if (trace_) std::fprintf(stderr, "batch df2: run=%zu defer=%zu\n", rq.size(), going.size() - rq.size());
    if (rq.empty()) return;
    {
#if FNX_DF2
        const bool all_greedy = std::all_of(who.begin(), who.end(), [&](size_t g) { return lanes[(size_t) going[g]]->s.temperature <= 0.f; });
        struct GreedyScope {
            explicit GreedyScope(bool g) { df2::set_greedy_hint(g); }
            ~GreedyScope() { df2::set_greedy_hint(true); }
        } greedy_scope(all_greedy);
#endif
        e_.df2_draft(rq);
    }
    if (trace_) std::fprintf(stderr, "batch df2: core=%.3f catchup=%.3f total=%.3f\n",
                             e_.last_df2_core_ms, e_.last_df2_catchup_ms, e_.last_df2_ms);
    const double df2_sample_ms = (df2_ema_pure_ && e_.last_df2_core_ms > 0.0) ? e_.last_df2_core_ms : e_.last_df2_ms;
    cost_.observe_df2((int) rq.size(), df2_sample_ms);
    ++last_calls;
    const bool long_ctx_align4 = env_int("FNX_DF2_LONG_CTX_ALIGN4", 1) != 0;
    const int long_ctx_pos = (int) std::max<long long>(1024, env_int("FNX_DF2_LONG_CTX_POS", 32768));
    const double align4_pen_ms = std::max(0.0, env_num("FNX_DF2_ALIGN4_PENALTY_MS", 4.0));
    int max_lane_pos = 0;
    for (int i : going) max_lane_pos = std::max(max_lane_pos, e_.lane_pos(lanes[(size_t) i]->lane));
    const bool prefer_align4 = long_ctx_align4 && max_lane_pos >= long_ctx_pos;
    if ((df2_layout_cutoff_ || prefer_align4) && going.size() >= 2 && fixed_ < 0) {
        // O-12.3 / V3-08: Avoid per-lane jagged cutoffs that thrash CUDA graph cache, add group_ms penalties,
        // or break sg.r0[i] % 4 == 0 grouped 256K QSA selection on long contexts (>= 32K).
        const size_t ng = going.size();
        std::vector<std::vector<double>> reach(ng);
        std::vector<int> caps(ng, 0);
        std::vector<int> fixed_k(ng, 0);   // deferred lanes default to 0
        std::vector<int> req_of(ng, -1);
        for (size_t n = 0; n < who.size(); ++n) {
            const size_t g = who[n];
            BatchLane& L = *lanes[(size_t) going[g]];
            const Engine::Df2Req& q = rq[n];
            const int d = plan[g];
            req_of[g] = (int) n;
            if (!look[g].empty() && look[g][0] == q.tokens[0]) {
                const int lk = std::min(d, (int) look[g].size());
                fixed_k[g] = lk;
                caps[g] = lk;
                reach[g] = offers[g].reach;
                L.drafts.assign(look[g].begin(), look[g].begin() + lk);
                L.qs.assign((size_t) lk, Dist{});
                continue;
            }
            if (d == 0) {
                L.shadow = q.tokens[0];
                L.shadow_q = Dist{};
                fixed_k[g] = 0;
                continue;
            }
            fixed_k[g] = -1;
            const int lim = std::min({chain_room[g], df2::kDrafts, MAXT - 1});
            caps[g] = lim;
            reach[g].resize((size_t) lim);
            double cum = 1.0;
            for (int j = 0; j < lim; ++j) {
                cum *= std::clamp((double) q.probs[j], 0.0, 1.0);
                reach[g][(size_t) j] = cum;
            }
        }
        const double base_ms = cost_.round_ms + cost_.rows_ms((int) ng) + cost_.df2_round_ms((int) rq.size());
        const std::vector<int> cut_plan = choose_df2_layout(reach, caps, fixed_k, MAXT, base_ms, cost_, held,
                                                            capture_ms_ / horizon_, prefer_align4,
                                                            prefer_align4 ? align4_pen_ms : 0.0);
        for (size_t g = 0; g < ng; ++g) {
            if (fixed_k[g] >= 0 || req_of[g] < 0) continue;
            BatchLane& L = *lanes[(size_t) going[g]];
            const Engine::Df2Req& q = rq[(size_t) req_of[g]];
            const int k = cut_plan[g];
            if (k == 0) {
                L.shadow = q.tokens[0];
                L.shadow_q = Dist{};
                continue;
            }
            ++L.chains;
            L.chain = true;
            L.drafts.assign(q.tokens, q.tokens + k);
            L.qs.assign((size_t) k, Dist{});
        }
        return;
    }
    for (size_t n = 0; n < who.size(); ++n) {
        const size_t g = who[n];
        BatchLane& L = *lanes[(size_t) going[g]];
        const Engine::Df2Req& q = rq[n];
        const int d = plan[g];
        if (d == 0) {
            L.shadow = q.tokens[0];
            L.shadow_q = Dist{};
        }
        if (!look[g].empty() && look[g][0] == q.tokens[0]) {
            L.drafts.assign(look[g].begin(), look[g].begin() + d);
            L.qs.assign((size_t) d, Dist{});
            continue;
        }
        int k = std::min(d, chain_room[g]), cut = 0;
        double cum = 1.0;
        for (; cut < q.valid; ++cut) {
            cum *= (double) q.probs[cut];
            if (cum < df2_conf_) break;
        }
        k = std::min(k, cut);
        if (k == 0) continue;
        ++L.chains;
        L.chain = true;
        L.drafts.assign(q.tokens, q.tokens + k);
        L.qs.assign((size_t) k, Dist{});
    }
}

}  // namespace fnx
