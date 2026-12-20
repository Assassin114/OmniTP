// sfnx_input_test: sfnx's stdin handling (sfnx_input.hpp) on scripted input, no GPU: which request each STOP, BSTOP
// and BYIELD acts on, whatever order the lines come in and however long a request waits in the queue.
//
//   bin/sfnx_input_test
#include "sfnx_input.hpp"

#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    std::printf("%-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

// the queued lines of `script` (all of it read first: the engine had not reached any of them), with their numbers
struct Fed {
    sfnx::Input in;
    std::vector<std::pair<std::string, long>> q;
    explicit Fed(const std::string& script) {
        std::istringstream is(script);
        in.run(is);
        std::string line;
        long n = 0;
        while (in.next(line, n, false)) q.emplace_back(line, n);
    }
};

}  // namespace

int main() {
    expect(sfnx::auto_skip_mtp(true, 4, 4, 0, false) && sfnx::auto_skip_mtp(true, 8, 4, 0, false) &&
           sfnx::auto_skip_mtp(true, 4, 6, 0, false) && sfnx::auto_skip_mtp(true, 4, 4, 12, false) &&
           sfnx::auto_skip_mtp(true, 16, 1, 15, false),
           "V3-10: mixed Q4 batch>=4 spec>0 allows low-residency skip (with or without lookup)");
    expect(!sfnx::auto_skip_mtp(true, 1, 4, 0, false) && !sfnx::auto_skip_mtp(true, 3, 4, 0, false) &&
           !sfnx::auto_skip_mtp(false, 4, 4, 0, false) && !sfnx::auto_skip_mtp(true, 4, 0, 0, false) &&
           !sfnx::auto_skip_mtp(true, 4, 4, 0, true),
           "keep MTP for batch<4, other models, spec==0 and explicit vocab");
    {
        Fed f("GEN 5 1,2\nBGEN 1 5 3\nQUIT\n");
        expect(f.q.size() == 3 && f.q[0].second == 1 && f.q[1].second == 2 && f.q[2].second == 0,
               "requests numbered in arrival order, other lines 0");
        expect(f.in.closed(), "closed at the end of input with the queue drained");
    }
    {
        Fed f("STOP\nGEN 5 1,2\n");
        f.in.begin(f.q[0].second);
        expect(!f.in.stop_now, "a STOP before a GEN's line does not stop it");
        f.in.end();
    }
    {
        Fed f("GEN 5 1,2\nSTOP\n");
        f.in.begin(f.q[0].second);
        expect(f.in.stop_now, "a STOP after a GEN's line stops it, though the engine reaches it later");
        f.in.end();
        expect(!f.in.stop_now, "stop_now is down between requests");
    }
    {
        // the case that clearing on arrival got wrong: A runs, STOP is meant for it, and B's line comes in before the
        // engine looks at the flag
        Fed f("GEN 5 1\n");
        f.in.begin(f.q[0].second);
        std::istringstream more("STOP\nGEN 5 2\n");
        f.in.run(more);
        expect(f.in.stop_now, "a STOP for the running request survives the next request's line");
        f.in.end();
        std::string line;
        long n = 0;
        f.in.next(line, n, false);
        f.in.begin(n);
        expect(!f.in.stop_now, "... and the request whose line came after it is not stopped");
        f.in.end();
    }
    {
        // a STOP after two queued lines: for the latest only (the front end sends a request's line and its STOP under one
        // control lock; the older line is another client's request)
        Fed f("GEN 5 1\nGEN 5 2\nSTOP\n");
        f.in.begin(f.q[0].second);
        const bool first = f.in.stop_now;
        f.in.end();
        f.in.begin(f.q[1].second);
        expect(!first && f.in.stop_now, "a STOP after two queued requests' lines stops the latest and not the older one");
        f.in.end();
    }
    {
        // a STOP while an older request runs and a newer line is queued: for the newer one, not the running one
        Fed f("GEN 5 1\nGEN 5 2\n");
        f.in.begin(f.q[0].second);
        std::istringstream more("STOP\n");
        f.in.run(more);
        expect(!f.in.stop_now, "a STOP for the latest line does not stop an older running request");
        f.in.end();
        f.in.begin(f.q[1].second);
        expect(f.in.stop_now, "... and stops the latest when it begins");
        f.in.end();
    }
    {
        Fed f("BSTOP 2\nBYIELD 2\nBGEN 2 5 1\n");
        const long n = f.q[0].second;
        expect(!f.in.bstopped(2, n) && !f.in.yielded(2, n), "BSTOP / BYIELD before a slot's BGEN line do not act on it");
    }
    {
        Fed f("BGEN 2 5 1\nBGEN 3 5 1\nBSTOP 2\nBYIELD 3\n");
        const long a = f.q[0].second, b = f.q[1].second;
        expect(f.in.bstopped(2, a) && !f.in.bstopped(3, b), "BSTOP acts on its own slot's request only");
        expect(f.in.yielded(3, b) && !f.in.yielded(2, a), "BYIELD acts on its own slot's request only");
    }
    {
        Fed f("BGEN 2 5 1\nBSTOP 2\nBGEN 2 5 9\n");
        expect(f.in.bstopped(2, f.q[0].second) && !f.in.bstopped(2, f.q[1].second),
               "a slot's next BGEN is not stopped by the BSTOP for the one before");
    }
    {
        Fed f("GEN 5 1,2\nBYIELD 4\n");
        expect(f.in.solo_yield(f.q[0].second) == 4, "BYIELD after a GEN's line gives its read way into the slot named");
    }
    {
        Fed f("BYIELD 4\nGEN 5 1,2\n");
        expect(f.in.solo_yield(f.q[0].second) == -1, "a BYIELD before a GEN's line does not act on it");
    }
    {
        Fed f("GEN 5 1\nBYIELD 4\nGEN 5 2\n");
        expect(f.in.solo_yield(f.q[1].second) == -1, "a BYIELD for one GEN does not act on the next");
    }
    {
        Fed f("GEN 5 1\nBGEN 3 5 1\nBYIELD 3\n");
        // a BYIELD names a slot: for BGEN 3 it is that read's; the solo request before it is not on the control lines
        // then (the front end sends one request's control lines at a time), so its number is behind
        expect(f.in.yielded(3, f.q[1].second), "BYIELD for a BGEN's slot acts on that BGEN");
    }
    {
        Fed f("BGEN 16 5 1\nBSTOP 16\nBYIELD 16\nBYIELD -1\nGEN 5 1\n");
        expect(f.q.size() == 1 && f.q[0].first == "GEN 5 1", "BGEN / BSTOP / BYIELD outside the slots are dropped");
        expect(f.q[0].second == 1, "and take no request number");
    }
    {
        // "BSTOP x" has no slot number: it is no control line, so it is queued (the engine answers ERR for it)
        Fed f("BSTOP x\n");
        expect(f.q.size() == 1 && f.q[0].second == 0, "a malformed BSTOP is queued as a line, not a request");
    }
    {
        Fed f("GEN 5 1\r\nSTOP\r\n");
        f.in.begin(f.q[0].second);
        expect(f.q[0].first == "GEN 5 1" && f.in.stop_now, "CRLF line ends");
        f.in.end();
    }
    {
        Fed f("BGEN 15 5 1\nBSTOP 15\nBYIELD 15\n");
        expect(f.q.size() == 1 && f.q[0].first == "BGEN 15 5 1" &&
               f.in.bstopped(15, f.q[0].second) && f.in.yielded(15, f.q[0].second),
               "the last slot accepts BGEN, BSTOP and BYIELD");
    }
    {
        using sfnx::use_batch_drafts;
        expect(use_batch_drafts(4, 4, 16, true) && !use_batch_drafts(5, 4, 16, true),
               "drafts allowed through the cutoff");
        expect(!use_batch_drafts(1, 0, 16, true) && !use_batch_drafts(16, 16, 16, true),
               "zero cutoff and a full target window disable drafts");
        expect(!use_batch_drafts(1, 4, 16, false) && use_batch_drafts(1, 4, 16, true),
               "falling concurrency cannot resume stale drafts; a fresh read can");
    }
    {
        // O-13.2: Effective DFlash2 max_drafts calculation
        expect(sfnx::compute_df2_max_drafts(7, 1, 16, 7) == 7 &&
               sfnx::compute_df2_max_drafts(6, 4, 16, 7) == 4 &&
               sfnx::compute_df2_max_drafts(6, 8, 16, 7) == 2 &&
               sfnx::compute_df2_max_drafts(3, 4, 16, 7) == 3,
               "compute_df2_max_drafts scales cleanly with batch size and K");
    }
    {
        // O-14.2 / F-10: Adaptive concurrent prefill chunking policy
        expect(sfnx::adaptive_conc_pass_rows(1024, true, 4096, 512, true, false) == 4096 &&
               sfnx::adaptive_conc_pass_rows(4096, true, 8192, 512, true, false, false) == 8192,
               "spilled model raises concurrent prefill chunk to pf_pass_rows (4096/8192)");
        expect(sfnx::adaptive_conc_pass_rows(1024, false, 4096, 512, true, false, false) == 512 &&
               sfnx::adaptive_conc_pass_rows(4096, false, 4096, 512, true, false, false) == 512 &&
               sfnx::adaptive_conc_pass_rows(16384, false, 4096, 512, true, false, false) == 512,
               "resident model keeps base 512 pass rows under default auto-adapt (Qwen4 zero-regression)");
        expect(sfnx::adaptive_conc_pass_rows(1024, false, 4096, 512, true, false, true) == 512 &&
               sfnx::adaptive_conc_pass_rows(4096, false, 4096, 512, true, false, true) == 1024 &&
               sfnx::adaptive_conc_pass_rows(12000, false, 4096, 512, true, false, true) == 2048,
               "resident model tiers concurrent prefill chunk by prompt length when explicitly adapted");
        expect(sfnx::adaptive_conc_pass_rows(12000, true, 4096, 512, false, false) == 512 &&
               sfnx::adaptive_conc_pass_rows(12000, true, 4096, 768, true, true) == 768,
               "FNX_CONC_ADAPT=0 or explicit FNX_CONC_PASS_ROWS keeps fixed chunk size");
    }
    {
        // F-11 / V3-10: Tiered residency-aware concurrent draft slot gate
        expect(sfnx::residency_draft_max_slots(4, 1.0, true, 0.55, 1, 8) == 4 &&
               sfnx::residency_draft_max_slots(8, 0.82, true, 0.55, 1, 8) == 8 &&
               sfnx::residency_draft_max_slots(8, 0.90, true, 0.55, 1, 8) == 8,
               "high residency (>=0.82) preserves base_max draft slots");
        expect(sfnx::residency_draft_max_slots(8, 0.75, true, 0.55, 1, 4) == 4 &&
               sfnx::residency_draft_max_slots(4, 0.70, true, 0.55, 1, 5) == 4 &&
               sfnx::residency_draft_max_slots(8, 0.75, true, 0.55, 1, 6) == 0 &&
               sfnx::residency_draft_max_slots(4, 0.81, true, 0.55, 1, 8) == 0,
               "mid residency [0.55, 0.82) caps at 4 for <6 active slots and drops to 0 for >=6 active slots");
        expect(sfnx::residency_draft_max_slots(4, 0.416, true, 0.55, 1, 4) == 1 &&
               sfnx::residency_draft_max_slots(4, 0.416, true, 0.55, 1, 8) == 1 &&
               sfnx::residency_draft_max_slots(4, 0.416, true, 0.55, 0, 4) == 0 &&
               sfnx::residency_draft_max_slots(4, 0.416, false, 0.55, 1, 8) == 4,
               "low residency (<0.55) tightens to low_res_slots unless gate is disabled");
    }
    {
        // O-14.3: Binary long-prompt framing (@bin:<count>) with tricky bytes (\n, \r, Ctrl+Z 0x1A, NUL)
        auto pack_le = [](const std::vector<int>& ids) {
            std::string s(ids.size() * 4u, '\0');
            for (size_t i = 0; i < ids.size(); ++i) {
                const uint32_t u = (uint32_t) (int32_t) ids[i];
                s[i * 4u] = (char) (u & 0xffu);
                s[i * 4u + 1u] = (char) ((u >> 8) & 0xffu);
                s[i * 4u + 2u] = (char) ((u >> 16) & 0xffu);
                s[i * 4u + 3u] = (char) ((u >> 24) & 0xffu);
            }
            return s;
        };
        const std::vector<int> tricky = {0, 10, 13, 26, 0x0a0d1a00, 248319};
        const std::vector<int> bco_ids = {100, 200, 300, 400};
        std::string stream;
        stream += "BCO 1 @bin:4\n" + pack_le(bco_ids);
        stream += "BGEN 2 32 temperature=0.7 @bin:6\n" + pack_le(tricky);
        stream += "BSTOP 2\n";
        stream += "BGEN 16 5 @bin:2\n" + pack_le({7, 8});   // out-of-range slot must still drain its 8 payload bytes
        stream += "GEN 5 11,22,33\n";
        stream += "STOP\n";
        std::istringstream is(stream);
        sfnx::Input in;
        in.run(is);
        std::string l1, l2, l3;
        std::vector<int> b1, b2, b3;
        long n1 = -1, n2 = -1, n3 = -1;
        const bool ok1 = in.next(l1, b1, n1, false);
        const bool ok2 = in.next(l2, b2, n2, false);
        const bool ok3 = in.next(l3, b3, n3, false);
        expect(ok1 && l1 == "BCO 1 @bin:4" && n1 == 0 && b1 == bco_ids,
               "binary BCO frame decoded without consuming a request sequence number");
        expect(ok2 && l2 == "BGEN 2 32 temperature=0.7 @bin:6" && n2 == 1 && b2 == tricky && in.bstopped(2, n2),
               "binary BGEN payload preserves tricky bytes and pairs with following BSTOP");
        expect(ok3 && l3 == "GEN 5 11,22,33" && n3 == 2 && b3.empty(),
               "invalid-slot binary frame drains cleanly before subsequent CSV GEN");
        in.begin(n3);
        expect(in.stop_now, "STOP after binary+CSV mix still stops the latest request");
        in.end();

        // Large 16384-token binary prompt round-trip
        std::vector<int> big(16384);
        for (int i = 0; i < 16384; ++i) big[(size_t) i] = (i * 17) % 248320;
        std::istringstream is_big("GEN 64 @bin:16384\n" + pack_le(big) + "QUIT\n");
        sfnx::Input in_big;
        in_big.run(is_big);
        std::string lb, lq;
        std::vector<int> bb, bq;
        long nb = -1, nq = -1;
        const bool got_big = in_big.next(lb, bb, nb, false) && in_big.next(lq, bq, nq, false);
        expect(got_big && lb == "GEN 64 @bin:16384" && nb == 1 && bb == big && lq == "QUIT" && nq == 0,
               "16384-token binary prompt round-trips bit-exact before QUIT");

        // Truncated binary payload terminates cleanly without enqueueing corrupt request
        std::istringstream is_trunc("GEN 5 @bin:4\n1234");
        sfnx::Input in_trunc;
        in_trunc.run(is_trunc);
        std::string lt;
        std::vector<int> bt;
        long nt = -1;
        expect(!in_trunc.next(lt, bt, nt, false) && in_trunc.closed(),
               "truncated binary prompt closes cleanly without enqueuing corrupt data");
    }
    std::printf(failures ? "sfnx_input_test: %d FAILED\n" : "sfnx_input_test: all ok\n", failures);
    return failures ? 1 : 0;
}
