// Multi-token expert gate|up, including the shared expert's down projection.
namespace {


template <GgmlType TA, int G, int TT>
__global__ void __launch_bounds__(Q8S_THREADS) k_moe_gu_k(MoeW w, const Job* jobs, const int* njobs,
                                                         const block_q8_1* y, float* out, ShexpDown sd, int sd_grid_rows, int T) {
    int ji = blockIdx.y;
    if constexpr (TT > 0) {
        const int sd_rows = sd_grid_rows * ((T + TT - 1) / TT);
        if (ji < sd_rows) {
            shexp_down_tile<TT>(sd, ji, sd_grid_rows, T);
            return;
        }
        ji -= sd_rows;
    }
    if (ji >= *njobs) return;
    __shared__ Job job;
    if (threadIdx.x == 0) job = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * (Q8S_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const char* wr = moe_expert(w, job.w) + (size_t) (live ? row : 0) * w.row_a;
    moe_k_row<TA, G, N / qtraits<TA>::qk>(wr, N / qtraits<TA>::qk, job, y, job.y, N / 32, live, row, out, w.nrows);
}

template <GgmlType TA, int G>
void gu_k_launch_lanes(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out,
                       cudaStream_t stream, const ShexpDown& sd) {
    constexpr int rows = Q8S_THREADS / G;
    const int gx = (w.nrows + rows - 1) / rows;
    if (!sd.rows) {
        k_moe_gu_k<TA, G, 0><<<dim3(gx, njobs_max), Q8S_THREADS, 0, stream>>>(w, jobs, njobs, y, out, sd, 0, T);
        return;
    }
    const int sd_blocks = (sd.rows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
    const int sd_rows = (sd_blocks + gx - 1) / gx;
    // A 16-token shared projection raises the register count of every block.
    // Give the shared expert an additional tile instead, in the same launch.
    moe_k_tier<8>(T, [&](auto tier) {
        constexpr int TT = decltype(tier)::value;
        const int tiles = (T + TT - 1) / TT;
        k_moe_gu_k<TA, G, TT><<<dim3(gx, njobs_max + sd_rows * tiles), Q8S_THREADS, 0, stream>>>(
            w, jobs, njobs, y, out, sd, sd_rows, T);
    });
}

template <GgmlType TA>
void gu_k_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out,
                 cudaStream_t stream, const ShexpDown& sd = {}, bool wide_iq4 = false) {
    if constexpr (TA == T_IQ4_XS && FNX_Q4_35B && FNX_ARCH == 75) {
        static_assert((N / qtraits<TA>::qk) % (32 / moe_k_groups<TA>) == 0);
        if (wide_iq4) {
            gu_k_launch_lanes<TA, 32>(T, w, jobs, njobs, njobs_max, y, out, stream, sd);
            return;
        }
    }
    constexpr int G = TA == T_Q6_K ? 32 : 16;
    static_assert(N % qtraits<TA>::qk == 0 && (N / qtraits<TA>::qk) % (G / moe_k_groups<TA>) == 0);
    gu_k_launch_lanes<TA, G>(T, w, jobs, njobs, njobs_max, y, out, stream, sd);
}
}  // namespace
