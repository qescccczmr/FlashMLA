#include "../phase1.h"
#include "../phase1.cuh"

namespace sm100::fwd_for_small_topk::head128 {

template void run_fwd_for_small_topk_phase1_kernel<SparseAttnFwdMode::Prefill, 576>(const SparseAttnFwdParams& params);

// Empty partials carry FlashMLA's +inf LSE sentinel. Exclude them
// before max/subtract. Each CTA merges one (query row, head).
static __global__ void merge_h96(SparseAttnFwdParams p, int splits,
        cutlass::bfloat16_t* out, float* maxima, float* lse) {
    const int h = blockIdx.x % 96;
    const int row = blockIdx.x / 96;
    const int base = row * splits * 96 + h;
    __shared__ float weights[8];
    if (threadIdx.x == 0) {
        float peak = -CUDART_INF_F, hi = -CUDART_INF_F;
        for (int i = 0; i < splits; ++i) {
            int j = base + i * 96;
            if (p.lse[j] != CUDART_INF_F) {
                hi = fmaxf(hi, p.lse[j]);
                peak = fmaxf(peak, p.max_logits[j]);
            }
        }
        float denom = 0;
        for (int i = 0; i < splits; ++i) {
            float v = p.lse[base + i*96];
            weights[i] = v == CUDART_INF_F ? 0.f : expf(v - hi);
            denom += weights[i];
        }
        if (denom > 0)
            for (int i = 0; i < splits; ++i) weights[i] /= denom;
        maxima[blockIdx.x] = peak;
        lse[blockIdx.x] = denom > 0 ? hi + logf(denom) : CUDART_INF_F;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < 512; d += blockDim.x) {
        float sum = 0;
        for (int i = 0; i < splits; ++i)
            if (weights[i] != 0)
                sum += weights[i] * float(p.out[size_t(base + i*96)*512 + d]);
        out[size_t(blockIdx.x)*512 + d] = cutlass::bfloat16_t(sum);
    }
}

void merge_kimi(const SparseAttnFwdParams& p, int splits,
                cutlass::bfloat16_t* out, float* maxima, float* lse) {
    merge_h96<<<p.s_q*96, 128, 0, p.stream>>>(p, splits, out, maxima, lse);
    KU_CUDA_CHECK(cudaGetLastError());
}

}
