#pragma once

#include "params.h"

namespace sm100::fwd_for_small_topk::head128 {

// Grid is a function of static shape only. Each row divides its live
// 64-token tiles across these clusters at replay time.
inline int kimi_splits(int rows, int capacity) {
    int n = rows <= 8 ? 8 : rows <= 16 ? 4 : rows <= 32 ? 2 : 1;
    while (n > 1 && n * 64 > capacity) n /= 2;
    return n;
}

void merge_kimi(const SparseAttnFwdParams& p, int splits,
                cutlass::bfloat16_t* out, float* maxima, float* lse);

template<SparseAttnFwdMode FWD_MODE, int D_QK>
void run_fwd_for_small_topk_phase1_kernel(const SparseFwdArgT<FWD_MODE>& params);

}
