#pragma once

#include "../../../params.h"

namespace sm90::fwd {

template<int D_QK, bool HAVE_TOPK_LENGTH>
void run_fwd_phase1_kernel(const SparseAttnFwdParams& params);

template<int D_QK, int H_Q_STATIC>
void run_fwd_prefix_valid_phase1_kernel(const SparseAttnFwdParams& params);

template<int D_QK, int H_Q_STATIC>
void run_fwd_prefix_valid_chunk_phase1_kernel(const SparseAttnFwdParams& params);

}
