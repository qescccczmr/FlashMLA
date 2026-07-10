#include "fwd.h"

#include <stdexcept>

#include "phase1.h"

namespace sm90 {

void run_fwd_kernel(const SparseAttnFwdParams& params) {
    const bool have_topk_length = params.topk_length != nullptr;
    const bool use_prefix_valid = (params.shared_topk > 0 || params.prefix_q_per_request > 0) && !have_topk_length;

    // Dispatch based on d_qk dimension and presence of topk_length
    if (params.d_qk == 512) {
        if (have_topk_length) {
            sm90::fwd::run_fwd_phase1_kernel<512, true>(params);
        } else {
            if (use_prefix_valid) {
                if (params.h_q == 64) {
                    if (params.prefix_q_per_request > 0) {
                        sm90::fwd::run_fwd_prefix_valid_chunk_phase1_kernel<512, 64>(params);
                    } else {
                        sm90::fwd::run_fwd_prefix_valid_phase1_kernel<512, 64>(params);
                    }
                } else {
                    if (params.prefix_q_per_request > 0) {
                        sm90::fwd::run_fwd_prefix_valid_chunk_phase1_kernel<512, 128>(params);
                    } else {
                        sm90::fwd::run_fwd_prefix_valid_phase1_kernel<512, 128>(params);
                    }
                }
            } else {
                sm90::fwd::run_fwd_phase1_kernel<512, false>(params);
            }
        }
    } else if (params.d_qk == 576) {
        if (have_topk_length) {
            sm90::fwd::run_fwd_phase1_kernel<576, true>(params);
        } else {
            if (use_prefix_valid) {
                if (params.h_q == 64) {
                    if (params.prefix_q_per_request > 0) {
                        sm90::fwd::run_fwd_prefix_valid_chunk_phase1_kernel<576, 64>(params);
                    } else {
                        sm90::fwd::run_fwd_prefix_valid_phase1_kernel<576, 64>(params);
                    }
                } else {
                    if (params.prefix_q_per_request > 0) {
                        sm90::fwd::run_fwd_prefix_valid_chunk_phase1_kernel<576, 128>(params);
                    } else {
                        sm90::fwd::run_fwd_prefix_valid_phase1_kernel<576, 128>(params);
                    }
                }
            } else {
                sm90::fwd::run_fwd_phase1_kernel<576, false>(params);
            }
        }
    } else {
        throw std::runtime_error("Unsupported d_qk value in sparse attention fwd kernel");
    }
}

}  // namespace sm90
