#include "../phase1.h"
#include "../phase1.cuh"

namespace sm90::fwd {

template void run_fwd_phase1_kernel<576, false>(const SparseAttnFwdParams& params);
template void run_fwd_prefix_valid_phase1_kernel<576, 64>(const SparseAttnFwdParams& params);
template void run_fwd_prefix_valid_phase1_kernel<576, 128>(const SparseAttnFwdParams& params);
template void run_fwd_prefix_valid_chunk_phase1_kernel<576, 64>(const SparseAttnFwdParams& params);
template void run_fwd_prefix_valid_chunk_phase1_kernel<576, 128>(const SparseAttnFwdParams& params);

}
