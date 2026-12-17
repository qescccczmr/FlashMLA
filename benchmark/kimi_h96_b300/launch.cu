#include "launch.h"

#include <cmath>
#include <cstdint>
#include <string>
#include "sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.cuh"

namespace k = sm100::fwd_for_small_topk::head128;
using Control = k::KernelTemplate<SparseAttnFwdMode::Prefill, 576, true, 2>;
using Production = k::KernelTemplate<SparseAttnFwdMode::Prefill, 576, true>;
static_assert(Control::NUM_K_BUFS == 2 && !Control::ALIAS_Q);
static_assert(Production::NUM_K_BUFS == 3 && Production::ALIAS_Q);
static_assert(Control::NUM_RAW_K_BUFS == Production::NUM_RAW_K_BUFS);

extern "C" int kimi_bench_splits(int rows, int capacity) {
    return k::kimi_splits(rows, capacity);
}

extern "C" const char* kimi_bench_launch(
        int stages, int rows, int slots, int page_size, int page_pitch, int capacity,
        float scale, void* q, void* cache, void* ids, void* lengths,
        void* out, void* lse, void* partial, void* partial_lse, void* stream) {
    using Bf = cutlass::bfloat16_t;
    if ((stages != 2 && stages != 3) || rows <= 0 || rows > INT32_MAX / (96 * 576) ||
        capacity <= 0 || capacity % k::KIMI_TOPK_TILE || rows > INT32_MAX / capacity ||
        slots <= 0 || page_size <= 0 || slots % page_size || page_pitch < page_size ||
        int64_t(slots / page_size - 1) * page_pitch + page_size > INT32_MAX ||
        !std::isfinite(scale) || scale <= 0 || !q || !cache || !ids || !out || !lse)
        return "invalid H96 benchmark arguments";
    const int splits = k::kimi_splits(rows, capacity);
    if (splits > 1 && (!partial || !partial_lse)) return "missing split workspace";
    k::KimiPagedParams p{};
    p.s_q = rows; p.s_kv = slots; p.h_q = k::KIMI_HEADS; p.h_kv = 1;
    p.d_qk = 576; p.d_v = 512; p.topk = capacity;
    p.sm_scale = scale; p.sm_scale_div_log2 = scale * 1.44269504089f;
    p.q = static_cast<Bf*>(q);
    p.records = static_cast<uint8_t*>(cache);
    p.indices = static_cast<int*>(ids);
    p.topk_length = static_cast<int*>(lengths);
    p.rows_per_length = 1;
    p.page_size = page_size; p.page_pitch = page_pitch;
    p.stride_q_s_q = p.h_q * p.d_qk; p.stride_q_h_q = p.d_qk;
    p.stride_indices_s_q = p.stride_indices_h_kv = capacity;
    p.out = static_cast<Bf*>(splits == 1 ? out : partial);
    p.lse = static_cast<float*>(splits == 1 ? lse : partial_lse);
    p.stream = static_cast<cudaStream_t>(stream);
    try {
        if (stages == 2) Control::run(p);
        else k::run_kimi_paged(p);
        KU_CUDA_CHECK(cudaGetLastError());
        if (splits > 1)
            k::merge_kimi(p, splits, static_cast<Bf*>(out), nullptr, static_cast<float*>(lse));
        return nullptr;
    } catch (const std::exception& e) {
        static thread_local std::string error;
        error = e.what();
        return error.c_str();
    }
}
