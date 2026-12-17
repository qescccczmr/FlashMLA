#pragma once

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "common.h"
#include "sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.h"

// Internal helpers shared by BF16 sparse forward and the paged decode API.
// Callers guard q.device() before querying the architecture or current stream.
namespace kimi_h96 {
namespace kernel = sm100::fwd_for_small_topk::head128;

inline void check_inputs(const at::Tensor& q, const at::Tensor& kv,
                         const at::Tensor& indices, const std::optional<at::Tensor>& lengths,
                         int topk, float scale) {
    TORCH_CHECK(q.device() == kv.device() && q.device() == indices.device() &&
                (!lengths || lengths->device() == q.device()),
                "All H96 inputs must be on one CUDA device");
    TORCH_CHECK(topk > 0 && topk % kernel::KIMI_TOPK_TILE == 0,
                "H96 requires positive topk divisible by 64");
    TORCH_CHECK(std::isfinite(scale) && scale > 0.f, "H96 requires a positive finite softmax scale");
    TORCH_CHECK(q.numel() <= INT32_MAX && indices.numel() <= INT32_MAX,
                "H96 row offsets exceed int32");
    TORCH_CHECK(q.is_contiguous() && indices.is_contiguous() &&
                reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(indices.data_ptr()) % 32 == 0,
                "H96 requires contiguous Q and indices, aligned Q/KV (16 B) and indices (32 B)");
}

// Keep ownership of the partial tensors on the launch stream until merge is queued.
template<class Params>
inline void launch(Params p, const at::Tensor& q) {
    const int splits = kernel::kimi_splits(p.s_q, p.topk);
    auto* out = p.out;
    auto* peak = p.max_logits;
    auto* lse = p.lse;
    at::Tensor partial, partial_max, partial_lse;
    if (splits > 1) {
        auto opts = q.options();
        partial = at::empty({p.s_q, splits, p.h_q, p.d_v}, opts.dtype(at::kBFloat16));
        partial_lse = at::empty({p.s_q, splits, p.h_q}, opts.dtype(at::kFloat));
        if (peak) {
            partial_max = at::empty_like(partial_lse);
            p.max_logits = partial_max.data_ptr<float>();
        }
        p.out = reinterpret_cast<cutlass::bfloat16_t*>(partial.data_ptr());
        p.lse = partial_lse.data_ptr<float>();
    }
    if constexpr (std::is_same_v<Params, kernel::KimiPagedParams>)
        kernel::run_kimi_paged(p);
    else
        kernel::run_fwd_for_small_topk_phase1_kernel<SparseAttnFwdMode::Prefill, 576>(p);
    if (splits > 1) kernel::merge_kimi(p, splits, out, peak, lse);
}

// q=[B,S,96,576], cache=[pages,page_size,1,656], ids=[B,S,capacity].
// The public decode API accepts per-request lengths. For DCP + verify
// allow a distinct prefix per query row without materializing a repeat.
inline std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>>
paged_decode(const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
             const std::optional<at::Tensor>& lengths, float scale, int num_sms) {
    using bf16 = cutlass::bfloat16_t;
    const int64_t b = q.size(0), sq = q.size(1);
    const int64_t pages = kv.size(0), page_size = kv.size(1);
    const int capacity = int64_stride_to_int(indices.size(2));
    check_inputs(q, kv, indices, lengths, capacity, scale);
    TORCH_CHECK(pages > 0 && page_size > 0 &&
                kv.stride(0) % kernel::KIMI_RECORD_BYTES == 0,
                "H96 needs positive pages with an integral 656-byte record pitch");
    const int64_t pitch = kv.stride(0) / kernel::KIMI_RECORD_BYTES;
    TORCH_CHECK(pitch >= page_size && pitch <= INT32_MAX &&
                pages - 1 <= (INT32_MAX - page_size) / pitch,
                "H96 overlapping pages or out-of-range TMA coordinates");
    int rows_per_length = 1;
    if (lengths) {
        if (lengths->dim() == 1 && lengths->size(0) == b) {
            rows_per_length = int(sq);
        } else {
            TORCH_CHECK(lengths->dim() == 2 && lengths->size(0) == b && lengths->size(1) == sq,
                        "H96 topk_length must have shape [B] or [B,S]");
        }
    }
    auto out = at::empty({b, sq, kernel::KIMI_HEADS, 512}, q.options());
    auto lse = at::empty({b, sq, kernel::KIMI_HEADS}, q.options().dtype(at::kFloat));
    kernel::KimiPagedParams p{};
    p.s_q = int(b * sq);
    p.s_kv = int(pages * page_size);
    p.h_q = kernel::KIMI_HEADS;
    p.h_kv = 1;
    p.d_qk = 576;
    p.d_v = 512;
    p.topk = capacity;
    p.sm_scale = scale;
    p.sm_scale_div_log2 = scale * LOG_2_E;
    p.q = reinterpret_cast<bf16*>(q.data_ptr());
    p.indices = indices.data_ptr<int>();
    p.topk_length = ku::get_optional_tensor_ptr<int>(lengths);
    p.stride_q_s_q = p.h_q * p.d_qk;
    p.stride_q_h_q = p.d_qk;
    p.stride_indices_s_q = capacity;
    p.out = reinterpret_cast<bf16*>(out.data_ptr());
    p.lse = lse.data_ptr<float>();
    // The public API only returns O and LSE. No final peak allocation.
    p.max_logits = nullptr;
    p.num_sm = num_sms;
    p.stream = at::cuda::getCurrentCUDAStream().stream();
    p.records = static_cast<uint8_t*>(kv.data_ptr());
    p.page_size = int(page_size);
    p.page_pitch = int(pitch);
    p.rows_per_length = rows_per_length;
    launch(p, q);
    return {out, lse.transpose(1, 2), std::nullopt, std::nullopt};
}

} // namespace kimi_h96
