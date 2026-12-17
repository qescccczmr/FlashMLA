#pragma once

#include <cstdlib>

#include "common.h"
#include "prefix_merge.h"

#include "params.h"

#include "sm90/prefill/sparse/phase1.h"
#include "sm100/prefill/sparse/fwd/head128/phase1.h"
#include "sm100/prefill/sparse/fwd/head64/phase1.h"
#include "sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.h"

enum class FwdFeatures : int {
    HEAD_64,
    HEAD_128,

    HEAD_DIM_576,
    HEAD_DIM_512,

    ATTN_SINK,
    SINK_LSE,
    TOPK_LENGTH
};

class FwdImplBase : public ImplBase<
    SparseAttnFwdParams,
    FwdFeatures
> {};

static inline bool enable_prefix_split_merge_sparse_prefill() {
    const char* value = std::getenv("FLASH_MLA_ENABLE_PREFIX_SPLIT_MERGE");
    return value != nullptr && (value[0] == '1' || value[0] == 'y' || value[0] == 'Y' || value[0] == 't' || value[0] == 'T');
}

class Fwd_Sm90_Impl : public FwdImplBase {
    DECLARE_SUPPORTED_FEATURES(
        FwdFeatures::HEAD_64,
        FwdFeatures::HEAD_128,
        FwdFeatures::HEAD_DIM_512,
        FwdFeatures::HEAD_DIM_576,
        FwdFeatures::ATTN_SINK,
        FwdFeatures::SINK_LSE,
        FwdFeatures::TOPK_LENGTH
    )

protected:
    void run_(const SparseAttnFwdParams &params, const std::vector<FeatureT> &required_features) override {
        DISPATCH_HEAD_DIM(params.d_qk, HEAD_DIM_QK, [&]() {
            DISPATCH_BOOLEAN_FLAG(params.topk_length != nullptr, HAVE_TOPK_LENGTH, [&]() {
                if ((params.shared_topk > 0 || params.prefix_q_per_request > 0) && params.topk_length == nullptr) {
                    DISPATCH_NUM_HEADS(params.h_q, H_Q, [&]() {
                        if (params.prefix_q_per_request > 0) {
                            sm90::fwd::run_fwd_prefix_valid_chunk_phase1_kernel<HEAD_DIM_QK, H_Q>(params);
                        } else {
                            sm90::fwd::run_fwd_prefix_valid_phase1_kernel<HEAD_DIM_QK, H_Q>(params);
                        }
                    });
                } else {
                    sm90::fwd::run_fwd_phase1_kernel<HEAD_DIM_QK, HAVE_TOPK_LENGTH>(params);
                }
            });
        });
    }
};

class Fwd_Sm100_Head64_Impl : public FwdImplBase {
    DECLARE_SUPPORTED_FEATURES(
        FwdFeatures::HEAD_64,
        FwdFeatures::HEAD_DIM_512,
        FwdFeatures::HEAD_DIM_576,
        FwdFeatures::ATTN_SINK,
        FwdFeatures::SINK_LSE,
        FwdFeatures::TOPK_LENGTH
    )

protected:
    void run_(const SparseAttnFwdParams &params, const std::vector<FeatureT> &required_features) override {
        DISPATCH_HEAD_DIM(params.d_qk, HEAD_DIM_QK, [&]() {
            sm100::fwd::head64::run_fwd_phase1_kernel<HEAD_DIM_QK>(params);
        });
    }
};

class Fwd_Sm100_Head128_Impl : public FwdImplBase {
    DECLARE_SUPPORTED_FEATURES(
        FwdFeatures::HEAD_128,
        FwdFeatures::HEAD_DIM_512,
        FwdFeatures::HEAD_DIM_576,
        FwdFeatures::ATTN_SINK,
        FwdFeatures::SINK_LSE,
        FwdFeatures::TOPK_LENGTH
    )

protected:
    void run_(const SparseAttnFwdParams &params, const std::vector<FeatureT> &required_features) override {
        DISPATCH_HEAD_DIM(params.d_qk, HEAD_DIM_QK, [&]() {
            sm100::fwd::head128::run_fwd_phase1_kernel<HEAD_DIM_QK>(params);
        });
    }
};

class Fwd_Sm100_Head128_Small_TopK_Impl : public FwdImplBase {
    DECLARE_SUPPORTED_FEATURES(
        FwdFeatures::HEAD_128,
        FwdFeatures::HEAD_DIM_512,
        FwdFeatures::ATTN_SINK,
        FwdFeatures::SINK_LSE,
        FwdFeatures::TOPK_LENGTH
    )

protected:
    void run_(const SparseAttnFwdParams &params, const std::vector<FeatureT> &required_features) override {
        sm100::fwd_for_small_topk::head128::run_fwd_for_small_topk_phase1_kernel<SparseAttnFwdMode::Prefill, 512>(params);
    }
};

static std::vector<at::Tensor> sparse_attn_prefill_interface(
    const at::Tensor &q,
    const at::Tensor &kv,
    const at::Tensor &indices,
    float sm_scale,
    int d_v,
    const std::optional<at::Tensor> &attn_sink,
    const std::optional<at::Tensor> &topk_length,
    int shared_topk = 0,
    int prefix_q_per_request = 0
) {
    using bf16 = cutlass::bfloat16_t;
    
    Arch arch = Arch();
    bool is_sm90a = arch.is_sm90a();
    bool is_sm100f = arch.is_sm100f();
    TORCH_CHECK(is_sm90a || is_sm100f, "Sparse Attention Forward Kernel is only supported on SM90a and SM100f architectures.");

    KU_CHECK_NDIM(q, 3);
    KU_CHECK_NDIM(kv, 3);
    KU_CHECK_NDIM(indices, 3);
    KU_CHECK_NDIM(attn_sink, 1);
    KU_CHECK_NDIM(topk_length, 1);

    int s_q = q.size(0);
    int s_kv = kv.size(0);
    int h_q = q.size(1);
    int h_kv = kv.size(1);
    int d_qk = q.size(2);
    int topk = indices.size(2);
    bool have_topk_length = topk_length.has_value();

    TORCH_CHECK(d_qk == 576 || d_qk == 512, "Invalid d_qk: ", d_qk);
    TORCH_CHECK(d_v == 512, "Invalid d_v", d_v);
    TORCH_CHECK(shared_topk >= 0 && shared_topk <= topk, "Invalid shared_topk: ", shared_topk, " for topk: ", topk);
    TORCH_CHECK(prefix_q_per_request >= 0, "prefix_q_per_request must be non-negative, got: ", prefix_q_per_request);
    TORCH_CHECK(prefix_q_per_request == 0 || !have_topk_length, "prefix_q_per_request does not support topk_length");
    TORCH_CHECK(prefix_q_per_request == 0 || s_q % prefix_q_per_request == 0, "s_q must be divisible by prefix_q_per_request, got s_q=", s_q, ", prefix_q_per_request=", prefix_q_per_request);
    
    KU_CHECK_DEVICE(q);
    KU_CHECK_DEVICE(kv);
    KU_CHECK_DEVICE(indices);
    KU_CHECK_DEVICE(attn_sink);
    KU_CHECK_DEVICE(topk_length);
    
    KU_CHECK_DTYPE(q, torch::kBFloat16);
    KU_CHECK_DTYPE(kv, torch::kBFloat16);
    KU_CHECK_DTYPE(indices, torch::kInt32);
    KU_CHECK_DTYPE(attn_sink, torch::kFloat32);
    KU_CHECK_DTYPE(topk_length, torch::kInt32);
    
    KU_CHECK_SHAPE(q, s_q, h_q, d_qk);
    KU_CHECK_SHAPE(kv, s_kv, h_kv, d_qk);
    KU_CHECK_SHAPE(indices, s_q, h_kv, topk);
    KU_CHECK_SHAPE(attn_sink, h_q);
    KU_CHECK_SHAPE(topk_length, s_q);
    
    KU_CHECK_LAST_DIM_CONTIGUOUS(q);
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(indices);
    KU_CHECK_LAST_DIM_CONTIGUOUS(attn_sink);
    KU_CHECK_LAST_DIM_CONTIGUOUS(topk_length);
    
    // Allocate results and buffers
    at::cuda::CUDAGuard device_guard{(char)q.get_device()};
    auto opts = q.options();
    
    at::Tensor out = torch::empty({s_q, h_q, d_v}, opts);
    at::Tensor lse = torch::empty({s_q, h_q}, opts.dtype(torch::kFloat));
    at::Tensor max_logits = torch::empty({s_q, h_q}, opts.dtype(torch::kFloat));
    KU_CHECK_CONTIGUOUS(out);
    KU_CHECK_CONTIGUOUS(lse);
    KU_CHECK_CONTIGUOUS(max_logits);

    SparseAttnFwdParams params = {
        s_q, s_kv, h_q, h_kv, d_qk, d_v, topk,
        shared_topk,
        prefix_q_per_request,
        sm_scale, sm_scale * LOG_2_E,

        (bf16*)q.data_ptr(),
        (bf16*)kv.data_ptr(),
        (int*)indices.data_ptr(),
        ku::get_optional_tensor_ptr<float>(attn_sink),
        ku::get_optional_tensor_ptr<int>(topk_length),

        int64_stride_to_int(q.stride(0)), int64_stride_to_int(q.stride(1)),
        int64_stride_to_int(kv.stride(0)), int64_stride_to_int(kv.stride(1)),
        int64_stride_to_int(indices.stride(0)), int64_stride_to_int(indices.stride(1)),

        (bf16*)out.data_ptr(),
        (float*)max_logits.data_ptr(),
        (float*)lse.data_ptr(),

        arch.num_sms,
        at::cuda::getCurrentCUDAStream().stream()
    };

    // Flat BF16 cache. Each query row may belong to a different request.
    if (h_q == 96) {
        namespace k96 = sm100::fwd_for_small_topk::head128;
        TORCH_CHECK(is_sm100f && d_qk == 576 && h_kv == 1,
                    "H96 requires SM100f, D576 and one latent KV head");
        TORCH_CHECK(!shared_topk && !prefix_q_per_request && !attn_sink.has_value(),
                    "H96 does not support prefix mode or attention sinks");
        TORCH_CHECK(s_q > 0 && s_kv > 0 && topk > 0 && topk % 64 == 0,
                    "H96 requires positive sizes and topk divisible by 64");
        TORCH_CHECK(q.device() == kv.device() && q.device() == indices.device() &&
                    (!have_topk_length || topk_length->device() == q.device()),
                    "All H96 tensors must be on one device");
        TORCH_CHECK(q.is_contiguous() && kv.is_contiguous() && indices.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(indices.data_ptr()) % 32 == 0,
                    "Expected contiguous H96 inputs with aligned Q/KV (16 B) and indices (32 B)");
        TORCH_CHECK(q.numel() <= INT32_MAX && indices.numel() <= INT32_MAX,
                    "H96 row offsets exceed int32");
        const int splits = k96::kimi_splits(s_q, topk);
        at::Tensor partial, partial_max, partial_lse;
        if (splits > 1) {
            partial = torch::empty({s_q, splits, h_q, d_v}, opts);
            partial_max = torch::empty({s_q, splits, h_q}, opts.dtype(torch::kFloat));
            partial_lse = torch::empty_like(partial_max);
            params.out = reinterpret_cast<bf16*>(partial.data_ptr());
            params.max_logits = partial_max.data_ptr<float>();
            params.lse = partial_lse.data_ptr<float>();
        }
        k96::run_fwd_for_small_topk_phase1_kernel<SparseAttnFwdMode::Prefill, 576>(params);
        if (splits > 1)
            k96::merge_kimi(params, splits, reinterpret_cast<bf16*>(out.data_ptr()),
                            max_logits.data_ptr<float>(), lse.data_ptr<float>());
        return {out, max_logits, lse};
    }

    std::vector<FwdFeatures> required_features;
    if (h_q == 64) {
        required_features.push_back(FwdFeatures::HEAD_64);
    } else if (h_q == 128) {
        required_features.push_back(FwdFeatures::HEAD_128);
    } else {
        TORCH_CHECK(false, "Unsupported h_q: ", h_q);
    }
    if (d_qk == 576) {
        required_features.push_back(FwdFeatures::HEAD_DIM_576);
    } else if (d_qk == 512) {
        required_features.push_back(FwdFeatures::HEAD_DIM_512);
    } else {
        TORCH_CHECK(false, "Unsupported d_qk: ", d_qk);
    }
    if (attn_sink.has_value()) {
        required_features.push_back(FwdFeatures::ATTN_SINK);
    }
    if (have_topk_length) {
        required_features.push_back(FwdFeatures::TOPK_LENGTH);
    }

    if (is_sm90a) {
        Fwd_Sm90_Impl fwd_impl;
        fwd_impl.run(params, required_features);
    } else if (is_sm100f) {
        if (h_q == 64) {
            Fwd_Sm100_Head64_Impl fwd_impl;
            fwd_impl.run(params, required_features);
        } else if (h_q == 128) {
            Fwd_Sm100_Head128_Small_TopK_Impl small_topk_impl;
            Fwd_Sm100_Head128_Impl regular_impl;
            bool use_small_topk_impl = false;
            if (
                (topk <= 1280 && small_topk_impl.check_if_all_features_are_supported(required_features)) ||
                !regular_impl.check_if_all_features_are_supported(required_features)
            ) {
                use_small_topk_impl = true;
            }
            if (use_small_topk_impl) {
                small_topk_impl.run(params, required_features);
            } else {
                regular_impl.run(params, required_features);
            }
        } else {
            TORCH_CHECK(false, "Unsupported h_q: ", h_q);
        }
    } else {
        TORCH_CHECK(false, "Unsupported architecture");
    }

    return {out, max_logits, lse};
}

static std::vector<at::Tensor> sparse_attn_prefill_regular_interface(
    const at::Tensor &q,
    const at::Tensor &kv,
    const at::Tensor &indices,
    float sm_scale,
    int d_v,
    const std::optional<at::Tensor> &attn_sink,
    const std::optional<at::Tensor> &topk_length
) {
    return sparse_attn_prefill_interface(
        q, kv, indices, sm_scale, d_v, attn_sink, topk_length, 0, 0
    );
}

static std::vector<at::Tensor> sparse_attn_prefill_prefix_cache_split_merge_interface(
    const at::Tensor &q,
    const at::Tensor &kv,
    const at::Tensor &indices,
    int shared_topk,
    float sm_scale,
    int d_v,
    const std::optional<at::Tensor> &attn_sink,
    int prefix_q_per_request
) {
    const int topk = indices.size(2);
    const int private_topk = topk - shared_topk;
    TORCH_CHECK(shared_topk > 0 && private_topk > 0, "split-merge prefix cache expects non-empty shared/private topk");
    TORCH_CHECK(shared_topk % 128 == 0, "split-merge prefix cache currently expects shared_topk to be a multiple of 128");
    TORCH_CHECK(private_topk % 128 == 0, "split-merge prefix cache currently expects private_topk to be a multiple of 128");

    auto shared_indices = indices.slice(2, 0, shared_topk);
    auto private_indices = indices.slice(2, shared_topk, topk);
    std::optional<at::Tensor> no_tensor = std::nullopt;

    // Partial calls intentionally omit attn_sink. Sink contributes to the final
    // output denominator but not to the returned token-only max/lse.
    std::vector<at::Tensor> shared = sparse_attn_prefill_interface(
        q, kv, shared_indices, sm_scale, d_v, no_tensor, no_tensor, shared_topk, 0
    );
    std::vector<at::Tensor> private_part = sparse_attn_prefill_interface(
        q, kv, private_indices, sm_scale, d_v, no_tensor, no_tensor, 0, prefix_q_per_request
    );

    at::Tensor out = torch::empty_like(shared[0]);
    at::Tensor max_logits = torch::empty_like(shared[1]);
    at::Tensor lse = torch::empty_like(shared[2]);
    run_prefix_partial_merge(
        shared[0], shared[1], shared[2],
        private_part[0], private_part[1], private_part[2],
        attn_sink,
        out, max_logits, lse
    );
    return {out, max_logits, lse};
}

static std::vector<at::Tensor> sparse_attn_prefill_prefix_cache_interface(
    const at::Tensor &q,
    const at::Tensor &kv,
    const at::Tensor &indices,
    int shared_topk,
    float sm_scale,
    int d_v,
    const std::optional<at::Tensor> &attn_sink,
    const std::optional<at::Tensor> &topk_length,
    int prefix_q_per_request = 0
) {
    int topk = indices.size(2);
    int private_topk = topk - shared_topk;
    if (
        enable_prefix_split_merge_sparse_prefill() &&
        !topk_length.has_value() &&
        shared_topk > 0 &&
        private_topk > 0 &&
        shared_topk % 128 == 0 &&
        private_topk % 128 == 0
    ) {
        return sparse_attn_prefill_prefix_cache_split_merge_interface(
            q, kv, indices, shared_topk, sm_scale, d_v, attn_sink, prefix_q_per_request
        );
    }
    return sparse_attn_prefill_interface(
        q, kv, indices, sm_scale, d_v, attn_sink, topk_length, shared_topk, prefix_q_per_request
    );
}
