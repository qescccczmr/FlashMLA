#include "prefix_merge.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cutlass/bfloat16.h>

namespace {

using bf16 = cutlass::bfloat16_t;

__global__ void prefix_partial_merge_kernel(
    const bf16 *__restrict__ shared_out,
    const float *__restrict__ shared_max_logits,
    const float *__restrict__ shared_lse,
    const bf16 *__restrict__ private_out,
    const float *__restrict__ private_max_logits,
    const float *__restrict__ private_lse,
    const float *__restrict__ attn_sink,
    bf16 *__restrict__ out,
    float *__restrict__ max_logits,
    float *__restrict__ lse,
    int num_elements,
    int h_q,
    int d_v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) {
        return;
    }

    int v_idx = idx % d_v;
    int h_idx = (idx / d_v) % h_q;
    int row_idx = idx / d_v;

    float shared_lse_v = shared_lse[row_idx];
    float private_lse_v = private_lse[row_idx];
    float merged_max = fmaxf(shared_max_logits[row_idx], private_max_logits[row_idx]);
    float shared_weight = expf(shared_lse_v - merged_max);
    float private_weight = expf(private_lse_v - merged_max);
    float token_denom = shared_weight + private_weight;

    float denom = token_denom;
    if (attn_sink != nullptr) {
        denom += expf(attn_sink[h_idx] - merged_max);
    }

    float value =
        static_cast<float>(shared_out[idx]) * shared_weight +
        static_cast<float>(private_out[idx]) * private_weight;
    out[idx] = bf16(value / denom);

    if (v_idx == 0) {
        max_logits[row_idx] = merged_max;
        lse[row_idx] = logf(token_denom) + merged_max;
    }
}

}  // namespace

void run_prefix_partial_merge(
    const at::Tensor &shared_out,
    const at::Tensor &shared_max_logits,
    const at::Tensor &shared_lse,
    const at::Tensor &private_out,
    const at::Tensor &private_max_logits,
    const at::Tensor &private_lse,
    const std::optional<at::Tensor> &attn_sink,
    at::Tensor &out,
    at::Tensor &max_logits,
    at::Tensor &lse
) {
    TORCH_CHECK(shared_out.is_cuda(), "shared_out must be CUDA");
    TORCH_CHECK(private_out.is_cuda(), "private_out must be CUDA");
    TORCH_CHECK(out.is_cuda(), "out must be CUDA");
    TORCH_CHECK(shared_out.scalar_type() == torch::kBFloat16, "shared_out must be bfloat16");
    TORCH_CHECK(private_out.scalar_type() == torch::kBFloat16, "private_out must be bfloat16");
    TORCH_CHECK(out.scalar_type() == torch::kBFloat16, "out must be bfloat16");
    TORCH_CHECK(shared_max_logits.scalar_type() == torch::kFloat32, "shared_max_logits must be float32");
    TORCH_CHECK(shared_lse.scalar_type() == torch::kFloat32, "shared_lse must be float32");
    TORCH_CHECK(private_max_logits.scalar_type() == torch::kFloat32, "private_max_logits must be float32");
    TORCH_CHECK(private_lse.scalar_type() == torch::kFloat32, "private_lse must be float32");
    TORCH_CHECK(max_logits.scalar_type() == torch::kFloat32, "max_logits must be float32");
    TORCH_CHECK(lse.scalar_type() == torch::kFloat32, "lse must be float32");
    TORCH_CHECK(shared_out.is_contiguous(), "shared_out must be contiguous");
    TORCH_CHECK(private_out.is_contiguous(), "private_out must be contiguous");
    TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
    TORCH_CHECK(shared_max_logits.is_contiguous(), "shared_max_logits must be contiguous");
    TORCH_CHECK(shared_lse.is_contiguous(), "shared_lse must be contiguous");
    TORCH_CHECK(private_max_logits.is_contiguous(), "private_max_logits must be contiguous");
    TORCH_CHECK(private_lse.is_contiguous(), "private_lse must be contiguous");
    TORCH_CHECK(max_logits.is_contiguous(), "max_logits must be contiguous");
    TORCH_CHECK(lse.is_contiguous(), "lse must be contiguous");
    TORCH_CHECK(shared_out.sizes() == private_out.sizes(), "shared_out/private_out shape mismatch");
    TORCH_CHECK(shared_out.sizes() == out.sizes(), "shared_out/out shape mismatch");
    TORCH_CHECK(shared_max_logits.sizes() == private_max_logits.sizes(), "shared/private max shape mismatch");
    TORCH_CHECK(shared_lse.sizes() == private_lse.sizes(), "shared/private lse shape mismatch");
    TORCH_CHECK(shared_max_logits.sizes() == max_logits.sizes(), "max_logits shape mismatch");
    TORCH_CHECK(shared_lse.sizes() == lse.sizes(), "lse shape mismatch");
    TORCH_CHECK(shared_out.dim() == 3, "out tensors must be [s_q, h_q, d_v]");
    TORCH_CHECK(shared_max_logits.dim() == 2, "max/lse tensors must be [s_q, h_q]");
    TORCH_CHECK(shared_out.size(0) == shared_max_logits.size(0), "s_q mismatch");
    TORCH_CHECK(shared_out.size(1) == shared_max_logits.size(1), "h_q mismatch");

    const c10::cuda::CUDAGuard device_guard{shared_out.device()};
    const int num_elements = shared_out.numel();
    const int h_q = shared_out.size(1);
    const int d_v = shared_out.size(2);
    const float *attn_sink_ptr = nullptr;
    if (attn_sink.has_value()) {
        TORCH_CHECK(attn_sink->is_cuda(), "attn_sink must be CUDA");
        TORCH_CHECK(attn_sink->scalar_type() == torch::kFloat32, "attn_sink must be float32");
        TORCH_CHECK(attn_sink->is_contiguous(), "attn_sink must be contiguous");
        TORCH_CHECK(attn_sink->numel() == h_q, "attn_sink shape mismatch");
        attn_sink_ptr = attn_sink->data_ptr<float>();
    }

    constexpr int threads = 256;
    int blocks = (num_elements + threads - 1) / threads;
    prefix_partial_merge_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const bf16*>(shared_out.data_ptr()),
        shared_max_logits.data_ptr<float>(),
        shared_lse.data_ptr<float>(),
        reinterpret_cast<const bf16*>(private_out.data_ptr()),
        private_max_logits.data_ptr<float>(),
        private_lse.data_ptr<float>(),
        attn_sink_ptr,
        reinterpret_cast<bf16*>(out.data_ptr()),
        max_logits.data_ptr<float>(),
        lse.data_ptr<float>(),
        num_elements,
        h_q,
        d_v
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
