#pragma once

#include <optional>
#include <vector>

#include <torch/extension.h>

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
);
