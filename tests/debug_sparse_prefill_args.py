import argparse
import dataclasses
from pathlib import Path
from typing import Optional

import torch
import kernelkit as kk

import flash_mla
from lib import TestParam, generate_testcase
import ref


def _as_bool(text: str) -> bool:
    text = text.lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid bool value: {text}")


def _sample_tensor(tensor: torch.Tensor, limit: int) -> list:
    flat = tensor.detach().reshape(-1)
    return flat[: min(limit, flat.numel())].cpu().tolist()


def describe_tensor(name: str, tensor: Optional[torch.Tensor], limit: int) -> None:
    if tensor is None:
        print(f"{name}: None")
        return

    print(
        f"{name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}, "
        f"device={tensor.device}, stride={tensor.stride()}, "
        f"contiguous={tensor.is_contiguous()}"
    )
    print(f"{name}.sample={_sample_tensor(tensor, limit)}")


def print_sparse_prefill_params(t: TestParam, testcase, sample: int) -> None:
    q = testcase.q
    kv = testcase.kv
    indices = testcase.indices

    print("\narguments passed to flash_mla_sparse_fwd:")
    describe_tensor("q", q, sample)
    describe_tensor("kv", kv, sample)
    describe_tensor("indices", indices, sample)
    print(f"sm_scale={testcase.sm_scale}")
    print(f"d_v=t.d_v={t.d_v}")
    describe_tensor("attn_sink", testcase.attn_sink, sample)
    describe_tensor("topk_length", testcase.topk_length, sample)

    print("\nderived C++ SparseAttnFwdParams shape fields:")
    print(f"  s_q=q.shape[0]={q.shape[0]}")
    print(f"  s_kv=kv.shape[0]={kv.shape[0]}")
    print(f"  h_q=q.shape[1]={q.shape[1]}")
    print(f"  h_kv=kv.shape[1]={kv.shape[1]}")
    print(f"  d_qk=q.shape[2]={q.shape[2]}")
    print(f"  d_v={t.d_v}")
    print(f"  topk=indices.shape[2]={indices.shape[2]}")
    print(f"  stride_q_s_q={q.stride(0)}, stride_q_h_q={q.stride(1)}")
    print(f"  stride_kv_s_kv={kv.stride(0)}, stride_kv_h_kv={kv.stride(1)}")
    print(f"  stride_indices_s_q={indices.stride(0)}, stride_indices_h_kv={indices.stride(1)}")
    print(f"  expected out shape=({t.s_q}, {t.h_q}, {t.d_v})")
    print(f"  expected max_logits/lse shape=({t.s_q}, {t.h_q})")

    print("\nlogical sparse view for query 0, kv head 0:")
    first_indices = indices[0, 0]
    valid = (first_indices >= 0) & (first_indices < t.s_kv)
    if testcase.topk_length is not None:
        first_topk_length = int(testcase.topk_length[0].item())
        valid &= torch.arange(t.topk, device=indices.device) < first_topk_length
        print(f"  topk_length[0]={first_topk_length}")
    print(f"  valid_indices_count={int(valid.sum().item())}/{t.topk}")
    print(f"  indices[0,0,:{sample}]={first_indices[:sample].detach().cpu().tolist()}")
    valid_positions = torch.nonzero(valid, as_tuple=False).flatten()
    if valid_positions.numel() > 0:
        pos = int(valid_positions[0].item())
        kv_idx = int(first_indices[pos].item())
        print(f"  first_valid_topk_position={pos}")
        print(f"  first_valid_kv_index={kv_idx}")
        print(
            f"  kv[first_valid_kv_index,0,:{sample}]="
            f"{kv[kv_idx, 0, :sample].detach().cpu().tolist()}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate and inspect arguments passed to flash_mla_sparse_fwd."
    )
    parser.add_argument("--s-q", type=int, default=1)
    parser.add_argument("--s-kv", type=int, default=32768)
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument("--h-q", type=int, default=128)
    parser.add_argument("--h-kv", type=int, default=1)
    parser.add_argument("--d-qk", type=int, default=576)
    parser.add_argument("--d-v", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attn-sink", type=_as_bool, default=False)
    parser.add_argument("--topk-length", type=_as_bool, default=False)
    parser.add_argument("--all-indices-invalid", type=_as_bool, default=False)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sample", type=int, default=8)
    parser.add_argument("--pdb", action="store_true", help="Enter pdb before calling the CUDA op.")
    parser.add_argument("--compare", action="store_true", help="Compare output with PyTorch reference.")
    parser.add_argument("--save", type=Path, help="Optional torch.save path for generated tensors.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    device = torch.device(args.device)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(device)
    torch.cuda.set_device(device)

    cc_major, cc_minor = torch.cuda.get_device_capability(device)
    print(f"device={device}, capability=sm{cc_major}{cc_minor}, dtype=torch.bfloat16")

    t = TestParam(
        s_q=args.s_q,
        s_kv=args.s_kv,
        topk=args.topk,
        h_q=args.h_q,
        h_kv=args.h_kv,
        d_qk=args.d_qk,
        d_v=args.d_v,
        seed=args.seed,
        check_correctness=args.compare,
        is_all_indices_invalid=args.all_indices_invalid,
        num_runs=0,
        have_attn_sink=args.attn_sink,
        have_topk_length=args.topk_length,
    )
    print(f"TestParam={t}")

    torch.cuda.synchronize()
    testcase = generate_testcase(t)
    print_sparse_prefill_params(t, testcase, args.sample)

    if args.save:
        torch.save(
            {
                "test_param": dataclasses.asdict(t),
                "q": testcase.q,
                "kv": testcase.kv,
                "indices": testcase.indices,
                "attn_sink": testcase.attn_sink,
                "topk_length": testcase.topk_length,
                "sm_scale": testcase.sm_scale,
            },
            args.save,
        )
        print(f"saved debug tensors to {args.save}")

    if args.pdb:
        import pdb

        pdb.set_trace()

    with torch.inference_mode():
        out, max_logits, lse = flash_mla.flash_mla_sparse_fwd(
            testcase.q,
            testcase.kv,
            testcase.indices,
            sm_scale=testcase.sm_scale,
            d_v=t.d_v,
            attn_sink=testcase.attn_sink,
            topk_length=testcase.topk_length,
        )
        torch.cuda.synchronize()

    print("\noutputs from flash_mla_sparse_fwd:")
    describe_tensor("out", out, args.sample)
    describe_tensor("max_logits", max_logits, args.sample)
    describe_tensor("lse", lse, args.sample)

    if args.compare:
        ref_out, ref_out_fp32, ref_max_logits, ref_lse = ref.ref_sparse_attn_fwd(t, testcase)
        ref_lse[ref_lse == float("-inf")] = float("+inf")
        print("reference comparison:")
        print(f"  max_abs_diff(out_fp32)={(out.float() - ref_out_fp32.float()).abs().max().item()}")
        print(f"  max_abs_diff(max_logits)={(max_logits.float() - ref_max_logits.float()).abs().max().item()}")
        print(f"  max_abs_diff(lse)={(lse.float() - ref_lse.float()).abs().max().item()}")


if __name__ == "__main__":
    main()
