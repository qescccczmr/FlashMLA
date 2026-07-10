import argparse
import dataclasses
import math
import os
from pathlib import Path
from typing import Optional

import torch

import flash_mla
from flash_mla.flash_mla_interface import FlashMLASchedMeta
import kernelkit as kk
from test_flash_mla_dense_decoding import (
    TestParam,
    generate_test_data,
    reference_torch,
)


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


def describe_sched_meta(title: str, sched_meta: FlashMLASchedMeta, limit: int) -> None:
    print(title)
    print(f"  have_initialized={sched_meta.have_initialized}")
    print(f"  config={sched_meta.config}")
    describe_tensor("  tile_scheduler_metadata", sched_meta.tile_scheduler_metadata, limit)
    describe_tensor("  num_splits", sched_meta.num_splits, limit)


def print_logical_shape(name: str, shape: tuple[int, ...], dtype: str, stride: Optional[tuple[int, ...]] = None) -> None:
    suffix = f", stride={stride}" if stride is not None else ""
    print(f"{name}: shape={shape}, dtype={dtype}{suffix}")


def describe_flash_mla_classic_decode_kernel_args(
    q: torch.Tensor,
    blocked_k: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    sched_meta: FlashMLASchedMeta,
    t: TestParam,
    limit: int,
) -> None:
    b, s_q, h_q, d = q.shape
    h_kv = blocked_k.shape[2]
    q_heads_per_hk = h_q // h_kv
    q_seq_per_hk = s_q * q_heads_per_hk
    num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    num_sm_parts = max(num_sms // h_kv // math.ceil(q_seq_per_hk / 64), 1)
    total_num_splits = b + num_sm_parts
    q_kernel = q.view(b, s_q, h_kv, q_heads_per_hk, d).transpose(2, 3).reshape(
        b,
        q_seq_per_hk,
        h_kv,
        d,
    )

    print("\n[FlashMLA classic dense decode kernel logical args]")
    print(
        "  source: csrc/api/dense_decode.h -> "
        "sm90::run_flash_splitkv_mla_kernel + smxx::decode::run_flash_mla_combine_kernel"
    )
    print(
        "  num_sm_parts formula: "
        f"max(num_sms({num_sms}) // h_kv({h_kv}) // ceil(q_seq_per_hk({q_seq_per_hk}) / 64), 1) "
        f"= {num_sm_parts}"
    )
    print(
        "  q_seq_per_hk formula: "
        f"s_q({s_q}) * (h_q({h_q}) / h_kv({h_kv})) = {q_seq_per_hk}"
    )
    describe_tensor("  q Python API", q, limit)
    describe_tensor("  q after DenseAttnDecodeParams reshape", q_kernel, limit)
    describe_tensor("  kcache/blocked_k", blocked_k, limit)
    describe_tensor("  block_table", block_table, limit)
    describe_tensor("  seqlens_k/cache_seqlens", cache_seqlens, limit)
    describe_tensor("  tile_scheduler_metadata", sched_meta.tile_scheduler_metadata, limit)
    describe_tensor("  num_splits", sched_meta.num_splits, limit)
    print_logical_shape("  out internal", (b, h_kv, q_seq_per_hk, t.dv), str(q.dtype))
    print_logical_shape("  lse internal", (b, h_kv, q_seq_per_hk), "torch.float32")
    print_logical_shape("  lse_accum", (total_num_splits, h_kv, q_seq_per_hk), "torch.float32")
    print_logical_shape("  out_accum", (total_num_splits, h_kv, q_seq_per_hk, t.dv), "torch.float32")
    print_logical_shape("  final out", (b, s_q, h_q, t.dv), str(q.dtype))
    print_logical_shape("  final lse", (b, h_q, s_q), "torch.float32")
    print(
        "  scalar params: "
        f"b={b}, s_q={s_q}, h_q={h_q}, h_k={h_kv}, d={d}, d_v={t.dv}, "
        f"page_block_size={t.block_size}, total_num_splits={total_num_splits}, causal={t.is_causal}"
    )


def describe_hpc_ops_task_map(
    task_map: torch.Tensor,
    num_head_kv: int,
    max_num_batch: int,
    limit: int,
) -> None:
    print("\n[hpc-ops dynamic decode task_map metadata]")
    describe_tensor("  task_map raw workspace", task_map, limit)
    task_i32 = task_map.view(torch.int32)
    print(f"  task_map int32 view: shape={tuple(task_i32.shape)}, stride={task_i32.stride()}")

    task_stride = 12
    task_info_bytes = task_stride * 4
    num_tile_per_cta_plus1 = int(task_i32[0].item())
    num_total_ctas = int(task_i32[1].item())
    header_num_head_kv = int(task_i32[2].item())
    header_max_num_batch = int(task_i32[3].item())
    sched_need_byte_size = int(task_i32[4].item())
    num_tile_per_cta = num_tile_per_cta_plus1 - 1

    print(
        "  header: "
        f"num_tile_per_cta_plus1={num_tile_per_cta_plus1}, "
        f"num_tile_per_cta={num_tile_per_cta}, "
        f"num_total_ctas={num_total_ctas}, "
        f"num_head_kv={header_num_head_kv}, "
        f"max_num_batch={header_max_num_batch}, "
        f"sched_need_byte_size={sched_need_byte_size}"
    )

    schedule_rows = 1 + num_total_ctas * num_tile_per_cta_plus1
    task_rows = task_i32[: schedule_rows * task_stride].reshape(schedule_rows, task_stride)
    cta_bins = task_i32[
        task_stride : schedule_rows * task_stride
    ].reshape(num_total_ctas, num_tile_per_cta_plus1, task_stride)
    print(f"  TaskScheduleInfo row shape: {tuple(task_rows.shape)}  # stride={task_stride} int32 = {task_info_bytes} B")
    print(f"  per-CTA task bins shape: {tuple(cta_bins.shape)}  # [num_total_ctas, num_tile_per_cta+1, 12]")
    print(f"  first task rows sample={task_rows[: min(limit, task_rows.shape[0])].cpu().tolist()}")

    num_chunks_start = schedule_rows * task_stride
    num_chunks_count = num_head_kv * max_num_batch
    num_chunks_padded = ((num_chunks_count + task_stride - 1) // task_stride) * task_stride
    num_chunks = task_i32[num_chunks_start : num_chunks_start + num_chunks_count]
    num_chunks_table = num_chunks.reshape(num_head_kv, max_num_batch)
    print(f"  num_chunks table shape: {tuple(num_chunks_table.shape)}  # [num_head_kv, max_num_batch]")
    print(f"  num_chunks sample={num_chunks_table.reshape(-1)[: min(limit, num_chunks_count)].cpu().tolist()}")

    num_cta_count_padded = ((num_total_ctas + task_stride - 1) // task_stride) * task_stride
    sm_finish_start = num_chunks_start + num_chunks_padded
    num_task_start = sm_finish_start + num_cta_count_padded
    sm_finish = task_i32[sm_finish_start : sm_finish_start + num_cta_count_padded]
    num_task_per_cta = task_i32[num_task_start : num_task_start + num_total_ctas]
    print(f"  sm_finish scratch shape: {tuple(sm_finish.shape)}  # padded int32")
    print(f"  num_task_per_cta shape: {tuple(num_task_per_cta.shape)}")
    print(f"  num_task_per_cta sample={num_task_per_cta[: min(limit, num_total_ctas)].cpu().tolist()}")


def _hpc_ops_dynamic_cta_per_sm(sm_major: int, num_seq_q: int) -> int:
    cta_per_sm_map = {
        9: (4, 3, 3, 2),
        10: (1, 1, 1, 1),
    }
    if sm_major not in cta_per_sm_map:
        raise RuntimeError(f"HPC-Ops dynamic decode fallback only models sm90/sm100, got sm{sm_major}x")
    if not 1 <= num_seq_q <= len(cta_per_sm_map[sm_major]):
        raise RuntimeError(
            "HPC-Ops dynamic decode kCtaPerSmMap only supports num_seq_q in [1, 4]; "
            f"got {num_seq_q}. Use --hpc-s-q to pick a supported shape."
        )
    return cta_per_sm_map[sm_major][num_seq_q - 1]


def _hpc_ops_assign_task_sync_python(
    num_seq_kvcache: list[int],
    num_total_ctas: int,
    num_head_kv: int,
    num_seq_q: int,
    tilen: int,
    new_kv_included: bool,
    min_process_len: int,
) -> tuple[list[list[int]], list[int], int]:
    """Python copy of hpc-ops assign_attention_decode_task_sync layout logic."""
    num_batch = len(num_seq_kvcache)
    num_seqkvs = [
        seq if new_kv_included else seq + num_seq_q
        for seq in num_seq_kvcache
    ]
    num_tiles = [(seq + tilen - 1) // tilen for seq in num_seqkvs]
    total_tiles_all_heads = sum(num_tiles) * num_head_kv
    num_tile_per_cta = max(
        (total_tiles_all_heads + num_total_ctas - 1) // num_total_ctas,
        min_process_len // tilen,
    )

    task_stride = 12
    tasks = [
        [0] * task_stride
        for _ in range(num_total_ctas * (num_tile_per_cta + 1))
    ]
    num_chunks = [0] * (num_head_kv * num_batch + 1)
    start_tiles = [0] * (num_batch * num_head_kv)
    chunks_in_progress = [0] * (num_batch * num_head_kv)
    num_tiles_left = [0] * (num_batch * num_head_kv)
    for h in range(num_head_kv):
        for b in range(num_batch):
            num_tiles_left[h * num_batch + b] = num_tiles[b]

    ihead_kv = 0
    ibatch = 0
    last_cta = 0
    last_task = 0

    for icta in range(num_total_ctas):
        bucket = num_tile_per_cta
        itask = 0
        while bucket > 0 and ihead_kv < num_head_kv:
            idx = ihead_kv * num_batch + ibatch
            num_tile = num_tiles_left[idx]
            if num_tile <= 0:
                ibatch += 1
                if ibatch >= num_batch:
                    ibatch = 0
                    ihead_kv += 1
                    if ihead_kv >= num_head_kv:
                        break
                continue

            add_tiles = min(num_tile, bucket)
            num_seqkv = num_seqkvs[ibatch]
            if chunks_in_progress[idx] == num_total_ctas - 1:
                add_tiles = num_tile

            row = [
                ihead_kv,
                ibatch,
                chunks_in_progress[idx],
                start_tiles[idx] * tilen,
                min(add_tiles * tilen, num_seqkv - start_tiles[idx] * tilen),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ]
            row[5] = row[4]
            row[6] = (row[4] + tilen - 1) // tilen
            row[7] = row[5] // tilen
            tasks[icta * (num_tile_per_cta + 1) + itask] = row

            itask += 1
            chunks_in_progress[idx] += 1
            start_tiles[idx] += add_tiles
            num_tiles_left[idx] -= add_tiles
            bucket -= add_tiles

            if num_tiles_left[idx] <= 0:
                cur = tasks[icta * (num_tile_per_cta + 1) + itask - 1]
                cur[8] = 1
                cur[5] -= num_seq_q
                cur[7] = max(cur[5] // tilen, 0)
                num_chunks[ihead_kv * num_batch + ibatch] = chunks_in_progress[idx]

                if cur[5] < 0:
                    prev = tasks[last_cta * (num_tile_per_cta + 1) + last_task]
                    prev[8] = 1
                    prev[5] += cur[5]
                    prev[7] = max(prev[5] // tilen, 0)

                ibatch += 1
                if ibatch >= num_batch:
                    ibatch = 0
                    ihead_kv += 1

            last_task = itask - 1

        last_cta = icta
        terminator = tasks[icta * (num_tile_per_cta + 1) + itask]
        terminator[0] = -1
        terminator[1] = -1
        for slot in range(itask + 1, num_tile_per_cta + 1):
            term = tasks[icta * (num_tile_per_cta + 1) + slot]
            term[0] = -1
            term[1] = -1

    num_chunks[num_head_kv * num_batch] = num_tile_per_cta + 1
    return tasks, num_chunks, num_tile_per_cta


def build_hpc_ops_task_map_python_fallback(
    num_seq_kvcache: torch.Tensor,
    max_seqlen: int,
    num_head_kv: int,
    num_seq_q: int,
    new_kv_included: bool,
    min_process_len: int,
) -> torch.Tensor:
    task_stride = 12
    task_info_bytes = task_stride * 4
    tilen = 64
    cc_major, _ = torch.cuda.get_device_capability(num_seq_kvcache.device)
    num_sms = torch.cuda.get_device_properties(num_seq_kvcache.device).multi_processor_count
    num_total_ctas = num_sms * _hpc_ops_dynamic_cta_per_sm(cc_major, num_seq_q)
    num_batch = int(num_seq_kvcache.numel())

    total_tiles = num_batch * num_head_kv * ((max_seqlen + tilen - 1) // tilen)
    max_num_tasks = 0
    for cta_per_sm in (4, 3, 2, 1):
        num_ctas = num_sms * cta_per_sm
        tile_per_cta = max(
            (total_tiles + num_ctas - 1) // num_ctas,
            min_process_len // tilen,
        )
        max_num_tasks = max(max_num_tasks, (tile_per_cta + 1) * num_ctas + 1)

    num_chunks_bytes = num_batch * num_head_kv * 4
    max_num_batch_pad = (
        (num_chunks_bytes + task_info_bytes - 1) // task_info_bytes * task_info_bytes
    )
    num_cta_count_pad_ints = (
        (num_sms * 4 + task_stride - 1) // task_stride * task_stride
    )
    num_cta_count_pad = num_cta_count_pad_ints * 4
    sched_need_byte_size = max_num_tasks * task_info_bytes + max_num_batch_pad
    workspace_byte_size = sched_need_byte_size + 2 * num_cta_count_pad
    task_map = torch.zeros(workspace_byte_size, dtype=torch.int8, device=num_seq_kvcache.device)
    task_i32 = task_map.view(torch.int32)
    task_i32[2] = num_head_kv
    task_i32[3] = num_batch
    task_i32[4] = sched_need_byte_size

    num_seq_list = [int(v) for v in num_seq_kvcache.detach().cpu().tolist()]
    tasks, num_chunks, num_tile_per_cta = _hpc_ops_assign_task_sync_python(
        num_seq_list,
        num_total_ctas,
        num_head_kv,
        num_seq_q,
        tilen,
        new_kv_included,
        min_process_len,
    )

    task_i32[0] = num_tile_per_cta + 1
    task_i32[1] = num_total_ctas

    flat_tasks = [value for row in tasks for value in row]
    task_i32[task_stride : task_stride + len(flat_tasks)] = torch.tensor(
        flat_tasks,
        dtype=torch.int32,
        device=num_seq_kvcache.device,
    )

    schedule_rows = 1 + num_total_ctas * (num_tile_per_cta + 1)
    num_chunks_start = schedule_rows * task_stride
    num_chunks_count = num_head_kv * num_batch
    task_i32[num_chunks_start : num_chunks_start + num_chunks_count] = torch.tensor(
        num_chunks[:num_chunks_count],
        dtype=torch.int32,
        device=num_seq_kvcache.device,
    )

    num_chunks_padded = ((num_chunks_count + task_stride - 1) // task_stride) * task_stride
    num_cta_count_padded = ((num_total_ctas + task_stride - 1) // task_stride) * task_stride
    num_task_start = num_chunks_start + num_chunks_padded + num_cta_count_padded
    num_task_per_cta = []
    for icta in range(num_total_ctas):
        count = 0
        for slot in range(num_tile_per_cta + 1):
            row = tasks[icta * (num_tile_per_cta + 1) + slot]
            if row[0] < 0 or row[1] < 0:
                break
            count += 1
        num_task_per_cta.append(count)
    task_i32[num_task_start : num_task_start + num_total_ctas] = torch.tensor(
        num_task_per_cta,
        dtype=torch.int32,
        device=num_seq_kvcache.device,
    )
    return task_map


def describe_hpc_ops_dynamic_decode_metadata(
    cache_seqlens: torch.Tensor,
    args: argparse.Namespace,
    limit: int,
) -> None:
    import sys

    hpc_root = args.hpc_ops_root.resolve()
    build_dirs = sorted((hpc_root / "build").glob("lib.*"))
    hpc = None
    if build_dirs:
        sys.path.insert(0, os.path.realpath(build_dirs[0]))
        import hpc as hpc_module  # noqa: import-outside-toplevel

        hpc = hpc_module

    hpc_num_head_kv = args.hpc_h_kv if args.hpc_h_kv is not None else args.h_kv
    hpc_s_q = args.hpc_s_q if args.hpc_s_q is not None else args.s_q
    hpc_max_seqlen = args.hpc_max_seqlen if args.hpc_max_seqlen is not None else int(cache_seqlens.max().item())
    num_seq_kvcache = cache_seqlens.to(torch.int32).contiguous()

    if args.hpc_new_kv_included:
        assign_lengths = num_seq_kvcache
        length_note = "using FlashMLA cache_seqlens directly as total KV length"
    else:
        assign_lengths = torch.clamp(num_seq_kvcache - hpc_s_q, min=0)
        length_note = "using max(cache_seqlens - hpc_s_q, 0) as previous KV length"

    print("\n[hpc-ops dynamic decode equivalent call]")
    print(
        "  source test files: "
        "/mnt/nvme1n1/ml_research/chengqinxiu/hpc-ops/tests/"
        "test_attention_decode_qpertoken_perhead_kvpertensor_fp8.py and "
        "test_attention_decode_qkpertoken_perhead_vperhead_fp8.py"
    )
    print(
        "  metadata API: "
        "hpc.get_attention_decode_task_workspace(...) -> "
        "hpc.assign_attention_decode_task(...) -> "
        "hpc.attention_decode_fp8(..., task_map=task_map)"
    )
    print(
        f"  num_seq_kvcache shape={tuple(num_seq_kvcache.shape)}, "
        f"hpc_s_q={hpc_s_q}, hpc_num_head_kv={hpc_num_head_kv}, "
        f"hpc_max_seqlen={hpc_max_seqlen}, "
        f"min_process_len={args.hpc_min_process_len}, "
        f"new_kv_included={args.hpc_new_kv_included}"
    )
    print(f"  length mapping: {length_note}")
    print(f"  assign_lengths.sample={_sample_tensor(assign_lengths, limit)}")

    if hpc is not None:
        print(f"  hpc module: loaded from {build_dirs[0]}")
        task_map = hpc.get_attention_decode_task_workspace(
            int(num_seq_kvcache.numel()),
            hpc_max_seqlen,
            hpc_num_head_kv,
            min_process_len=args.hpc_min_process_len,
        )
        hpc.assign_attention_decode_task(
            assign_lengths,
            task_map,
            hpc_num_head_kv,
            hpc_s_q,
            args.hpc_new_kv_included,
            min_process_len=args.hpc_min_process_len,
        )
        torch.cuda.synchronize()
    else:
        print(
            f"  hpc module: no build/lib.* under {hpc_root}; "
            "using Python fallback copied from assign_task.cu shape/layout logic"
        )
        task_map = build_hpc_ops_task_map_python_fallback(
            assign_lengths,
            hpc_max_seqlen,
            hpc_num_head_kv,
            hpc_s_q,
            args.hpc_new_kv_included,
            args.hpc_min_process_len,
        )

    describe_hpc_ops_task_map(
        task_map,
        num_head_kv=hpc_num_head_kv,
        max_num_batch=int(num_seq_kvcache.numel()),
        limit=limit,
    )


def describe_hpc_ops_classic_decode_kernel_args(
    cache_seqlens: torch.Tensor,
    args: argparse.Namespace,
    limit: int,
) -> None:
    import sys

    hpc_root = args.hpc_ops_root.resolve()
    build_dirs = sorted((hpc_root / "build").glob("lib.*"))
    if not build_dirs:
        print("\n[HPC-Ops classic/static decode kernel args]")
        print(f"  skipped: no build/lib.* under {hpc_root}")
        return

    sys.path.insert(0, os.path.realpath(build_dirs[0]))
    import hpc  # noqa: import-outside-toplevel

    b = int(cache_seqlens.numel())
    num_seq_q = args.hpc_classic_s_q
    num_head_kv = args.hpc_classic_h_kv
    num_head_q = args.hpc_classic_h_q
    head_dim = args.hpc_classic_d
    block_size = 64
    heads_per_group = num_head_q // num_head_kv
    if num_head_q % num_head_kv != 0 or heads_per_group not in (4, 8):
        raise ValueError(
            "HPC-Ops classic decode supports num_head_q / num_head_kv in {4, 8}; "
            f"got h_q={num_head_q}, h_kv={num_head_kv}."
        )
    if head_dim != 128:
        raise ValueError(f"HPC-Ops classic smallm decode path in this repo expects head_dim=128; got {head_dim}.")

    torch.manual_seed(args.seed + 1000)
    torch.cuda.manual_seed(args.seed + 1000)
    num_seq_total = cache_seqlens.to(torch.int32).contiguous()
    nblocks = torch.div(num_seq_total + block_size - 1, block_size, rounding_mode="floor")
    max_blocks = int(nblocks.max().item())
    total_blocks = int(nblocks.sum().item())
    if total_blocks == 0:
        print("\n[HPC-Ops classic/static decode kernel args]")
        print("  skipped: all cache lengths are zero")
        return

    q_bf16 = torch.randn(
        (b * num_seq_q, num_head_q, head_dim),
        dtype=torch.bfloat16,
        device=cache_seqlens.device,
    ) / math.sqrt(head_dim)
    qscale = q_bf16.float().abs().max(-1).values / 10
    q = (q_bf16 / qscale[..., None]).to(torch.float8_e4m3fn)
    kcache = (
        torch.randn(
            (total_blocks, block_size, num_head_kv, head_dim),
            dtype=torch.bfloat16,
            device=cache_seqlens.device,
        )
        / math.sqrt(head_dim)
    ).to(torch.float8_e4m3fn)
    vcache = torch.randn(
        (total_blocks, block_size, num_head_kv, head_dim),
        dtype=torch.bfloat16,
        device=cache_seqlens.device,
    ).to(torch.float8_e4m3fn)
    block_ids = torch.zeros((b, max_blocks), dtype=torch.int32, device=cache_seqlens.device)
    block_cursor = 0
    for batch_idx in range(b):
        cur_blocks = int(nblocks[batch_idx].item())
        block_ids[batch_idx, :cur_blocks] = torch.arange(
            block_cursor,
            block_cursor + cur_blocks,
            dtype=torch.int32,
            device=cache_seqlens.device,
        )
        block_cursor += cur_blocks
    kscale = torch.ones((1,), dtype=torch.float32, device=cache_seqlens.device)
    vscale = torch.ones((1,), dtype=torch.float32, device=cache_seqlens.device)

    use_splitk = True
    splitk = 4
    splitk_min_len = 512 if b <= 32 else 4096
    consumers = 2 if b <= 156 else (1 if b <= 234 else 2)
    split_chunks = splitk * consumers
    pad_heads_per_group = ((heads_per_group + 7) // 8) * 8
    output_shape = (b * num_seq_q, num_head_q, head_dim)
    lse_shape = (b, split_chunks, num_head_kv, num_seq_q, pad_heads_per_group)
    split_out_shape = (b, split_chunks, num_seq_q, num_head_q, head_dim)
    split_flag_shape = (b, num_head_kv)

    print("\n[HPC-Ops classic/static decode kernel args]")
    print(
        "  source: hpc.attention_decode_fp8(..., task_map=None, splitk=True) -> "
        "sm90/static/*_static_splitk_kernel"
    )
    print(f"  hpc module: loaded from {build_dirs[0]}")
    print(
        "  note: FlashMLA D=576/Hq/Hkv=64 case is not a valid HPC-Ops smallm decode shape; "
        "this uses the repo test-supported FP8 dim128 shape."
    )
    describe_tensor("  q", q, limit)
    describe_tensor("  kcache", kcache, limit)
    describe_tensor("  vcache", vcache, limit)
    describe_tensor("  block_ids", block_ids, limit)
    describe_tensor("  num_seq_kvcache", num_seq_total, limit)
    describe_tensor("  qscale", qscale, limit)
    describe_tensor("  kscale", kscale, limit)
    describe_tensor("  vscale", vscale, limit)
    print("  task_map: None  # classic/static path")
    print("  split_flag input: None  # wrapper allocates zeros")
    print_logical_shape("  output/y", output_shape, "torch.bfloat16")
    print_logical_shape("  lse temp", lse_shape, "torch.float32")
    print_logical_shape("  split_out temp", split_out_shape, "torch.float32")
    print_logical_shape("  split_flag temp", split_flag_shape, "torch.int32")
    print(
        "  scalar params: "
        f"num_batch={b}, num_seq_q={num_seq_q}, num_head_q={num_head_q}, "
        f"num_head_kv={num_head_kv}, heads_per_group={heads_per_group}, head_dim={head_dim}, "
        f"block_size={block_size}, num_kvcache_blocks={total_blocks}, "
        f"num_seq_max_blocks={max_blocks}, splitk={splitk}, consumers={consumers}, "
        f"splitk_min_len={splitk_min_len}, new_kv_included=True"
    )
    print(f"  static kernel grid logical shape: (num_head_kv={num_head_kv}, batch={b}, splitk={splitk})")

    out = hpc.attention_decode_fp8(
        q,
        kcache,
        vcache,
        block_ids,
        num_seq_total,
        qscale,
        kscale,
        vscale,
        mtp=num_seq_q - 1,
        new_kv_included=True,
        quant_type=hpc.QuantType.QPERTOKEN_PERHEAD_KPERTENSOR_VPERTENSOR,
        splitk=use_splitk,
        task_map=None,
    )
    torch.cuda.synchronize()
    describe_tensor("  actual output", out, limit)


def print_logical_cache_view(
    cache_seqlens: torch.Tensor,
    block_table: torch.Tensor,
    blocked_k: torch.Tensor,
    t: TestParam,
    limit: int,
) -> None:
    cache_seqlens_cpu = cache_seqlens.cpu()
    first_len = int(cache_seqlens_cpu[0].item())
    first_num_blocks = kk.cdiv(first_len, t.block_size)
    first_block_indices = block_table[0, :first_num_blocks].cpu().tolist()

    print("logical cache view for batch 0:")
    print(f"  cache_seqlen={first_len}")
    print(f"  num_valid_blocks={first_num_blocks}")
    print(f"  valid_block_table_prefix={first_block_indices[:limit]}")
    if first_num_blocks > 0:
        first_block = int(first_block_indices[0])
        sample = blocked_k[first_block, 0, 0, : min(limit, t.d)].detach().cpu().tolist()
        print(f"  blocked_k[first_valid_block, 0, 0, :{min(limit, t.d)}]={sample}")


def force_tail_zero_seqlen(
    cache_seqlens: torch.Tensor,
    block_table: torch.Tensor,
    blocked_k: torch.Tensor,
    active_b: int,
) -> None:
    b = int(cache_seqlens.numel())
    if not 0 <= active_b <= b:
        raise ValueError(f"--active-b must be in [0, {b}], got {active_b}")
    if active_b == b:
        return

    sentinel = 2147480000
    inactive_blocks = block_table[active_b:].reshape(-1)
    valid_inactive_blocks = inactive_blocks[inactive_blocks != sentinel]
    if valid_inactive_blocks.numel() > 0:
        blocked_k[valid_inactive_blocks.to(torch.long)] = float("nan")
    cache_seqlens[active_b:] = 0
    block_table[active_b:] = sentinel


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate and inspect arguments passed to flash_mla_with_kvcache."
    )
    parser.add_argument("--b", type=int, default=1)
    parser.add_argument("--s-q", type=int, default=1)
    parser.add_argument("--s-k", type=int, default=20)
    parser.add_argument("--h-q", type=int, default=64)
    parser.add_argument("--h-kv", type=int, default=1)
    parser.add_argument("--d", type=int, default=576)
    parser.add_argument("--dv", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--varlen", type=_as_bool, default=False)
    parser.add_argument("--causal", type=_as_bool, default=False)
    parser.add_argument("--zero-seqlen-k", type=_as_bool, default=False)
    parser.add_argument(
        "--active-b",
        type=int,
        help=(
            "Keep the first active-b batches at their generated KV lengths and force "
            "the remaining batches to cache_seqlen=0. For [1024]*128 + [0]*896, "
            "use --b 1024 --s-k 1024 --active-b 128."
        ),
    )
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sample", type=int, default=8)
    parser.add_argument("--pdb", action="store_true", help="Enter pdb before calling the CUDA op.")
    parser.add_argument("--compare", action="store_true", help="Compare output with PyTorch reference.")
    parser.add_argument(
        "--bench-runs",
        type=int,
        default=0,
        help="Run extra steady-state timing iterations after the first debug call.",
    )
    parser.add_argument(
        "--bench-warmup",
        type=int,
        default=5,
        help="Warmup iterations used when --bench-runs is greater than 0.",
    )
    parser.add_argument("--save", type=Path, help="Optional torch.save path for generated tensors.")
    parser.add_argument(
        "--print-classic-decode-args",
        action="store_true",
        help="Print FlashMLA and HPC-Ops classic/static decode kernel argument shapes.",
    )
    parser.add_argument(
        "--compare-hpc-ops",
        action="store_true",
        help="Also print HPC-Ops dynamic decode task_map metadata for the same KV lengths.",
    )
    parser.add_argument(
        "--hpc-ops-root",
        type=Path,
        default=Path("/mnt/nvme1n1/ml_research/chengqinxiu/hpc-ops"),
        help="Path to the hpc-ops checkout.",
    )
    parser.add_argument("--hpc-s-q", type=int, help="HPC-Ops num_seq_q override. Defaults to --s-q.")
    parser.add_argument("--hpc-h-kv", type=int, help="HPC-Ops num_head_kv override. Defaults to --h-kv.")
    parser.add_argument(
        "--hpc-max-seqlen",
        type=int,
        help="HPC-Ops task workspace max_seqlen override. Defaults to max(cache_seqlens).",
    )
    parser.add_argument("--hpc-min-process-len", type=int, default=1024)
    parser.add_argument("--hpc-new-kv-included", type=_as_bool, default=True)
    parser.add_argument("--hpc-classic-s-q", type=int, default=1)
    parser.add_argument("--hpc-classic-h-q", type=int, default=8)
    parser.add_argument("--hpc-classic-h-kv", type=int, default=1)
    parser.add_argument("--hpc-classic-d", type=int, default=128)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    device = torch.device(args.device)
    torch.set_default_dtype(dtype)
    torch.set_default_device(device)
    torch.cuda.set_device(device)

    cc_major, cc_minor = torch.cuda.get_device_capability(device)
    print(f"device={device}, capability=sm{cc_major}{cc_minor}, dtype={dtype}")
    assert cc_major == 9, "Dense MLA decoding is only supported on sm90 (Hopper) currently."

    t = TestParam(
        b=args.b,
        s_q=args.s_q,
        s_k=args.s_k,
        is_varlen=args.varlen,
        is_causal=args.causal,
        test_performance=False,
        have_zero_seqlen_k=args.zero_seqlen_k,
        block_size=args.block_size,
        h_q=args.h_q,
        h_kv=args.h_kv,
        d=args.d,
        dv=args.dv,
        seed=args.seed,
    )
    print(f"TestParam={t}")

    torch.cuda.synchronize()
    cache_seqlens, q, block_table, blocked_k = generate_test_data(t)
    if args.active_b is not None:
        force_tail_zero_seqlen(cache_seqlens, block_table, blocked_k, args.active_b)
        print(
            "forced cache_seqlens layout: "
            f"first {args.active_b} batches keep generated lengths, "
            f"remaining {args.b - args.active_b} batches are zero-length"
        )
    tile_scheduler_metadata, num_splits = flash_mla.get_mla_metadata()

    print("\narguments passed to flash_mla_with_kvcache:")
    describe_tensor("q", q, args.sample)
    describe_tensor("blocked_k", blocked_k, args.sample)
    describe_tensor("block_table", block_table, args.sample)
    describe_tensor("cache_seqlens", cache_seqlens, args.sample)
    print(f"head_dim_v=t.dv={t.dv}")
    print(f"num_splits placeholder={num_splits}")
    print(f"causal=t.is_causal={t.is_causal}")
    print(f"default softmax_scale=1/sqrt(q.shape[-1])={1.0 / math.sqrt(q.shape[-1])}")
    print_logical_cache_view(cache_seqlens, block_table, blocked_k, t, args.sample)
    describe_sched_meta("\nsched_meta before call:", tile_scheduler_metadata, args.sample)

    if args.save:
        torch.save(
            {
                "test_param": dataclasses.asdict(t),
                "q": q,
                "blocked_k": blocked_k,
                "block_table": block_table,
                "cache_seqlens": cache_seqlens,
            },
            args.save,
        )
        print(f"saved debug tensors to {args.save}")

    if args.pdb:
        import pdb

        pdb.set_trace()

    elapsed_ms = None
    with torch.inference_mode():
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        out, lse = flash_mla.flash_mla_with_kvcache(
            q,
            blocked_k,
            block_table,
            cache_seqlens,
            t.dv,
            tile_scheduler_metadata,
            num_splits,
            causal=t.is_causal,
        )
        end_event.record()
        torch.cuda.synchronize()
        elapsed_ms = start_event.elapsed_time(end_event)

    describe_sched_meta("\nsched_meta after call:", tile_scheduler_metadata, args.sample)
    print(f"flash_mla_with_kvcache elapsed: {elapsed_ms * 1000.0:.3f} us  # single measured call")
    describe_tensor("out", out, args.sample)
    describe_tensor("lse", lse, args.sample)

    if args.bench_runs > 0:
        if args.bench_warmup < 0:
            raise ValueError("--bench-warmup must be non-negative")
        torch.cuda.synchronize()
        with torch.inference_mode():
            for _ in range(args.bench_warmup):
                flash_mla.flash_mla_with_kvcache(
                    q,
                    blocked_k,
                    block_table,
                    cache_seqlens,
                    t.dv,
                    tile_scheduler_metadata,
                    num_splits,
                    causal=t.is_causal,
                )
            torch.cuda.synchronize()

            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            for _ in range(args.bench_runs):
                flash_mla.flash_mla_with_kvcache(
                    q,
                    blocked_k,
                    block_table,
                    cache_seqlens,
                    t.dv,
                    tile_scheduler_metadata,
                    num_splits,
                    causal=t.is_causal,
                )
            end_event.record()
            torch.cuda.synchronize()

        total_ms = start_event.elapsed_time(end_event)
        avg_us = total_ms * 1000.0 / args.bench_runs
        print(
            "flash_mla_with_kvcache benchmark: "
            f"warmup={args.bench_warmup}, runs={args.bench_runs}, "
            f"total={total_ms:.3f} ms, avg={avg_us:.3f} us"
        )

    if args.print_classic_decode_args:
        describe_flash_mla_classic_decode_kernel_args(
            q,
            blocked_k,
            block_table,
            cache_seqlens,
            tile_scheduler_metadata,
            t,
            args.sample,
        )
        describe_hpc_ops_classic_decode_kernel_args(cache_seqlens, args, args.sample)

    if args.compare_hpc_ops:
        describe_hpc_ops_dynamic_decode_metadata(cache_seqlens, args, args.sample)

    if args.compare:
        out_ref, lse_ref = reference_torch(cache_seqlens, block_table, q, blocked_k, t.dv, t.is_causal)
        print("reference comparison:")
        print(f"  max_abs_diff(out)={(out.float() - out_ref.float()).abs().max().item()}")
        print(f"  max_abs_diff(lse)={(lse.float() - lse_ref.float()).abs().max().item()}")


if __name__ == "__main__":
    main()
