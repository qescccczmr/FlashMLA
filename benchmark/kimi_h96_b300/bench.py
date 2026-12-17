"""Compare the two K pipelines on a physical B300. See README.md for scopes."""
import argparse
import csv
import ctypes as ct
import json
import math
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path

H, D, V, CAP, PAGE = 96, 576, 512, 2048, 64
STAGES = (2, 3)
DEFAULT_ROWS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, nargs="+", default=DEFAULT_ROWS)
    p.add_argument("--kv-slots", type=int, default=1 << 20,
                   help="global cache size in tokens, a multiple of 2048")
    p.add_argument("--scale", type=float, default=192**-0.5)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--warmup", type=int, default=10, help="untimed replays per stage")
    p.add_argument("--samples", type=int, default=21)
    p.add_argument("--iters", type=int, default=20, help="replays per event pair")
    p.add_argument("--graph-batch", type=int, default=4, help="decode calls captured per graph")
    p.add_argument("--eager", action="store_true", help="time eager submissions instead of graph replay")
    p.add_argument("--output", type=Path, default=Path("kimi_h96_b300.csv"))
    p.add_argument("--dry-run", action="store_true", help="show work counts without importing torch")
    args = p.parse_args(argv)
    if any(r < 1 or r * H * D > 2**31 - 1 for r in args.rows) or len(set(args.rows)) != len(args.rows):
        p.error("--rows requires unique positive int32-addressable query counts")
    if args.kv_slots < CAP or args.kv_slots % CAP or args.kv_slots >= 2**31:
        p.error("--kv-slots must fit int32 and be a positive multiple of 2048")
    if not math.isfinite(args.scale) or args.scale <= 0:
        p.error("--scale must be finite and positive")
    if min(args.warmup, args.iters, args.samples, args.graph_batch) < 1:
        p.error("--warmup, --iters, --samples and --graph-batch must be positive")
    if args.seed < 0 or args.seed > 2**63 - 1 - max(args.rows):
        p.error("--seed must fit an int64 after adding rows")
    if args.output.suffix != ".csv":
        p.error("--output must be a .csv path")
    return args


def work(rows, dcp):
    # The dense-equivalent model count excludes padding. Physical counts
    # include both zero-filled head rows and the duplicated QK feature slab.
    pairs = rows * (CAP // dcp)
    return 2 * pairs * H * (D + V), 2 * pairs * 128 * (640 + V)


def summarize(rows, dcp, scope, splits, times):
    useful, issued = work(rows, dcp)
    result = dict(rows=rows, dcp=dcp, scope=scope, local_k=CAP // dcp, splits=splits,
                  useful_flops_per_gpu=useful, mma_flops_per_gpu=issued)
    for stage in STAGES:
        values = sorted(times[stage])
        if not values or any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("invalid CUDA event time")
        median = statistics.median(values)
        result.update({
            f"s{stage}_p50_us": median,
            f"s{stage}_p95_us": values[math.ceil(.95 * len(values)) - 1],
            f"s{stage}_min_us": values[0],
            f"s{stage}_useful_tflops": useful / (median * 1e6),
            f"s{stage}_best_useful_tflops": useful / (values[0] * 1e6),
            f"s{stage}_mma_tflops": issued / (median * 1e6),
        })
    result["s3_speedup"] = result["s2_p50_us"] / result["s3_p50_us"]
    return result


def add_dcp_ratios(records):
    base = {r["rows"]: r for r in records if r["dcp"] == 1}
    for record in records:
        for stage in STAGES:
            key = f"s{stage}_p50_us"
            record[f"s{stage}_dcp1_over_current"] = base[record["rows"]][key] / record[key]


def save(args, records, samples, environment):
    add_dcp_ratios(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = {"environment": environment, "options": vars(args), "summary": records,
              "round_means_us": samples}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str) + "\n")


def native_library():
    lib = ct.CDLL(os.environ["KIMI_BENCH_LIB"])
    lib.kimi_bench_splits.argtypes = [ct.c_int, ct.c_int]
    lib.kimi_bench_splits.restype = ct.c_int
    lib.kimi_bench_launch.argtypes = [ct.c_int] * 6 + [ct.c_float] + [ct.c_void_p] * 9
    lib.kimi_bench_launch.restype = ct.c_char_p
    return lib


def check_device():
    # Reject PantheonSim before recording or saving ANY event measurements.
    if (any(k.startswith("VGPU_") for k in os.environ) or
            "pantheonsim" in (os.getenv("LD_PRELOAD", "") + os.getenv("LD_LIBRARY_PATH", "")).lower()):
        raise RuntimeError("PantheonSim cannot measure B300 time")
    if not torch.cuda.is_available():
        raise RuntimeError("need a CUDA-enabled PyTorch installation and a physical B300")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    prop = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (prop.major, prop.minor) != (10, 3) or "B300" not in prop.name.split():
        raise RuntimeError(f"expected B300 SM103, got {prop.name}, SM{prop.major}.{prop.minor}")
    return dict(gpu=prop.name, sm_count=prop.multi_processor_count, memory_bytes=prop.total_memory,
                device_id=torch.cuda.current_device(), uuid=str(getattr(prop, "uuid", "unknown")))


def make_cache(slots, rng, device):
    # Packed V3.2 FP8 NoPE, 4 FP32 multipliers and BF16 RoPE. Keep transient
    # memory bounded even when the pool is much larger than L2.
    data = torch.empty((slots, 656), device=device, dtype=torch.uint8)
    for chunk in data.split(16384):
        n = len(chunk)
        x = torch.randn((n, 4, 128), device=device, generator=rng)
        scales = x.abs().amax(-1).clamp_min(1e-6) / 448.
        fp8 = (x / scales[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        chunk[:, :512].copy_(fp8.reshape(n, 512).view(torch.uint8))
        chunk[:, 512:528].copy_(scales.view(torch.uint8))
        rope = torch.randn((n, 64), device=device, dtype=torch.bfloat16, generator=rng)
        chunk[:, 528:].copy_(rope.view(torch.uint8))
    return data


def make_ids(rows, slots, rank, rng, device):
    # 256 disjoint strata per rank. Each global ID is local_slot * 8 + owner.
    # Permute the global list, then compact this rank's prefix in that order.
    width = slots // CAP
    picks = torch.randint(width, (rows, CAP), dtype=torch.int32, device=device, generator=rng)
    col = torch.arange(CAP, device=device, dtype=torch.int32)
    ids = (picks + (col // 8) * width) * 8 + col % 8
    order = torch.rand((rows, CAP), device=device, generator=rng).argsort(dim=1)
    ids = ids.gather(1, order)
    local = torch.full_like(ids, -1)
    local[:, :CAP // 8] = (ids[ids % 8 == rank] // 8).view(rows, CAP // 8)
    return ids, local


def reference(q, cache, indices, live, scale):
    # Independent high precision checks for the first and last query.
    rows = [0] if len(q) == 1 else [0, len(q) - 1]
    chosen = cache[indices[rows, :live].long()]
    fp8 = chosen[..., :512].view(torch.float8_e4m3fn).float().reshape(len(rows), live, 4, 128)
    scales = chosen[..., 512:528].view(torch.float32)
    v = (fp8 * scales[..., None]).reshape(len(rows), live, V).bfloat16()
    keys = torch.cat((v, chosen[..., 528:].view(torch.bfloat16)), dim=-1).double()
    scores = (q[rows].double() @ keys.transpose(-1, -2)) * scale
    return rows, scores.softmax(-1) @ keys[..., :V], scores.logsumexp(-1)


def validate(outputs, ref):
    indices, o_ref, lse_ref = ref
    for o, lse in outputs.values():
        if not (torch.isfinite(o).all() and torch.isfinite(lse).all()):
            raise RuntimeError("non-finite output in a nonempty benchmark")
        torch.testing.assert_close(o[indices].double(), o_ref, atol=.015, rtol=.02)
        torch.testing.assert_close(lse[indices].double(), lse_ref, atol=.002, rtol=.002)
    # The two schedules have the same reduction order. Compare every row.
    torch.testing.assert_close(outputs[2][0], outputs[3][0], atol=.015, rtol=.02)
    torch.testing.assert_close(outputs[2][1], outputs[3][1], atol=.002, rtol=.002)


def rank_merge(o, lse, hi, packed, merged_o, merged_lse):
    # All ranks have live tokens in the balanced benchmark. Use a common
    # log-sum-exp shift, then reduce numerator and denominator in one SUM.
    hi.copy_(lse)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    weight = packed[..., V]
    torch.sub(lse, hi, out=weight)
    weight.exp_()
    torch.mul(o, weight.unsqueeze(-1), out=packed[..., :V])
    dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    torch.div(packed[..., :V], weight.unsqueeze(-1), out=merged_o)
    torch.log(weight, out=merged_lse)
    merged_lse.add_(hi)


class Plan:
    """Own every buffer referenced by the captured graph, including split outputs."""

    def __init__(self, lib, stages, q, cache, ids, lengths, splits, scale, with_reduce):
        rows = len(q)
        self.lib = lib
        self.inputs = (q, cache, ids, lengths)
        self.o = torch.empty((rows, H, V), dtype=torch.bfloat16, device=q.device)
        self.lse = torch.empty((rows, H), dtype=torch.float32, device=q.device)
        self.partial = self.part_lse = None
        if splits > 1:
            self.partial = self.o.new_empty((rows, splits, H, V))
            self.part_lse = self.lse.new_empty((rows, splits, H))
        self.merge = None
        self.outputs = (self.o, self.lse)
        if with_reduce:
            hi = torch.empty_like(self.lse)
            packed = self.lse.new_empty((rows, H, V + 1))
            self.outputs = (torch.empty_like(self.o), torch.empty_like(self.lse))
            self.merge = (self.o, self.lse, hi, packed, *self.outputs)
        tensors = (*self.inputs, self.o, self.lse, self.partial, self.part_lse)
        if not all(t is None or (t.device == q.device and t.is_contiguous()) for t in tensors):
            raise ValueError("expected contiguous colocated buffers")
        pointers = tuple(t.data_ptr() if t is not None else None for t in tensors)
        self.args = (stages, rows, len(cache), PAGE, PAGE, CAP, scale, *pointers,
                     torch.cuda.current_stream().cuda_stream)
        self.graph = None

    def submit(self):
        err = self.lib.kimi_bench_launch(*self.args)
        if err:
            raise RuntimeError(err.decode())
        if self.merge is not None:
            rank_merge(*self.merge)

    def prepare(self, args):
        for _ in range(3):  # warm the driver, TMA setup and any NCCL operations
            self.submit()
        torch.cuda.synchronize()
        if not args.eager:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                for _ in range(args.graph_batch):
                    self.submit()
        for tensor in self.outputs:
            tensor.fill_(float("nan"))
        for _ in range(args.warmup):
            self.replay()
        torch.cuda.synchronize()

    def replay(self):
        if self.graph is None:
            self.submit()
        else:
            self.graph.replay()


def measure(plans, args, world):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    stop.synchronize()
    calls = args.iters * (1 if args.eager else args.graph_batch)
    times = {s: [] for s in STAGES}
    for n in range(args.samples):
        # Alternate A/B and B/A to reduce the effect of clock drift.
        for stage in (STAGES if n % 2 == 0 else STAGES[::-1]):
            run = plans[stage].replay
            if world > 1:
                dist.barrier()
            start.record()
            for _ in range(args.iters):
                run()
            stop.record()
            stop.synchronize()
            times[stage].append(start.elapsed_time(stop) * 1000 / calls)
    if world > 1:
        # Use the slowest GPU for each round. Keep this collective outside
        # the timed region.
        data = torch.tensor([times[s] for s in STAGES], device="cuda", dtype=torch.float64)
        dist.all_reduce(data, op=dist.ReduceOp.MAX)
        times = dict(zip(STAGES, data.cpu().tolist()))
    return times


def benchmark_case(lib, args, world, q, cache, ids, dcp, scope, ref):
    rows = len(q)
    splits = lib.kimi_bench_splits(rows, CAP)
    lengths = None if dcp == 1 else torch.full((rows,), CAP // dcp, dtype=torch.int32, device=q.device)
    plans = {s: Plan(lib, s, q, cache, ids, lengths, splits, args.scale, scope == "with_nccl")
             for s in STAGES}
    for plan in plans.values():
        plan.prepare(args)
    outputs = {stage: plan.outputs for stage, plan in plans.items()}
    validate(outputs, ref)
    times = measure(plans, args, world)
    validate(outputs, ref)
    return summarize(rows, dcp, scope, splits, times), times


def run(args, world, rank, environment):
    device = torch.device("cuda", torch.cuda.current_device())
    lib = native_library()
    rng = torch.Generator(device=device).manual_seed(args.seed)
    cache = make_cache(args.kv_slots, rng, device)
    shard = cache[rank::8].contiguous()
    records, samples = [], []
    if rank == 0:
        print("rows dcp scope       local_k split   S2_us   S3_us  S2_TF  S3_TF  S3_speedup", flush=True)
    for rows in args.rows:
        # Shape-local seeds keep inputs identical when rerunning a subset.
        rng.manual_seed(args.seed + rows)
        q = torch.randn((rows, H, D), dtype=torch.bfloat16, generator=rng, device=device)
        full_ids, local_ids = make_ids(rows, args.kv_slots, rank, rng, device)
        full_ref = reference(q, cache, full_ids, CAP, args.scale)
        local_ref = reference(q, shard, local_ids, CAP // 8, args.scale)
        cases = [(1, "local", cache, full_ids, full_ref),
                 (8, "local", shard, local_ids, local_ref)]
        if world == 8:
            cases.append((8, "with_nccl", shard, local_ids, full_ref))
        for dcp, scope, pool, ids, ref in cases:
            result, times = benchmark_case(lib, args, world, q, pool, ids, dcp, scope, ref)
            if rank == 0:
                result.update(world_size=world, timing=environment["mode"], kv_slots=args.kv_slots)
                records.append(result)
                samples.append(dict(rows=rows, dcp=dcp, scope=scope, by_stage=times))
                print(f"{rows:4} {dcp:3} {scope:10} {result['local_k']:7} {result['splits']:5} "
                      f"{result['s2_p50_us']:7.2f} {result['s3_p50_us']:7.2f} "
                      f"{result['s2_useful_tflops']:6.1f} {result['s3_useful_tflops']:6.1f} "
                      f"{result['s3_speedup']:8.3f}x", flush=True)
    if rank == 0:
        save(args, records, samples, environment)
        print(f"Saved {args.output} and {args.output.with_suffix('.json')}")


def main():
    args = parse_args()
    if args.dry_run:
        print("rows dcp local_k useful_flops_per_gpu mma_flops_per_gpu")
        for rows in args.rows:
            for dcp in (1, 8):
                print(rows, dcp, CAP // dcp, *work(rows, dcp))
        return
    global torch, dist
    import torch
    import torch.distributed as dist

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world not in (1, 8):
        raise RuntimeError("run with one process or torchrun on 8 GPUs")
    device_info = check_device()
    if "KIMI_BENCH_LIB" not in os.environ:
        raise RuntimeError("use benchmark/kimi_h96_b300/run.sh to build and run the benchmark")
    rank = 0
    devices = [device_info]
    if world == 8:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        devices = [None] * world
        dist.all_gather_object(devices, device_info)
    try:
        environment = dict(
            run_utc=datetime.now(timezone.utc).isoformat(), commit=os.getenv("KIMI_BENCH_COMMIT"),
            devices=devices, world_size=world, cuda=torch.version.cuda, torch=torch.__version__,
            nccl=torch.cuda.nccl.version() if world > 1 else None,
            mode="eager" if args.eager else "cuda_graph",
            nvcc=os.getenv("KIMI_BENCH_NVCC"), driver=os.getenv("KIMI_BENCH_DRIVER"),
            stage_order="alternating", clock="cuda_events", row_stat="max_rank_round_mean_us",
            heads=H, qk_dim=D, v_dim=V, page_size=PAGE, global_topk=CAP, record_bytes=656,
        )
        if rank == 0:
            print(f"{device_info['gpu']}  GPUs={world}  {environment['mode']}  "
                  f"per-GPU useful TFLOPS, median of {args.samples} round means")
        # A dedicated non-default stream is shared by all launches and events.
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            run(args, world, rank, environment)
    finally:
        if world == 8:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
