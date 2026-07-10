import argparse
import csv
import statistics
from dataclasses import dataclass
from typing import Iterable, List, Tuple

import torch
import kernelkit as kk

import lib
from lib import PrefixCacheBatchConfig, TestParam


D_QK = 576
D_V = 512
H_Q = 128
H_KV = 1


@dataclass(frozen=True)
class BenchCase:
    group: str
    name: str
    batch_size: int
    q_per_request: int
    shared_kv: int
    private_kv: int
    shared_topk: int
    private_topk: int

    @property
    def s_q(self) -> int:
        return self.batch_size * self.q_per_request

    @property
    def s_kv(self) -> int:
        return self.shared_kv + self.batch_size * self.private_kv

    @property
    def topk(self) -> int:
        return self.shared_topk + self.private_topk

    @property
    def shared_ratio(self) -> float:
        return self.shared_topk / self.topk

    def to_test_param(self, seed: int, runs: int) -> TestParam:
        return TestParam(
            s_q=self.s_q,
            s_kv=self.s_kv,
            topk=self.topk,
            h_q=H_Q,
            h_kv=H_KV,
            d_qk=D_QK,
            d_v=D_V,
            seed=seed,
            check_correctness=False,
            num_runs=runs,
            have_attn_sink=True,
            prefix_cache=PrefixCacheBatchConfig(
                batch_size=self.batch_size,
                q_per_request=self.q_per_request,
                shared_kv=self.shared_kv,
                shared_topk=self.shared_topk,
                private_kv=self.private_kv,
                private_topk=self.private_topk,
            ),
        )


def build_cases() -> List[BenchCase]:
    cases: List[BenchCase] = []

    for bs in [1, 2, 4, 8]:
        for seq in [128, 512, 1024]:
            cases.append(
                BenchCase(
                    group="bs_seq",
                    name=f"bs{bs}_seq{seq}",
                    batch_size=bs,
                    q_per_request=seq,
                    shared_kv=8192,
                    private_kv=512,
                    shared_topk=1792,
                    private_topk=256,
                )
            )

    for shared_kv in [2048, 4096, 8192, 16384, 20480]:
        cases.append(
            BenchCase(
                group="shared_kv",
                name=f"sharedkv{shared_kv}",
                batch_size=8,
                q_per_request=512,
                shared_kv=shared_kv,
                private_kv=512,
                shared_topk=1792,
                private_topk=256,
            )
        )

    for private_kv in [200, 256, 512, 1024]:
        cases.append(
            BenchCase(
                group="private_kv",
                name=f"privatekv{private_kv}",
                batch_size=8,
                q_per_request=512,
                shared_kv=8192,
                private_kv=private_kv,
                shared_topk=1856,
                private_topk=192,
            )
        )

    low_shared_cases: Iterable[Tuple[int, int, int]] = [
        (1024, 1024, 1024),
        (1536, 1536, 512),
        (1856, 1856, 192),
        (2048, 1856, 192),
        (4096, 1856, 192),
        (8192, 1856, 192),
        (20480, 1856, 192),
    ]
    for shared_kv, shared_topk, private_topk in low_shared_cases:
        cases.append(
            BenchCase(
                group="low_shared_feasible",
                name=f"sharedkv{shared_kv}_split{shared_topk}_{private_topk}",
                batch_size=8,
                q_per_request=512,
                shared_kv=shared_kv,
                private_kv=1024,
                shared_topk=shared_topk,
                private_topk=private_topk,
            )
        )

    return cases


def build_long_prefix_private_cases() -> List[BenchCase]:
    cases: List[BenchCase] = []
    topk = 2048
    for shared_kv in [65536, 131072, 262144]:
        for private_topk in [200, 400]:
            cases.append(
                BenchCase(
                    group="long_prefix_private",
                    name=f"sharedkv{shared_kv}_private{private_topk}",
                    batch_size=8,
                    q_per_request=512,
                    shared_kv=shared_kv,
                    private_kv=private_topk,
                    shared_topk=topk - private_topk,
                    private_topk=private_topk,
                )
            )
    return cases


def bench_cuda_events(fn, warmups: int, runs: int) -> float:
    return kk.bench_by_cuda_events(
        fn,
        num_warmups_each=warmups,
        num_runs_each=runs,
    ) * 1e6


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


@torch.inference_mode()
def run_case(case: BenchCase, seed: int, rounds: int, warmups: int, runs: int):
    p = case.to_test_param(seed=seed, runs=runs)
    t = lib.generate_testcase(p)

    def regular():
        return lib.run_flash_mla_sparse_fwd(p, t, False)

    def prefix():
        return lib.run_flash_mla_sparse_prefix_cache_fwd(p, t, False)

    regular_out, regular_max, regular_lse = regular()
    prefix_out, prefix_max, prefix_lse = prefix()
    torch.cuda.synchronize()

    sanity = {
        "out_max_diff": max_abs_diff(regular_out, prefix_out),
        "max_logits_max_diff": max_abs_diff(regular_max, prefix_max),
        "lse_max_diff": max_abs_diff(regular_lse, prefix_lse),
    }

    regular_times = []
    prefix_times = []
    for round_idx in range(rounds):
        if round_idx % 2 == 0:
            regular_times.append(bench_cuda_events(regular, warmups, runs))
            prefix_times.append(bench_cuda_events(prefix, warmups, runs))
        else:
            prefix_times.append(bench_cuda_events(prefix, warmups, runs))
            regular_times.append(bench_cuda_events(regular, warmups, runs))
        torch.cuda.synchronize()

    regular_med = statistics.median(regular_times)
    prefix_med = statistics.median(prefix_times)
    regular_avg = statistics.mean(regular_times)
    prefix_avg = statistics.mean(prefix_times)

    return {
        "group": case.group,
        "name": case.name,
        "bs": case.batch_size,
        "seq": case.q_per_request,
        "s_q": case.s_q,
        "shared_kv": case.shared_kv,
        "private_kv": case.private_kv,
        "topk": case.topk,
        "shared_topk": case.shared_topk,
        "private_topk": case.private_topk,
        "shared_ratio": case.shared_ratio,
        "regular_med_us": regular_med,
        "prefix_med_us": prefix_med,
        "speedup_med": regular_med / prefix_med,
        "regular_avg_us": regular_avg,
        "prefix_avg_us": prefix_avg,
        "speedup_avg": regular_avg / prefix_avg,
        **sanity,
    }


def print_markdown(rows) -> None:
    for group in ["bs_seq", "shared_kv", "private_kv", "low_shared_feasible", "long_prefix_private"]:
        group_rows = [row for row in rows if row["group"] == group]
        if not group_rows:
            continue
        print()
        print(f"### {group}")
        print(
            "| name | bs | seq/request | shared_kv | private_kv | "
            "shared/private topk | regular median (us) | prefix median (us) | speedup |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in group_rows:
            print(
                f"| {row['name']} | {row['bs']} | {row['seq']} | "
                f"{row['shared_kv']} | {row['private_kv']} | "
                f"{row['shared_topk']}/{row['private_topk']} | "
                f"{row['regular_med_us']:.1f} | {row['prefix_med_us']:.1f} | "
                f"{row['speedup_med']:.3f}x |"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--case-set",
        choices=["default", "long-prefix-private"],
        default="default",
    )
    parser.add_argument("--groups", nargs="*", default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--seed-base", type=int, default=1000)
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError(f"Expected a CUDA device, got {args.device}")
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")

    if args.case_set == "default":
        cases = build_cases()
    elif args.case_set == "long-prefix-private":
        cases = build_long_prefix_private_cases()
    else:
        raise ValueError(f"Unknown case set: {args.case_set}")
    if args.groups:
        selected_groups = set(args.groups)
        cases = [case for case in cases if case.group in selected_groups]
    if args.max_cases is not None:
        cases = cases[:args.max_cases]

    rows = []
    for idx, case in enumerate(cases):
        print(f"Running {case.group}/{case.name}")
        row = run_case(
            case,
            seed=args.seed_base + idx,
            rounds=args.rounds,
            warmups=args.warmups,
            runs=args.runs,
        )
        rows.append(row)
        print(
            f"{case.group},{case.name},regular_med={row['regular_med_us']:.3f} us,"
            f"prefix_med={row['prefix_med_us']:.3f} us,"
            f"speedup={row['speedup_med']:.6f}x,"
            f"out_diff={row['out_max_diff']:.3g},"
            f"lse_diff={row['lse_max_diff']:.3g}"
        )

    fieldnames = [
        "group",
        "name",
        "bs",
        "seq",
        "s_q",
        "shared_kv",
        "private_kv",
        "topk",
        "shared_topk",
        "private_topk",
        "shared_ratio",
        "regular_med_us",
        "prefix_med_us",
        "speedup_med",
        "regular_avg_us",
        "prefix_avg_us",
        "speedup_avg",
        "out_max_diff",
        "max_logits_max_diff",
        "lse_max_diff",
    ]
    if args.csv:
        with open(args.csv, "w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print()
    print("CSV:")
    print(",".join(fieldnames))
    for row in rows:
        print(",".join(str(row[name]) for name in fieldnames))

    print_markdown(rows)

    print()
    print("Summary:")
    for group in ["bs_seq", "shared_kv", "private_kv", "low_shared_feasible", "long_prefix_private"]:
        speedups = [row["speedup_med"] for row in rows if row["group"] == group]
        if not speedups:
            continue
        print(
            f"{group}: min={min(speedups):.4f}x "
            f"median={statistics.median(speedups):.4f}x "
            f"max={max(speedups):.4f}x"
        )


if __name__ == "__main__":
    main()
