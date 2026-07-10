import time
import sys
import argparse

import torch
import kernelkit as kk

from lib import TestParam
import lib
import ref

_counter = kk.Counter()

@torch.inference_mode()
def run_test(
    p: TestParam,
    use_prefix_cache_api: bool = False,
    use_cuda_event_bench: bool = False,
) -> bool:
    if p.seed == -1:
        global _counter
        p.seed = _counter.next()

    print("================")
    print(f"Running on {p}")
    torch.cuda.empty_cache()

    t = lib.generate_testcase(p)
    lib.print_prefix_cache_batch_stats(p, t)
    torch.cuda.synchronize()
    
    def run_prefill():
        if use_prefix_cache_api and p.prefix_cache is not None:
            return lib.run_flash_mla_sparse_prefix_cache_fwd(p, t, False)
        return lib.run_flash_mla_sparse_fwd(p, t, False)
    
    prefill_ans_out, prefill_ans_max_logits, prefill_ans_lse = run_prefill()
    torch.cuda.synchronize()

    if p.num_runs > 0:
        flops_and_mem_vol = lib.count_flop_and_mem_vol(p, t)
        if use_prefix_cache_api or use_cuda_event_bench:
            prefill_ans_time = kk.bench_by_cuda_events(run_prefill, num_warmups_each=3, num_runs_each=p.num_runs)
        else:
            prefill_ans_time = kk.bench_kineto(run_prefill, num_tests=p.num_runs).get_kernel_time("sparse_attn_fwd")
        prefill_flops = flops_and_mem_vol.fwd_flop/prefill_ans_time/1e12
        prefill_mem_bw = flops_and_mem_vol.fwd_mem_vol/prefill_ans_time/1e12
        bench_label = "Prefill e2e" if use_prefix_cache_api or use_cuda_event_bench else "Prefill"
        print(f"{bench_label}:  {prefill_ans_time*1e6:4.0f} us, {prefill_flops:6.1f} TFlops, {prefill_mem_bw:4.2f} TBps")

    if p.check_correctness:
        torch.cuda.synchronize()
        ref_out, ref_out_fp32, ref_max_logits, ref_lse = ref.ref_sparse_attn_fwd(p, t)
        ref_lse[ref_lse == float("-inf")] = float("+inf")
        torch.cuda.synchronize()

        is_correct = True
        is_correct &= kk.check_is_allclose("out", prefill_ans_out.float(), ref_out_fp32, abs_tol=8e-4, rel_tol=3.01/128, cos_diff_tol=7e-6)
        is_correct &= kk.check_is_allclose("max_logits", prefill_ans_max_logits, ref_max_logits, abs_tol=1e-6, rel_tol=2.01/65536)
        is_correct &= kk.check_is_allclose("lse", prefill_ans_lse, ref_lse, abs_tol=1e-6, rel_tol=2.01/65536)

        return is_correct
    else:
        return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-index", type=int, default=None, help="Run one generated testcase by 0-based index.")
    parser.add_argument("--max-cases", type=int, default=None, help="Run only the first N generated testcases.")
    parser.add_argument(
        "--prefix-cache-batch",
        action="store_true",
        help="Run prefix-cache-like sparse prefill cases with shared prefix KV and per-request private KV.",
    )
    parser.add_argument(
        "--prefix-cache-api",
        action="store_true",
        help="Use the split shared-prefix/private sparse prefill API for prefix-cache cases.",
    )
    parser.add_argument(
        "--cuda-event-bench",
        action="store_true",
        help="Use CUDA event end-to-end timing instead of Kineto per-kernel timing.",
    )
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('high')

    correctness_cases = [
        # Regular shapes
        TestParam(s_q, s_kv, topk, h_q=h_q, num_runs=0, d_qk=d_qk)
        for d_qk in [512, 576]
        for h_q in [
            128, 64
        ]
        for s_kv, topk in [
            # Regular shapes
            (128, 128),
            (256, 256),
            (512, 512),

            # Irregular shapes
            (592, 128),
            (1840, 256),
            (1592, 384),
            (1521, 512),

            # Irregular shapes with OOB TopK
            (95, 128),
            (153, 256),
            (114, 384),
        ]
        for s_q in [
            1, 62, 213
        ]
    ]

    correctness_cases_with_features = [
        TestParam(s_q, s_kv, topk, h_q=h_q, num_runs=0, have_attn_sink=have_attn_sink, have_topk_length=have_topk_length, d_qk=d_qk)
        for d_qk in [512, 576]
        for h_q in [
            128, 64
        ]
        for s_kv, topk in [
            (592, 128),
            (1840, 256),
            (1592, 384),
            (1521, 512),

            (95, 128),
            (153, 256),
            (114, 384),
        ]
        for s_q in [62, 213]
        for have_sink_lse in [False, True]
        for have_attn_sink in [False, True]
        for have_topk_length in [False, True]
    ]

    corner_cases = [
        TestParam(s_q, s_kv, topk, h_q=h_q, is_all_indices_invalid=True, num_runs=0, have_attn_sink=True, have_topk_length=True, d_qk=d_qk)
        for d_qk in [512, 576]
        for h_q in [
            128, 64
        ]
        for s_q, s_kv, topk in [
            (1, 128, 128),
            (1, 256, 256),
            (1234, 4321, 4096),
            (4096, 2048, 2048)
        ]
    ] + [
        # In these cases, some blocks may not have any valid topk indices
        TestParam(s_q, s_kv, topk, h_q=h_q, is_all_indices_invalid=False, num_runs=0, have_attn_sink=True, have_topk_length=True, d_qk=d_qk)
        for d_qk in [512, 576]
        for h_q in [
            128, 64
        ]
        for s_kv, topk in [
            (32, 2048),
            (64, 8192)
        ]
        for s_q in [1, 1024]
    ] + [
        # In this testcase, s_q is really large, so we cannot put it on the second dimension of grid shape
        TestParam(70000, 256, 256, h_q=h_q, check_correctness=False, num_runs=0, have_attn_sink=True, have_topk_length=True, d_qk=d_qk)
        for d_qk in [512, 576]
        for h_q in [
            128, 64
        ]
    ]

    performance_case_templates = [
        # V3.2
        (576, 128, 2048, [8192, 32768, 65536, 98304, 131072]),
        # MODEL1 CONFIG1
        (512, 64, 512, [8192, 32768, 49152, 65536]),
        # MODEL1 CONFIG2
        (512, 128, 1024, [8192, 32768, 49152, 65536]),
    ]

    performance_cases = [
        TestParam(s_q, s_kv, topk, h_q=h_q, d_qk=d_qk, have_attn_sink=True)
        for (d_qk, h_q, topk, s_kv_list) in performance_case_templates
        for s_q in [4096]
        for s_kv in s_kv_list
    ]

    def prefix_cache_batch_case(
        *,
        batch_size: int,
        q_per_request: int,
        shared_kv: int,
        shared_topk: int,
        private_kv: int,
        private_topk: int,
        **kwargs,
    ) -> TestParam:
        return TestParam(
            s_q=batch_size * q_per_request,
            s_kv=shared_kv + batch_size * private_kv,
            topk=shared_topk + private_topk,
            prefix_cache=lib.PrefixCacheBatchConfig(
                batch_size=batch_size,
                q_per_request=q_per_request,
                shared_kv=shared_kv,
                shared_topk=shared_topk,
                private_kv=private_kv,
                private_topk=private_topk,
            ),
            **kwargs,
        )

    prefix_cache_correctness_cases = [
        prefix_cache_batch_case(
            batch_size=3,
            q_per_request=7,
            shared_kv=257,
            shared_topk=64,
            private_kv=96,
            private_topk=64,
            h_q=h_q,
            d_qk=d_qk,
            num_runs=0,
        )
        for d_qk in [512, 576]
        for h_q in [64, 128]
    ] + [
        prefix_cache_batch_case(
            batch_size=4,
            q_per_request=8,
            shared_kv=384,
            shared_topk=128,
            private_kv=160,
            private_topk=128,
            h_q=h_q,
            d_qk=d_qk,
            num_runs=0,
        )
        for d_qk in [512, 576]
        for h_q in [64, 128]
    ]

    prefix_cache_performance_cases = [
        prefix_cache_batch_case(
            batch_size=8,
            q_per_request=512,
            shared_kv=32768,
            shared_topk=1792,
            private_kv=512,
            private_topk=256,
            h_q=128,
            d_qk=576,
            have_attn_sink=True,
            check_correctness=False,
        )
    ]

    if args.prefix_cache_batch:
        testcases = prefix_cache_correctness_cases + prefix_cache_performance_cases
    else:
        testcases = correctness_cases + correctness_cases_with_features + prefix_cache_correctness_cases + corner_cases + performance_cases
    if args.case_index is not None:
        if args.case_index < 0 or args.case_index >= len(testcases):
            raise ValueError(f"--case-index must be in [0, {len(testcases)}), got {args.case_index}")
        testcases = [testcases[args.case_index]]
    elif args.max_cases is not None:
        if args.max_cases < 0:
            raise ValueError(f"--max-cases must be non-negative, got {args.max_cases}")
        testcases = testcases[:args.max_cases]

    is_no_cooldown = lib.is_no_cooldown()
    failed_cases = []
    for test in testcases:
        if test != testcases[0] and test.num_runs > 0 and not is_no_cooldown:
            time.sleep(0.3)
        is_correct = run_test(test, args.prefix_cache_api, args.cuda_event_bench)
        if not is_correct:
            failed_cases.append(test)
    
    if len(failed_cases) > 0:
        print(f"\033[31m\033[1m{len(failed_cases)} / {len(testcases)} cases failed:\033[0m")
        for case in failed_cases:
            print(f"    {case}")
        sys.exit(1)
    else:
        print(f"\033[32m\033[1mAll {len(testcases)} cases passed!\033[0m")
