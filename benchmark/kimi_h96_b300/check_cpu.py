"""Run under torchrun with eight CPU workers. Never time the CPU path."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

import bench


def check_metrics():
    assert bench.work(512, 1) == (219043332096, 309237645312)
    assert bench.work(512, 8) == (27380416512, 38654705664)
    with TemporaryDirectory() as tmp:
        args = bench.parse_args(["--output", str(Path(tmp) / "test.csv")])
        a = bench.summarize(512, 1, "local", 1, {2: [400, 200, 600], 3: [100, 200, 300]})
        b = bench.summarize(512, 8, "local", 1, {2: [50], 3: [25]})
        bench.save(args, [a, b], [], {})
        with args.output.open() as f:
            saved = list(csv.DictReader(f))
        assert len(saved) == 2 and float(saved[0]["s3_speedup"]) == 2.
        assert a["s2_p95_us"] == 600 and a["s3_p50_us"] == 200
        assert a["s3_useful_tflops"] == b["s3_useful_tflops"] == 219043332096 / 2e8
        assert a["s2_mma_tflops"] == 309237645312 / 4e8
        assert b["s3_dcp1_over_current"] == 8
        assert json.loads(args.output.with_suffix(".json").read_text())["summary"] == [a, b]


def check_shards():
    assert dist.get_world_size() == 8
    rank = dist.get_rank()
    gen = torch.Generator().manual_seed(31)
    rows, slots = 2, 4096
    cache = bench.make_cache(slots, gen, "cpu")
    q = torch.randn((rows, bench.H, bench.D), dtype=torch.bfloat16, generator=gen)
    global_ids, local_ids = bench.make_ids(rows, slots, rank, gen, "cpu")
    for full, shard in zip(global_ids, local_ids):
        assert full.unique().numel() == 2048 and full.min() >= 0 and full.max() < slots
        assert torch.equal(shard[:256] * 8 + rank, full[full % 8 == rank])
        assert (shard[256:] == -1).all()
    scale = 192**-0.5
    ref = bench.reference(q, cache, global_ids, 2048, scale)
    _, o, lse = bench.reference(q, cache[rank::8].contiguous(), local_ids, 256, scale)
    packed = torch.empty((rows, bench.H, bench.V + 1))
    merged_o = torch.empty_like(o, dtype=torch.bfloat16)
    merged_lse = torch.empty_like(lse, dtype=torch.float32)
    bench.rank_merge(o.bfloat16(), lse.float(), torch.empty_like(merged_lse),
                     packed, merged_o, merged_lse)
    torch.testing.assert_close(merged_o.double(), ref[1], atol=.015, rtol=.02)
    torch.testing.assert_close(merged_lse.double(), ref[2], atol=1e-5, rtol=1e-6)
    bench.validate({2: (merged_o, merged_lse), 3: (merged_o, merged_lse)}, ref)
    if rank == 0:
        print("PASS balanced DCP8 and distributed LSE merge vs full FP64 reference")


if __name__ == "__main__":
    torch.set_num_threads(1)
    bench.torch, bench.dist = torch, dist
    check_metrics()
    dist.init_process_group("gloo")
    try:
        check_shards()
    finally:
        dist.destroy_process_group()
