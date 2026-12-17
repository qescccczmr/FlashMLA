# Experimental SM100f H96 sparse attention

Base: qescccczmr/FlashMLA 4a1eb4e4714cdc1ce8f5d48f1b63a880c187aa69. Requires CUDA 12.9+ and the fork's submodules.
This is a BF16 flat-cache path for decode rows through the sparse forward API.
The separate paged FP8 decode API is unchanged. No measured speedup is claimed.

```bash
git submodule update --init --recursive
python -m pip install --no-build-isolation -v -e .
python -m pytest -q tests/test_kimi_h96.py
compute-sanitizer --tool memcheck python -m pytest -q tests/test_kimi_h96.py -k rope
compute-sanitizer --tool racecheck python -m pytest -q tests/test_kimi_h96.py -k graph
```

```python
from flash_mla import flash_mla_sparse_fwd
out, peak, lse = flash_mla_sparse_fwd(q, kv, ids, sm_scale, topk_length=lengths)
```

Pass contiguous BF16 q [rows,96,576], kv [slots,1,576], int32 ids [rows,1,capacity]
and optional int32 lengths [rows]. Capacity is a positive multiple of 64.
Use the model's actual scale. IDs are local flat slot numbers, with -1 for holes.
For DCP, compact local IDs into the prefix before setting lengths. The caller
owns inter-rank reduction. Empty rows use FlashMLA's +inf LSE sentinel.
No prefix sharing or sinks. No host readback of lengths or scheduler metadata.

The physical M128 tile uses TMA bounds for 96 heads. No global Q padding or
head merge is needed. The two 320-wide Q fragments start at 0 and 256.
CTA0 zero-fills the overlapping K slice and CTA1 loads the RoPE tail.
PV uses just the first 256 columns per CTA. Q occupies TMEM columns
[256,416), P [448,512). Two 40 KiB K stages are dedicated. The third
borrows the 80 KiB Q region after the UTCCP completion barrier and before
the final PV completion permits output staging. CLC is disabled for H96.

The static grid uses 8/4/2/1 splits for up to 8/16/32/more rows,
bounded by capacity. Each cluster partitions the live tile range at replay.
Empty splits execute one fully masked tile. Partial outputs are BF16 and
the merge weights are FP32, so split rounding differs from unsplit.
Validate the TMA descriptors, alias barriers, correctness and performance
on a target GPU before deployment.
