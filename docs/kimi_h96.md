# Experimental SM100f H96 sparse MLA

This branch targets BF16 queries with 96 heads, QK width 576 and V width 512.
The kernel uses a Blackwell two-CTA cluster and the small-TopK dual-GEMM layout.
It has two input paths. Both share the QK/softmax/PV loop, static split policy
and 64-slot tiles. Neither needs a device tile-scheduler metadata kernel.
This is an experimental implementation pending a CUDA build, device correctness
tests and profiling. No measured GPU speedup is claimed.

## Paged decode

```python
from flash_mla import flash_mla_with_kvcache, get_mla_metadata

meta, _ = get_mla_metadata()
o, lse = flash_mla_with_kvcache(
    q, cache, None, None, 512, meta,
    softmax_scale=sm_scale, is_fp8_kvcache=True,
    indices=ids, topk_length=lengths,
)
```

- Q is contiguous BF16 [B,S,96,576]. Pass the model's actual positive scale.
- Cache is [pages,page_size,1,656] in uint8, int8 or float8_e4m3fn storage.
  Each record contains E4M3 NoPE bytes [0,512), four FP32 dequantization
  multipliers [512,528) and BF16 RoPE [528,656). One scale covers 128 values.
  Page pitch may include gaps in whole records. Within a page the records are contiguous.
- IDs are contiguous int32 [B,S,capacity]. Use page_id * page_size + offset
  in the local physical cache. Do not count inter-page padding in IDs.
- Optional contiguous int32 lengths can be [B] or [B,S]. No length means full
  capacity. The metadata object retains shape checks and no scheduling tensors.
- Output is BF16 [B,S,96,512]. Natural-log LSE is FP32 [B,96,S].
- Use a fresh metadata object for a new shape. No causal mode, sinks or extra KV.

## Flat BF16 comparison path

```python
from flash_mla import flash_mla_sparse_fwd
o, peak, lse = flash_mla_sparse_fwd(q, kv, ids, sm_scale, topk_length=lengths)
```

Pass contiguous BF16 Q [rows,96,576], BF16 KV [slots,1,576],
int32 IDs [rows,1,capacity] and optional int32 lengths [rows].
Peak and LSE are [rows,96]. No prefix sharing or sinks.

Both APIs require a positive capacity divisible by 64, 16-byte aligned Q/KV
and 32-byte aligned IDs. Only the prefix [0,clamp(length,0,capacity)) is live.
Holes and out-of-range IDs are masked. A prefix length counts positions,
not valid IDs scattered across the full capacity. DCP must localize and compact
IDs upstream for the shorter loop. Inter-rank reduction is outside this kernel.
Empty rows return O=0 and LSE=+inf (flat peak=-inf). Convert this empty sentinel
to -inf before a conventional cross-rank logsumexp, guarding all-empty rows.

## Layout and scheduling

- Each cluster owns one (query row, split). There are 128 physical head slots.
  TMA bounds mask the last 32, so no global Q padding or head-merge kernel
  is needed. Physical MMA work still covers the padded rows.
- Q fragments read [0,320) and [256,576). K on CTA 0 is [0,256) plus
  64 zeros. CTA 1 supplies [256,512) plus the 64 RoPE values.
  This yields 20 K16 iterations for dual QK, followed by P exchange and
  reduction. PV only consumes the first 256 features per CTA.
- Q occupies TMEM columns [256,416), P [448,512). Two 40 KiB K buffers
  are dedicated. Stage 2 borrows the beginning of the 80 KiB Q region
  after UTCCP completes. The final PV must finish before O staging.
- For packed KV, warp 9 produces masks, physical coordinates and FP32 scales.
  Warps 10 and 11 gather raw NoPE into a two-stage ring. Warps 4 through 7
  dequantize in shared memory. Warp 8 on CTA 1 gathers RoPE directly into
  the destination K stage. CTA 0 writes the zero slab during dequantization.
  The K-ready barrier counts eight warp arrivals across the pair plus
  the issuer and 8192 bytes of RoPE. Both K producers wait for Q release.
- The grid chooses 8/4/2/1 splits at up to 8/16/32/more rows, bounded by
  capacity. Partition the live tile count evenly on device at replay time.
  With 8 splits and length 256 only 4 clusters do MMA. Empty clusters
  write sentinels and return before TMEM allocation. The merge ignores
  their unwritten partial outputs. Multi-split O partials are BF16 with
  FP32 merge weights, so split and unsplit results can differ by rounding.

## Validation

Build on Linux with CUDA 12.9+ and the fork's pinned CUTLASS version.

```bash
git submodule update --init --recursive
python -m pip install --no-build-isolation -v -e .
python -m pytest -q tests/test_kimi_h96.py
compute-sanitizer --tool memcheck --error-exitcode 1 python -m pytest -q tests/test_kimi_h96.py -k paged
compute-sanitizer --tool racecheck --error-exitcode 1 python -m pytest -q tests/test_kimi_h96.py -k graph
compute-sanitizer --tool synccheck --error-exitcode 1 python -m pytest -q tests/test_kimi_h96.py -k graph
```

Check ptxas register/spill and shared memory reports before benchmarking.
Use matching KV precision, local lengths and graph mode, and include split
merge time. Check DCP compaction and collective costs separately.

## Physical B300 benchmark

See [the H96 benchmark](../benchmark/kimi_h96_b300/README.md) for single-GPU
and eight-GPU commands. The control uses two K stages. The production path
retains three. Both use the same sparse loop, scheduler and split merge.

## PantheonSim B300 functional test

[The workflow](../.github/workflows/kimi-h96-b300.yml) runs on a CPU-only
Ubuntu runner with CUDA 13.0. To repeat it on Linux with the CUDA toolkit
and [PantheonSim](https://github.com/pantheongpu/pantheonsim) installed:

```bash
git submodule update --init csrc/cutlass
bash tests/pantheonsim/run.sh
```

The test builds the production D576 translation unit and the benchmark control
with shared cudart. Each paged case runs on both pipelines.
It checks that the PTX contains 2-CTA MMA, UTCCP and Gather4 and runs the
assembled SM100f cubin on the `nvidia/b300` profile with the SASS engine.
This avoids a PantheonSim PTX parser error on the nvcc 13.0 output.
The C++ driver calls the same flat and paged kernel launchers and merge
as the Torch binding. It skips the binding itself. It compares all 96 heads and all 512 output components
with independent CPU attention over BF16 operands with FP64 accumulation.
Absolute/relative tolerances are 0.015/0.02 for O and 0.002/0.002 for LSE
and the flat path's peak. Non-finite values fail except for empty-row
sentinels. The cache has 33 pages of 64 slots, with a poisoned record
between pages. Head 95 isolates the last RoPE feature.

| Input | Capacity | Live prefix | Coverage |
| --- | ---: | ---: | --- |
| Flat BF16 and paged FP8 | 64 | 63 | Single cluster, masked tail, holes and invalid IDs |
| Paged FP8 | 2048 | 0 | All splits empty, zero O and positive infinity LSE |
| Paged FP8 | 2048 | 129 | Three active splits and five empty splits |
| Paged FP8 | 2048 | 256 | Four active splits, 256 distinct local slots |
| Paged FP8 | 2048 | 1025 | Seventeen tiles, third K stage, rescale and merge |
| Paged FP8 | 2048 | 2048 | 2048 distinct slots, no lengths, four tiles per split wrap the K ring |

PantheonSim completes some asynchronous operations immediately and its B300
profile is uncalibrated. This check cannot establish timing, absence of races,
or CUDA Graph behavior. Use the hardware tests and sanitizers above for those.
