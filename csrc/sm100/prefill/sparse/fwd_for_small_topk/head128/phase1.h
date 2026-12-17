#pragma once

#include "params.h"

namespace sm100::fwd_for_small_topk::head128 {

inline constexpr int KIMI_HEADS = 96;
inline constexpr int KIMI_TOPK_TILE = 64;
inline constexpr int KIMI_MAX_SPLITS = 8;
inline constexpr int KIMI_RECORD_BYTES = 512 + 4 * sizeof(float) + 64 * sizeof(cutlass::bfloat16_t);
static_assert(KIMI_RECORD_BYTES == 656);

// This specialization consumes the V3.2 layout, not MODEL1's block scales.
// Fields in SparseAttnFwdParams retain their flat row / logical slot semantics.
struct KimiPagedParams : SparseAttnFwdParams {
    uint8_t* records;
    int page_size;
    int page_pitch;  // in records, including inter-page padding
    int rows_per_length;
};

// Host dispatch depends only on shape. Keep this identical for workspace,
// output TMA extent and grid.y, including the single-tile case.
inline constexpr int kimi_splits(int rows, int capacity) {
    int n = rows <= 8 ? KIMI_MAX_SPLITS : rows <= 16 ? 4 : rows <= 32 ? 2 : 1;
    while (n > 1 && n * KIMI_TOPK_TILE > capacity) n /= 2;
    return n;
}
static_assert(kimi_splits(8, 2048) == 8 && kimi_splits(16, 2048) == 4);
static_assert(kimi_splits(32, 2048) == 2 && kimi_splits(33, 2048) == 1);
static_assert(kimi_splits(1, 64) == 1 && kimi_splits(8, 256) == 4);

struct KimiWork {
    int length, begin, end;
};

// Partition only live tiles. The first remainder splits own one extra tile.
// A whole 2-CTA cluster must agree on an empty interval before any allocation.
__host__ __device__ inline constexpr KimiWork kimi_work(
        int length, int capacity, int split, int splits) {
    const int live = length < 0 ? 0 : (length > capacity ? capacity : length);
    const int tiles = live == 0 ? 0 : 1 + (live - 1) / KIMI_TOPK_TILE;
    const int per_split = tiles / splits, extra = tiles % splits;
    const int begin = split * per_split + (split < extra ? split : extra);
    return {live, begin, begin + per_split + (split < extra)};
}
static_assert(kimi_work(256, 2048, 4, 8).begin == kimi_work(256, 2048, 4, 8).end);
static_assert(kimi_work(257, 2048, 4, 8).end == 5);

void run_kimi_paged(const KimiPagedParams& p);
void merge_kimi(const SparseAttnFwdParams& p, int splits,
                cutlass::bfloat16_t* out, float* maxima, float* lse);

template<SparseAttnFwdMode FWD_MODE, int D_QK>
void run_fwd_for_small_topk_phase1_kernel(const SparseFwdArgT<FWD_MODE>& params);

}
