#pragma once

// Private ABI for the standalone benchmark and the simulator test.
// Device buffers are owned by the caller and must outlive graph replay.
extern "C" int kimi_bench_splits(int rows, int capacity);
extern "C" const char* kimi_bench_launch(
    int stages, int rows, int slots, int page_size, int page_pitch, int capacity,
    float scale, void* q, void* cache, void* ids, void* lengths,
    void* out, void* lse, void* partial, void* partial_lse, void* stream);
