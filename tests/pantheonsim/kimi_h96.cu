// A small standalone caller for the same CUDA translation unit as FlashMLA.
// No Torch, mock CUDA kernels or dependency on a physical GPU.
#include <cuda_runtime.h>
#include "../../benchmark/kimi_h96_b300/launch.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.h"

namespace {
namespace k = sm100::fwd_for_small_topk::head128;
using Bf = cutlass::bfloat16_t;
constexpr int H = 96, D = 576, V = 512, Page = 64, Pitch = 65;
constexpr int Pages = 33, Slots = Page * Pages;  // 2048 unique live IDs plus poisoned slot zero
constexpr float Scale = 0.07216878365f;  // 1/sqrt(192)
static_assert(sizeof(Bf) == 2 && k::KIMI_RECORD_BYTES == 656);

void check_cuda(cudaError_t err, const char* op) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(op) + " failed: " + cudaGetErrorString(err));
}
#define CUDA_CHECKED(op) check_cuda((op), #op)

template <typename T>
struct Buffer {
    T* ptr = nullptr;
    size_t n;
    explicit Buffer(size_t count) : n(count) {
        CUDA_CHECKED(cudaMalloc(&ptr, n * sizeof(T)));
        // Poison unwritten outputs, including partial O for empty splits.
        CUDA_CHECKED(cudaMemset(ptr, 0xff, n * sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
        CUDA_CHECKED(cudaMemcpy(ptr, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }
    std::vector<T> read() const {
        std::vector<T> v(n);
        CUDA_CHECKED(cudaMemcpy(v.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

struct Fixture {
    std::vector<Bf> q, kv;
    std::vector<uint8_t> cache;

    Fixture() : q(H * D), kv(Slots * D), cache(Pages * Pitch * 656, 0xff) {
        std::mt19937 gen(31);
        for (auto& x : q) x = Bf((int(gen() % 33) - 16) / 8.f);
        // Construct an independent reference from exactly representable E4M3
        // values. The four groups have different per-token FP32 multipliers.
        constexpr uint8_t codes[] = {0x30, 0x38, 0x3c, 0x40, 0xb0, 0xb8, 0xbc, 0xc0};
        constexpr float values[] = {.5f, 1.f, 1.5f, 2.f, -.5f, -1.f, -1.5f, -2.f};
        for (int slot = 1; slot < Slots; ++slot) {
            uint8_t* rec = cache.data() + ((slot / Page) * Pitch + slot % Page) * 656;
            for (int g = 0; g < 4; ++g) {
                float scale = (8 + 3 * g + slot % 5) / 32.f;
                std::memcpy(rec + 512 + 4 * g, &scale, sizeof(float));
                for (int i = 128 * g; i < 128 * (g + 1); ++i) {
                    int j = gen() % 8;
                    rec[i] = codes[j];
                    kv[slot * D + i] = Bf(values[j] * scale);
                }
            }
            for (int i = V; i < D; ++i)
                kv[slot * D + i] = Bf((int(gen() % 25) - 12) / 8.f);
            std::memcpy(rec + 528, &kv[slot * D + V], 128);
        }
        // Slot zero is in bounds but appears only after the active prefix.
        for (int i = 0; i < D; ++i) kv[i] = Bf(std::numeric_limits<float>::quiet_NaN());
        // Isolate RoPE on a head in the second CTA. Force a large rescale
        // when the final tile of the first three-tile partition arrives.
        std::fill_n(&q[95 * D], D, Bf(0.f));
        q[95 * D + 575] = Bf(8.f);
        kv[127 * D + 575] = Bf(16.f);
        std::memcpy(cache.data() + (Pitch + 63) * 656 + 654, &kv[127 * D + 575], 2);
    }
};

double compare(const char* what, int h, int d, double got, double want, double atol, double rtol) {
    double delta = std::abs(got - want);
    if (!std::isfinite(got) || !std::isfinite(want) || delta > atol + rtol * std::abs(want)) {
        std::fprintf(stderr, "%s mismatch h=%d d=%d got=%.9g expected=%.9g\n",
                     what, h, d, got, want);
        throw std::runtime_error("CPU reference mismatch");
    }
    return delta;
}

// Dense FP64 reference over valid logical slots. It never reads the page map,
// split boundaries, or device reduction buffers.
void verify(const Fixture& f, const std::vector<int>& ids, int live,
            const std::vector<Bf>& out, const std::vector<float>& lse,
            const std::vector<float>& peak) {
    std::vector<int> slots;
    for (int i = 0; i < live; ++i)
        if (ids[i] >= 0 && ids[i] < Slots) slots.push_back(ids[i]);
    double err_o = 0, err_lse = 0;
    for (int h = 0; h < H; ++h) {
        if (slots.empty()) {
            if (lse[h] != std::numeric_limits<float>::infinity() ||
                (!peak.empty() && peak[h] != -std::numeric_limits<float>::infinity()))
                throw std::runtime_error("bad empty-row LSE or peak");
            for (int d = 0; d < V; ++d)
                if (float(out[h * V + d]) != 0.f) throw std::runtime_error("nonzero empty O");
            continue;
        }
        std::vector<double> scores;
        for (int s : slots) {
            double dot = 0;
            for (int d = 0; d < D; ++d)
                dot += double(float(f.q[h * D + d])) * float(f.kv[s * D + d]);
            scores.push_back(dot * Scale);
        }
        double hi = *std::max_element(scores.begin(), scores.end());
        double sum = 0;
        std::vector<double> ref(V, 0);
        for (size_t i = 0; i < scores.size(); ++i) {
            double w = std::exp(scores[i] - hi);
            sum += w;
            for (int d = 0; d < V; ++d) ref[d] += w * float(f.kv[slots[i] * D + d]);
        }
        if (!peak.empty()) compare("peak", h, 0, peak[h], hi, .002, .002);
        err_lse = std::max(err_lse, compare("LSE", h, 0, lse[h], hi + std::log(sum), .002, .002));
        for (int d = 0; d < V; ++d)
            err_o = std::max(err_o, compare("O", h, d, float(out[h * V + d]), ref[d] / sum, .015, .02));
    }
    std::printf("  verified %d heads, max_abs_O=%.7g max_abs_LSE=%.7g\n", H, err_o, err_lse);
}

void run(const Fixture& f, bool paged, int capacity, int live) {
    const int splits = k::kimi_splits(1, capacity);
    std::printf("Running %s H96 D576 capacity=%d live=%d splits=%d\n",
                paged ? "paged FP8" : "flat BF16", capacity, live, splits);
    std::vector<int> ids(capacity, 0);
    if (live == 256 || live == 2048) {
        // 47 is odd, hence a permutation modulo these powers of two.
        // Keep every slot live and force page jumps on consecutive gathers.
        for (int i = 0; i < live; ++i) ids[i] = 1 + (i * 47 + 62) % live;
        std::iter_swap(ids.begin() + 128, std::find(ids.begin(), ids.begin() + live, 127));
    } else {
        for (int i = 0; i < live; ++i)
            ids[i] = i % 37 == 9 ? -1 : i % 61 == 11 ? Slots : 1 + (i * 47 + 62) % 126;
        if (live > 1) { ids[0] = 63; ids[1] = 64; }
        if (live > 128) ids[128] = 127;
    }

    Buffer<Bf> q(f.q), kv(f.kv), out(H * V), partial(H * V * splits);
    Buffer<uint8_t> cache(f.cache);
    Buffer<int> idx(ids), length(std::vector<int>{live});
    Buffer<float> lse(H), peak(H), part_lse(H * splits), part_peak(H * splits);
    if (paged) {
        for (int stages : {2, 3}) {
            std::printf("  testing %d-stage K pipeline\n", stages);
            CUDA_CHECKED(cudaMemset(out.ptr, 0xff, out.n * sizeof(Bf)));
            CUDA_CHECKED(cudaMemset(lse.ptr, 0xff, lse.n * sizeof(float)));
            CUDA_CHECKED(cudaMemset(partial.ptr, 0xff, partial.n * sizeof(Bf)));
            CUDA_CHECKED(cudaMemset(part_lse.ptr, 0xff, part_lse.n * sizeof(float)));
            const char* err = kimi_bench_launch(
                stages, 1, Slots, Page, Pitch, capacity, Scale, q.ptr, cache.ptr, idx.ptr,
                live == capacity ? nullptr : length.ptr, out.ptr, lse.ptr, partial.ptr,
                part_lse.ptr, nullptr);
            if (err) throw std::runtime_error(err);
            CUDA_CHECKED(cudaDeviceSynchronize());
            verify(f, ids, live, out.read(), lse.read(), {});
        }
        return;
    }
    SparseAttnFwdParams p{};
    p.s_q = 1; p.s_kv = Slots; p.h_q = H; p.h_kv = 1;
    p.d_qk = D; p.d_v = V; p.topk = capacity;
    p.sm_scale = Scale; p.sm_scale_div_log2 = Scale * 1.44269504089f;
    p.q = q.ptr; p.kv = kv.ptr;
    p.indices = idx.ptr; p.topk_length = live == capacity ? nullptr : length.ptr;
    p.stride_q_s_q = H * D; p.stride_q_h_q = D;
    p.stride_kv_s_kv = p.stride_kv_h_kv = D;
    p.stride_indices_s_q = p.stride_indices_h_kv = capacity;
    p.out = splits == 1 ? out.ptr : partial.ptr;
    p.lse = splits == 1 ? lse.ptr : part_lse.ptr;
    p.max_logits = splits == 1 ? peak.ptr : part_peak.ptr;
    k::run_fwd_for_small_topk_phase1_kernel<SparseAttnFwdMode::Prefill, 576>(p);
    CUDA_CHECKED(cudaGetLastError());
    CUDA_CHECKED(cudaDeviceSynchronize());
    if (splits > 1) {
        k::merge_kimi(p, splits, out.ptr, peak.ptr, lse.ptr);
        CUDA_CHECKED(cudaGetLastError());
        CUDA_CHECKED(cudaDeviceSynchronize());
    }
    verify(f, ids, live, out.read(), lse.read(), peak.read());
}
} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        cudaDeviceProp prop{};
        CUDA_CHECKED(cudaGetDeviceProperties(&prop, 0));
        std::printf("CUDA device %s, SM %d.%d\n", prop.name, prop.major, prop.minor);
        if (prop.major != 10 || prop.minor != 3 || !std::strstr(prop.name, "B300"))
            throw std::runtime_error("expected the NVIDIA B300 SM103 profile");
        const Fixture f;
        run(f, false, 64, 63);
        run(f, true, 64, 63);
        run(f, true, 2048, 0);
        run(f, true, 2048, 129);   // 3 live partitions, 5 empty
        run(f, true, 2048, 256);   // compact DCP prefix, four full tiles
        run(f, true, 2048, 1025);  // 17 tiles over 8 splits, first uses Q as K stage 2
        run(f, true, 2048, 2048);  // no length tensor, four tiles per split wrap the K ring
        std::puts("PASS Kimi H96 B300 (7 inputs, 13 comparisons)");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
