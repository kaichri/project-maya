// Capture/direct repeated-step parity, dynamic tables, plans and request counts.
#include "../src/core/glm_layer_graphs.hpp"
#include "maya/kernels/glm_fast.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace gf = maya::kernels::glmf;
using maya::core::glmfast::LayerGraphs;

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glm_layer_graph_test: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
static void require(bool ok, const std::string& msg) {
    if (!ok) { std::fprintf(stderr, "glm_layer_graph_test: %s\n", msg.c_str()); std::exit(1); }
}
template<class T> static T* alloc(size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)));
    check(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
__global__ void planned(const unsigned long long* table, const int* index, unsigned* counter,
                        int* output, unsigned long long plan, int layer) {
    *output = *(const int*) table[*index] + (int) plan * 17 + layer * 23 + (int) *counter;
    ++*counter;
}

int main() {
    constexpr int H = 2, HD = 128, N = H * HD, S = H * HD * HD, Q = N / 32 * 36, STEPS = 96;
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream));
    float *q = alloc<float>(N), *k = alloc<float>(N), *v = alloc<float>(N), *g1 = alloc<float>(N);
    float *g2 = alloc<float>(N), *beta = alloc<float>(H), *norm = alloc<float>(HD);
    float *sa = alloc<float>(S), *sb = alloc<float>(S);
    unsigned char *oa = alloc<unsigned char>(Q), *ob = alloc<unsigned char>(Q);
    int *values = alloc<int>(2), *index = alloc<int>(1), *pa = alloc<int>(1), *pb = alloc<int>(1);
    unsigned *ca = alloc<unsigned>(1), *cb = alloc<unsigned>(1);
    auto* table = alloc<unsigned long long>(2);
    std::vector<float> h(N), a(S), b(S);
    std::vector<unsigned char> qa(Q), qb(Q);
    for (int i = 0; i < N; ++i) h[i] = 0.03f * std::cos((float) i);
    check(cudaMemcpy(k, h.data(), N * 4, cudaMemcpyHostToDevice));
    std::fill(h.begin(), h.end(), -0.2f);
    check(cudaMemcpy(g1, h.data(), N * 4, cudaMemcpyHostToDevice));
    std::fill(h.begin(), h.end(), 0.5f);
    check(cudaMemcpy(g2, h.data(), N * 4, cudaMemcpyHostToDevice));
    std::fill(h.begin(), h.end(), 1.0f);
    check(cudaMemcpy(norm, h.data(), HD * 4, cudaMemcpyHostToDevice));
    LayerGraphs graphs;
    uint64_t expected = 0;
    std::string err;
    for (int step = 0; step < STEPS; ++step) {
        const int layer = step % 2, selected = step % 2;
        const unsigned long long plan = (unsigned long long) ((step / 9) % 3);
        for (int i = 0; i < N; ++i) h[i] = 0.025f * std::sin((float) (i + step));
        check(cudaMemcpyAsync(q, h.data(), N * 4, cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(v, h.data(), N * 4, cudaMemcpyHostToDevice, stream));
        int vals[2] = {step + 19, 137 - step};
        unsigned long long pointers[2] = {(unsigned long long) (values + (step % 2)),
                                         (unsigned long long) (values + (1 - step % 2))};
        check(cudaMemcpyAsync(values, vals, sizeof vals, cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(index, &selected, sizeof selected, cudaMemcpyHostToDevice, stream));
        check(cudaMemcpyAsync(table, pointers, sizeof pointers, cudaMemcpyHostToDevice, stream));
        gf::kda_rec(q, k, v, g1, beta, sa, g2, norm, 1e-5f, H, HD, oa, stream);
        planned<<<1, 1, 0, stream>>>(table, index, ca, pa, plan, layer);
        bool replayed = false;
        require(graphs.enqueue(layer, {plan, sb, nullptr}, stream, expected, 1, [&]() {
            gf::kda_rec(q, k, v, g1, beta, sb, g2, norm, 1e-5f, H, HD, ob, stream);
            planned<<<1, 1, 0, stream>>>(table, index, cb, pb, plan, layer);
            ++expected;
            return true;
        }, replayed, err), err);
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(a.data(), sa, S * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), sb, S * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(qa.data(), oa, Q, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(qb.data(), ob, Q, cudaMemcpyDeviceToHost));
        int x = 0, y = 0;
        unsigned count = 0;
        check(cudaMemcpy(&x, pa, sizeof x, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(&y, pb, sizeof y, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(&count, cb, sizeof count, cudaMemcpyDeviceToHost));
        require(a == b && qa == qb, "KDA state/quant bytes differ at step " + std::to_string(step));
        require(x == y, "dynamic table or captured plan differs");
        require(count == expected && expected == (uint64_t) step + 1, "replayed request count differs");
    }
    // (a graph per layer and key is kept: a changed plan captures another graph and invalidates none)
    require(graphs.replays > 0 && graphs.invalidations == 0 && graphs.captures < STEPS, "capture cache not exercised");
    const uint64_t before = expected;
    bool replayed = false;
    err.clear();
    require(!graphs.enqueue(99, {}, stream, expected, 1, [&]() {
        planned<<<1, 1, 0, stream>>>(table, index, cb, pb, 0, 99);
        return true;   // deliberately missing host request accounting
    }, replayed, err), "bad capture request accounting was accepted");
    require(expected == before, "failed capture changed expected requests");
    check(cudaStreamSynchronize(stream));
    unsigned count = 0;
    check(cudaMemcpy(&count, cb, sizeof count, cudaMemcpyDeviceToHost));
    require(count == expected, "abandoned capture executed");

    // --- BoundedGraphCache<Key> & LayerGraphs LRU regression suite ---
    // 1. Direct BoundedGraphCache<int>: LRU order, hit refresh, capacity enforcement, repeated evictions.
    {
        maya::core::BoundedGraphCache<int> cache(3);
        auto make_graph = [&](int val) {
            maya::core::CapturedGraph g;
            std::string e;
            require(g.begin(stream, e), "cache test begin: " + e);
            planned<<<1, 1, 0, stream>>>(table, index, cb, pb, 0, val);
            require(g.end(stream, e), "cache test end: " + e);
            require(g.launch(stream, e), "cache test launch: " + e);
            return g;
        };
        bool ev = false;
        require(cache.insert(1, make_graph(1), stream, err, &ev) && !ev, "insert 1");
        require(cache.insert(2, make_graph(2), stream, err, &ev) && !ev, "insert 2");
        require(cache.insert(3, make_graph(3), stream, err, &ev) && !ev, "insert 3");
        require(cache.size() == 3 && cache.evictions() == 0, "size=3 before eviction");
        // Refresh key 1 so key 2 becomes LRU
        require(cache.find(1) != nullptr, "hit key 1");
        require(cache.insert(4, make_graph(4), stream, err, &ev) && ev, "insert 4 evicts key 2");
        require(cache.size() == 3 && cache.evictions() == 1, "evictions=1");
        require(cache.find(1) != nullptr, "refreshed key 1 must remain cached");
        require(cache.find(2) == nullptr, "LRU key 2 must have been evicted");
        require(cache.find(3) != nullptr && cache.find(4) != nullptr, "keys 3 and 4 remain cached");
        // Repeated evictions (keys 5..12)
        for (int k = 5; k <= 12; ++k) {
            require(cache.insert(k, make_graph(k), stream, err, &ev) && ev, "repeated eviction insert");
        }
        require(cache.size() == 3 && cache.evictions() == 9, "repeated evictions count=9");
        require(cache.find(10) != nullptr && cache.find(11) != nullptr && cache.find(12) != nullptr, "last 3 keys retained");
        // Replace existing key (must not increment evictions or change size)
        const maya::core::CapturedGraph* replaced_ptr = nullptr;
        require(cache.insert(11, make_graph(110), stream, err, &ev, &replaced_ptr) && !ev && replaced_ptr != nullptr,
                "replace existing key");
        require(cache.size() == 3 && cache.evictions() == 9 && cache.find(11) == replaced_ptr,
                "replace preserves size and eviction count");
        // Shrink capacity dynamically: next insert must evict down to new cap
        cache.set_max_entries(2);
        require(cache.insert(13, make_graph(13), stream, err, &ev) && ev, "shrink cap evicts excess");
        require(cache.size() == 2 && cache.evictions() == 11, "shrink cap enforces size=2");
        // Move construction & move assignment
        maya::core::BoundedGraphCache<int> moved(std::move(cache));
        require(moved.size() == 2 && moved.evictions() == 11 && moved.find(13) != nullptr, "move ctor preserves entries");
        maya::core::BoundedGraphCache<int> moved2;
        moved2 = std::move(moved);
        require(moved2.size() == 2 && moved2.find(13) != nullptr, "move assign preserves entries");
        // Stream-safe clear(stream, err)
        require(moved2.clear(stream, err) && moved2.empty(), "stream-safe clear");
    }

    // 2. Multiple independent layers & capacity enforcement above cap in LayerGraphs.
    {
        check(cudaStreamSynchronize(stream));
        graphs.clear();
        graphs.set_max_per_layer(4, 4);
        const uint64_t ev0 = graphs.evictions;
        for (int layer : {10, 20}) {
            for (int k = 0; k < 10; ++k) {
                maya::core::glmfast::LayerGraphs::Key lk{};
                lk.miss_from = k;
                bool rep = false;
                require(graphs.enqueue(layer, lk, stream, expected, 1, [&]() {
                    planned<<<1, 1, 0, stream>>>(table, index, cb, pb, 0, layer * 100 + k);
                    ++expected;
                    return true;
                }, rep, err) && !rep, "multi-layer capture failed: " + err);
            }
        }
        require(graphs.layer_size(10) == 4 && graphs.layer_size(20) == 4 && graphs.size() == 8,
                "per-layer cap must bound each layer independently");
        require(graphs.evictions - ev0 == 12, "expected 6 evictions per layer (12 total)");
        // Recent 4 keys per layer must replay without re-capture
        for (int layer : {10, 20}) {
            for (int k = 6; k < 10; ++k) {
                maya::core::glmfast::LayerGraphs::Key lk{};
                lk.miss_from = k;
                bool rep = false;
                require(graphs.enqueue(layer, lk, stream, expected, 1, [&]() {
                    return false;   // must replay
                }, rep, err) && rep, "recent key must replay");
            }
        }
    }

    // 3. Unbounded compatibility mode (cap == 0): 30 distinct keys retained with 0 evictions.
    {
        check(cudaStreamSynchronize(stream));
        graphs.clear();
        graphs.set_max_per_layer(0, 0);
        const uint64_t ev0 = graphs.evictions;
        for (int k = 0; k < 30; ++k) {
            maya::core::glmfast::LayerGraphs::Key lk{};
            lk.promote_min = k;
            bool rep = false;
            require(graphs.enqueue(30, lk, stream, expected, 1, [&]() {
                planned<<<1, 1, 0, stream>>>(table, index, cb, pb, 0, k);
                ++expected;
                return true;
            }, rep, err), "unbounded capture failed: " + err);
        }
        require(graphs.layer_size(30) == 30 && graphs.evictions == ev0, "unbounded mode must not evict");
    }

    // 4. Pipelined verify window with >8 simultaneously active keys:
    //    pipe_t in [-1..7] (9 values) x 2 alternating residual buffers = 18 active keys/layer.
    //    With cap=24 (PR1 default): 0 evictions, 100% replay on second pass.
    //    With cap=8: triggers evictions/recaptures (proving why 24 > 8 is required for speculative decode).
    {
        const float* bufA = (const float*) pa;
        const float* bufB = (const float*) pb;
        auto run_window_pass = [&](maya::core::glmfast::LayerGraphs& lg, int layer, uint64_t& replays_out) {
            for (int pipe_t = -1; pipe_t < 8; ++pipe_t) {
                for (int parity = 0; parity < 2; ++parity) {
                    maya::core::glmfast::LayerGraphs::Key lk{};
                    lk.pipe_t = pipe_t;
                    lk.residual = parity == 0 ? bufA : bufB;
                    lk.other = parity == 0 ? bufB : bufA;
                    bool rep = false;
                    require(lg.enqueue(layer, lk, stream, expected, 1, [&]() {
                        planned<<<1, 1, 0, stream>>>(table, index, cb, pb, 0, pipe_t + 2 + parity * 16);
                        ++expected;
                        return true;
                    }, rep, err), "pipelined window enqueue failed: " + err);
                    if (rep) ++replays_out;
                }
            }
        };
        check(cudaStreamSynchronize(stream));
        graphs.clear();
        graphs.set_max_per_layer(maya::core::glmfast::LayerGraphs::kDefaultMaxSingle, maya::core::glmfast::LayerGraphs::kDefaultMaxSingle);
        const uint64_t ev0 = graphs.evictions;
        uint64_t rep1 = 0, rep2 = 0;
        run_window_pass(graphs, 40, rep1);
        run_window_pass(graphs, 40, rep2);
        require(graphs.layer_size(40) == 18 && graphs.evictions == ev0 && rep2 == 18,
                "cap=24 must hold all 18 pipelined-window keys with 0 evictions and 18/18 replays");

        check(cudaStreamSynchronize(stream));
        graphs.clear();
        graphs.set_max_per_layer(8, 8);
        const uint64_t ev8 = graphs.evictions;
        uint64_t rep8 = 0;
        run_window_pass(graphs, 41, rep8);
        require(graphs.layer_size(41) == 8 && graphs.evictions - ev8 == 10,
                "cap=8 must evict 10 of 18 pipelined-window keys");
        check(cudaStreamSynchronize(stream));
    }

    std::printf("glm_layer_graph_test: PASS (%d repeated steps, %llu captures, %llu replays, %llu invalidations, %llu evictions; dynamic tables/plans, request accounting, abandoned capture, BoundedGraphCache LRU, multi-layer, unbounded, 18-key pipelined window)\n",
                STEPS, (unsigned long long) graphs.captures, (unsigned long long) graphs.replays,
                (unsigned long long) graphs.invalidations, (unsigned long long) graphs.evictions);
    graphs.clear();
    for (void* p : {q, k, v, g1, g2, beta, norm, sa, sb}) check(cudaFree(p));
    for (void* p : {oa, ob}) check(cudaFree(p));
    for (void* p : {values, index, pa, pb}) check(cudaFree(p));
    check(cudaFree(ca)); check(cudaFree(cb)); check(cudaFree(table));
    check(cudaStreamDestroy(stream));
    return 0;
}
