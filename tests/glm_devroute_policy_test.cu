// tests/glm_devroute_policy_test.cu - RC3 regression for ece9c1f7 + e115f96d (the multi-sequence decode hang).
//
// Root cause: the zero-fence device route path (MAYA_GLM_DEV_ROUTE) has no ring entry - moe_route writes a
// DevRouteRec into VRAM and returns early; the token path's fast_boundary books that route after a D2H. A batched
// step of several conversations (MAYA_GLM_SEQS >= 2) routes one token per row through the token path's kernels but
// books each route with ++expected and a ring entry. Both share the ONE device seq counter *a.d.seq, which the
// kernel increments before either branch - so a device route consumes a seq without posting it, and the next
// batched route posts at seq+1. fast_service matches ring entries by seq; at the skipped seq it never matches, so
// F->processed stops below F->expected and the next fast_boundary spins forever ("decode: after token 2").
//
// This test has three parts:
//   A. policy (compile-time): glmfast::dev_route_allowed(n) must exist (RC3) and admit exactly n == 1.
//      On the RC2 tree the helper does not exist -> the test fails there (that is the regression).
//   B. a CPU simulation of fast_service's ring match over the rc2 (device route armed at 2 sequences) and rc3
//      (ring only) seq sequences: rc2 must hang, rc3 must complete.
//   C. on a GPU: the kernel contract itself - an armed device route advances the shared seq without posting a
//      ring entry, the ring path posts it. This is what makes the mixing unsafe; it is why the policy gates it.
//
// Runs on any CUDA GPU (no model). Built with the engine's kernels. With -DMAYA_DEVROUTE_NO_KERNELS only parts A
// and B build (the portability / RC2-fails check against an older tree's headers and no engine link).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>
#include "../src/core/glm_memory.hpp"
#ifndef MAYA_DEVROUTE_NO_KERNELS
#include "maya/kernels/glm_fast.hpp"
namespace gf = maya::kernels::glmf;
#endif

static int g_fail = 0;
static void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "glm_devroute_policy_test: FAIL: %s\n", msg);
        g_fail = 1;
    }
}

// ---- A. policy presence + values ---------------------------------------------------------------
// standard detection idiom (a missing name yields false_type, not a hard compile error)
template <class T, class = void>
struct HasDevRouteAllowed : std::false_type {};
template <class T>
struct HasDevRouteAllowed<T, std::void_t<decltype(maya::core::glmfast::dev_route_allowed(std::declval<T>()))>>
    : std::true_type {};

static void test_policy() {
    constexpr bool present = HasDevRouteAllowed<int>::value;
    require(present, "RC2 regression: glmfast::dev_route_allowed is missing - the zero-fence device route path is "
                     "not gated to a single sequence (ece9c1f7 + e115f96d)");
    if (!present) {
        std::printf("  [FAIL] A. policy: dev_route_allowed absent (RC2) - the multi-sequence hang is not fixed\n");
        return;
    }
    require(maya::core::glmfast::dev_route_allowed(1), "RC3: device route must be allowed with one sequence");
    require(!maya::core::glmfast::dev_route_allowed(2), "RC3: device route must be OFF with 2 sequences");
    require(!maya::core::glmfast::dev_route_allowed(3), "RC3: device route must be OFF with 3 sequences");
    require(!maya::core::glmfast::dev_route_allowed(4), "RC3: device route must be OFF with 4 sequences");
    require(!maya::core::glmfast::dev_route_allowed(8), "RC3: device route must be OFF with 8 sequences");
    std::printf("  [PASS] A. policy: dev_route_allowed(1)=1, (2/3/4/8)=0\n");
}

// ---- B. fast_service ring-match simulation -----------------------------------------------------
// One route = {seq posted into the ring, expected counted, booked by the boundary device record}. Mirrors the
// scheduler: every batched row increments expected and (in the ring path) posts ring[seq].seq = seq; a device
// route leaves the ring slot untouched. The service thread walks next = 1, 2, ... and only advances on a match
// (or a lap). Returns the processed count after `expected` is drained or the walk stops making progress.
struct SimRing {
    std::vector<unsigned int> slot_seq;   // ring[seq & mask].seq
    unsigned int expected = 0;
    unsigned int processed = 0;
    unsigned int next = 1;
    unsigned int ring_n = 16;

    void post_ring(unsigned int seq) { slot_seq[seq & (ring_n - 1)] = seq; ++expected; }
    void post_dev(unsigned int seq) { (void) seq; /* no ring slot; the boundary books it separately */ }

    // true: the service drained every expected route; false: it stopped (the hang)
    bool drain(int max_steps = 64) {
        for (int step = 0; step < max_steps && processed < expected; ++step) {
            const unsigned int sq = slot_seq[next & (ring_n - 1)];
            if (sq == next) { ++processed; ++next; continue; }
            if ((int) (sq - next) > 0 && ((sq ^ next) & (ring_n - 1)) == 0) {   // the device lapped the ring
                processed += sq - next;
                next = sq;
                continue;
            }
            return false;   // no match, no lap: fast_boundary would spin on processed < expected
        }
        return processed >= expected;
    }
};

static void test_service_simulation() {
    // rc2: device route armed with 2 sequences. Route A (a batched row) takes the device path (seq 1, no ring),
    // route B posts ring[2]. The service thread waits at seq 1: the slot holds 0, no lap -> stuck.
    {
        SimRing r;
        r.slot_seq.assign(r.ring_n, 0u);
        r.post_dev(1);    // device route: seq counter -> 1, ring[1] stays 0
        r.post_ring(2);   // ring route: ring[2].seq = 2, expected -> 2
        require(!r.drain(), "B: the rc2 device+ring mix at seq 1 must NOT drain (the hang)");
        require(r.processed == 0, "B: the rc2 mix must leave processed at 0");
        require(r.next == 1, "B: the rc2 mix must leave the service stuck at seq 1");
        std::printf("  [PASS] B. sim: rc2 (device route armed at 2 seqs) hangs at seq 1 (processed 0 < expected 2)\n");
    }
    // rc3: device route off with 2 sequences - both routes post the ring. The service drains 1 and 2.
    {
        SimRing r;
        r.slot_seq.assign(r.ring_n, 0u);
        r.post_ring(1);
        r.post_ring(2);
        require(r.drain(), "B: the rc3 ring-only path at 2 sequences must drain");
        require(r.processed == 2, "B: the rc3 ring-only path must process both routes");
        std::printf("  [PASS] B. sim: rc3 (ring only at 2 seqs) drains 2 routes\n");
    }
    // rc3: 4 sequences, ring only - 4 consecutive routes drain.
    {
        SimRing r;
        r.slot_seq.assign(r.ring_n, 0u);
        for (unsigned int s = 1; s <= 4; ++s) r.post_ring(s);
        require(r.drain(), "B: the rc3 ring-only path at 4 sequences must drain");
        require(r.processed == 4, "B: the rc3 ring-only path at 4 sequences must process all 4");
        std::printf("  [PASS] B. sim: rc3 (ring only at 4 seqs) drains 4 routes\n");
    }
    // interleaved sessions: routes of seq 0/1 alternate (A,B,A,B) over 2 steps - ring only, all drain.
    {
        SimRing r;
        r.slot_seq.assign(r.ring_n, 0u);
        for (unsigned int s = 1; s <= 6; ++s) r.post_ring(s);
        require(r.drain(), "B: interleaved ring routes (alternating sessions) must drain");
        std::printf("  [PASS] B. sim: interleaved sessions drain 6 routes\n");
    }
    // repeat with prompt-cache style re-post of the same session later in the stream.
    {
        SimRing r;
        r.slot_seq.assign(r.ring_n, 0u);
        for (unsigned int s = 1; s <= 3; ++s) r.post_ring(s);
        // a later turn of session 0 posts 4,5 (fresh seqs): all drain in order.
        for (unsigned int s = 4; s <= 5; ++s) r.post_ring(s);
        require(r.drain(), "B: repeated requests (later turns) must drain");
        require(r.processed == 5, "B: repeated requests must process all 5 routes");
        std::printf("  [PASS] B. sim: repeated requests / later turns drain 5 routes\n");
    }
}

// ---- C. kernel contract on GPU -----------------------------------------------------------------
#ifndef MAYA_DEVROUTE_NO_KERNELS
static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glm_devroute_policy_test: CUDA (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <class T>
static T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset");
    return p;
}

static void test_kernel_contract(cudaStream_t s) {
    constexpr int E = 32, K = 4;
    float* logits_d = dalloc<float>(E);
    float* x_d = dalloc<float>(64);
    unsigned long long* tab_d = dalloc<unsigned long long>(2 * E + gf::kSpares);
    unsigned long long* plan_ptr_d = dalloc<unsigned long long>(8);
    float* plan_w_d = dalloc<float>(8);
    int* plan_id_d = dalloc<int>(8);
    unsigned long long* fetch_src_d = dalloc<unsigned long long>(8);
    unsigned long long* scratch_d = dalloc<unsigned long long>(32);
    unsigned int* cnt_d = dalloc<unsigned int>(E);
    unsigned int* seq_d = dalloc<unsigned int>(1);
    unsigned int* wait_seq_d = dalloc<unsigned int>(1);
    unsigned int* cpu_seq_d = dalloc<unsigned int>(1);
    int* cpu_flag_d = dalloc<int>(1);
    int* pf_n_d = dalloc<int>(1);
    gf::DevRouteRec* dev_rec_d = dalloc<gf::DevRouteRec>(1);
    gf::SoftVictim* soft_vic_d = dalloc<gf::SoftVictim>(gf::kSoftVictims);
    int* err_d = dalloc<int>(1);
    int* err_h = nullptr;
    ck(cudaHostAlloc(&err_h, sizeof(int), cudaHostAllocMapped), "cudaHostAlloc");

    // every top-4 logit wins the 8 spares' direct VRAM pointers: mask 0, cpu 0, no prefetch -> the device route
    // path's early-return condition holds.
    std::vector<float> logits(E, -1000.0f);
    for (int i = 0; i < K; ++i) logits[(size_t) i] = 100.0f - (float) i;
    ck(cudaMemcpy(logits_d, logits.data(), sizeof(float) * E, cudaMemcpyHostToDevice), "copy logits");
    std::vector<unsigned long long> tab(2 * E + gf::kSpares);
    for (int i = 0; i < E; ++i) tab[(size_t) i] = 0x100000ull + (unsigned long long) i * 0x1000ull;
    for (size_t i = 0; i < gf::kSpares; ++i) tab[2 * (size_t) E + i] = 0x900000ull + i * 0x1000ull;
    ck(cudaMemcpy(tab_d, tab.data(), sizeof(unsigned long long) * tab.size(), cudaMemcpyHostToDevice), "copy tab");

    gf::MoeDev md{};
    md.tab = tab_d;
    md.n_keys = E;
    md.plan_ptr = plan_ptr_d;
    md.plan_w = plan_w_d;
    md.plan_id = plan_id_d;
    md.fetch_src = fetch_src_d;
    md.scratch = scratch_d;
    md.n_scratch = 8;
    md.dcnt = cnt_d;
    md.seq = seq_d;
    md.wait_seq = wait_seq_d;
    md.cpu_seq = cpu_seq_d;
    md.cpu_flag = cpu_flag_d;
    md.pf_n = pf_n_d;
    md.soft_vic = soft_vic_d;
    md.soft_uncond = true;
    md.ram_mirror = true;
    md.route_error = err_h;
    md.route_err_d = err_d;
    // a host-mapped ring the kernel can post into (seq field read back over the same mapping)
    gf::MoeRequest* ring = nullptr;
    ck(cudaHostAlloc((void**) &ring, (size_t) gf::kRingSize * sizeof(gf::MoeRequest), cudaHostAllocMapped),
       "ring alloc");
    std::memset(ring, 0, (size_t) gf::kRingSize * sizeof(gf::MoeRequest));
    gf::MoeRequest* ring_mapped = nullptr;
    ck(cudaHostGetDevicePointer((void**) &ring_mapped, ring, 0), "ring map");
    md.ring = ring_mapped;
    md.ring_n = (unsigned int) gf::kRingSize;
    md.ring_stride = (unsigned int) sizeof(gf::MoeRequest);

    // C1: armed device route -> seq advances to 1, NO ring entry at 1, the record carries seq 1.
    md.dev_routes = dev_rec_d;
    gf::moe_route(logits_d, nullptr, E, K, 1.0f, true, 0, x_d, 64, md, nullptr, nullptr, 0.0f, 0, nullptr, s);
    ck(cudaStreamSynchronize(s), "sync dev route");
    unsigned int seq1 = 0;
    ck(cudaMemcpy(&seq1, seq_d, sizeof(unsigned int), cudaMemcpyDeviceToHost), "read seq1");
    gf::DevRouteRec rec{};
    ck(cudaMemcpy(&rec, dev_rec_d, sizeof(gf::DevRouteRec), cudaMemcpyDeviceToHost), "read rec");
    require(seq1 == 1u, "C: the device route must advance the shared seq to 1");
    require(rec.seq == 1u, "C: the device record must carry seq 1");
    require(ring_mapped[1 & (gf::kRingSize - 1)].seq == 0u,
            "C: the device route must NOT post a ring entry (slot 1 stays 0)");

    // C2 (the mix): ring path at the next seq -> seq advances to 2 AND ring[2].seq == 2. The service thread, parked
    // at seq 1 (no entry there), cannot match -> this is the hang the policy prevents by disarming the device route.
    md.dev_routes = nullptr;
    gf::moe_route(logits_d, nullptr, E, K, 1.0f, true, 0, x_d, 64, md, nullptr, nullptr, 0.0f, 0, nullptr, s);
    ck(cudaStreamSynchronize(s), "sync ring route");
    unsigned int seq2 = 0;
    ck(cudaMemcpy(&seq2, seq_d, sizeof(unsigned int), cudaMemcpyDeviceToHost), "read seq2");
    require(seq2 == 2u, "C: the second route must advance the shared seq to 2");
    require(ring_mapped[2 & (gf::kRingSize - 1)].seq == 2u, "C: the ring route must post ring[2].seq == 2");
    require(ring_mapped[1 & (gf::kRingSize - 1)].seq == 0u, "C: seq 1 stays unposted (the desync this test pins)");
    require(*err_h == 0, "C: no route error");
    std::printf("  [PASS] C. kernel: device route seq=1 unposted, ring route seq=2 posted (the unsafe mix)\n");

    cudaFreeHost(err_h);
    cudaFree(err_d);
    cudaFreeHost(ring);
    cudaFree(dev_rec_d);
    cudaFree(soft_vic_d);
    cudaFree(pf_n_d);
    cudaFree(cpu_flag_d);
    cudaFree(cpu_seq_d);
    cudaFree(wait_seq_d);
    cudaFree(seq_d);
    cudaFree(cnt_d);
    cudaFree(scratch_d);
    cudaFree(fetch_src_d);
    cudaFree(plan_id_d);
    cudaFree(plan_w_d);
    cudaFree(plan_ptr_d);
    cudaFree(tab_d);
    cudaFree(x_d);
    cudaFree(logits_d);
}

#endif  // MAYA_DEVROUTE_NO_KERNELS

int main() {
    std::printf("glm_devroute_policy_test: RC3 regression (ece9c1f7 + e115f96d)...\n");
    test_policy();
    test_service_simulation();
#ifndef MAYA_DEVROUTE_NO_KERNELS
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "cudaStreamCreate");
    test_kernel_contract(s);
    ck(cudaStreamDestroy(s), "cudaStreamDestroy");
#endif
    if (g_fail) {
        std::printf("glm_devroute_policy_test: FAILED\n");
        return 1;
    }
    std::printf("glm_devroute_policy_test: ALL PASSED\n");
    return 0;
}
