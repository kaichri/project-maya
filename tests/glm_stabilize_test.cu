// Targeted CUDA + CPU regression tests for Phase 3 stabilization bugfixes:
//   BUG-1: topk_warp score preservation & real APF margin / gu_margin filtering (non-NaN)
//   BUG-3: moe_attn_pf_hc_plan occupancy-safe launch & dynamic SM count in moe_attn_pf_d2d
//   BUG-5A: LayerGraphs bounded LRU eviction & safe graph destruction
//   BUG-6: exl3::moe_phase_supported capability gating (Mixed-K / mismatched K2 / homogeneous)
//   BUG-8: moe_attn_pf_wait_dsa error-flag handling
//   BUG-9: moe_route n_scratch=1 overflow with empty soft_vic (zero aliasing via direct RAM fallback)

#include "../src/core/glm_layer_graphs.hpp"
#include "maya/kernels/exl3.hpp"
#include "maya/kernels/glm_fast.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace gf = maya::kernels::glmf;
namespace x3 = maya::kernels::exl3;
using maya::core::glmfast::LayerGraphs;

static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glm_stabilize_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

static void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "glm_stabilize_test: FAIL: %s\n", msg);
        std::exit(1);
    }
}

template <class T>
static T* dalloc(size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    check(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset");
    return p;
}

__global__ void noop_kernel(int* out, int val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = val;
}

// ---------------------------------------------------------------------------
// Test 1 (BUG-1 + BUG-3): APF real margin filtering (non-NaN) & hc_plan launch
// ---------------------------------------------------------------------------
static void test_bug1_apf_margin(cudaStream_t s) {
    constexpr int E = 288;
    constexpr int K = 8;
    constexpr int EMBD = 64; // multiple of 8 & 4, F32 router
    float* router_w = dalloc<float>((size_t) E * EMBD);
    float* x_d = dalloc<float>(EMBD);
    float* logits_d = dalloc<float>(E);
    unsigned long long* tab_d = dalloc<unsigned long long>(2 * E + gf::kSpares);
    gf::AttnPfState* apf_d = dalloc<gf::AttnPfState>(1);

    // Construct x = [1, 0, 0, ...] and router_w[e][0] = logit[e] so dot(router_w[e], x) == logit[e].
    // sigmoid(3.0) ~= 0.9526, sigmoid(0.4) ~= 0.5987, sigmoid(0.25) ~= 0.5622, sigmoid(0.0) = 0.5000.
    // Top-8 are e = 0..7; cutoff rank 8 (9th expert) is e = 8 with logit 0.0 -> sigmoid 0.5000.
    // Expert 0: margin ~= 0.4526 (high confidence miss)
    // Expert 1: margin ~= 0.0987 (medium confidence miss)
    // Experts 2..7: logit 2.0 (resident in VRAM)
    // Expert 8: logit 0.0 (cutoff)
    // Experts 9..287: logit -5.0
    std::vector<float> hx(EMBD, 0.0f);
    hx[0] = 1.0f;
    std::vector<float> hw((size_t) E * EMBD, 0.0f);
    hw[0 * EMBD] = 3.0f;
    hw[1 * EMBD] = 0.4f;
    for (int e = 2; e < 8; ++e) hw[(size_t) e * EMBD] = 2.0f;
    hw[8 * EMBD] = 0.0f;
    for (int e = 9; e < E; ++e) hw[(size_t) e * EMBD] = -5.0f;

    check(cudaMemcpy(x_d, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x");
    check(cudaMemcpy(router_w, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice), "copy w");

    // Residency: e=0,1 are misses (tab=0, rtab!=0); e=2..7 are resident (tab!=0).
    std::vector<unsigned long long> htab(2 * E, 0ull);
    for (int e = 2; e < 8; ++e) htab[e] = 0x10000ull + (unsigned long long) e * 256ull;
    htab[E + 0] = 0xA0000ull;
    htab[E + 1] = 0xB0000ull;
    check(cudaMemcpy(tab_d, htab.data(), htab.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "copy tab");

    gf::AttnPfFusedArgs a{};
    a.router_w = router_w;
    a.router_type = 0; // kTypeF32
    a.x = x_d;
    a.hc_mode = 0;
    a.n_embd = EMBD;
    a.n_expert = E;
    a.k = K;
    a.layer = 0;
    a.logits_out = logits_d;
    a.d.tab = tab_d;
    a.d.n_keys = E;
    a.d.apf = apf_d;
    a.stage_base = 0x200000ull;
    a.stage_stride = 4096;
    a.blob_bytes = 4096;
    a.down_off = 2048;
    a.max_pf = 2;
    a.pf_rank = 8;
    a.pf_rank2 = 8;

    gf::AttnPfState host_apf{};

    // Case A: min_margin = 0.0 -> both e=0 and e=1 prefetched (apf.n == 2)
    a.min_margin = 0.0f;
    a.min_margin2 = 0.0f;
    a.gu_margin = 0.0f;
    gf::moe_attn_pf_hc_plan(a, 36, s);
    check(cudaStreamSynchronize(s), "sync case A");
    check(cudaMemcpy(&host_apf, apf_d, sizeof(host_apf), cudaMemcpyDeviceToHost), "copy apf A");
    require(host_apf.n == 2, "BUG-1 Case A: expected 2 prefetches with min_margin=0");
    require(host_apf.ids[0] == 0 && host_apf.ids[1] == 1, "BUG-1 Case A: expected ids {0, 1}");
    require(host_apf.gu_only == 0, "BUG-1 Case A: expected gu_only=0");

    // Case B: min_margin = 0.20, min_margin2 = 0.20 -> ONLY e=0 passes (0.4526 >= 0.20), e=1 filtered (0.0987 < 0.20)!
    // With the old NaN bug, (NaN < 0.20) was false so e=1 leaked through!
    a.min_margin = 0.20f;
    a.min_margin2 = 0.20f;
    gf::moe_attn_pf_hc_plan(a, 36, s);
    check(cudaStreamSynchronize(s), "sync case B");
    check(cudaMemcpy(&host_apf, apf_d, sizeof(host_apf), cudaMemcpyDeviceToHost), "copy apf B");
    require(host_apf.n == 1 && host_apf.ids[0] == 0, "BUG-1 Case B: min_margin=0.20 must filter e=1 (margin ~0.099)");

    // Case C: Make e=0 resident so e=1 (margin ~0.099) is the sole miss; set gu_margin = 0.15 -> gu_only MUST be 1!
    // With the old NaN bug, (NaN < 0.15) was false so gu_only was always 0!
    htab[0] = 0x10000ull;
    check(cudaMemcpy(tab_d, htab.data(), htab.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "copy tab C");
    a.min_margin = 0.0f;
    a.min_margin2 = 0.0f;
    a.gu_margin = 0.15f;
    gf::moe_attn_pf_hc_plan_nobar(a, s);
    check(cudaStreamSynchronize(s), "sync case C");
    check(cudaMemcpy(&host_apf, apf_d, sizeof(host_apf), cudaMemcpyDeviceToHost), "copy apf C");
    require(host_apf.n == 1 && host_apf.ids[0] == 1, "BUG-1 Case C: expected sole miss e=1");
    require(host_apf.gu_only == 1, "BUG-1 Case C: gu_margin=0.15 must downgrade e=1 (margin ~0.099) to gu_only=1");

    // Case D: Verify dynamic SM count in moe_attn_pf_d2d runs cleanly with 0 entries
    gf::moe_attn_pf_d2d(apf_d, K, 4096, s);
    check(cudaStreamSynchronize(s), "sync d2d");

    cudaFree(router_w);
    cudaFree(x_d);
    cudaFree(logits_d);
    cudaFree(tab_d);
    cudaFree(apf_d);
    std::printf("  [PASS] BUG-1 & BUG-3: APF real margin / gu_margin filtering & occupancy-safe hc_plan + d2d\n");
}

// ---------------------------------------------------------------------------
// Test 2 (BUG-5A): LayerGraphs bounded LRU eviction
// ---------------------------------------------------------------------------
static void test_bug5_layer_graphs_lru(cudaStream_t s) {
    int* out_d = dalloc<int>(1);
    LayerGraphs graphs;
    graphs.set_max_per_layer(3, 4);
    uint64_t expected = 0;
    std::string err;

    for (int bucket = 0; bucket < 10; ++bucket) {
        LayerGraphs::Key key{};
        key.dsa_bucket = bucket * 128;
        bool replayed = false;
        const bool ok = graphs.enqueue(203, key, s, expected, 1, [&]() {
            noop_kernel<<<1, 1, 0, s>>>(out_d, bucket);
            ++expected;
            return true;
        }, replayed, err);
        require(ok && !replayed, "BUG-5A: initial bucket capture must succeed");
        require(graphs.size() <= 3, "BUG-5A: segment graph cache must never exceed LRU cap 3");
    }
    require(graphs.size() == 3, "BUG-5A: expected exactly 3 resident segment graphs");
    require(graphs.evictions == 7, "BUG-5A: expected exactly 7 LRU evictions");

    // Replaying the newest bucket (bucket 9 -> dsa_bucket 1152) must hit cache
    {
        LayerGraphs::Key key{};
        key.dsa_bucket = 9 * 128;
        bool replayed = false;
        const bool ok = graphs.enqueue(203, key, s, expected, 1, [&]() {
            noop_kernel<<<1, 1, 0, s>>>(out_d, 9);
            ++expected;
            return true;
        }, replayed, err);
        require(ok && replayed, "BUG-5A: newest bucket must remain cached and replay");
    }
    check(cudaStreamSynchronize(s), "sync lru");
    int host_out = -1;
    check(cudaMemcpy(&host_out, out_d, sizeof(int), cudaMemcpyDeviceToHost), "copy out");
    require(host_out == 9, "BUG-5A: replayed graph output mismatch");
    cudaFree(out_d);
    std::printf("  [PASS] BUG-5A: LayerGraphs bounded LRU eviction (size=%zu, evictions=%llu)\n",
                graphs.size(), (unsigned long long) graphs.evictions);
}

// ---------------------------------------------------------------------------
// Test 3 (BUG-6): exl3::moe_phase_supported capability gating
// ---------------------------------------------------------------------------
static void test_bug6_exl3_phase_supported() {
    x3::ExpertLayout hom{};
    hom.k2[0] = 6; hom.k2[1] = 6; hom.k2[2] = 6; hom.cb = 2;
    x3::MixedLayouts empty_mix{};
    x3::MixedLayouts non_empty_mix{};
    non_empty_mix.n = 2;
    require(!x3::moe_phase_supported(hom, non_empty_mix), "BUG-6: mixed-K must not report phase support");

    x3::ExpertLayout unequal{};
    unequal.k2[0] = 6; unequal.k2[1] = 8; unequal.k2[2] = 6; unequal.cb = 2;
    require(!x3::moe_phase_supported(unequal, empty_mix), "BUG-6: unequal gate/up K2 must not report phase support");

#if !defined(MAYA_USE_HIP)
    require(x3::moe_phase_supported(hom, empty_mix), "BUG-6: homogeneous SM80+ EXL3 must support 2-phase fork_ovl");
#else
    require(!x3::moe_phase_supported(hom, empty_mix), "BUG-6: HIP EXL3 must not report 2-phase support");
#endif
    std::printf("  [PASS] BUG-6: exl3::moe_phase_supported capability checks\n");
}

// ---------------------------------------------------------------------------
// Test 4 (BUG-8): moe_attn_pf_wait_dsa clean pass
// ---------------------------------------------------------------------------
static void test_bug8_wait_dsa(cudaStream_t s) {
    gf::AttnPfState* apf_d = dalloc<gf::AttnPfState>(1);
    int* err_d = dalloc<int>(1);
    int* err_h = nullptr;
    check(cudaHostAlloc(&err_h, sizeof(int), cudaHostAllocMapped), "cudaHostAlloc");
    *err_h = 0;

    gf::AttnPfState init{};
    init.dsa_req_seq = 5;
    init.dsa_done_seq = 5;
    check(cudaMemcpy(apf_d, &init, sizeof(init), cudaMemcpyHostToDevice), "copy apf wait");
    gf::moe_attn_pf_wait_dsa(apf_d, s, err_h, err_d);
    check(cudaStreamSynchronize(s), "sync wait_dsa");
    int ed = -1;
    check(cudaMemcpy(&ed, err_d, sizeof(int), cudaMemcpyDeviceToHost), "copy err_d");
    require(*err_h == 0 && ed == 0, "BUG-8: matched dsa_done_seq must not set route_error");

    cudaFreeHost(err_h);
    cudaFree(err_d);
    cudaFree(apf_d);
    std::printf("  [PASS] BUG-8: moe_attn_pf_wait_dsa clean completion & error pointers\n");
}

// ---------------------------------------------------------------------------
// Test 5 (BUG-9): moe_route n_scratch=1 overflow with empty soft_vic -> ZERO aliasing
// ---------------------------------------------------------------------------
static void test_bug9_nscratch1_zero_aliasing(cudaStream_t s) {
    constexpr int E = 32;
    constexpr int K = 4;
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
    gf::SoftVictim* sv_d = dalloc<gf::SoftVictim>(gf::kSoftVictims);
    gf::DevRouteRec* dev_rec_d = dalloc<gf::DevRouteRec>(1);
    int* err_d = dalloc<int>(1);
    int* err_h = nullptr;
    check(cudaHostAlloc(&err_h, sizeof(int), cudaHostAllocMapped), "cudaHostAlloc");
    *err_h = 0;

    // Top-4 experts are 0, 1, 2, 3. Expert 0 is VRAM resident; experts 1, 2, 3 are VRAM misses in ram_mirror!
    std::vector<float> hl(E, -5.0f);
    hl[0] = 4.0f; hl[1] = 3.0f; hl[2] = 2.0f; hl[3] = 1.0f;
    check(cudaMemcpy(logits_d, hl.data(), E * sizeof(float), cudaMemcpyHostToDevice), "copy logits");

    std::vector<unsigned long long> htab(2 * E, 0ull);
    htab[0] = 0x100000ull; // resident
    htab[E + 1] = 0x201000ull; // RAM mirror copy for e=1
    htab[E + 2] = 0x202000ull; // RAM mirror copy for e=2
    htab[E + 3] = 0x203000ull; // RAM mirror copy for e=3
    check(cudaMemcpy(tab_d, htab.data(), 2 * E * sizeof(unsigned long long), cudaMemcpyHostToDevice), "copy tab");

    // All 32 scratch pointers alias to 0x900000 (just like n_scratch=1 in glm_fast_path.cu!)
    std::vector<unsigned long long> hscr(32, 0x900000ull);
    check(cudaMemcpy(scratch_d, hscr.data(), 32 * sizeof(unsigned long long), cudaMemcpyHostToDevice), "copy scratch");

    gf::MoeDev md{};
    md.tab = tab_d;
    md.n_keys = E;
    md.plan_ptr = plan_ptr_d;
    md.plan_w = plan_w_d;
    md.plan_id = plan_id_d;
    md.fetch_src = fetch_src_d;
    md.scratch = scratch_d;
    md.n_scratch = 1;
    md.dcnt = cnt_d;
    md.seq = seq_d;
    md.wait_seq = wait_seq_d;
    md.cpu_seq = cpu_seq_d;
    md.cpu_flag = cpu_flag_d;
    md.pf_n = pf_n_d;
    md.soft_vic = sv_d; // all ptr == 0 (simulates empty soft_vic during bg_hold or P.n < k!)
    md.soft_uncond = true;
    md.ram_mirror = true;
    md.dev_routes = dev_rec_d;
    md.route_error = err_h;
    md.route_err_d = err_d;

    gf::moe_route(logits_d, nullptr, E, K, 1.0f, true, 0, x_d, 64, md, nullptr, nullptr, 0.0f, 0, nullptr, s);
    check(cudaStreamSynchronize(s), "sync moe_route");

    unsigned long long hp[K] = {}, hf[K] = {};
    int ed = -1;
    check(cudaMemcpy(hp, plan_ptr_d, sizeof(hp), cudaMemcpyDeviceToHost), "copy plan_ptr");
    check(cudaMemcpy(hf, fetch_src_d, sizeof(hf), cudaMemcpyDeviceToHost), "copy fetch_src");
    check(cudaMemcpy(&ed, err_d, sizeof(int), cudaMemcpyDeviceToHost), "copy err_d");

    require(*err_h == 0 && ed == 0, "BUG-9: overflow with ram_mirror must succeed cleanly");
    require(hp[0] == 0x100000ull && hf[0] == 0ull, "BUG-9: resident e=0 must keep VRAM ptr");
    require(hp[1] == 0x900000ull && hf[1] == 0x201000ull, "BUG-9: first overflow miss e=1 must use scratch[0]");
    require(hp[2] == 0x202000ull && hf[2] == 0ull, "BUG-9: second overflow miss e=2 must NOT alias scratch[0] (must use direct RAM)");
    require(hp[3] == 0x203000ull && hf[3] == 0ull, "BUG-9: third overflow miss e=3 must NOT alias scratch[0] (must use direct RAM)");

    cudaFreeHost(err_h);
    cudaFree(err_d);
    cudaFree(dev_rec_d);
    cudaFree(sv_d);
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
    std::printf("  [PASS] BUG-9: n_scratch=1 empty soft_vic overflow -> zero aliasing (direct RAM fallback)\n");
}

int main() {
    std::printf("glm_stabilize_test: starting Phase 3 regression checks...\n");
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s), "cudaStreamCreate");
    test_bug1_apf_margin(s);
    test_bug5_layer_graphs_lru(s);
    test_bug6_exl3_phase_supported();
    test_bug8_wait_dsa(s);
    test_bug9_nscratch1_zero_aliasing(s);
    check(cudaStreamDestroy(s), "cudaStreamDestroy");
    std::printf("glm_stabilize_test: ALL 5 REGRESSION GROUPS PASSED\n");
    return 0;
}
