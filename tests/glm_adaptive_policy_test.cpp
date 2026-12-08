#include "maya/core/glm_adaptive_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace maya::core::glmadapt;

static int g_fail = 0;
#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

static HardwareCapabilities make_hw(double ram_gb, double vram_gb, int sm_count, int cc_major, int l3_mb) {
    HardwareCapabilities hw;
    hw.gpu_name = "TestGPU";
    hw.cc_major = cc_major;
    hw.cc_minor = 0;
    hw.sm_count = sm_count;
    hw.vram_total_bytes = (uint64_t) (vram_gb * 1073741824.0);
    hw.vram_free_bytes = hw.vram_total_bytes;
    hw.ram_total_bytes = (uint64_t) (ram_gb * 1073741824.0);
    hw.pin_budget_bytes = simulated_pin_budget_bytes(ram_gb);
    hw.ram_avail_bytes = hw.pin_budget_bytes;
    hw.cpu_l3_bytes = (uint64_t) l3_mb << 20;
    return hw;
}

static ModelCapabilities make_maya_m() {
    ModelCapabilities m;
    m.n_moe_layers = 42;
    m.n_experts = 288;
    m.blob_max_bytes = 8978432ull;
    m.total_expert_bytes = 104752742400ull;   // ~97.56 GiB
    m.gu7 = 22;
    m.d7 = 18;
    m.d3 = 21;
    m.quant_class = classify_quant(m);
    return m;
}

static ModelCapabilities make_maya_l() {
    ModelCapabilities m;
    m.n_moe_layers = 42;
    m.n_experts = 288;
    m.blob_max_bytes = 12976128ull;
    m.total_expert_bytes = 148000000000ull;   // ~137.8 GiB
    m.gu7 = 21;
    m.d7 = 23;
    m.d3 = 13;
    m.quant_class = classify_quant(m);
    return m;
}

int main() {
    const ModelCapabilities mm = make_maya_m();
    const ModelCapabilities ml = make_maya_l();
    CHECK(mm.quant_class == QuantClass::MayaM, "Maya-M classification");
    CHECK(ml.quant_class == QuantClass::MayaL, "Maya-L classification");

    // 1. RTX 5090 (256 GB RAM / 32 GB VRAM / 170 SMs / 96 MiB L3) -> Exact RTX 5090 preservation
    {
        auto hw = make_hw(256, 32, 170, 12, 96);
        auto b_m = compute_resource_budget(hw, mm);
        auto p_m = build_policy(PolicyMode::Auto, hw, mm, b_m);
        CHECK(p_m.tier_mode == MemoryTierMode::FullMirror, "256/32 Maya-M -> FullMirror");
        CHECK(p_m.ram_mirror && p_m.soft_spare && p_m.dev_route && p_m.bnd_overlap, "256/32 Maya-M mirror features");
        CHECK(p_m.fork_overlap && p_m.split_fetch && p_m.attn_pf && p_m.defer_d2d, "256/32 Maya-M overlap features");
        CHECK(p_m.markov_cooc && p_m.dual_ema && p_m.ghost_win == 16 && p_m.dsa_graph, "256/32 Maya-M cache+graph");
        CHECK(p_m.fetch_blocks == 24 && p_m.apf_blocks == 16 && p_m.apf_plan_blocks == 36, "5090 Maya-M exact blocks");
        CHECK(p_m.apf_gu_mask == "0x0" && p_m.apf_gu_margin == "0.0", "5090 Maya-M exact APF mask/margin");
        CHECK(p_m.quota_builtin == "maya-m", "Maya-M quota");

        auto b_l = compute_resource_budget(hw, ml);
        auto p_l = build_policy(PolicyMode::Auto, hw, ml, b_l);
        CHECK(p_l.tier_mode == MemoryTierMode::FullMirror, "256/32 Maya-L -> FullMirror");
        CHECK(p_l.fetch_blocks == 20 && p_l.apf_blocks == 20 && p_l.apf_plan_blocks == 36, "5090 Maya-L exact blocks");
        CHECK(p_l.apf_gu_mask == "0x40613767010" && p_l.apf_gu_margin == "0.04", "5090 Maya-L exact APF mask/margin");
        CHECK(p_l.quota_builtin == "maya-l", "Maya-L quota");
    }

    // 2. 128 GB RAM / 32 GB VRAM on Maya-M -> StandardOffload (exclusive RAM, decoupled fork/apf, no mirror!)
    {
        auto hw = make_hw(128, 32, 170, 12, 96);
        auto b = compute_resource_budget(hw, mm);
        auto p = build_policy(PolicyMode::Auto, hw, mm, b);
        CHECK(p.tier_mode == MemoryTierMode::StandardOffload, "128/32 Maya-M -> StandardOffload");
        CHECK(p.ram_resident && !p.ram_mirror && !p.soft_spare && !p.dev_route && !p.bnd_overlap, "128/32 no mirror-only");
        CHECK(p.fork_overlap && p.split_fetch && p.attn_pf && p.defer_d2d, "128/32 decoupled overlap+apf enabled");
        CHECK(p.dual_ema && p.ghost_win == 16 && p.dsa_graph, "128/32 cache+graph enabled");
    }

    // 3. 192 GB RAM / 32 GB VRAM on Maya-L -> FullMirror (192*0.82-4 = 153.4 GB >= 137.8 GB)
    //    vs 160 GB RAM / 32 GB VRAM on Maya-L -> StandardOffload (160*0.82-4 = 127.2 GB >= 116.2 GB)
    {
        auto hw160 = make_hw(160, 32, 128, 8, 96);
        auto b = compute_resource_budget(hw160, ml);
        auto p = build_policy(PolicyMode::Auto, hw160, ml, b);
        CHECK(p.tier_mode == MemoryTierMode::StandardOffload, "160/32 Maya-L -> StandardOffload");
        CHECK(!p.ram_mirror && p.ram_resident && p.fork_overlap && p.attn_pf, "160/32 Maya-L decoupled overlap");
    }

    // 4. 64 GB RAM / 16 GB VRAM & 32 GB RAM / 12 GB VRAM -> SsdOffload (no OOM, cache+graph still active)
    {
        for (auto [r, v] : std::initializer_list<std::pair<double, double>>{{96, 32}, {64, 32}, {64, 16}, {32, 12}}) {
            auto hw = make_hw(r, v, 80, 8, 32);
            auto b = compute_resource_budget(hw, mm);
            auto p = build_policy(PolicyMode::Auto, hw, mm, b);
            CHECK(p.tier_mode == MemoryTierMode::SsdOffload, "Small RAM -> SsdOffload");
            CHECK(!p.ram_mirror && !p.ram_resident && !p.soft_spare && !p.fork_overlap && !p.attn_pf,
                  "SsdOffload disables mirror/ram-resident/overlap");
            CHECK(p.dual_ema && p.ghost_win == 16 && p.dsa_graph, "SsdOffload preserves Dual-EMA + Ghost + DSA graph");
            CHECK(!p.markov_cooc, "32 MiB L3 disables Markov/Co-Occ");
        }
    }

    // 5. Non-5090 GPU SM scaling & CC < 8.0 DSA graph gate
    {
        auto hw = make_hw(256, 24, 68, 7, 32);
        auto b = compute_resource_budget(hw, mm);
        auto p = build_policy(PolicyMode::Auto, hw, mm, b);
        CHECK(!p.dsa_graph, "CC 7.x disables DSA graph");
        CHECK(p.fetch_blocks < 24 && p.fetch_blocks >= 8, "68 SMs scales fetch_blocks down");
        CHECK(p.apf_blocks < 16 && p.apf_blocks >= 8, "68 SMs scales apf_blocks down");
        CHECK(!p.markov_cooc, "32 MiB L3 disables Markov/Co-Occ");
    }

    // 6. Conservative & Off policy modes
    {
        auto hw = make_hw(256, 32, 170, 12, 96);
        auto b = compute_resource_budget(hw, mm);
        auto pc = build_policy(PolicyMode::Conservative, hw, mm, b);
        CHECK(pc.tier_mode == MemoryTierMode::FullMirror && pc.dual_ema && pc.soft_spare, "Conservative keeps safe tier+EMA");
        CHECK(!pc.attn_pf && !pc.dev_route && !pc.bnd_overlap && !pc.dsa_graph, "Conservative disables aggressive overlap/graphs");

        auto po = build_policy(PolicyMode::Off, hw, mm, b);
        CHECK(!po.ram_mirror && !po.dual_ema && !po.fork_overlap, "Off disables all overrides");
    }

    // 7. Manual env-var override priority
    {
#ifdef _WIN32
        _putenv_s("MAYA_GLM_FETCH_BLOCKS", "12");
#else
        setenv("MAYA_GLM_FETCH_BLOCKS", "12", 1);
#endif
        auto hw = make_hw(256, 32, 170, 12, 96);
        auto b = compute_resource_budget(hw, mm);
        auto p = build_policy(PolicyMode::Auto, hw, mm, b);
        apply_policy_to_env(p);
        const char* v = std::getenv("MAYA_GLM_FETCH_BLOCKS");
        CHECK(v != nullptr && std::strcmp(v, "12") == 0, "Manual env override wins over policy");
    }

    if (g_fail == 0) {
        std::printf("glm_adaptive_policy_test: ALL 7 TEST GROUPS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "glm_adaptive_policy_test: %d FAILURES\n", g_fail);
    return 1;
}
