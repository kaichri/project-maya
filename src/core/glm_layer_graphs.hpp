// GLM decode layer capture (MAYA_GLM_KDA_GRAPH): no per-layer wait, explicit host request accounting.
#pragma once

#include "maya/core/graph.hpp"

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>

namespace maya::core::glmfast {

class LayerGraphs {
public:
    struct Key {
        unsigned long long cpu_plan = 0;
        const float* residual = nullptr;
        const float* other = nullptr;
        bool all_resident = false;   // fast_moe leaves its wait / fetch launches out then: another graph
        int pipe_t = -1;
        bool abl = false;            // --ablate: the projecting conversation's layers carry its launches
        // the route kernel's per-request arguments (a captured graph holds them): GEN promote_min= (-1: not named)
        // and miss_skip_w= / miss_skip_from= (-1: not set) - a request that names one gets graphs of its own
        int promote_min = -1;
        float miss_w = -1.0f;
        int miss_from = -1;
        int dsa_bucket = -1;
        bool operator==(const Key& b) const {
            return cpu_plan == b.cpu_plan && residual == b.residual && other == b.other &&
                   all_resident == b.all_resident && pipe_t == b.pipe_t && abl == b.abl &&
                   promote_min == b.promote_min && miss_w == b.miss_w && miss_from == b.miss_from &&
                   dsa_bucket == b.dsa_bucket;
        }
    };

    struct GraphId {
        int layer = 0;
        unsigned long long cpu_plan = 0;
        const float* residual = nullptr;
        const float* other = nullptr;
        bool all_resident = false;
        int pipe_t = -1;
        bool abl = false;
        int promote_min = -1;
        float miss_w = -1.0f;
        int miss_from = -1;
        int dsa_bucket = -1;

        bool operator<(const GraphId& b) const {
            if (layer != b.layer) return layer < b.layer;
            if (abl != b.abl) return b.abl;
            if (pipe_t != b.pipe_t) return pipe_t < b.pipe_t;
            if (cpu_plan != b.cpu_plan) return cpu_plan < b.cpu_plan;
            if (residual != b.residual) return residual < b.residual;
            if (other != b.other) return other < b.other;
            if (promote_min != b.promote_min) return promote_min < b.promote_min;
            if (miss_w != b.miss_w) return miss_w < b.miss_w;
            if (miss_from != b.miss_from) return miss_from < b.miss_from;
            if (dsa_bucket != b.dsa_bucket) return dsa_bucket < b.dsa_bucket;
            return all_resident < b.all_resident;
        }
    };

    // The body retains direct-enqueue request accounting. Capture invokes it once;
    // replay does not invoke host code and must account for the requests itself.
    // A capture that fails executes nothing on the device and leaves `expected` as it was: capture_failed is then
    // set, and the caller may run the body directly instead (a replay that fails is an error, not a capture failure).
    bool enqueue(int layer, Key key, cudaStream_t stream, uint64_t& expected, uint64_t requests,
                 const std::function<bool()>& body, bool& replayed, std::string& err) {
        replayed = false;
        const GraphId gid{layer, key.cpu_plan, key.residual, key.other, key.all_resident, key.pipe_t, key.abl,
                          key.promote_min, key.miss_w, key.miss_from, key.dsa_bucket};
        auto it = entries_.find(gid);
        if (it != entries_.end()) {
            if (!it->second.graph.launch(stream, err)) return false;
            it->second.last_use = ++use_seq_;
            expected += requests;
            replayed = true;
            ++replays;
            return true;
        }

        const uint64_t before = expected;
        Entry entry;
        entry.key = key;
        if (!entry.graph.begin(stream, err)) {
            (void) cudaGetLastError();
            capture_failed = true;
            return false;
        }
        const bool ok = body();
        const cudaError_t launch_error = cudaGetLastError();
        if (!ok || launch_error != cudaSuccess || expected != before + requests) {
            cudaGraph_t abandoned = nullptr;
            cudaStreamEndCapture(stream, &abandoned);
            if (abandoned) cudaGraphDestroy(abandoned);
            (void) cudaGetLastError();
            expected = before;   // none of the captured work was executed
            if (err.empty()) err = launch_error != cudaSuccess
                ? std::string("GLM graph capture: ") + cudaGetErrorString(launch_error)
                : "GLM graph capture: body/request accounting failed";
            capture_failed = true;
            return false;
        }
        if (!entry.graph.end(stream, err)) {
            (void) cudaGetLastError();
            expected = before;
            capture_failed = true;
            return false;
        }
        if (!entry.graph.launch(stream, err)) {
            expected = before;
            return false;
        }
        entry.last_use = ++use_seq_;
        auto inserted = entries_.emplace(gid, std::move(entry)).first;
        ++captures;
        // Bounded LRU eviction per layer id (prevents unbounded CUDA graph accumulation as dsa_bucket grows).
        const size_t limit = max_entries_for_layer(layer);
        if (limit > 0) {
            size_t count = 0;
            auto oldest = entries_.end();
            for (auto iter = entries_.begin(); iter != entries_.end(); ++iter) {
                if (iter->first.layer != layer) continue;
                ++count;
                if (iter == inserted) continue;
                if (oldest == entries_.end() || iter->second.last_use < oldest->second.last_use)
                    oldest = iter;
            }
            if (count > limit && oldest != entries_.end()) {
                // Ensure the evicted executable graph is no longer in flight before destruction.
                cudaStreamSynchronize(stream);
                entries_.erase(oldest);
                ++evictions;
            }
        }
        return true;
    }

    void clear() { entries_.clear(); }
    size_t size() const { return entries_.size(); }
    void set_max_per_layer(size_t seg_max, size_t single_max) {
        max_per_layer_seg_ = seg_max;
        max_per_layer_single_ = single_max;
    }
    uint64_t captures = 0, replays = 0, invalidations = 0, evictions = 0;
    bool capture_failed = false;   // set by a failed capture (see enqueue); the caller clears it

private:
    size_t max_entries_for_layer(int layer) const {
        if (max_per_layer_seg_ > 0 || max_per_layer_single_ > 0)
            return layer >= 200 ? max_per_layer_seg_ : max_per_layer_single_;
        static const int env_cap = [] {
            const char* v = std::getenv("MAYA_GLM_GRAPH_CACHE_MAX");
            return v != nullptr ? std::atoi(v) : 0;
        }();
        if (env_cap > 0) return (size_t) env_cap;
        return layer >= 200 ? 4u : 8u;
    }
    struct Entry {
        Key key;
        CapturedGraph graph;
        uint64_t last_use = 0;
    };
    size_t max_per_layer_seg_ = 0;
    size_t max_per_layer_single_ = 0;
    uint64_t use_seq_ = 0;
    std::map<GraphId, Entry> entries_;
};

}  // namespace maya::core::glmfast
