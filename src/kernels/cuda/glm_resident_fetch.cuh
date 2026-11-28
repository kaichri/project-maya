#pragma once

#include <cuda_runtime.h>

namespace maya::kernels::glm_resident_fetch {

// The resident route table contains distinct, aligned destinations and stable mapped
// host sources. Streamed SSD reads continue to use the existing fetch kernel.
template <typename Word>
__global__ void grouped(const unsigned long long* sources, const unsigned long long* destinations,
                        int experts, size_t words) {
    __shared__ const Word* source;
    __shared__ Word* destination;
    __shared__ size_t first_block;
    __shared__ size_t blocks;

    if (threadIdx.x < warpSize) {
        const auto address = threadIdx.x < experts ? sources[threadIdx.x] : 0ull;
        unsigned mask = __ballot_sync(0xffffffffu, address != 0);
        if (threadIdx.x == 0) {
            source = nullptr;
            const unsigned active = __popc(mask);
            if (active != 0) {
                const unsigned rank = blockIdx.x * active / gridDim.x;
                first_block = (rank * gridDim.x + active - 1) / active;
                blocks = ((rank + 1) * gridDim.x + active - 1) / active - first_block;
                for (unsigned i = 0; i < rank; ++i) mask &= mask - 1;
                const unsigned index = __ffs(mask) - 1;
                source = reinterpret_cast<const Word*>(sources[index]);
                destination = reinterpret_cast<Word*>(destinations[index]);
            }
        }
    }
    __syncthreads();
    if (source == nullptr) return;

    const size_t start = (blockIdx.x - first_block) * blockDim.x + threadIdx.x;
    const size_t stride = blocks * blockDim.x;
    for (size_t word = start; word < words; word += stride) destination[word] = source[word];
}

}  // namespace maya::kernels::glm_resident_fetch
