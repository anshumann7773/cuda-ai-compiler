// Runs a compiled network on an NVIDIA GPU.
#pragma once
#include <cuda_runtime.h>

#include "common.h"

// CUDA calls report problems through a return code that is easy to ignore.
#define CHECK(call)                                                                 \
    do {                                                                            \
        const cudaError_t error = (call);                                           \
        if (error != cudaSuccess)                                                   \
            throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(error)); \
    } while (0)

constexpr int LANES = 32;               // threads that move together (one "warp")
constexpr int MAX_THREADS = 256;        // in a block
constexpr int SIMPLE_THREADS = 256;     // in a block, for kernels without sums

__device__ inline float larger(float a, float b) { return a > b ? a : b; }
__device__ inline float smaller(float a, float b) { return a < b ? a : b; }

// A bfloat16 is the upper half of a float.
__device__ inline float widen(uint16_t half) { return __uint_as_float(uint32_t(half) << 16); }

// Two bfloat16 numbers can share a 32-bit word.
__device__ inline float low(uint32_t word) { return __uint_as_float(word << 16); }
__device__ inline float high(uint32_t word) { return __uint_as_float(word & 0xFFFF0000u); }
__device__ inline float half(uint32_t word, int which) { return which ? high(word) : low(word); }

// Which result does this thread of a kernel with sums compute?
//
// 32 threads that move together always take 32 neighbours along the last axis of the result
// (its columns). The rest of the block depends on how much work there is:
//   groups == 1   the other threads take other rows of the result, for the same columns.
//                 They need the same weights at about the same time.
//   groups > 1    few results: all groups work on the same ones, and each adds up its share.
struct Place {
    int column, other, group;
    bool exists;                        // false for threads that are left over
};

__device__ inline Place find_place(int columns, int others, int groups) {
    const int warp = threadIdx.x / LANES, warps = blockDim.x / LANES;
    const int column_blocks = (columns + LANES - 1) / LANES;
    const int column = blockIdx.x % column_blocks * LANES + threadIdx.x % LANES;
    int other = blockIdx.x / column_blocks;
    if (groups == 1) other = other * warps + warp;
    const bool exists = column < columns && other < others;
    return {column < columns ? column : columns - 1, other < others ? other : others - 1,
            groups == 1 ? 0 : warp, exists};
}

struct Add { __device__ static float of(float a, float b) { return a + b; } };
struct Larger { __device__ static float of(float a, float b) { return larger(a, b); } };

// The threads of a block have each added up a part of a sum. Puts the parts together and
// gives every thread the total. With lanes = 32 there are 32 separate sums: thread 0 works
// with threads 32, 64, ..., thread 1 with 33, 65, ... and so on.
//
// In every round, the first half of the threads takes over the parts of the second half:
//     8 parts -> 4 -> 2 -> 1
template <class Operation>
__device__ inline float combine(float part, float* shares, int lanes, int groups) {
    const int me = threadIdx.x;
    if (groups == 1) return part;
    __syncthreads();                    // somebody may still be reading the previous total
    shares[me] = part;
    for (int half = blockDim.x / 2; half >= lanes; half /= 2) {
        __syncthreads();                // wait until the other half is written
        if (me < half) shares[me] = Operation::of(shares[me], shares[me + half]);
    }
    __syncthreads();
    return shares[me % lanes];
}

inline int blocks_for(int items, int per_block) { return (items + per_block - 1) / per_block; }

// How many groups should share the sums of a kernel? A GPU is fast only when tens of
// thousands of threads are busy. With few results, the sums have to be split.
inline int groups_for(int results, int length) {
    int groups = 1;
    while (groups * LANES < MAX_THREADS && 2 * groups <= length && 2 * groups * results <= 65536) groups *= 2;
    return groups;
}

// Without groups, a block computes several rows of the result, as `find_place` explains.
constexpr int STACK = 8;
inline int threads_with_sums(int others, int groups) {
    return LANES * (groups > 1 ? groups : others < STACK ? (others > 0 ? others : 1) : STACK);
}
inline int blocks_with_sums(int columns, int others, int groups) {
    const int rows = groups > 1 ? 1 : threads_with_sums(others, groups) / LANES;
    return blocks_for(columns, LANES) * blocks_for(others, rows);
}

// Threads that share a row: a power of two, because of the halving in `combine`.
inline int row_threads(int length) {
    int threads = 32;
    while (threads < MAX_THREADS && 2 * threads <= length) threads *= 2;
    return threads;
}

inline void Timer::finish() { cudaDeviceSynchronize(); }

inline void* allocate(size_t bytes) {
    void* p;
    CHECK(cudaMalloc(&p, bytes));
    CHECK(cudaMemset(p, 0, bytes));
    return p;
}

// Inputs and outputs can change their size, so their memory grows when it has to.
inline void make_room(std::vector<void*>& arrays, std::vector<size_t>& have, const std::vector<size_t>& need) {
    arrays.resize(need.size());
    have.resize(need.size());
    for (size_t i = 0; i < need.size(); ++i) {
        if (have[i] >= need[i]) continue;
        cudaFree(arrays[i]);
        arrays[i] = nullptr;
        have[i] = 0;
        arrays[i] = allocate(need[i]);
        have[i] = need[i];
    }
}

struct CudaProgram : Program {
    std::vector<size_t> input_room, output_room;
};

extern "C" {
const char* program_load(CudaProgram** result, const void* const* weights) {
    return guarded([&] {
        CudaProgram* p = *result = new CudaProgram;
        p->describe();
        for (size_t i = 0; i < p->weight_bytes.size(); ++i) {
            p->weights.push_back(allocate(p->weight_bytes[i]));
            CHECK(cudaMemcpy(p->weights[i], weights[i], p->weight_bytes[i], cudaMemcpyHostToDevice));
        }
        for (size_t bytes : p->state_bytes) p->states.push_back(allocate(bytes));
        p->arena = static_cast<char*>(allocate(p->arena_bytes));
    });
}

const char* program_run(CudaProgram* p, void* const* inputs, void* const* outputs, const int* symbols,
                        double* seconds) {
    return guarded([&] {
        kernel_seconds = seconds;
        p->sizes(symbols);
        make_room(p->inputs, p->input_room, p->input_bytes);
        make_room(p->outputs, p->output_room, p->output_bytes);
        for (int i = 0; i < p->input_count; ++i)
            CHECK(cudaMemcpy(p->inputs[i], inputs[i], p->input_bytes[i], cudaMemcpyHostToDevice));
        p->run(symbols);
        CHECK(cudaGetLastError());      // catches a kernel that could not start
        for (int i = 0; i < p->output_count; ++i)
            CHECK(cudaMemcpy(outputs[i], p->outputs[i], p->output_bytes[i], cudaMemcpyDeviceToHost));
    });
}

void program_free(CudaProgram* p) {
    for (auto* arrays : {&p->weights, &p->states, &p->inputs, &p->outputs})
        for (void* array : *arrays) cudaFree(array);
    cudaFree(p->arena);
    delete p;
}
}
