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

#ifndef STAGE                           // the stand-in for CUDA has its own versions of these
#define STAGE __device__ __noinline__
#define STAGE_THREADS 512               // per block; with 1024 there are too few registers
#define WAIT_A_MOMENT()
#endif

__device__ inline float larger(float a, float b) { return a > b ? a : b; }
__device__ inline float smaller(float a, float b) { return a < b ? a : b; }

// A bfloat16 is the upper half of a float.
__device__ inline float widen(uint16_t half) { return __uint_as_float(uint32_t(half) << 16); }

// Two bfloat16 numbers can share a 32-bit word.
__device__ inline float low(uint32_t word) { return __uint_as_float(word << 16); }
__device__ inline float high(uint32_t word) { return __uint_as_float(word & 0xFFFF0000u); }
__device__ inline float half(uint32_t word, int which) { return which ? high(word) : low(word); }

// The threads that run a kernel together. If the kernel is started on its own, they are a
// block. If it is a stage of a larger kernel, a block can hold several teams.
struct Team {
    int number;                         // takes the place of blockIdx.x
    int threads;                        // takes the place of blockDim.x
    int me;                             // takes the place of threadIdx.x
    float* shares;                      // shared memory, one number per thread
};

__device__ inline Team whole_block(float* shares) {
    return {int(blockIdx.x), int(blockDim.x), int(threadIdx.x), shares};
}

// Loads neighbours with one instruction. The address has to be a multiple of 2 or 4 numbers.
__device__ inline float2 two(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ inline float4 four(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ inline uint2 two(const uint32_t* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ inline uint4 four(const uint32_t* p) { return *reinterpret_cast<const uint4*>(p); }

// Which result does this thread of a kernel with sums compute?
//
// 32 threads that move together always take 32 neighbours along the last axis of the result
// (its columns). The rest of the team depends on how much work there is:
//   groups == 1   the other threads take other rows of the result, for the same columns.
//                 They need the same weights at about the same time.
//   groups > 1    few results: all groups work on the same ones, and each adds up its share.
struct Place {
    int column, other, group;
    bool exists;                        // false for threads that are left over
};

__device__ inline Place find_place(const Team& team, int columns, int others, int groups) {
    const int warp = team.me / LANES, warps = team.threads / LANES;
    const int column_blocks = (columns + LANES - 1) / LANES;
    const int column = team.number % column_blocks * LANES + team.me % LANES;
    int other = team.number / column_blocks;
    if (groups == 1) other = other * warps + warp;
    const bool exists = column < columns && other < others;
    return {column < columns ? column : columns - 1, other < others ? other : others - 1,
            groups == 1 ? 0 : warp, exists};
}

struct Add { __device__ static float of(float a, float b) { return a + b; } };
struct Larger { __device__ static float of(float a, float b) { return larger(a, b); } };

// The threads of a team have each added up a part of a sum. Puts the parts together and
// gives every thread the total. With lanes = 32 there are 32 separate sums: thread 0 works
// with threads 32, 64, ..., thread 1 with 33, 65, ... and so on.
//
// In every round, the first half of the threads takes over the parts of the second half:
//     8 parts -> 4 -> 2 -> 1
template <class Operation>
__device__ inline float combine(float part, const Team& team, int lanes, int groups) {
    const int me = team.me;
    float* shares = team.shares;
    if (groups == 1) return part;
    __syncthreads();                    // somebody may still be reading the previous total
    shares[me] = part;
    for (int half = team.threads / 2; half >= lanes; half /= 2) {
        __syncthreads();                // wait until the other half is written
        if (me < half) shares[me] = Operation::of(shares[me], shares[me + half]);
    }
    __syncthreads();
    return shares[me % lanes];
}

__host__ __device__ inline int blocks_for(int items, int per_block) {
    return (items + per_block - 1) / per_block;
}

// How many groups should share the sums of a kernel? A GPU is fast only when tens of
// thousands of threads are busy. With few results, the sums have to be split.
//   most   threads in a team
//   room   threads that the GPU should be busy with
__host__ __device__ inline int groups_for(int results, int length, int most = MAX_THREADS, int room = 65536) {
    int groups = 1;
    while (groups * LANES < most && 2 * groups <= length && 2 * groups * results <= room) groups *= 2;
    return groups;
}

// Without groups, a block computes several rows of the result, as `find_place` explains.
constexpr int STACK = 8;
__host__ __device__ inline int threads_with_sums(int others, int groups) {
    return LANES * (groups > 1 ? groups : others < STACK ? (others > 0 ? others : 1) : STACK);
}
__host__ __device__ inline int blocks_with_sums(int columns, int others, int groups) {
    const int rows = groups > 1 ? 1 : threads_with_sums(others, groups) / LANES;
    return blocks_for(columns, LANES) * blocks_for(others, rows);
}

// Threads that share a row: a power of two, because of the halving in `combine`.
__host__ __device__ inline int row_threads(int length, int most = MAX_THREADS) {
    int threads = 32;
    while (threads < most && 2 * threads <= length) threads *= 2;
    return threads;
}

// --- one launch for the whole program ---
//
// Starting a kernel takes several microseconds. A program with hundreds of tiny kernels
// spends most of its time on that. So the compiler also writes one kernel that contains all
// of them as stages. One block per processor of the GPU stays until the end.

// Deals the work of a stage out to the blocks:
//     for (Teams t(teams, threads, shares); t.more(); t.next()) stage(t.team, ...);
// All threads of a block take the same number of rounds, because stages use __syncthreads().
struct Teams {
    Team team;
    int first, count, mine, per_block;

    __device__ Teams(int count, int threads, float* shares) : first(blockIdx.x), count(count) {
        per_block = blockDim.x / threads;
        mine = threadIdx.x / threads;
        team = {0, threads, int(threadIdx.x) % threads, shares + mine * threads};
        choose();
    }
    __device__ bool more() const { return first < count && mine < per_block; }
    __device__ void next() {
        first += gridDim.x * per_block;
        choose();
    }
    // Neighbouring teams go to different processors. Teams that are left over repeat the
    // last piece of work. They write the same numbers, so that does no harm.
    __device__ void choose() {
        const int number = first + mine * gridDim.x;
        team.number = number < count ? number : count - 1;
    }
};

// Waits until all blocks have come here, and makes their results visible to everyone.
// `goal` is how many arrivals there have been in total when the last block comes.
__device__ inline void wait_for_all(int* arrived, int& goal) {
    goal += gridDim.x;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();                // first show our results, then report our arrival
        atomicAdd(arrived, 1);
        while (*(volatile int*)arrived < goal) WAIT_A_MOMENT();
        __threadfence();                // from here on, read the results of the others
    }
    __syncthreads();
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
    char *weight_memory = nullptr, *state_memory = nullptr;
    int* arrived = nullptr;             // counts the blocks in wait_for_all

    // Written by the compiler. It relies on the positions that `allocate_all` chooses.
    void run(const int* symbols);
};

// Puts several arrays into one piece of memory, each at a multiple of 256 bytes.
inline char* allocate_all(std::vector<void*>& arrays, const std::vector<size_t>& sizes) {
    size_t total = 0;
    for (size_t bytes : sizes) total += (bytes + 255) / 256 * 256;
    char* memory = static_cast<char*>(allocate(total + 256));
    total = 0;
    for (size_t bytes : sizes) {
        arrays.push_back(memory + total);
        total += (bytes + 255) / 256 * 256;
    }
    return memory;
}

inline int count_processors() {
    int device, processors;
    CHECK(cudaGetDevice(&device));
    CHECK(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device));
    return processors;
}

extern "C" {
const char* program_load(CudaProgram** result, const void* const* weights) {
    return guarded([&] {
        CudaProgram* p = *result = new CudaProgram;
        p->describe();
        p->weight_memory = allocate_all(p->weights, p->weight_bytes);
        p->state_memory = allocate_all(p->states, p->state_bytes);
        p->arrived = static_cast<int*>(allocate(sizeof(int)));
        for (size_t i = 0; i < p->weight_bytes.size(); ++i)
            CHECK(cudaMemcpy(p->weights[i], weights[i], p->weight_bytes[i], cudaMemcpyHostToDevice));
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
    for (auto* arrays : {&p->inputs, &p->outputs})
        for (void* array : *arrays) cudaFree(array);
    for (void* memory : {(void*)p->weight_memory, (void*)p->state_memory, (void*)p->arrived, (void*)p->arena})
        cudaFree(memory);
    delete p;
}
}
