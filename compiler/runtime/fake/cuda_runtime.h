// A tiny stand-in for the CUDA runtime, so the kernels can run on a machine
// without an NVIDIA GPU. A launch becomes a loop over all blocks, and every
// thread of a block becomes a "fiber" that pauses at __syncthreads() until the
// others have arrived there too.
//
// It finds logic mistakes: wrong indices, wrong order, wrong buffer, a missing
// barrier. FAKE_CUDA_REVERSE=1 runs blocks and threads in the opposite order. A
// correct kernel gives the same result; one with a race condition usually does not.
// It says nothing about speed.
#pragma once
#include <ucontext.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#define __global__
#define __host__
#define __device__
#define __shared__ static

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};
inline dim3 blockIdx, threadIdx, blockDim, gridDim;

namespace fake {
struct Fiber {
    ucontext_t context;
    std::vector<char> stack = std::vector<char>(32 * 1024);
    bool done;
};
inline std::vector<Fiber> fibers;
inline ucontext_t scheduler;
inline Fiber* current;
inline std::function<void()> body;

inline void fiber_main() {
    body();
    current->done = true;
}

// Runs all threads of one block, from barrier to barrier.
inline void run_block(unsigned threads, bool reverse) {
    if (fibers.size() < threads) fibers.resize(threads);
    for (unsigned t = 0; t < threads; ++t) {
        Fiber& fiber = fibers[t];
        getcontext(&fiber.context);
        fiber.context.uc_stack.ss_sp = fiber.stack.data();
        fiber.context.uc_stack.ss_size = fiber.stack.size();
        fiber.context.uc_link = &scheduler;
        fiber.done = false;
        makecontext(&fiber.context, fiber_main, 0);
    }
    for (bool running = true; running;) {
        running = false;
        for (unsigned k = 0; k < threads; ++k) {
            const unsigned t = reverse ? threads - 1 - k : k;
            if (fibers[t].done) continue;
            current = &fibers[t];
            threadIdx = dim3(t % blockDim.x, t / blockDim.x, 0);
            swapcontext(&scheduler, &current->context);
            running |= !current->done;
        }
    }
}

template <class Kernel, class... Args>
void launch(dim3 grid, dim3 block, Kernel kernel, Args... args) {
    const bool reverse = std::getenv("FAKE_CUDA_REVERSE") != nullptr;
    gridDim = grid;
    blockDim = block;
    body = [=] { kernel(args...); };
    const unsigned blocks = grid.x * grid.y;
    for (unsigned k = 0; k < blocks; ++k) {
        const unsigned b = reverse ? blocks - 1 - k : k;
        blockIdx = dim3(b % grid.x, b / grid.x, 0);
        run_block(block.x * block.y, reverse);
    }
}
}  // namespace fake

inline void __syncthreads() { swapcontext(&fake::current->context, &fake::scheduler); }

enum cudaError_t { cudaSuccess, cudaErrorMemoryAllocation };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };

inline const char* cudaGetErrorString(cudaError_t) { return "fake CUDA error"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
template <class T> cudaError_t cudaMalloc(T** p, size_t bytes) {
    *p = static_cast<T*>(std::malloc(bytes));
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* to, const void* from, size_t bytes, cudaMemcpyKind) {
    std::memcpy(to, from, bytes);
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* p, int value, size_t bytes) { std::memset(p, value, bytes); return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline float __uint_as_float(unsigned bits) { float x; std::memcpy(&x, &bits, sizeof x); return x; }
