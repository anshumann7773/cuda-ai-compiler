// What the C++ and the CUDA programs have in common: the memory of a compiled network and
// the functions that Python calls. The generated file adds the kernels and Program::run.
#pragma once
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

struct Program {
    std::vector<void*> weights, states, inputs, outputs;
    std::vector<size_t> weight_bytes, state_bytes, input_bytes, output_bytes;
    size_t arena_bytes = 0;                 // all temporary tensors together
    char* arena = nullptr;
    int input_count = 0, output_count = 0;

    // Written by the compiler:
    void describe();                        // fills in the sizes that never change
    void sizes(const int* symbols);         // fills in the sizes of inputs and outputs
    void run(const int* symbols);
};

// If this is set, every kernel is timed on its own. That makes the whole run slower.
static double* kernel_seconds = nullptr;

struct Timer {
    using Clock = std::chrono::steady_clock;
    explicit Timer(int step) : step(step) {
        if (kernel_seconds) { finish(); start = Clock::now(); }
    }
    ~Timer() {
        if (!kernel_seconds) return;
        finish();
        kernel_seconds[step] += std::chrono::duration<double>(Clock::now() - start).count();
    }
    static void finish();                   // waits until all earlier work is done
    const int step;
    Clock::time_point start;
};

// Runs `action` and turns an exception into a message for Python.
template <class Action>
const char* guarded(Action action) {
    static std::string message;
    try {
        action();
        return nullptr;
    } catch (const std::exception& error) {
        message = error.what();
        return message.c_str();
    }
}
