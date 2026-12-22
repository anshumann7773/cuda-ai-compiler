// Runs a compiled network on the CPU.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "common.h"

constexpr int LANES = 16;               // results that one core computes together

inline float larger(float a, float b) { return a > b ? a : b; }
inline float smaller(float a, float b) { return a < b ? a : b; }

// A bfloat16 is the upper half of a float.
inline float widen(uint16_t half) {
    const uint32_t bits = uint32_t(half) << 16;
    float x;
    std::memcpy(&x, &bits, sizeof x);
    return x;
}

inline float widen(int8_t number) { return number; }

inline void Timer::finish() {}

inline void* allocate(size_t bytes) {
    void* p = std::calloc(bytes / 64 + 1, 64);
    if (!p) throw std::runtime_error("not enough memory");
    return p;
}

extern "C" {
const char* program_load(Program** result, const void* const* weights) {
    return guarded([&] {
        Program* p = *result = new Program;
        p->describe();
        for (size_t i = 0; i < p->weight_bytes.size(); ++i) p->weights.push_back(const_cast<void*>(weights[i]));
        for (size_t bytes : p->state_bytes) p->states.push_back(allocate(bytes));
        p->arena = static_cast<char*>(allocate(p->arena_bytes));
    });
}

const char* program_run(Program* p, void* const* inputs, void* const* outputs, const int* symbols,
                        double* seconds) {
    return guarded([&] {
        kernel_seconds = seconds;
        p->inputs.assign(inputs, inputs + p->input_count);      // used where they are
        p->outputs.assign(outputs, outputs + p->output_count);
        p->run(symbols);
    });
}

void program_free(Program* p) {
    for (void* state : p->states) std::free(state);
    std::free(p->arena);
    delete p;
}
}
