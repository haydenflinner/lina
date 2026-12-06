#pragma once

/*
 * Compiler optimization fences for native benchmark code.
 *
 * NATIVE_BLACKBOX(x) is the Google Benchmark / LLVM DoNotOptimize idiom:
 * an empty volatile asm with x as a read-write operand and a memory clobber.
 * The read-write operand forces x to exist before the asm and makes its value
 * unknowable afterward; the memory clobber keeps surrounding memory accesses
 * on their side of the fence. It emits no instructions and is not a CPU fence.
 *
 * Clang uses "+r,m". GCC uses "+m,r". That operand order is the documented
 * Google Benchmark split; both constraints mean "register or memory" and the
 * order avoids a GCC constraint-selection problem. Anything without GNU-style
 * asm is rejected rather than silently benchmarking a fake fence.
 *
 * NATIVE_BLACKBOX_MEMORY(ptr, size) fences the pointed-to memory image. The
 * pointer and length are read-write operands; the memory clobber is the part
 * that makes the pointed-to writes observable to the empty asm.
 */
#include <stddef.h>

#if defined(__clang__)
#  define NATIVE_BLACKBOX(x) __asm__ volatile("" : "+r,m"(x) : : "memory")
#elif defined(__GNUC__)
#  define NATIVE_BLACKBOX(x) __asm__ volatile("" : "+m,r"(x) : : "memory")
#else
#  error "NATIVE_BLACKBOX requires clang or gcc-style extended asm"
#endif

#define NATIVE_BLACKBOX_MEMORY(ptr, size)                                     \
    do {                                                                      \
        void *native_blackbox_ptr = (void *)(ptr);                            \
        size_t native_blackbox_size = (size_t)(size);                         \
        __asm__ volatile(""                                                   \
                         : "+r"(native_blackbox_ptr),                         \
                           "+r"(native_blackbox_size)                         \
                         :                                                    \
                         : "memory");                                         \
    } while (0)
