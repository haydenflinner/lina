#include <stdio.h>
#include <stdint.h>
#include "../native_blackbox.h"

static int64_t calls = 0;
static int64_t fib(int64_t n) {
    calls += 1;
    if (n < 2) return n;
    return fib(n - 1) + fib(n - 2);
}

int main(void) {
    int64_t target = 30, repeat = 20;
    NATIVE_BLACKBOX(target);
    NATIVE_BLACKBOX(repeat);
    NATIVE_BLACKBOX(calls);
    int64_t result = 0;
    for (int64_t i = 0; i < repeat; i++) result += fib(target);
    NATIVE_BLACKBOX(result);
    NATIVE_BLACKBOX(calls);
    printf("%lld,%lld\n", (long long)result, (long long)calls);
    return 0;
}
