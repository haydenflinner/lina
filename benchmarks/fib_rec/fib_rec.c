#include <stdio.h>
#include <stdint.h>
#include "../native_blackbox.h"

static int64_t fib(int64_t n) {
    if (n < 2) return n;
    return fib(n - 1) + fib(n - 2);
}

int main(void) {
    int64_t target = 30, repeat = 20;
    NATIVE_BLACKBOX(target);
    NATIVE_BLACKBOX(repeat);
    int64_t result = 0;
    for (int64_t i = 0; i < repeat; i++) {
        result = fib(target);
        NATIVE_BLACKBOX(result);
    }
    printf("%lld\n", (long long)result);
    return 0;
}
