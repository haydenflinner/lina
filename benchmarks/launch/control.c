// macOS control: identical executable code, with and without libiconv linked.
#include <stdint.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t init;
static void *volatile sink;
static uint64_t now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
__attribute__((constructor)) static void start(void) { init = now(); }

int main(void) {
    uint64_t entry = now();
    sink = malloc(64);
    if (!sink) return 1;
    uint64_t first = now();
    free(sink);
    uint64_t again = now();
    sink = malloc(64);
    if (!sink) return 1;
    uint64_t second = now();
    free(sink);
    fprintf(stderr, "CONTROL %llu %llu %llu %llu %llu\n",
            init, entry, first, again, second);
    return 0;
}
