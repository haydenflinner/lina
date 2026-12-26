// Time a fresh child without counting Python's Popen and pipe setup.
#include <errno.h>
#include <spawn.h>
#include <stdio.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
extern char **environ;

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    pid_t pid;
    struct rusage usage;
    int status;
    unsigned long long start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    int err = posix_spawn(&pid, argv[1], NULL, NULL, argv + 1, environ);
    unsigned long long spawned = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (err) { errno = err; perror("posix_spawn"); return 2; }
    while (wait4(pid, &status, 0, &usage) < 0) {
        if (errno != EINTR) { perror("wait4"); return 2; }
    }
    unsigned long long end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    fprintf(stderr, "PARENT %llu %llu %llu %ld %ld\n", start, spawned, end,
            usage.ru_minflt, usage.ru_majflt);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
