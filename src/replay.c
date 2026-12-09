/* Aligned direct reads/writes, confined to an experiment-owned regular file. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    uint64_t offset;
    uint32_t length;
    uint32_t write;
} Request;

_Static_assert(sizeof(Request) == 16, "unsupported request layout");
enum {ALIGNMENT = 512, WORK_BUFFER_ALIGNMENT = 4096, MAX_IO = 4 * 1024 * 1024};

static Request *requests;
static uint64_t *latencies;
static size_t count;
static int file_fd;
static pthread_barrier_t start;
static _Atomic size_t next_request;
static _Atomic int error_number;

static uint64_t clock_ns(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000000000ULL + now.tv_nsec;
}

static void *worker(void *unused) {
    (void)unused;
    void *buffer = NULL;
    int alloc_error = posix_memalign(&buffer, WORK_BUFFER_ALIGNMENT, MAX_IO);
    if (alloc_error) atomic_store(&error_number, alloc_error);
    else memset(buffer, 0xa5, MAX_IO);
    pthread_barrier_wait(&start);
    while (!atomic_load(&error_number)) {
        size_t index = atomic_fetch_add(&next_request, 1);
        if (index >= count) break;
        Request req = requests[index];
        uint64_t began = clock_ns();
        ssize_t length;
        do {
            length = req.write
                ? pwrite(file_fd, buffer, req.length, (off_t)req.offset)
                : pread(file_fd, buffer, req.length, (off_t)req.offset);
        } while (length < 0 && errno == EINTR);
        latencies[index] = clock_ns() - began;
        if (length != req.length) atomic_store(&error_number, length < 0 ? errno : EIO);
    }
    free(buffer);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s TARGET REQUESTS COUNT WORKERS LATENCIES\n", argv[0]);
        return 2;
    }
    count = strtoull(argv[3], NULL, 10);
    unsigned workers = strtoul(argv[4], NULL, 10);
    if (count == 0 || count > 2000000 || workers == 0 || workers > 64) return 2;
    file_fd = open(argv[1], O_RDWR | O_DIRECT | O_NOFOLLOW | O_NONBLOCK);
    struct stat info;
    if (file_fd < 0 || fstat(file_fd, &info) || !S_ISREG(info.st_mode)
        || info.st_uid != geteuid() || info.st_nlink != 1) {
        fprintf(stderr, "target must be an owned regular file supporting direct I/O\n");
        return 2;
    }
    FILE *input = fopen(argv[2], "rb");
    requests = malloc(count * sizeof(*requests));
    latencies = malloc(count * sizeof(*latencies));
    if (!input || !requests || !latencies || fread(requests, sizeof(*requests), count, input) != count
        || fgetc(input) != EOF) return 2;
    fclose(input);
    for (size_t i = 0; i < count; ++i) {
        Request req = requests[i];
        if (req.length == 0 || req.length > MAX_IO || req.length % ALIGNMENT
            || req.offset % ALIGNMENT || req.write > 1 || req.offset > (uint64_t)info.st_size
            || req.length > (uint64_t)info.st_size - req.offset) {
            fprintf(stderr, "invalid direct I/O request at index %zu\n", i);
            return 2;
        }
    }
    pthread_t threads[64];
    if (pthread_barrier_init(&start, NULL, workers + 1)) return 2;
    for (unsigned i = 0; i < workers; ++i) {
        if (pthread_create(&threads[i], NULL, worker, NULL)) {
            fprintf(stderr, "could not start replay worker\n");
            return 2;
        }
    }
    uint64_t began = clock_ns();
    pthread_barrier_wait(&start);
    for (unsigned i = 0; i < workers; ++i) pthread_join(threads[i], NULL);
    uint64_t elapsed = clock_ns() - began;
    if (atomic_load(&error_number)) {
        fprintf(stderr, "direct I/O failed: %s\n", strerror(atomic_load(&error_number)));
        return 1;
    }
    FILE *output = fopen(argv[5], "wbx");
    if (!output || fwrite(latencies, sizeof(*latencies), count, output) != count
        || fclose(output)) return 2;
    printf("{\"completed\":%zu,\"elapsed_ns\":%llu,\"workers\":%u}\n",
           count, (unsigned long long)elapsed, workers);
    close(file_fd);
    pthread_barrier_destroy(&start);
    free(latencies);
    free(requests);
    return 0;
}
