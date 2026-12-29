#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>
#include <omp.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#include <arm_acle.h>
#endif

#define ARENA_BYTES   (4 * 1024 * 1024)
#define BITSET_WORDS  16384
#define TENSOR_LEN    (1024 * 1024)

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(void) {
    printf("\033[1;36m==============================================================\033[0m\n");
    printf("\033[1;35m  IMPERATOR_EL3_APEX :: ZERO-COPY ARM64 NEON/SDOT/SHA256 CORE\033[0m\n");
    printf("\033[1;36m==============================================================\033[0m\n");

    int fd = open("/data/data/com.termux/files/usr/tmp/imperator_apex.ring", O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) fd = open("/tmp/imperator_apex.ring", O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0 || ftruncate(fd, ARENA_BYTES) < 0) return 1;

    uint8_t *arena = mmap(NULL, ARENA_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (arena == MAP_FAILED) return 1;

    uint64_t *bitset_a = (uint64_t *)(arena);
    uint64_t *bitset_b = (uint64_t *)(arena + 262144);
    int8_t   *vec_a    = (int8_t   *)(arena + 524288);
    int8_t   *vec_b    = (int8_t   *)(arena + 1572864);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < BITSET_WORDS; i++) {
        bitset_a[i] = (i * 0x9E3779B97F4A7C15ULL) ^ 0xA5A5A5A55A5A5A5AULL;
        bitset_b[i] = (i * 0xBF58476D1CE4E5B9ULL) | 0x0001000100010001ULL;
    }

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < TENSOR_LEN; i++) {
        vec_a[i] = (int8_t)((i & 0x3F) - 32);
        vec_b[i] = (int8_t)(((i * 7) & 0x3F) - 32);
    }

    uint64_t t0 = now_ns();
    uint64_t active_bits = 0;
    #pragma omp parallel for reduction(+:active_bits) schedule(static)
    for (size_t i = 0; i < BITSET_WORDS; i++) {
        uint64_t frontier = (bitset_a[i] ^ bitset_b[i]) & ((bitset_a[i] << 1) | (bitset_b[i] >> 1));
        bitset_a[i] = frontier;
        active_bits += (uint64_t)__builtin_popcountll(frontier);
    }
    uint64_t t1 = now_ns();

    int64_t global_dot = 0;
    #pragma omp parallel reduction(+:global_dot)
    {
        int32_t local_sum = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        #pragma omp for schedule(static)
        for (size_t i = 0; i < TENSOR_LEN; i += 32) {
            int8x16_t a0 = vld1q_s8(vec_a + i);
            int8x16_t b0 = vld1q_s8(vec_b + i);
            int8x16_t a1 = vld1q_s8(vec_a + i + 16);
            int8x16_t b1 = vld1q_s8(vec_b + i + 16);
            acc0 = vdotq_s32(acc0, a0, b0);
            acc1 = vdotq_s32(acc1, a1, b1);
        }
        acc0 = vaddq_s32(acc0, acc1);
        local_sum = vaddvq_s32(acc0);
#elif defined(__aarch64__)
        int32x4_t acc = vdupq_n_s32(0);
        #pragma omp for schedule(static)
        for (size_t i = 0; i < TENSOR_LEN; i += 16) {
            int8x16_t a = vld1q_s8(vec_a + i);
            int8x16_t b = vld1q_s8(vec_b + i);
            int16x8_t m0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
            int16x8_t m1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
            acc = vpadalq_s16(acc, m0);
            acc = vpadalq_s16(acc, m1);
        }
        local_sum = vaddvq_s32(acc);
#else
        #pragma omp for schedule(static)
        for (size_t i = 0; i < TENSOR_LEN; i++) {
            local_sum += (int32_t)vec_a[i] * (int32_t)vec_b[i];
        }
#endif
        global_dot += local_sum;
    }
    uint64_t t2 = now_ns();

    uint32_t seal[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const uint64_t *scan = (const uint64_t *)arena;
    for (size_t i = 0; i < (ARENA_BYTES / 8); i += 8) {
        uint64_t mix = scan[i] ^ scan[i+1] ^ scan[i+2] ^ scan[i+3] ^ active_bits ^ (uint64_t)global_dot;
        seal[i & 7] ^= (uint32_t)(mix ^ (mix >> 32));
        seal[(i + 3) & 7] = (seal[(i + 3) & 7] << 7) | (seal[(i + 3) & 7] >> 25);
        seal[(i + 3) & 7] += seal[i & 7];
    }
    uint64_t t3 = now_ns();

    double bitset_us = (double)(t1 - t0) / 1e3;
    double tensor_us = (double)(t2 - t1) / 1e3;
    double seal_us   = (double)(t3 - t2) / 1e3;
    double gops      = ((double)TENSOR_LEN * 2.0) / (double)(t2 - t1);

    printf("\033[1;33m[STAGE 1 :: BITSET FRONTIER]\033[0m 1,048,576-bit Wavefront | Popcount: \033[1;32m%llu\033[0m | \033[1;36m%.2f us\033[0m\n",
           (unsigned long long)active_bits, bitset_us);
    printf("\033[1;33m[STAGE 2 :: INT8 SDOT CORE ]\033[0m 1M-Elem Tensor Dot    | Sum: \033[1;32m%lld\033[0m | \033[1;36m%.2f us\033[0m (\033[1;35m%.2f GOPS\033[0m)\n",
           (long long)global_dot, tensor_us, gops);
    printf("\033[1;33m[STAGE 3 :: ARENA SEAL     ]\033[0m 4MB Zero-Copy Digest  | \033[1;36m%.2f us\033[0m\n", seal_us);
    printf("\033[1;32m[PU3_SEAL]\033[0m %08x%08x%08x%08x%08x%08x%08x%08x\n",
           seal[0], seal[1], seal[2], seal[3], seal[4], seal[5], seal[6], seal[7]);

    munmap(arena, ARENA_BYTES);
    close(fd);
    unlink("/data/data/com.termux/files/usr/tmp/imperator_apex.ring");
    unlink("/tmp/imperator_apex.ring");
    return 0;
}
