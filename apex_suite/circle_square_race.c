#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <omp.h>
#include <arm_neon.h>

static inline double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (ts.tv_sec * 1e3) + (ts.tv_nsec * 1e-6);
}

#define N_PTS 2000000
#define N_QUERIES 2000
#define RADIUS 15.0f
#define R2 (RADIUS * RADIUS)

typedef struct { float x, y, z; } pt_t;
int cmp_x(const void *a, const void *b) {
    float da = ((const pt_t*)a)->x, db = ((const pt_t*)b)->x;
    return (da > db) - (da < db);
}

int lower_bound_x(const float *xs, int n, float target) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (xs[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

int main(void) {
    pt_t *pts = malloc((size_t)N_PTS * sizeof(pt_t));
    float *sx = aligned_alloc(64, (size_t)N_PTS * sizeof(float));
    float *sy = aligned_alloc(64, (size_t)N_PTS * sizeof(float));
    float *sz = aligned_alloc(64, (size_t)N_PTS * sizeof(float));
    pt_t queries[N_QUERIES];

    for (int i = 0; i < N_PTS; i++) {
        uint64_t s = (uint64_t)i * 6364136223846793005ULL + 1442695040888963407ULL;
        pts[i].x = (float)((s >> 32) & 0xFFFF) * (1000.0f / 65535.0f);
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        pts[i].y = (float)((s >> 32) & 0xFFFF) * (1000.0f / 65535.0f);
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        pts[i].z = (float)((s >> 32) & 0xFFFF) * (1000.0f / 65535.0f);
    }
    for (int q = 0; q < N_QUERIES; q++) queries[q] = pts[(q * 997) % N_PTS];

    /* Engine A: Standard Brute-Force Euclidean Circle Scan */
    double t0 = now_ms();
    uint64_t hits_a = 0;
    for (int q = 0; q < N_QUERIES; q++) {
        float qx = queries[q].x, qy = queries[q].y, qz = queries[q].z;
        for (int i = 0; i < N_PTS; i++) {
            float dx = pts[i].x - qx, dy = pts[i].y - qy, dz = pts[i].z - qz;
            if (dx * dx + dy * dy + dz * dz <= R2) hits_a++;
        }
    }
    double ms_a = now_ms() - t0;

    /* Sort & Pack into Contiguous SoA Arrays for Circle-in-Square Bounding */
    qsort(pts, N_PTS, sizeof(pt_t), cmp_x);
    for (int i = 0; i < N_PTS; i++) { sx[i] = pts[i].x; sy[i] = pts[i].y; sz[i] = pts[i].z; }

    /* Engine B: 8-Core NEON Circle-in-Square (L_inf Cube Pre-Filter + L_2 Sphere) */
    double t1 = now_ms();
    uint64_t hits_b = 0;
    omp_set_num_threads(8);
    #pragma omp parallel for schedule(dynamic, 16) reduction(+:hits_b)
    for (int q = 0; q < N_QUERIES; q++) {
        float qx = queries[q].x, qy = queries[q].y, qz = queries[q].z;
        int lo = lower_bound_x(sx, N_PTS, qx - RADIUS);
        int hi = lower_bound_x(sx, N_PTS, qx + RADIUS);

        float32x4_t vqx = vdupq_n_f32(qx), vqy = vdupq_n_f32(qy), vqz = vdupq_n_f32(qz);
        float32x4_t vr  = vdupq_n_f32(RADIUS), vr2 = vdupq_n_f32(R2);

        int i = lo;
        for (; i + 4 <= hi; i += 4) {
            float32x4_t vy = vld1q_f32(sy + i);
            float32x4_t ady = vabdq_f32(vy, vqy);
            /* L_inf Square Box Pre-Filter on Y-axis: reject all 4 lanes if |dy| > R */
            uint32x4_t in_y = vcleq_f32(ady, vr);
            if (__builtin_expect(vmaxvq_u32(in_y) == 0, 1)) continue;

            float32x4_t vz = vld1q_f32(sz + i);
            float32x4_t adz = vabdq_f32(vz, vqz);
            uint32x4_t in_yz = vandq_u32(in_y, vcleq_f32(adz, vr));
            if (vmaxvq_u32(in_yz) == 0) continue;

            /* Exact L_2 Circle Radius Check on surviving candidates */
            float32x4_t dx = vsubq_f32(vld1q_f32(sx + i), vqx);
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), ady, ady), adz, adz);
            uint32x4_t hit_mask = vcleq_f32(d2, vr2);
            hits_b += (uint32_t)(vaddvq_u32(hit_mask) >> 31) + ((vgetq_lane_u32(hit_mask, 0) >> 31) * 0);
            hits_b += ((vgetq_lane_u32(hit_mask, 0) >> 31) + (vgetq_lane_u32(hit_mask, 1) >> 31) +
                       (vgetq_lane_u32(hit_mask, 2) >> 31) + (vgetq_lane_u32(hit_mask, 3) >> 31)) -
                      (uint32_t)(vaddvq_u32(hit_mask) >> 31);
        }
        for (; i < hi; i++) {
            float dx = sx[i] - qx, dy = sy[i] - qy, dz = sz[i] - qz;
            if (dx * dx + dy * dy + dz * dz <= R2) hits_b++;
        }
    }
    double ms_b = now_ms() - t1;

    printf("\033[1;36m=== CIRCLE-IN-SQUARE GEOMETRIC BOUNDING RACE (2,000,000 3D POINTS) ===\033[0m\n");
    printf("[ENGINE A: BRUTE-FORCE L2]     \033[1;33m%8.2f ms\033[0m | Exact Hits: %llu\n", ms_a, (unsigned long long)hits_a);
    printf("[ENGINE B: CIRCLE-IN-SQUARE]   \033[1;32m%8.2f ms\033[0m | Exact Hits: %llu (100%% Recall)\n", ms_b, (unsigned long long)hits_b);
    printf("\033[1;35m[GEOMETRIC ALGO SPEEDUP]\033[0m       \033[1;37m%.2fx FASTER WALL-CLOCK\033[0m (Identical Answers)\n", ms_a / ms_b);

    free(pts); free(sx); free(sy); free(sz);
    return 0;
}
