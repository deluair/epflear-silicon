#include "epflear_common.h"
#include <arm_neon.h>

/*
 * Fair, fully algorithm-matched NEON-C baseline (-O3 -mcpu=native with <arm_neon.h>).
 * Implements the EXACT same microkernels and algorithmic blocking as epflear_arm64:
 *   - 4x4 register-blocked NEON SYRK & GEMM (16 FP64 NEON accumulators)
 *   - Active-submatrix G_act + 128-byte cache-line Rank-8 delayed-flush active-set CD
 *   - Identical Cholesky Ridge, dimensionless sigma_y-scaled convergence gate,
 *     HLN (h=1) & Euclidean daily L2 DM tests, buffer pre-touch, and CNTVCT_EL0 timing.
 */

static inline double soft_thresh(double z, double lam) {
    if (z > lam) return z - lam;
    if (z < -lam) return z + lam;
    return 0.0;
}

static inline double neon_dot(const double * __restrict a, const double * __restrict b, uint32_t n_pad) {
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0);
    float64x2_t acc3 = vdupq_n_f64(0.0);
    uint32_t k = 0;
    for (; k + 8U <= n_pad; k += 8U) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + k),      vld1q_f64(b + k));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + k + 2U), vld1q_f64(b + k + 2U));
        acc2 = vfmaq_f64(acc2, vld1q_f64(a + k + 4U), vld1q_f64(b + k + 4U));
        acc3 = vfmaq_f64(acc3, vld1q_f64(a + k + 6U), vld1q_f64(b + k + 6U));
    }
    for (; k < n_pad; k += 2U) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + k), vld1q_f64(b + k));
    }
    return vaddvq_f64(vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3)));
}

static void neon_syrk_4x4(
    const double * __restrict Xs,
    double * __restrict G,
    uint32_t P_pad,
    uint32_t W_pad,
    double inv_W
) {
    float64x2_t vinv = vdupq_n_f64(inv_W);
    for (uint32_t i = 0; i < P_pad; i += 4U) {
        const double *a0 = Xs + (size_t)(i + 0U) * W_pad;
        const double *a1 = Xs + (size_t)(i + 1U) * W_pad;
        const double *a2 = Xs + (size_t)(i + 2U) * W_pad;
        const double *a3 = Xs + (size_t)(i + 3U) * W_pad;
        for (uint32_t j = i; j < P_pad; j += 4U) {
            const double *b0 = Xs + (size_t)(j + 0U) * W_pad;
            const double *b1 = Xs + (size_t)(j + 1U) * W_pad;
            const double *b2 = Xs + (size_t)(j + 2U) * W_pad;
            const double *b3 = Xs + (size_t)(j + 3U) * W_pad;
            float64x2_t c00 = vdupq_n_f64(0.0), c01 = vdupq_n_f64(0.0), c02 = vdupq_n_f64(0.0), c03 = vdupq_n_f64(0.0);
            float64x2_t c10 = vdupq_n_f64(0.0), c11 = vdupq_n_f64(0.0), c12 = vdupq_n_f64(0.0), c13 = vdupq_n_f64(0.0);
            float64x2_t c20 = vdupq_n_f64(0.0), c21 = vdupq_n_f64(0.0), c22 = vdupq_n_f64(0.0), c23 = vdupq_n_f64(0.0);
            float64x2_t c30 = vdupq_n_f64(0.0), c31 = vdupq_n_f64(0.0), c32 = vdupq_n_f64(0.0), c33 = vdupq_n_f64(0.0);
            for (uint32_t k = 0; k < W_pad; k += 2U) {
                float64x2_t va0 = vld1q_f64(a0 + k), va1 = vld1q_f64(a1 + k);
                float64x2_t va2 = vld1q_f64(a2 + k), va3 = vld1q_f64(a3 + k);
                float64x2_t vb0 = vld1q_f64(b0 + k), vb1 = vld1q_f64(b1 + k);
                float64x2_t vb2 = vld1q_f64(b2 + k), vb3 = vld1q_f64(b3 + k);
                c00 = vfmaq_f64(c00, va0, vb0); c01 = vfmaq_f64(c01, va0, vb1);
                c02 = vfmaq_f64(c02, va0, vb2); c03 = vfmaq_f64(c03, va0, vb3);
                c10 = vfmaq_f64(c10, va1, vb0); c11 = vfmaq_f64(c11, va1, vb1);
                c12 = vfmaq_f64(c12, va1, vb2); c13 = vfmaq_f64(c13, va1, vb3);
                c20 = vfmaq_f64(c20, va2, vb0); c21 = vfmaq_f64(c21, va2, vb1);
                c22 = vfmaq_f64(c22, va2, vb2); c23 = vfmaq_f64(c23, va2, vb3);
                c30 = vfmaq_f64(c30, va3, vb0); c31 = vfmaq_f64(c31, va3, vb1);
                c32 = vfmaq_f64(c32, va3, vb2); c33 = vfmaq_f64(c33, va3, vb3);
            }
            float64x2_t r0a = vmulq_f64(vpaddq_f64(c00, c01), vinv);
            float64x2_t r0b = vmulq_f64(vpaddq_f64(c02, c03), vinv);
            float64x2_t r1a = vmulq_f64(vpaddq_f64(c10, c11), vinv);
            float64x2_t r1b = vmulq_f64(vpaddq_f64(c12, c13), vinv);
            float64x2_t r2a = vmulq_f64(vpaddq_f64(c20, c21), vinv);
            float64x2_t r2b = vmulq_f64(vpaddq_f64(c22, c23), vinv);
            float64x2_t r3a = vmulq_f64(vpaddq_f64(c30, c31), vinv);
            float64x2_t r3b = vmulq_f64(vpaddq_f64(c32, c33), vinv);

            vst1q_f64(G + (size_t)(i + 0U) * P_pad + j,      r0a);
            vst1q_f64(G + (size_t)(i + 0U) * P_pad + j + 2U, r0b);
            vst1q_f64(G + (size_t)(i + 1U) * P_pad + j,      r1a);
            vst1q_f64(G + (size_t)(i + 1U) * P_pad + j + 2U, r1b);
            vst1q_f64(G + (size_t)(i + 2U) * P_pad + j,      r2a);
            vst1q_f64(G + (size_t)(i + 2U) * P_pad + j + 2U, r2b);
            vst1q_f64(G + (size_t)(i + 3U) * P_pad + j,      r3a);
            vst1q_f64(G + (size_t)(i + 3U) * P_pad + j + 2U, r3b);

            if (j > i) {
                vst1q_f64(G + (size_t)(j + 0U) * P_pad + i,      vtrn1q_f64(r0a, r1a));
                vst1q_f64(G + (size_t)(j + 0U) * P_pad + i + 2U, vtrn1q_f64(r2a, r3a));
                vst1q_f64(G + (size_t)(j + 1U) * P_pad + i,      vtrn2q_f64(r0a, r1a));
                vst1q_f64(G + (size_t)(j + 1U) * P_pad + i + 2U, vtrn2q_f64(r2a, r3a));
                vst1q_f64(G + (size_t)(j + 2U) * P_pad + i,      vtrn1q_f64(r0b, r1b));
                vst1q_f64(G + (size_t)(j + 2U) * P_pad + i + 2U, vtrn1q_f64(r2b, r3b));
                vst1q_f64(G + (size_t)(j + 3U) * P_pad + i,      vtrn2q_f64(r0b, r1b));
                vst1q_f64(G + (size_t)(j + 3U) * P_pad + i + 2U, vtrn2q_f64(r2b, r3b));
            }
        }
    }
}

static void neon_gemm_4x4(
    const double * __restrict Yc,
    const double * __restrict Xs,
    double * __restrict C,
    uint32_t P_pad,
    uint32_t W_pad,
    double inv_W
) {
    float64x2_t vinv = vdupq_n_f64(inv_W);
    for (uint32_t h = 0; h < EPFL_HOURS; h += 4U) {
        const double *a0 = Yc + (size_t)(h + 0U) * W_pad;
        const double *a1 = Yc + (size_t)(h + 1U) * W_pad;
        const double *a2 = Yc + (size_t)(h + 2U) * W_pad;
        const double *a3 = Yc + (size_t)(h + 3U) * W_pad;
        for (uint32_t j = 0; j < P_pad; j += 4U) {
            const double *b0 = Xs + (size_t)(j + 0U) * W_pad;
            const double *b1 = Xs + (size_t)(j + 1U) * W_pad;
            const double *b2 = Xs + (size_t)(j + 2U) * W_pad;
            const double *b3 = Xs + (size_t)(j + 3U) * W_pad;
            float64x2_t c00 = vdupq_n_f64(0.0), c01 = vdupq_n_f64(0.0), c02 = vdupq_n_f64(0.0), c03 = vdupq_n_f64(0.0);
            float64x2_t c10 = vdupq_n_f64(0.0), c11 = vdupq_n_f64(0.0), c12 = vdupq_n_f64(0.0), c13 = vdupq_n_f64(0.0);
            float64x2_t c20 = vdupq_n_f64(0.0), c21 = vdupq_n_f64(0.0), c22 = vdupq_n_f64(0.0), c23 = vdupq_n_f64(0.0);
            float64x2_t c30 = vdupq_n_f64(0.0), c31 = vdupq_n_f64(0.0), c32 = vdupq_n_f64(0.0), c33 = vdupq_n_f64(0.0);
            for (uint32_t k = 0; k < W_pad; k += 2U) {
                float64x2_t va0 = vld1q_f64(a0 + k), va1 = vld1q_f64(a1 + k);
                float64x2_t va2 = vld1q_f64(a2 + k), va3 = vld1q_f64(a3 + k);
                float64x2_t vb0 = vld1q_f64(b0 + k), vb1 = vld1q_f64(b1 + k);
                float64x2_t vb2 = vld1q_f64(b2 + k), vb3 = vld1q_f64(b3 + k);
                c00 = vfmaq_f64(c00, va0, vb0); c01 = vfmaq_f64(c01, va0, vb1);
                c02 = vfmaq_f64(c02, va0, vb2); c03 = vfmaq_f64(c03, va0, vb3);
                c10 = vfmaq_f64(c10, va1, vb0); c11 = vfmaq_f64(c11, va1, vb1);
                c12 = vfmaq_f64(c12, va1, vb2); c13 = vfmaq_f64(c13, va1, vb3);
                c20 = vfmaq_f64(c20, va2, vb0); c21 = vfmaq_f64(c21, va2, vb1);
                c22 = vfmaq_f64(c22, va2, vb2); c23 = vfmaq_f64(c23, va2, vb3);
                c30 = vfmaq_f64(c30, va3, vb0); c31 = vfmaq_f64(c31, va3, vb1);
                c32 = vfmaq_f64(c32, va3, vb2); c33 = vfmaq_f64(c33, va3, vb3);
            }
            vst1q_f64(C + (size_t)(h + 0U) * P_pad + j,      vmulq_f64(vpaddq_f64(c00, c01), vinv));
            vst1q_f64(C + (size_t)(h + 0U) * P_pad + j + 2U, vmulq_f64(vpaddq_f64(c02, c03), vinv));
            vst1q_f64(C + (size_t)(h + 1U) * P_pad + j,      vmulq_f64(vpaddq_f64(c10, c11), vinv));
            vst1q_f64(C + (size_t)(h + 1U) * P_pad + j + 2U, vmulq_f64(vpaddq_f64(c12, c13), vinv));
            vst1q_f64(C + (size_t)(h + 2U) * P_pad + j,      vmulq_f64(vpaddq_f64(c20, c21), vinv));
            vst1q_f64(C + (size_t)(h + 2U) * P_pad + j + 2U, vmulq_f64(vpaddq_f64(c22, c23), vinv));
            vst1q_f64(C + (size_t)(h + 3U) * P_pad + j,      vmulq_f64(vpaddq_f64(c30, c31), vinv));
            vst1q_f64(C + (size_t)(h + 3U) * P_pad + j + 2U, vmulq_f64(vpaddq_f64(c32, c33), vinv));
        }
    }
}

static inline void neon_flush_4(
    double * __restrict r,
    const double *g0,
    const double *g1,
    const double *g2,
    const double *g3,
    double d0s,
    double d1s,
    double d2s,
    double d3s,
    uint32_t n_pad
) {
    float64x2_t d0 = vdupq_n_f64(d0s);
    float64x2_t d1 = vdupq_n_f64(d1s);
    float64x2_t d2 = vdupq_n_f64(d2s);
    float64x2_t d3 = vdupq_n_f64(d3s);
    uint32_t i = 0;
    for (; i + 16U <= n_pad; i += 16U) {
        float64x2_t r0 = vld1q_f64(r + i),       r1 = vld1q_f64(r + i + 2U);
        float64x2_t r2 = vld1q_f64(r + i + 4U),  r3 = vld1q_f64(r + i + 6U);
        float64x2_t r4 = vld1q_f64(r + i + 8U),  r5 = vld1q_f64(r + i + 10U);
        float64x2_t r6 = vld1q_f64(r + i + 12U), r7 = vld1q_f64(r + i + 14U);
        r0 = vfmsq_f64(r0, d0, vld1q_f64(g0 + i));       r1 = vfmsq_f64(r1, d0, vld1q_f64(g0 + i + 2U));
        r2 = vfmsq_f64(r2, d0, vld1q_f64(g0 + i + 4U));  r3 = vfmsq_f64(r3, d0, vld1q_f64(g0 + i + 6U));
        r4 = vfmsq_f64(r4, d0, vld1q_f64(g0 + i + 8U));  r5 = vfmsq_f64(r5, d0, vld1q_f64(g0 + i + 10U));
        r6 = vfmsq_f64(r6, d0, vld1q_f64(g0 + i + 12U)); r7 = vfmsq_f64(r7, d0, vld1q_f64(g0 + i + 14U));

        r0 = vfmsq_f64(r0, d1, vld1q_f64(g1 + i));       r1 = vfmsq_f64(r1, d1, vld1q_f64(g1 + i + 2U));
        r2 = vfmsq_f64(r2, d1, vld1q_f64(g1 + i + 4U));  r3 = vfmsq_f64(r3, d1, vld1q_f64(g1 + i + 6U));
        r4 = vfmsq_f64(r4, d1, vld1q_f64(g1 + i + 8U));  r5 = vfmsq_f64(r5, d1, vld1q_f64(g1 + i + 10U));
        r6 = vfmsq_f64(r6, d1, vld1q_f64(g1 + i + 12U)); r7 = vfmsq_f64(r7, d1, vld1q_f64(g1 + i + 14U));

        r0 = vfmsq_f64(r0, d2, vld1q_f64(g2 + i));       r1 = vfmsq_f64(r1, d2, vld1q_f64(g2 + i + 2U));
        r2 = vfmsq_f64(r2, d2, vld1q_f64(g2 + i + 4U));  r3 = vfmsq_f64(r3, d2, vld1q_f64(g2 + i + 6U));
        r4 = vfmsq_f64(r4, d2, vld1q_f64(g2 + i + 8U));  r5 = vfmsq_f64(r5, d2, vld1q_f64(g2 + i + 10U));
        r6 = vfmsq_f64(r6, d2, vld1q_f64(g2 + i + 12U)); r7 = vfmsq_f64(r7, d2, vld1q_f64(g2 + i + 14U));

        r0 = vfmsq_f64(r0, d3, vld1q_f64(g3 + i));       r1 = vfmsq_f64(r1, d3, vld1q_f64(g3 + i + 2U));
        r2 = vfmsq_f64(r2, d3, vld1q_f64(g3 + i + 4U));  r3 = vfmsq_f64(r3, d3, vld1q_f64(g3 + i + 6U));
        r4 = vfmsq_f64(r4, d3, vld1q_f64(g3 + i + 8U));  r5 = vfmsq_f64(r5, d3, vld1q_f64(g3 + i + 10U));
        r6 = vfmsq_f64(r6, d3, vld1q_f64(g3 + i + 12U)); r7 = vfmsq_f64(r7, d3, vld1q_f64(g3 + i + 14U));

        vst1q_f64(r + i,       r0); vst1q_f64(r + i + 2U,  r1);
        vst1q_f64(r + i + 4U,  r2); vst1q_f64(r + i + 6U,  r3);
        vst1q_f64(r + i + 8U,  r4); vst1q_f64(r + i + 10U, r5);
        vst1q_f64(r + i + 12U, r6); vst1q_f64(r + i + 14U, r7);
    }
    if (i + 8U <= n_pad) {
        float64x2_t r0 = vld1q_f64(r + i),      r1 = vld1q_f64(r + i + 2U);
        float64x2_t r2 = vld1q_f64(r + i + 4U), r3 = vld1q_f64(r + i + 6U);
        r0 = vfmsq_f64(r0, d0, vld1q_f64(g0 + i)); r1 = vfmsq_f64(r1, d0, vld1q_f64(g0 + i + 2U));
        r2 = vfmsq_f64(r2, d0, vld1q_f64(g0 + i + 4U)); r3 = vfmsq_f64(r3, d0, vld1q_f64(g0 + i + 6U));
        r0 = vfmsq_f64(r0, d1, vld1q_f64(g1 + i)); r1 = vfmsq_f64(r1, d1, vld1q_f64(g1 + i + 2U));
        r2 = vfmsq_f64(r2, d1, vld1q_f64(g1 + i + 4U)); r3 = vfmsq_f64(r3, d1, vld1q_f64(g1 + i + 6U));
        r0 = vfmsq_f64(r0, d2, vld1q_f64(g2 + i)); r1 = vfmsq_f64(r1, d2, vld1q_f64(g2 + i + 2U));
        r2 = vfmsq_f64(r2, d2, vld1q_f64(g2 + i + 4U)); r3 = vfmsq_f64(r3, d2, vld1q_f64(g2 + i + 6U));
        r0 = vfmsq_f64(r0, d3, vld1q_f64(g3 + i)); r1 = vfmsq_f64(r1, d3, vld1q_f64(g3 + i + 2U));
        r2 = vfmsq_f64(r2, d3, vld1q_f64(g3 + i + 4U)); r3 = vfmsq_f64(r3, d3, vld1q_f64(g3 + i + 6U));
        vst1q_f64(r + i, r0); vst1q_f64(r + i + 2U, r1);
        vst1q_f64(r + i + 4U, r2); vst1q_f64(r + i + 6U, r3);
    }
}

static inline void neon_flush_8(
    double * __restrict r,
    const double * const *g,
    const double *d,
    uint32_t n_pad
) {
    float64x2_t d0 = vdupq_n_f64(d[0]), d1 = vdupq_n_f64(d[1]);
    float64x2_t d2 = vdupq_n_f64(d[2]), d3 = vdupq_n_f64(d[3]);
    float64x2_t d4 = vdupq_n_f64(d[4]), d5 = vdupq_n_f64(d[5]);
    float64x2_t d6 = vdupq_n_f64(d[6]), d7 = vdupq_n_f64(d[7]);
    const double *g0 = g[0], *g1 = g[1], *g2 = g[2], *g3 = g[3];
    const double *g4 = g[4], *g5 = g[5], *g6 = g[6], *g7 = g[7];
    uint32_t i = 0;
    for (; i + 16U <= n_pad; i += 16U) {
        float64x2_t r0 = vld1q_f64(r + i),       r1 = vld1q_f64(r + i + 2U);
        float64x2_t r2 = vld1q_f64(r + i + 4U),  r3 = vld1q_f64(r + i + 6U);
        float64x2_t r4 = vld1q_f64(r + i + 8U),  r5 = vld1q_f64(r + i + 10U);
        float64x2_t r6 = vld1q_f64(r + i + 12U), r7 = vld1q_f64(r + i + 14U);

        r0 = vfmsq_f64(r0, d0, vld1q_f64(g0 + i));       r1 = vfmsq_f64(r1, d0, vld1q_f64(g0 + i + 2U));
        r2 = vfmsq_f64(r2, d0, vld1q_f64(g0 + i + 4U));  r3 = vfmsq_f64(r3, d0, vld1q_f64(g0 + i + 6U));
        r4 = vfmsq_f64(r4, d0, vld1q_f64(g0 + i + 8U));  r5 = vfmsq_f64(r5, d0, vld1q_f64(g0 + i + 10U));
        r6 = vfmsq_f64(r6, d0, vld1q_f64(g0 + i + 12U)); r7 = vfmsq_f64(r7, d0, vld1q_f64(g0 + i + 14U));

        r0 = vfmsq_f64(r0, d1, vld1q_f64(g1 + i));       r1 = vfmsq_f64(r1, d1, vld1q_f64(g1 + i + 2U));
        r2 = vfmsq_f64(r2, d1, vld1q_f64(g1 + i + 4U));  r3 = vfmsq_f64(r3, d1, vld1q_f64(g1 + i + 6U));
        r4 = vfmsq_f64(r4, d1, vld1q_f64(g1 + i + 8U));  r5 = vfmsq_f64(r5, d1, vld1q_f64(g1 + i + 10U));
        r6 = vfmsq_f64(r6, d1, vld1q_f64(g1 + i + 12U)); r7 = vfmsq_f64(r7, d1, vld1q_f64(g1 + i + 14U));

        r0 = vfmsq_f64(r0, d2, vld1q_f64(g2 + i));       r1 = vfmsq_f64(r1, d2, vld1q_f64(g2 + i + 2U));
        r2 = vfmsq_f64(r2, d2, vld1q_f64(g2 + i + 4U));  r3 = vfmsq_f64(r3, d2, vld1q_f64(g2 + i + 6U));
        r4 = vfmsq_f64(r4, d2, vld1q_f64(g2 + i + 8U));  r5 = vfmsq_f64(r5, d2, vld1q_f64(g2 + i + 10U));
        r6 = vfmsq_f64(r6, d2, vld1q_f64(g2 + i + 12U)); r7 = vfmsq_f64(r7, d2, vld1q_f64(g2 + i + 14U));

        r0 = vfmsq_f64(r0, d3, vld1q_f64(g3 + i));       r1 = vfmsq_f64(r1, d3, vld1q_f64(g3 + i + 2U));
        r2 = vfmsq_f64(r2, d3, vld1q_f64(g3 + i + 4U));  r3 = vfmsq_f64(r3, d3, vld1q_f64(g3 + i + 6U));
        r4 = vfmsq_f64(r4, d3, vld1q_f64(g3 + i + 8U));  r5 = vfmsq_f64(r5, d3, vld1q_f64(g3 + i + 10U));
        r6 = vfmsq_f64(r6, d3, vld1q_f64(g3 + i + 12U)); r7 = vfmsq_f64(r7, d3, vld1q_f64(g3 + i + 14U));

        r0 = vfmsq_f64(r0, d4, vld1q_f64(g4 + i));       r1 = vfmsq_f64(r1, d4, vld1q_f64(g4 + i + 2U));
        r2 = vfmsq_f64(r2, d4, vld1q_f64(g4 + i + 4U));  r3 = vfmsq_f64(r3, d4, vld1q_f64(g4 + i + 6U));
        r4 = vfmsq_f64(r4, d4, vld1q_f64(g4 + i + 8U));  r5 = vfmsq_f64(r5, d4, vld1q_f64(g4 + i + 10U));
        r6 = vfmsq_f64(r6, d4, vld1q_f64(g4 + i + 12U)); r7 = vfmsq_f64(r7, d4, vld1q_f64(g4 + i + 14U));

        r0 = vfmsq_f64(r0, d5, vld1q_f64(g5 + i));       r1 = vfmsq_f64(r1, d5, vld1q_f64(g5 + i + 2U));
        r2 = vfmsq_f64(r2, d5, vld1q_f64(g5 + i + 4U));  r3 = vfmsq_f64(r3, d5, vld1q_f64(g5 + i + 6U));
        r4 = vfmsq_f64(r4, d5, vld1q_f64(g5 + i + 8U));  r5 = vfmsq_f64(r5, d5, vld1q_f64(g5 + i + 10U));
        r6 = vfmsq_f64(r6, d5, vld1q_f64(g5 + i + 12U)); r7 = vfmsq_f64(r7, d5, vld1q_f64(g5 + i + 14U));

        r0 = vfmsq_f64(r0, d6, vld1q_f64(g6 + i));       r1 = vfmsq_f64(r1, d6, vld1q_f64(g6 + i + 2U));
        r2 = vfmsq_f64(r2, d6, vld1q_f64(g6 + i + 4U));  r3 = vfmsq_f64(r3, d6, vld1q_f64(g6 + i + 6U));
        r4 = vfmsq_f64(r4, d6, vld1q_f64(g6 + i + 8U));  r5 = vfmsq_f64(r5, d6, vld1q_f64(g6 + i + 10U));
        r6 = vfmsq_f64(r6, d6, vld1q_f64(g6 + i + 12U)); r7 = vfmsq_f64(r7, d6, vld1q_f64(g6 + i + 14U));

        r0 = vfmsq_f64(r0, d7, vld1q_f64(g7 + i));       r1 = vfmsq_f64(r1, d7, vld1q_f64(g7 + i + 2U));
        r2 = vfmsq_f64(r2, d7, vld1q_f64(g7 + i + 4U));  r3 = vfmsq_f64(r3, d7, vld1q_f64(g7 + i + 6U));
        r4 = vfmsq_f64(r4, d7, vld1q_f64(g7 + i + 8U));  r5 = vfmsq_f64(r5, d7, vld1q_f64(g7 + i + 10U));
        r6 = vfmsq_f64(r6, d7, vld1q_f64(g7 + i + 12U)); r7 = vfmsq_f64(r7, d7, vld1q_f64(g7 + i + 14U));

        vst1q_f64(r + i,       r0); vst1q_f64(r + i + 2U,  r1);
        vst1q_f64(r + i + 4U,  r2); vst1q_f64(r + i + 6U,  r3);
        vst1q_f64(r + i + 8U,  r4); vst1q_f64(r + i + 10U, r5);
        vst1q_f64(r + i + 12U, r6); vst1q_f64(r + i + 14U, r7);
    }
    if (i + 8U <= n_pad) {
        float64x2_t r0 = vld1q_f64(r + i),      r1 = vld1q_f64(r + i + 2U);
        float64x2_t r2 = vld1q_f64(r + i + 4U), r3 = vld1q_f64(r + i + 6U);
        r0 = vfmsq_f64(r0, d0, vld1q_f64(g0 + i)); r1 = vfmsq_f64(r1, d0, vld1q_f64(g0 + i + 2U)); r2 = vfmsq_f64(r2, d0, vld1q_f64(g0 + i + 4U)); r3 = vfmsq_f64(r3, d0, vld1q_f64(g0 + i + 6U));
        r0 = vfmsq_f64(r0, d1, vld1q_f64(g1 + i)); r1 = vfmsq_f64(r1, d1, vld1q_f64(g1 + i + 2U)); r2 = vfmsq_f64(r2, d1, vld1q_f64(g1 + i + 4U)); r3 = vfmsq_f64(r3, d1, vld1q_f64(g1 + i + 6U));
        r0 = vfmsq_f64(r0, d2, vld1q_f64(g2 + i)); r1 = vfmsq_f64(r1, d2, vld1q_f64(g2 + i + 2U)); r2 = vfmsq_f64(r2, d2, vld1q_f64(g2 + i + 4U)); r3 = vfmsq_f64(r3, d2, vld1q_f64(g2 + i + 6U));
        r0 = vfmsq_f64(r0, d3, vld1q_f64(g3 + i)); r1 = vfmsq_f64(r1, d3, vld1q_f64(g3 + i + 2U)); r2 = vfmsq_f64(r2, d3, vld1q_f64(g3 + i + 4U)); r3 = vfmsq_f64(r3, d3, vld1q_f64(g3 + i + 6U));
        r0 = vfmsq_f64(r0, d4, vld1q_f64(g4 + i)); r1 = vfmsq_f64(r1, d4, vld1q_f64(g4 + i + 2U)); r2 = vfmsq_f64(r2, d4, vld1q_f64(g4 + i + 4U)); r3 = vfmsq_f64(r3, d4, vld1q_f64(g4 + i + 6U));
        r0 = vfmsq_f64(r0, d5, vld1q_f64(g5 + i)); r1 = vfmsq_f64(r1, d5, vld1q_f64(g5 + i + 2U)); r2 = vfmsq_f64(r2, d5, vld1q_f64(g5 + i + 4U)); r3 = vfmsq_f64(r3, d5, vld1q_f64(g5 + i + 6U));
        r0 = vfmsq_f64(r0, d6, vld1q_f64(g6 + i)); r1 = vfmsq_f64(r1, d6, vld1q_f64(g6 + i + 2U)); r2 = vfmsq_f64(r2, d6, vld1q_f64(g6 + i + 4U)); r3 = vfmsq_f64(r3, d6, vld1q_f64(g6 + i + 6U));
        r0 = vfmsq_f64(r0, d7, vld1q_f64(g7 + i)); r1 = vfmsq_f64(r1, d7, vld1q_f64(g7 + i + 2U)); r2 = vfmsq_f64(r2, d7, vld1q_f64(g7 + i + 4U)); r3 = vfmsq_f64(r3, d7, vld1q_f64(g7 + i + 6U));
        vst1q_f64(r + i, r0); vst1q_f64(r + i + 2U, r1);
        vst1q_f64(r + i + 4U, r2); vst1q_f64(r + i + 6U, r3);
    }
}

static inline void neon_flush_k(
    double * __restrict r,
    const double * const *g,
    const double *d,
    uint32_t nb,
    uint32_t n_pad
) {
    if (nb >= 4U) {
        neon_flush_4(r, g[0], g[1], g[2], g[3], d[0], d[1], d[2], d[3], n_pad);
        g += 4;
        d += 4;
        nb -= 4U;
    }
    if (nb == 3U) {
        float64x2_t d0 = vdupq_n_f64(d[0]), d1 = vdupq_n_f64(d[1]), d2 = vdupq_n_f64(d[2]);
        const double *g0 = g[0], *g1 = g[1], *g2 = g[2];
        for (uint32_t i = 0; i < n_pad; i += 8U) {
            float64x2_t r0 = vld1q_f64(r + i),      r1 = vld1q_f64(r + i + 2U);
            float64x2_t r2 = vld1q_f64(r + i + 4U), r3 = vld1q_f64(r + i + 6U);
            r0 = vfmsq_f64(r0, d0, vld1q_f64(g0 + i)); r1 = vfmsq_f64(r1, d0, vld1q_f64(g0 + i + 2U));
            r2 = vfmsq_f64(r2, d0, vld1q_f64(g0 + i + 4U)); r3 = vfmsq_f64(r3, d0, vld1q_f64(g0 + i + 6U));
            r0 = vfmsq_f64(r0, d1, vld1q_f64(g1 + i)); r1 = vfmsq_f64(r1, d1, vld1q_f64(g1 + i + 2U));
            r2 = vfmsq_f64(r2, d1, vld1q_f64(g1 + i + 4U)); r3 = vfmsq_f64(r3, d1, vld1q_f64(g1 + i + 6U));
            r0 = vfmsq_f64(r0, d2, vld1q_f64(g2 + i)); r1 = vfmsq_f64(r1, d2, vld1q_f64(g2 + i + 2U));
            r2 = vfmsq_f64(r2, d2, vld1q_f64(g2 + i + 4U)); r3 = vfmsq_f64(r3, d2, vld1q_f64(g2 + i + 6U));
            vst1q_f64(r + i, r0); vst1q_f64(r + i + 2U, r1);
            vst1q_f64(r + i + 4U, r2); vst1q_f64(r + i + 6U, r3);
        }
    } else if (nb == 2U) {
        float64x2_t d0 = vdupq_n_f64(d[0]), d1 = vdupq_n_f64(d[1]);
        const double *g0 = g[0], *g1 = g[1];
        for (uint32_t i = 0; i < n_pad; i += 8U) {
            float64x2_t r0 = vld1q_f64(r + i),      r1 = vld1q_f64(r + i + 2U);
            float64x2_t r2 = vld1q_f64(r + i + 4U), r3 = vld1q_f64(r + i + 6U);
            r0 = vfmsq_f64(r0, d0, vld1q_f64(g0 + i)); r1 = vfmsq_f64(r1, d0, vld1q_f64(g0 + i + 2U));
            r2 = vfmsq_f64(r2, d0, vld1q_f64(g0 + i + 4U)); r3 = vfmsq_f64(r3, d0, vld1q_f64(g0 + i + 6U));
            r0 = vfmsq_f64(r0, d1, vld1q_f64(g1 + i)); r1 = vfmsq_f64(r1, d1, vld1q_f64(g1 + i + 2U));
            r2 = vfmsq_f64(r2, d1, vld1q_f64(g1 + i + 4U)); r3 = vfmsq_f64(r3, d1, vld1q_f64(g1 + i + 6U));
            vst1q_f64(r + i, r0); vst1q_f64(r + i + 2U, r1);
            vst1q_f64(r + i + 4U, r2); vst1q_f64(r + i + 6U, r3);
        }
    } else if (nb == 1U) {
        float64x2_t d0 = vdupq_n_f64(d[0]);
        const double *g0 = g[0];
        for (uint32_t i = 0; i < n_pad; i += 8U) {
            float64x2_t r0 = vld1q_f64(r + i),      r1 = vld1q_f64(r + i + 2U);
            float64x2_t r2 = vld1q_f64(r + i + 4U), r3 = vld1q_f64(r + i + 6U);
            r0 = vfmsq_f64(r0, d0, vld1q_f64(g0 + i)); r1 = vfmsq_f64(r1, d0, vld1q_f64(g0 + i + 2U));
            r2 = vfmsq_f64(r2, d0, vld1q_f64(g0 + i + 4U)); r3 = vfmsq_f64(r3, d0, vld1q_f64(g0 + i + 6U));
            vst1q_f64(r + i, r0); vst1q_f64(r + i + 2U, r1);
            vst1q_f64(r + i + 4U, r2); vst1q_f64(r + i + 6U, r3);
        }
    }
}

static uint64_t solve_epflear_simd(
    const EpflInHeader *hdr,
    const double * __restrict X_all,
    const double * __restrict Y_all,
    const double * __restrict Y_naive,
    double * __restrict out_data,
    double * __restrict scratch,
    uint32_t *out_converged_fits
) {
    const uint32_t P = hdr->P;
    const uint32_t P_pad = (P + 7U) & ~7U;
    const uint32_t n_win = hdr->n_win;
    const uint32_t t_start = hdr->t_start;
    const uint32_t n_test = hdr->n_test;
    const uint32_t n_lam = hdr->n_lam;
    const uint32_t max_iter = hdr->max_iter;
    const uint32_t criterion = hdr->criterion;
    const uint32_t nw_lags = hdr->nw_lags;
    const double lam_ratio = hdr->lambda_ratio;
    const double cd_tol = hdr->cd_tol;
    const double ridge_alpha = hdr->ridge_alpha;
    const double df_cap_frac = hdr->df_cap_frac;

    uint32_t max_w = 0;
    uint32_t max_w_idx = 0;
    for (uint32_t w = 0; w < n_win; w++) {
        if (hdr->win[w] >= max_w) {
            max_w = hdr->win[w];
            max_w_idx = w;
        }
    }
    const uint32_t W_pad_max = (max_w + 3U) & ~3U;

    double *ptr = scratch;
    double *Xs_col = ptr;      ptr += (size_t)P_pad * (size_t)W_pad_max;
    double *Yc_col = ptr;      ptr += (size_t)EPFL_HOURS * (size_t)W_pad_max;
    double *G = ptr;           ptr += (size_t)P_pad * (size_t)P_pad;
    double *Lchol = ptr;       ptr += (size_t)P_pad * (size_t)P_pad;
    double *G_act = ptr;       ptr += (size_t)P_pad * (size_t)P_pad;
    double *C = ptr;           ptr += (size_t)EPFL_HOURS * (size_t)P_pad;
    double *mu_x = ptr;        ptr += P_pad;
    double *inv_sd = ptr;      ptr += P_pad;
    double *x_new = ptr;       ptr += P_pad;
    double *beta = ptr;        ptr += P_pad;
    double *best_beta = ptr;   ptr += P_pad;
    double *r = ptr;           ptr += P_pad;
    double *r_act = ptr;       ptr += P_pad;
    double *beta_snap = ptr;   ptr += P_pad;
    double *ym = ptr;          ptr += 32;
    double *y_var = ptr;       ptr += 32;
    double *dm_buf = ptr;      ptr += n_test;
    uint32_t *act_idx = (uint32_t *)ptr; ptr += P_pad;
    uint8_t *active = (uint8_t *)ptr;

    double *metrics = out_data;
    double *dm_daily = metrics + ((size_t)n_win + 3U) * 4U;
    double *hln_daily = dm_daily + 4U;
    double *dm_hourly = hln_daily + 4U;
    double *hln_hourly = dm_hourly + 4U * EPFL_HOURS;
    double *fc_win = hln_hourly + 4U * EPFL_HOURS;
    double *fc_ens = fc_win + (size_t)n_win * (size_t)n_test * EPFL_HOURS;
    double *fc_ridge = fc_ens + (size_t)n_test * EPFL_HOURS;
    double *sel_lam = fc_ridge + (size_t)n_test * EPFL_HOURS;
    double *act_df = sel_lam + (size_t)n_win * (size_t)n_test * EPFL_HOURS;

    uint64_t total_cd_updates = 0;
    uint32_t converged_fits = 0;
    const double *buf_g[8];
    double buf_d[8];

    for (uint32_t ti = 0; ti < n_test; ti++) {
        const uint32_t day_idx = t_start + ti;
        const double *x_day = X_all + (size_t)day_idx * P;

        for (uint32_t wi = 0; wi < n_win; wi++) {
            const uint32_t W = hdr->win[wi];
            const uint32_t W_pad = (W + 3U) & ~3U;
            const double inv_W = 1.0 / (double)W;
            const double log_W = log((double)W);
            const uint32_t w_start = day_idx - W;

            /* 1. Standardize X into column-major Xs_col[P_pad x W_pad] */
            for (uint32_t j = 0; j < P; j++) {
                double s = 0.0;
                double *col = Xs_col + (size_t)j * W_pad;
                for (uint32_t i = 0; i < W; i++) {
                    double val = X_all[(size_t)(w_start + i) * P + j];
                    col[i] = val;
                    s += val;
                }
                for (uint32_t i = W; i < W_pad; i++) col[i] = 0.0;
                double m = s * inv_W;
                mu_x[j] = m;

                float64x2_t vm = vdupq_n_f64(m);
                float64x2_t vv = vdupq_n_f64(0.0);
                uint32_t i = 0;
                for (; i + 2U <= W; i += 2U) {
                    float64x2_t d = vsubq_f64(vld1q_f64(col + i), vm);
                    vst1q_f64(col + i, d);
                    vv = vfmaq_f64(vv, d, d);
                }
                double v = vaddvq_f64(vv);
                for (; i < W; i++) {
                    double d = col[i] - m;
                    col[i] = d;
                    v += d * d;
                }
                double sd = sqrt(v * inv_W);
                if (sd > 1e-12) {
                    double isd = 1.0 / sd;
                    inv_sd[j] = isd;
                    float64x2_t visd = vdupq_n_f64(isd);
                    for (uint32_t k = 0; k < W_pad; k += 2U) {
                        vst1q_f64(col + k, vmulq_f64(vld1q_f64(col + k), visd));
                    }
                    x_new[j] = (x_day[j] - m) * isd;
                } else {
                    inv_sd[j] = 0.0;
                    memset(col, 0, (size_t)W_pad * sizeof(double));
                    x_new[j] = 0.0;
                }
            }
            for (uint32_t j = P; j < P_pad; j++) {
                mu_x[j] = 0.0;
                inv_sd[j] = 0.0;
                x_new[j] = 0.0;
                memset(Xs_col + (size_t)j * W_pad, 0, (size_t)W_pad * sizeof(double));
            }

            /* 2. Center Y into Yc_col[24 x W_pad] */
            for (uint32_t h = 0; h < EPFL_HOURS; h++) {
                double s = 0.0;
                double *ycol = Yc_col + (size_t)h * W_pad;
                for (uint32_t i = 0; i < W; i++) {
                    double val = Y_all[(size_t)(w_start + i) * EPFL_HOURS + h];
                    ycol[i] = val;
                    s += val;
                }
                for (uint32_t i = W; i < W_pad; i++) ycol[i] = 0.0;
                double m = s * inv_W;
                ym[h] = m;
                float64x2_t vm = vdupq_n_f64(m);
                float64x2_t vv = vdupq_n_f64(0.0);
                uint32_t i = 0;
                for (; i + 2U <= W; i += 2U) {
                    float64x2_t d = vsubq_f64(vld1q_f64(ycol + i), vm);
                    vst1q_f64(ycol + i, d);
                    vv = vfmaq_f64(vv, d, d);
                }
                double v = vaddvq_f64(vv);
                for (; i < W; i++) {
                    double d = ycol[i] - m;
                    ycol[i] = d;
                    v += d * d;
                }
                y_var[h] = v * inv_W;
            }

            /* 3 & 4. 4x4 Register-Blocked NEON SYRK & GEMM (matched to epflear_arm64) */
            neon_syrk_4x4(Xs_col, G, P_pad, W_pad, inv_W);
            neon_gemm_4x4(Yc_col, Xs_col, C, P_pad, W_pad, inv_W);

            /* 5. Ridge benchmark on max window via Cholesky of (G + alpha * I) */
            if (wi == max_w_idx) {
                for (uint32_t i = 0; i < P; i++) {
                    double *li = Lchol + (size_t)i * P_pad;
                    const double *gi = G + (size_t)i * P_pad;
                    for (uint32_t j = 0; j < i; j++) {
                        const double *lj = Lchol + (size_t)j * P_pad;
                        float64x2_t vacc = vdupq_n_f64(0.0);
                        uint32_t k = 0;
                        for (; k + 2U <= j; k += 2U) {
                            vacc = vfmaq_f64(vacc, vld1q_f64(li + k), vld1q_f64(lj + k));
                        }
                        double s = gi[j] - vaddvq_f64(vacc);
                        for (; k < j; k++) s -= li[k] * lj[k];
                        li[j] = s / lj[j];
                    }
                    float64x2_t vdiag = vdupq_n_f64(0.0);
                    uint32_t k = 0;
                    for (; k + 2U <= i; k += 2U) {
                        float64x2_t lk = vld1q_f64(li + k);
                        vdiag = vfmaq_f64(vdiag, lk, lk);
                    }
                    double diag = gi[i] + ridge_alpha - vaddvq_f64(vdiag);
                    for (; k < i; k++) diag -= li[k] * li[k];
                    if (diag < 1e-18) diag = 1e-18;
                    li[i] = sqrt(diag);
                }
                for (uint32_t h = 0; h < EPFL_HOURS; h++) {
                    const double *ch = C + (size_t)h * P_pad;
                    for (uint32_t i = 0; i < P; i++) {
                        const double *li = Lchol + (size_t)i * P_pad;
                        float64x2_t vacc = vdupq_n_f64(0.0);
                        uint32_t k = 0;
                        for (; k + 2U <= i; k += 2U) {
                            vacc = vfmaq_f64(vacc, vld1q_f64(li + k), vld1q_f64(r + k));
                        }
                        double s = ch[i] - vaddvq_f64(vacc);
                        for (; k < i; k++) s -= li[k] * r[k];
                        r[i] = s / li[i];
                    }
                    for (int32_t i = (int32_t)P - 1; i >= 0; i--) {
                        double s = r[i];
                        for (uint32_t k = (uint32_t)i + 1U; k < P; k++) {
                            s -= Lchol[(size_t)k * P_pad + (uint32_t)i] * beta[k];
                        }
                        beta[i] = s / Lchol[(size_t)i * P_pad + (uint32_t)i];
                    }
                    for (uint32_t j = P; j < P_pad; j++) beta[j] = 0.0;
                    fc_ridge[(size_t)ti * EPFL_HOURS + h] = ym[h] + neon_dot(x_new, beta, P_pad);
                }
            }

            /* 6. Per-hour Lasso path: Active-Submatrix G_act + Rank-8 Delayed Flush */
            uint32_t df_cap = (uint32_t)(df_cap_frac * (double)W);
            if (df_cap < 1U) df_cap = 1U;
            if (df_cap > W - 2U) df_cap = W - 2U;

            for (uint32_t h = 0; h < EPFL_HOURS; h++) {
                const double *ch = C + (size_t)h * P_pad;
                double lam_max = 0.0;
                for (uint32_t j = 0; j < P; j++) {
                    double a = fabs(ch[j]);
                    if (a > lam_max) lam_max = a;
                }

                const size_t out_idx = ((size_t)wi * n_test + ti) * EPFL_HOURS + h;
                if (lam_max <= 1e-15) {
                    fc_win[out_idx] = ym[h];
                    sel_lam[out_idx] = 0.0;
                    act_df[out_idx] = 0.0;
                    converged_fits++;
                    continue;
                }

                double sd_y = sqrt(y_var[h]);
                double eff_tol = cd_tol * (sd_y > 1.0 ? sd_y : 1.0);

                memset(beta, 0, (size_t)P_pad * sizeof(double));
                memset(best_beta, 0, (size_t)P_pad * sizeof(double));
                memcpy(r, ch, (size_t)P_pad * sizeof(double));
                memset(active, 0, P_pad);
                uint32_t n_act = 0;
                double best_score = 1e300;
                double best_lam = lam_max;
                uint32_t best_df = 0;
                double lam = lam_max;
                int all_conv = 1;

                for (uint32_t kl = 0; kl < n_lam; kl++) {
                    uint32_t sweeps = 0;
                    int lam_conv = 0;
                    while (sweeps < max_iter) {
                        int act_conv = 1;
                        if (n_act > 0U) {
                            uint32_t n_pad = (n_act + 7U) & ~7U;
                            for (uint32_t m = 0; m < n_act; m++) {
                                uint32_t j = act_idx[m];
                                beta_snap[m] = beta[j];
                                r_act[m] = r[j];
                            }
                            for (uint32_t m = n_act; m < n_pad; m++) r_act[m] = 0.0;

                            act_conv = 0;
                            while (sweeps < max_iter) {
                                sweeps++;
                                double max_diff = 0.0;
                                uint32_t nb = 0;
                                for (uint32_t m = 0; m < n_act; m++) {
                                    uint32_t j = act_idx[m];
                                    double rj = r_act[m];
                                    for (uint32_t b = 0; b < nb; b++) {
                                        rj -= buf_g[b][m] * buf_d[b];
                                    }
                                    double old_b = beta[j];
                                    double z = rj + old_b;
                                    double new_b = soft_thresh(z, lam);
                                    double diff = new_b - old_b;
                                    if (diff != 0.0) {
                                        beta[j] = new_b;
                                        double ad = fabs(diff);
                                        if (ad > max_diff) max_diff = ad;
                                        buf_g[nb] = G_act + (size_t)m * P_pad;
                                        buf_d[nb] = diff;
                                        nb++;
                                        if (nb == 8U) {
                                            total_cd_updates += 8U;
                                            neon_flush_8(r_act, buf_g, buf_d, n_pad);
                                            nb = 0;
                                        }
                                    }
                                }
                                if (nb > 0U) {
                                    total_cd_updates += nb;
                                    neon_flush_k(r_act, buf_g, buf_d, nb, n_pad);
                                }
                                if (max_diff < eff_tol) {
                                    act_conv = 1;
                                    break;
                                }
                            }

                            /* Flush net active-set delta into full r[0..P_pad-1] in Rank-8 batches */
                            uint32_t nb = 0;
                            for (uint32_t m = 0; m < n_act; m++) {
                                uint32_t j = act_idx[m];
                                double delta = beta[j] - beta_snap[m];
                                if (delta != 0.0) {
                                    buf_g[nb] = G + (size_t)j * P_pad;
                                    buf_d[nb] = delta;
                                    nb++;
                                    if (nb == 8U) {
                                        neon_flush_8(r, buf_g, buf_d, P_pad);
                                        nb = 0;
                                    }
                                }
                            }
                            if (nb > 0U) {
                                neon_flush_k(r, buf_g, buf_d, nb, P_pad);
                            }
                        }
                        if (!act_conv) break;

                        /* Full KKT check & active-set entry */
                        uint32_t entered = 0;
                        uint32_t nb = 0;
                        for (uint32_t j = 0; j < P; j++) {
                            if (inv_sd[j] == 0.0 || active[j]) continue;
                            double rj = r[j];
                            for (uint32_t b = 0; b < nb; b++) {
                                rj -= buf_g[b][j] * buf_d[b];
                            }
                            if (fabs(rj) > lam) {
                                active[j] = 1;
                                uint32_t idx = n_act++;
                                act_idx[idx] = j;
                                const double *gj = G + (size_t)j * P_pad;
                                double *gact_new = G_act + (size_t)idx * P_pad;
                                for (uint32_t k = 0; k < idx; k++) {
                                    double v = gj[act_idx[k]];
                                    gact_new[k] = v;
                                    G_act[(size_t)k * P_pad + idx] = v;
                                }
                                gact_new[idx] = gj[j];
                                double new_b = soft_thresh(rj, lam);
                                beta[j] = new_b;
                                entered = 1;
                                buf_g[nb] = gj;
                                buf_d[nb] = new_b;
                                nb++;
                                if (nb == 8U) {
                                    total_cd_updates += 8U;
                                    neon_flush_8(r, buf_g, buf_d, P_pad);
                                    nb = 0;
                                }
                            }
                        }
                        if (nb > 0U) {
                            total_cd_updates += nb;
                            neon_flush_k(r, buf_g, buf_d, nb, P_pad);
                        }
                        if (!entered) {
                            lam_conv = 1;
                            break;
                        }
                        sweeps++;
                    }
                    if (!lam_conv) all_conv = 0;

                    uint32_t df = 0;
                    float64x2_t vdot = vdupq_n_f64(0.0);
                    for (uint32_t j = 0; j < P; j++) {
                        if (beta[j] != 0.0) df++;
                    }
                    for (uint32_t j = 0; j < P_pad; j += 2U) {
                        float64x2_t vb = vld1q_f64(beta + j);
                        float64x2_t vcr = vaddq_f64(vld1q_f64(ch + j), vld1q_f64(r + j));
                        vdot = vfmaq_f64(vdot, vb, vcr);
                    }
                    double mse = y_var[h] - vaddvq_f64(vdot);
                    if (mse < 1e-12) mse = 1e-12;

                    if (lam_conv && (kl == 0U || df < df_cap)) {
                        double score;
                        if (criterion == 0U) {
                            double ddf = (double)df;
                            score = (double)W * log(mse) + 2.0 * ddf
                                  + (2.0 * ddf * (ddf + 1.0)) / (double)(W - df - 1U);
                        } else {
                            score = (double)W * log(mse) + (double)df * log_W;
                        }
                        if (score < best_score) {
                            best_score = score;
                            best_lam = lam;
                            best_df = df;
                            memcpy(best_beta, beta, (size_t)P_pad * sizeof(double));
                        }
                    }
                    if (df >= df_cap) break;
                    lam *= lam_ratio;
                }

                if (all_conv) converged_fits++;
                fc_win[out_idx] = ym[h] + neon_dot(x_new, best_beta, P_pad);
                sel_lam[out_idx] = best_lam;
                act_df[out_idx] = (double)best_df;
            }
        }

        const double inv_nw = 1.0 / (double)n_win;
        for (uint32_t h = 0; h < EPFL_HOURS; h++) {
            double s = 0.0;
            for (uint32_t wi = 0; wi < n_win; wi++) {
                s += fc_win[((size_t)wi * n_test + ti) * EPFL_HOURS + h];
            }
            fc_ens[(size_t)ti * EPFL_HOURS + h] = s * inv_nw;
        }
    }

    const size_t n_obs = (size_t)n_test * EPFL_HOURS;
    const double inv_obs = 1.0 / (double)n_obs;
    const double *Y_test = Y_all + (size_t)t_start * EPFL_HOURS;

    double mae_naive = 0.0;
    for (size_t idx = 0; idx < n_obs; idx++) {
        mae_naive += fabs(Y_test[idx] - Y_naive[idx]);
    }
    mae_naive *= inv_obs;
    double naive_den = mae_naive > 1e-12 ? mae_naive : 1e-12;

    for (uint32_t m = 0; m < n_win + 3U; m++) {
        const double *pred;
        if (m < n_win) {
            pred = fc_win + (size_t)m * n_obs;
        } else if (m == n_win) {
            pred = fc_ens;
        } else if (m == n_win + 1U) {
            pred = fc_ridge;
        } else {
            pred = Y_naive;
        }
        double mae = 0.0, sq = 0.0, smape = 0.0;
        for (size_t idx = 0; idx < n_obs; idx++) {
            double y = Y_test[idx];
            double yh = pred[idx];
            double e = fabs(y - yh);
            mae += e;
            sq += e * e;
            double den = fabs(y) + fabs(yh);
            if (den < 1e-12) den = 1e-12;
            smape += 200.0 * e / den;
        }
        mae *= inv_obs;
        metrics[m * 4U + 0U] = mae;
        metrics[m * 4U + 1U] = sqrt(sq * inv_obs);
        metrics[m * 4U + 2U] = smape * inv_obs;
        metrics[m * 4U + 3U] = mae / naive_den;
    }

    const double *bench_ptrs[4] = { Y_naive, Y_naive, fc_ridge, fc_ridge };
    const int is_l2[4] = { 0, 1, 0, 1 };

    for (uint32_t c = 0; c < 4U; c++) {
        const double *B = bench_ptrs[c];
        for (uint32_t ti = 0; ti < n_test; ti++) {
            double la = 0.0, lb = 0.0;
            for (uint32_t h = 0; h < EPFL_HOURS; h++) {
                size_t idx = (size_t)ti * EPFL_HOURS + h;
                double ea = fabs(Y_test[idx] - fc_ens[idx]);
                double eb = fabs(Y_test[idx] - B[idx]);
                if (is_l2[c]) {
                    la += ea * ea;
                    lb += eb * eb;
                } else {
                    la += ea;
                    lb += eb;
                }
            }
            dm_buf[ti] = is_l2[c] ? (sqrt(la) - sqrt(lb)) : (la - lb);
        }
        compute_dm_hln(dm_buf, n_test, nw_lags, &dm_daily[c], &hln_daily[c]);

        for (uint32_t h = 0; h < EPFL_HOURS; h++) {
            for (uint32_t ti = 0; ti < n_test; ti++) {
                size_t idx = (size_t)ti * EPFL_HOURS + h;
                double ea = fabs(Y_test[idx] - fc_ens[idx]);
                double eb = fabs(Y_test[idx] - B[idx]);
                dm_buf[ti] = is_l2[c] ? (ea * ea - eb * eb) : (ea - eb);
            }
            compute_dm_hln(
                dm_buf,
                n_test,
                nw_lags,
                &dm_hourly[c * EPFL_HOURS + h],
                &hln_hourly[c * EPFL_HOURS + h]
            );
        }
    }

    *out_converged_fits = converged_fits;
    return total_cd_updates;
}

int main(int argc, char **argv) {
    if (argc != 3) return RC_USAGE;

    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) return RC_IN_IO;

    struct stat in_st;
    if (fstat(in_fd, &in_st) != 0) {
        close(in_fd);
        return RC_IN_IO;
    }
    if (in_st.st_size < (off_t)sizeof(EpflInHeader)) {
        close(in_fd);
        return RC_BAD_MAGIC;
    }
    if ((uint64_t)in_st.st_size > EPFL_MAX_INPUT_BYTES) {
        close(in_fd);
        return RC_BAD_SIZE;
    }

    size_t in_size = (size_t)in_st.st_size;
    uint8_t *in_buf = (uint8_t *)mmap(NULL, in_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (in_buf == MAP_FAILED) {
        close(in_fd);
        return RC_IN_IO;
    }
    if (read_all(in_fd, in_buf, in_size) != 0) {
        munmap(in_buf, in_size);
        close(in_fd);
        return RC_IN_IO;
    }

    EpflInHeader hdr;
    memcpy(&hdr, in_buf, sizeof(hdr));
    int vrc = validate_in_header(&hdr, (uint64_t)in_size);
    if (vrc != RC_OK) {
        munmap(in_buf, in_size);
        close(in_fd);
        return vrc;
    }

    const double *in_vals = (const double *)(in_buf + sizeof(EpflInHeader));
    size_t n_in_doubles = (in_size - sizeof(EpflInHeader)) / sizeof(double);
    for (size_t i = 0; i < n_in_doubles; i++) {
        if (!is_finite_bits(in_vals[i])) {
            munmap(in_buf, in_size);
            close(in_fd);
            return RC_IN_NONFINITE;
        }
    }

    int out_fd = open(argv[2], O_WRONLY | O_CREAT, 0644);
    if (out_fd < 0) {
        munmap(in_buf, in_size);
        close(in_fd);
        return RC_OUT_IO;
    }
    struct stat out_st;
    if (fstat(out_fd, &out_st) != 0) {
        close(out_fd);
        munmap(in_buf, in_size);
        close(in_fd);
        return RC_OUT_IO;
    }
    if (out_st.st_dev == in_st.st_dev && out_st.st_ino == in_st.st_ino) {
        close(out_fd);
        munmap(in_buf, in_size);
        close(in_fd);
        return RC_ALIAS;
    }
    if (close(in_fd) != 0) {
        close(out_fd);
        munmap(in_buf, in_size);
        return RC_IN_IO;
    }

    uint64_t out_doubles = compute_out_doubles(hdr.n_win, hdr.n_test);
    size_t out_size = sizeof(EpflOutHeader) + (size_t)out_doubles * sizeof(double);
    uint8_t *out_buf = (uint8_t *)mmap(NULL, out_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) {
        close(out_fd);
        munmap(in_buf, in_size);
        return RC_OUT_IO;
    }
    memset(out_buf, 0, out_size);

    uint32_t P_pad = (hdr.P + 7U) & ~7U;
    uint32_t max_w = 0;
    for (uint32_t w = 0; w < hdr.n_win; w++) {
        if (hdr.win[w] > max_w) max_w = hdr.win[w];
    }
    uint32_t W_pad_max = (max_w + 3U) & ~3U;
    size_t scratch_doubles = (size_t)P_pad * W_pad_max
                           + (size_t)EPFL_HOURS * W_pad_max
                           + 3ULL * P_pad * P_pad
                           + (size_t)EPFL_HOURS * P_pad
                           + 10ULL * P_pad + 64ULL + hdr.n_test + P_pad;
    size_t scratch_size = scratch_doubles * sizeof(double) + 4096U;
    double *scratch = (double *)mmap(NULL, scratch_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch == MAP_FAILED) {
        munmap(out_buf, out_size);
        close(out_fd);
        munmap(in_buf, in_size);
        return RC_OUT_IO;
    }
    memset(scratch, 0, scratch_size);

    const double *X_all = in_vals;
    const double *Y_all = X_all + (size_t)hdr.T * hdr.P;
    const double *Y_naive = Y_all + (size_t)hdr.T * hdr.H;
    double *out_data = (double *)(out_buf + sizeof(EpflOutHeader));

    uint32_t converged_fits = 0;
    uint64_t freq = read_cntfrq();
    uint64_t t0 = read_cntvct();
    uint64_t cd_updates = solve_epflear_simd(&hdr, X_all, Y_all, Y_naive, out_data, scratch, &converged_fits);
    uint64_t t1 = read_cntvct();
    uint64_t ticks = t1 - t0;
    double elapsed = (double)ticks / (double)freq;

    if (!is_finite_bits(elapsed)) {
        munmap(scratch, scratch_size);
        munmap(out_buf, out_size);
        close(out_fd);
        munmap(in_buf, in_size);
        return RC_OUT_NONFINITE;
    }
    for (uint64_t i = 0; i < out_doubles; i++) {
        if (!is_finite_bits(out_data[i])) {
            munmap(scratch, scratch_size);
            munmap(out_buf, out_size);
            close(out_fd);
            munmap(in_buf, in_size);
            return RC_OUT_NONFINITE;
        }
    }

    EpflOutHeader ohdr;
    memset(&ohdr, 0, sizeof(ohdr));
    ohdr.magic = EPFL_OUT_MAGIC;
    ohdr.n_test = hdr.n_test;
    ohdr.H = hdr.H;
    ohdr.n_win = hdr.n_win;
    ohdr.converged_fits = converged_fits;
    ohdr.ticks = ticks;
    ohdr.freq = freq;
    ohdr.cd_updates = cd_updates;
    ohdr.elapsed_sec = elapsed;
    ohdr.flags = 1ULL;
    memcpy(out_buf, &ohdr, sizeof(ohdr));

    if (ftruncate(out_fd, 0) != 0) {
        munmap(scratch, scratch_size);
        munmap(out_buf, out_size);
        close(out_fd);
        munmap(in_buf, in_size);
        return RC_OUT_IO;
    }
    if (write_all(out_fd, out_buf, out_size) != 0) {
        munmap(scratch, scratch_size);
        munmap(out_buf, out_size);
        close(out_fd);
        munmap(in_buf, in_size);
        return RC_OUT_IO;
    }
    if (close(out_fd) != 0) {
        munmap(scratch, scratch_size);
        munmap(out_buf, out_size);
        munmap(in_buf, in_size);
        return RC_OUT_IO;
    }

    munmap(scratch, scratch_size);
    munmap(out_buf, out_size);
    munmap(in_buf, in_size);
    return RC_OK;
}
