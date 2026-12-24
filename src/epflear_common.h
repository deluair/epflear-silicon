#ifndef EPFLEAR_COMMON_H
#define EPFLEAR_COMMON_H

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define EPFL_IN_MAGIC  0x003130764C465045ULL /* "EPFLv01\0" */
#define EPFL_OUT_MAGIC 0x003130764F465045ULL /* "EPFOv01\0" */

#define EPFL_MAX_T 4096U
#define EPFL_MIN_T 16U
#define EPFL_HOURS 24U
#define EPFL_MAX_P 512U
#define EPFL_MAX_WIN 4U
#define EPFL_MIN_WIN 14U
#define EPFL_MAX_LAM 100U
#define EPFL_MAX_ITER 2000U
#define EPFL_MAX_NWLAGS 20U
#define EPFL_MAX_INPUT_BYTES (256ULL * 1024ULL * 1024ULL)

/* Exact exit codes shared across epflear_c, epflear_c_simd, and epflear_arm64 */
#define RC_OK               0
#define RC_USAGE            1
#define RC_IN_IO            2
#define RC_BAD_MAGIC        3
#define RC_BAD_DIMS         4
#define RC_BAD_SIZE         5
#define RC_IN_NONFINITE     6
#define RC_ALIAS            7
#define RC_OUT_IO           8
#define RC_OUT_NONFINITE    9

typedef struct {
    uint64_t magic;
    uint32_t T;
    uint32_t H;
    uint32_t P;
    uint32_t n_win;
    uint32_t win[4];
    uint32_t t_start;
    uint32_t n_test;
    uint32_t n_lam;
    uint32_t max_iter;
    uint32_t criterion;   /* 0 = AICc, 1 = BIC */
    uint32_t nw_lags;
    double lambda_ratio;
    double cd_tol;
    double ridge_alpha;
    double df_cap_frac;
} EpflInHeader; /* 96 bytes */

typedef struct {
    uint64_t magic;
    uint32_t n_test;
    uint32_t H;
    uint32_t n_win;
    uint32_t converged_fits;
    uint64_t ticks;
    uint64_t freq;
    uint64_t cd_updates;
    double elapsed_sec;
    uint64_t flags;
} EpflOutHeader; /* 64 bytes */

_Static_assert(sizeof(EpflInHeader) == 96, "EpflInHeader must be 96 bytes");
_Static_assert(sizeof(EpflOutHeader) == 64, "EpflOutHeader must be 64 bytes");

static inline int is_finite_bits(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static inline uint64_t compute_expected_in_bytes(const EpflInHeader *hdr) {
    uint64_t tp = (uint64_t)hdr->T * (uint64_t)hdr->P;
    uint64_t th = (uint64_t)hdr->T * (uint64_t)hdr->H;
    uint64_t nh = (uint64_t)hdr->n_test * (uint64_t)hdr->H;
    return sizeof(EpflInHeader) + (tp + th + nh) * sizeof(double);
}

static inline uint64_t compute_out_doubles(uint32_t n_win, uint32_t n_test) {
    uint64_t m_cnt = ((uint64_t)n_win + 3ULL) * 4ULL;
    uint64_t dm_cnt = 8ULL + 192ULL;
    uint64_t fc_cnt = (3ULL * (uint64_t)n_win + 2ULL) * (uint64_t)n_test * (uint64_t)EPFL_HOURS;
    return m_cnt + dm_cnt + fc_cnt;
}

static inline int validate_in_header(const EpflInHeader *h, uint64_t file_size) {
    if (h->magic != EPFL_IN_MAGIC) return RC_BAD_MAGIC;
    if (h->T < EPFL_MIN_T || h->T > EPFL_MAX_T) return RC_BAD_DIMS;
    if (h->H != EPFL_HOURS) return RC_BAD_DIMS;
    if (h->P < 1U || h->P > EPFL_MAX_P) return RC_BAD_DIMS;
    if (h->n_win < 1U || h->n_win > EPFL_MAX_WIN) return RC_BAD_DIMS;
    if (h->t_start >= h->T) return RC_BAD_DIMS;
    if (h->n_test < 2U || h->n_test > h->T - h->t_start) return RC_BAD_DIMS;
    for (uint32_t w = 0; w < h->n_win; w++) {
        if (h->win[w] < EPFL_MIN_WIN || h->win[w] > h->t_start) return RC_BAD_DIMS;
    }
    if (h->n_lam < 2U || h->n_lam > EPFL_MAX_LAM) return RC_BAD_DIMS;
    if (h->max_iter < 1U || h->max_iter > EPFL_MAX_ITER) return RC_BAD_DIMS;
    if (h->criterion > 1U) return RC_BAD_DIMS;
    if (h->nw_lags > EPFL_MAX_NWLAGS || h->nw_lags >= h->n_test) return RC_BAD_DIMS;
    if (!is_finite_bits(h->lambda_ratio) || h->lambda_ratio <= 0.0 || h->lambda_ratio >= 1.0) return RC_BAD_DIMS;
    if (!is_finite_bits(h->cd_tol) || h->cd_tol <= 0.0) return RC_BAD_DIMS;
    if (!is_finite_bits(h->ridge_alpha) || h->ridge_alpha <= 0.0) return RC_BAD_DIMS;
    if (!is_finite_bits(h->df_cap_frac) || h->df_cap_frac <= 0.0 || h->df_cap_frac >= 1.0) return RC_BAD_DIMS;
    if (file_size != compute_expected_in_bytes(h)) return RC_BAD_SIZE;
    return RC_OK;
}

static inline int read_all(int fd, uint8_t *buf, size_t nbytes) {
    size_t off = 0;
    while (off < nbytes) {
        ssize_t r = read(fd, buf + off, nbytes - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        off += (size_t)r;
    }
    return 0;
}

static inline int write_all(int fd, const uint8_t *buf, size_t nbytes) {
    size_t off = 0;
    while (off < nbytes) {
        ssize_t w = write(fd, buf + off, nbytes - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        off += (size_t)w;
    }
    return 0;
}

static inline void compute_dm_hln(
    const double *d,
    uint32_t n,
    uint32_t nw_lags,
    double *out_dm,
    double *out_hln
) {
    double inv_n = 1.0 / (double)n;
    double mean = 0.0;
    for (uint32_t i = 0; i < n; i++) mean += d[i];
    mean *= inv_n;

    double g0 = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double e = d[i] - mean;
        g0 += e * e;
    }
    g0 *= inv_n;

    double var_nw = g0;
    for (uint32_t k = 1; k <= nw_lags; k++) {
        double gk = 0.0;
        for (uint32_t i = k; i < n; i++) {
            gk += (d[i] - mean) * (d[i - k] - mean);
        }
        gk *= inv_n;
        double wt = 1.0 - (double)k / (double)(nw_lags + 1U);
        var_nw += 2.0 * wt * gk;
    }
    if (var_nw < 1e-30) var_nw = 1e-30;
    double se = sqrt(var_nw * inv_n);
    double dm = mean / se;

    /* Harvey-Leybourne-Newbold (1997) finite-sample adjustment for day-ahead horizon h = 1,
     * retaining Bartlett Newey-West HAC lag L = nw_lags for long-run variance estimation:
     * sqrt((T + 1 - 2*h + h*(h-1)/T) / T) = sqrt((T - 1) / T) for h = 1. */
    const double h_lead = 1.0;
    double num = (double)n + 1.0 - 2.0 * h_lead + h_lead * (h_lead - 1.0) * inv_n;
    if (num < 1e-12) num = 1e-12;
    double hln = dm * sqrt(num * inv_n);

    *out_dm = dm;
    *out_hln = hln;
}

#endif /* EPFLEAR_COMMON_H */
