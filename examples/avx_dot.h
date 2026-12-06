/*
 * avx_dot.h -- assembly dot product for the trainers' manual forwards.
 *
 * The manual evaluation forwards (fwd_logits / fwd_norm / trunk) are
 * reduction-bound: with strict FP semantics (-O3 without -ffast-math)
 * the compiler must sum sequentially and cannot vectorize the
 * accumulation.  lancius_dot() uses an AVX2 FMA kernel written in
 * inline assembly (4 accumulators, unrolled by 16 doubles) when the
 * CPU supports it, with an exact scalar fallback otherwise.  The
 * summation ORDER differs from the scalar loop (lane-wise partial
 * sums), so results differ at the ~1e-16 relative level -- the
 * audit (examples/audit_avx_dot.c) pins that tolerance.
 *
 * Weights in the manual forwards are stored row-major [in][out], so
 * columns are strided; callers transpose once per eval call
 * (lancius_transpose_T) when the row count amortizes it.
 */
#ifndef LANCiUS_AVX_DOT_H
#define LANCiUS_AVX_DOT_H

#include <stddef.h>
#include <stdlib.h>

static inline int lancius_dot_fma_ok(void){
#if defined(__x86_64__)
    static int ok = -1;
    if (ok < 0) {
        __builtin_cpu_init();
        ok = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
    }
    return ok;
#else
    return 0;
#endif
}

static inline double lancius_dot(const double* a, const double* b, size_t n){
    if (n == 0) return 0.0;
#if defined(__x86_64__)
    if (lancius_dot_fma_ok() && n >= 32) {
        const double* ap = a;
        const double* bp = b;
        size_t rem = (n / 32) * 32;
        double sum = 0.0;
        __asm__ volatile(
            ".intel_syntax noprefix\n\t"
            "vxorpd ymm0, ymm0, ymm0\n\t"
            "vxorpd ymm1, ymm1, ymm1\n\t"
            "vxorpd ymm2, ymm2, ymm2\n\t"
            "vxorpd ymm3, ymm3, ymm3\n\t"
            "vxorpd ymm6, ymm6, ymm6\n\t"
            "vxorpd ymm7, ymm7, ymm7\n\t"
            "vxorpd ymm8, ymm8, ymm8\n\t"
            "vxorpd ymm9, ymm9, ymm9\n\t"
            "1:\n\t"
            "vmovupd ymm4, [%1]\n\t"
            "vmovupd ymm5, [%2]\n\t"
            "vfmadd231pd ymm0, ymm4, ymm5\n\t"
            "vmovupd ymm4, [%1+32]\n\t"
            "vmovupd ymm5, [%2+32]\n\t"
            "vfmadd231pd ymm1, ymm4, ymm5\n\t"
            "vmovupd ymm4, [%1+64]\n\t"
            "vmovupd ymm5, [%2+64]\n\t"
            "vfmadd231pd ymm2, ymm4, ymm5\n\t"
            "vmovupd ymm4, [%1+96]\n\t"
            "vmovupd ymm5, [%2+96]\n\t"
            "vfmadd231pd ymm3, ymm4, ymm5\n\t"
            "vmovupd ymm4, [%1+128]\n\t"
            "vmovupd ymm5, [%2+128]\n\t"
            "vfmadd231pd ymm6, ymm4, ymm5\n\t"
            "vmovupd ymm4, [%1+160]\n\t"
            "vmovupd ymm5, [%2+160]\n\t"
            "vfmadd231pd ymm7, ymm4, ymm5\n\t"
            "vmovupd ymm4, [%1+192]\n\t"
            "vmovupd ymm5, [%2+192]\n\t"
            "vfmadd231pd ymm8, ymm4, ymm5\n\t"
            "vmovupd ymm4, [%1+224]\n\t"
            "vmovupd ymm5, [%2+224]\n\t"
            "vfmadd231pd ymm9, ymm4, ymm5\n\t"
            "add %1, 256\n\t"
            "add %2, 256\n\t"
            "sub %3, 32\n\t"
            "cmp %3, 32\n\t"
            "jae 1b\n\t"
            "vaddpd ymm0, ymm0, ymm1\n\t"
            "vaddpd ymm2, ymm2, ymm3\n\t"
            "vaddpd ymm6, ymm6, ymm7\n\t"
            "vaddpd ymm8, ymm8, ymm9\n\t"
            "vaddpd ymm0, ymm0, ymm2\n\t"
            "vaddpd ymm6, ymm6, ymm8\n\t"
            "vaddpd ymm0, ymm0, ymm6\n\t"
            "vextractf128 xmm1, ymm0, 1\n\t"
            "vaddpd xmm0, xmm0, xmm1\n\t"
            "vhaddpd xmm0, xmm0, xmm0\n\t"
            ".att_syntax prefix\n\t"
            "vmovsd %%xmm0, %0\n\t"
            "vzeroupper\n\t"
            : "=m"(sum), "+r"(ap), "+r"(bp), "+r"(rem)
            :
            : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
              "ymm8", "ymm9", "memory");
        (void)ap; (void)bp; (void)rem;
        size_t bulk = (n / 32) * 32;
        for (size_t i = bulk; i < n; i++) sum += a[i] * b[i];
        return sum;
    }
#endif
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

/* Transpose [rows x cols] -> [cols x rows], freshly allocated. */
static inline double* lancius_transpose_T(const double* W, size_t rows, size_t cols){
    double* WT = (double *)malloc(rows*cols*sizeof(double));
    if (!WT) return NULL;
    for (size_t j = 0; j < cols; j++)
        for (size_t k = 0; k < rows; k++)
            WT[j*rows+k] = W[k*cols+j];
    return WT;
}

#endif /* LANCiUS_AVX_DOT_H */
