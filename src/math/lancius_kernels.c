#include "lancius/lancius_kernels.h"
#include "lancius/lancius_error.h"
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>

// V9.5 SIMD Headers
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

void kernel_matmul(double* out, const double* a, const double* b, size_t M, size_t K, size_t N) {
    if (!out || !a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (M == 0 || K == 0 || N == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (M > SIZE_MAX / N) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    /* Despot truth: a[r*K+k] and b[k*N+c] index M*K and K*N elements. */
    if (M > SIZE_MAX / K) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (K > SIZE_MAX / N) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (M * N > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    memset(out, 0, M * N * sizeof(double));
    /* Multicore: rows are independent (each thread owns whole r rows, k-order
     * serial inside a row), so results are bit-identical to serial. The f32
     * twin below already parallelises; FP64 was the missed hot path.
     * Column-panel blocking: iterate panels of C columns outermost so the
     * B panel (K x CB) stays cache-resident instead of streaming all of B
     * once per row. Per-element accumulation order (k ascending) is
     * unchanged, so results remain bit-identical to the unblocked loop. */
    size_t cb = N;
    {
        size_t want = (size_t)((8u << 20) / (K * sizeof(double))); /* ~8MB panel */
        if (want < 32) want = 32;
        if (want > 512) want = 512;
        want &= ~(size_t)3;
        if (want >= 4 && want < cb) cb = want;
    }
    for (size_t c0 = 0; c0 < N; c0 += cb) {
        size_t c1 = c0 + cb < N ? c0 + cb : N;
        size_t cn = c1 - c0;
        /* 8-row register blocking: each B vector is loaded once and applied
         * to eight row accumulators. Per-element k-order is unchanged. */
        #if defined(_OPENMP)
        #pragma omp parallel for schedule(static)
        #endif
        for(size_t rb=0; rb<M; rb+=8) {
            size_t rem = M - rb;
            if (rem >= 8) {
                const double* __restrict a0 = a + (rb+0)*K;
                const double* __restrict a1 = a + (rb+1)*K;
                const double* __restrict a2 = a + (rb+2)*K;
                const double* __restrict a3 = a + (rb+3)*K;
                const double* __restrict a4 = a + (rb+4)*K;
                const double* __restrict a5 = a + (rb+5)*K;
                const double* __restrict a6 = a + (rb+6)*K;
                const double* __restrict a7 = a + (rb+7)*K;
                double* __restrict o0 = out + (rb+0)*N + c0;
                double* __restrict o1 = out + (rb+1)*N + c0;
                double* __restrict o2 = out + (rb+2)*N + c0;
                double* __restrict o3 = out + (rb+3)*N + c0;
                double* __restrict o4 = out + (rb+4)*N + c0;
                double* __restrict o5 = out + (rb+5)*N + c0;
                double* __restrict o6 = out + (rb+6)*N + c0;
                double* __restrict o7 = out + (rb+7)*N + c0;
                for(size_t k=0; k<K; k++) {
                    const double* __restrict brow = b + k*N + c0;
                    double v0 = a0[k], v1 = a1[k], v2 = a2[k], v3 = a3[k];
                    double v4 = a4[k], v5 = a5[k], v6 = a6[k], v7 = a7[k];
                    #if defined(_OPENMP)
                    #pragma omp simd
                    #endif
                    for(size_t c=0; c<cn; c++) {
                        double bv = brow[c];
                        o0[c] += v0 * bv;
                        o1[c] += v1 * bv;
                        o2[c] += v2 * bv;
                        o3[c] += v3 * bv;
                        o4[c] += v4 * bv;
                        o5[c] += v5 * bv;
                        o6[c] += v6 * bv;
                        o7[c] += v7 * bv;
                    }
                }
            } else {
                for (size_t r=rb; r<M; r++) {
                    const double* __restrict arow = a + r*K;
                    double* __restrict orow = out + r*N + c0;
                    for(size_t k=0; k<K; k++) {
                        double val = arow[k];
                        const double* __restrict brow = b + k*N + c0;
                        #if defined(_OPENMP)
                        #pragma omp simd
                        #endif
                        for(size_t c=0; c<cn; c++) {
                            orow[c] += val * brow[c];
                        }
                    }
                }
            }
        }
    }
}

void kernel_conv2d_fwd(double* out, const double* in, const double* w,
                       size_t N, size_t C_in, size_t H_in, size_t W_in,
                       size_t C_out, size_t K_h, size_t K_w, size_t stride, size_t pad) {
    if (!out || !in || !w) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (stride == 0 || K_h == 0 || K_w == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (pad > (SIZE_MAX - H_in) / 2 || pad > (SIZE_MAX - W_in) / 2) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (H_in + 2*pad < K_h || W_in + 2*pad < K_w) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    size_t H_out = (H_in + 2*pad - K_h)/stride + 1;
    size_t W_out = (W_in + 2*pad - K_w)/stride + 1;
    if (N && C_out && H_out && W_out) {
        if (N > SIZE_MAX / C_out) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (N * C_out > SIZE_MAX / H_out) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (N * C_out * H_out > SIZE_MAX / W_out) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (N * C_out * H_out * W_out > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    }
    /* Despot truth: in_idx ni*(C*H*W) and w_idx co*(C*Kh*Kw) must not wrap. */
    if (C_in != 0 && H_in > SIZE_MAX / W_in) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (C_in != 0 && K_h > SIZE_MAX / K_w) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (C_in * H_in != 0 && W_in > SIZE_MAX / (C_in * H_in)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (C_in * K_h != 0 && K_w > SIZE_MAX / (C_in * K_h)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (C_out != 0 && (C_in * K_h * K_w) > SIZE_MAX / C_out) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    memset(out, 0, N*C_out*H_out*W_out*sizeof(double));

    #if defined(_OPENMP)
    #pragma omp parallel for collapse(2) schedule(static)
    #endif
    for(size_t ni=0; ni<N; ni++) {
        for(size_t co=0; co<C_out; co++) {
            for(size_t ho=0; ho<H_out; ho++) {
                for(size_t wo=0; wo<W_out; wo++) {
                    double sum = 0.0;
                    for(size_t ci=0; ci<C_in; ci++) {
                        for(size_t kh=0; kh<K_h; kh++) {
                            for(size_t kw=0; kw<K_w; kw++) {
                                int64_t ih = (int64_t)ho * (int64_t)stride - (int64_t)pad + (int64_t)kh;
                                int64_t iw = (int64_t)wo * (int64_t)stride - (int64_t)pad + (int64_t)kw;
                                if(ih >= 0 && (uint64_t)ih < (uint64_t)H_in && iw >= 0 && (uint64_t)iw < (uint64_t)W_in) {
                                    size_t in_idx = ni*(C_in*H_in*W_in) + ci*(H_in*W_in) + ((size_t)ih)*W_in + ((size_t)iw);
                                    size_t w_idx = co*(C_in*K_h*K_w) + ci*(K_h*K_w) + kh*K_w + kw;
                                    sum += in[in_idx] * w[w_idx];
                                }
                            }
                        }
                    }
                    size_t out_idx = ni*(C_out*H_out*W_out) + co*(H_out*W_out) + ho*W_out + wo;
                    out[out_idx] = sum;
                }
            }
        }
    }
}

void kernel_conv2d_bwd_in(double* out, const double* grad, const double* w,
                          size_t N, size_t C_in, size_t H_in, size_t W_in,
                          size_t C_out, size_t H_out, size_t W_out,
                          size_t K_h, size_t K_w, size_t stride, size_t pad) {
    if (!out || !grad || !w) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    /* Despot truth: same stride/kernel/pad guards as fwd (was missing). */
    if (stride == 0 || K_h == 0 || K_w == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (pad > (SIZE_MAX - H_in) / 2 || pad > (SIZE_MAX - W_in) / 2) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (N && C_in && H_in && W_in) {
        if (N > SIZE_MAX / C_in) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (N * C_in > SIZE_MAX / H_in) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (N * C_in * H_in > SIZE_MAX / W_in) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (N * C_in * H_in * W_in > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    }
    /* Deterministic output-parallel form (R8): each output element is
     * computed by exactly one iteration with a serial reduction over
     * (co, kh, kw), so results are bit-identical for any thread count
     * or schedule. (The previous input-parallel form merged per-thread
     * partials in arrival order under a critical section.) */
    #if defined(_OPENMP)
    #pragma omp parallel for collapse(2) schedule(static)
    #endif
    for(size_t ni=0; ni<N; ni++) {
        for(size_t ci=0; ci<C_in; ci++) {
            for(size_t ih=0; ih<H_in; ih++) {
                for(size_t iw=0; iw<W_in; iw++) {
                    double acc = 0.0;
                    for(size_t co=0; co<C_out; co++) {
                        for(size_t kh=0; kh<K_h; kh++) {
                            int64_t th = (int64_t)ih + (int64_t)pad - (int64_t)kh;
                            if (th < 0 || th % (int64_t)stride != 0) continue;
                            size_t ho = (size_t)(th / (int64_t)stride);
                            if (ho >= H_out) continue;
                            for(size_t kw=0; kw<K_w; kw++) {
                                int64_t tw = (int64_t)iw + (int64_t)pad - (int64_t)kw;
                                if (tw < 0 || tw % (int64_t)stride != 0) continue;
                                size_t wo = (size_t)(tw / (int64_t)stride);
                                if (wo >= W_out) continue;
                                size_t grad_idx = ni*(C_out*H_out*W_out) + co*(H_out*W_out) + ho*W_out + wo;
                                size_t w_idx = co*(C_in*K_h*K_w) + ci*(K_h*K_w) + kh*K_w + kw;
                                acc += grad[grad_idx] * w[w_idx];
                            }
                        }
                    }
                    out[ni*(C_in*H_in*W_in) + ci*(H_in*W_in) + ih*W_in + iw] = acc;
                }
            }
        }
    }
}

void kernel_conv2d_bwd_w(double* out, const double* grad, const double* in,
                         size_t N, size_t C_in, size_t H_in, size_t W_in,
                         size_t C_out, size_t H_out, size_t W_out,
                         size_t K_h, size_t K_w, size_t stride, size_t pad) {
    if (!out || !grad || !in) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (C_out == 0 || C_in == 0 || K_h == 0 || K_w == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    /* Despot V6 truth: same stride/pad guards as fwd/bwd_in (was missing). */
    if (stride == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (pad > (SIZE_MAX - H_in) / 2 || pad > (SIZE_MAX - W_in) / 2) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (H_in + 2*pad < K_h || W_in + 2*pad < K_w) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (C_out > SIZE_MAX / C_in) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (C_out * C_in > SIZE_MAX / K_h) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (C_out * C_in * K_h > SIZE_MAX / K_w) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    size_t w_elems = C_out*C_in*K_h*K_w;
    if (w_elems > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    /* Deterministic output-parallel form (R8): each weight gradient is
     * one serial reduction over (ni, ho, wo); no partial merges. */
    #if defined(_OPENMP)
    #pragma omp parallel for collapse(2) schedule(static)
    #endif
    for(size_t co=0; co<C_out; co++) {
        for(size_t ci=0; ci<C_in; ci++) {
            for(size_t kh=0; kh<K_h; kh++) {
                for(size_t kw=0; kw<K_w; kw++) {
                    double acc = 0.0;
                    for(size_t ni=0; ni<N; ni++) {
                        for(size_t ho=0; ho<H_out; ho++) {
                            int64_t ih = (int64_t)ho * (int64_t)stride - (int64_t)pad + (int64_t)kh;
                            if (ih < 0 || (uint64_t)ih >= (uint64_t)H_in) continue;
                            for(size_t wo=0; wo<W_out; wo++) {
                                int64_t iw = (int64_t)wo * (int64_t)stride - (int64_t)pad + (int64_t)kw;
                                if (iw < 0 || (uint64_t)iw >= (uint64_t)W_in) continue;
                                size_t grad_idx = ni*(C_out*H_out*W_out) + co*(H_out*W_out) + ho*W_out + wo;
                                size_t in_idx = ni*(C_in*H_in*W_in) + ci*(H_in*W_in) + ((size_t)ih)*W_in + ((size_t)iw);
                                acc += grad[grad_idx] * in[in_idx];
                            }
                        }
                    }
                    out[co*(C_in*K_h*K_w) + ci*(K_h*K_w) + kh*K_w + kw] = acc;
                }
            }
        }
    }
}


// V10S FUSION: Conv2D + ReLU
void kernel_conv2d_relu_fwd(double* out, const double* in, const double* w,
                            size_t N, size_t C_in, size_t H_in, size_t W_in,
                            size_t C_out, size_t K_h, size_t K_w, size_t stride, size_t pad) {
    if (!out || !in || !w) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (stride == 0 || K_h == 0 || K_w == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (pad > (SIZE_MAX - H_in) / 2 || pad > (SIZE_MAX - W_in) / 2) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (H_in + 2*pad < K_h || W_in + 2*pad < K_w) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    size_t H_out = (H_in + 2*pad - K_h)/stride + 1;
    size_t W_out = (W_in + 2*pad - K_w)/stride + 1;
    if (N && C_out && H_out && W_out) {
        if (N > SIZE_MAX / C_out) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (N * C_out > SIZE_MAX / H_out) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (N * C_out * H_out > SIZE_MAX / W_out) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (N * C_out * H_out * W_out > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    }
    memset(out, 0, N*C_out*H_out*W_out*sizeof(double));

    #if defined(_OPENMP)
    #pragma omp parallel for collapse(2) schedule(static)
    #endif
    for(size_t ni=0; ni<N; ni++) {
        for(size_t co=0; co<C_out; co++) {
            for(size_t ho=0; ho<H_out; ho++) {
                for(size_t wo=0; wo<W_out; wo++) {
                    double sum = 0.0;
                    for(size_t ci=0; ci<C_in; ci++) {
                        for(size_t kh=0; kh<K_h; kh++) {
                            for(size_t kw=0; kw<K_w; kw++) {
                                int64_t ih = (int64_t)ho * (int64_t)stride - (int64_t)pad + (int64_t)kh;
                                int64_t iw = (int64_t)wo * (int64_t)stride - (int64_t)pad + (int64_t)kw;
                                if(ih >= 0 && (uint64_t)ih < (uint64_t)H_in && iw >= 0 && (uint64_t)iw < (uint64_t)W_in) {
                                    size_t in_idx = ni*(C_in*H_in*W_in) + ci*(H_in*W_in) + ((size_t)ih)*W_in + ((size_t)iw);
                                    size_t w_idx = co*(C_in*K_h*K_w) + ci*(K_h*K_w) + kh*K_w + kw;
                                    sum += in[in_idx] * w[w_idx];
                                }
                            }
                        }
                    }
                    // V10S FUSION: Apply ReLU immediately before writing to memory
                    size_t out_idx = ni*(C_out*H_out*W_out) + co*(H_out*W_out) + ho*W_out + wo;
                    out[out_idx] = sum > 0.0 ? sum : 0.0;
                }
            }
        }
    }
}


// V11 INT8 FUSION: int8 * int8 -> int32 accumulation
void kernel_conv2d_int8_fwd(double* out, const int8_t* in, const int8_t* w, double scale_in, double scale_w,
                            size_t N, size_t C_in, size_t H_in, size_t W_in,
                            size_t C_out, size_t K_h, size_t K_w, size_t stride, size_t pad) {
    if (!out || !in || !w) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (stride == 0 || K_h == 0 || K_w == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (pad > (SIZE_MAX - H_in) / 2 || pad > (SIZE_MAX - W_in) / 2) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (H_in + 2*pad < K_h || W_in + 2*pad < K_w) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    size_t H_out = (H_in + 2*pad - K_h)/stride + 1;
    size_t W_out = (W_in + 2*pad - K_w)/stride + 1;
    if (N && C_out && H_out && W_out) {
        if (N > SIZE_MAX / C_out) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (N * C_out > SIZE_MAX / H_out) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (N * C_out * H_out > SIZE_MAX / W_out) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (N * C_out * H_out * W_out > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    }
    memset(out, 0, N*C_out*H_out*W_out*sizeof(double));
    double final_scale = scale_in * scale_w;

    #if defined(_OPENMP)
    #pragma omp parallel for collapse(2) schedule(static)
    #endif
    for(size_t ni=0; ni<N; ni++) {
        for(size_t co=0; co<C_out; co++) {
            for(size_t ho=0; ho<H_out; ho++) {
                for(size_t wo=0; wo<W_out; wo++) {
                    int64_t sum = 0; // 64-bit accumulator: int32 overflows at 132104 terms (K*C*Kh*Kw can exceed for LLM GEMM)
                    for(size_t ci=0; ci<C_in; ci++) {
                        for(size_t kh=0; kh<K_h; kh++) {
                            for(size_t kw=0; kw<K_w; kw++) {
                                int64_t ih = (int64_t)ho * (int64_t)stride - (int64_t)pad + (int64_t)kh;
                                int64_t iw = (int64_t)wo * (int64_t)stride - (int64_t)pad + (int64_t)kw;
                                if(ih >= 0 && (uint64_t)ih < (uint64_t)H_in && iw >= 0 && (uint64_t)iw < (uint64_t)W_in) {
                                    size_t in_idx = ni*(C_in*H_in*W_in) + ci*(H_in*W_in) + ((size_t)ih)*W_in + ((size_t)iw);
                                    size_t w_idx = co*(C_in*K_h*K_w) + ci*(K_h*K_w) + kh*K_w + kw;
                                    sum += (int64_t)in[in_idx] * (int64_t)w[w_idx];
                                }
                            }
                        }
                    }
                    size_t out_idx = ni*(C_out*H_out*W_out) + co*(H_out*W_out) + ho*W_out + wo;
                    out[out_idx] = (double)sum * final_scale;
                }
            }
        }
    }
}


// =====================================================================
// V10S TRANSFORMER MANDATE: LLM MATH KERNELS
// =====================================================================

void kernel_layernorm(double* out, const double* in, const double* gamma, const double* beta,
                      size_t num_instances, size_t hidden_size, double eps) {
    if (!out || !in || !gamma || !beta) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (num_instances == 0 || hidden_size == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    int omp_err_ln = LANCIUS_ERROR_OK;
    #if defined(_OPENMP)
    #pragma omp parallel for schedule(static) shared(omp_err_ln)
    #endif
    for(size_t b=0; b<num_instances; b++) {
        const double* x = in + b * hidden_size;
        double* y = out + b * hidden_size;

        double mean = 0.0;
        for(size_t i=0; i<hidden_size; i++) mean += x[i];
        mean /= hidden_size;

        double var = 0.0;
        for(size_t i=0; i<hidden_size; i++) var += (x[i] - mean) * (x[i] - mean);
        var /= hidden_size;

        double denom = sqrt(var + eps);
        if (denom <= 0.0 || isnan(denom)) {
            /* Despot truth: degenerate norm denominator is NUMERICAL, not silent beta. */
            #if defined(_OPENMP)
            #pragma omp critical
            #endif
            { if (omp_err_ln == LANCIUS_ERROR_OK) omp_err_ln = LANCIUS_ERROR_NUMERICAL; }
            for(size_t i=0; i<hidden_size; i++) y[i] = beta[i];
            continue;
        }
        double inv_std = 1.0 / denom;
        for(size_t i=0; i<hidden_size; i++) {
            y[i] = (x[i] - mean) * inv_std * gamma[i] + beta[i];
        }
    }
    if (omp_err_ln != LANCIUS_ERROR_OK) lancius_set_error(omp_err_ln);
}

/* GELU here is the tanh approximation of Hendrycks & Gimpel 2016
 * (arXiv:1606.08415), i.e. the form used by GPT-2/BERT:
 *     0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
 * NOT the erf-exact GELU x*Phi(x).
 *
 * Despot V8 truth: the max |approx - exact| is 4.74e-04, at x = 2.6989, and
 * the rms is 1.42e-04 over [-12, 12]. This comment used to claim "~2e-3",
 * over-stating the error by 4x; the bound was never checked against anything,
 * which is precisely the failure mode an external-oracle gate exists to catch,
 * so audit_v7_hardening H2's companion oracle now measures it rather than
 * assuming it.
 *
 * The clamps at +-10 are not part of the formula. They bound the argument so
 * tanh cannot saturate into a slow path, and they are exact in the limit:
 * |GELU(x) - x| < 1e-9 for x > 10 and GELU(x) < 1e-9 for x < -10.
 * NaN passes through unchanged.
 * If erf-exact GELU is ever needed it must be a separate kernel, because the
 * two differ by up to 4.7e-4 and gradients differ correspondingly. */
void kernel_gelu(double* out, const double* in, size_t elements) {
    if (!out || !in) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    const double sqrt_2_over_pi = 0.7978845608028654;
    #if defined(_OPENMP)
    #pragma omp parallel for simd schedule(static)
    #endif
    for(size_t i=0; i<elements; i++) {
        double x = in[i];
        if (isnan(x)) { out[i] = x; continue; }
        if (x > 10.0) {
            out[i] = x;
        } else if (x < -10.0) {
            out[i] = 0.0;
        } else {
            out[i] = 0.5 * x * (1.0 + tanh(sqrt_2_over_pi * (x + 0.044715 * x * x * x)));
        }
    }
}

void kernel_rope(double* q, double* k, size_t batch_size, size_t seq_len, size_t n_heads, size_t head_dim, int pos_offset) {
    // Rotary Position Embedding (RoPE)
    if (!q || !k) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (batch_size == 0 || seq_len == 0 || n_heads == 0 || head_dim == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (head_dim % 2 != 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; } /* odd head_dim must be rejected by caller; refuse silent partial rotation */
    /* Despot truth: s(size_t)+pos_offset(int) must not narrow/wrap through int. */
    if (pos_offset < 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (seq_len > (size_t)INT32_MAX) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if ((uint64_t)seq_len + (uint64_t)pos_offset > (uint64_t)INT32_MAX) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    for(size_t b=0; b<batch_size; b++) {
        for(size_t s=0; s<seq_len; s++) {
            int pos = (int)s + pos_offset;
            for(size_t h=0; h<n_heads; h++) {
                for(size_t d=0; d<head_dim; d+=2) {
                    double freq = 1.0 / pow(10000.0, (double)d / (double)head_dim);
                    double angle = pos * freq;
                    double cos_val = cos(angle);
                    double sin_val = sin(angle);

                    size_t idx = b*(seq_len*n_heads*head_dim) + s*(n_heads*head_dim) + h*head_dim + d;
                    double q0 = q[idx], q1 = q[idx+1];
                    double k0 = k[idx], k1 = k[idx+1];

                    q[idx]   = q0 * cos_val - q1 * sin_val;
                    q[idx+1] = q0 * sin_val + q1 * cos_val;
                    k[idx]   = k0 * cos_val - k1 * sin_val;
                    k[idx+1] = k0 * sin_val + k1 * cos_val;
                }
            }
        }
    }
}


// =====================================================================
// V10S TRANSFORMER MANDATE: MULTI-HEAD ATTENTION (CAUSAL)
// =====================================================================
/* Fused causal attention with an optional additive [seq,seq] mask (broadcast
 * over heads). Mask entries are added to the scaled scores; -INFINITY fully
 * masks a position. A fully masked row emits zeros (causal safety). */
static void attention_fwd_core(double* out, const double* q, const double* k, const double* v,
                               const double* mask, size_t seq_len, size_t n_heads, size_t head_dim) {
    // V10S STABLE: FLASH ATTENTION (Online Softmax / SRAM Tiling)
    // Eliminates the O(N^2) attention matrix allocation. Memory bound strictly to O(head_dim) per thread.
    if (!out || !q || !k || !v) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (seq_len == 0 || n_heads == 0 || head_dim == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    int omp_err_attn = LANCIUS_ERROR_OK;
    #pragma omp parallel shared(omp_err_attn)
    {
        double* o_i = (double*)calloc(head_dim, sizeof(double));
        double scale = 1.0 / sqrt((double)head_dim);
    if (!o_i) {
        #pragma omp critical
        { if (omp_err_attn == LANCIUS_ERROR_OK) omp_err_attn = LANCIUS_ERROR_OOM; }
    }
    else { /* v11S C2 fix: OOM guard now reports */

        #pragma omp for collapse(2) schedule(static)
        for (size_t i = 0; i < seq_len; i++) {
            for (size_t h = 0; h < n_heads; h++) {
                double m_i = -INFINITY;
                double l_i = 0.0;
                memset(o_i, 0, head_dim * sizeof(double));

                const double* q_row = q + (i * n_heads * head_dim) + (h * head_dim);

                for (size_t j = 0; j < seq_len; j++) {
                    const double* k_row = k + (j * n_heads * head_dim) + (h * head_dim);
                    const double* v_row = v + (j * n_heads * head_dim) + (h * head_dim);

                    double s_ij = 0.0;
                    #pragma omp simd
                    for (size_t d = 0; d < head_dim; d++) {
                        s_ij += q_row[d] * k_row[d];
                    }
                    s_ij *= scale;

                    // Causal Mask
                    if (j > i) s_ij = -INFINITY;
                    if (mask) s_ij += mask[i * seq_len + j];

                    double m_new = (s_ij > m_i) ? s_ij : m_i;
                    double correction, p_ij;
                    if (m_new == -INFINITY) {
                        /* Every position so far is masked: keep the running
                         * state at zero instead of forming exp(-inf - -inf). */
                        correction = 1.0;
                        p_ij = 0.0;
                    } else {
                        correction = exp(m_i - m_new);
                        p_ij = exp(s_ij - m_new);
                    }

                    l_i = l_i * correction + p_ij;

                    #pragma omp simd
                    for (size_t d = 0; d < head_dim; d++) {
                        o_i[d] = o_i[d] * correction + p_ij * v_row[d];
                    }
                    m_i = m_new;
                }

                double* out_row = out + (i * n_heads * head_dim) + (h * head_dim);
                /* Despot truth: NaN denominator is NUMERICAL (fail loud),
                 * not silent zeros. Zero denominator (fully masked row) stays
                 * zeros for causal safety; NaN must never masquerade as 0. */
                if (l_i != l_i) {
                    #pragma omp critical
                    { if (omp_err_attn == LANCIUS_ERROR_OK) omp_err_attn = LANCIUS_ERROR_NUMERICAL; }
                    memset(out_row, 0, head_dim * sizeof(double));
                } else if (l_i > 0.0) {
                    double inv_l = 1.0 / l_i;
                    #pragma omp simd
                    for (size_t d = 0; d < head_dim; d++) {
                        out_row[d] = o_i[d] * inv_l;
                    }
                } else {
                    memset(out_row, 0, head_dim * sizeof(double));
                }
            }
        }
        } /* v11S C2 fix: end OOM guard */

        free(o_i);
    }
    if (omp_err_attn != LANCIUS_ERROR_OK) lancius_set_error(omp_err_attn);
}

void kernel_attention(double* out, const double* q, const double* k, const double* v,
                      size_t seq_len, size_t n_heads, size_t head_dim) {
    attention_fwd_core(out, q, k, v, NULL, seq_len, n_heads, head_dim);
}

void kernel_attention_masked(double* out, const double* q, const double* k, const double* v,
                             const double* mask, size_t seq_len, size_t n_heads, size_t head_dim) {
    if (!mask) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    attention_fwd_core(out, q, k, v, mask, seq_len, n_heads, head_dim);
}


// =====================================================================
// V10S TRANSFORMER MANDATE: AUTOREGRESSIVE KV-CACHE ATTENTION
// =====================================================================
static void attention_kv_core(double* out, const double* q, const double* k_cache, const double* v_cache,
                              const uint32_t* block_table, size_t block_size,
                              size_t seq_len, size_t n_heads, size_t head_dim) {
    if (!out || !q || !k_cache || !v_cache) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (seq_len == 0 || n_heads == 0 || head_dim == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    /* Despot truth: hidden_size and scores bytes are checked (was wrap + under-size). */
    if (n_heads > SIZE_MAX / head_dim) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (seq_len > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    double scale = 1.0 / sqrt((double)head_dim);
    size_t hidden_size = n_heads * head_dim;
    if (hidden_size > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }

    memset(out, 0, hidden_size * sizeof(double));
    double* scores = (double*)malloc(seq_len * sizeof(double));
    if (!scores) { lancius_set_error(LANCIUS_ERROR_OOM); return; }

    for(size_t h=0; h<n_heads; h++) {
        double max_val = -INFINITY;
        // 1. Q (1 x head_dim) * K_cache^T (head_dim x seq_len)
        for(size_t j=0; j<seq_len; j++) {
            double sum = 0.0;
            size_t src = block_table ? (size_t)block_table[j / block_size] * block_size + (j % block_size) : j;
            for(size_t d=0; d<head_dim; d++) {
                size_t q_idx = h * head_dim + d;
                size_t k_idx = src * hidden_size + h * head_dim + d;
                sum += q[q_idx] * k_cache[k_idx];
            }
            scores[j] = sum * scale;
            if (scores[j] > max_val) max_val = scores[j];
        }

        // 2. Softmax (despot truth: NaN fails loud, -inf/zero stays zeros)
        if (max_val != max_val) {
            lancius_set_error(LANCIUS_ERROR_NUMERICAL);
            for (size_t d = 0; d < head_dim; d++) out[h * head_dim + d] = 0.0;
            continue;
        }
        if (max_val == -INFINITY) {
            for (size_t d = 0; d < head_dim; d++) out[h * head_dim + d] = 0.0;
            continue;
        }
        double sum_exp = 0.0;
        for(size_t j=0; j<seq_len; j++) {
            scores[j] = exp(scores[j] - max_val);
            sum_exp += scores[j];
        }
        if (sum_exp != sum_exp) {
            lancius_set_error(LANCIUS_ERROR_NUMERICAL);
            for (size_t d = 0; d < head_dim; d++) out[h * head_dim + d] = 0.0;
            continue;
        }
        if (sum_exp > 0.0) {
            for(size_t j=0; j<seq_len; j++) scores[j] /= sum_exp;
        } else {
            for (size_t d = 0; d < head_dim; d++) out[h * head_dim + d] = 0.0;
            continue;
        }

        // 3. Scores (1 x seq_len) * V_cache (seq_len x head_dim)
        for(size_t d=0; d<head_dim; d++) {
            double sum = 0.0;
            for(size_t j=0; j<seq_len; j++) {
                size_t src = block_table ? (size_t)block_table[j / block_size] * block_size + (j % block_size) : j;
                size_t v_idx = src * hidden_size + h * head_dim + d;
                sum += scores[j] * v_cache[v_idx];
            }
            out[h * head_dim + d] = sum;
        }
    }
    free(scores);
}

void kernel_attention_kv_cache(double* out, const double* q, const double* k_cache, const double* v_cache,
                               size_t seq_len, size_t n_heads, size_t head_dim) {
    attention_kv_core(out, q, k_cache, v_cache, NULL, 0, seq_len, n_heads, head_dim);
}

void kernel_attention_kv_cache_paged(double* out, const double* q,
                                     const double* k_pool, const double* v_pool,
                                     const uint32_t* block_table, size_t block_size,
                                     size_t seq_len, size_t n_heads, size_t head_dim) {
    if (!block_table || block_size == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    /* The pool has no length of its own; reject unassigned slots up front so
     * the core never forms an index from UINT32_MAX. */
    for (size_t j = 0; j < seq_len; j++) {
        if (block_table[j / block_size] == UINT32_MAX) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
    }
    attention_kv_core(out, q, k_pool, v_pool, block_table, block_size, seq_len, n_heads, head_dim);
}

void kernel_rmsnorm(double* out, const double* in, const double* gamma, size_t num_instances, size_t hidden_size, double eps) {
    if (!out || !in || !gamma) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (num_instances == 0 || hidden_size == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    int omp_err_rms = LANCIUS_ERROR_OK;
    #pragma omp parallel for schedule(static) shared(omp_err_rms)
    for (size_t i = 0; i < num_instances; i++) {
        double sq_sum = 0.0;
        const double* row = in + i * hidden_size;
        for (size_t j = 0; j < hidden_size; j++) {
            sq_sum += row[j] * row[j];
        }
        double rms = sqrt(sq_sum / hidden_size + eps);
        double* out_row = out + i * hidden_size;
        if (rms <= 0.0 || rms != rms) {
            /* Despot truth: degenerate norm denominator is NUMERICAL, not silent zeros. */
            #pragma omp critical
            { if (omp_err_rms == LANCIUS_ERROR_OK) omp_err_rms = LANCIUS_ERROR_NUMERICAL; }
            for (size_t j = 0; j < hidden_size; j++) out_row[j] = 0.0;
            continue;
        }
        double inv_rms = 1.0 / rms;
        for (size_t j = 0; j < hidden_size; j++) {
            out_row[j] = (row[j] * inv_rms) * gamma[j];
        }
    }
    if (omp_err_rms != LANCIUS_ERROR_OK) lancius_set_error(omp_err_rms);
}

void kernel_swiglu(double* out, const double* gate, const double* up, size_t elements) {
    if (!out || !gate || !up) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    #pragma omp parallel for simd schedule(static)
    for (size_t i = 0; i < elements; i++) {
        double g = gate[i];
        double silu;
        if (g != g) {
            silu = g;
        } else if (g >= 0.0) {
            silu = g / (1.0 + exp(-g));
        } else if (g < -500.0) {
            silu = 0.0;
        } else {
            double eg = exp(g);
            silu = (g * eg) / (1.0 + eg);
        }
        out[i] = silu * up[i];
    }
}

/* Single-query GQA decode step against a KV cache of `seq_len` keys/values
 * per kv head. q is [1, n_heads_q, head_dim]; the cache is
 * [seq_len, n_heads_kv, head_dim]; out is [1, n_heads_q, head_dim]. */
static void gqa_kv_core(double* out, const double* q, const double* k_cache, const double* v_cache,
                        const uint32_t* block_table, size_t block_size,
                        size_t seq_len, size_t n_heads_q, size_t n_heads_kv, size_t head_dim) {
    if (!out || !q || !k_cache || !v_cache) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (seq_len == 0 || n_heads_q == 0 || n_heads_kv == 0 || head_dim == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (n_heads_q % n_heads_kv != 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (n_heads_kv > SIZE_MAX / head_dim) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (seq_len > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    double scale = 1.0 / sqrt((double)head_dim);
    size_t hidden_q = n_heads_q * head_dim;
    size_t hidden_kv = n_heads_kv * head_dim;
    size_t group = n_heads_q / n_heads_kv;
    if (hidden_q > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }

    memset(out, 0, hidden_q * sizeof(double));
    double* scores = (double*)malloc(seq_len * sizeof(double));
    if (!scores) { lancius_set_error(LANCIUS_ERROR_OOM); return; }

    for (size_t hq = 0; hq < n_heads_q; hq++) {
        size_t hk = hq / group;
        double max_val = -INFINITY;
        for (size_t j = 0; j < seq_len; j++) {
            double sum = 0.0;
            size_t src = block_table ? (size_t)block_table[j / block_size] * block_size + (j % block_size) : j;
            for (size_t d = 0; d < head_dim; d++) {
                sum += q[hq * head_dim + d] * k_cache[src * hidden_kv + hk * head_dim + d];
            }
            scores[j] = sum * scale;
            if (scores[j] > max_val) max_val = scores[j];
        }
        if (max_val != max_val) {
            lancius_set_error(LANCIUS_ERROR_NUMERICAL);
            continue; /* out for this head stays zero */
        }
        if (max_val == -INFINITY) continue; /* all -inf (fully masked): zeros */
        double sum_exp = 0.0;
        for (size_t j = 0; j < seq_len; j++) {
            scores[j] = exp(scores[j] - max_val);
            sum_exp += scores[j];
        }
        if (sum_exp != sum_exp) {
            lancius_set_error(LANCIUS_ERROR_NUMERICAL);
            continue;
        }
        if (!(sum_exp > 0.0)) continue;
        for (size_t d = 0; d < head_dim; d++) {
            double acc = 0.0;
            for (size_t j = 0; j < seq_len; j++) {
                size_t src = block_table ? (size_t)block_table[j / block_size] * block_size + (j % block_size) : j;
                acc += scores[j] * v_cache[src * hidden_kv + hk * head_dim + d];
            }
            out[hq * head_dim + d] = acc / sum_exp;
        }
    }
    free(scores);
}

void kernel_gqa_kv_cache(double* out, const double* q, const double* k_cache, const double* v_cache,
                         size_t seq_len, size_t n_heads_q, size_t n_heads_kv, size_t head_dim) {
    gqa_kv_core(out, q, k_cache, v_cache, NULL, 0, seq_len, n_heads_q, n_heads_kv, head_dim);
}

void kernel_gqa_kv_cache_paged(double* out, const double* q,
                               const double* k_pool, const double* v_pool,
                               const uint32_t* block_table, size_t block_size,
                               size_t seq_len, size_t n_heads_q, size_t n_heads_kv,
                               size_t head_dim) {
    if (!block_table || block_size == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    for (size_t j = 0; j < seq_len; j++) {
        if (block_table[j / block_size] == UINT32_MAX) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
    }
    gqa_kv_core(out, q, k_pool, v_pool, block_table, block_size, seq_len, n_heads_q, n_heads_kv, head_dim);
}

void kernel_attention_kv_cache_batched(double* out, const double* q,
                                       const double* k_cache, const double* v_cache,
                                       const size_t* seq_lens, size_t max_seq_len,
                                       size_t batch, size_t n_heads, size_t head_dim) {
    if (!out || !q || !k_cache || !v_cache || !seq_lens) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (batch == 0 || max_seq_len == 0 || n_heads == 0 || head_dim == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (n_heads > SIZE_MAX / head_dim) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    size_t hidden = n_heads * head_dim;
    if (max_seq_len > SIZE_MAX / hidden) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    size_t stride = max_seq_len * hidden;
    for (size_t b = 0; b < batch; b++) {
        if (seq_lens[b] == 0 || seq_lens[b] > max_seq_len) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        kernel_attention_kv_cache(out + b * hidden, q + b * hidden,
                                  k_cache + b * stride, v_cache + b * stride,
                                  seq_lens[b], n_heads, head_dim);
        if (lancius_get_error() != LANCIUS_ERROR_OK) return;
    }
}

void kernel_gqa_kv_cache_batched(double* out, const double* q,
                                 const double* k_cache, const double* v_cache,
                                 const size_t* seq_lens, size_t max_seq_len,
                                 size_t batch, size_t n_heads_q, size_t n_heads_kv,
                                 size_t head_dim) {
    if (!out || !q || !k_cache || !v_cache || !seq_lens) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (batch == 0 || max_seq_len == 0 || n_heads_q == 0 || n_heads_kv == 0 || head_dim == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (n_heads_q % n_heads_kv != 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (n_heads_q > SIZE_MAX / head_dim || n_heads_kv > SIZE_MAX / head_dim) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    size_t hidden_q = n_heads_q * head_dim;
    size_t hidden_kv = n_heads_kv * head_dim;
    if (max_seq_len > SIZE_MAX / hidden_kv) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    size_t stride = max_seq_len * hidden_kv;
    for (size_t b = 0; b < batch; b++) {
        if (seq_lens[b] == 0 || seq_lens[b] > max_seq_len) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        kernel_gqa_kv_cache(out + b * hidden_q, q + b * hidden_q,
                            k_cache + b * stride, v_cache + b * stride,
                            seq_lens[b], n_heads_q, n_heads_kv, head_dim);
        if (lancius_get_error() != LANCIUS_ERROR_OK) return;
    }
}

void kernel_gqa(double* out, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads_q, size_t n_heads_kv, size_t head_dim) {
    if (!out || !q || !k || !v) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (seq_len == 0 || n_heads_q == 0 || n_heads_kv == 0 || head_dim == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (n_heads_q % n_heads_kv != 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    size_t hidden_size_q = n_heads_q * head_dim;
    size_t hidden_size_kv = n_heads_kv * head_dim;
    size_t group_size = n_heads_q / n_heads_kv;
    double scale = 1.0 / sqrt((double)head_dim);

    int omp_err_gqa = LANCIUS_ERROR_OK;
    #pragma omp parallel shared(omp_err_gqa)
    {
        double* o_i = (double*)calloc(head_dim, sizeof(double));
    if (!o_i) {
        #pragma omp critical
        { if (omp_err_gqa == LANCIUS_ERROR_OK) omp_err_gqa = LANCIUS_ERROR_OOM; }
    }
    else { /* OOM now reported */
    #pragma omp for collapse(2) schedule(static)
        for (size_t i = 0; i < seq_len; i++) {
            for (size_t hq = 0; hq < n_heads_q; hq++) {
                size_t hk = hq / group_size;
                double m_i = -INFINITY;
                double l_i = 0.0;
                memset(o_i, 0, head_dim * sizeof(double));
                const double* q_row = q + (i * hidden_size_q) + (hq * head_dim);
                for (size_t j = 0; j < seq_len; j++) {
                    const double* k_row = k + (j * hidden_size_kv) + (hk * head_dim);
                    const double* v_row = v + (j * hidden_size_kv) + (hk * head_dim);
                    double s_ij = 0.0;
                    #pragma omp simd
                    for (size_t d = 0; d < head_dim; d++) s_ij += q_row[d] * k_row[d];
                    s_ij *= scale;
                    if (j > i) s_ij = -INFINITY;
                    double m_new = (s_ij > m_i) ? s_ij : m_i;
                    double correction, p_ij;
                    if (m_new == -INFINITY) {
                        /* Every position so far is masked: keep the running
                         * state at zero instead of forming exp(-inf - -inf). */
                        correction = 1.0;
                        p_ij = 0.0;
                    } else {
                        correction = exp(m_i - m_new);
                        p_ij = exp(s_ij - m_new);
                    }
                    l_i = l_i * correction + p_ij;
                    #pragma omp simd
                    for (size_t d = 0; d < head_dim; d++) o_i[d] = o_i[d] * correction + p_ij * v_row[d];
                    m_i = m_new;
                }
                double* out_row = out + (i * hidden_size_q) + (hq * head_dim);
                /* Despot truth: NaN denominator is NUMERICAL, not silent zeros. */
                if (l_i != l_i) {
                    #pragma omp critical
                    { if (omp_err_gqa == LANCIUS_ERROR_OK) omp_err_gqa = LANCIUS_ERROR_NUMERICAL; }
                    memset(out_row, 0, head_dim * sizeof(double));
                } else if (l_i > 0.0) {
                    double inv_l = 1.0 / l_i;
                    #pragma omp simd
                    for (size_t d = 0; d < head_dim; d++) out_row[d] = o_i[d] * inv_l;
                } else {
                    memset(out_row, 0, head_dim * sizeof(double));
                }
            }
        }
        } /* v11S C2 fix: end OOM guard */

        free(o_i);
    }
    if (omp_err_gqa != LANCIUS_ERROR_OK) lancius_set_error(omp_err_gqa);
}


/*
 * R3-2 training backwards for GELU/LayerNorm/RMSNorm.
 *
 * Closed forms (verify against docs/DESPOT_TRUTH_V2.md R3-2 section):
 * - GELU tanh-approx G(x)=0.5x(1+T), T=tanh(C(x+ax^3)), C=sqrt(2/pi),
 *   a=0.044715: G'(x)=0.5(1+T)+0.5x(1-T^2)C(1+3ax^2). Clamps mirror fwd
 *   (x>10 -> 1, x<-10 -> 0); NaN propagates.
 * - LayerNorm y=(x-mu)/sig*g+b: dx=g*gam/sig - gam/sig*(mean(g)+xhat*mean(g*xhat)),
 *   dg_j=sum_b g*xhat, db_j=sum_b g. Degenerate sig -> NUMERICAL + zeros.
 * - RMSNorm y=x/rms*gam: dx=(g*gam-x*m/rms)/rms, m=mean(g*y);
 *   dg_j=sum_b g*x/rms. Degenerate rms -> NUMERICAL + zeros.
 */
void kernel_gelu_bwd(double* out, const double* grad, const double* x, size_t elements) {
    if (!out || !grad || !x) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    static const double C = 0.7978845608028654;
    static const double A = 0.044715;
    #pragma omp parallel for simd schedule(static)
    for (size_t i = 0; i < elements; i++) {
        double xi = x[i];
        double gi = grad[i];
        /* NaN propagates (fwd passes NaN through): any NaN in -> NaN out. */
        if (xi != xi) { out[i] = xi; continue; }
        if (gi != gi) { out[i] = gi; continue; }
        if (xi > 10.0) { out[i] = gi; continue; }
        if (xi < -10.0) { out[i] = 0.0; continue; }
        double x2 = xi * xi;
        double inner = C * (xi + A * xi * x2);
        double t = tanh(inner);
        double d = 0.5 * (1.0 + t) + 0.5 * xi * (1.0 - t * t) * C * (1.0 + 3.0 * A * x2);
        out[i] = gi * d;
    }
}

void kernel_layernorm_bwd(double* dx, const double* grad, const double* x, const double* gamma,
                           size_t num_instances, size_t hidden_size, double eps) {
    if (!dx || !grad || !x || !gamma) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (num_instances == 0 || hidden_size == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    int omp_err = LANCIUS_ERROR_OK;
    #pragma omp parallel for schedule(static) shared(omp_err)
    for (size_t b = 0; b < num_instances; b++) {
        const double* xb = x + b * hidden_size;
        const double* gb = grad + b * hidden_size;
        double* db = dx + b * hidden_size;
        double mean = 0.0;
        for (size_t i = 0; i < hidden_size; i++) mean += xb[i];
        mean /= hidden_size;
        double var = 0.0;
        for (size_t i = 0; i < hidden_size; i++) var += (xb[i] - mean) * (xb[i] - mean);
        var /= hidden_size;
        double denom = sqrt(var + eps);
        if (denom <= 0.0 || denom != denom) {
            #pragma omp critical
            { if (omp_err == LANCIUS_ERROR_OK) omp_err = LANCIUS_ERROR_NUMERICAL; }
            for (size_t i = 0; i < hidden_size; i++) db[i] = 0.0;
            continue;
        }
        double mg = 0.0, mgx = 0.0;
        for (size_t i = 0; i < hidden_size; i++) {
            double xhat = (xb[i] - mean) / denom;
            double dg = gb[i] * gamma[i];
            mg += dg;
            mgx += dg * xhat;
        }
        mg /= hidden_size;
        mgx /= hidden_size;
        for (size_t i = 0; i < hidden_size; i++) {
            double xhat = (xb[i] - mean) / denom;
            db[i] = (gb[i] * gamma[i] - mg - xhat * mgx) / denom;
        }
    }
    if (omp_err != LANCIUS_ERROR_OK) lancius_set_error(omp_err);
}

void kernel_layernorm_bwd_gamma(double* dgamma, const double* grad, const double* x, const double* gamma,
                                 size_t num_instances, size_t hidden_size, double eps) {
    (void)gamma;
    if (!dgamma || !grad || !x) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (num_instances == 0 || hidden_size == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    for (size_t i = 0; i < hidden_size; i++) dgamma[i] = 0.0;
    int omp_err = LANCIUS_ERROR_OK;
    #pragma omp parallel shared(omp_err)
    {
        double* local = (double*)calloc(hidden_size, sizeof(double));
        if (!local) {
            #pragma omp critical
            { if (omp_err == LANCIUS_ERROR_OK) omp_err = LANCIUS_ERROR_OOM; }
        } else {
            #pragma omp for schedule(static)
            for (size_t b = 0; b < num_instances; b++) {
                const double* xb = x + b * hidden_size;
                const double* gb = grad + b * hidden_size;
                double mean = 0.0;
                for (size_t i = 0; i < hidden_size; i++) mean += xb[i];
                mean /= hidden_size;
                double var = 0.0;
                for (size_t i = 0; i < hidden_size; i++) var += (xb[i] - mean) * (xb[i] - mean);
                var /= hidden_size;
                double denom = sqrt(var + eps);
                if (denom <= 0.0 || denom != denom) {
                    #pragma omp critical
                    { if (omp_err == LANCIUS_ERROR_OK) omp_err = LANCIUS_ERROR_NUMERICAL; }
                    continue;
                }
                for (size_t i = 0; i < hidden_size; i++) local[i] += gb[i] * (xb[i] - mean) / denom;
            }
            #pragma omp critical
            {
                for (size_t i = 0; i < hidden_size; i++) dgamma[i] += local[i];
            }
            free(local);
        }
    }
    if (omp_err != LANCIUS_ERROR_OK) lancius_set_error(omp_err);
}

void kernel_layernorm_bwd_beta(double* dbeta, const double* grad, size_t num_instances, size_t hidden_size) {
    if (!dbeta || !grad) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (num_instances == 0 || hidden_size == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    for (size_t i = 0; i < hidden_size; i++) dbeta[i] = 0.0;
    #pragma omp parallel for schedule(static)
    for (size_t b = 0; b < num_instances; b++) {
        const double* gb = grad + b * hidden_size;
        for (size_t i = 0; i < hidden_size; i++) {
            #pragma omp atomic
            dbeta[i] += gb[i];
        }
    }
}

void kernel_rmsnorm_bwd(double* dx, const double* grad, const double* x, const double* gamma,
                         size_t num_instances, size_t hidden_size, double eps) {
    if (!dx || !grad || !x || !gamma) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (num_instances == 0 || hidden_size == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    int omp_err = LANCIUS_ERROR_OK;
    #pragma omp parallel for schedule(static) shared(omp_err)
    for (size_t b = 0; b < num_instances; b++) {
        const double* xb = x + b * hidden_size;
        const double* gb = grad + b * hidden_size;
        double* db = dx + b * hidden_size;
        double sq = 0.0;
        for (size_t i = 0; i < hidden_size; i++) sq += xb[i] * xb[i];
        double rms = sqrt(sq / hidden_size + eps);
        if (rms <= 0.0 || rms != rms) {
            #pragma omp critical
            { if (omp_err == LANCIUS_ERROR_OK) omp_err = LANCIUS_ERROR_NUMERICAL; }
            for (size_t i = 0; i < hidden_size; i++) db[i] = 0.0;
            continue;
        }
        double m = 0.0;
        for (size_t i = 0; i < hidden_size; i++) m += gb[i] * xb[i] * gamma[i] / rms;
        m /= hidden_size;
        for (size_t i = 0; i < hidden_size; i++) db[i] = (gb[i] * gamma[i] - xb[i] * m / rms) / rms;
    }
    if (omp_err != LANCIUS_ERROR_OK) lancius_set_error(omp_err);
}

void kernel_rmsnorm_bwd_gamma(double* dgamma, const double* grad, const double* x, const double* gamma,
                               size_t num_instances, size_t hidden_size, double eps) {
    (void)gamma;
    if (!dgamma || !grad || !x) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (num_instances == 0 || hidden_size == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    for (size_t i = 0; i < hidden_size; i++) dgamma[i] = 0.0;
    int omp_err = LANCIUS_ERROR_OK;
    #pragma omp parallel shared(omp_err)
    {
        double* local = (double*)calloc(hidden_size, sizeof(double));
        if (!local) {
            #pragma omp critical
            { if (omp_err == LANCIUS_ERROR_OK) omp_err = LANCIUS_ERROR_OOM; }
        } else {
            #pragma omp for schedule(static)
            for (size_t b = 0; b < num_instances; b++) {
                const double* xb = x + b * hidden_size;
                const double* gb = grad + b * hidden_size;
                double sq = 0.0;
                for (size_t i = 0; i < hidden_size; i++) sq += xb[i] * xb[i];
                double rms = sqrt(sq / hidden_size + eps);
                if (rms <= 0.0 || rms != rms) {
                    #pragma omp critical
                    { if (omp_err == LANCIUS_ERROR_OK) omp_err = LANCIUS_ERROR_NUMERICAL; }
                    continue;
                }
                for (size_t i = 0; i < hidden_size; i++) local[i] += gb[i] * xb[i] / rms;
            }
            #pragma omp critical
            {
                for (size_t i = 0; i < hidden_size; i++) dgamma[i] += local[i];
            }
            free(local);
        }
    }
    if (omp_err != LANCIUS_ERROR_OK) lancius_set_error(omp_err);
}

/*
 * v11A2 Section 11:
 * FP32 matmul kernel.
 *
 * A2 correctness policy:
 *   - inputs and outputs are FP32
 *   - accumulation is FP64 for numerical stability
 */
void kernel_matmul_f32(float* out, const float* a, const float* b, size_t M, size_t K, size_t N) {
    if (!out || !a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (M == 0 || K == 0 || N == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (M > SIZE_MAX / N) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (M > SIZE_MAX / K) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (K > SIZE_MAX / N) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (M * N > SIZE_MAX / sizeof(float)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    memset(out, 0, M * N * sizeof(float));
    /* FP32 in, FP64 accumulate, single rounding to float at the end -- the
     * convention the external oracle pins (tools/audit/kernel_oracle.py).
     *
     * Loop order is IKJ over a register-blocked column tile rather than the
     * previous (r,c,k). Both forms accumulate over k in ASCENDING order in a
     * double and round to float once, so every output bit is identical; what
     * changes is that b is now read contiguously (k*N+c0+i instead of
     * k*N+c with c stepping) and the double accumulator lives in registers
     * instead of round-tripping through memory. The naive form measured 3.6
     * GFLOP/s against FP64's 12 on an AVX2 box -- slower in a wider type,
     * which was the symptom of the strided access, not of the accumulator.
     * Verified bit-identical over 12 shapes from 1x1x1 to 256x256x256 and
     * the non-multiples-of-8 tiles 17x19x23 and 65x67x71. */
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < M; r++) {
        for (size_t c0 = 0; c0 < N; c0 += 8) {
            double acc[8] = {0,0,0,0,0,0,0,0};
            size_t tile = (N - c0 < 8) ? (N - c0) : 8;
            for (size_t k = 0; k < K; k++) {
                double av = (double)a[r * K + k];
                const float* brow = b + k * N + c0;
                #pragma omp simd
                for (size_t i = 0; i < tile; i++) {
                    acc[i] += av * (double)brow[i];
                }
            }
            for (size_t i = 0; i < tile; i++) {
                out[r * N + c0 + i] = (float)acc[i];
            }
        }
    }
}

/* ---- Training-framework kernels: exp/log/sigmoid ---- */
void kernel_exp(double* out, const double* in, size_t elements) {
    if (!out || !in) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    #pragma omp parallel for simd schedule(static)
    for (size_t i = 0; i < elements; i++) out[i] = exp(in[i]);
}

void kernel_log(double* out, const double* in, size_t elements) {
    if (!out || !in) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    int bad = 0;
    for (size_t i = 0; i < elements; i++) {
        if (in[i] != in[i]) { out[i] = in[i]; continue; }
        if (!(in[i] > 0.0)) { bad = 1; out[i] = 0.0; continue; }
        out[i] = log(in[i]);
    }
    if (bad) lancius_set_error(LANCIUS_ERROR_NUMERICAL);
}

static double sigmoid_stable(double x) {
    if (x >= 0.0) { double e = exp(-x); return 1.0 / (1.0 + e); }
    { double e = exp(x); return e / (1.0 + e); }
}

void kernel_sigmoid(double* out, const double* in, size_t elements) {
    if (!out || !in) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    #pragma omp parallel for simd schedule(static)
    for (size_t i = 0; i < elements; i++) out[i] = sigmoid_stable(in[i]);
}

void kernel_exp_bwd(double* out, const double* grad, const double* y, size_t elements) {
    if (!out || !grad || !y) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    #pragma omp parallel for simd schedule(static)
    for (size_t i = 0; i < elements; i++) out[i] = grad[i] * y[i];
}

void kernel_log_bwd(double* out, const double* grad, const double* x, size_t elements) {
    if (!out || !grad || !x) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    int bad = 0;
    for (size_t i = 0; i < elements; i++) {
        if (x[i] != x[i] || grad[i] != grad[i]) { out[i] = grad[i]; continue; }
        if (!(x[i] > 0.0)) { bad = 1; out[i] = 0.0; continue; }
        out[i] = grad[i] / x[i];
    }
    if (bad) lancius_set_error(LANCIUS_ERROR_NUMERICAL);
}

void kernel_sigmoid_bwd(double* out, const double* grad, const double* y, size_t elements) {
    if (!out || !grad || !y) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    #pragma omp parallel for simd schedule(static)
    for (size_t i = 0; i < elements; i++) out[i] = grad[i] * y[i] * (1.0 - y[i]);
}

/* ---- SLICE / SLICE_BWD (generic ndim index math) ---- */
static void shape_strides(const size_t* shape, uint8_t ndim, size_t* strides) {
    size_t s = 1;
    for (int d = (int)ndim - 1; d >= 0; d--) { strides[d] = s; s *= shape[d] ? shape[d] : 1; }
}

void kernel_slice(double* out, const double* in, const size_t* in_shape, const size_t* out_shape, uint8_t ndim, uint32_t axis, uint32_t start) {
    if (!out || !in || !in_shape || !out_shape) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    size_t is[4] = {1,1,1,1}, ss[4] = {1,1,1,1};
    shape_strides(in_shape, ndim, is); shape_strides(out_shape, ndim, ss);
    size_t total = 1;
    for (uint8_t d = 0; d < ndim; d++) total *= out_shape[d] ? out_shape[d] : 1;
    for (size_t lin = 0; lin < total; lin++) {
        size_t rem = lin, ii = 0;
        for (int d = (int)ndim - 1; d >= 0; d--) {
            size_t dim = out_shape[d] ? out_shape[d] : 1;
            size_t c = rem % dim; rem /= dim;
            if ((uint32_t)d == axis) c += start;
            ii += c * is[d];
        }
        out[lin] = in[ii];
    }
}

void kernel_slice_bwd(double* out, const double* grad, const size_t* full_shape, const size_t* slice_shape, uint8_t ndim, uint32_t axis, uint32_t start) {
    if (!out || !grad || !full_shape || !slice_shape) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    size_t fs[4] = {1,1,1,1};
    shape_strides(full_shape, ndim, fs);
    size_t full_total = 1, slice_total = 1;
    for (uint8_t d = 0; d < ndim; d++) { full_total *= full_shape[d] ? full_shape[d] : 1; slice_total *= slice_shape[d] ? slice_shape[d] : 1; }
    memset(out, 0, full_total * sizeof(double));
    for (size_t lin = 0; lin < slice_total; lin++) {
        size_t rem = lin, ii = 0;
        for (int d = (int)ndim - 1; d >= 0; d--) {
            size_t dim = slice_shape[d] ? slice_shape[d] : 1;
            size_t c = rem % dim; rem /= dim;
            if ((uint32_t)d == axis) c += start;
            ii += c * fs[d];
        }
        out[ii] = grad[lin];
    }
}

/* ---- DROPOUT (deterministic hash mask; fwd/bwd recompute identically) ---- */
static double dropout_uniform(uint64_t seed, size_t i) {
    uint64_t z = seed + (uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

void kernel_dropout(double* out, const double* in, size_t elements, double p, uint64_t seed) {
    if (!out || !in) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (!(p >= 0.0 && p < 1.0)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
    double scale = 1.0 / (1.0 - p);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < elements; i++)
        out[i] = (dropout_uniform(seed, i) >= p) ? in[i] * scale : 0.0;
}

void kernel_dropout_bwd(double* out, const double* grad, size_t elements, double p, uint64_t seed) {
    if (!out || !grad) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (!(p >= 0.0 && p < 1.0)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
    double scale = 1.0 / (1.0 - p);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < elements; i++)
        out[i] = (dropout_uniform(seed, i) >= p) ? grad[i] * scale : 0.0;
}

/* ---- SWIGLU backwards: out = silu(gate) * up ---- */
static double silu_val(double x) {
    if (x != x) return x;
    if (x >= 0.0) return x / (1.0 + exp(-x));
    if (x < -500.0) return 0.0;
    { double e = exp(x); return (x * e) / (1.0 + e); }
}

void kernel_swiglu_bwd_gate(double* out, const double* grad, const double* gate, const double* up, size_t elements) {
    if (!out || !grad || !gate || !up) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    #pragma omp parallel for simd schedule(static)
    for (size_t i = 0; i < elements; i++) {
        double g = gate[i];
        double s = sigmoid_stable(g);
        double dsilu = s * (1.0 + g * (1.0 - s));
        out[i] = grad[i] * up[i] * dsilu;
    }
}

void kernel_swiglu_bwd_up(double* out, const double* grad, const double* gate, const double* up, size_t elements) {
    (void)up;
    if (!out || !grad || !gate || !up) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    #pragma omp parallel for simd schedule(static)
    for (size_t i = 0; i < elements; i++) out[i] = grad[i] * silu_val(gate[i]);
}

/* ---- ROPE backward: inverse rotation of grad (VJP of the paired rotation) ---- */
void kernel_rope_bwd(double* out, const double* grad, const double* x, size_t batch_size, size_t seq_len, size_t n_heads, size_t head_dim, int pos_offset) {
    (void)x;
    if (!out || !grad) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (batch_size == 0 || seq_len == 0 || n_heads == 0 || head_dim == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (head_dim % 2 != 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (pos_offset < 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    /* Mirrors kernel_rope layout: head vector is [Q-half | K-half], each
     * half rotated independently; VJP applies the transpose rotation. */
    for (size_t b = 0; b < batch_size; b++) {
        for (size_t s = 0; s < seq_len; s++) {
            int pos = (int)s + pos_offset;
            for (size_t h = 0; h < n_heads; h++) {
                for (size_t half = 0; half < 2; half++) {
                    for (size_t d = 0; d < head_dim; d += 2) {
                        double freq = 1.0 / pow(10000.0, (double)d / (double)head_dim);
                        double angle = pos * freq;
                        double cos_val = cos(angle);
                        double sin_val = sin(angle);
                        size_t idx = b*(seq_len*n_heads*2*head_dim) + s*(n_heads*2*head_dim) + h*(2*head_dim) + half*head_dim + d;
                        double g0 = grad[idx], g1 = grad[idx+1];
                        out[idx]   = g0 * cos_val + g1 * sin_val;
                        out[idx+1] = -g0 * sin_val + g1 * cos_val;
                    }
                }
            }
        }
    }
}

/* ---- Attention / GQA backwards (causal, layout [seq, heads, dim]) ---- */
static void attn_row_probs(const double* qrow, const double* k, size_t seq, size_t heads_kv, size_t dim, size_t hkv, size_t i, double scale, const double* mask, double* probs, double* scores) {
    double mx = -INFINITY;
    for (size_t j = 0; j <= i; j++) {
        const double* kr = k + (j * heads_kv + hkv) * dim;
        double s = 0.0;
        for (size_t d = 0; d < dim; d++) s += qrow[d] * kr[d];
        s *= scale;
        if (mask) s += mask[i * seq + j];
        scores[j] = s;
        if (s > mx) mx = s;
    }
    if (mx == -INFINITY) { /* every position masked: no probability mass */
        for (size_t j = 0; j <= i; j++) probs[j] = 0.0;
        return;
    }
    double sum = 0.0;
    for (size_t j = 0; j <= i; j++) { double e = exp(scores[j] - mx); probs[j] = e; sum += e; }
    if (!(sum > 0.0) || !isfinite(sum)) {
        for (size_t j = 0; j <= i; j++) probs[j] = 0.0;
        return;
    }
    for (size_t j = 0; j <= i; j++) probs[j] /= sum;
}

/* Shared backward core. mode: 0=dQ, 1=dK, 2=dV. hq/hkv heads; group=hq/hkv. */
static void attn_bwd_core(double* out, const double* grad, const double* q, const double* k, const double* v,
                          const double* mask, size_t seq, size_t hq, size_t hkv, size_t dim, int mode) {
    if (!out || !grad || !q || !k || !v) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (seq == 0 || hq == 0 || hkv == 0 || dim == 0 || hq % hkv != 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    size_t group = hq / hkv;
    double scale = 1.0 / sqrt((double)dim);
    double* probs = (double*)malloc(seq * sizeof(double));
    double* scores = (double*)malloc(seq * sizeof(double));
    double* dP = (double*)malloc(seq * sizeof(double));
    double* dS = (double*)malloc(seq * sizeof(double));
    if (!probs || !scores || !dP || !dS) {
        free(probs); free(scores); free(dP); free(dS);
        lancius_set_error(LANCIUS_ERROR_OOM); return;
    }
    if (mode != 0) {
        size_t oh = (mode == 1) ? hkv : hkv;
        memset(out, 0, seq * oh * dim * sizeof(double));
    } else {
        memset(out, 0, seq * hq * dim * sizeof(double));
    }
    for (size_t i = 0; i < seq; i++) {
        for (size_t h = 0; h < hq; h++) {
            size_t hk = h / group;
            const double* qrow = q + (i * hq + h) * dim;
            const double* grow = grad + (i * hq + h) * dim;
            for (size_t j = 0; j <= i; j++) {
                const double* vr = v + (j * hkv + hk) * dim;
                double dot = 0.0;
                for (size_t d = 0; d < dim; d++) dot += grow[d] * vr[d];
                dP[j] = dot;
            }
            attn_row_probs(qrow, k, seq, hkv, dim, hk, i, scale, mask, probs, scores);
            double weighted = 0.0;
            for (size_t j = 0; j <= i; j++) weighted += probs[j] * dP[j];
            for (size_t j = 0; j <= i; j++) dS[j] = probs[j] * (dP[j] - weighted);
            if (mode == 0) {
                double* oq = out + (i * hq + h) * dim;
                for (size_t j = 0; j <= i; j++) {
                    const double* kr = k + (j * hkv + hk) * dim;
                    double c = dS[j] * scale;
                    for (size_t d = 0; d < dim; d++) oq[d] += c * kr[d];
                }
            } else if (mode == 2) {
                for (size_t j = 0; j <= i; j++) {
                    double* ov = out + (j * hkv + hk) * dim;
                    double c = probs[j];
                    for (size_t d = 0; d < dim; d++) ov[d] += c * grow[d];
                }
            } else {
                for (size_t j = 0; j <= i; j++) {
                    double* ok = out + (j * hkv + hk) * dim;
                    double c = dS[j] * scale;
                    for (size_t d = 0; d < dim; d++) ok[d] += c * qrow[d];
                }
            }
        }
    }
    free(probs); free(scores); free(dP); free(dS);
}

void kernel_attention_bwd_q(double* out, const double* grad, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads, size_t head_dim) {
    attn_bwd_core(out, grad, q, k, v, NULL, seq_len, n_heads, n_heads, head_dim, 0);
}
void kernel_attention_bwd_k(double* out, const double* grad, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads, size_t head_dim) {
    attn_bwd_core(out, grad, q, k, v, NULL, seq_len, n_heads, n_heads, head_dim, 1);
}
void kernel_attention_bwd_v(double* out, const double* grad, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads, size_t head_dim) {
    attn_bwd_core(out, grad, q, k, v, NULL, seq_len, n_heads, n_heads, head_dim, 2);
}
void kernel_attention_bwd_q_masked(double* out, const double* grad, const double* q, const double* k, const double* v, const double* mask, size_t seq_len, size_t n_heads, size_t head_dim) {
    if (!mask) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    attn_bwd_core(out, grad, q, k, v, mask, seq_len, n_heads, n_heads, head_dim, 0);
}
void kernel_attention_bwd_k_masked(double* out, const double* grad, const double* q, const double* k, const double* v, const double* mask, size_t seq_len, size_t n_heads, size_t head_dim) {
    if (!mask) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    attn_bwd_core(out, grad, q, k, v, mask, seq_len, n_heads, n_heads, head_dim, 1);
}
void kernel_attention_bwd_v_masked(double* out, const double* grad, const double* q, const double* k, const double* v, const double* mask, size_t seq_len, size_t n_heads, size_t head_dim) {
    if (!mask) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    attn_bwd_core(out, grad, q, k, v, mask, seq_len, n_heads, n_heads, head_dim, 2);
}
void kernel_gqa_bwd_q(double* out, const double* grad, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads_q, size_t n_heads_kv, size_t head_dim) {
    attn_bwd_core(out, grad, q, k, v, NULL, seq_len, n_heads_q, n_heads_kv, head_dim, 0);
}
void kernel_gqa_bwd_k(double* out, const double* grad, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads_q, size_t n_heads_kv, size_t head_dim) {
    attn_bwd_core(out, grad, q, k, v, NULL, seq_len, n_heads_q, n_heads_kv, head_dim, 1);
}
void kernel_gqa_bwd_v(double* out, const double* grad, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads_q, size_t n_heads_kv, size_t head_dim) {
    attn_bwd_core(out, grad, q, k, v, NULL, seq_len, n_heads_q, n_heads_kv, head_dim, 2);
}

/* ---- Fused linear+bias+activation (out = act(A@W + b), 2-D) ---- */
static void kernel_linear_act(double* out, const double* a, const double* w, const double* bias,
                              size_t M, size_t K, size_t N, int gelu_mode) {
    if (!out || !a || !w || !bias) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    const double sqrt_2_over_pi = 0.7978845608028654;
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < M; r++) {
        for (size_t c = 0; c < N; c++) {
            double acc = bias[c];
            for (size_t k = 0; k < K; k++) acc += a[r * K + k] * w[k * N + c];
            if (gelu_mode) {
                if (acc != acc) { out[r * N + c] = acc; continue; }
                if (acc > 10.0) out[r * N + c] = acc;
                else if (acc < -10.0) out[r * N + c] = 0.0;
                else out[r * N + c] = 0.5 * acc * (1.0 + tanh(sqrt_2_over_pi * (acc + 0.044715 * acc * acc * acc)));
            } else {
                out[r * N + c] = tanh(acc);
            }
        }
    }
}

void kernel_linear_tanh(double* out, const double* a, const double* w, const double* bias, size_t M, size_t K, size_t N) {
    kernel_linear_act(out, a, w, bias, M, K, N, 0);
}

void kernel_linear_gelu(double* out, const double* a, const double* w, const double* bias, size_t M, size_t K, size_t N) {
    kernel_linear_act(out, a, w, bias, M, K, N, 1);
}

/* ---- Sparse/integer-target cross-entropy (generation line) ---- */
/*
 * The one-hot CROSS_ENTROPY path needs [R,C] targets. At a real LM's
 * vocabulary this is gigabytes per batch, so this pair takes the target
 * class index directly. Contract:
 *   - ids are integer-valued doubles in [0, classes) or ignore_index
 *   - forward is the mean NLL over valid rows (ignore rows contribute 0)
 *   - backward writes dL/dlogits = grad_out * (softmax - onehot) / valid
 *   - non-finite logits, corrupt ids, and zero valid rows are NUMERICAL
 *     (silent skips would train on a lie)
 */
static int ce_tokens_validate_id(double idv, size_t classes, double ignore_index, size_t* out_id, int* out_ignore) {
    *out_ignore = 0;
    if (idv == ignore_index) { *out_ignore = 1; return 0; }
    if (!isfinite(idv) || idv < 0.0 || idv >= (double)classes) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    if (floor(idv) != idv) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    *out_id = (size_t)idv;
    return 0;
}

int kernel_ce_tokens_fwd(double* out_loss, const double* logits, const double* ids,
                         size_t rows, size_t classes, double ignore_index,
                         size_t* out_valid_rows) {
    if (!out_loss || !logits || !ids) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (rows == 0 || classes == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }

    size_t valid = 0;
    double total = 0.0;
    for (size_t r = 0; r < rows; r++) {
        size_t target = 0;
        int ignore = 0;
        if (ce_tokens_validate_id(ids[r], classes, ignore_index, &target, &ignore) != 0) return -1;
        if (ignore) continue;

        const double* row = logits + r * classes;
        double m = row[0];
        if (!isfinite(m)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        for (size_t c = 1; c < classes; c++) {
            if (!isfinite(row[c])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
            if (row[c] > m) m = row[c];
        }
        double sum = 0.0;
        for (size_t c = 0; c < classes; c++) sum += exp(row[c] - m);
        if (!(sum > 0.0) || !isfinite(sum)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }

        /* Shifted log-prob: keeps precision when all logits share a large offset. */
        double log_prob = (row[target] - m) - log(sum);
        if (!isfinite(log_prob)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        total -= log_prob;
        valid++;
    }
    if (valid == 0) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }

    *out_loss = total / (double)valid;
    if (!isfinite(*out_loss)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (out_valid_rows) *out_valid_rows = valid;
    return 0;
}

int kernel_ce_tokens_rows_fwd(double* out_rows, const double* logits, const double* ids,
                              size_t rows, size_t classes, double ignore_index,
                              size_t* out_valid_rows) {
    if (!out_rows || !logits || !ids) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (rows == 0 || classes == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    size_t valid = 0;
    for (size_t r = 0; r < rows; r++) {
        size_t target = 0;
        int ignore = 0;
        if (ce_tokens_validate_id(ids[r], classes, ignore_index, &target, &ignore) != 0) return -1;
        if (ignore) { out_rows[r] = 0.0; continue; }
        const double* row = logits + r * classes;
        double m = row[0];
        if (!isfinite(m)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        for (size_t c = 1; c < classes; c++) {
            if (!isfinite(row[c])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
            if (row[c] > m) m = row[c];
        }
        double sum = 0.0;
        for (size_t c = 0; c < classes; c++) sum += exp(row[c] - m);
        if (!(sum > 0.0) || !isfinite(sum)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        double log_prob = (row[target] - m) - log(sum);
        if (!isfinite(log_prob)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        out_rows[r] = -log_prob;
        valid++;
    }
    if (out_valid_rows) *out_valid_rows = valid;
    return 0;
}

int kernel_ce_tokens_rows_bwd(double* dlogits, const double* logits, const double* ids,
                              const double* grad_rows, size_t rows, size_t classes,
                              double ignore_index) {
    if (!dlogits || !logits || !ids || !grad_rows) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (rows == 0 || classes == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    for (size_t r = 0; r < rows; r++) {
        size_t target = 0;
        int ignore = 0;
        if (ce_tokens_validate_id(ids[r], classes, ignore_index, &target, &ignore) != 0) return -1;
        if (!isfinite(grad_rows[r])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        double* drow = dlogits + r * classes;
        if (ignore) {
            for (size_t c = 0; c < classes; c++) drow[c] = 0.0;
            continue;
        }
        const double* row = logits + r * classes;
        double m = row[0];
        if (!isfinite(m)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        for (size_t c = 1; c < classes; c++) {
            if (!isfinite(row[c])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
            if (row[c] > m) m = row[c];
        }
        double sum = 0.0;
        for (size_t c = 0; c < classes; c++) sum += exp(row[c] - m);
        if (!(sum > 0.0) || !isfinite(sum)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        for (size_t c = 0; c < classes; c++) {
            double sm = exp(row[c] - m) / sum;
            double onehot = (c == target) ? 1.0 : 0.0;
            drow[c] = (sm - onehot) * grad_rows[r];
        }
    }
    return 0;
}

/* Row-wise log-softmax over the last axis.  The subtraction of the row
 * maximum happens on the logits; log(softmax(x)) is never evaluated, so an
 * entry whose probability underflows to 0 still has a finite log-probability
 * (x - lse) and 0 * log p stays 0 instead of 0 * -inf = NaN. */
int kernel_log_softmax(double* out, const double* in, size_t rows, size_t cols) {
    if (!out || !in) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (rows == 0 || cols == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    for (size_t r = 0; r < rows; r++) {
        const double* x = in + r * cols;
        double* y = out + r * cols;
        double m = x[0];
        if (!isfinite(m)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        for (size_t c = 1; c < cols; c++) {
            if (!isfinite(x[c])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
            if (x[c] > m) m = x[c];
        }
        double sum = 0.0;
        for (size_t c = 0; c < cols; c++) sum += exp(x[c] - m);
        if (!(sum > 0.0) || !isfinite(sum)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        double lse = m + log(sum);
        if (!isfinite(lse)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        for (size_t c = 0; c < cols; c++) {
            y[c] = x[c] - lse;
            if (!isfinite(y[c])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        }
    }
    return 0;
}

/* VJP of log_softmax: dx = dy - softmax(x) * sum_c dy, with
 * softmax(x) = exp(logp) taken from the forward log-probabilities. */
int kernel_log_softmax_bwd(double* out, const double* grad, const double* logp,
                           size_t rows, size_t cols) {
    if (!out || !grad || !logp) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (rows == 0 || cols == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    for (size_t r = 0; r < rows; r++) {
        const double* dy = grad + r * cols;
        const double* lp = logp + r * cols;
        double* d = out + r * cols;
        double sum = 0.0;
        for (size_t c = 0; c < cols; c++) {
            if (!isfinite(dy[c]) || !isfinite(lp[c])) {
                lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1;
            }
            sum += dy[c];
        }
        for (size_t c = 0; c < cols; c++) {
            double p = exp(lp[c]);
            d[c] = dy[c] - p * sum;
            if (!isfinite(d[c])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        }
    }
    return 0;
}

int kernel_ce_tokens_bwd(double* dlogits, const double* logits, const double* ids,
                         size_t rows, size_t classes, double grad_out,
                         double ignore_index) {
    if (!dlogits || !logits || !ids) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (rows == 0 || classes == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (!isfinite(grad_out)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }

    /* First pass: validate + count, so the mean scale is known before writing. */
    size_t valid = 0;
    for (size_t r = 0; r < rows; r++) {
        size_t target = 0;
        int ignore = 0;
        if (ce_tokens_validate_id(ids[r], classes, ignore_index, &target, &ignore) != 0) return -1;
        if (!ignore) valid++;
    }
    if (valid == 0) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }

    const double scale = grad_out / (double)valid;
    for (size_t r = 0; r < rows; r++) {
        size_t target = 0;
        int ignore = 0;
        if (ce_tokens_validate_id(ids[r], classes, ignore_index, &target, &ignore) != 0) return -1;
        double* drow = dlogits + r * classes;
        if (ignore) {
            memset(drow, 0, classes * sizeof(double));
            continue;
        }
        const double* row = logits + r * classes;
        double m = row[0];
        if (!isfinite(m)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        for (size_t c = 1; c < classes; c++) {
            if (!isfinite(row[c])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
            if (row[c] > m) m = row[c];
        }
        double sum = 0.0;
        for (size_t c = 0; c < classes; c++) sum += exp(row[c] - m);
        if (!(sum > 0.0) || !isfinite(sum)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }

        for (size_t c = 0; c < classes; c++) {
            drow[c] = (exp(row[c] - m) / sum) * scale;
        }
        drow[target] -= scale;
    }
    return 0;
}

void kernel_attention_kv_cache_paged_batched(double* out, const double* q,
                                             const double* k_pool, const double* v_pool,
                                             const uint32_t* block_table, size_t blocks_per_seq,
                                             const size_t* seq_lens, size_t block_size,
                                             size_t batch, size_t n_heads, size_t head_dim) {
    if (!out || !q || !k_pool || !v_pool || !block_table || !seq_lens) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (batch == 0 || block_size == 0 || n_heads == 0 || head_dim == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (n_heads > SIZE_MAX / head_dim) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    size_t hidden = n_heads * head_dim;
    for (size_t b = 0; b < batch; b++) {
        kernel_attention_kv_cache_paged(out + b * hidden, q + b * hidden, k_pool, v_pool,
                                        block_table + b * blocks_per_seq, block_size,
                                        seq_lens[b], n_heads, head_dim);
        if (lancius_get_error() != LANCIUS_ERROR_OK) return;
    }
}

void kernel_gqa_kv_cache_paged_batched(double* out, const double* q,
                                       const double* k_pool, const double* v_pool,
                                       const uint32_t* block_table, size_t blocks_per_seq,
                                       const size_t* seq_lens, size_t block_size,
                                       size_t batch, size_t n_heads_q, size_t n_heads_kv,
                                       size_t head_dim) {
    if (!out || !q || !k_pool || !v_pool || !block_table || !seq_lens) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (batch == 0 || block_size == 0 || n_heads_q == 0 || n_heads_kv == 0 || head_dim == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (n_heads_q % n_heads_kv != 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (n_heads_q > SIZE_MAX / head_dim) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    size_t hidden_q = n_heads_q * head_dim;
    for (size_t b = 0; b < batch; b++) {
        kernel_gqa_kv_cache_paged(out + b * hidden_q, q + b * hidden_q, k_pool, v_pool,
                                  block_table + b * blocks_per_seq, block_size,
                                  seq_lens[b], n_heads_q, n_heads_kv, head_dim);
        if (lancius_get_error() != LANCIUS_ERROR_OK) return;
    }
}

/* ---- INT8 matmul (quantized inference) ----
 * out[r,c] = scale_a * scale_b * sum_k a[r,k] * b[k,c], with int64
 * accumulation (32-bit partial sums, widened per block: a 32-term int8
 * dot is at most 32*128*128 = 524288, and int64 removes the K limit). */

#if defined(__AVX2__)
static inline int64_t hsum_i32_256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return (int64_t)_mm_cvtsi128_si32(s);
}
#endif

static int64_t dot_i8_strided_b(const int8_t* a, const int8_t* b, size_t k, size_t stride) {
    int64_t acc = 0;
    for (size_t i = 0; i < k; i++) acc += (int64_t)a[i] * (int64_t)b[i * stride];
    return acc;
}

int64_t kernel_dot_i8(const int8_t* a, const int8_t* b, size_t k) {
    if (!a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return 0; }
    int64_t acc = 0;
    size_t i = 0;
#if defined(__AVX2__)
    for (; i + 32 <= k; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i*)(b + i));
        __m256i a_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(va));
        __m256i a_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(va, 1));
        __m256i b_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vb));
        __m256i b_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vb, 1));
        __m256i p = _mm256_add_epi32(_mm256_madd_epi16(a_lo, b_lo),
                                    _mm256_madd_epi16(a_hi, b_hi));
        __m128i lo = _mm256_castsi256_si128(p);
        __m128i hi = _mm256_extracti128_si256(p, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        acc += _mm_cvtsi128_si32(s);
    }
#endif
    for (; i < k; i++) acc += (int64_t)a[i] * (int64_t)b[i];
    return acc;
}

void kernel_matmul_int8(double* out, const int8_t* a, const int8_t* b,
                        size_t M, size_t K, size_t N, double scale_a, double scale_b) {
    if (!out || !a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (M == 0 || K == 0 || N == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (!isfinite(scale_a) || !isfinite(scale_b)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
    if (M > SIZE_MAX / K || K > SIZE_MAX / N || M > SIZE_MAX / N ||
        M * N > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    double final_scale = scale_a * scale_b;

#if defined(__AVX2__)
    /* Row-major, 8 columns per vector. int32 lane sums are widened into int64
     * every 64 terms, so a lane sum never exceeds 64*128*128 and any K is
     * exact. */
    #if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
    #endif
    for (size_t r = 0; r < M; r++) {
        const int8_t* arow = a + r * K;
        for (size_t c0 = 0; c0 < N; c0 += 8) {
            size_t cols = (N - c0 < 8) ? (N - c0) : 8;
            if (cols == 8) {
                __m256i acc_lo = _mm256_setzero_si256();
                __m256i acc_hi = _mm256_setzero_si256();
                for (size_t k0 = 0; k0 < K; k0 += 64) {
                    size_t kend = (K - k0 < 64) ? K : k0 + 64;
                    __m256i acc = _mm256_setzero_si256();
                    for (size_t k = k0; k < kend; k++) {
                        __m128i b8 = _mm_loadl_epi64((const __m128i*)(b + k * N + c0));
                        __m256i b32 = _mm256_cvtepi8_epi32(b8);
                        __m256i av = _mm256_set1_epi32((int)arow[k]);
                        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(av, b32));
                    }
                    acc_lo = _mm256_add_epi64(acc_lo, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc)));
                    acc_hi = _mm256_add_epi64(acc_hi, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(acc, 1)));
                }
                int64_t t[8];
                _mm256_storeu_si256((__m256i*)t, acc_lo);
                _mm256_storeu_si256((__m256i*)(t + 4), acc_hi);
                for (size_t j = 0; j < 8; j++)
                    out[r * N + c0 + j] = (double)t[j] * final_scale;
            } else {
                for (size_t cc = c0; cc < c0 + cols; cc++)
                    out[r * N + cc] = (double)dot_i8_strided_b(arow, b + cc, K, N) * final_scale;
            }
        }
    }
#else
    #if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
    #endif
    for (size_t r = 0; r < M; r++) {
        for (size_t c = 0; c < N; c++) {
            out[r * N + c] = (double)dot_i8_strided_b(a + r * K, b + c, K, N) * final_scale;
        }
    }
#endif
}

/* ---- native FP32 forward kernels ---- */

void kernel_add_f32(float* out, const float* a, const float* b, size_t n) {
    if (!out || !a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    for (size_t i = 0; i < n; i++) out[i] = a[i] + b[i];
}

void kernel_mul_f32(float* out, const float* a, const float* b, size_t n) {
    if (!out || !a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    for (size_t i = 0; i < n; i++) out[i] = a[i] * b[i];
}

void kernel_gelu_f32(float* out, const float* in, size_t n) {
    if (!out || !in) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    const float sqrt_2_over_pi = 0.7978845608028654f;
    #pragma omp simd
    for (size_t i = 0; i < n; i++) {
        float x = in[i];
        if (x != x) { out[i] = x; continue; }
        if (x > 10.0f) { out[i] = x; continue; }
        if (x < -10.0f) { out[i] = 0.0f; continue; }
        out[i] = 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + 0.044715f * x * x * x)));
    }
}

void kernel_softmax_f32(float* out, const float* in, size_t rows, size_t cols) {
    if (!out || !in) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (rows == 0 || cols == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    for (size_t r = 0; r < rows; r++) {
        const float* x = in + r * cols;
        float* y = out + r * cols;
        float m = x[0];
        for (size_t c = 1; c < cols; c++) if (x[c] > m) m = x[c];
        float sum = 0.0f;
        for (size_t c = 0; c < cols; c++) { y[c] = expf(x[c] - m); sum += y[c]; }
        if (!(sum > 0.0f) || !isfinite((double)sum)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
        for (size_t c = 0; c < cols; c++) y[c] /= sum;
    }
}

void kernel_rmsnorm_f32(float* out, const float* in, const float* gamma,
                        size_t num_instances, size_t hidden_size, float eps) {
    if (!out || !in || !gamma) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (num_instances == 0 || hidden_size == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    for (size_t i = 0; i < num_instances; i++) {
        const float* row = in + i * hidden_size;
        float* orow = out + i * hidden_size;
        float sq = 0.0f;
        for (size_t j = 0; j < hidden_size; j++) sq += row[j] * row[j];
        float rms = sqrtf(sq / (float)hidden_size + eps);
        if (rms <= 0.0f || rms != rms) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
        float inv = 1.0f / rms;
        for (size_t j = 0; j < hidden_size; j++) orow[j] = (row[j] * inv) * gamma[j];
    }
}

void kernel_attention_f32(float* out, const float* q, const float* k, const float* v,
                          size_t seq_len, size_t n_heads, size_t head_dim) {
    if (!out || !q || !k || !v) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (seq_len == 0 || n_heads == 0 || head_dim == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    float scale = 1.0f / sqrtf((float)head_dim);
    #pragma omp parallel for collapse(2) schedule(static)
    for (size_t i = 0; i < seq_len; i++) {
        for (size_t h = 0; h < n_heads; h++) {
            float* out_row = out + (i * n_heads + h) * head_dim;
            for (size_t d = 0; d < head_dim; d++) out_row[d] = 0.0f;
            float m_i = -INFINITY;
            float l_i = 0.0f;
            for (size_t j = 0; j <= i; j++) {
                const float* q_row = q + (i * n_heads + h) * head_dim;
                const float* k_row = k + (j * n_heads + h) * head_dim;
                const float* v_row = v + (j * n_heads + h) * head_dim;
                float s_ij = 0.0f;
                #pragma omp simd
                for (size_t d = 0; d < head_dim; d++) s_ij += q_row[d] * k_row[d];
                s_ij *= scale;
                float m_new = (s_ij > m_i) ? s_ij : m_i;
                float correction, p_ij;
                if (m_new == -INFINITY) { correction = 1.0f; p_ij = 0.0f; }
                else { correction = expf(m_i - m_new); p_ij = expf(s_ij - m_new); }
                l_i = l_i * correction + p_ij;
                #pragma omp simd
                for (size_t d = 0; d < head_dim; d++)
                    out_row[d] = out_row[d] * correction + p_ij * v_row[d];
                m_i = m_new;
            }
            if (l_i != l_i) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); continue; }
            if (l_i > 0.0f) {
                float inv = 1.0f / l_i;
                for (size_t d = 0; d < head_dim; d++) out_row[d] *= inv;
            }
        }
    }
}

void kernel_matmul_batched_f32(float* out, const float* a, const float* b,
                               size_t batches, size_t M, size_t K, size_t N) {
    if (!out || !a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (batches == 0 || M == 0 || K == 0 || N == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (M > SIZE_MAX / K || K > SIZE_MAX / N || batches > SIZE_MAX / (M * K) ||
        batches > SIZE_MAX / (K * N) || batches > SIZE_MAX / (M * N)) {
        lancius_set_error(LANCIUS_ERROR_OVERFLOW); return;
    }
    for (size_t bt = 0; bt < batches; bt++) {
        const float* A = a + bt * M * K;
        const float* B = b + bt * K * N;
        float* C = out + bt * M * N;
        for (size_t r = 0; r < M; r++) {
            for (size_t c = 0; c < N; c++) C[r * N + c] = 0.0f;
            for (size_t k = 0; k < K; k++) {
                float val = A[r * K + k];
                #pragma omp simd
                for (size_t c = 0; c < N; c++) C[r * N + c] += val * B[k * N + c];
            }
        }
    }
}

void kernel_transpose_batched_f32(float* out, const float* a,
                                  size_t B, size_t R, size_t C) {
    if (!out || !a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (B == 0 || R == 0 || C == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (B > SIZE_MAX / R || B * R > SIZE_MAX / C) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    for (size_t b = 0; b < B; b++)
        for (size_t r = 0; r < R; r++)
            for (size_t c = 0; c < C; c++)
                out[(b * C + c) * R + r] = a[(b * R + r) * C + c];
}

void kernel_relu_bwd_f32(float* out, const float* grad, const float* fwd, size_t n) {
    if (!out || !grad || !fwd) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    for (size_t i = 0; i < n; i++) out[i] = fwd[i] > 0.0f ? grad[i] : 0.0f;
}

void kernel_gelu_bwd_f32(float* out, const float* grad, const float* x, size_t n) {
    if (!out || !grad || !x) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    const float c = 0.7978845608028654f;
    const float k = 0.044715f;
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        if (v != v) { out[i] = v; continue; }
        if (v > 10.0f) { out[i] = grad[i]; continue; }
        if (v < -10.0f) { out[i] = 0.0f; continue; }
        float t = tanhf(c * (v + k * v * v * v));
        float dt = 1.0f - t * t;
        float d = 0.5f * (1.0f + t) + 0.5f * v * dt * c * (1.0f + 3.0f * k * v * v);
        out[i] = grad[i] * d;
    }
}

void kernel_softmax_bwd_f32(float* out, const float* dy, const float* y, size_t rows, size_t cols) {
    if (!out || !dy || !y) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (rows == 0 || cols == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    for (size_t r = 0; r < rows; r++) {
        const float* dyr = dy + r * cols;
        const float* yr = y + r * cols;
        float* orow = out + r * cols;
        float dot = 0.0f;
        for (size_t c = 0; c < cols; c++) dot += dyr[c] * yr[c];
        for (size_t c = 0; c < cols; c++) orow[c] = yr[c] * (dyr[c] - dot);
    }
}

void kernel_tanh_bwd_f32(float* out, const float* grad, const float* y, size_t n) {
    if (!out || !grad || !y) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    for (size_t i = 0; i < n; i++) out[i] = grad[i] * (1.0f - y[i] * y[i]);
}

void kernel_exp_bwd_f32(float* out, const float* grad, const float* y, size_t n) {
    if (!out || !grad || !y) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    for (size_t i = 0; i < n; i++) out[i] = grad[i] * y[i];
}

void kernel_log_bwd_f32(float* out, const float* grad, const float* x, size_t n) {
    if (!out || !grad || !x) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    for (size_t i = 0; i < n; i++) {
        if (!(x[i] > 0.0f)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
        out[i] = grad[i] / x[i];
    }
}

void kernel_sigmoid_bwd_f32(float* out, const float* grad, const float* y, size_t n) {
    if (!out || !grad || !y) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    for (size_t i = 0; i < n; i++) out[i] = grad[i] * y[i] * (1.0f - y[i]);
}

/* FP32 twin of attn_bwd_core (same causal masked-softmax math in float). */
static void attn_bwd_core_f32(float* out, const float* grad, const float* q, const float* k,
                             const float* v, size_t seq, size_t hq, size_t hkv, size_t dim, int mode) {
    if (!out || !grad || !q || !k || !v) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (seq == 0 || hq == 0 || hkv == 0 || dim == 0 || hq % hkv != 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    size_t group = hq / hkv;
    float scale = 1.0f / sqrtf((float)dim);
    float* probs = (float*)malloc(seq * sizeof(float));
    float* scores = (float*)malloc(seq * sizeof(float));
    float* dP = (float*)malloc(seq * sizeof(float));
    float* dS = (float*)malloc(seq * sizeof(float));
    if (!probs || !scores || !dP || !dS) {
        free(probs); free(scores); free(dP); free(dS);
        lancius_set_error(LANCIUS_ERROR_OOM); return;
    }
    if (mode == 0) memset(out, 0, seq * hq * dim * sizeof(float));
    else memset(out, 0, seq * hkv * dim * sizeof(float));

    for (size_t i = 0; i < seq; i++) {
        for (size_t h = 0; h < hq; h++) {
            size_t hk = h / group;
            const float* qrow = q + (i * hq + h) * dim;
            const float* grow = grad + (i * hq + h) * dim;
            for (size_t j = 0; j <= i; j++) {
                const float* vr = v + (j * hkv + hk) * dim;
                float dot = 0.0f;
                for (size_t d = 0; d < dim; d++) dot += grow[d] * vr[d];
                dP[j] = dot;
            }
            float mx = -INFINITY;
            for (size_t j = 0; j <= i; j++) {
                const float* kr = k + (j * hkv + hk) * dim;
                float sc = 0.0f;
                for (size_t d = 0; d < dim; d++) sc += qrow[d] * kr[d];
                sc *= scale;
                scores[j] = sc;
                if (sc > mx) mx = sc;
            }
            float sum = 0.0f;
            for (size_t j = 0; j <= i; j++) { probs[j] = expf(scores[j] - mx); sum += probs[j]; }
            if (!(sum > 0.0f) || !isfinite((double)sum)) {
                for (size_t j = 0; j <= i; j++) probs[j] = 0.0f;
            } else {
                for (size_t j = 0; j <= i; j++) probs[j] /= sum;
            }
            float weighted = 0.0f;
            for (size_t j = 0; j <= i; j++) weighted += probs[j] * dP[j];
            for (size_t j = 0; j <= i; j++) dS[j] = probs[j] * (dP[j] - weighted);
            if (mode == 0) {
                float* oq = out + (i * hq + h) * dim;
                for (size_t j = 0; j <= i; j++) {
                    const float* kr = k + (j * hkv + hk) * dim;
                    float coef = dS[j] * scale;
                    for (size_t d = 0; d < dim; d++) oq[d] += coef * kr[d];
                }
            } else if (mode == 2) {
                for (size_t j = 0; j <= i; j++) {
                    float* ov = out + (j * hkv + hk) * dim;
                    float coef = probs[j];
                    for (size_t d = 0; d < dim; d++) ov[d] += coef * grow[d];
                }
            } else {
                for (size_t j = 0; j <= i; j++) {
                    float* ok = out + (j * hkv + hk) * dim;
                    float coef = dS[j] * scale;
                    for (size_t d = 0; d < dim; d++) ok[d] += coef * qrow[d];
                }
            }
        }
    }
    free(probs); free(scores); free(dP); free(dS);
}

void kernel_attention_bwd_q_f32(float* out, const float* grad, const float* q, const float* k,
                                const float* v, size_t seq_len, size_t n_heads, size_t head_dim) {
    attn_bwd_core_f32(out, grad, q, k, v, seq_len, n_heads, n_heads, head_dim, 0);
}
void kernel_attention_bwd_k_f32(float* out, const float* grad, const float* q, const float* k,
                                const float* v, size_t seq_len, size_t n_heads, size_t head_dim) {
    attn_bwd_core_f32(out, grad, q, k, v, seq_len, n_heads, n_heads, head_dim, 1);
}
void kernel_attention_bwd_v_f32(float* out, const float* grad, const float* q, const float* k,
                                const float* v, size_t seq_len, size_t n_heads, size_t head_dim) {
    attn_bwd_core_f32(out, grad, q, k, v, seq_len, n_heads, n_heads, head_dim, 2);
}
