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
     * twin below already parallelises; FP64 was the missed hot path. */
    #if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
    #endif
    for(size_t r=0; r<M; r++) {
        for(size_t k=0; k<K; k++) {
            double val = a[r*K + k];
            #if defined(_OPENMP)
            #pragma omp simd
            #endif
            for(size_t c=0; c<N; c++) {
                out[r*N + c] += val * b[k*N + c];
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
    memset(out, 0, N*C_in*H_in*W_in*sizeof(double));
    /* Despot audit: lancius_set_error() is _Thread_local, so errors set
     * inside OpenMP workers are invisible to the caller. Propagate via
     * a shared flag re-set by the master after the parallel region. */
    int omp_err_bwd_in = LANCIUS_ERROR_OK;
    #if defined(_OPENMP)
    #pragma omp parallel shared(omp_err_bwd_in)
    #endif
    {
        double* local_in = (double*)calloc(N*C_in*H_in*W_in, sizeof(double));
        if (!local_in) {
            #if defined(_OPENMP)
            #pragma omp critical
            #endif
            { if (omp_err_bwd_in == LANCIUS_ERROR_OK) omp_err_bwd_in = LANCIUS_ERROR_OOM; }
        }
        else {
            #if defined(_OPENMP)
            #pragma omp for collapse(2) schedule(static)
            #endif
            for(size_t ni=0; ni<N; ni++) {
                for(size_t co=0; co<C_out; co++) {
                    for(size_t ho=0; ho<H_out; ho++) {
                        for(size_t wo=0; wo<W_out; wo++) {
                            size_t grad_idx = ni*(C_out*H_out*W_out) + co*(H_out*W_out) + ho*W_out + wo;
                            double g = grad[grad_idx];
                            for(size_t ci=0; ci<C_in; ci++) {
                                for(size_t kh=0; kh<K_h; kh++) {
                                    for(size_t kw=0; kw<K_w; kw++) {
                                        int64_t ih = (int64_t)ho * (int64_t)stride - (int64_t)pad + (int64_t)kh;
                                        int64_t iw = (int64_t)wo * (int64_t)stride - (int64_t)pad + (int64_t)kw;
                                        if(ih >= 0 && (uint64_t)ih < (uint64_t)H_in && iw >= 0 && (uint64_t)iw < (uint64_t)W_in) {
                                            size_t in_idx = ni*(C_in*H_in*W_in) + ci*(H_in*W_in) + ((size_t)ih)*W_in + ((size_t)iw);
                                            size_t w_idx = co*(C_in*K_h*K_w) + ci*(K_h*K_w) + kh*K_w + kw;
                                            local_in[in_idx] += g * w[w_idx];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            #if defined(_OPENMP)
            #pragma omp critical
            #endif
            {
                for(size_t i=0; i<N*C_in*H_in*W_in; i++) out[i] += local_in[i];
            }
            free(local_in);
        }
    }
    if (omp_err_bwd_in != LANCIUS_ERROR_OK) lancius_set_error(omp_err_bwd_in);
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
    memset(out, 0, w_elems * sizeof(double));

    // TITANIUM THREAD-LOCAL ACCUMULATOR: Prevents OpenMP race conditions on weight gradients
    int omp_err_bwd_w = LANCIUS_ERROR_OK;
    #if defined(_OPENMP)
    #pragma omp parallel shared(omp_err_bwd_w)
    #endif
    {
        double* local_w = (double*)calloc(w_elems, sizeof(double));
        if(!local_w) {
            #if defined(_OPENMP)
            #pragma omp critical
            #endif
            { if (omp_err_bwd_w == LANCIUS_ERROR_OK) omp_err_bwd_w = LANCIUS_ERROR_OOM; }
        }
        else {
            #if defined(_OPENMP)
            #pragma omp for collapse(2) schedule(static)
            #endif
            for(size_t ni=0; ni<N; ni++) {
                for(size_t co=0; co<C_out; co++) {
                    for(size_t ho=0; ho<H_out; ho++) {
                        for(size_t wo=0; wo<W_out; wo++) {
                            size_t grad_idx = ni*(C_out*H_out*W_out) + co*(H_out*W_out) + ho*W_out + wo;
                            double g = grad[grad_idx];
                            for(size_t ci=0; ci<C_in; ci++) {
                                for(size_t kh=0; kh<K_h; kh++) {
                                    for(size_t kw=0; kw<K_w; kw++) {
                                        int64_t ih = (int64_t)ho * (int64_t)stride - (int64_t)pad + (int64_t)kh;
                                        int64_t iw = (int64_t)wo * (int64_t)stride - (int64_t)pad + (int64_t)kw;
                                        if(ih >= 0 && (uint64_t)ih < (uint64_t)H_in && iw >= 0 && (uint64_t)iw < (uint64_t)W_in) {
                                            size_t in_idx = ni*(C_in*H_in*W_in) + ci*(H_in*W_in) + ((size_t)ih)*W_in + ((size_t)iw);
                                            size_t w_idx = co*(C_in*K_h*K_w) + ci*(K_h*K_w) + kh*K_w + kw;
                                            local_w[w_idx] += g * in[in_idx];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            #if defined(_OPENMP)
            #pragma omp critical
            #endif
            {
                for(size_t i=0; i<w_elems; i++) out[i] += local_w[i];
            }
            free(local_w);
        }
    }
    if (omp_err_bwd_w != LANCIUS_ERROR_OK) lancius_set_error(omp_err_bwd_w);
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
void kernel_attention(double* out, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads, size_t head_dim) {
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

                    double m_new = (s_ij > m_i) ? s_ij : m_i;
                    double correction = exp(m_i - m_new);
                    double p_ij = exp(s_ij - m_new);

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


// =====================================================================
// V10S TRANSFORMER MANDATE: AUTOREGRESSIVE KV-CACHE ATTENTION
// =====================================================================
void kernel_attention_kv_cache(double* out, const double* q, const double* k_cache, const double* v_cache,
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
            for(size_t d=0; d<head_dim; d++) {
                size_t q_idx = h * head_dim + d;
                size_t k_idx = j * hidden_size + h * head_dim + d;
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
                size_t v_idx = j * hidden_size + h * head_dim + d;
                sum += scores[j] * v_cache[v_idx];
            }
            out[h * head_dim + d] = sum;
        }
    }
    free(scores);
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
                    double correction = exp(m_i - m_new);
                    double p_ij = exp(s_ij - m_new);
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
