/**
 * @file lancius_kernels.h
 * @brief Pure Math Kernels: Single source of truth for all FP64/INT8/AVX2 tensor math operations.
 */
#ifndef LANCIUS_KERNELS_H
#define LANCIUS_KERNELS_H

#include <stddef.h>
#include <stdint.h>

// PURE MATH KERNELS. No IR, no Arena, no Graph. Just pointers and dimensions.
// This is the single source of truth for all LANCIUS math.
//
// Despot truth notes:
// - GELU is tanh-approx (GPT-2/BERT variant), not erf-exact (see kernel_gelu).
// - LayerNorm/RMSNorm default eps is LANCIUS_NORM_EPS (1e-5) unless caller
//   passes otherwise; scheduler pins this value.
// - Attention/GQA/KV-cache: NaN denominators report NUMERICAL; fully-masked
//   (zero-sum) rows emit zeros for causal safety.
#define LANCIUS_NORM_EPS 1e-5

void kernel_matmul(double* out, const double* a, const double* b, size_t M, size_t K, size_t N);
void kernel_matmul_f32(float* out, const float* a, const float* b, size_t M, size_t K, size_t N);
/* Native FP32 forward kernels (float storage AND float compute). These are
 * the ops that can skip the widen-compute-round mixed-precision wrapper. */
void kernel_add_f32(float* out, const float* a, const float* b, size_t n);
void kernel_mul_f32(float* out, const float* a, const float* b, size_t n);
void kernel_gelu_f32(float* out, const float* in, size_t n);
void kernel_softmax_f32(float* out, const float* in, size_t rows, size_t cols);
void kernel_rmsnorm_f32(float* out, const float* in, const float* gamma,
                        size_t num_instances, size_t hidden_size, float eps);
void kernel_attention_f32(float* out, const float* q, const float* k, const float* v,
                          size_t seq_len, size_t n_heads, size_t head_dim);
void kernel_matmul_batched_f32(float* out, const float* a, const float* b,
                               size_t batches, size_t M, size_t K, size_t N);
void kernel_transpose_batched_f32(float* out, const float* a,
                                  size_t B, size_t R, size_t C);
/* Native FP32 backward (VJP) kernels. */
void kernel_relu_bwd_f32(float* out, const float* grad, const float* fwd, size_t n);
void kernel_gelu_bwd_f32(float* out, const float* grad, const float* x, size_t n);
void kernel_softmax_bwd_f32(float* out, const float* dy, const float* y, size_t rows, size_t cols);
void kernel_tanh_bwd_f32(float* out, const float* grad, const float* y, size_t n);
void kernel_exp_bwd_f32(float* out, const float* grad, const float* y, size_t n);
void kernel_log_bwd_f32(float* out, const float* grad, const float* x, size_t n);
void kernel_sigmoid_bwd_f32(float* out, const float* grad, const float* y, size_t n);
void kernel_attention_bwd_q_f32(float* out, const float* grad, const float* q, const float* k,
                                const float* v, size_t seq_len, size_t n_heads, size_t head_dim);
void kernel_attention_bwd_k_f32(float* out, const float* grad, const float* q, const float* k,
                                const float* v, size_t seq_len, size_t n_heads, size_t head_dim);
void kernel_attention_bwd_v_f32(float* out, const float* grad, const float* q, const float* k,
                                const float* v, size_t seq_len, size_t n_heads, size_t head_dim);

/* INT8 matmul: out = scale_a * scale_b * (a @ b) with int64 accumulation.
 * Dot product of two contiguous int8 vectors (also used for the strided
 * column tails internally). */
int64_t kernel_dot_i8(const int8_t* a, const int8_t* b, size_t k);
void kernel_matmul_int8(double* out, const int8_t* a, const int8_t* b,
                        size_t M, size_t K, size_t N, double scale_a, double scale_b);
void kernel_conv2d_fwd(double* out, const double* in, const double* w,
                       size_t N, size_t C_in, size_t H_in, size_t W_in,
                       size_t C_out, size_t K_h, size_t K_w, size_t stride, size_t pad);
void kernel_conv2d_bwd_in(double* out, const double* grad, const double* w,
                          size_t N, size_t C_in, size_t H_in, size_t W_in,
                          size_t C_out, size_t H_out, size_t W_out,
                          size_t K_h, size_t K_w, size_t stride, size_t pad);
void kernel_conv2d_bwd_w(double* out, const double* grad, const double* in,
                         size_t N, size_t C_in, size_t H_in, size_t W_in,
                         size_t C_out, size_t H_out, size_t W_out,
                         size_t K_h, size_t K_w, size_t stride, size_t pad);

void kernel_conv2d_relu_fwd(double* out, const double* in, const double* w,
                            size_t N, size_t C_in, size_t H_in, size_t W_in,
                            size_t C_out, size_t K_h, size_t K_w, size_t stride, size_t pad);

void kernel_conv2d_int8_fwd(double* out, const int8_t* in, const int8_t* w, double scale_in, double scale_w,                            size_t N, size_t C_in, size_t H_in, size_t W_in,
                            size_t C_out, size_t K_h, size_t K_w, size_t stride, size_t pad);


// V13 Transformer Kernels
void kernel_layernorm(double* out, const double* in, const double* gamma, const double* beta, size_t num_instances, size_t hidden_size, double eps);
void kernel_gelu(double* out, const double* in, size_t elements);
void kernel_rope(double* q, double* k, size_t batch_size, size_t seq_len, size_t n_heads, size_t head_dim, int pos_offset);


void kernel_attention(double* out, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads, size_t head_dim);
/* Fused causal attention with an additive [seq,seq] mask (broadcast over
 * heads); -INFINITY fully masks a position and a fully masked row is zero. */
void kernel_attention_masked(double* out, const double* q, const double* k, const double* v,
                             const double* mask, size_t seq_len, size_t n_heads, size_t head_dim);


void kernel_attention_kv_cache(double* out, const double* q, const double* k_cache, const double* v_cache, size_t seq_len, size_t n_heads, size_t head_dim);

/* Batched single-query attention over per-sequence caches.
 * out/q: [batch, n_heads, head_dim]; k_cache/v_cache: [batch, max_seq_len,
 * n_heads, head_dim]; seq_lens[b] is sequence b's cached length (>= 1). */
void kernel_attention_kv_cache_batched(double* out, const double* q,
                                       const double* k_cache, const double* v_cache,
                                       const size_t* seq_lens, size_t max_seq_len,
                                       size_t batch, size_t n_heads, size_t head_dim);

/* Paged variants: the cache is a block pool [blocks, block_size, heads,
 * head_dim] plus a block table per sequence. block_table entries for the
 * first seq_len tokens must be assigned (UINT32_MAX is rejected). */
void kernel_attention_kv_cache_paged(double* out, const double* q,
                                     const double* k_pool, const double* v_pool,
                                     const uint32_t* block_table, size_t block_size,
                                     size_t seq_len, size_t n_heads, size_t head_dim);
void kernel_attention_kv_cache_paged_batched(double* out, const double* q,
                                             const double* k_pool, const double* v_pool,
                                             const uint32_t* block_table, size_t blocks_per_seq,
                                             const size_t* seq_lens, size_t block_size,
                                             size_t batch, size_t n_heads, size_t head_dim);


void kernel_rmsnorm(double* out, const double* in, const double* gamma, size_t num_instances, size_t hidden_size, double eps);
void kernel_swiglu(double* out, const double* gate, const double* up, size_t elements);
void kernel_gqa(double* out, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads_q, size_t n_heads_kv, size_t head_dim);
void kernel_gqa_kv_cache(double* out, const double* q, const double* k_cache, const double* v_cache, size_t seq_len, size_t n_heads_q, size_t n_heads_kv, size_t head_dim);

/* Batched GQA decode, same layout as kernel_attention_kv_cache_batched but
 * with the query heads grouped over the cached KV heads. */
void kernel_gqa_kv_cache_batched(double* out, const double* q,
                                 const double* k_cache, const double* v_cache,
                                 const size_t* seq_lens, size_t max_seq_len,
                                 size_t batch, size_t n_heads_q, size_t n_heads_kv,
                                 size_t head_dim);

/* Paged GQA decode (same layout as the paged attention variants). */
void kernel_gqa_kv_cache_paged(double* out, const double* q,
                               const double* k_pool, const double* v_pool,
                               const uint32_t* block_table, size_t block_size,
                               size_t seq_len, size_t n_heads_q, size_t n_heads_kv,
                               size_t head_dim);
void kernel_gqa_kv_cache_paged_batched(double* out, const double* q,
                                       const double* k_pool, const double* v_pool,
                                       const uint32_t* block_table, size_t blocks_per_seq,
                                       const size_t* seq_lens, size_t block_size,
                                       size_t batch, size_t n_heads_q, size_t n_heads_kv,
                                       size_t head_dim);

/* R3-2 training backwards. Closed-form VJPs recomputed from (grad, fwd
 * inputs) with the same eps/degenerate contracts as forward. NaN
 * propagates; degenerate denominators report NUMERICAL with zeroed outs. */
void kernel_gelu_bwd(double* out, const double* grad, const double* x, size_t elements);
void kernel_exp(double* out, const double* in, size_t elements);
void kernel_log(double* out, const double* in, size_t elements);
void kernel_sigmoid(double* out, const double* in, size_t elements);
void kernel_exp_bwd(double* out, const double* grad, const double* y, size_t elements);
void kernel_log_bwd(double* out, const double* grad, const double* x, size_t elements);
void kernel_sigmoid_bwd(double* out, const double* grad, const double* y, size_t elements);
void kernel_slice(double* out, const double* in, const size_t* in_shape, const size_t* out_shape, uint8_t ndim, uint32_t axis, uint32_t start);
void kernel_slice_bwd(double* out, const double* grad, const size_t* full_shape, const size_t* slice_shape, uint8_t ndim, uint32_t axis, uint32_t start);
void kernel_dropout(double* out, const double* in, size_t elements, double p, uint64_t seed);
void kernel_dropout_bwd(double* out, const double* grad, size_t elements, double p, uint64_t seed);
void kernel_swiglu_bwd_gate(double* out, const double* grad, const double* gate, const double* up, size_t elements);
void kernel_swiglu_bwd_up(double* out, const double* grad, const double* gate, const double* up, size_t elements);
void kernel_rope_bwd(double* out, const double* grad, const double* x, size_t batch_size, size_t seq_len, size_t n_heads, size_t head_dim, int pos_offset);
void kernel_attention_bwd_q(double* out, const double* grad, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads, size_t head_dim);
void kernel_attention_bwd_k(double* out, const double* grad, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads, size_t head_dim);
void kernel_attention_bwd_v(double* out, const double* grad, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads, size_t head_dim);
/* Masked backward (the mask is additive [seq,seq], no gradient). */
void kernel_attention_bwd_q_masked(double* out, const double* grad, const double* q, const double* k, const double* v, const double* mask, size_t seq_len, size_t n_heads, size_t head_dim);
void kernel_attention_bwd_k_masked(double* out, const double* grad, const double* q, const double* k, const double* v, const double* mask, size_t seq_len, size_t n_heads, size_t head_dim);
void kernel_attention_bwd_v_masked(double* out, const double* grad, const double* q, const double* k, const double* v, const double* mask, size_t seq_len, size_t n_heads, size_t head_dim);
void kernel_attention_bwd_k(double* out, const double* grad, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads, size_t head_dim);
void kernel_attention_bwd_v(double* out, const double* grad, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads, size_t head_dim);
void kernel_gqa_bwd_q(double* out, const double* grad, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads_q, size_t n_heads_kv, size_t head_dim);
void kernel_gqa_bwd_k(double* out, const double* grad, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads_q, size_t n_heads_kv, size_t head_dim);
void kernel_gqa_bwd_v(double* out, const double* grad, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads_q, size_t n_heads_kv, size_t head_dim);
void kernel_linear_tanh(double* out, const double* a, const double* w, const double* bias, size_t M, size_t K, size_t N);
void kernel_linear_gelu(double* out, const double* a, const double* w, const double* bias, size_t M, size_t K, size_t N);
void kernel_layernorm_bwd(double* dx, const double* grad, const double* x, const double* gamma, size_t num_instances, size_t hidden_size, double eps);
void kernel_layernorm_bwd_gamma(double* dgamma, const double* grad, const double* x, const double* gamma, size_t num_instances, size_t hidden_size, double eps);
void kernel_layernorm_bwd_beta(double* dbeta, const double* grad, size_t num_instances, size_t hidden_size);
void kernel_rmsnorm_bwd(double* dx, const double* grad, const double* x, const double* gamma, size_t num_instances, size_t hidden_size, double eps);
void kernel_rmsnorm_bwd_gamma(double* dgamma, const double* grad, const double* x, const double* gamma, size_t num_instances, size_t hidden_size, double eps);

/* Sparse/integer-target cross-entropy (generation/creation line).
 * logits is [rows, classes]; ids is [rows] integer-valued doubles, either
 * in [0, classes) or equal to ignore_index. Forward computes the mean
 * negative log-likelihood over valid rows; backward writes dL/dlogits
 * scaled by grad_out (a scalar). Both return 0 on success, -1 with a
 * thread-local error on corrupt ids, non-finite logits, or zero valid rows. */
int kernel_ce_tokens_fwd(double* out_loss, const double* logits, const double* ids,
                         size_t rows, size_t classes, double ignore_index,
                         size_t* out_valid_rows);
int kernel_ce_tokens_bwd(double* dlogits, const double* logits, const double* ids,
                         size_t rows, size_t classes, double grad_out,
                         double ignore_index);
/* Per-row variant: out_rows is [rows,1] (0 for ignored rows) and the
 * backward takes one upstream gradient per row ([rows,1]). */
int kernel_ce_tokens_rows_fwd(double* out_rows, const double* logits, const double* ids,
                              size_t rows, size_t classes, double ignore_index,
                              size_t* out_valid_rows);
int kernel_ce_tokens_rows_bwd(double* dlogits, const double* logits, const double* ids,
                              const double* grad_rows, size_t rows, size_t classes,
                              double ignore_index);
/* Row-wise log-softmax over the last axis. Computed from shifted logits
 * (x - max - log sum exp(x - max)); a component that underflows to a zero
 * probability keeps a finite log-probability. */
int kernel_log_softmax(double* out, const double* in, size_t rows, size_t cols);
/* VJP of log_softmax: out[r,c] = grad[r,c] - exp(logp[r,c]) * sum_c grad[r,c]. */
int kernel_log_softmax_bwd(double* out, const double* grad, const double* logp,
                           size_t rows, size_t cols);



#endif
