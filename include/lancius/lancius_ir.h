/**
 * @file lancius_ir.h
 * @brief Immutable SSA IR Graph: The core directed acyclic graph (DAG) representation of all tensor operations.
 */
#ifndef Lancius_LANCIUS_IR_H
#define Lancius_LANCIUS_IR_H
#include "lancius/lancius_arena.h"
#include "lancius/lancius_types.h"
#include "lancius/lancius_error.h"
#include "lancius/lancius_model_format.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>

/* A1: lancius_dtype now lives in lancius_types.h */

typedef enum {
    LANCIUS_OP_NOP = 0, LANCIUS_OP_INPUT, LANCIUS_OP_CONST, LANCIUS_OP_ADD, LANCIUS_OP_SUB, LANCIUS_OP_MUL,
    LANCIUS_OP_MATMUL, LANCIUS_OP_RELU, LANCIUS_OP_SOFTMAX, LANCIUS_OP_SUM, LANCIUS_OP_BROADCAST,
    LANCIUS_OP_TRANSPOSE, LANCIUS_OP_RELU_BWD, LANCIUS_OP_SOFTMAX_BWD, LANCIUS_OP_SUM_AXIS0, LANCIUS_OP_SUM_AXIS1,
    LANCIUS_OP_CONV2D, LANCIUS_OP_MAXPOOL2D, LANCIUS_OP_FLATTEN, LANCIUS_OP_CONV2D_RELU_FUSED,
    LANCIUS_OP_CROSS_ENTROPY, LANCIUS_OP_CROSS_ENTROPY_BWD, LANCIUS_OP_PERMUTE, LANCIUS_OP_MATMUL_BATCHED,
    LANCIUS_OP_CONV2D_BWD, LANCIUS_OP_CONV2D_BWD_W, LANCIUS_OP_MAXPOOL2D_BWD, LANCIUS_OP_RESHAPE,
    // V10S TRANSFORMER MANDATE (LLM Inference)
    LANCIUS_OP_EMBEDDING, LANCIUS_OP_LAYERNORM, LANCIUS_OP_GELU, LANCIUS_OP_ROPE,
    LANCIUS_OP_ATTENTION, LANCIUS_OP_KV_CACHE_READ, LANCIUS_OP_KV_CACHE_WRITE,
    LANCIUS_OP_RMSNORM,
    LANCIUS_OP_SWIGLU,
    LANCIUS_OP_GQA,
    /* v12R2: generic trainable primitives (verifier heads, regression).
     * Appended at the end so all previously assigned ids are unchanged.
     * These are framework primitives only; truth semantics live in models. */
    LANCIUS_OP_TANH,
    LANCIUS_OP_TANH_BWD,
    LANCIUS_OP_MSE,
    LANCIUS_OP_MSE_BWD,
    /* R3-1: per-axis N-dim reduction. Appended; all prior ids unchanged.
     * Forward-only (like SUM_AXIS0/1); its VJP broadcasts back. This closes
     * the N-dim partial-broadcast training hole (was: fail loud). */
    LANCIUS_OP_SUM_AXIS_ND,
    /* R3-2: batched transpose (forward) + norm/activation backwards.
     * Appended; prior ids unchanged. TRANSPOSE_BATCHED is forward and
     * persistable; _BWD nodes are training artifacts, never persisted
     * (loader rejects them like all _BWD, by design). */
    LANCIUS_OP_TRANSPOSE_BATCHED,
    LANCIUS_OP_LAYERNORM_BWD,
    LANCIUS_OP_LAYERNORM_BWD_GAMMA,
    LANCIUS_OP_LAYERNORM_BWD_BETA,
    LANCIUS_OP_RMSNORM_BWD,
    LANCIUS_OP_RMSNORM_BWD_GAMMA,
    LANCIUS_OP_GELU_BWD,
    /* Embedding backward (scatter-add into weight grad).  Appended;
     * prior ids unchanged.  Training artifact, never persisted. */
    LANCIUS_OP_EMBEDDING_BWD,
    /* Training-framework ops (appended; prior ids unchanged). Forward
     * ops persist; _BWD ops are training artifacts, never persisted. */
    LANCIUS_OP_DIV,
    LANCIUS_OP_EXP,
    LANCIUS_OP_LOG,
    LANCIUS_OP_SIGMOID,
    LANCIUS_OP_CONCAT,
    LANCIUS_OP_SLICE,
    LANCIUS_OP_DROPOUT,
    LANCIUS_OP_EXP_BWD,
    LANCIUS_OP_LOG_BWD,
    LANCIUS_OP_SIGMOID_BWD,
    LANCIUS_OP_SLICE_BWD,
    LANCIUS_OP_DROPOUT_BWD,
    LANCIUS_OP_SWIGLU_BWD_GATE,
    LANCIUS_OP_SWIGLU_BWD_UP,
    LANCIUS_OP_ROPE_BWD,
    LANCIUS_OP_ATTENTION_BWD_Q,
    LANCIUS_OP_ATTENTION_BWD_K,
    LANCIUS_OP_ATTENTION_BWD_V,
    LANCIUS_OP_GQA_BWD_Q,
    LANCIUS_OP_GQA_BWD_K,
    LANCIUS_OP_GQA_BWD_V,
    /* Fused linear+bias+activation (graph-optimizer output; persists,
     * differentiates by decomposition in the autodiff clone). */
    LANCIUS_OP_LINEAR_TANH,
    LANCIUS_OP_LINEAR_GELU,
    /* Generation/creation line, appended; prior ids unchanged.
     * CE_TOKENS is the sparse (integer-target) cross-entropy a real LM
     * trains with: one-hot [R,V] targets at V=32k would be gigabytes per
     * batch. WHERE is the mask primitive for causal/padding selection.
     * CE_TOKENS_BWD is a training artifact, never persisted. */
    LANCIUS_OP_CE_TOKENS,
    LANCIUS_OP_CE_TOKENS_BWD,
    LANCIUS_OP_WHERE,
    /* Policy/ranking line: per-row NLL keeps each sequence's log-prob
     * separate so advantages, weights or pairwise margins can scale rows
     * before the reduction. _BWD is a training artifact. */
    LANCIUS_OP_CE_TOKENS_ROWS,
    LANCIUS_OP_CE_TOKENS_ROWS_BWD,
    /* Numerically stable row-wise log-softmax (loss building block).
     * LOG_SOFTMAX is persistable; LOG_SOFTMAX_BWD is a training artifact. */
    LANCIUS_OP_LOG_SOFTMAX,
    LANCIUS_OP_LOG_SOFTMAX_BWD
} lancius_opcode;

typedef struct lancius_node {
    uint32_t id;
    lancius_opcode op;
    size_t shape[4];
    uint8_t ndim;
    uint32_t kernel_h, kernel_w, stride, pad;
    uint32_t axes[4];
    const struct lancius_node** inputs;
    uint32_t input_count;
    double attr_val;
    lancius_dtype dtype;
    double scale;

    /* A1: separated mutable runtime state. Runtime buffers live in rt. */
    lancius_runtime_state* rt;
    // V9.5 TENSOR VIEW FIELDS (Zero-Copy Reshape/Permute/Flatten)
    uint8_t is_view;                    // 1 if this node is a view (no owned memory)
    size_t strides[4];                  // Byte strides for each dimension
    const struct lancius_node* view_source; // Points to the underlying data owner
} lancius_node;

struct lancius_shape_spec;

typedef struct lancius_graph {
    lancius_arena* arena;
    lancius_node** nodes;
    uint32_t node_count, node_cap, next_id;

    /* A1: runtime state table indexed by node id. */
    lancius_runtime_state* rt_states;
    size_t rt_cap;
    /* Owned symbolic shape spec (NULL until a symbol is declared). */
    struct lancius_shape_spec* shape_spec;
} lancius_graph;

#ifndef LANCIUS_MAX_TENSOR_ELEMS
#define LANCIUS_MAX_TENSOR_ELEMS ((size_t)100000000)
#endif

#ifndef LANCIUS_MAX_TENSOR_BYTES
#define LANCIUS_MAX_TENSOR_BYTES ((size_t)800000000)
#endif

/*
 * Despot truth: abort() in a library is wrong (CONTRIBUTING.md: "no abort/exit
 * in library"). This function is a pure accessor: it returns 0 on a NULL or
 * invalid node and sets no error. Callers that need to distinguish an error
 * from a valid 0-element tensor should use lancius_node_elements_checked().
 */
static inline size_t lancius_node_elements(const lancius_node* n) {
    if (!n) return 0;

    if (n->ndim > 4) {
        return 0;
    }

    size_t e = 1;

    for (uint8_t i = 0; i < n->ndim; i++) {
        size_t dim = n->shape[i];

        if (dim == 0) {
            e = 0;
            continue;
        }

        if (dim > LANCIUS_MAX_TENSOR_ELEMS || e > LANCIUS_MAX_TENSOR_ELEMS / dim) {
            return 0;
        }

        e *= dim;
    }

    return e;
}

static inline int lancius_node_elements_checked(const lancius_node* n, size_t* out) {
    if (!n || !out) return 0;
    if (n->ndim > 4) return 0;

    size_t e = 1;

    for (uint8_t i = 0; i < n->ndim; i++) {
        size_t dim = n->shape[i];

        if (dim == 0) {
            e = 0;
            continue;
        }

        if (dim > LANCIUS_MAX_TENSOR_ELEMS || e > LANCIUS_MAX_TENSOR_ELEMS / dim) {
            return 0;
        }

        e *= dim;
    }

    *out = e;
    return 1;
}

static inline size_t lancius_node_element_bytes(const lancius_node* n);

static inline int lancius_node_bytes_checked(const lancius_node* n, size_t* out) {
    size_t elems = 0;
    if (!lancius_node_elements_checked(n, &elems)) return 0;

    size_t elem_size = lancius_node_element_bytes(n);
    if (elem_size == 0) return 0;
    if (elems > SIZE_MAX / elem_size) return 0;

    size_t bytes = elems * elem_size;
    if (bytes > LANCIUS_MAX_TENSOR_BYTES) return 0;

    *out = bytes;
    return 1;
}

/* A3: dtype-aware tensor byte sizing */
static inline size_t lancius_node_element_bytes(const lancius_node* n) {
    return lancius_dtype_size(n ? n->dtype : LANCIUS_DTYPE_FP64);
}

static inline size_t lancius_node_bytes(const lancius_node* n) {
    if (!n) return 0;
    return lancius_node_elements(n) * lancius_node_element_bytes(n);
}

lancius_graph* lancius_graph_create(void);
void lancius_graph_destroy(lancius_graph* g);

/*
 * Mixed-precision storage policy: set the storage dtype of every
 * non-INPUT/CONST/NOP node in `g` (FP32 halves activation memory; FP64 is the
 * default). Compute stays exact: the scheduler runs each FP32-stored op in
 * FP64 on widened inputs and rounds the result back to FP32. Returns the
 * number of nodes changed, or 0 with a thread-local error for a bad dtype.
 */
size_t lancius_graph_set_activation_dtype(lancius_graph* g, lancius_dtype dtype);

/*
 * Dynamic shapes: assign a new shape to an INPUT node, then re-derive every
 * downstream shape with lancius_graph_propagate_shapes(). Ops whose output
 * shape is a function of their inputs (matmul, broadcast, attention, norms,
 * reductions, concat, slice, reshape with a literal spec, ...) follow the new
 * shapes; ops with a literal shape attribute keep it and are accepted only if
 * it stays compatible. Unsupported ops (including all *_BWD artifacts --
 * rebuild autodiff after respecializing) fail loud with UNSUPPORTED_OP.
 * Buffers are not reallocated here: re-schedule (or reset owned buffers)
 * before executing.
 */
int lancius_node_set_input_shape(lancius_node* n, uint8_t ndim, const size_t* shape);
int lancius_graph_propagate_shapes(lancius_graph* g);

/*
 * Symbolic dimensions: declare that INPUT `input_index` (graph order) axis
 * `axis` tracks the named symbol, then rebind all of its axes at once.
 * Declaring seeds the symbol with `nominal`; set_symbol re-applies every
 * declared axis and propagates. A value that fails propagation is rolled
 * back, so the graph stays consistent. Up to 64 symbols and 256 axes.
 */
int lancius_graph_declare_symbol(lancius_graph* g, size_t input_index, uint8_t axis,
                                 const char* name, size_t nominal);
int lancius_graph_set_symbol(lancius_graph* g, const char* name, size_t value);
size_t lancius_graph_symbol(const lancius_graph* g, const char* name, int* found);

lancius_node* lancius_input(lancius_graph* g, size_t r, size_t c);
lancius_node* lancius_input_4d(lancius_graph* g, size_t n, size_t c, size_t h, size_t w);
lancius_node* lancius_input_3d(lancius_graph* g, size_t d0, size_t d1, size_t d2);
/* 2D constant [r,c]. For rank-1/3/4 scalars use lancius_const_scalar; the
 * scalar result convention of SUM/MSE/CE is a 2D [1,1] node. */
lancius_node* lancius_const(lancius_graph* g, double val, size_t r, size_t c);
lancius_node* lancius_add(lancius_graph* g, const lancius_node* a, const lancius_node* b);
lancius_node* lancius_sub(lancius_graph* g, const lancius_node* a, const lancius_node* b);
lancius_node* lancius_mul(lancius_graph* g, const lancius_node* a, const lancius_node* b);
lancius_node* lancius_matmul(lancius_graph* g, const lancius_node* a, const lancius_node* b);
lancius_node* lancius_relu(lancius_graph* g, const lancius_node* a);
lancius_node* lancius_softmax(lancius_graph* g, const lancius_node* a);
lancius_node* lancius_sum(lancius_graph* g, const lancius_node* a);
lancius_node* lancius_broadcast_4d(lancius_graph* g, const lancius_node* a, size_t n, size_t c, size_t h, size_t w);
lancius_node* lancius_broadcast(lancius_graph* g, const lancius_node* a, size_t r, size_t c);
/* Despot truth: N-dim broadcast to arbitrary shape (1..4). Used by autodiff
 * SUM grads and scalar broadcasts so 3D/4D reductions are exact, not [1,1]-wrong. */
lancius_node* lancius_broadcast_to_shape(lancius_graph* g, const lancius_node* a, const size_t* shape, uint8_t ndim);
lancius_node* lancius_transpose(lancius_graph* g, const lancius_node* a);

lancius_node* lancius_conv2d(lancius_graph* g, const lancius_node* in, const lancius_node* w, uint32_t stride, uint32_t pad);
lancius_node* lancius_maxpool2d(lancius_graph* g, const lancius_node* in, uint32_t kernel, uint32_t stride);
lancius_node* lancius_flatten(lancius_graph* g, const lancius_node* in);

lancius_node* lancius_relu_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* fwd_a);
lancius_node* lancius_softmax_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* fwd_y);
/* Row-wise log-softmax over the last axis: out = x - max(x) - log(sum(exp(x - max(x)))).
 * Finite for every finite input; never takes log(softmax(x)). */
lancius_node* lancius_log_softmax(lancius_graph* g, const lancius_node* a);
/* VJP: dx = dy - exp(logp) * sum_last_axis(dy). */
lancius_node* lancius_log_softmax_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* fwd_logp);
/* v12R2 generic trainable primitives (bounded activation + regression loss) */
lancius_node* lancius_tanh(lancius_graph* g, const lancius_node* a);
lancius_node* lancius_tanh_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* fwd_y);
lancius_node* lancius_mse(lancius_graph* g, const lancius_node* pred, const lancius_node* target);
lancius_node* lancius_mse_bwd(lancius_graph* g, const lancius_node* pred, const lancius_node* target, const lancius_node* grad);
/* Embedding lookup: indices [B,S] (double-encoded integer ids in
 * [0,V)) x weight [V,D] -> [B,S,D].  Forward + scatter-add backward;
 * this is the prerequisite for training sequence/creation models. */
lancius_node* lancius_embedding(lancius_graph* g, const lancius_node* indices, const lancius_node* weight);
lancius_node* lancius_embedding_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* indices, const lancius_node* weight);
/* Single-source op classification: backward (training-artifact) ops
 * and persistable forward ops. Used by autodiff rejection paths and
 * the v2 loader so the _BWD set lives in exactly one place. */
int lancius_op_is_backward(lancius_opcode op);
int lancius_op_is_persistable(lancius_opcode op);
lancius_node* lancius_div(lancius_graph* g, const lancius_node* a, const lancius_node* b);
lancius_node* lancius_exp(lancius_graph* g, const lancius_node* in);
lancius_node* lancius_log(lancius_graph* g, const lancius_node* in);
lancius_node* lancius_sigmoid(lancius_graph* g, const lancius_node* in);
lancius_node* lancius_exp_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* y);
lancius_node* lancius_log_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* x);
lancius_node* lancius_sigmoid_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* y);
lancius_node* lancius_concat(lancius_graph* g, const lancius_node* const* ins, uint32_t nins, uint32_t axis);
lancius_node* lancius_slice(lancius_graph* g, const lancius_node* in, uint32_t axis, uint32_t start, uint32_t len);
lancius_node* lancius_slice_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* full, uint32_t axis, uint32_t start, uint32_t len);
lancius_node* lancius_dropout(lancius_graph* g, const lancius_node* in, double p, uint64_t seed);
lancius_node* lancius_dropout_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* in, double p, uint64_t seed);
lancius_node* lancius_swiglu_bwd_gate(lancius_graph* g, const lancius_node* grad, const lancius_node* gate, const lancius_node* up);
lancius_node* lancius_swiglu_bwd_up(lancius_graph* g, const lancius_node* grad, const lancius_node* gate, const lancius_node* up);
lancius_node* lancius_rope_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* x, size_t seq_len, size_t n_heads, size_t head_dim);
lancius_node* lancius_attention_bwd_q(lancius_graph* g, const lancius_node* grad, const lancius_node* q, const lancius_node* k, const lancius_node* v);
lancius_node* lancius_attention_bwd_k(lancius_graph* g, const lancius_node* grad, const lancius_node* q, const lancius_node* k, const lancius_node* v);
lancius_node* lancius_attention_bwd_v(lancius_graph* g, const lancius_node* grad, const lancius_node* q, const lancius_node* k, const lancius_node* v);
/* Masked variants: the mask is the 5th operand, [seq,seq] additive. */
lancius_node* lancius_attention_bwd_q_masked(lancius_graph* g, const lancius_node* grad, const lancius_node* q, const lancius_node* k, const lancius_node* v, const lancius_node* mask);
lancius_node* lancius_attention_bwd_k_masked(lancius_graph* g, const lancius_node* grad, const lancius_node* q, const lancius_node* k, const lancius_node* v, const lancius_node* mask);
lancius_node* lancius_attention_bwd_v_masked(lancius_graph* g, const lancius_node* grad, const lancius_node* q, const lancius_node* k, const lancius_node* v, const lancius_node* mask);
lancius_node* lancius_gqa_bwd_q(lancius_graph* g, const lancius_node* grad, const lancius_node* q, const lancius_node* k, const lancius_node* v, uint32_t n_heads_q, uint32_t n_heads_kv);
lancius_node* lancius_gqa_bwd_k(lancius_graph* g, const lancius_node* grad, const lancius_node* q, const lancius_node* k, const lancius_node* v, uint32_t n_heads_q, uint32_t n_heads_kv);
lancius_node* lancius_gqa_bwd_v(lancius_graph* g, const lancius_node* grad, const lancius_node* q, const lancius_node* k, const lancius_node* v, uint32_t n_heads_q, uint32_t n_heads_kv);
/* Decomposed scaled-dot-product attention from primitives (trainable
 * through existing matmul/softmax VJPs): optional additive mask input
 * (broadcastable to [B, Sq, Sk]) or NULL. q/k/v are 3-D [B, S, D]. */
lancius_node* lancius_attention_sdpa(lancius_graph* g, const lancius_node* q, const lancius_node* k, const lancius_node* v, const lancius_node* mask);
lancius_node* lancius_linear_tanh(lancius_graph* g, const lancius_node* a, const lancius_node* w, const lancius_node* bias);
lancius_node* lancius_linear_gelu(lancius_graph* g, const lancius_node* a, const lancius_node* w, const lancius_node* bias);
lancius_node* lancius_sum_axis0(lancius_graph* g, const lancius_node* a);
lancius_node* lancius_sum_axis1(lancius_graph* g, const lancius_node* a);
/* R3-1: reduce along one axis of a 1..4-D tensor (axis dim -> 1, rank kept).
 * Axis persists in n->axes[0]. Forward-only; VJP broadcasts back. */
lancius_node* lancius_sum_axis_nd(lancius_graph* g, const lancius_node* a, uint32_t axis);
/* R3-2: 3D batched transpose [B,M,K] -> [B,K,M] (forward, persistable). */
lancius_node* lancius_transpose_batched(lancius_graph* g, const lancius_node* a);
/* R3-2 norm/activation backwards (training artifacts, never persisted). */
lancius_node* lancius_layernorm_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* x, const lancius_node* gamma, const lancius_node* beta);
lancius_node* lancius_layernorm_bwd_gamma(lancius_graph* g, const lancius_node* grad, const lancius_node* x, const lancius_node* gamma);
lancius_node* lancius_layernorm_bwd_beta(lancius_graph* g, const lancius_node* grad, const lancius_node* beta);
lancius_node* lancius_rmsnorm_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* x, const lancius_node* gamma);
lancius_node* lancius_rmsnorm_bwd_gamma(lancius_graph* g, const lancius_node* grad, const lancius_node* x, const lancius_node* gamma);
lancius_node* lancius_gelu_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* x);
lancius_node* lancius_cross_entropy(lancius_graph* g, const lancius_node* logits, const lancius_node* targets);
/* Sparse/integer-target cross-entropy: logits [R,C], token ids [R] or [R,1]
 * (integer-valued doubles). Rows whose id equals ignore_index contribute
 * nothing; the scalar output is the mean over valid rows. This is the loss
 * real language-model training uses; the one-hot form above is O(R*C) memory. */
lancius_node* lancius_cross_entropy_tokens(lancius_graph* g, const lancius_node* logits,
                                           const lancius_node* ids, double ignore_index);
lancius_node* lancius_cross_entropy_tokens_bwd(lancius_graph* g, const lancius_node* logits,
                                               const lancius_node* ids, const lancius_node* grad_out,
                                               double ignore_index);
/* Per-row NLL: out is [R,1], out[r] = -log p(id_r) (0 for ignored rows). */
lancius_node* lancius_cross_entropy_tokens_rows(lancius_graph* g, const lancius_node* logits,
                                                const lancius_node* ids, double ignore_index);
/* VJP of the above: dlogits[r,c] = (softmax - onehot) * grad_rows[r]. */
lancius_node* lancius_cross_entropy_tokens_rows_bwd(lancius_graph* g, const lancius_node* logits,
                                                    const lancius_node* ids,
                                                    const lancius_node* grad_rows,
                                                    double ignore_index);
/* Elementwise select: out = cond != 0 ? a : b. Exact-shape operands only
 * (use broadcast_to_shape explicitly); differentiable w.r.t. a and b. */
lancius_node* lancius_where(lancius_graph* g, const lancius_node* cond,
                            const lancius_node* a, const lancius_node* b);
lancius_node* lancius_permute(lancius_graph* g, const lancius_node* in, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3);
lancius_node* lancius_matmul_batched(lancius_graph* g, const lancius_node* a, const lancius_node* b);
lancius_node* lancius_cross_entropy_bwd(lancius_graph* g, const lancius_node* logits, const lancius_node* targets, const lancius_node* grad_out);
lancius_node* lancius_conv2d_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* fwd_in, const lancius_node* fwd_w, uint32_t stride, uint32_t pad);
lancius_node* lancius_reshape(lancius_graph* g, const lancius_node* in, uint8_t ndim, size_t s0, size_t s1, size_t s2, size_t s3);
/* Reshape with one inferred dimension: pass 0 for exactly one of the dims
 * (NumPy -1). The spec is kept so dynamic-shape propagation can re-infer it. */
lancius_node* lancius_reshape_infer(lancius_graph* g, const lancius_node* in, uint8_t ndim, size_t s0, size_t s1, size_t s2, size_t s3);
lancius_node* lancius_conv2d_bwd_w(lancius_graph* g, const lancius_node* grad, const lancius_node* fwd_in, uint32_t k_h, uint32_t k_w, uint32_t stride, uint32_t pad);
lancius_node* lancius_maxpool2d_bwd(lancius_graph* g, const lancius_node* grad, const lancius_node* fwd_in, uint32_t kernel, uint32_t stride);

int lancius_graph_save(lancius_graph* g, const char* path); /* returns 0 on success, -1 on failure */
lancius_graph* lancius_graph_load(const char* path);

void lancius_optimize_fusion(lancius_graph* g);
void lancius_quantize_graph(lancius_graph* g);
/* v12R1: per-channel (per-output-channel) INT8 quantization for 4D weights */
void lancius_quantize_graph_per_channel(lancius_graph* g);
/* v12R1: dequantize INT8 tensors back to FP64 (per-tensor or per-channel) */
void lancius_dequantize_graph(lancius_graph* g);


lancius_node* lancius_attention(lancius_graph* g, const lancius_node* q, const lancius_node* k, const lancius_node* v);
/* Fused causal attention with an additive [seq,seq] mask (padding/grammar). */
lancius_node* lancius_attention_masked(lancius_graph* g, const lancius_node* q, const lancius_node* k,
                                       const lancius_node* v, const lancius_node* mask);
/* Encoder-decoder cross-attention: q [Tq,H,D] attends to k/v [Sk,H,D] (no
 * causal mask; an optional additive [Tq,Sk] mask is broadcast over heads).
 * Composed from differentiable primitives. */
lancius_node* lancius_cross_attention_sdpa(lancius_graph* g, const lancius_node* q,
                                          const lancius_node* k, const lancius_node* v,
                                          const lancius_node* mask);
lancius_node* lancius_layernorm(lancius_graph* g, const lancius_node* in, const lancius_node* gamma, const lancius_node* beta);
lancius_node* lancius_gelu(lancius_graph* g, const lancius_node* in);


lancius_node* lancius_rmsnorm(lancius_graph* g, const lancius_node* in, const lancius_node* gamma);
lancius_node* lancius_swiglu(lancius_graph* g, const lancius_node* gate, const lancius_node* up);
lancius_node* lancius_gqa(lancius_graph* g, const lancius_node* q, const lancius_node* k, const lancius_node* v, uint32_t n_heads_q, uint32_t n_heads_kv);
lancius_node* lancius_rope(lancius_graph* g, const lancius_node* qk, size_t seq_len, size_t n_heads, size_t head_dim);
lancius_node* lancius_const_scalar(lancius_graph* g, double val, uint8_t ndim);

/* A1: runtime state API */
int lancius_node_attach_runtime(lancius_graph* g, lancius_node* n);
lancius_runtime_state* lancius_graph_runtime(lancius_graph* g, uint32_t node_id);
lancius_runtime_state* lancius_node_rt(const lancius_node* n);
void lancius_runtime_sync_from_legacy(lancius_node* n);
void lancius_runtime_sync_to_legacy(lancius_node* n);
void lancius_graph_sync_runtime_to_legacy(lancius_graph* g);

/* A2: tensor ownership API */
void lancius_node_set_owner(lancius_node* n, lancius_memory_owner owner);
lancius_memory_owner lancius_node_get_owner(const lancius_node* n);

void lancius_node_bind_external(lancius_node* n, const void* data);
void lancius_node_bind_external_int8(lancius_node* n, const int8_t* data);

void lancius_node_bind_owned_heap(lancius_node* n, void* data);
void lancius_node_bind_owned_heap_int8(lancius_node* n, int8_t* data);
void lancius_node_bind_external_f32(lancius_node* n, float* data);
void lancius_node_bind_owned_heap_f32(lancius_node* n, float* data);

void lancius_node_release_owned(lancius_node* n);
void lancius_graph_release_owned(lancius_graph* g);

/* v11A1: ownership query helpers */
bool lancius_node_buffer_is_external(const lancius_node* n);
bool lancius_node_int8_buffer_is_external(const lancius_node* n);
#endif
