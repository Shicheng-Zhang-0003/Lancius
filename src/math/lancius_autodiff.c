#include "lancius/lancius_autodiff.h"
#include "lancius/lancius_validate.h"
#include "lancius/lancius_checked.h"
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>

/* Despot truth: returns 1 on success/neutral-skip, 0 on hard shape failure.
 * Hard failure must abort the whole autodiff (return NULL), never leave a
 * NULL grad that trains as zero. */
static int accum_grad(lancius_graph* g, lancius_node** grad_map, uint32_t fwd_input_id, lancius_node* new_grad, lancius_node** fwd_to_full) {
    /* Despot truth: NULL grad is never neutral (was: builder OOM silently
     * skipped, training that param as zero). Fail loud. */
    if (!new_grad) {
        if (lancius_get_error() == LANCIUS_ERROR_OK) lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return 0;
    }
    lancius_node* full_input = fwd_to_full[fwd_input_id];
    if (!full_input) {
        if (lancius_get_error() == LANCIUS_ERROR_OK) lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return 0;
    }

    bool exact_match = (new_grad->ndim == full_input->ndim);
    if (exact_match) {
        for(uint8_t i=0; i<new_grad->ndim; i++) {
            if(new_grad->shape[i] != full_input->shape[i]) { exact_match = false; break; }
        }
    }

    if (exact_match) {
        if (grad_map[fwd_input_id] == NULL) grad_map[fwd_input_id] = new_grad;
        else {
            lancius_node* acc = lancius_add(g, grad_map[fwd_input_id], new_grad);
            if (!acc) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return 0; }
            grad_map[fwd_input_id] = acc;
        }
        return 1;
    }

    size_t in_elems = 0, grad_elems = 0;
    bool has_in_elems = lancius_node_elements_checked(full_input, &in_elems);
    bool has_grad_elems = lancius_node_elements_checked(new_grad, &grad_elems);

    if (has_in_elems && has_grad_elems && in_elems == 1 && grad_elems > 1) {
        lancius_node* sum_node = lancius_sum(g, new_grad);
        if (!sum_node) { lancius_set_error(LANCIUS_ERROR_INTERNAL); return 0; }
        {
            if (full_input->ndim == 2) {
                new_grad = sum_node;
            } else if (full_input->ndim >= 1 && full_input->ndim <= 4) {
                /* Safe: only read valid dims, pad remainder with 1. */
                size_t s[4] = {1,1,1,1};
                for (uint8_t i = 0; i < full_input->ndim; i++) s[i] = full_input->shape[i];
                new_grad = lancius_reshape(g, sum_node, full_input->ndim,
                                           s[0], s[1], s[2], s[3]);
                if (!new_grad) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return 0; }
            } else {
                lancius_set_error(LANCIUS_ERROR_INVALID_RANK);
                return 0;
            }
        }
    } else {
        /* Unified gradient path (all ranks): exact match and scalar-input
         * reduction handled above; remaining broadcast-compatible cases
         * reduce per-axis via SUM_AXIS_ND (the former 2-D special cases
         * were subsumed by this generic path and have been removed). */

        if (has_grad_elems && grad_elems == 1) {
            /* Scalar grad_out (SUM output [1,1]) broadcast to N-dim input.
             * Exact math: d_input[i] = grad_out[0] for all i. */
            lancius_node* b = lancius_broadcast_to_shape(g, new_grad, full_input->shape, full_input->ndim);
            if (!b) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return 0; }
            new_grad = b;
        } else {
            /* Broadcast-compatible partial reduction (e.g. [1,2,1,4] vs
             * [3,2,5,4]). R3-1: reducible per axis via SUM_AXIS_ND.
             * d_input = sum over every axis where input dim == 1 and
             * grad dim > 1 (trailing-rank aligned); leading extra grad
             * dims reduce first, then reshape back to input rank. */
            uint8_t nd_g = new_grad->ndim, nd_in = full_input->ndim;
            if (nd_g < 1 || nd_g > 4 || nd_in < 1 || nd_in > 4) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return 0; }
            uint8_t nd = (nd_g > nd_in) ? nd_g : nd_in;
            bool compat = true;
            for (uint8_t i = 0; i < nd; i++) {
                int gi = (int)i - ((int)nd - (int)nd_g);
                int ii = (int)i - ((int)nd - (int)nd_in);
                size_t dg = (gi < 0) ? 1 : new_grad->shape[gi];
                size_t di = (ii < 0) ? 1 : full_input->shape[ii];
                if (!(di == 1 || di == dg)) { compat = false; break; }
                if (dg == 0 || di == 0) { compat = false; break; }
            }
            if (!compat) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return 0; }
            /* Reduce, leftmost axis first (axes stay valid: rank kept).
             * Grad axis a aligns trailing-rank with input axis
             * ii = a + nd_in - nd_g (negative => leading extra grad dim). */
            lancius_node* red = new_grad;
            for (uint8_t a = 0; a < nd_g; a++) {
                int ii = (int)a + (int)nd_in - (int)nd_g;
                size_t di = (ii < 0 || ii >= (int)nd_in) ? 1 : full_input->shape[ii];
                if (di == 1 && red->shape[a] > 1) {
                    red = lancius_sum_axis_nd(g, red, a);
                    if (!red) { lancius_set_error(LANCIUS_ERROR_INTERNAL); return 0; }
                }
            }
            /* Drop reduced leading dims when grad outranks input. */
            if (nd_g > nd_in) {
                size_t s[4] = {1,1,1,1};
                for (uint8_t i = 0; i < nd_in; i++) s[i] = full_input->shape[i];
                lancius_node* rs = lancius_reshape(g, red, nd_in, s[0], s[1], s[2], s[3]);
                if (!rs) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return 0; }
                red = rs;
            }
            /* Verify the reduction landed exactly on the input shape. */
            bool same = (red->ndim == full_input->ndim);
            if (same) {
                for (uint8_t i = 0; i < red->ndim; i++) {
                    if (red->shape[i] != full_input->shape[i]) { same = false; break; }
                }
            }
            if (!same) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return 0; }
            new_grad = red;
        }
    }

    if (!new_grad) { lancius_set_error(LANCIUS_ERROR_INTERNAL); return 0; }
    if (grad_map[fwd_input_id] == NULL) grad_map[fwd_input_id] = new_grad;
    else {
        lancius_node* acc = lancius_add(g, grad_map[fwd_input_id], new_grad);
        if (!acc) {
            /* Broadcast-incompatible accumulation is a real shape error:
               do not silently drop the gradient. */
            lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
            return 0;
        }
        grad_map[fwd_input_id] = acc;
    }
    return 1;
}

/* Despot V7 truth: one teardown for every autodiff abort path.
 *
 * lancius_ir_autodiff allocates tg->grad_nodes (line ~186) plus tg->graph and
 * tg itself. 45 of the abort paths below freed grad_map and fwd_to_full and
 * then called lancius_graph_destroy(tg->graph); free(tg); -- leaking
 * grad_nodes every time an unsupported forward op made autodiff fail loud.
 * ASan proved it: 72 bytes per failing lancius_ir_autodiff call.
 *
 * Routing every abort through this one function means the next op added
 * cannot reintroduce the leak: the compiler sees one free per allocation. */
static void autodiff_abort(lancius_training_graph* tg, lancius_node** fwd_to_full,
                           lancius_node** grad_map) {
    free(fwd_to_full);
    free(grad_map);
    if (tg) {
        free(tg->grad_nodes);
        lancius_graph_destroy(tg->graph);
        free(tg);
    }
}

static lancius_node* clone_forward_node(lancius_training_graph* tg, const lancius_node* old, lancius_node** fwd_to_full) {
    const lancius_node* in0 = (old->input_count > 0 && old->inputs && old->inputs[0]) ? fwd_to_full[old->inputs[0]->id] : NULL;
    const lancius_node* in1 = (old->input_count > 1 && old->inputs && old->inputs[1]) ? fwd_to_full[old->inputs[1]->id] : NULL;
    /* Despot truth: inputs[2] was derefed unguarded (LAYERNORM/GQA/ATTENTION). */
    const lancius_node* in2 = (old->input_count > 2 && old->inputs && old->inputs[2]) ? fwd_to_full[old->inputs[2]->id] : NULL;
    lancius_node* n = NULL;

        switch(old->op) {
            case LANCIUS_OP_INPUT: {
/* v12R1-204: handle 3D inputs so matmul_batched reconstructs correctly */
/* Pad shape to 4D to avoid OOB reads when ndim < 4 */
size_t s[4] = {1,1,1,1};
for (uint8_t _i = 0; _i < old->ndim && _i < 4; _i++) s[_i] = old->shape[_i];
if (old->ndim == 4) n = lancius_input_4d(tg->graph, s[0], s[1], s[2], s[3]);
else if (old->ndim == 3) n = lancius_input_3d(tg->graph, s[0], s[1], s[2]);
else n = lancius_input(tg->graph, s[0], s[1]);
if(n) {
    n->rt->buffer = old->rt->buffer;
    n->rt->buffer_int8 = old->rt->buffer_int8;
    n->rt->buffer_f32 = old->rt->buffer_f32;
    n->dtype = old->dtype; n->scale = old->scale;
    lancius_runtime_sync_from_legacy(n);
    if (n->rt) { n->rt->int8_owner = old->rt ? old->rt->int8_owner : LANCIUS_MEMORY_EXTERNAL; n->rt->f32_owner = old->rt ? old->rt->f32_owner : LANCIUS_MEMORY_EXTERNAL; }
}
break;
            }
            case LANCIUS_OP_CONST: {
                size_t s[4] = {1,1,1,1};
                for (uint8_t _i = 0; _i < old->ndim && _i < 4; _i++) s[_i] = old->shape[_i];
                if (old->ndim == 2) n = lancius_const(tg->graph, old->attr_val, s[0], s[1]);
                else if (old->ndim >= 1 && old->ndim <= 4) {
                    n = lancius_const_scalar(tg->graph, old->attr_val, old->ndim);
                    if (n) {
                        for (uint8_t _i = 0; _i < old->ndim; _i++) n->shape[_i] = old->shape[_i];
                        n->dtype = old->dtype; n->scale = old->scale;
                    }
                } else n = NULL;
                break;
            }
            case LANCIUS_OP_ADD: n = lancius_add(tg->graph, in0, in1); break;
            case LANCIUS_OP_SUB: n = lancius_sub(tg->graph, in0, in1); break;
            case LANCIUS_OP_MUL: n = lancius_mul(tg->graph, in0, in1); break;
            case LANCIUS_OP_MATMUL: n = lancius_matmul(tg->graph, in0, in1); break;
            case LANCIUS_OP_RELU: n = lancius_relu(tg->graph, in0); break;
            case LANCIUS_OP_TRANSPOSE: n = lancius_transpose(tg->graph, in0); break;
            case LANCIUS_OP_SUM: n = lancius_sum(tg->graph, in0); break;
            case LANCIUS_OP_SUM_AXIS0: n = lancius_sum_axis0(tg->graph, in0); break;
            case LANCIUS_OP_SUM_AXIS1: n = lancius_sum_axis1(tg->graph, in0); break;
            case LANCIUS_OP_SUM_AXIS_ND: n = lancius_sum_axis_nd(tg->graph, in0, old->axes[0]); break;
            case LANCIUS_OP_TRANSPOSE_BATCHED: n = lancius_transpose_batched(tg->graph, in0); break;
            case LANCIUS_OP_BROADCAST: {
                size_t s[4] = {1,1,1,1};
                for (uint8_t _i = 0; _i < old->ndim && _i < 4; _i++) s[_i] = old->shape[_i];
                if (old->ndim == 4) n = lancius_broadcast_4d(tg->graph, in0, s[0], s[1], s[2], s[3]);
                else if (old->ndim == 2) n = lancius_broadcast(tg->graph, in0, s[0], s[1]);
                else n = lancius_broadcast_to_shape(tg->graph, in0, s, old->ndim);
                break;
            }
            case LANCIUS_OP_SOFTMAX: n = lancius_softmax(tg->graph, in0); break;
            case LANCIUS_OP_LOG_SOFTMAX: n = lancius_log_softmax(tg->graph, in0); break;
            case LANCIUS_OP_CROSS_ENTROPY: n = lancius_cross_entropy(tg->graph, in0, in1); break;
            case LANCIUS_OP_TANH: n = lancius_tanh(tg->graph, in0); break;
            case LANCIUS_OP_LINEAR_TANH: {
                lancius_node* mm = lancius_matmul(tg->graph, in0, in1);
                lancius_node* ad = mm ? lancius_add(tg->graph, mm, in2) : NULL;
                n = ad ? lancius_tanh(tg->graph, ad) : NULL;
                break;
            }
            case LANCIUS_OP_LINEAR_GELU: {
                lancius_node* mm = lancius_matmul(tg->graph, in0, in1);
                lancius_node* ad = mm ? lancius_add(tg->graph, mm, in2) : NULL;
                n = ad ? lancius_gelu(tg->graph, ad) : NULL;
                break;
            }
            case LANCIUS_OP_DIV: n = lancius_div(tg->graph, in0, in1); break;
            case LANCIUS_OP_EXP: n = lancius_exp(tg->graph, in0); break;
            case LANCIUS_OP_LOG: n = lancius_log(tg->graph, in0); break;
            case LANCIUS_OP_SIGMOID: n = lancius_sigmoid(tg->graph, in0); break;
            case LANCIUS_OP_CONCAT: {
                lancius_node* cins[16];
                if (old->input_count > 16) { return NULL; }
                for (uint32_t _i = 0; _i < old->input_count; _i++) {
                    cins[_i] = fwd_to_full[old->inputs[_i]->id];
                    if (!cins[_i]) { return NULL; }
                }
                n = lancius_concat(tg->graph, (const lancius_node* const*)cins, old->input_count, old->axes[0]);
                break;
            }
            case LANCIUS_OP_SLICE: n = lancius_slice(tg->graph, in0, old->axes[0], old->axes[1], old->axes[2]); break;
            case LANCIUS_OP_DROPOUT: n = lancius_dropout(tg->graph, in0, old->attr_val, ((uint64_t)old->kernel_w << 32) | (uint64_t)old->kernel_h); break;
            case LANCIUS_OP_MSE: n = lancius_mse(tg->graph, in0, in1); break;
            case LANCIUS_OP_PERMUTE: {
                uint32_t axes[4] = {0,0,0,0};
                for (uint8_t _i = 0; _i < old->ndim && _i < 4; _i++) axes[_i] = old->axes[_i];
                n = lancius_permute(tg->graph, in0, axes[0], axes[1], axes[2], axes[3]);
                break;
            }
            case LANCIUS_OP_MATMUL_BATCHED: n = lancius_matmul_batched(tg->graph, in0, in1); break;
            case LANCIUS_OP_CONV2D: n = lancius_conv2d(tg->graph, in0, in1, old->stride, old->pad); break;
            case LANCIUS_OP_MAXPOOL2D: n = lancius_maxpool2d(tg->graph, in0, old->kernel_h, old->stride); break;
            case LANCIUS_OP_FLATTEN: n = lancius_flatten(tg->graph, in0); break;
            case LANCIUS_OP_RESHAPE: {
                size_t s[4] = {1,1,1,1};
                for (uint8_t _i = 0; _i < old->ndim && _i < 4; _i++) s[_i] = old->shape[_i];
                n = lancius_reshape(tg->graph, in0, old->ndim, s[0], s[1], s[2], s[3]);
                break;
            }
            /* Despot truth: transformer forward ops clone exactly so fwd_to_full
             * stays complete; backward still fails loud (no wrong grads). */
            case LANCIUS_OP_LAYERNORM: n = lancius_layernorm(tg->graph, in0, in1, in2); break;
            case LANCIUS_OP_RMSNORM: n = lancius_rmsnorm(tg->graph, in0, in1); break;
            case LANCIUS_OP_GELU: n = lancius_gelu(tg->graph, in0); break;
            case LANCIUS_OP_GQA: n = lancius_gqa(tg->graph, in0, in1, in2, old->kernel_h, old->kernel_w); break;
            case LANCIUS_OP_SWIGLU: n = lancius_swiglu(tg->graph, in0, in1); break;
            case LANCIUS_OP_EMBEDDING: n = lancius_embedding(tg->graph, in0, in1); break;
            case LANCIUS_OP_KV_CACHE_READ: n = NULL; break; /* KV_CACHE_READ forward not yet implemented */
            case LANCIUS_OP_KV_CACHE_WRITE: n = NULL; break; /* KV_CACHE_WRITE forward not yet implemented */
            case LANCIUS_OP_ROPE: {
                size_t s[4] = {1,1,1,1};
                for (uint8_t _i = 0; _i < old->ndim && _i < 4; _i++) s[_i] = old->shape[_i];
                n = lancius_rope(tg->graph, in0, s[0], s[1], s[2] / 2);
                break;
            }
            case LANCIUS_OP_ATTENTION:
                if (old->input_count >= 4 && old->inputs && old->inputs[3])
                    n = lancius_attention_masked(tg->graph, in0, in1, in2, fwd_to_full[old->inputs[3]->id]);
                else
                    n = lancius_attention(tg->graph, in0, in1, in2);
                break;
            /* Generation line: clone exactly; VJPs are below. */
            case LANCIUS_OP_CE_TOKENS:
                n = lancius_cross_entropy_tokens(tg->graph, in0, in1, old->attr_val);
                break;
            case LANCIUS_OP_CE_TOKENS_ROWS:
                n = lancius_cross_entropy_tokens_rows(tg->graph, in0, in1, old->attr_val);
                break;
            case LANCIUS_OP_WHERE:
                n = lancius_where(tg->graph, in0, in1, in2);
                break;
            case LANCIUS_OP_NOP: n = NULL; break; /* NOP: no forward clone, no backward */
            /* Despot truth: _BWD nodes must never appear in the forward graph.
             * Fail loud instead of silently cloning them. */
            case LANCIUS_OP_CONV2D_RELU_FUSED:
                // V10S FIX: Manually allocate to preserve the FUSED opcode!
                // Despot truth: rt attach checked (was NULL), output NOT aliased
                // (was shared with fwd graph: UAF + cross-execution overwrite).
                if (tg->graph->next_id == UINT32_MAX) {
                    lancius_set_error(LANCIUS_ERROR_INTERNAL);
                    return NULL;
                }
                n = (lancius_node*)lancius_arena_alloc(tg->graph->arena, sizeof(lancius_node), 8);
                if (n) {
                    memset(n, 0, sizeof(lancius_node));
                    n->id = tg->graph->next_id++;
                    if (!lancius_node_attach_runtime(tg->graph, n)) {
                        lancius_set_error(LANCIUS_ERROR_INTERNAL);
                        return NULL;
                    }
                    n->op = LANCIUS_OP_CONV2D_RELU_FUSED; // Crucial: Keep the fused opcode
                    n->ndim = 4;
                    n->input_count = 2;
                    n->inputs = (const lancius_node**)lancius_arena_alloc(tg->graph->arena, sizeof(lancius_node*) * 2, 8);
                    if (!n->inputs) {
                        lancius_set_error(LANCIUS_ERROR_INTERNAL);
                        return NULL;
                    }
                    n->inputs[0] = in0; n->inputs[1] = in1;
                    /* Pad shape to 4D to avoid OOB reads when ndim < 4 */
                    size_t s[4] = {1,1,1,1};
                    for (uint8_t _i = 0; _i < old->ndim && _i < 4; _i++) s[_i] = old->shape[_i];
                    n->shape[0] = s[0]; n->shape[1] = s[1]; n->shape[2] = s[2]; n->shape[3] = s[3];
                    n->kernel_h = old->kernel_h; n->kernel_w = old->kernel_w; n->stride = old->stride; n->pad = old->pad;
                    n->dtype = LANCIUS_DTYPE_FP64;
                    n->scale = 1.0;
                    n->rt->buffer = NULL;
                    lancius_runtime_sync_from_legacy(n);
                    // Track node in training graph
                    if (tg->graph->node_count >= tg->graph->node_cap) {
                        /* ILP32-safe: check before doubling so node_cap*2 cannot
                         * wrap size_t. On 32-bit, (size_t)UINT32_MAX + 1 is 0,
                         * which made the old guard always true. */
                        if ((size_t)tg->graph->node_cap > (size_t)UINT32_MAX / 2) {
                            lancius_set_error(LANCIUS_ERROR_INTERNAL);
                            return NULL;
                        }
                        size_t new_cap = tg->graph->node_cap == 0 ? 1024 : (size_t)tg->graph->node_cap * 2;
                        lancius_node** nn = (lancius_node**)realloc(tg->graph->nodes, sizeof(lancius_node*) * new_cap);
                        if (!nn) {
                            lancius_set_error(LANCIUS_ERROR_OOM);
                            return NULL;
                        }
                        tg->graph->nodes = nn;
                        tg->graph->node_cap = (uint32_t)new_cap;
                    }
                    tg->graph->nodes[tg->graph->node_count++] = n;
                }
                break;
            default:
                /* Despot truth: storing NULL and continuing builds a broken
                 * graph (was: silent). Fail loud. */
                lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP);
                return NULL;
        }
    return n;
}

/* ---- Registry-keyed VJP dispatch (incremental migration) ----
 * Handlers for ops whose VJP is a straight-line sequence. Migrated ops are
 * removed from the if/else chain below by the dispatch at the top of the
 * loop body; un-migrated ops keep their existing branches. Each handler
 * returns 1 on the neutral/success path; sticky errors from builders or
 * accum_grad are converted to a hard abort by the dispatcher. */
typedef int (*vjp_handler_fn)(lancius_training_graph* tg, lancius_node* fwd_n,
                               lancius_node* grad_out, lancius_node** fwd_to_full,
                               lancius_node** grad_map);

static int vjp_add(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                   lancius_node** fwd_to_full, lancius_node** grad_map) {
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, grad_out, fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, grad_out, fwd_to_full);
    return 1;
}

static int vjp_sub(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                   lancius_node** fwd_to_full, lancius_node** grad_map) {
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, grad_out, fwd_to_full);
    lancius_node* neg = lancius_const_scalar(tg->graph, -1.0, grad_out ? grad_out->ndim : 2);
    lancius_node* prod = (neg && grad_out) ? lancius_mul(tg->graph, grad_out, neg) : NULL;
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, prod, fwd_to_full);
    return 1;
}

static int vjp_mul(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                   lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* A = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* B = fwd_to_full[fwd_n->inputs[1]->id];
    lancius_node* gA = grad_out;
    lancius_node* gB = grad_out;
    {
        size_t ge = 0;
        if (gA && lancius_node_elements_checked(gA, &ge) && ge == 1 && A && A->ndim >= 1 && A->ndim <= 4) {
            size_t ae = 0;
            if (lancius_node_elements_checked(A, &ae) && ae > 1) {
                if (A->ndim == 2) gA = lancius_broadcast(tg->graph, gA, A->shape[0], A->shape[1]);
                else gA = lancius_broadcast_to_shape(tg->graph, gA, A->shape, A->ndim);
            }
        }
        if (gB && lancius_node_elements_checked(gB, &ge) && ge == 1 && B && B->ndim >= 1 && B->ndim <= 4) {
            size_t be = 0;
            if (lancius_node_elements_checked(B, &be) && be > 1) {
                if (B->ndim == 2) gB = lancius_broadcast(tg->graph, gB, B->shape[0], B->shape[1]);
                else gB = lancius_broadcast_to_shape(tg->graph, gB, B->shape, B->ndim);
            }
        }
    }
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_mul(tg->graph, gA, B), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, lancius_mul(tg->graph, gB, A), fwd_to_full);
    return 1;
}

static int vjp_relu(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                    lancius_node** fwd_to_full, lancius_node** grad_map) {
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_relu_bwd(tg->graph, grad_out, fwd_to_full[fwd_n->inputs[0]->id]), fwd_to_full);
    return 1;
}

static int vjp_tanh(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                    lancius_node** fwd_to_full, lancius_node** grad_map) {
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_tanh_bwd(tg->graph, grad_out, fwd_to_full[fwd_n->id]), fwd_to_full);
    return 1;
}

static int vjp_sigmoid(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                       lancius_node** fwd_to_full, lancius_node** grad_map) {
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_sigmoid_bwd(tg->graph, grad_out, fwd_to_full[fwd_n->id]), fwd_to_full);
    return 1;
}

static int vjp_exp(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                   lancius_node** fwd_to_full, lancius_node** grad_map) {
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_exp_bwd(tg->graph, grad_out, fwd_to_full[fwd_n->id]), fwd_to_full);
    return 1;
}

static int vjp_log(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                   lancius_node** fwd_to_full, lancius_node** grad_map) {
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_log_bwd(tg->graph, grad_out, fwd_to_full[fwd_n->inputs[0]->id]), fwd_to_full);
    return 1;
}

static int vjp_gelu(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                    lancius_node** fwd_to_full, lancius_node** grad_map) {
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_gelu_bwd(tg->graph, grad_out, fwd_to_full[fwd_n->inputs[0]->id]), fwd_to_full);
    return 1;
}

static int vjp_mse(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                   lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* P = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* T = fwd_to_full[fwd_n->inputs[1]->id];
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_mse_bwd(tg->graph, P, T, grad_out), fwd_to_full);
    return 1;
}

static int vjp_div(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                   lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* A = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* B = fwd_to_full[fwd_n->inputs[1]->id];
    (void)A;
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_div(tg->graph, grad_out, B), fwd_to_full);
    lancius_node* bb = lancius_mul(tg->graph, B, B);
    lancius_node* neg = lancius_const_scalar(tg->graph, -1.0, grad_out ? grad_out->ndim : 2);
    lancius_node* num = (neg && A) ? lancius_mul(tg->graph, lancius_mul(tg->graph, grad_out, A), neg) : NULL;
    lancius_node* dy = (bb && num) ? lancius_div(tg->graph, num, bb) : NULL;
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, dy, fwd_to_full);
    return 1;
}

static int vjp_matmul(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                      lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* A = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* B = fwd_to_full[fwd_n->inputs[1]->id];
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_matmul(tg->graph, grad_out, lancius_transpose(tg->graph, B)), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, lancius_matmul(tg->graph, lancius_transpose(tg->graph, A), grad_out), fwd_to_full);
    return 1;
}

static int vjp_softmax(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                       lancius_node** fwd_to_full, lancius_node** grad_map) {
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_softmax_bwd(tg->graph, grad_out, fwd_to_full[fwd_n->id]), fwd_to_full);
    return 1;
}

static int vjp_log_softmax(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                           lancius_node** fwd_to_full, lancius_node** grad_map) {
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_log_softmax_bwd(tg->graph, grad_out, fwd_to_full[fwd_n->id]), fwd_to_full);
    return 1;
}

static int vjp_transpose(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                         lancius_node** fwd_to_full, lancius_node** grad_map) {
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_transpose(tg->graph, grad_out), fwd_to_full);
    return 1;
}

static int vjp_flatten(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                       lancius_node** fwd_to_full, lancius_node** grad_map) {
    /* Flatten backward: reshape grad_out to input shape. */
    lancius_node* in = fwd_to_full[fwd_n->inputs[0]->id];
    if (!in) { lancius_set_error(LANCIUS_ERROR_INTERNAL); return 0; }
    size_t s[4] = {1,1,1,1};
    for (uint8_t _i = 0; _i < in->ndim && _i < 4; _i++) s[_i] = in->shape[_i];
    lancius_node* rs = lancius_reshape(tg->graph, grad_out, in->ndim, s[0], s[1], s[2], s[3]);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, rs, fwd_to_full);
    return 1;
}

static int vjp_reshape(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                       lancius_node** fwd_to_full, lancius_node** grad_map) {
    if (!fwd_n->inputs || !fwd_n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_INTERNAL); return 0; }
    lancius_node* full_input = fwd_to_full[fwd_n->inputs[0]->id];
    if (!full_input) { lancius_set_error(LANCIUS_ERROR_INTERNAL); return 0; }
    size_t s[4] = {1,1,1,1};
    for (uint8_t _i = 0; _i < full_input->ndim && _i < 4; _i++) s[_i] = full_input->shape[_i];
    lancius_node* rg = lancius_reshape(tg->graph, grad_out, full_input->ndim, s[0], s[1], s[2], s[3]);
    if (!rg) { lancius_set_error(LANCIUS_ERROR_INTERNAL); return 0; }
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, rg, fwd_to_full);
    return 1;
}

static int vjp_maxpool2d(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                         lancius_node** fwd_to_full, lancius_node** grad_map) {
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_maxpool2d_bwd(tg->graph, grad_out, fwd_to_full[fwd_n->inputs[0]->id], fwd_n->kernel_h, fwd_n->stride),
               fwd_to_full);
    return 1;
}

static int vjp_conv2d(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                      lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* A = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* W = fwd_to_full[fwd_n->inputs[1]->id];
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_conv2d_bwd(tg->graph, grad_out, A, W, fwd_n->stride, fwd_n->pad), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, lancius_conv2d_bwd_w(tg->graph, grad_out, A, fwd_n->kernel_h, fwd_n->kernel_w, fwd_n->stride, fwd_n->pad), fwd_to_full);
    return 1;
}

static int vjp_conv2d_relu_fused(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                                 lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* A = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* W = fwd_to_full[fwd_n->inputs[1]->id];
    lancius_node* fused_out = fwd_to_full[fwd_n->id];
    lancius_node* masked_grad = lancius_relu_bwd(tg->graph, grad_out, fused_out);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_conv2d_bwd(tg->graph, masked_grad, A, W, fwd_n->stride, fwd_n->pad), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, lancius_conv2d_bwd_w(tg->graph, masked_grad, A, fwd_n->kernel_h, fwd_n->kernel_w, fwd_n->stride, fwd_n->pad), fwd_to_full);
    return 1;
}

static int vjp_concat(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                      lancius_node** fwd_to_full, lancius_node** grad_map) {
    uint32_t axis = fwd_n->axes[0];
    uint32_t off = 0;
    for (uint32_t _i = 0; _i < fwd_n->input_count; _i++) {
        uint32_t len_i = (uint32_t)fwd_n->inputs[_i]->shape[axis];
        lancius_node* sl = lancius_slice(tg->graph, grad_out, axis, off, len_i);
        accum_grad(tg->graph, grad_map, fwd_n->inputs[_i]->id, sl, fwd_to_full);
        off += len_i;
    }
    return 1;
}

static int vjp_slice(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                     lancius_node** fwd_to_full, lancius_node** grad_map) {
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_slice_bwd(tg->graph, grad_out, fwd_to_full[fwd_n->inputs[0]->id],
                                 fwd_n->axes[0], fwd_n->axes[1], fwd_n->axes[2]), fwd_to_full);
    return 1;
}

static int vjp_dropout(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                       lancius_node** fwd_to_full, lancius_node** grad_map) {
    uint64_t seed = ((uint64_t)fwd_n->kernel_w << 32) | (uint64_t)fwd_n->kernel_h;
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_dropout_bwd(tg->graph, grad_out, fwd_to_full[fwd_n->inputs[0]->id],
                                   fwd_n->attr_val, seed), fwd_to_full);
    return 1;
}

static int vjp_embedding(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                         lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* IDX = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* W = fwd_to_full[fwd_n->inputs[1]->id];
    if (!IDX || !W) { lancius_set_error(LANCIUS_ERROR_INTERNAL); return 0; }
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, lancius_embedding_bwd(tg->graph, grad_out, IDX, W), fwd_to_full);
    return 1;
}

static int vjp_cross_entropy(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                             lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* A = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* Y = fwd_to_full[fwd_n->inputs[1]->id];
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_cross_entropy_bwd(tg->graph, A, Y, grad_out), fwd_to_full);
    return 1;
}

static int vjp_matmul_batched(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                              lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* A = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* B = fwd_to_full[fwd_n->inputs[1]->id];
    lancius_node* Bt = lancius_transpose_batched(tg->graph, B);
    lancius_node* At = lancius_transpose_batched(tg->graph, A);
    if (!Bt || !At) { lancius_set_error(LANCIUS_ERROR_INTERNAL); return 0; }
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_matmul_batched(tg->graph, grad_out, Bt), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, lancius_matmul_batched(tg->graph, At, grad_out), fwd_to_full);
    return 1;
}

static int vjp_transpose_batched(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                                 lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* tb = lancius_transpose_batched(tg->graph, grad_out);
    if (!tb) { lancius_set_error(LANCIUS_ERROR_INTERNAL); return 0; }
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, tb, fwd_to_full);
    return 1;
}

static int vjp_swiglu(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                      lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* G = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* U = fwd_to_full[fwd_n->inputs[1]->id];
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_swiglu_bwd_gate(tg->graph, grad_out, G, U), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, lancius_swiglu_bwd_up(tg->graph, grad_out, G, U), fwd_to_full);
    return 1;
}

static int vjp_rope(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                    lancius_node** fwd_to_full, lancius_node** grad_map) {
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_rope_bwd(tg->graph, grad_out, fwd_to_full[fwd_n->inputs[0]->id],
                                fwd_n->shape[0], fwd_n->shape[1], fwd_n->shape[2] / 2), fwd_to_full);
    return 1;
}

static int vjp_attention(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                         lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* Q = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* K = fwd_to_full[fwd_n->inputs[1]->id];
    lancius_node* V = fwd_to_full[fwd_n->inputs[2]->id];
    lancius_node* M = (fwd_n->input_count >= 4 && fwd_n->inputs && fwd_n->inputs[3])
                    ? fwd_to_full[fwd_n->inputs[3]->id] : NULL;
    if (M) {
        accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_attention_bwd_q_masked(tg->graph, grad_out, Q, K, V, M), fwd_to_full);
        accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, lancius_attention_bwd_k_masked(tg->graph, grad_out, Q, K, V, M), fwd_to_full);
        accum_grad(tg->graph, grad_map, fwd_n->inputs[2]->id, lancius_attention_bwd_v_masked(tg->graph, grad_out, Q, K, V, M), fwd_to_full);
    } else {
        accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_attention_bwd_q(tg->graph, grad_out, Q, K, V), fwd_to_full);
        accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, lancius_attention_bwd_k(tg->graph, grad_out, Q, K, V), fwd_to_full);
        accum_grad(tg->graph, grad_map, fwd_n->inputs[2]->id, lancius_attention_bwd_v(tg->graph, grad_out, Q, K, V), fwd_to_full);
    }
    return 1;
}

static int vjp_gqa(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                   lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* Q = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* K = fwd_to_full[fwd_n->inputs[1]->id];
    lancius_node* V = fwd_to_full[fwd_n->inputs[2]->id];
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_gqa_bwd_q(tg->graph, grad_out, Q, K, V, fwd_n->kernel_h, fwd_n->kernel_w), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, lancius_gqa_bwd_k(tg->graph, grad_out, Q, K, V, fwd_n->kernel_h, fwd_n->kernel_w), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[2]->id, lancius_gqa_bwd_v(tg->graph, grad_out, Q, K, V, fwd_n->kernel_h, fwd_n->kernel_w), fwd_to_full);
    return 1;
}

static int vjp_ce_tokens(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                         lancius_node** fwd_to_full, lancius_node** grad_map) {
    /* Sparse cross-entropy: dL/dlogits = (softmax - onehot)/valid.
     * The id tensor is integer-valued and carries no gradient. */
    lancius_node* logits_full = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* ids_full = fwd_to_full[fwd_n->inputs[1]->id];
    if (!logits_full || !ids_full) {
        lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return 0;
    }
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_cross_entropy_tokens_bwd(tg->graph, logits_full, ids_full,
                                                grad_out, fwd_n->attr_val),
               fwd_to_full);
    return 1;
}

static int vjp_ce_tokens_rows(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                              lancius_node** fwd_to_full, lancius_node** grad_map) {
    /* Per-row NLL: dlogits[r,c] = (softmax - onehot) * grad_rows[r];
     * the id tensor carries no gradient. */
    lancius_node* logits_full = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* ids_full = fwd_to_full[fwd_n->inputs[1]->id];
    if (!logits_full || !ids_full || !grad_out) {
        lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return 0;
    }
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_cross_entropy_tokens_rows_bwd(tg->graph, logits_full, ids_full,
                                                     grad_out, fwd_n->attr_val),
               fwd_to_full);
    return 1;
}

static int vjp_where(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                     lancius_node** fwd_to_full, lancius_node** grad_map) {
    /* out = cond ? a : b  =>  ga = where(cond, g, 0), gb = where(cond, 0, g) */
    lancius_node* cond_full = fwd_to_full[fwd_n->inputs[0]->id];
    if (!cond_full || !grad_out) {
        lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return 0;
    }
    lancius_node* zero_scalar = lancius_const_scalar(tg->graph, 0.0, grad_out->ndim);
    if (!zero_scalar) {
        lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return 0;
    }
    lancius_node* zeros = lancius_broadcast_to_shape(tg->graph, zero_scalar,
                                                     grad_out->shape, grad_out->ndim);
    if (!zeros) {
        lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return 0;
    }
    lancius_node* ga = lancius_where(tg->graph, cond_full, grad_out, zeros);
    lancius_node* gb = lancius_where(tg->graph, cond_full, zeros, grad_out);
    if (!ga || !gb) {
        lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return 0;
    }
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, ga, fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[2]->id, gb, fwd_to_full);
    return 1;
}

static int vjp_linear_tanh(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                           lancius_node** fwd_to_full, lancius_node** grad_map) {
    /* Fused linear+act: VJP through the decomposition
     * (pre-activation grad via the activation BWD, then matmul
     * adjoints; bias grad is the axis-0 reduction). */
    lancius_node* A = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* Wm = fwd_to_full[fwd_n->inputs[1]->id];
    lancius_node* Y = fwd_to_full[fwd_n->id];
    lancius_node* gpre = lancius_tanh_bwd(tg->graph, grad_out, Y);
    if (!gpre || !A || !Wm) { lancius_set_error(LANCIUS_ERROR_INTERNAL); return 0; }
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_matmul(tg->graph, gpre, lancius_transpose(tg->graph, Wm)), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id,
               lancius_matmul(tg->graph, lancius_transpose(tg->graph, A), gpre), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[2]->id,
               lancius_sum_axis0(tg->graph, gpre), fwd_to_full);
    return 1;
}

static int vjp_linear_gelu(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                           lancius_node** fwd_to_full, lancius_node** grad_map) {
    /* Fused linear+act: VJP through the decomposition
     * (pre-activation grad via the activation BWD, then matmul
     * adjoints; bias grad is the axis-0 reduction). */
    lancius_node* A = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* Wm = fwd_to_full[fwd_n->inputs[1]->id];
    lancius_node* Y = fwd_to_full[fwd_n->id];
    lancius_node* pre = (Y && Y->input_count > 0) ? (lancius_node*)Y->inputs[0] : NULL;
    lancius_node* gpre = pre ? lancius_gelu_bwd(tg->graph, grad_out, pre) : NULL;
    if (!gpre || !A || !Wm) { lancius_set_error(LANCIUS_ERROR_INTERNAL); return 0; }
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id,
               lancius_matmul(tg->graph, gpre, lancius_transpose(tg->graph, Wm)), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id,
               lancius_matmul(tg->graph, lancius_transpose(tg->graph, A), gpre), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[2]->id,
               lancius_sum_axis0(tg->graph, gpre), fwd_to_full);
    return 1;
}


static int vjp_sum(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                   lancius_node** fwd_to_full, lancius_node** grad_map) {
    /* Despot truth: SUM always reduces to scalar [1,1]; grad is scalar
     * broadcast to input shape for any 1..4-D input. Exact math:
     * d_input[i] = grad_out[0]. No [1,1]-for-3D lie. */
    lancius_node* full_input = fwd_to_full[fwd_n->inputs[0]->id];
    size_t ge = 0;
    bool is_scalar_grad = (lancius_node_elements_checked(grad_out, &ge) && ge == 1);
    if (full_input && is_scalar_grad && full_input->ndim >= 1 && full_input->ndim <= 4) {
        /* Despot truth: choose exact constructor directly; no trial that
         * leaves sticky errors to poison the end-of-iteration gate. */
        lancius_clear_error();
        lancius_node* bcast = NULL;
        if (full_input->ndim == 4) {
            bcast = lancius_broadcast_4d(tg->graph, grad_out, full_input->shape[0], full_input->shape[1], full_input->shape[2], full_input->shape[3]);
        } else if (full_input->ndim == 2) {
            bcast = lancius_broadcast(tg->graph, grad_out, full_input->shape[0], full_input->shape[1]);
        } else {
            bcast = lancius_broadcast_to_shape(tg->graph, grad_out, full_input->shape, full_input->ndim);
        }
        if (!bcast) {
            lancius_set_error(LANCIUS_ERROR_INTERNAL);
            return 0;
        }
        accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, bcast, fwd_to_full);
    } else {
        accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, grad_out, fwd_to_full);
    }
    return 1;
}

static int vjp_permute(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                       lancius_node** fwd_to_full, lancius_node** grad_map) {
    /* Despot truth: corrupt axes[i]>=4 wrote past inv_axes (stack OOB). */
    uint32_t inv_axes[4] = {0,0,0,0};
    if (lancius_validate_permutation(fwd_n->axes, 4) != LANCIUS_ERROR_OK) {
        lancius_set_error(LANCIUS_ERROR_INVALID_PERMUTATION);
        return 0;
    }
    for (int ii = 0; ii < 4; ii++) inv_axes[fwd_n->axes[ii]] = ii;
    {
        lancius_node* pg = lancius_permute(tg->graph, grad_out, inv_axes[0], inv_axes[1], inv_axes[2], inv_axes[3]);
        if (!pg || !accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, pg, fwd_to_full)) {
            if (lancius_get_error() == LANCIUS_ERROR_OK) lancius_set_error(LANCIUS_ERROR_INTERNAL);
            return 0;
        }
    }
    return 1;
}

static int vjp_sum_axis0(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                         lancius_node** fwd_to_full, lancius_node** grad_map) {
    /* Despot truth: SUM_AXIS0 [R,C]->[1,C]; grad [1,C] broadcast to [R,C].
     * Exact: d_input[r,c] = grad_out[0,c]. */
    lancius_node* full_input = fwd_to_full[fwd_n->inputs[0]->id];
    if (!full_input || full_input->ndim != 2) {
        lancius_set_error(LANCIUS_ERROR_INVALID_RANK);
        return 0;
    }
    lancius_node* b = lancius_broadcast(tg->graph, grad_out, full_input->shape[0], full_input->shape[1]);
    if (!b) {
        lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return 0;
    }
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, b, fwd_to_full);
    return 1;
}

static int vjp_sum_axis1(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                         lancius_node** fwd_to_full, lancius_node** grad_map) {
    /* Despot truth: SUM_AXIS1 [R,C]->[R,1]; grad [R,1] broadcast to [R,C].
     * Exact: d_input[r,c] = grad_out[r,0]. */
    lancius_node* full_input = fwd_to_full[fwd_n->inputs[0]->id];
    if (!full_input || full_input->ndim != 2) {
        lancius_set_error(LANCIUS_ERROR_INVALID_RANK);
        return 0;
    }
    lancius_node* b = lancius_broadcast(tg->graph, grad_out, full_input->shape[0], full_input->shape[1]);
    if (!b) {
        lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return 0;
    }
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, b, fwd_to_full);
    return 1;
}

static int vjp_sum_axis_nd(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                           lancius_node** fwd_to_full, lancius_node** grad_map) {
    /* R3-1: y = sum_axis_nd(x, a); dy/dx broadcasts grad over axis a.
     * Exact: d_input[i] = grad_out[proj(i)]. */
    lancius_node* full_input = fwd_to_full[fwd_n->inputs[0]->id];
    if (!full_input || full_input->ndim < 1 || full_input->ndim > 4) {
        lancius_set_error(LANCIUS_ERROR_INVALID_RANK);
        return 0;
    }
    lancius_node* b = lancius_broadcast_to_shape(tg->graph, grad_out, full_input->shape, full_input->ndim);
    if (!b) {
        lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return 0;
    }
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, b, fwd_to_full);
    return 1;
}

static int vjp_layernorm(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                         lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* X = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* Gm = fwd_to_full[fwd_n->inputs[1]->id];
    lancius_node* Bt = fwd_to_full[fwd_n->inputs[2]->id];
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_layernorm_bwd(tg->graph, grad_out, X, Gm, Bt), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, lancius_layernorm_bwd_gamma(tg->graph, grad_out, X, Gm), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[2]->id, lancius_layernorm_bwd_beta(tg->graph, grad_out, Bt), fwd_to_full);
    return 1;
}

static int vjp_rmsnorm(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                       lancius_node** fwd_to_full, lancius_node** grad_map) {
    lancius_node* X = fwd_to_full[fwd_n->inputs[0]->id];
    lancius_node* Gm = fwd_to_full[fwd_n->inputs[1]->id];
    accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, lancius_rmsnorm_bwd(tg->graph, grad_out, X, Gm), fwd_to_full);
    accum_grad(tg->graph, grad_map, fwd_n->inputs[1]->id, lancius_rmsnorm_bwd_gamma(tg->graph, grad_out, X, Gm), fwd_to_full);
    return 1;
}

static int vjp_broadcast(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                         lancius_node** fwd_to_full, lancius_node** grad_map) {

            /* Despot truth: BROADCAST backward must reduce grad_out over the
             * broadcast dimensions. For y = broadcast(x, shape), dx = sum over
             * dimensions where input_dim == 1 and output_dim > 1. */
            if (!fwd_n->inputs || !fwd_n->inputs[0]) {
                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                return 0;
            }
            lancius_node* full_input = fwd_to_full[fwd_n->inputs[0]->id];
            if (!full_input) {
                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                return 0;
            }
            /* Pad input shape to 4D */
            size_t in_shape[4] = {1,1,1,1};
            for (uint8_t _i = 0; _i < full_input->ndim && _i < 4; _i++) in_shape[_i] = full_input->shape[_i];
            /* Pad output shape to 4D */
            size_t out_shape[4] = {1,1,1,1};
            for (uint8_t _i = 0; _i < fwd_n->ndim && _i < 4; _i++) out_shape[_i] = fwd_n->shape[_i];
            /* Reduce over dimensions where input_dim == 1 and output_dim > 1.
             * Despot V6 truth: 4D partial reduction is exact via
             * permute+reshape+sum_axis0/1. Math: for y=broadcast(x),
             * dx[I] = sum_{J: bcast(J)=I} grad_out[J].
             * d==0: [D0,R]->sum_axis0; d==3: [P,D3]->sum_axis1;
             * d==1,2: permute axis to front, reduce, permute back.
             * ndim!=2,4 with needed reduction fails loud (no SUM_AXIS_ND). */
            lancius_node* grad = grad_out;
            size_t cur_shape[4] = {out_shape[0], out_shape[1], out_shape[2], out_shape[3]};
            for (int d = 3; d >= 0; d--) {
                if (d < (int)fwd_n->ndim && in_shape[d] == 1 && out_shape[d] > 1) {
                    if (fwd_n->ndim == 2) {
                        if (!grad || grad->ndim != 2) {
                            lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP);
                            return 0;
                        }
                        if (d == 0) {
                            grad = lancius_sum_axis0(tg->graph, grad);
                            cur_shape[0] = 1;
                        } else {
                            grad = lancius_sum_axis1(tg->graph, grad);
                            cur_shape[1] = 1;
                        }
                    } else if (fwd_n->ndim == 4) {
                        if (!grad || grad->ndim != 4) {
                            lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP);
                            return 0;
                        }
                        if (grad->shape[0] != cur_shape[0] || grad->shape[1] != cur_shape[1] ||
                            grad->shape[2] != cur_shape[2] || grad->shape[3] != cur_shape[3]) {
                            lancius_set_error(LANCIUS_ERROR_INTERNAL);
                            return 0;
                        }
                        if (d == 0) {
                            size_t rest = 0;
                            if (!lancius_checked_product_shape(&cur_shape[1], 3, &rest) || rest == 0) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            lancius_node* reshaped = lancius_reshape(tg->graph, grad, 2, cur_shape[0], rest, 1, 1);
                            if (!reshaped) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            lancius_node* summed = lancius_sum_axis0(tg->graph, reshaped);
                            if (!summed) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            grad = lancius_reshape(tg->graph, summed, 4, 1, cur_shape[1], cur_shape[2], cur_shape[3]);
                            cur_shape[0] = 1;
                        } else if (d == 3) {
                            size_t pre = 0;
                            if (!lancius_checked_product_shape(cur_shape, 3, &pre) || pre == 0) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            lancius_node* reshaped = lancius_reshape(tg->graph, grad, 2, pre, cur_shape[3], 1, 1);
                            if (!reshaped) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            lancius_node* summed = lancius_sum_axis1(tg->graph, reshaped);
                            if (!summed) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            grad = lancius_reshape(tg->graph, summed, 4, cur_shape[0], cur_shape[1], cur_shape[2], 1);
                            cur_shape[3] = 1;
                        } else if (d == 1) {
                            lancius_node* perm = lancius_permute(tg->graph, grad, 1, 0, 2, 3);
                            if (!perm) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            size_t rest = cur_shape[0] * cur_shape[2] * cur_shape[3];
                            if (cur_shape[0] != 0 && cur_shape[2] != 0 && cur_shape[3] != 0) {
                                if (cur_shape[0] > SIZE_MAX / cur_shape[2] ||
                                    cur_shape[0] * cur_shape[2] > SIZE_MAX / cur_shape[3]) rest = 0;
                            }
                            if (rest == 0) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            lancius_node* reshaped = lancius_reshape(tg->graph, perm, 2, cur_shape[1], rest, 1, 1);
                            if (!reshaped) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            lancius_node* summed = lancius_sum_axis0(tg->graph, reshaped);
                            if (!summed) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            lancius_node* tmp = lancius_reshape(tg->graph, summed, 4, 1, cur_shape[0], cur_shape[2], cur_shape[3]);
                            if (!tmp) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            grad = lancius_permute(tg->graph, tmp, 1, 0, 2, 3);
                            cur_shape[1] = 1;
                        } else {
                            lancius_node* perm = lancius_permute(tg->graph, grad, 2, 0, 1, 3);
                            if (!perm) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            size_t rest = cur_shape[0] * cur_shape[1] * cur_shape[3];
                            if (cur_shape[0] != 0 && cur_shape[1] != 0 && cur_shape[3] != 0) {
                                if (cur_shape[0] > SIZE_MAX / cur_shape[1] ||
                                    cur_shape[0] * cur_shape[1] > SIZE_MAX / cur_shape[3]) rest = 0;
                            }
                            if (rest == 0) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            lancius_node* reshaped = lancius_reshape(tg->graph, perm, 2, cur_shape[2], rest, 1, 1);
                            if (!reshaped) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            lancius_node* summed = lancius_sum_axis0(tg->graph, reshaped);
                            if (!summed) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            lancius_node* tmp = lancius_reshape(tg->graph, summed, 4, 1, cur_shape[0], cur_shape[1], cur_shape[3]);
                            if (!tmp) {
                                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                return 0;
                            }
                            grad = lancius_permute(tg->graph, tmp, 1, 2, 0, 3);
                            cur_shape[2] = 1;
                        }
                    } else {
                        /* R3-1: general N-dim axis (ndim 1, 3, or any future
                         * rank): reduce each broadcast axis directly. */
                        if (!grad || grad->ndim != fwd_n->ndim) {
                            lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP);
                            return 0;
                        }
                        for (int dd = (int)fwd_n->ndim - 1; dd >= 0; dd--) {
                            if (in_shape[dd] == 1 && out_shape[dd] > 1) {
                                lancius_node* r = lancius_sum_axis_nd(tg->graph, grad, (uint32_t)dd);
                                if (!r) {
                                    lancius_set_error(LANCIUS_ERROR_INTERNAL);
                                    return 0;
                                }
                                grad = r;
                                cur_shape[dd] = 1;
                            }
                        }
                    }
                    if (!grad) {
                        lancius_set_error(LANCIUS_ERROR_INTERNAL);
                        return 0;
                    }
                }
            }
            accum_grad(tg->graph, grad_map, fwd_n->inputs[0]->id, grad, fwd_to_full);

    return 1;
}

/* Default VJP: ops with no dedicated handler. Preserves the original
 * error codes: KV-cache ops and unknown ops -> UNSUPPORTED_OP; a
 * backward op that leaked into the forward graph -> INVALID_MODEL.
 * Returning 0 aborts the build (caller checks sticky error). */
static int vjp_default(lancius_training_graph* tg, lancius_node* fwd_n, lancius_node* grad_out,
                       lancius_node** fwd_to_full, lancius_node** grad_map) {
    (void)tg; (void)grad_out; (void)fwd_to_full; (void)grad_map;
    if (fwd_n->op == LANCIUS_OP_KV_CACHE_READ ||
        fwd_n->op == LANCIUS_OP_KV_CACHE_WRITE) {
        lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP);
        return 0;
    }
    if (lancius_op_is_backward(fwd_n->op)) {
        lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
        return 0;
    }
    lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP);
    return 0;
}
static const vjp_handler_fn vjp_handlers[] = {
    [LANCIUS_OP_ADD]         = vjp_add,
    [LANCIUS_OP_SUB]         = vjp_sub,
    [LANCIUS_OP_MUL]         = vjp_mul,
    [LANCIUS_OP_MATMUL]      = vjp_matmul,
    [LANCIUS_OP_RELU]        = vjp_relu,
    [LANCIUS_OP_TANH]        = vjp_tanh,
    [LANCIUS_OP_SIGMOID]     = vjp_sigmoid,
    [LANCIUS_OP_EXP]         = vjp_exp,
    [LANCIUS_OP_LOG]         = vjp_log,
    [LANCIUS_OP_GELU]        = vjp_gelu,
    [LANCIUS_OP_MSE]         = vjp_mse,
    [LANCIUS_OP_DIV]         = vjp_div,
    [LANCIUS_OP_SOFTMAX]     = vjp_softmax,
    [LANCIUS_OP_LOG_SOFTMAX] = vjp_log_softmax,
    [LANCIUS_OP_TRANSPOSE]   = vjp_transpose,
    [LANCIUS_OP_FLATTEN]     = vjp_flatten,
    [LANCIUS_OP_RESHAPE]     = vjp_reshape,
    [LANCIUS_OP_MAXPOOL2D]   = vjp_maxpool2d,
    [LANCIUS_OP_CONV2D]      = vjp_conv2d,
    [LANCIUS_OP_CONV2D_RELU_FUSED] = vjp_conv2d_relu_fused,
    [LANCIUS_OP_CONCAT]      = vjp_concat,
    [LANCIUS_OP_SLICE]       = vjp_slice,
    [LANCIUS_OP_DROPOUT]     = vjp_dropout,
    [LANCIUS_OP_EMBEDDING]   = vjp_embedding,
    [LANCIUS_OP_CROSS_ENTROPY] = vjp_cross_entropy,
    [LANCIUS_OP_MATMUL_BATCHED] = vjp_matmul_batched,
    [LANCIUS_OP_TRANSPOSE_BATCHED] = vjp_transpose_batched,
    [LANCIUS_OP_SWIGLU]          = vjp_swiglu,
    [LANCIUS_OP_ROPE]            = vjp_rope,
    [LANCIUS_OP_ATTENTION]       = vjp_attention,
    [LANCIUS_OP_GQA]             = vjp_gqa,
    [LANCIUS_OP_CE_TOKENS]       = vjp_ce_tokens,
    [LANCIUS_OP_CE_TOKENS_ROWS]  = vjp_ce_tokens_rows,
    [LANCIUS_OP_WHERE]           = vjp_where,
    [LANCIUS_OP_LINEAR_TANH]     = vjp_linear_tanh,
    [LANCIUS_OP_LINEAR_GELU]     = vjp_linear_gelu,
    [LANCIUS_OP_SUM]             = vjp_sum,
    [LANCIUS_OP_PERMUTE]         = vjp_permute,
    [LANCIUS_OP_SUM_AXIS0]       = vjp_sum_axis0,
    [LANCIUS_OP_SUM_AXIS1]       = vjp_sum_axis1,
    [LANCIUS_OP_SUM_AXIS_ND]     = vjp_sum_axis_nd,
    [LANCIUS_OP_LAYERNORM]       = vjp_layernorm,
    [LANCIUS_OP_RMSNORM]         = vjp_rmsnorm,
    [LANCIUS_OP_BROADCAST]       = vjp_broadcast,
};

static lancius_training_graph* autodiff_build(lancius_graph* fwd_g, lancius_node* loss_node,
                                              size_t checkpoint_segment, double* seed_buffer) {
    if (!loss_node) return NULL; // Prevent segfault on malformed graphs
    if (!fwd_g || fwd_g->next_id == 0) return NULL;
    /* Despot truth: sticky errors from prior graphs must not poison this build,
     * and any shape failure inside backward aborts the whole training graph. */
    lancius_clear_error();
    lancius_training_graph* tg = (lancius_training_graph*)calloc(1, sizeof(lancius_training_graph));
    if (!tg) return NULL;
    tg->graph = lancius_graph_create();
    if (!tg->graph) { free(tg); return NULL; }
    tg->max_id = fwd_g->next_id;
    tg->grad_nodes = (lancius_node**)calloc(fwd_g->next_id, sizeof(lancius_node*));
    if (!tg->grad_nodes) { autodiff_abort(tg, NULL, NULL); return NULL; }

    lancius_node** fwd_to_full = (lancius_node**)calloc(fwd_g->next_id, sizeof(lancius_node*));
    if (!fwd_to_full) { autodiff_abort(tg, NULL, NULL); return NULL; }
    for(uint32_t i=0; i<fwd_g->node_count; i++) {
        lancius_node* old = fwd_g->nodes[i];
        if (!old) continue;
        if (lancius_op_is_backward(old->op)) {
            lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
            autodiff_abort(tg, fwd_to_full, NULL);return NULL;
        }
        lancius_node* n = clone_forward_node(tg, old, fwd_to_full);
        if (!n && lancius_get_error() != LANCIUS_ERROR_OK) {
            autodiff_abort(tg, fwd_to_full, NULL); return NULL;
        }
        fwd_to_full[old->id] = n;
    }

    /* Despot truth: foreign loss_node id OOB-read/wrote grad_map (was unchecked). */
    if (loss_node->id >= fwd_g->next_id) {
        lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
        autodiff_abort(tg, fwd_to_full, NULL);return NULL;
    }
    {
        bool member = false;
        for (uint32_t _i = 0; _i < fwd_g->node_count; _i++) {
            if (fwd_g->nodes[_i] == loss_node) { member = true; break; }
        }
        if (!member) {
            lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
            autodiff_abort(tg, fwd_to_full, NULL);return NULL;
        }
    }

    lancius_node** grad_map = (lancius_node**)calloc(fwd_g->next_id, sizeof(lancius_node*));
    if (!grad_map) { autodiff_abort(tg, fwd_to_full, NULL);return NULL; }
    if (seed_buffer) {
        lancius_node* seed = lancius_input(tg->graph, loss_node->ndim > 0 ? loss_node->shape[0] : 1,
                                          loss_node->ndim > 1 ? loss_node->shape[1] : 1);
        if (!seed) {
            lancius_set_error(LANCIUS_ERROR_INTERNAL);
            autodiff_abort(tg, fwd_to_full, grad_map); return NULL;
        }
        lancius_node_bind_external(seed, seed_buffer);
        grad_map[loss_node->id] = seed;
    } else {
        grad_map[loss_node->id] = lancius_const(tg->graph, 1.0, 1, 1);
    }
    if (!grad_map[loss_node->id]) {
        /* Despot truth: NULL seed (OOM) made the whole loop skip and return
         * an empty grad graph as success (was unchecked). */
        lancius_set_error(LANCIUS_ERROR_OOM);
        autodiff_abort(tg, fwd_to_full, grad_map);return NULL;
    }

    size_t cur_seg = SIZE_MAX;
    for (int i = fwd_g->node_count - 1; i >= 0; i--) {
        lancius_node* fwd_n = fwd_g->nodes[i];
        /* Despot truth: a corrupt graph must fail loud, not dereference NULL.
         * The forward scheduler rejects NULL nodes, but autodiff is a separate
         * entry point and clang's analyzer flags this dereference. */
        if (!fwd_n) {
            lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID);
            autodiff_abort(tg, fwd_to_full, grad_map);return NULL;
        }

        /* Checkpointing: on entering a segment (reverse order), recompute its
         * forward activations from the segment boundary. The recomputed nodes
         * replace the Phase-A clones in fwd_to_full, so only segment boundary
         * activations stay live across the backward pass. */
        if (checkpoint_segment > 0) {
            size_t seg = (size_t)i / checkpoint_segment;
            if (seg != cur_seg) {
                cur_seg = seg;
                size_t seg_start = seg * checkpoint_segment;
                size_t seg_end = seg_start + checkpoint_segment;
                if (seg_end > fwd_g->node_count) seg_end = fwd_g->node_count;
                for (size_t j = seg_start; j < seg_end; j++) {
                    lancius_node* fo = fwd_g->nodes[j];
                    if (!fo) continue;
                    if (fo->op == LANCIUS_OP_INPUT || fo->op == LANCIUS_OP_CONST ||
                        fo->op == LANCIUS_OP_NOP) continue;
                    /* Only recompute what this segment's VJPs can use: an
                     * unconsumed recompute would be a graph sink and the
                     * memory planner would pin it to the last wave. */
                    int consumed_here = 0;
                    for (size_t ci = seg_start; ci < seg_end && !consumed_here; ci++) {
                        lancius_node* cons = fwd_g->nodes[ci];
                        if (!cons || !cons->inputs) continue;
                        for (uint32_t ii = 0; ii < cons->input_count; ii++)
                            if (cons->inputs[ii] == fo) { consumed_here = 1; break; }
                    }
                    if (!consumed_here) continue;
                    lancius_node* rec = clone_forward_node(tg, fo, fwd_to_full);
                    if (!rec && lancius_get_error() != LANCIUS_ERROR_OK) {
                        autodiff_abort(tg, fwd_to_full, grad_map); return NULL;
                    }
                    if (rec) fwd_to_full[fo->id] = rec;
                }
            }
        }

        lancius_node* grad_out = grad_map[fwd_n->id];
        if (!grad_out) continue;
        if (fwd_n->op == LANCIUS_OP_INPUT || fwd_n->op == LANCIUS_OP_CONST) continue;
        if (fwd_n->op == LANCIUS_OP_NOP) continue; // V9 Fix: Skip neutralized nodes

        /* Despot truth: all backward ops below access fwd_n->inputs[N]->id.
         * Validate inputs exist before dereferencing. */
        if (!fwd_n->inputs) {
            lancius_set_error(LANCIUS_ERROR_INTERNAL);
            autodiff_abort(tg, fwd_to_full, grad_map);return NULL;
        }

        {
            vjp_handler_fn h = ((size_t)fwd_n->op < (sizeof(vjp_handlers) / sizeof(vjp_handlers[0])))
                               ? vjp_handlers[fwd_n->op] : NULL;
            if (!h) h = vjp_default;
            {
                int _hr = h(tg, fwd_n, grad_out, fwd_to_full, grad_map);
                if (_hr == 0) {
                    if (lancius_get_error() == LANCIUS_ERROR_OK) lancius_set_error(LANCIUS_ERROR_INTERNAL);
                    autodiff_abort(tg, fwd_to_full, grad_map); return NULL;
                }
            }
        }
        /* Despot truth: any sticky shape error from accum_grad or builders
         * aborts the whole training graph. A NULL grad must never train as zero. */
        if (lancius_get_error() != LANCIUS_ERROR_OK) {
            lancius_set_error(LANCIUS_ERROR_INTERNAL);
            autodiff_abort(tg, fwd_to_full, grad_map);return NULL;
        }
    }

    for(uint32_t i=0; i<fwd_g->next_id; i++) tg->grad_nodes[i] = grad_map[i];
    tg->loss_node = fwd_to_full[loss_node->id];
    /* Keep the forward->clone map: higher-order differentiation needs it to
     * address second-order gradients by forward input id. */
    tg->fwd_clones = fwd_to_full;

    free(grad_map);
    return tg;
}

void lancius_training_graph_destroy(lancius_training_graph* tg) {
    if (!tg) return;
    free(tg->fwd_clones);
    free(tg->grad_nodes);
    lancius_graph_destroy(tg->graph);
    free(tg);
}

lancius_training_graph* lancius_ir_autodiff_grad(lancius_training_graph* tg, lancius_node* grad_node) {
    if (!tg || !tg->graph || !grad_node) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    return lancius_ir_autodiff(tg->graph, grad_node);
}

lancius_node* lancius_second_grad(lancius_training_graph* outer,
                                 const lancius_training_graph* inner,
                                 uint32_t fwd_id) {
    if (!outer || !inner) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (!inner->fwd_clones || fwd_id >= inner->max_id) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return NULL; }
    lancius_node* clone = inner->fwd_clones[fwd_id];
    if (!clone || clone->id >= outer->max_id) return NULL;
    return outer->grad_nodes[clone->id];
}

lancius_training_graph* lancius_ir_autodiff(lancius_graph* fwd_g, lancius_node* loss_node) {
    return autodiff_build(fwd_g, loss_node, 0, NULL);
}

lancius_training_graph* lancius_ir_autodiff_seeded(lancius_graph* fwd_g, lancius_node* loss_node,
                                                  double* seed_buffer) {
    if (!seed_buffer) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    return autodiff_build(fwd_g, loss_node, 0, seed_buffer);
}

int lancius_per_sample_grads(lancius_training_graph* tg, lancius_node* param,
                             lancius_schedule* bwd, lancius_arena* ar,
                             double* seed_buffer, size_t batch, double* out) {
    if (!tg || !param || !bwd || !ar || !seed_buffer || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (batch == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    size_t pn = 0;
    if (!lancius_node_elements_checked(param, &pn) || pn == 0) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (pn > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
    lancius_node* gn = tg->grad_nodes[param->id];
    if (!gn) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }

    for (size_t r = 0; r < batch; r++) {
        for (size_t i = 0; i < batch; i++) seed_buffer[i] = (i == r) ? 1.0 : 0.0;
        for (uint32_t w = 0; w < bwd->wave_count; w++)
            for (uint32_t k = 0; k < bwd->waves[w].node_count; k++) {
                lancius_node* n = bwd->waves[w].nodes[k];
                if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) { n->rt->buffer = NULL; n->rt->buffer_f32 = NULL; }
            }
        lancius_clear_error();
        lancius_schedule_execute(bwd, ar);
        if (lancius_get_error() != LANCIUS_ERROR_OK || !gn->rt->buffer) return -1;
        memcpy(out + r * pn, gn->rt->buffer, pn * sizeof(double));
        lancius_arena_reset(ar);
    }
    return 0;
}

lancius_training_graph* lancius_ir_autodiff_checkpointed(lancius_graph* fwd_g, lancius_node* loss_node,
                                                        size_t segment_size) {
    return autodiff_build(fwd_g, loss_node, segment_size, NULL);
}

static void set_node_dtype(lancius_node* n, lancius_dtype dtype) {
    if (!n) return;
    n->dtype = dtype;
    if (n->rt) n->rt->dtype = dtype;
}

lancius_training_graph* lancius_ir_autodiff_mixed(lancius_graph* fwd_g, lancius_node* loss_node,
                                                 lancius_dtype activation_dtype) {
    lancius_training_graph* tg = lancius_ir_autodiff(fwd_g, loss_node);
    if (!tg) return NULL;
    if (activation_dtype == LANCIUS_DTYPE_FP64) return tg;
    if (activation_dtype != LANCIUS_DTYPE_FP32) {
        lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_DTYPE);
        lancius_training_graph_destroy(tg);
        return NULL;
    }

    lancius_graph* bg = tg->graph;
    for (uint32_t i = 0; i < bg->node_count; i++) {
        lancius_node* n = bg->nodes[i];
        if (!n) continue;
        if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) continue;
        set_node_dtype(n, activation_dtype);
    }

    /* The harvest interface stays FP64: the loss and every accumulated
     * gradient are read as doubles by the trainer. */
    set_node_dtype(tg->loss_node, LANCIUS_DTYPE_FP64);
    for (uint32_t i = 0; i < tg->max_id; i++)
        if (tg->grad_nodes[i]) set_node_dtype(tg->grad_nodes[i], LANCIUS_DTYPE_FP64);
    return tg;
}

int lancius_training_graph_add_grad_hook(lancius_training_graph* tg,
                                         lancius_grad_hook_fn fn, void* ctx) {
    if (!tg || !fn) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (tg->n_hooks >= 8) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    tg->hook_fn[tg->n_hooks] = fn;
    tg->hook_ctx[tg->n_hooks] = ctx;
    tg->n_hooks++;
    return 0;
}

int lancius_training_graph_apply_grad_hooks(lancius_training_graph* tg) {
    if (!tg) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (tg->n_hooks == 0) return 0;
    for (uint32_t id = 0; id < tg->max_id; id++) {
        lancius_node* gn = tg->grad_nodes[id];
        if (!gn || !gn->rt->buffer) continue;
        size_t n = 0;
        if (!lancius_node_elements_checked(gn, &n) || n == 0) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
        for (size_t h = 0; h < tg->n_hooks; h++)
            if (tg->hook_fn[h](tg->hook_ctx[h], id, gn->rt->buffer, n) != 0) {
                lancius_set_error(LANCIUS_ERROR_INTERNAL);
                return -1;
            }
    }
    return 0;
}
