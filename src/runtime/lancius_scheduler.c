#include "lancius/lancius_scheduler.h"
#include "lancius/lancius_profiler.h"
#include "lancius/lancius_op_registry.h"
#include "lancius/lancius_memory_planner.h"
#include "lancius/lancius_transformer.h"
#include "lancius/lancius_vision_ops.h"
#include "lancius/lancius_kernels.h"
#include "lancius/lancius_validate.h"
#include "lancius/lancius_checked.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>

lancius_schedule* lancius_ir_schedule(const lancius_graph* g) {
    if (!g || g->node_count == 0) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return NULL; }
    lancius_schedule* sched = (lancius_schedule*)calloc(1, sizeof(lancius_schedule));
    if (!sched) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    if (g->next_id == 0 || !g->nodes) { free(sched); lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return NULL; }
    if (g->next_id > LANCIUS_MAX_TENSOR_ELEMS) { free(sched); lancius_set_error(LANCIUS_ERROR_LIMIT); return NULL; }
    uint32_t* in_degree = (uint32_t*)calloc(g->next_id, sizeof(uint32_t));
    lancius_node** queue = (lancius_node**)malloc(sizeof(lancius_node*) * (size_t)g->node_count);
    if (!in_degree || !queue) { free(in_degree); free(queue); free(sched); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }

    for (uint32_t i = 0; i < g->node_count; i++) {
        if (!g->nodes[i] || g->nodes[i]->id >= g->next_id) { free(in_degree); free(queue); free(sched->waves); free(sched); lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return NULL; }
        in_degree[g->nodes[i]->id] = g->nodes[i]->input_count;
    }

    uint32_t wave_cap = 16;
    sched->waves = (lancius_wave*)malloc(sizeof(lancius_wave) * wave_cap);
    if (!sched->waves) { free(in_degree); free(queue); free(sched); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    uint32_t processed = 0;

    while (processed < g->node_count) {
        uint32_t q_tail = 0;
        for (uint32_t i = 0; i < g->node_count; i++) {
            lancius_node* n = g->nodes[i];
            if (in_degree[n->id] == 0) {
                queue[q_tail++] = n;
                in_degree[n->id] = UINT32_MAX;
            }
        }
        if (q_tail == 0) {
            lancius_set_error(LANCIUS_ERROR_GRAPH_CYCLE);
            for (uint32_t w = 0; w < sched->wave_count; w++) free(sched->waves[w].nodes);
            free(sched->waves); free(sched);
            free(in_degree); free(queue);
            return NULL;
        }
        if (sched->wave_count >= wave_cap) {
            if (wave_cap > UINT32_MAX / 2) {
                lancius_set_error(LANCIUS_ERROR_OOM);
                for (uint32_t w = 0; w < sched->wave_count; w++) free(sched->waves[w].nodes);
                free(sched->waves); free(sched);
                free(in_degree); free(queue);
                return NULL;
            }
            wave_cap *= 2;
            lancius_wave* nw = (lancius_wave*)realloc(sched->waves, sizeof(lancius_wave) * (size_t)wave_cap);
            if (!nw) {
                lancius_set_error(LANCIUS_ERROR_OOM);
                for (uint32_t w = 0; w < sched->wave_count; w++) free(sched->waves[w].nodes);
                free(sched->waves); free(sched);
                free(in_degree); free(queue);
                return NULL;
            }
            sched->waves = nw;
        }
        lancius_wave* w = &sched->waves[sched->wave_count++];
        w->node_count = q_tail;
        w->nodes = (lancius_node**)malloc(sizeof(lancius_node*) * (size_t)q_tail);
        if (!w->nodes) {
            lancius_set_error(LANCIUS_ERROR_OOM);
            sched->wave_count--;
            for (uint32_t ww = 0; ww < sched->wave_count; ww++) free(sched->waves[ww].nodes);
            free(sched->waves); free(sched);
            free(in_degree); free(queue);
            return NULL;
        }
        memcpy(w->nodes, queue, sizeof(lancius_node*) * q_tail);

        for (uint32_t i = 0; i < g->node_count; i++) {
            lancius_node* n = g->nodes[i];
            if (in_degree[n->id] == UINT32_MAX) continue;
            bool ready = true;
            for (uint32_t j = 0; j < n->input_count; j++) {
                if (!n->inputs || !n->inputs[j] || n->inputs[j]->id >= g->next_id) { ready = false; break; }
                if (in_degree[n->inputs[j]->id] != UINT32_MAX) { ready = false; break; }
            }
            if (ready) in_degree[n->id] = 0;
        }
        processed += q_tail;
    }
    free(in_degree); free(queue);
    return sched;
}

lancius_schedule* lancius_ir_schedule_ordered(const lancius_graph* g) {
    if (!g || g->node_count == 0 || g->next_id == 0 || !g->nodes) {
        lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID);
        return NULL;
    }
    if (g->next_id > LANCIUS_MAX_TENSOR_ELEMS) { lancius_set_error(LANCIUS_ERROR_LIMIT); return NULL; }

    uint32_t* wave_of = (uint32_t*)malloc((size_t)g->next_id * sizeof(uint32_t));
    if (!wave_of) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    for (uint32_t i = 0; i < g->next_id; i++) wave_of[i] = UINT32_MAX;

    uint32_t prev = 0;
    int have_prev = 0;
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        if (!n || n->id >= g->next_id) { free(wave_of); lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return NULL; }
        uint32_t w = 0;
        for (uint32_t j = 0; j < n->input_count; j++) {
            const lancius_node* in = n->inputs ? n->inputs[j] : NULL;
            if (!in || in->id >= g->next_id || wave_of[in->id] == UINT32_MAX) {
                /* Not topologically ordered: this scheduler needs producers
                 * to appear before consumers. */
                free(wave_of);
                lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID);
                return NULL;
            }
            if (wave_of[in->id] + 1 > w) w = wave_of[in->id] + 1;
        }
        /* Preserve insertion order: a node never precedes the node before it. */
        if (have_prev && prev > w) w = prev;
        if (w == UINT32_MAX) { free(wave_of); lancius_set_error(LANCIUS_ERROR_OVERFLOW); return NULL; }
        wave_of[n->id] = w;
        prev = w;
        have_prev = 1;
    }

    uint32_t waves = prev + 1;
    uint32_t* count = (uint32_t*)calloc(waves, sizeof(uint32_t));
    uint32_t* fill = (uint32_t*)calloc(waves, sizeof(uint32_t));
    lancius_schedule* sched = (lancius_schedule*)calloc(1, sizeof(lancius_schedule));
    if (!count || !fill || !sched) {
        free(wave_of); free(count); free(fill); free(sched);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return NULL;
    }
    for (uint32_t i = 0; i < g->node_count; i++) count[wave_of[g->nodes[i]->id]]++;
    sched->waves = (lancius_wave*)malloc(sizeof(lancius_wave) * waves);
    if (!sched->waves) {
        free(wave_of); free(count); free(fill); free(sched);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return NULL;
    }
    sched->wave_count = waves;
    for (uint32_t w = 0; w < waves; w++) {
        sched->waves[w].node_count = count[w];
        sched->waves[w].nodes = count[w] ? (lancius_node**)malloc(sizeof(lancius_node*) * count[w]) : NULL;
        if (count[w] && !sched->waves[w].nodes) {
            free(wave_of); free(count); free(fill);
            lancius_schedule_destroy(sched);
            lancius_set_error(LANCIUS_ERROR_OOM);
            return NULL;
        }
    }
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        uint32_t w = wave_of[n->id];
        sched->waves[w].nodes[fill[w]++] = n;
    }
    free(wave_of); free(count); free(fill);
    return sched;
}

static void execute_permute(lancius_node* n);
static void execute_matmul_batched(lancius_node* n);
static void execute_node_math(lancius_node* n);

/* FP64 view of a cache's K/V storage. FP32 caches are widened into owned
 * mirrors (the whole allocation) that the caller frees. */
static int cache_double_views(const lancius_kv_cache* cache,
                              const double** k, const double** v,
                              double** owned_k, double** owned_v) {
    *owned_k = NULL;
    *owned_v = NULL;
    *k = NULL;
    *v = NULL;
    if (lancius_kv_cache_dtype(cache) != LANCIUS_DTYPE_FP32) {
        *k = (const double*)lancius_kv_cache_k_buffer(cache, NULL);
        *v = (const double*)lancius_kv_cache_v_buffer(cache, NULL);
        return 0;
    }
    size_t batch = lancius_kv_cache_batch(cache);
    size_t maxs = lancius_kv_cache_max_seq_len(cache);
    size_t hidden = lancius_kv_cache_hidden_size(cache);
    if (batch == 0 || maxs == 0 || hidden == 0 || batch > SIZE_MAX / maxs ||
        batch * maxs > SIZE_MAX / hidden ||
        batch * maxs * hidden > SIZE_MAX / sizeof(double)) {
        lancius_set_error(LANCIUS_ERROR_OVERFLOW);
        return -1;
    }
    size_t total = batch * maxs * hidden;
    const float* kf = (const float*)lancius_kv_cache_k_buffer_f32(cache, NULL);
    const float* vf = (const float*)lancius_kv_cache_v_buffer_f32(cache, NULL);
    if (!kf || !vf) return -1;
    double* wk = (double*)malloc(total * sizeof(double));
    double* wv = (double*)malloc(total * sizeof(double));
    if (!wk || !wv) {
        free(wk);
        free(wv);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return -1;
    }
    for (size_t i = 0; i < total; i++) { wk[i] = (double)kf[i]; wv[i] = (double)vf[i]; }
    *k = wk;
    *v = wv;
    *owned_k = wk;
    *owned_v = wv;
    return 0;
}
static void execute_mixed_node(lancius_node* n);

/*
 * Mixed-precision storage policy.
 *
 * A node stored as FP32 still computes in FP64: its FP32 operands are widened
 * into temporaries, the exact FP64 op runs, and the result is rounded back to
 * FP32. Weights (INPUT), gradients and the loss stay FP64, so no loss scaling
 * is needed -- the only precision loss is the FP32 rounding of stored
 * activations.
 *
 * The wrapper only rewrites this node's own `inputs` entries (pointing them at
 * widened copies) and its own dtype/runtime fields, never another node's, so
 * it is safe inside a parallel wave.
 */
/* Ops with a native FP32 forward kernel: float storage AND float compute, so
 * the widen-compute-round wrapper is not needed. Every operand must already
 * be FP32. Anything else stays on the exact FP64 path. */
static int all_inputs_f32(const lancius_node* n) {
    for (uint32_t i = 0; i < n->input_count; i++) {
        const lancius_node* in = n->inputs ? n->inputs[i] : NULL;
        if (!in || in->dtype != LANCIUS_DTYPE_FP32 || !in->runtime_data_f32) return 0;
    }
    return 1;
}

static int native_f32_op(const lancius_node* n) {
    if (!n || n->dtype != LANCIUS_DTYPE_FP32 || !n->runtime_data_f32) return 0;
    switch (n->op) {
        case LANCIUS_OP_GELU:
        case LANCIUS_OP_SOFTMAX:
            return n->input_count >= 1 && all_inputs_f32(n);
        case LANCIUS_OP_RMSNORM:
            return n->input_count >= 2 && all_inputs_f32(n);
        case LANCIUS_OP_TANH:
        case LANCIUS_OP_EXP:
        case LANCIUS_OP_SIGMOID:
            return n->input_count >= 1 && all_inputs_f32(n);
        case LANCIUS_OP_RELU_BWD:
        case LANCIUS_OP_GELU_BWD:
        case LANCIUS_OP_TANH_BWD:
        case LANCIUS_OP_EXP_BWD:
        case LANCIUS_OP_LOG_BWD:
        case LANCIUS_OP_SIGMOID_BWD:
            return n->input_count >= 2 && all_inputs_f32(n);
        case LANCIUS_OP_SOFTMAX_BWD:
            return n->input_count >= 2 && all_inputs_f32(n);
        case LANCIUS_OP_ATTENTION_BWD_Q:
        case LANCIUS_OP_ATTENTION_BWD_K:
        case LANCIUS_OP_ATTENTION_BWD_V: {
            if (n->input_count < 4 || !all_inputs_f32(n)) return 0;
            const lancius_node* gd = n->inputs[0];
            const lancius_node* q = n->inputs[1];
            const lancius_node* k = n->inputs[2];
            const lancius_node* v = n->inputs[3];
            if (!gd || !q || !k || !v || gd->ndim != 3 || q->ndim != 3 || k->ndim != 3 || v->ndim != 3) return 0;
            return q->shape[0] == k->shape[0] && q->shape[1] == k->shape[1] &&
                   q->shape[2] == k->shape[2] && v->shape[0] == k->shape[0] &&
                   v->shape[1] == k->shape[1] && v->shape[2] == k->shape[2] &&
                   gd->shape[0] == q->shape[0] && gd->shape[1] == q->shape[1] &&
                   gd->shape[2] == q->shape[2];
        }
        case LANCIUS_OP_MATMUL_BATCHED: {
            if (n->input_count < 2 || !all_inputs_f32(n)) return 0;
            const lancius_node* a = n->inputs[0];
            const lancius_node* b = n->inputs[1];
            return a && b && a->ndim == 3 && b->ndim == 3 && a->shape[0] == b->shape[0] &&
                   a->shape[2] == b->shape[1] && n->ndim == 3 &&
                   n->shape[0] == a->shape[0] && n->shape[1] == a->shape[1] &&
                   n->shape[2] == b->shape[2];
        }
        case LANCIUS_OP_TRANSPOSE_BATCHED: {
            if (n->input_count < 1 || !all_inputs_f32(n)) return 0;
            const lancius_node* a = n->inputs[0];
            return a && a->ndim == 3 && n->ndim == 3 &&
                   n->shape[0] == a->shape[0] && n->shape[1] == a->shape[2] && n->shape[2] == a->shape[1];
        }
        case LANCIUS_OP_SUB:
        case LANCIUS_OP_ADD:
        case LANCIUS_OP_MUL: {
            if (n->input_count < 2 || !all_inputs_f32(n)) return 0;
            /* Exact matching shapes only; broadcast stays on the exact path. */
            const lancius_node* a = n->inputs[0];
            const lancius_node* b = n->inputs[1];
            if (a->ndim != b->ndim || a->ndim != n->ndim) return 0;
            for (uint8_t i = 0; i < n->ndim; i++)
                if (a->shape[i] != b->shape[i]) return 0;
            return 1;
        }
        case LANCIUS_OP_ATTENTION:
            /* No cache and no mask operand: those keep the FP64 compute path. */
            if (n->rt && n->rt->transformer_state) return 0;
            if (n->input_count != 3 || !n->inputs || !n->inputs[0] ||
                n->inputs[0]->ndim != 3) return 0;
            return all_inputs_f32(n);
        default:
            return 0;
    }
}

static int mixed_wrap_needed(const lancius_node* n) {
    if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) return 0;
    if (n->dtype == LANCIUS_DTYPE_BF16) return 1; /* storage-only: exact FP64 math */
    if (n->dtype == LANCIUS_DTYPE_FP32) {
        if (native_f32_op(n)) return 0;
        /* Native FP32 matmul (FP32 in/out, FP64 accumulation) is exact and
         * faster; keep it when it applies. */
        if (n->op == LANCIUS_OP_MATMUL && n->inputs && n->input_count >= 2 &&
            n->inputs[0] && n->inputs[1] &&
            n->inputs[0]->dtype == LANCIUS_DTYPE_FP32 &&
            n->inputs[1]->dtype == LANCIUS_DTYPE_FP32 &&
            n->inputs[0]->runtime_data_f32 && n->inputs[1]->runtime_data_f32 &&
            n->runtime_data_f32) return 0;
        return 1;
    }
    /* An FP64 consumer (gradient accumulation, the loss) still needs its
     * FP32 operands widened; otherwise it would read NULL runtime_data. */
    for (uint32_t i = 0; i < n->input_count; i++) {
        const lancius_node* in = n->inputs ? n->inputs[i] : NULL;
        if (in && in->dtype == LANCIUS_DTYPE_FP32 && in->runtime_data_f32) return 1;
    }
    return 0;
}

static void execute_mixed_node(lancius_node* n) {
    const int round_f32 = (n->dtype == LANCIUS_DTYPE_FP32);
    const int round_bf16 = (n->dtype == LANCIUS_DTYPE_BF16);
    const int round_output = round_f32 || round_bf16;
    size_t elems = 0;
    if (round_output) {
        if (!lancius_node_elements_checked(n, &elems) || elems == 0) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }
        if (elems > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (round_f32 && !n->runtime_data_f32) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        if (round_bf16 && !n->runtime_data_bf16) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    }
    double* out64 = round_output ? (double*)malloc(elems * sizeof(double)) : NULL;
    if (round_output && !out64) { lancius_set_error(LANCIUS_ERROR_OOM); return; }

    size_t ic = n->input_count;
    const lancius_node** saved = ic ? (const lancius_node**)malloc(ic * sizeof(*saved)) : NULL;
    lancius_node* copies = ic ? (lancius_node*)malloc(ic * sizeof(*copies)) : NULL;
    if (ic && (!saved || !copies)) {
        free(saved); free(copies); free(out64);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return;
    }

    for (size_t i = 0; i < ic; i++) {
        saved[i] = NULL;
        const lancius_node* in = n->inputs ? n->inputs[i] : NULL;
        if (!in) continue;
        int is_f32 = (in->dtype == LANCIUS_DTYPE_FP32 && in->runtime_data_f32);
        int is_bf16 = (in->dtype == LANCIUS_DTYPE_BF16 && in->runtime_data_bf16);
        if (!is_f32 && !is_bf16) continue;
        size_t ie = 0;
        if (!lancius_node_elements_checked(in, &ie) || ie == 0 || ie > SIZE_MAX / sizeof(double)) {
            for (size_t j = 0; j < i; j++) if (saved[j]) { n->inputs[j] = saved[j]; free(copies[j].runtime_data); }
            free(saved); free(copies); free(out64);
            lancius_set_error(LANCIUS_ERROR_LIMIT);
            return;
        }
        double* widened = (double*)malloc(ie * sizeof(double));
        if (!widened) {
            for (size_t j = 0; j < i; j++) if (saved[j]) { n->inputs[j] = saved[j]; free(copies[j].runtime_data); }
            free(saved); free(copies); free(out64);
            lancius_set_error(LANCIUS_ERROR_OOM);
            return;
        }
        for (size_t k = 0; k < ie; k++)
            widened[k] = is_f32 ? (double)in->runtime_data_f32[k]
                                : (double)lancius_bf16_to_f32(in->runtime_data_bf16[k]);
        copies[i] = *in;
        copies[i].dtype = LANCIUS_DTYPE_FP64;
        copies[i].runtime_data = widened;
        copies[i].runtime_data_f32 = NULL;
        copies[i].runtime_data_bf16 = NULL;
        saved[i] = in;
        n->inputs[i] = &copies[i];
    }

    lancius_dtype saved_dtype = n->dtype;
    float* saved_out32 = n->runtime_data_f32;
    uint16_t* saved_out16 = n->runtime_data_bf16;
    if (round_output) {
        n->dtype = LANCIUS_DTYPE_FP64;
        n->runtime_data = out64;
        n->runtime_data_f32 = NULL;
        n->runtime_data_bf16 = NULL;
    }
    execute_node_math(n);
    int err = (int)lancius_get_error();
    if (round_output) {
        n->dtype = saved_dtype;
        n->runtime_data = NULL; /* low-precision nodes keep their result in their own buffer */
        n->runtime_data_f32 = saved_out32;
        n->runtime_data_bf16 = saved_out16;
    }

    for (size_t i = 0; i < ic; i++) {
        if (saved[i]) {
            n->inputs[i] = saved[i];
            free(copies[i].runtime_data);
        }
    }
    if (round_output && err == LANCIUS_ERROR_OK) {
        if (round_f32) {
            for (size_t k = 0; k < elems; k++) n->runtime_data_f32[k] = (float)out64[k];
        } else {
            for (size_t k = 0; k < elems; k++) n->runtime_data_bf16[k] = lancius_f32_to_bf16((float)out64[k]);
        }
    }
    free(saved);
    free(copies);
    free(out64);
    if (n->rt) lancius_runtime_sync_from_legacy(n);
}


/* v12R1 hostile fix: N-dim broadcast-aware binary elementwise.
 * Previous code did flat a[k]+b[k], which is wrong + OOB whenever
 * shapes differ with a 1-dim (e.g. [2,2] vs [1,2]). Correct math:
 * out[I] = A[bcast(I)] OP B[bcast(I)], where bcast maps dim->0 if input dim==1. */
static void execute_broadcast_binary(lancius_node* n, int op) {
    if (!n || n->input_count < 2 || !n->inputs) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
    const lancius_node* A = n->inputs[0];
    const lancius_node* B = n->inputs[1];
    if (!A || !B) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    double* a = A->runtime_data; double* b = B->runtime_data; double* o = n->runtime_data;
    if (!a || !b || !o) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    uint8_t nd = n->ndim;
    if (nd == 0 || nd > 4) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
    if (op < 0 || op > 3) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP); return; }
    if (A->ndim > nd || B->ndim > nd) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
    if (A->ndim == 0 || A->ndim > 4 || B->ndim == 0 || B->ndim > 4) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
    /* Trailing-rank alignment (NumPy semantics): leading missing dims are 1. */
    size_t out_shape[4] = {1,1,1,1}, a_shape[4] = {1,1,1,1}, b_shape[4] = {1,1,1,1};
    for (uint8_t i = 0; i < nd && i < 4; i++) {
        out_shape[i] = n->shape[i];
    }
    {
        uint8_t a_off = nd - A->ndim, b_off = nd - B->ndim;
        for (uint8_t i = 0; i < A->ndim; i++) a_shape[a_off + i] = A->shape[i];
        for (uint8_t i = 0; i < B->ndim; i++) b_shape[b_off + i] = B->shape[i];
    }
    /* Compatibility: each dim must satisfy a==1 || b==1 || a==b, and out==max(a,b). */
    for (uint8_t i = 0; i < nd; i++) {
        size_t da = a_shape[i], db = b_shape[i], dout = out_shape[i];
        if (da != 1 && db != 1 && da != db) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        size_t expect = (da > db) ? da : db;
        if (dout != expect) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
    }
    size_t a_stride[4] = {0,0,0,0}, b_stride[4] = {0,0,0,0};
    a_stride[nd-1] = 1; b_stride[nd-1] = 1;
    for (int i = (int)nd-2; i >= 0; i--) {
        size_t an = a_shape[i+1] ? a_shape[i+1] : 1;
        size_t bn = b_shape[i+1] ? b_shape[i+1] : 1;
        if (an && a_stride[i+1] > SIZE_MAX / an) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (bn && b_stride[i+1] > SIZE_MAX / bn) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        a_stride[i] = a_stride[i+1] * an;
        b_stride[i] = b_stride[i+1] * bn;
    }
    size_t total = 1;
    for (uint8_t i = 0; i < nd; i++) {
        if (out_shape[i] == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        if (out_shape[i] && total > SIZE_MAX / out_shape[i]) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        total *= out_shape[i];
    }
    size_t a_elems = 0, b_elems = 0;
    if (!lancius_node_elements_checked(A, &a_elems) || !lancius_node_elements_checked(B, &b_elems)) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }
    if (a_elems == 0 || b_elems == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    size_t idx[4] = {0,0,0,0};
    for (size_t lin = 0; lin < total; lin++) {
        size_t rem = lin;
        for (int d = (int)nd-1; d >= 0; d--) {
            idx[d] = out_shape[d] ? (rem % out_shape[d]) : 0;
            rem /= (out_shape[d] ? out_shape[d] : 1);
        }
        size_t ai = 0, bi = 0;
        for (uint8_t d = 0; d < nd; d++) {
            size_t a_c = (a_shape[d] == 1) ? 0 : idx[d];
            size_t b_c = (b_shape[d] == 1) ? 0 : idx[d];
            if (a_c && a_stride[d] && a_c > (SIZE_MAX - ai) / a_stride[d]) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
            if (b_c && b_stride[d] && b_c > (SIZE_MAX - bi) / b_stride[d]) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
            ai += a_c * a_stride[d];
            bi += b_c * b_stride[d];
        }
        if (ai >= a_elems || bi >= b_elems) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        double av = a[ai], bv = b[bi];
        if (op == 0) o[lin] = av + bv;
        else if (op == 1) o[lin] = av - bv;
        else if (op == 2) o[lin] = av * bv;
        else {
            if (bv == 0.0) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
            o[lin] = av / bv;
        }
    }
}

/* Native FP32 forward execution. Only ops accepted by native_f32_op reach
 * here; everything else was either wrapped (exact FP64) or rejected. */
static void execute_node_math_f32(lancius_node* n) {
    if (!n || !n->runtime_data_f32) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    size_t elems = 0;
    if (!lancius_node_elements_checked(n, &elems) || elems == 0) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }
    switch (n->op) {
        case LANCIUS_OP_SUB:
        case LANCIUS_OP_ADD:
        case LANCIUS_OP_MUL: {
            if (!n->inputs || n->input_count < 2) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
            const float* a = n->inputs[0] ? n->inputs[0]->runtime_data_f32 : NULL;
            const float* b = n->inputs[1] ? n->inputs[1]->runtime_data_f32 : NULL;
            if (!a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            if (n->op == LANCIUS_OP_ADD) kernel_add_f32(n->runtime_data_f32, a, b, elems);
            else if (n->op == LANCIUS_OP_SUB) {
                for (size_t i = 0; i < elems; i++) n->runtime_data_f32[i] = a[i] - b[i];
            } else kernel_mul_f32(n->runtime_data_f32, a, b, elems);
            return;
        }
        case LANCIUS_OP_TANH:
        case LANCIUS_OP_EXP:
        case LANCIUS_OP_SIGMOID: {
            const float* a = (n->inputs && n->input_count >= 1 && n->inputs[0]) ? n->inputs[0]->runtime_data_f32 : NULL;
            if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            for (size_t i = 0; i < elems; i++) {
                float x = a[i];
                n->runtime_data_f32[i] = n->op == LANCIUS_OP_TANH ? tanhf(x)
                                       : n->op == LANCIUS_OP_EXP ? expf(x)
                                       : 1.0f / (1.0f + expf(-x));
            }
            return;
        }
        case LANCIUS_OP_RELU_BWD:
        case LANCIUS_OP_GELU_BWD:
        case LANCIUS_OP_TANH_BWD:
        case LANCIUS_OP_EXP_BWD:
        case LANCIUS_OP_LOG_BWD:
        case LANCIUS_OP_SIGMOID_BWD:
        case LANCIUS_OP_SOFTMAX_BWD: {
            if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
            const float* gd = n->inputs[0]->runtime_data_f32;
            const float* x2 = n->inputs[1]->runtime_data_f32;
            if (!gd || !x2) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            switch (n->op) {
                case LANCIUS_OP_RELU_BWD: kernel_relu_bwd_f32(n->runtime_data_f32, gd, x2, elems); break;
                case LANCIUS_OP_GELU_BWD: kernel_gelu_bwd_f32(n->runtime_data_f32, gd, x2, elems); break;
                case LANCIUS_OP_TANH_BWD: kernel_tanh_bwd_f32(n->runtime_data_f32, gd, x2, elems); break;
                case LANCIUS_OP_EXP_BWD: kernel_exp_bwd_f32(n->runtime_data_f32, gd, x2, elems); break;
                case LANCIUS_OP_LOG_BWD: kernel_log_bwd_f32(n->runtime_data_f32, gd, x2, elems); break;
                case LANCIUS_OP_SIGMOID_BWD: kernel_sigmoid_bwd_f32(n->runtime_data_f32, gd, x2, elems); break;
                default: {
                    size_t C = n->ndim ? n->shape[n->ndim - 1] : 0;
                    size_t R = C ? elems / C : 0;
                    if (R == 0 || C == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
                    kernel_softmax_bwd_f32(n->runtime_data_f32, gd, x2, R, C);
                    break;
                }
            }
            return;
        }
        case LANCIUS_OP_MATMUL_BATCHED: {
            if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
            const lancius_node* an = n->inputs[0];
            const lancius_node* bn = n->inputs[1];
            const float* A = an->runtime_data_f32;
            const float* B = bn->runtime_data_f32;
            if (!A || !B) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            kernel_matmul_batched_f32(n->runtime_data_f32, A, B, an->shape[0], an->shape[1], an->shape[2], bn->shape[2]);
            return;
        }
        case LANCIUS_OP_TRANSPOSE_BATCHED: {
            const lancius_node* an = (n->inputs && n->input_count >= 1) ? n->inputs[0] : NULL;
            const float* A = an ? an->runtime_data_f32 : NULL;
            if (!A) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            kernel_transpose_batched_f32(n->runtime_data_f32, A, an->shape[0], an->shape[1], an->shape[2]);
            return;
        }
        case LANCIUS_OP_GELU: {
            const float* a = (n->inputs && n->input_count >= 1 && n->inputs[0]) ? n->inputs[0]->runtime_data_f32 : NULL;
            if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            kernel_gelu_f32(n->runtime_data_f32, a, elems);
            return;
        }
        case LANCIUS_OP_ATTENTION_BWD_Q:
        case LANCIUS_OP_ATTENTION_BWD_K:
        case LANCIUS_OP_ATTENTION_BWD_V: {
            if (!n->inputs || n->input_count < 4) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
            const float* gd = n->inputs[0] ? n->inputs[0]->runtime_data_f32 : NULL;
            const float* q = n->inputs[1] ? n->inputs[1]->runtime_data_f32 : NULL;
            const float* k = n->inputs[2] ? n->inputs[2]->runtime_data_f32 : NULL;
            const float* v = n->inputs[3] ? n->inputs[3]->runtime_data_f32 : NULL;
            if (!gd || !q || !k || !v) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            size_t S = n->inputs[1]->shape[0], H = n->inputs[1]->shape[1], D = n->inputs[1]->shape[2];
            if (n->op == LANCIUS_OP_ATTENTION_BWD_Q) kernel_attention_bwd_q_f32(n->runtime_data_f32, gd, q, k, v, S, H, D);
            else if (n->op == LANCIUS_OP_ATTENTION_BWD_K) kernel_attention_bwd_k_f32(n->runtime_data_f32, gd, q, k, v, S, H, D);
            else kernel_attention_bwd_v_f32(n->runtime_data_f32, gd, q, k, v, S, H, D);
            return;
        }
        case LANCIUS_OP_SOFTMAX: {
            const float* a = (n->inputs && n->input_count >= 1 && n->inputs[0]) ? n->inputs[0]->runtime_data_f32 : NULL;
            if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            size_t C = n->ndim ? n->shape[n->ndim - 1] : 0;
            size_t R = C ? elems / C : 0;
            if (R == 0 || C == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
            kernel_softmax_f32(n->runtime_data_f32, a, R, C);
            return;
        }
        case LANCIUS_OP_RMSNORM: {
            if (!n->inputs || n->input_count < 2) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
            const float* a = n->inputs[0] ? n->inputs[0]->runtime_data_f32 : NULL;
            const float* gam = n->inputs[1] ? n->inputs[1]->runtime_data_f32 : NULL;
            if (!a || !gam) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            size_t hidden = 0;
            if (!lancius_node_elements_checked(n->inputs[1], &hidden) || hidden == 0 || elems % hidden != 0) {
                lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return;
            }
            kernel_rmsnorm_f32(n->runtime_data_f32, a, gam, elems / hidden, hidden, 1e-5f);
            return;
        }
        case LANCIUS_OP_ATTENTION: {
            if (!n->inputs || n->input_count != 3) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
            const lancius_node* qn = n->inputs[0];
            const lancius_node* kn = n->inputs[1];
            const lancius_node* vn = n->inputs[2];
            if (!qn || !kn || !vn) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
            if (qn->ndim != 3 || kn->ndim != 3 || vn->ndim != 3) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
            const float* q = qn->runtime_data_f32;
            const float* k = kn->runtime_data_f32;
            const float* v = vn->runtime_data_f32;
            if (!q || !k || !v) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            size_t S = qn->shape[0], H = qn->shape[1], D = qn->shape[2];
            if (kn->shape[0] != S || vn->shape[0] != S || kn->shape[1] != H || vn->shape[1] != H ||
                kn->shape[2] != D || vn->shape[2] != D) {
                lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return;
            }
            kernel_attention_f32(n->runtime_data_f32, q, k, v, S, H, D);
            return;
        }
        default:
            lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_DTYPE);
            return;
    }
}

/* Optional per-op profiling (see lancius_profiler.h). NULL on the hot path. */
static _Thread_local lancius_profiler* tls_profiler;
/* Optional anomaly scan (debug): report the first non-finite output. */
static _Thread_local FILE* tls_anomaly_err;
static _Thread_local uint64_t tls_profile_start;

static uint64_t profile_clock_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void execute_node_math(lancius_node* n) {
    if (!n) return;
    lancius_runtime_sync_from_legacy(n); /* A1 */

    /* Mixed-precision storage: FP32-stored activations execute exactly in
     * FP64 and are rounded back. Handled before the FP32 dtype guard. */
    if (mixed_wrap_needed(n)) { execute_mixed_node(n); return; }

    /*
     * v11A2 Section 10/11:
     * FP32 tensors use runtime_data_f32.
     */
    if (n->dtype == LANCIUS_DTYPE_FP32) {
        if (!n->runtime_data_f32) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }

        if (n->op != LANCIUS_OP_MATMUL &&
            n->op != LANCIUS_OP_INPUT &&
            n->op != LANCIUS_OP_CONST &&
            !native_f32_op(n)) {
            lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_DTYPE);
            return;
        }
    } else if (!n->runtime_data) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return;
    }

    if (n->dtype == LANCIUS_DTYPE_FP32 && n->op != LANCIUS_OP_MATMUL &&
        n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) {
        execute_node_math_f32(n);
        return;
    }

    size_t elements = 0;
    if (!lancius_node_elements_checked(n, &elements)) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }

    // CRITICAL FIX: Execute Cross-Entropy BEFORE the Vision Ops router hijacks it
    if (n->op == LANCIUS_OP_CROSS_ENTROPY) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* x = n->inputs[0]->runtime_data; double* y = n->inputs[1]->runtime_data;
        if (!x || !y) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t R = n->inputs[0]->shape[0]; size_t C = n->inputs[0]->shape[1];
        /* Despot truth: R==0/C==0 guards (bwd had them, fwd divided by R). */
        if (R == 0 || C == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        /* Despot truth: forward and backward must use the same R/C source.
         * Forward uses input shape; backward uses output shape. They must match. */
        if (n->shape[0] != 1 || n->shape[1] != 1) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        {
            size_t xe = 0, ye = 0;
            if (!lancius_node_elements_checked(n->inputs[0], &xe) || !lancius_node_elements_checked(n->inputs[1], &ye) || xe != ye || xe != R * C) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        double total_loss = 0.0;
        for(size_t r=0; r<R; r++) {
            double max_val = x[r*C];
            for(size_t c=1; c<C; c++) if(x[r*C+c] > max_val) max_val = x[r*C+c];
            double sum_exp = 0.0;
            for(size_t c=0; c<C; c++) sum_exp += exp(x[r*C+c] - max_val);
            /* Despot truth: degenerate softmax denominator is NUMERICAL, not 1e30.
               Must match BWD which fails loud — no silent masking. */
            if (!(sum_exp > 0.0) || !isfinite(sum_exp)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
            /* Keep log-sum-exp shifted. Forming max_val + log(sum_exp) and
             * then subtracting max_val loses log(sum_exp) when logits share
             * a very large common offset. */
            double log_sum_exp_shifted = log(sum_exp);
            for(size_t c=0; c<C; c++) {
                double yc = y[r*C+c];
                /* Despot V9 truth: NaN/Inf/negative targets are corrupt labels,
                 * not skippable zeros. BWD differentiates y raw (NaN propagates),
                 * so FWD skipping yc<=0 silently disagreed with its own VJP
                 * (fwd finite + err 0, bwd NaN). Fail loud like the INT8-scale
                 * and degenerate-denominator contracts. yc==0 stays skipped:
                 * 0*log p is 0 by convention. Verified against torch: valid
                 * one-hot/soft targets agree to 1e-15; NaN now NUMERICAL. */
                if (!isfinite(yc) || yc < 0.0) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
                if (yc > 0.0) {
                    double log_prob = (x[r*C+c] - max_val) - log_sum_exp_shifted;
                    total_loss -= yc * log_prob;
                    if (!isfinite(total_loss)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
                }
            }
        }
        n->runtime_data[0] = total_loss / R;
        if (!isfinite(n->runtime_data[0])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
        if (n->runtime_data[0] < 0.0 && n->runtime_data[0] > -1e-12) n->runtime_data[0] = 0.0;
        return;
    

    }
    else if (n->op == LANCIUS_OP_CROSS_ENTROPY_BWD) {
        if (!n->inputs || n->input_count < 3 || !n->inputs[0] || !n->inputs[1] || !n->inputs[2]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* x = n->inputs[0]->runtime_data; double* y = n->inputs[1]->runtime_data; double* g = n->inputs[2]->runtime_data;
        if (!x || !y || !g) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t R = n->shape[0]; size_t C = n->shape[1];
        if (R == 0 || C == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        /* Despot V6 truth: forward uses input shape R/C; backward output
         * shape must match inputs elementwise, grad must be scalar. */
        {
            size_t xe = 0, ye = 0, ge = 0;
            if (!lancius_node_elements_checked(n->inputs[0], &xe) || !lancius_node_elements_checked(n->inputs[1], &ye) || xe != ye || xe != R * C) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
            if (!lancius_node_elements_checked(n->inputs[2], &ge) || ge != 1) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        /* Consistency with forward: NaN/Inf/negative targets are corrupt
         * labels, not valid soft targets. Previously the backward pass
         * differentiated them silently while the forward rejected them. */
        for (size_t k = 0; k < R * C; k++) {
            if (!isfinite(y[k]) || y[k] < 0.0) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
        }
        if (!isfinite(g[0])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
        double scale = g[0] / R;
        for(size_t r=0; r<R; r++) {
            double max_val = x[r*C];
            for(size_t c=1; c<C; c++) if(x[r*C+c] > max_val) max_val = x[r*C+c];
            double sum_exp = 0.0;
            for(size_t c=0; c<C; c++) sum_exp += exp(x[r*C+c] - max_val);
            if (!(sum_exp > 0.0) || !isfinite(sum_exp)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
            double target_sum = 0.0;
            for(size_t c=0; c<C; c++) target_sum += y[r*C+c];
            if (!isfinite(target_sum)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
            for(size_t c=0; c<C; c++) {
                double sm = exp(x[r*C+c] - max_val) / sum_exp;
                /* d[-sum_c y_c log softmax(x)_c]/dx_j =
                 * (sum_c y_c) softmax(x)_j - y_j. This also agrees with
                 * the forward objective for finite nonnegative targets whose
                 * rows are not normalized. */
                double dx = (target_sum * sm - y[r*C+c]) * scale;
                if (!isfinite(dx)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
                n->runtime_data[r*C+c] = dx;
            }
        }
        return;
    }

    
    else if (n->op == LANCIUS_OP_LAYERNORM) {
        if (!n->inputs || n->input_count < 3 || !n->inputs[0] || !n->inputs[1] || !n->inputs[2]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* in = n->inputs[0]->runtime_data;
        double* gamma = n->inputs[1]->runtime_data;
        double* beta = n->inputs[2]->runtime_data;
        if(!in || !gamma || !beta) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }

        size_t hidden = 0;
        if (!lancius_node_elements_checked(n->inputs[1], &hidden) || hidden == 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        size_t be = 0;
        if (!lancius_node_elements_checked(n->inputs[2], &be) || be != hidden) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        size_t total = 0;
        if (!lancius_node_elements_checked(n, &total) || total % hidden != 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        /* Despot V6 truth: input elems must equal output elems (was OOB). */
        {
            size_t ie = 0;
            if (!lancius_node_elements_checked(n->inputs[0], &ie) || ie != total) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        size_t num_instances = total / hidden;

        kernel_layernorm(n->runtime_data, in, gamma, beta, num_instances, hidden, LANCIUS_NORM_EPS);
    }
    else if (n->op == LANCIUS_OP_GELU) {
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* in = n->inputs[0]->runtime_data;
        if(!in) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        /* Despot truth: elementwise loops read in[k] for k<elements(output). */
        {
            size_t ie = 0;
            if (!lancius_node_elements_checked(n->inputs[0], &ie) || ie != elements) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        kernel_gelu(n->runtime_data, in, elements);
    }

    
    else if (n->op == LANCIUS_OP_ATTENTION) {
        /* Despot V6 truth: validate inputs before deref (was NULL-deref). */
        if (!n->inputs || n->input_count < 3 || !n->inputs[0] || !n->inputs[1] || !n->inputs[2]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        const lancius_node* q_node = n->inputs[0];
        const lancius_node* k_node = n->inputs[1];
        const lancius_node* v_node = n->inputs[2];

        double* q = q_node->runtime_data;
        if (!q) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }

        size_t q_seq = q_node->shape[0];
        size_t n_heads = q_node->shape[1];
        size_t head_dim = q_node->shape[2];

        /*
         * v11A2 cache-aware attention contract:
         *
         * If this attention node has a bound KV-cache and Q is a single
         * token, execute generation against the cache's active length.
         *
         * This removes the A1 demo requirement to mutate K/V IR shapes
         * on every generated token.
         */
        lancius_kv_cache* cache = NULL;
        if (n->rt && n->rt->transformer_state) {
            cache = (lancius_kv_cache*)n->rt->transformer_state;
        }
        const lancius_node* mask_node = (n->input_count >= 4 && n->inputs) ? n->inputs[3] : NULL;

        /* A cache stores every fed token, so a padding mask would either be
         * ignored (pads cached) or desync the history. Reject the combination
         * instead of silently caching masked positions. */
        if (cache && mask_node) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP); return; }

        if (cache && lancius_kv_cache_batch(cache) > 1) {
            /* Batched decode: dim 0 is the batch, one new token per sequence.
             * Each sequence attends over its own cached history. */
            size_t batch = lancius_kv_cache_batch(cache);
            double* k_new = k_node ? k_node->runtime_data : NULL;
            double* v_new = v_node ? v_node->runtime_data : NULL;
            if (!k_new || !v_new) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            if (q_seq != batch || k_node->shape[0] != batch || v_node->shape[0] != batch ||
                k_node->shape[1] != n_heads || k_node->shape[2] != head_dim ||
                v_node->shape[1] != n_heads || v_node->shape[2] != head_dim) {
                lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
                return;
            }
            if (lancius_kv_cache_n_heads(cache) != n_heads ||
                lancius_kv_cache_head_dim(cache) != head_dim) {
                lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return;
            }
            if (lancius_kv_cache_append_batched(cache, k_new, v_new, 1) != 0) return;
            const size_t* lens = lancius_kv_cache_seq_lens(cache);
            double* own_k = NULL;
            double* own_v = NULL;
            const double* k_cache = NULL;
            const double* v_cache = NULL;
            if (cache_double_views(cache, &k_cache, &v_cache, &own_k, &own_v) != 0) return;
            if (!lens || !k_cache || !v_cache) { free(own_k); free(own_v); lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            if (lancius_kv_cache_is_paged(cache)) {
                const uint32_t* table = lancius_kv_cache_block_table(cache, 0);
                if (!table) { free(own_k); free(own_v); lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
                kernel_attention_kv_cache_paged_batched(n->runtime_data, q, k_cache, v_cache, table,
                                                        lancius_kv_cache_blocks_per_seq(cache),
                                                        lens, lancius_kv_cache_block_size(cache),
                                                        batch, n_heads, head_dim);
            } else {
                kernel_attention_kv_cache_batched(n->runtime_data, q, k_cache, v_cache, lens,
                                                  lancius_kv_cache_max_seq_len(cache),
                                                  batch, n_heads, head_dim);
            }
            free(own_k);
            free(own_v);
            return;
        }

        if (cache && q_seq == 1) {
            /* Cache-owned decode step: append the current token's K/V
             * first, then attend over the cache including that token.
             * The graph computes K/V for one position; the cache is the
             * only place the full history lives. */
            double* k_new = k_node ? k_node->runtime_data : NULL;
            double* v_new = v_node ? v_node->runtime_data : NULL;
            if (!k_new || !v_new) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            if (k_node->shape[0] != 1 || v_node->shape[0] != 1 ||
                k_node->shape[1] != n_heads || k_node->shape[2] != head_dim ||
                v_node->shape[1] != n_heads || v_node->shape[2] != head_dim) {
                lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
                return;
            }
            if (lancius_kv_cache_append(cache, k_new, v_new, 1) != 0) return;
            size_t active_seq = lancius_kv_cache_seq_len(cache);
            double* own_k = NULL;
            double* own_v = NULL;
            const double* k_cache = NULL;
            const double* v_cache = NULL;
            if (cache_double_views(cache, &k_cache, &v_cache, &own_k, &own_v) != 0) return;

            if (!k_cache || !v_cache || active_seq == 0) {
                free(own_k); free(own_v);
                lancius_set_error(LANCIUS_ERROR_NULL_PTR);
                return;
            }
            // Hostile fix: cache heads/dim must match query, else OOB read in kernel
            if (lancius_kv_cache_n_heads(cache) != n_heads ||
                lancius_kv_cache_head_dim(cache) != head_dim) {
                free(own_k); free(own_v);
                lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
                return;
            }

            if (lancius_kv_cache_is_paged(cache)) {
                const uint32_t* table = lancius_kv_cache_block_table(cache, 0);
                if (!table) { free(own_k); free(own_v); lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
                kernel_attention_kv_cache_paged(n->runtime_data, q, k_cache, v_cache, table,
                                                lancius_kv_cache_block_size(cache),
                                                active_seq, n_heads, head_dim);
            } else {
                kernel_attention_kv_cache(
                    n->runtime_data,
                    q,
                    k_cache,
                    v_cache,
                    active_seq,
                    n_heads,
                    head_dim
                );
            }
            free(own_k);
            free(own_v);
            return;
        }

        double* k = k_node ? k_node->runtime_data : NULL;
        double* v = v_node ? v_node->runtime_data : NULL;
        if (!k || !v) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        // Hostile fix: validate K/V heads/dim match Q before kernel
        if (k_node->shape[1] != n_heads || k_node->shape[2] != head_dim ||
            v_node->shape[1] != n_heads || v_node->shape[2] != head_dim) {
            lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
            return;
        }

        size_t kv_seq = k_node->shape[0];

        if (q_seq == kv_seq) {
            if (mask_node) {
                double* md = mask_node->runtime_data;
                if (!md) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
                size_t me = 0;
                if (!lancius_node_elements_checked(mask_node, &me) || me != q_seq * q_seq) {
                    lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return;
                }
                kernel_attention_masked(n->runtime_data, q, k, v, md, q_seq, n_heads, head_dim);
            } else {
                kernel_attention(n->runtime_data, q, k, v, q_seq, n_heads, head_dim);
            }
            /* Prefill contract: when a cache is bound, the attention op owns
             * cache writes. The cached history is what the decode graph
             * reads on later steps. */
            if (cache) {
                if (lancius_kv_cache_n_heads(cache) != n_heads ||
                    lancius_kv_cache_head_dim(cache) != head_dim) {
                    lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
                    return;
                }
                if (lancius_kv_cache_append(cache, k, v, q_seq) != 0) return;
            }
        } else {
            lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP);
            return; /* v11S: do not abort — return error to caller */
        }
    }

    else if (n->op == LANCIUS_OP_RMSNORM) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* in = n->inputs[0]->runtime_data;
        double* gamma = n->inputs[1]->runtime_data;
        if(!in || !gamma) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }

        size_t hidden = 0;
        if (!lancius_node_elements_checked(n->inputs[1], &hidden) || hidden == 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        size_t total = 0;
        if (!lancius_node_elements_checked(n, &total) || total % hidden != 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        /* Despot V6 truth: input elems must equal output elems (was OOB). */
        {
            size_t ie = 0;
            if (!lancius_node_elements_checked(n->inputs[0], &ie) || ie != total) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        size_t num_instances = total / hidden;

        kernel_rmsnorm(n->runtime_data, in, gamma, num_instances, hidden, LANCIUS_NORM_EPS);
    }
        else if (n->op == LANCIUS_OP_SWIGLU) {
            if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
            double* gate = n->inputs[0]->runtime_data;
            double* up = n->inputs[1]->runtime_data;
            if(!gate || !up) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            {
                size_t ge = 0, ue = 0;
                if (!lancius_node_elements_checked(n->inputs[0], &ge) || !lancius_node_elements_checked(n->inputs[1], &ue) || ge != elements || ue != elements) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
            }
            kernel_swiglu(n->runtime_data, gate, up, elements);
        }
        else if (n->op == LANCIUS_OP_GQA) {
            /* Despot V6 truth: validate inputs before deref (was NULL-deref). */
            if (!n->inputs || n->input_count < 3 || !n->inputs[0] || !n->inputs[1] || !n->inputs[2]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
            double* q = n->inputs[0]->runtime_data;
            double* k = n->inputs[1]->runtime_data;
            double* v = n->inputs[2]->runtime_data;
            if(!q || !k || !v) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            // Hostile fix: validate Q/K/V shapes match declared heads/dim before kernel (prevents OOB)
            {
                const lancius_node* qn = n->inputs[0];
                const lancius_node* kn = n->inputs[1];
                const lancius_node* vn = n->inputs[2];
                size_t seq = n->shape[0], hq = n->kernel_h, hk = n->kernel_w, dim = n->shape[2];
                if (qn->ndim != 3 || kn->ndim != 3 || vn->ndim != 3) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
                if (qn->shape[0] != seq || qn->shape[1] != hq || qn->shape[2] != dim) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
                if (kn->shape[0] != seq || kn->shape[1] != hk || kn->shape[2] != dim) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
                if (vn->shape[0] != seq || vn->shape[1] != hk || vn->shape[2] != dim) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
                if (hq % (hk ? hk : 1) != 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
            }
            /* Same cache contract as ATTENTION: the cache stores KV heads.
             * Decode (q_seq == 1) appends first, then attends over history. */
            lancius_kv_cache* cache = NULL;
            if (n->rt && n->rt->transformer_state) cache = (lancius_kv_cache*)n->rt->transformer_state;
            size_t seq = n->shape[0], hq = n->kernel_h, hk = n->kernel_w, dim = n->shape[2];
            if (cache && lancius_kv_cache_batch(cache) > 1) {
                size_t batch = lancius_kv_cache_batch(cache);
                if (seq != batch) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
                if (lancius_kv_cache_n_heads(cache) != hk || lancius_kv_cache_head_dim(cache) != dim) {
                    lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return;
                }
                if (lancius_kv_cache_append_batched(cache, k, v, 1) != 0) return;
                const size_t* lens = lancius_kv_cache_seq_lens(cache);
                double* own_k = NULL;
                double* own_v = NULL;
                const double* kc = NULL;
                const double* vc = NULL;
                if (cache_double_views(cache, &kc, &vc, &own_k, &own_v) != 0) return;
                if (!lens || !kc || !vc) { free(own_k); free(own_v); lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
                if (lancius_kv_cache_is_paged(cache)) {
                    const uint32_t* table = lancius_kv_cache_block_table(cache, 0);
                    if (!table) { free(own_k); free(own_v); lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
                    kernel_gqa_kv_cache_paged_batched(n->runtime_data, q, kc, vc, table,
                                                      lancius_kv_cache_blocks_per_seq(cache),
                                                      lens, lancius_kv_cache_block_size(cache),
                                                      batch, hq, hk, dim);
                } else {
                    kernel_gqa_kv_cache_batched(n->runtime_data, q, kc, vc, lens,
                                                lancius_kv_cache_max_seq_len(cache),
                                                batch, hq, hk, dim);
                }
                free(own_k);
                free(own_v);
                return;
            }
            if (cache && seq == 1) {
                if (lancius_kv_cache_n_heads(cache) != hk || lancius_kv_cache_head_dim(cache) != dim) {
                    lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return;
                }
                if (lancius_kv_cache_append(cache, k, v, 1) != 0) return;
                size_t active = lancius_kv_cache_seq_len(cache);
                double* own_k = NULL;
                double* own_v = NULL;
                const double* kc = NULL;
                const double* vc = NULL;
                if (cache_double_views(cache, &kc, &vc, &own_k, &own_v) != 0) return;
                if (!kc || !vc || active == 0) { free(own_k); free(own_v); lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
                if (lancius_kv_cache_is_paged(cache)) {
                    const uint32_t* table = lancius_kv_cache_block_table(cache, 0);
                    if (!table) { free(own_k); free(own_v); lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
                    kernel_gqa_kv_cache_paged(n->runtime_data, q, kc, vc, table,
                                              lancius_kv_cache_block_size(cache),
                                              active, hq, hk, dim);
                } else {
                    kernel_gqa_kv_cache(n->runtime_data, q, kc, vc, active, hq, hk, dim);
                }
                free(own_k);
                free(own_v);
                return;
            }
            kernel_gqa(n->runtime_data, q, k, v, n->shape[0], n->kernel_h, n->kernel_w, n->shape[2]);
            if (cache) {
                if (lancius_kv_cache_n_heads(cache) != hk || lancius_kv_cache_head_dim(cache) != dim) {
                    lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return;
                }
                if (lancius_kv_cache_append(cache, k, v, seq) != 0) return;
            }
        }
    else if (n->op == LANCIUS_OP_ROPE) {
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* qk = n->inputs[0]->runtime_data;
        if(!qk) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t seq_len = n->shape[0];
        size_t n_heads = n->shape[1];
        size_t head_dim_x2 = n->shape[2];
        if (seq_len == 0 || n_heads == 0 || head_dim_x2 == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        if (head_dim_x2 % 2 != 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        size_t head_dim = head_dim_x2 / 2;
        if (head_dim % 2 != 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        size_t elems = 0;
        if (!lancius_node_elements_checked(n, &elems)) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }
        if (elems > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        /* Despot truth: qk must hold >= elems; offsets must not wrap; no (int) truncation. */
        {
            size_t ie = 0;
            if (!lancius_node_elements_checked(n->inputs[0], &ie) || ie != elems) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        if (n_heads > SIZE_MAX / head_dim_x2) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (seq_len > 0 && (n_heads * head_dim_x2) > SIZE_MAX / seq_len) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (seq_len > (size_t)INT32_MAX) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }
        memcpy(n->runtime_data, qk, elems * sizeof(double)); // Preserve SSA

        /* Position contract: if a KV-cache is bound to this node, its active
         * length is the absolute position of the first token in this call.
         * Prefill sees 0 and lays down positions 0..S-1; decode sees P+t. */
        lancius_kv_cache* pos_cache = (n->rt && n->rt->transformer_state)
            ? (lancius_kv_cache*)n->rt->transformer_state : NULL;
        if (pos_cache && lancius_kv_cache_batch(pos_cache) > 1) {
            /* Batched decode: one token per sequence, each at its own position. */
            size_t batch = lancius_kv_cache_batch(pos_cache);
            if (seq_len != batch) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
            for (size_t b = 0; b < batch; b++) {
                size_t next_pos = lancius_kv_cache_next_position_at(pos_cache, b);
                if (next_pos > (size_t)INT32_MAX) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }
                for (size_t h = 0; h < n_heads; h++) {
                    double* head_base = n->runtime_data + b * (n_heads * head_dim_x2) + h * head_dim_x2;
                    kernel_rope(head_base, head_base + head_dim, 1, 1, 1, head_dim, (int)next_pos);
                }
            }
            return;
        }
        int pos_offset = 0;
        if (pos_cache) {
            size_t next_pos = lancius_kv_cache_next_position(pos_cache);
            if (next_pos > (size_t)INT32_MAX) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }
            pos_offset = (int)next_pos;
        }

        for (size_t s = 0; s < seq_len; s++) {
            for (size_t h = 0; h < n_heads; h++) {
                double* head_base = n->runtime_data + s * (n_heads * head_dim_x2) + h * head_dim_x2;
                double* q = head_base;
                double* k = head_base + head_dim;
                kernel_rope(q, k, 1, 1, 1, head_dim, pos_offset + (int)s);
            }
        }
    }

    else if (n->op == LANCIUS_OP_PERMUTE) {
        execute_permute(n);
        return;
    }
    else if (n->op == LANCIUS_OP_MATMUL_BATCHED) {
        execute_matmul_batched(n);
        return;
    }

    /* v11A1 repair: transformer ops are not vision ops */
    if (n->op == LANCIUS_OP_LAYERNORM ||
        n->op == LANCIUS_OP_GELU ||
        n->op == LANCIUS_OP_ATTENTION ||
        n->op == LANCIUS_OP_RMSNORM ||
        n->op == LANCIUS_OP_SWIGLU ||
        n->op == LANCIUS_OP_GQA ||
        n->op == LANCIUS_OP_ROPE) {
        return;
    }

    /* v12R2 generic trainable primitives. New ids sort after CONV2D, so like
     * CROSS_ENTROPY they must be handled before the vision-op router below.
     * Framework only: bounded activation + regression loss, no truth semantics. */
    if (n->op == LANCIUS_OP_TANH) {
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data;
        if (!a || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        {
            size_t ie = 0;
            if (!lancius_node_elements_checked(n->inputs[0], &ie) || ie != elements) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        for (size_t k = 0; k < elements; k++) n->runtime_data[k] = tanh(a[k]);
        return;
    } else if (n->op == LANCIUS_OP_TANH_BWD) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* g = n->inputs[0]->runtime_data; double* y = n->inputs[1]->runtime_data;
        if (!g || !y || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        {
            size_t ge = 0, ye = 0;
            if (!lancius_node_elements_checked(n->inputs[0], &ge) || !lancius_node_elements_checked(n->inputs[1], &ye) || ge != elements || ye != elements) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        for (size_t k = 0; k < elements; k++) { double d = 1.0 - y[k] * y[k]; n->runtime_data[k] = g[k] * d; }
        return;
    } else if (n->op == LANCIUS_OP_MSE) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* p = n->inputs[0]->runtime_data; double* t = n->inputs[1]->runtime_data;
        if (!p || !t || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t pe = 0, te = 0;
        if (!lancius_node_elements_checked(n->inputs[0], &pe) || !lancius_node_elements_checked(n->inputs[1], &te) || pe != te || pe == 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        /* Scaled sum of squares avoids overflowing d*d when the mean squared
         * error itself is still representable. */
        double scale = 0.0, ssq = 1.0;
        for (size_t k = 0; k < pe; k++) {
            double d = p[k] - t[k];
            if (!isfinite(d)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
            double ad = fabs(d);
            if (ad == 0.0) continue;
            if (scale < ad) {
                double q = scale / ad;
                ssq = 1.0 + ssq * q * q;
                scale = ad;
            } else {
                double q = ad / scale;
                ssq += q * q;
            }
        }
        double rms = scale == 0.0 ? 0.0 : scale * sqrt(ssq / (double)pe);
        n->runtime_data[0] = rms * rms;
        if (!isfinite(n->runtime_data[0])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
        return;
    } else if (n->op == LANCIUS_OP_MSE_BWD) {
        if (!n->inputs || n->input_count < 3 || !n->inputs[0] || !n->inputs[1] || !n->inputs[2]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* p = n->inputs[0]->runtime_data; double* t = n->inputs[1]->runtime_data; double* g = n->inputs[2]->runtime_data;
        if (!p || !t || !g || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t pe = 0, te = 0, ge = 0;
        if (!lancius_node_elements_checked(n->inputs[0], &pe) || !lancius_node_elements_checked(n->inputs[1], &te) || pe != te || pe == 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        if (!lancius_node_elements_checked(n->inputs[2], &ge) || ge != 1) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        if (!isfinite(g[0])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
        double scale = 2.0 * (g[0] / (double)pe);
        if (!isfinite(scale)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
        for (size_t k = 0; k < pe; k++) {
            double d = p[k] - t[k];
            double dp = scale * d;
            if (!isfinite(d) || !isfinite(dp)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
            n->runtime_data[k] = dp;
        }
        return;
    } else if (n->op == LANCIUS_OP_EMBEDDING) {
        /* Forward: out[p,d] = W[id(p),d]; ids are double-encoded integers
         * and must be in [0,V) -- corrupt ids fail loud, never clamp. */
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* idx = n->inputs[0]->runtime_data; double* W = n->inputs[1]->runtime_data;
        if (!idx || !W || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        if (n->inputs[0]->ndim != 2 || n->inputs[1]->ndim != 2 || n->ndim != 3) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        size_t B = n->inputs[0]->shape[0], S = n->inputs[0]->shape[1];
        size_t V = n->inputs[1]->shape[0], D = n->inputs[1]->shape[1];
        if (B == 0 || S == 0 || V == 0 || D == 0 ||
            n->shape[0] != B || n->shape[1] != S || n->shape[2] != D) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        size_t pe = 0, we = 0, oe = 0;
        if (!lancius_node_elements_checked(n->inputs[0], &pe) ||
            !lancius_node_elements_checked(n->inputs[1], &we) ||
            !lancius_node_elements_checked(n, &oe) ||
            pe != B*S || we != V*D || oe != B*S*D) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        for (size_t p = 0; p < pe; p++) {
            double dv = idx[p];
            if (!isfinite(dv)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
            long id = lround(dv);
            if ((double)id != dv || id < 0 || (size_t)id >= V) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
            memcpy(n->runtime_data + p*D, W + (size_t)id*D, D*sizeof(double));
        }
        return;
    } else if (n->op == LANCIUS_OP_EMBEDDING_BWD) {
        /* Backward: zero [V,D], scatter-add each position's grad row. */
        if (!n->inputs || n->input_count < 3 || !n->inputs[0] || !n->inputs[1] || !n->inputs[2]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* gr = n->inputs[0]->runtime_data; double* idx = n->inputs[1]->runtime_data;
        if (!gr || !idx || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        if (n->inputs[0]->ndim != 3 || n->inputs[1]->ndim != 2 || n->inputs[2]->ndim != 2 || n->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        size_t B = n->inputs[1]->shape[0], S = n->inputs[1]->shape[1];
        size_t V = n->inputs[2]->shape[0], D = n->inputs[2]->shape[1];
        if (B == 0 || S == 0 || V == 0 || D == 0 ||
            n->inputs[0]->shape[0] != B || n->inputs[0]->shape[1] != S ||
            n->inputs[0]->shape[2] != D ||
            n->shape[0] != V || n->shape[1] != D) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        size_t ge = 0, ie = 0, oe = 0;
        if (!lancius_node_elements_checked(n->inputs[0], &ge) ||
            !lancius_node_elements_checked(n->inputs[1], &ie) ||
            !lancius_node_elements_checked(n, &oe) ||
            ge != B*S*D || ie != B*S || oe != V*D) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        memset(n->runtime_data, 0, oe*sizeof(double));
        for (size_t p = 0; p < ie; p++) {
            double dv = idx[p];
            if (!isfinite(dv)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
            long id = lround(dv);
            if ((double)id != dv || id < 0 || (size_t)id >= V) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
            double* dst = n->runtime_data + (size_t)id*D;
            const double* src = gr + p*D;
            for (size_t d = 0; d < D; d++) {
                dst[d] += src[d];
                if (!isfinite(dst[d])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
            }
        }
        return;
    }
    else if (n->op == LANCIUS_OP_DIV) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data; double* b = n->inputs[1]->runtime_data;
        if (!a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        {
            bool same = (n->inputs[0]->ndim == n->inputs[1]->ndim) && (n->inputs[0]->ndim == n->ndim);
            if (same) {
                for (uint8_t i = 0; i < n->ndim; i++)
                    if (n->inputs[0]->shape[i] != n->inputs[1]->shape[i]) { same = false; break; }
            } else same = false;
            if (same) {
                for(size_t k=0; k<elements; k++) {
                    if (b[k] == 0.0) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
                    n->runtime_data[k] = a[k] / b[k];
                }
            }
            else execute_broadcast_binary(n, 3);
        }
        return;
    }
    else if (n->op == LANCIUS_OP_LINEAR_TANH || n->op == LANCIUS_OP_LINEAR_GELU) {
        if (!n->inputs || n->input_count < 3 || !n->inputs[0] || !n->inputs[1] || !n->inputs[2]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        if (n->dtype != LANCIUS_DTYPE_FP64) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP); return; }
        double* av = n->inputs[0]->runtime_data; double* wv = n->inputs[1]->runtime_data; double* bv = n->inputs[2]->runtime_data;
        if (!av || !wv || !bv || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        if (n->ndim != 2 || n->inputs[0]->ndim != 2 || n->inputs[1]->ndim != 2 || n->inputs[2]->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        size_t M = n->inputs[0]->shape[0], K = n->inputs[0]->shape[1];
        size_t N = n->inputs[1]->shape[1];
        if (n->inputs[1]->shape[0] != K || n->inputs[2]->shape[0] != 1 || n->inputs[2]->shape[1] != N ||
            n->shape[0] != M || n->shape[1] != N) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        if (n->op == LANCIUS_OP_LINEAR_TANH) kernel_linear_tanh(n->runtime_data, av, wv, bv, M, K, N);
        else kernel_linear_gelu(n->runtime_data, av, wv, bv, M, K, N);
        return;
    } else if (n->op == LANCIUS_OP_EXP || n->op == LANCIUS_OP_LOG || n->op == LANCIUS_OP_SIGMOID) {
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data;
        if (!a || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t ie = 0;
        if (!lancius_node_elements_checked(n->inputs[0], &ie) || ie != elements) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        if (n->op == LANCIUS_OP_EXP) kernel_exp(n->runtime_data, a, elements);
        else if (n->op == LANCIUS_OP_LOG) kernel_log(n->runtime_data, a, elements);
        else kernel_sigmoid(n->runtime_data, a, elements);
        return;
    } else if (n->op == LANCIUS_OP_EXP_BWD || n->op == LANCIUS_OP_LOG_BWD || n->op == LANCIUS_OP_SIGMOID_BWD) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* gd = n->inputs[0]->runtime_data; double* xo = n->inputs[1]->runtime_data;
        if (!gd || !xo || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t ge = 0, xe = 0;
        if (!lancius_node_elements_checked(n->inputs[0], &ge) || !lancius_node_elements_checked(n->inputs[1], &xe) || ge != elements || xe != elements) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        if (n->op == LANCIUS_OP_EXP_BWD) kernel_exp_bwd(n->runtime_data, gd, xo, elements);
        else if (n->op == LANCIUS_OP_LOG_BWD) kernel_log_bwd(n->runtime_data, gd, xo, elements);
        else kernel_sigmoid_bwd(n->runtime_data, gd, xo, elements);
        return;
    } else if (n->op == LANCIUS_OP_CONCAT) {
        if (!n->inputs || n->input_count == 0 || n->ndim == 0 || n->ndim > 4) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        uint32_t axis = n->axes[0];
        if (axis >= n->ndim) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        if (!n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t ostr[4] = {1,1,1,1};
        for (int d = (int)n->ndim-2; d >= 0; d--) ostr[d] = ostr[d+1] * n->shape[d+1];
        size_t axis_off = 0;
        for (uint32_t ii = 0; ii < n->input_count; ii++) {
            const lancius_node* in = n->inputs[ii];
            if (!in || !in->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            if (in->ndim != n->ndim) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
            for (uint8_t d = 0; d < n->ndim; d++)
                if (d != axis && in->shape[d] != n->shape[d]) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
            size_t istr[4] = {1,1,1,1};
            for (int d = (int)n->ndim-2; d >= 0; d--) istr[d] = istr[d+1] * in->shape[d+1];
            size_t ie2 = 0;
            if (!lancius_node_elements_checked(in, &ie2)) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }
            for (size_t lin = 0; lin < ie2; lin++) {
                size_t rem = lin, oi = 0;
                for (int d = (int)n->ndim-1; d >= 0; d--) {
                    size_t dim = in->shape[d] ? in->shape[d] : 1;
                    size_t c = rem % dim; rem /= dim;
                    if ((uint32_t)d == axis) c += axis_off;
                    oi += c * ostr[d];
                }
                n->runtime_data[oi] = in->runtime_data[lin];
            }
            (void)istr;
            axis_off += in->shape[axis];
        }
        if (axis_off != n->shape[axis]) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        return;
    } else if (n->op == LANCIUS_OP_SLICE) {
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data;
        if (!a || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t ish[4] = {1,1,1,1}, osh[4] = {1,1,1,1};
        for (uint8_t d = 0; d < n->ndim && d < 4; d++) { ish[d] = n->inputs[0]->shape[d]; osh[d] = n->shape[d]; }
        if (n->inputs[0]->ndim != n->ndim || n->axes[0] >= n->ndim) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        kernel_slice(n->runtime_data, a, ish, osh, n->ndim, n->axes[0], n->axes[1]);
        return;
    } else if (n->op == LANCIUS_OP_SLICE_BWD) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* gd = n->inputs[0]->runtime_data;
        if (!gd || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t fsh[4] = {1,1,1,1}, ssh[4] = {1,1,1,1};
        for (uint8_t d = 0; d < n->ndim && d < 4; d++) { fsh[d] = n->shape[d]; ssh[d] = n->inputs[0]->shape[d]; }
        if (n->inputs[1]->ndim != n->ndim || n->axes[0] >= n->ndim) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        kernel_slice_bwd(n->runtime_data, gd, fsh, ssh, n->ndim, n->axes[0], n->axes[1]);
        return;
    } else if (n->op == LANCIUS_OP_DROPOUT) {
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data;
        if (!a || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t ie = 0;
        if (!lancius_node_elements_checked(n->inputs[0], &ie) || ie != elements) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        uint64_t seed = ((uint64_t)n->kernel_w << 32) | (uint64_t)n->kernel_h;
        kernel_dropout(n->runtime_data, a, elements, n->attr_val, seed);
        return;
    } else if (n->op == LANCIUS_OP_DROPOUT_BWD) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* gd = n->inputs[0]->runtime_data;
        if (!gd || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t ge = 0, ie = 0;
        if (!lancius_node_elements_checked(n->inputs[0], &ge) || !lancius_node_elements_checked(n->inputs[1], &ie) || ge != elements || ie != elements) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        uint64_t seed = ((uint64_t)n->kernel_w << 32) | (uint64_t)n->kernel_h;
        kernel_dropout_bwd(n->runtime_data, gd, elements, n->attr_val, seed);
        return;
    } else if (n->op == LANCIUS_OP_SWIGLU_BWD_GATE || n->op == LANCIUS_OP_SWIGLU_BWD_UP) {
        if (!n->inputs || n->input_count < 3 || !n->inputs[0] || !n->inputs[1] || !n->inputs[2]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* gd = n->inputs[0]->runtime_data; double* gt = n->inputs[1]->runtime_data; double* up = n->inputs[2]->runtime_data;
        if (!gd || !gt || !up || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t ge = 0, te = 0, ue = 0;
        if (!lancius_node_elements_checked(n->inputs[0], &ge) || !lancius_node_elements_checked(n->inputs[1], &te) ||
            !lancius_node_elements_checked(n->inputs[2], &ue) || ge != elements || te != elements || ue != elements) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        if (n->op == LANCIUS_OP_SWIGLU_BWD_GATE) kernel_swiglu_bwd_gate(n->runtime_data, gd, gt, up, elements);
        else kernel_swiglu_bwd_up(n->runtime_data, gd, gt, up, elements);
        return;
    } else if (n->op == LANCIUS_OP_ROPE_BWD) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* gd = n->inputs[0]->runtime_data; double* xo = n->inputs[1]->runtime_data;
        if (!gd || !xo || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        if (n->ndim != 3 || n->shape[2] % 2 != 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        kernel_rope_bwd(n->runtime_data, gd, xo, 1, n->shape[0], n->shape[1], n->shape[2] / 2, 0);
        return;
    } else if (n->op == LANCIUS_OP_ATTENTION_BWD_Q || n->op == LANCIUS_OP_ATTENTION_BWD_K ||
               n->op == LANCIUS_OP_ATTENTION_BWD_V || n->op == LANCIUS_OP_GQA_BWD_Q ||
               n->op == LANCIUS_OP_GQA_BWD_K || n->op == LANCIUS_OP_GQA_BWD_V) {
        if (!n->inputs || n->input_count < 4 || !n->inputs[0] || !n->inputs[1] || !n->inputs[2] || !n->inputs[3]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* gd = n->inputs[0]->runtime_data; double* qq = n->inputs[1]->runtime_data;
        double* kk = n->inputs[2]->runtime_data; double* vv = n->inputs[3]->runtime_data;
        if (!gd || !qq || !kk || !vv || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        const lancius_node* Q = n->inputs[1]; const lancius_node* K = n->inputs[2]; const lancius_node* V = n->inputs[3];
        if (n->ndim != 3 || Q->ndim != 3 || K->ndim != 3 || V->ndim != 3) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        size_t seq = Q->shape[0], hq = Q->shape[1], dim = Q->shape[2];
        size_t hkv = (n->op >= LANCIUS_OP_GQA_BWD_Q) ? (size_t)n->kernel_w : hq;
        if (n->op < LANCIUS_OP_GQA_BWD_Q) hkv = K->shape[1];
        if (K->shape[0] != seq || V->shape[0] != seq || K->shape[1] != hkv || V->shape[1] != hkv ||
            K->shape[2] != dim || V->shape[2] != dim || hq % hkv != 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        const lancius_node* mask_n = (n->input_count >= 5 && n->inputs) ? n->inputs[4] : NULL;
        double* mask_d = mask_n ? mask_n->runtime_data : NULL;
        if (mask_n) {
            size_t me = 0;
            if (!mask_d || !lancius_node_elements_checked(mask_n, &me) || me != seq * seq) {
                lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return;
            }
        }
        if (n->op == LANCIUS_OP_ATTENTION_BWD_Q) {
            if (mask_d) kernel_attention_bwd_q_masked(n->runtime_data, gd, qq, kk, vv, mask_d, seq, hq, dim);
            else kernel_attention_bwd_q(n->runtime_data, gd, qq, kk, vv, seq, hq, dim);
        }
        else if (n->op == LANCIUS_OP_ATTENTION_BWD_K) {
            if (mask_d) kernel_attention_bwd_k_masked(n->runtime_data, gd, qq, kk, vv, mask_d, seq, hq, dim);
            else kernel_attention_bwd_k(n->runtime_data, gd, qq, kk, vv, seq, hq, dim);
        }
        else if (n->op == LANCIUS_OP_ATTENTION_BWD_V) {
            if (mask_d) kernel_attention_bwd_v_masked(n->runtime_data, gd, qq, kk, vv, mask_d, seq, hq, dim);
            else kernel_attention_bwd_v(n->runtime_data, gd, qq, kk, vv, seq, hq, dim);
        }
        else if (n->op == LANCIUS_OP_GQA_BWD_Q) kernel_gqa_bwd_q(n->runtime_data, gd, qq, kk, vv, seq, hq, hkv, dim);
        else if (n->op == LANCIUS_OP_GQA_BWD_K) kernel_gqa_bwd_k(n->runtime_data, gd, qq, kk, vv, seq, hq, hkv, dim);
        else kernel_gqa_bwd_v(n->runtime_data, gd, qq, kk, vv, seq, hq, hkv, dim);
        return;
    }
    /* R3-1: N-dim reduction sorts after CONV2D, so like TANH/MSE it must
     * be handled before the vision-op router below (router rejects it). */
    else if (n->op == LANCIUS_OP_SUM_AXIS_ND) {
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data; if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        const lancius_node* in = n->inputs[0];
        if (in->ndim < 1 || in->ndim > 4 || n->ndim != in->ndim) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        uint32_t axis = n->axes[0];
        if (axis >= in->ndim) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        for (uint8_t i = 0; i < in->ndim; i++) {
            size_t want = (i == axis) ? 1 : in->shape[i];
            if (n->shape[i] != want) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        size_t in_elems = 0, out_elems = 0;
        if (!lancius_node_elements_checked(in, &in_elems) || in_elems == 0) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }
        if (!lancius_node_elements_checked(n, &out_elems) || out_elems == 0) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }
        /* Row-major strides with overflow guards. */
        size_t in_str[4] = {0,0,0,0}, out_str[4] = {0,0,0,0};
        in_str[in->ndim - 1] = 1;
        for (int i = (int)in->ndim - 2; i >= 0; i--) {
            size_t d = in->shape[i + 1];
            if (d != 0 && in_str[i + 1] > SIZE_MAX / d) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
            in_str[i] = in_str[i + 1] * d;
        }
        out_str[n->ndim - 1] = 1;
        for (int i = (int)n->ndim - 2; i >= 0; i--) {
            size_t d = n->shape[i + 1];
            if (d != 0 && out_str[i + 1] > SIZE_MAX / d) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
            out_str[i] = out_str[i + 1] * d;
        }
        size_t ax_extent = in->shape[axis];
        if (ax_extent == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        if (out_elems > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        /* Explicit invariant check: the projection loop below divides by every
         * output stride. A zero dim is rejected above via out_elems==0, but
         * keep this local proof so a future shape-validation change can never
         * turn the loop into a divide-by-zero. */
        for (uint8_t i = 0; i < n->ndim; i++) {
            if (out_str[i] == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        }
        memset(n->runtime_data, 0, out_elems * sizeof(double));
        /* Strides are overflow-safe here: every partial product divides the
         * validated in_elems/out_elems totals (<=100M), and every dim >= 1
         * (zero-element tensors rejected above). */
        #pragma omp parallel for schedule(static)
        for (size_t o = 0; o < out_elems; o++) {
            size_t rem = o;
            size_t base = 0;
            for (uint8_t i = 0; i < n->ndim; i++) {
                size_t coord = rem / out_str[i];
                rem %= out_str[i];
                base += coord * in_str[i];
            }
            double s = 0.0;
            for (size_t k = 0; k < ax_extent; k++) s += a[base + k * in_str[axis]];
            n->runtime_data[o] = s;
        }
        /* Despot V7 truth: this branch MUST return. SUM_AXIS_ND is opcode 42,
         * so without the return it falls through to the `n->op >= LANCIUS_OP_CONV2D`
         * vision router below, which rejects it with UNSUPPORTED_OP. The values
         * were already correct, so the op used to compute the right answer and
         * then poison the sticky thread-local error with a false failure --
         * which propagated into every later error check in the same thread,
         * including autodiff's "any sticky error aborts the graph" rule. */
        return;
    }
    else if (n->op == LANCIUS_OP_TRANSPOSE_BATCHED) {
        /* R3-2: 3D batched transpose [B,M,K] -> [B,K,M]. */
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* xa = n->inputs[0]->runtime_data; if (!xa || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        const lancius_node* xa_in = n->inputs[0];
        if (xa_in->ndim != 3 || n->ndim != 3) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        size_t tB = xa_in->shape[0], tM = xa_in->shape[1], tK = xa_in->shape[2];
        if (n->shape[0] != tB || n->shape[1] != tK || n->shape[2] != tM) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        for (size_t b = 0; b < tB; b++)
            for (size_t k = 0; k < tK; k++)
                for (size_t m = 0; m < tM; m++)
                    n->runtime_data[(b * tK + k) * tM + m] = xa[(b * tM + m) * tK + k];
        return;
    }
    else if (n->op == LANCIUS_OP_LAYERNORM_BWD || n->op == LANCIUS_OP_LAYERNORM_BWD_GAMMA ||
             n->op == LANCIUS_OP_LAYERNORM_BWD_BETA || n->op == LANCIUS_OP_RMSNORM_BWD ||
             n->op == LANCIUS_OP_RMSNORM_BWD_GAMMA || n->op == LANCIUS_OP_GELU_BWD) {
        /* R3-2 norm/activation backwards. Instance split mirrors forward:
         * hidden = gamma elems, instances = total / hidden. */
        bool nln_dx = (n->op == LANCIUS_OP_LAYERNORM_BWD);
        bool nln_g = (n->op == LANCIUS_OP_LAYERNORM_BWD_GAMMA);
        bool nln_b = (n->op == LANCIUS_OP_LAYERNORM_BWD_BETA);
        bool nrms_dx = (n->op == LANCIUS_OP_RMSNORM_BWD);
        bool nrms_g = (n->op == LANCIUS_OP_RMSNORM_BWD_GAMMA);
        uint32_t bwd_need = (nln_dx) ? 4 : ((nln_g || nrms_dx || nrms_g) ? 3 : 2);
        if (!n->inputs || n->input_count < bwd_need) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        for (uint32_t bi = 0; bi < bwd_need; bi++) {
            if (!n->inputs[bi]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        }
        double* gd = n->inputs[0]->runtime_data;
        if (!gd || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        if (n->op == LANCIUS_OP_GELU_BWD) {
            double* xb = n->inputs[1]->runtime_data;
            if (!xb) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
            size_t bwd_ge = 0, bwd_xe = 0;
            if (!lancius_node_elements_checked(n->inputs[0], &bwd_ge) ||
                !lancius_node_elements_checked(n->inputs[1], &bwd_xe) || bwd_ge != bwd_xe || bwd_ge == 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
            kernel_gelu_bwd(n->runtime_data, gd, xb, bwd_ge);
            return;
        }
        if (nln_b) {
            size_t bwd_hidden = 0, bwd_total = 0;
            if (!lancius_node_elements_checked(n->inputs[1], &bwd_hidden) || bwd_hidden == 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
            if (!lancius_node_elements_checked(n->inputs[0], &bwd_total) || bwd_total == 0 || bwd_total % bwd_hidden != 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
            size_t bwd_oe = 0;
            if (!lancius_node_elements_checked(n, &bwd_oe) || bwd_oe != bwd_hidden) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
            kernel_layernorm_bwd_beta(n->runtime_data, gd, bwd_total / bwd_hidden, bwd_hidden);
            return;
        }
        double* xb = n->inputs[1]->runtime_data;
        double* gam = n->inputs[2]->runtime_data;
        if (!xb || !gam) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t bwd_hidden = 0, bwd_total = 0;
        if (!lancius_node_elements_checked(n->inputs[2], &bwd_hidden) || bwd_hidden == 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        if (!lancius_node_elements_checked(n->inputs[0], &bwd_total) || bwd_total == 0 || bwd_total % bwd_hidden != 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        {
            size_t bwd_xe = 0;
            if (!lancius_node_elements_checked(n->inputs[1], &bwd_xe) || bwd_xe != bwd_total) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        size_t bwd_ninst = bwd_total / bwd_hidden;
        if (nln_dx || nrms_dx) {
            /* dx carries the input shape (total elems). */
            size_t bwd_oe = 0;
            if (!lancius_node_elements_checked(n, &bwd_oe) || bwd_oe != bwd_total) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
            if (nln_dx) { kernel_layernorm_bwd(n->runtime_data, gd, xb, gam, bwd_ninst, bwd_hidden, LANCIUS_NORM_EPS); return; }
            kernel_rmsnorm_bwd(n->runtime_data, gd, xb, gam, bwd_ninst, bwd_hidden, LANCIUS_NORM_EPS);
            return;
        }
        /* Gamma outputs carry hidden elems in gamma's own shape. */
        {
            size_t bwd_oe = 0;
            if (!lancius_node_elements_checked(n, &bwd_oe) || bwd_oe != bwd_hidden) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        if (nln_g) { kernel_layernorm_bwd_gamma(n->runtime_data, gd, xb, gam, bwd_ninst, bwd_hidden, LANCIUS_NORM_EPS); return; }
        if (nrms_g) { kernel_rmsnorm_bwd_gamma(n->runtime_data, gd, xb, gam, bwd_ninst, bwd_hidden, LANCIUS_NORM_EPS); return; }
        lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return;
    }

    /* Generation/creation line. New ids sort after CONV2D, so like the
     * framework primitives above they must execute before the vision router. */
    if (n->op == LANCIUS_OP_CE_TOKENS) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) {
            lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return;
        }
        const lancius_node* logits_n = n->inputs[0];
        const lancius_node* ids_n = n->inputs[1];
        if (logits_n->ndim != 2 || ids_n->ndim < 1 || ids_n->ndim > 2) {
            lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return;
        }
        double* logits = logits_n->runtime_data;
        double* ids = ids_n->runtime_data;
        if (!logits || !ids) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t R = logits_n->shape[0], C = logits_n->shape[1];
        size_t id_elems = 0, logit_elems = 0;
        if (!lancius_node_elements_checked(ids_n, &id_elems) || id_elems != R ||
            !lancius_node_elements_checked(logits_n, &logit_elems) || logit_elems != R * C) {
            lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return;
        }
        if (!n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        if (kernel_ce_tokens_fwd(n->runtime_data, logits, ids, R, C, n->attr_val, NULL) != 0) return;
        return;
    }
    if (n->op == LANCIUS_OP_CE_TOKENS_BWD) {
        if (!n->inputs || n->input_count < 3 || !n->inputs[0] || !n->inputs[1] || !n->inputs[2]) {
            lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return;
        }
        const lancius_node* logits_n = n->inputs[0];
        const lancius_node* ids_n = n->inputs[1];
        const lancius_node* grad_n = n->inputs[2];
        if (logits_n->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        double* logits = logits_n->runtime_data;
        double* ids = ids_n->runtime_data;
        double* grad = grad_n->runtime_data;
        if (!logits || !ids || !grad || !n->runtime_data) {
            lancius_set_error(LANCIUS_ERROR_NULL_PTR); return;
        }
        size_t R = logits_n->shape[0], C = logits_n->shape[1];
        size_t ge = 0, id_elems = 0;
        if (!lancius_node_elements_checked(grad_n, &ge) || ge != 1 ||
            !lancius_node_elements_checked(ids_n, &id_elems) || id_elems != R ||
            !lancius_node_elements_checked(n, &ge) || ge != R * C) {
            lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return;
        }
        if (kernel_ce_tokens_bwd(n->runtime_data, logits, ids, R, C,
                                 grad[0], n->attr_val) != 0) return;
        return;
    }
    if (n->op == LANCIUS_OP_CE_TOKENS_ROWS) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) {
            lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return;
        }
        const lancius_node* logits_n = n->inputs[0];
        const lancius_node* ids_n = n->inputs[1];
        if (logits_n->ndim != 2 || ids_n->ndim < 1 || ids_n->ndim > 2) {
            lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return;
        }
        double* logits = logits_n->runtime_data;
        double* ids = ids_n->runtime_data;
        if (!logits || !ids) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t R = logits_n->shape[0], C = logits_n->shape[1];
        size_t id_elems = 0, logit_elems = 0;
        if (!lancius_node_elements_checked(ids_n, &id_elems) || id_elems != R ||
            !lancius_node_elements_checked(logits_n, &logit_elems) || logit_elems != R * C) {
            lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return;
        }
        if (!n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        if (kernel_ce_tokens_rows_fwd(n->runtime_data, logits, ids, R, C, n->attr_val, NULL) != 0) return;
        return;
    }
    if (n->op == LANCIUS_OP_CE_TOKENS_ROWS_BWD) {
        if (!n->inputs || n->input_count < 3 || !n->inputs[0] || !n->inputs[1] || !n->inputs[2]) {
            lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return;
        }
        const lancius_node* logits_n = n->inputs[0];
        const lancius_node* ids_n = n->inputs[1];
        const lancius_node* grad_n = n->inputs[2];
        if (logits_n->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        double* logits = logits_n->runtime_data;
        double* ids = ids_n->runtime_data;
        double* grad = grad_n->runtime_data;
        if (!logits || !ids || !grad || !n->runtime_data) {
            lancius_set_error(LANCIUS_ERROR_NULL_PTR); return;
        }
        size_t R = logits_n->shape[0], C = logits_n->shape[1];
        size_t ge = 0, id_elems = 0, out_elems = 0;
        if (!lancius_node_elements_checked(grad_n, &ge) || ge != R ||
            !lancius_node_elements_checked(ids_n, &id_elems) || id_elems != R ||
            !lancius_node_elements_checked(n, &out_elems) || out_elems != R * C) {
            lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return;
        }
        if (kernel_ce_tokens_rows_bwd(n->runtime_data, logits, ids, grad, R, C, n->attr_val) != 0) return;
        return;
    }
    if (n->op == LANCIUS_OP_WHERE) {
        if (!n->inputs || n->input_count < 3 || !n->inputs[0] || !n->inputs[1] || !n->inputs[2]) {
            lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return;
        }
        double* cond = n->inputs[0]->runtime_data;
        double* a = n->inputs[1]->runtime_data;
        double* b = n->inputs[2]->runtime_data;
        if (!cond || !a || !b || !n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t ce = 0, ae = 0, be = 0;
        if (!lancius_node_elements_checked(n->inputs[0], &ce) || ce != elements ||
            !lancius_node_elements_checked(n->inputs[1], &ae) || ae != elements ||
            !lancius_node_elements_checked(n->inputs[2], &be) || be != elements) {
            lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return;
        }
        for (size_t k = 0; k < elements; k++) {
            n->runtime_data[k] = (cond[k] != 0.0) ? a[k] : b[k];
        }
        return;
    }

    if (n->op >= LANCIUS_OP_CONV2D) { lancius_execute_vision_op(n); return; }

    if (n->op == LANCIUS_OP_ADD) {
        /* Despot V6 truth: validate inputs before deref (was NULL-deref). */
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data; double* b = n->inputs[1]->runtime_data;
        const int8_t* b_int8 = n->inputs[1]->runtime_data_int8;

        /* Despot truth: INT8 Add is row-bias only ([1,N] bias + [R,N] act).
         * Any other broadcast with INT8 bias falls through to exact FP64
         * broadcast below; never miscompute via cols/shape[1] assumption. */
        if (b_int8 && a) {
            bool int8_row_bias = false;
            if (n->ndim == 2 && n->inputs[0]->ndim == 2 && n->inputs[1]->ndim == 2) {
                size_t cols = n->shape[1], rows = n->shape[0];
                size_t aR = n->inputs[0]->shape[0], aC = n->inputs[0]->shape[1];
                size_t bR = n->inputs[1]->shape[0], bC = n->inputs[1]->shape[1];
                size_t b_elems = 0;
                if (lancius_node_elements_checked(n->inputs[1], &b_elems) &&
                    rows > 0 && cols > 0 && aR == rows && aC == cols &&
                    bR == 1 && bC == cols && b_elems == cols &&
                    n->shape[0] == rows && n->shape[1] == cols) {
                    int8_row_bias = true;
                }
            }
            if (int8_row_bias) {
                double scale_b = n->inputs[1]->scale;
                size_t cols = n->shape[1];
                size_t rows = n->shape[0];
                for(size_t r=0; r<rows; r++) {
                    for(size_t cc=0; cc<cols; cc++) {
                        n->runtime_data[r*cols + cc] = a[r*cols + cc] + (double)b_int8[cc] * scale_b;
                    }
                }
                return;
            }
            /* else: fall through to exact FP64 broadcast; INT8 fast path refused. */
        }

        if (!a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        {
            bool same = (n->inputs[0]->ndim == n->inputs[1]->ndim) && (n->inputs[0]->ndim == n->ndim);
            if (same) {
                for (uint8_t i = 0; i < n->ndim; i++)
                    if (n->inputs[0]->shape[i] != n->inputs[1]->shape[i]) { same = false; break; }
            } else same = false;
            if (same) { for(size_t k=0; k<elements; k++) n->runtime_data[k] = a[k] + b[k]; }
            else execute_broadcast_binary(n, 0);
        }
    }
    else if (n->op == LANCIUS_OP_MATMUL) {
        /* Despot V6 truth: validate inputs before deref (was NULL-deref). */
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        /*
         * v11A2 Section 11:
         * FP32 matmul execution path.
         */
        if (n->dtype == LANCIUS_DTYPE_FP32 &&
            n->inputs[0]->dtype == LANCIUS_DTYPE_FP32 &&
            n->inputs[1]->dtype == LANCIUS_DTYPE_FP32 &&
            n->inputs[0]->runtime_data_f32 &&
            n->inputs[1]->runtime_data_f32 &&
            n->runtime_data_f32) {
            if (n->inputs[0]->ndim != 2 || n->inputs[1]->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
            size_t M = n->inputs[0]->shape[0];
            size_t K = n->inputs[0]->shape[1];
            size_t N = n->inputs[1]->shape[1];
            /* Despot truth: FP32 path never checked K (FP64 did) — OOB read. */
            if (n->inputs[0]->shape[1] != n->inputs[1]->shape[0]) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }

            kernel_matmul_f32(
                n->runtime_data_f32,
                n->inputs[0]->runtime_data_f32,
                n->inputs[1]->runtime_data_f32,
                M,
                K,
                N
            );
            return;
        }

        double* a = n->inputs[0]->runtime_data;
        double* b = n->inputs[1]->runtime_data;
        const int8_t* b_int8 = n->inputs[1]->runtime_data_int8;

        // V10S ONNX Mixed-Precision MatMul
        if (b_int8 && a) {
            if (n->inputs[0]->ndim != 2 || n->inputs[1]->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
            size_t M = n->inputs[0]->shape[0]; size_t K = n->inputs[0]->shape[1]; size_t N = n->inputs[1]->shape[1];
            if (M == 0 || K == 0 || N == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
            /* Despot truth: INT8 path used K from A and N from B, never checked B rows == K. */
            if (n->inputs[1]->shape[0] != K) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
            if (K > SIZE_MAX / (N ? N : 1)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
            if (M > SIZE_MAX / (K ? K : 1)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
            if (N && M > SIZE_MAX / N) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
            if (M * N > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
            double scale_b = n->inputs[1]->scale;
            /* Despot V9 truth: degenerate INT8 scale must be NUMERICAL, not silent
             * NaN output. Mirrors lancius_vision_ops.c INT8 conv guard
             * (!(scale>0)||NaN -> NUMERICAL). Quantizer/loader guarantee valid
             * scales; a corrupt scale previously produced NaN with err 0. */
            if (!(scale_b > 0.0) || !isfinite(scale_b)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
            double max_a = 0.0;
            size_t elems_a = M * K;
            for(size_t i=0; i<elems_a; i++) { double v = fabs(a[i]); if(v>max_a) max_a = v; }
            /* Despot truth: all-zero activations quantize to all-zero with any
             * scale; use 1.0 (not 1e-8 lie) so scale stays consistent with the
             * offline quantizer which skips all-zero tensors. Result is 0 either way. */
            double scale_a = (max_a > 0.0) ? (max_a / 127.0) : 1.0;

            int8_t* a_int8 = (int8_t*)malloc(elems_a ? elems_a : 1);
            if (!a_int8) { lancius_set_error(LANCIUS_ERROR_OOM); return; }
            for(size_t i=0; i<elems_a; i++) {
                double q = round(a[i] / scale_a);
                if (q > 127.0) q = 127.0;
                if (q < -128.0) q = -128.0;
                a_int8[i] = (int8_t)q;
            }

            kernel_matmul_int8(n->runtime_data, a_int8, b_int8, M, K, N, scale_a, scale_b);
            free(a_int8);
            return;
        }

        if (!a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        if (n->inputs[0]->ndim != 2 || n->inputs[1]->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        size_t M = n->inputs[0]->shape[0]; size_t K = n->inputs[0]->shape[1]; size_t N = n->inputs[1]->shape[1];
        if (M == 0 || K == 0 || N == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        if (n->inputs[0]->shape[1] != n->inputs[1]->shape[0]) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        /* Despot truth: a[r*K+k] needs M*K, b[k*N+c] needs K*N (only M*N was checked). */
        if (M > SIZE_MAX / K) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (K > SIZE_MAX / N) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        if (M > SIZE_MAX / N || M * N > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        memset(n->runtime_data, 0, M * N * sizeof(double));
        // IKJ loop order: perfectly contiguous for AVX2 SIMD vectorization.
        // Multicore: parallel over rows (k serial per row -> bit-identical).
        #pragma omp parallel for schedule(static)
        for(size_t r=0; r<M; r++) {
            for(size_t k=0; k<K; k++) {
                double val = a[r*K + k];
                #pragma omp simd
                for(size_t c=0; c<N; c++) {
                    n->runtime_data[r*N + c] += val * b[k*N + c];
                }
            }
        }
    }
    else if (n->op == LANCIUS_OP_MUL) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data; double* b = n->inputs[1]->runtime_data;
        if (!a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        {
            bool same = (n->inputs[0]->ndim == n->inputs[1]->ndim) && (n->inputs[0]->ndim == n->ndim);
            if (same) {
                for (uint8_t i = 0; i < n->ndim; i++)
                    if (n->inputs[0]->shape[i] != n->inputs[1]->shape[i]) { same = false; break; }
            } else same = false;
            if (same) { for(size_t k=0; k<elements; k++) n->runtime_data[k] = a[k] * b[k]; }
            else execute_broadcast_binary(n, 2);
        }
    }
    else if (n->op == LANCIUS_OP_SUB) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data; double* b = n->inputs[1]->runtime_data;
        if (!a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        {
            bool same = (n->inputs[0]->ndim == n->inputs[1]->ndim) && (n->inputs[0]->ndim == n->ndim);
            if (same) {
                for (uint8_t i = 0; i < n->ndim; i++)
                    if (n->inputs[0]->shape[i] != n->inputs[1]->shape[i]) { same = false; break; }
            } else same = false;
            if (same) { for(size_t k=0; k<elements; k++) n->runtime_data[k] = a[k] - b[k]; }
            else execute_broadcast_binary(n, 1);
        }
    }
    else if (n->op == LANCIUS_OP_TRANSPOSE) {
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data; if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        if (!n->inputs[0] || n->inputs[0]->ndim != 2 || n->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        size_t R = n->inputs[0]->shape[0]; size_t C = n->inputs[0]->shape[1];
        if (R == 0 || C == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        if (n->shape[0] != C || n->shape[1] != R) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        for(size_t r=0; r<R; r++) for(size_t c=0; c<C; c++) n->runtime_data[c*R + r] = a[r*C + c];
    }
    else if (n->op == LANCIUS_OP_SUM) {
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data; if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        /* Despot truth: never abort on corrupt shapes. */
        size_t elems = 0;
        if (!lancius_node_elements_checked(n->inputs[0], &elems)) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }
        double sum = 0.0; for(size_t k=0; k<elems; k++) sum += a[k];
        n->runtime_data[0] = sum;
    }
    else if (n->op == LANCIUS_OP_SUM_AXIS0) {
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data; if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        if (!n->inputs[0] || n->inputs[0]->ndim != 2 || n->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        size_t R = n->inputs[0]->shape[0]; size_t C = n->inputs[0]->shape[1];
        if (R == 0 || C == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        if (n->shape[0] != 1 || n->shape[1] != C) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        if (C > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
        memset(n->runtime_data, 0, C * sizeof(double));
        for(size_t r=0; r<R; r++) for(size_t c=0; c<C; c++) n->runtime_data[c] += a[r*C + c];
    }
    else if (n->op == LANCIUS_OP_SUM_AXIS1) {
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data; if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        if (!n->inputs[0] || n->inputs[0]->ndim != 2 || n->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        size_t R = n->inputs[0]->shape[0]; size_t C = n->inputs[0]->shape[1];
        if (R == 0 || C == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        if (n->shape[0] != R || n->shape[1] != 1) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        for(size_t r=0; r<R; r++) { double s=0; for(size_t c=0; c<C; c++) s += a[r*C + c]; n->runtime_data[r] = s; }
    }
    else if (n->op == LANCIUS_OP_BROADCAST) {
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data; if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        size_t in_elems = 0;
        if (!lancius_node_elements_checked(n->inputs[0], &in_elems)) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }
        if (in_elems == 1) {
            double val = a[0];
            for(size_t k=0; k<elements; k++) n->runtime_data[k] = val;
        } else {
            uint8_t out_ndim = n->ndim;
            uint8_t in_ndim = n->inputs[0]->ndim;
            if (in_ndim > out_ndim || out_ndim == 0 || out_ndim > 4) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }

            /* Despot truth: broadcast stride products are checked. */
            size_t in_strides_raw[4] = {0};
            in_strides_raw[in_ndim - 1] = 1;
            for (int i = (int)in_ndim - 2; i >= 0; i--) {
                size_t d = n->inputs[0]->shape[i + 1];
                if (d != 0 && in_strides_raw[i + 1] > SIZE_MAX / d) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
                in_strides_raw[i] = in_strides_raw[i + 1] * d;
            }

            size_t out_strides[4] = {0};
            out_strides[out_ndim - 1] = 1;
            for (int i = (int)out_ndim - 2; i >= 0; i--) {
                size_t d = n->shape[i + 1];
                if (d != 0 && out_strides[i + 1] > SIZE_MAX / d) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
                out_strides[i] = out_strides[i + 1] * d;
            }

            size_t effective_in_stride[4] = {0};
            int offset = (int)out_ndim - (int)in_ndim;
            for (uint8_t k = 0; k < out_ndim; k++) {
                if ((int)k < offset) {
                    effective_in_stride[k] = 0;
                } else {
                    uint8_t in_k = k - offset;
                    size_t in_dim = n->inputs[0]->shape[in_k];
                    size_t out_dim = n->shape[k];
                    if (in_dim == out_dim) {
                        effective_in_stride[k] = in_strides_raw[in_k];
                    } else if (in_dim == 1) {
                        effective_in_stride[k] = 0;
                    } else {
                        lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
                        return;
                    }
                }
            }

            for (size_t k = 0; k < elements; k++) {
                size_t rem = k;
                size_t in_idx = 0;
                for (uint8_t d = 0; d < out_ndim; d++) {
                    size_t coord = rem / out_strides[d];
                    rem %= out_strides[d];
                    in_idx += coord * effective_in_stride[d];
                }
                n->runtime_data[k] = a[in_idx];
            }
        }
    }
    else if (n->op == LANCIUS_OP_RELU_BWD) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* grad = n->inputs[0]->runtime_data; double* fwd_a = n->inputs[1]->runtime_data;
        if (!grad || !fwd_a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        {
            size_t ge = 0, fe = 0;
            if (!lancius_node_elements_checked(n->inputs[0], &ge) || !lancius_node_elements_checked(n->inputs[1], &fe) || ge != elements || fe != elements) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        for(size_t k=0; k<elements; k++) n->runtime_data[k] = fwd_a[k] > 0.0 ? grad[k] : 0.0;
    }
    else if (n->op == LANCIUS_OP_SOFTMAX) {
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data; if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        if (n->ndim < 1 || n->ndim > 4 || n->inputs[0]->ndim != n->ndim) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        size_t C = n->shape[n->ndim - 1];
        size_t R = C ? elements / C : 0;
        /* Despot truth: R==0/C==0 guards (a[r*C] OOB when C==0); Inf sum is NUMERICAL. */
        if (R == 0 || C == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        {
            size_t ie = 0;
            if (!lancius_node_elements_checked(n->inputs[0], &ie) || ie != elements) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        for(size_t r=0; r<R; r++) {
            double max_val = a[r*C];
            for(size_t c=1; c<C; c++) if(a[r*C+c] > max_val) max_val = a[r*C+c];
            double sum = 0.0;
            for(size_t c=0; c<C; c++) { n->runtime_data[r*C+c] = exp(a[r*C+c] - max_val); sum += n->runtime_data[r*C+c]; }
            if (!(sum > 0.0) || !isfinite(sum)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return; }
            for(size_t c=0; c<C; c++) n->runtime_data[r*C+c] /= sum;
        }
    }
    else if (n->op == LANCIUS_OP_SOFTMAX_BWD) {
        if (!n->inputs || n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* dy = n->inputs[0]->runtime_data; double* y = n->inputs[1]->runtime_data;
        if (!dy || !y) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        if (n->ndim < 1 || n->ndim > 4 || n->inputs[0]->ndim != n->ndim || n->inputs[1]->ndim != n->ndim) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
        {
            size_t de = 0, ye = 0;
            if (!lancius_node_elements_checked(n->inputs[0], &de) || !lancius_node_elements_checked(n->inputs[1], &ye) || de != elements || ye != elements) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        size_t C = n->shape[n->ndim - 1];
        size_t R = C ? elements / C : 0;
        for(size_t r=0; r<R; r++) {
            double dot = 0.0;
            for(size_t c=0; c<C; c++) dot += dy[r*C + c] * y[r*C + c];
            for(size_t c=0; c<C; c++) n->runtime_data[r*C + c] = y[r*C + c] * (dy[r*C + c] - dot);
        }
    }
    else if (n->op == LANCIUS_OP_RELU) {
        if (!n->inputs || n->input_count < 1 || !n->inputs[0]) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return; }
        double* a = n->inputs[0]->runtime_data; if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
        {
            size_t ie = 0;
            if (!lancius_node_elements_checked(n->inputs[0], &ie) || ie != elements) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
        }
        for(size_t k=0; k<elements; k++) n->runtime_data[k] = a[k] > 0.0 ? a[k] : 0.0;
    }
}

static int plan_pool_offset(lancius_schedule* schedule, const lancius_node* n, size_t nbytes, size_t* out_off) {
    if (!schedule || !schedule->plan || !n || !out_off) return 0;
    lancius_memory_plan* plan = schedule->plan;
    if (!plan->offsets || !plan->is_pooled) return 0;
    if (n->id >= plan->max_id) return 0;
    if (!plan->is_pooled[n->id]) return 0;
    if (!schedule->static_pool) return 0;
    size_t off = plan->offsets[n->id];
    if (off > plan->peak_memory) return 0;
    if (nbytes > plan->peak_memory - off) return 0;
    *out_off = off;
    return 1;
}

static void lancius_schedule_prepare_buffers(lancius_schedule* schedule) {
    if (!schedule) return;

    /*
     * v11A2 Section 9:
     *
     * Execution must be repeatable without requiring callers to manually
     * null intermediate tensors.
     *
     * Rules:
     *   - external buffers are preserved
     *   - owned heap buffers are preserved
     *   - arena-owned buffers are invalidated before execution
     *   - pool-owned buffers are rebound when a valid plan is attached
     */
    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        lancius_wave* wave = &schedule->waves[w];

        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            if (!n || !n->rt) continue;

            size_t nbytes = 0;
            if (lancius_node_bytes_checked(n, &nbytes) && nbytes > 0) {
                size_t off = 0;
                if (plan_pool_offset(schedule, n, nbytes, &off)) {
                    /* Despot truth: FP32 nodes own f32 buffers (was: FP64
                     * pointer set for every dtype, confusing later checks). */
                    if (n->dtype == LANCIUS_DTYPE_FP32) {
                        n->runtime_data = NULL;
                        n->rt->buffer = NULL;
                        n->runtime_data_f32 = (float*)(uintptr_t)((uint8_t*)schedule->static_pool + off);
                        n->rt->buffer_f32 = n->runtime_data_f32;
                        n->rt->f32_owner = LANCIUS_MEMORY_POOL;
                    } else {
                        n->runtime_data = (double*)(uintptr_t)((uint8_t*)schedule->static_pool + off);
                        n->rt->buffer = n->runtime_data;
                        n->rt->buffer_owner = LANCIUS_MEMORY_POOL;
                    }
                    n->rt->offset = off;
                    n->rt->owner = LANCIUS_MEMORY_POOL;
                    continue;
                }
            } else if (schedule->plan && schedule->static_pool) {
                /* Plan attached but size invalid: do not trust pool, fall through to invalidate. */
                lancius_set_error(LANCIUS_ERROR_LIMIT);
            }

            if (n->rt->buffer_owner == LANCIUS_MEMORY_ARENA ||
                n->rt->buffer_owner == LANCIUS_MEMORY_POOL) {
                n->runtime_data = NULL;
                n->rt->buffer = NULL;
                n->rt->buffer_owner = LANCIUS_MEMORY_EXTERNAL;
                n->rt->offset = 0;
            }
            if (n->rt->f32_owner == LANCIUS_MEMORY_ARENA ||
                n->rt->f32_owner == LANCIUS_MEMORY_POOL) {
                n->runtime_data_f32 = NULL;
                n->rt->buffer_f32 = NULL;
                n->rt->f32_owner = LANCIUS_MEMORY_EXTERNAL;
                n->rt->offset = 0;
            }
            if (n->rt->bf16_owner == LANCIUS_MEMORY_ARENA) {
                n->runtime_data_bf16 = NULL;
                n->rt->buffer_bf16 = NULL;
                n->rt->bf16_owner = LANCIUS_MEMORY_EXTERNAL;
            }
        }
    }
}

void lancius_schedule_execute(lancius_schedule* schedule, lancius_arena* scratch) {
    if (!schedule) return;

    /* A1: mirror legacy runtime pointers into runtime state before execution */
    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        lancius_wave* wave = &schedule->waves[w];
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_runtime_sync_from_legacy(wave->nodes[i]);
        }
    }

    lancius_schedule_prepare_buffers(schedule);

    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        lancius_wave* wave = &schedule->waves[w];
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            /* Despot truth: never abort on corrupt shapes on hot path. */
            size_t elements = 0;
            size_t nbytes_checked = 0;
            if (!lancius_node_elements_checked(n, &elements)) { lancius_set_error(LANCIUS_ERROR_LIMIT); continue; }
            if (!lancius_node_bytes_checked(n, &nbytes_checked)) { lancius_set_error(LANCIUS_ERROR_LIMIT); continue; }

            if (n->op == LANCIUS_OP_INPUT) continue;
            if (n->op == LANCIUS_OP_NOP) continue; // V9 Fix: Skip neutralized nodes
            if (n->op == LANCIUS_OP_CONST) {
                if(!n->runtime_data) {
                    if (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) {
                        n->runtime_data = (double*)(uintptr_t)((uint8_t*)schedule->static_pool + schedule->plan->offsets[n->id]);
                    } else {
                        n->runtime_data = (double*)lancius_arena_alloc(scratch, nbytes_checked, 32); /* A3 */
                    }
                    /* A2: record buffer ownership */
                    lancius_node_set_owner(n, (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) ? LANCIUS_MEMORY_POOL : LANCIUS_MEMORY_ARENA);
                    if (!n->runtime_data) { lancius_set_error(LANCIUS_ERROR_OOM); }
                    else for(size_t k=0; k<elements; k++) n->runtime_data[k] = n->attr_val;
                }
                continue;
            }

            if (n->dtype == LANCIUS_DTYPE_BF16) {
                if (!n->runtime_data_bf16) {
                    uint16_t* buf_bf = (uint16_t*)lancius_arena_alloc(scratch, nbytes_checked, 32);
                    n->runtime_data_bf16 = buf_bf;
                    if (n->rt) { n->rt->buffer_bf16 = buf_bf; n->rt->bf16_owner = LANCIUS_MEMORY_ARENA; }
                    if (!buf_bf) { lancius_set_error(LANCIUS_ERROR_OOM); continue; }
                }
            } else if (n->dtype == LANCIUS_DTYPE_FP32) {
                if (!n->runtime_data_f32) {
                    float* buf_f32 = NULL;

                    if (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) {
                        buf_f32 = (float*)(uintptr_t)((uint8_t*)schedule->static_pool + schedule->plan->offsets[n->id]);
                    } else {
                        buf_f32 = (float*)lancius_arena_alloc(scratch, nbytes_checked, 32);
                    }

                    n->runtime_data_f32 = buf_f32;
                    if (n->rt) n->rt->buffer_f32 = buf_f32;

                    lancius_node_set_owner(n, (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) ? LANCIUS_MEMORY_POOL : LANCIUS_MEMORY_ARENA);

                    if (!buf_f32) {
                        lancius_set_error(LANCIUS_ERROR_OOM);
                        continue;
                    }
                }
            } else if (!n->runtime_data) {
                if (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) {
                        n->runtime_data = (double*)(uintptr_t)((uint8_t*)schedule->static_pool + schedule->plan->offsets[n->id]);
                    } else {
                        n->runtime_data = (double*)lancius_arena_alloc(scratch, nbytes_checked, 32); /* A3 */
                    }
                /* A2: record buffer ownership */
                lancius_node_set_owner(n, (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) ? LANCIUS_MEMORY_POOL : LANCIUS_MEMORY_ARENA);
                if (!n->runtime_data) {
                    lancius_set_error(LANCIUS_ERROR_OOM); /* A4 OOM */
                    continue;
                }
            }

            if (tls_profiler) tls_profile_start = profile_clock_ns();
            execute_node_math(n);
            if (tls_profiler) lancius_profiler_record(tls_profiler, n->op, profile_clock_ns() - tls_profile_start);
            if (tls_anomaly_err) {
                size_t elems = 0;
                if (lancius_node_elements_checked(n, &elems)) {
                    const double* data = n->runtime_data;
                    for (size_t e = 0; e < elems; e++) {
                        if (data && !isfinite(data[e])) {
                            fprintf(tls_anomaly_err, "anomaly: node %u (%s) element %zu = %g\n",
                                    n->id, lancius_op_name(n->op), e, data[e]);
                            lancius_set_error(LANCIUS_ERROR_NUMERICAL);
                            return;
                        }
                    }
                }
            }
        }
    }
}

typedef struct {
    lancius_node* node;
    lancius_error error;
} lancius_parallel_task;

static void execute_node_math_trampoline(void* arg) {
    lancius_parallel_task* task = (lancius_parallel_task*)arg;
    execute_node_math(task->node);
    task->error = lancius_get_error();
}

void lancius_schedule_execute_parallel(lancius_schedule* schedule, lancius_arena* scratch, lancius_pool* pool) {
    if (!schedule || !pool) return;

    /* A1: mirror legacy runtime pointers into runtime state before parallel execution */
    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        lancius_wave* wave = &schedule->waves[w];
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_runtime_sync_from_legacy(wave->nodes[i]);
        }
    }

    lancius_schedule_prepare_buffers(schedule);

    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        lancius_wave* wave = &schedule->waves[w];
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            /* Despot truth: never abort on corrupt shapes on hot path. */
            size_t elements = 0;
            size_t nbytes_checked = 0;
            if (!lancius_node_elements_checked(n, &elements)) { lancius_set_error(LANCIUS_ERROR_LIMIT); continue; }
            if (!lancius_node_bytes_checked(n, &nbytes_checked)) { lancius_set_error(LANCIUS_ERROR_LIMIT); continue; }
            if (n->op == LANCIUS_OP_INPUT) continue;
            if (n->op == LANCIUS_OP_NOP) continue; // V9 Fix: Skip neutralized nodes
            if (n->op == LANCIUS_OP_CONST) {
                if(!n->runtime_data) {
                    if (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) {
                        n->runtime_data = (double*)(uintptr_t)((uint8_t*)schedule->static_pool + schedule->plan->offsets[n->id]);
                    } else {
                        n->runtime_data = (double*)lancius_arena_alloc(scratch, nbytes_checked, 32); /* A3 */
                    }
                    /* A2: record buffer ownership */
                    lancius_node_set_owner(n, (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) ? LANCIUS_MEMORY_POOL : LANCIUS_MEMORY_ARENA);
                    if (!n->runtime_data) { lancius_set_error(LANCIUS_ERROR_OOM); }
                    else for(size_t k=0; k<elements; k++) n->runtime_data[k] = n->attr_val;
                }
                continue;
            }
            if (n->dtype == LANCIUS_DTYPE_BF16) {
                if (!n->runtime_data_bf16) {
                    uint16_t* buf_bf = (uint16_t*)lancius_arena_alloc(scratch, nbytes_checked, 32);
                    n->runtime_data_bf16 = buf_bf;
                    if (n->rt) { n->rt->buffer_bf16 = buf_bf; n->rt->bf16_owner = LANCIUS_MEMORY_ARENA; }
                    if (!buf_bf) { lancius_set_error(LANCIUS_ERROR_OOM); continue; }
                }
            } else if (n->dtype == LANCIUS_DTYPE_FP32) {
                if (!n->runtime_data_f32) {
                    float* buf_f32 = NULL;

                    if (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) {
                        buf_f32 = (float*)(uintptr_t)((uint8_t*)schedule->static_pool + schedule->plan->offsets[n->id]);
                    } else {
                        buf_f32 = (float*)lancius_arena_alloc(scratch, nbytes_checked, 32);
                    }

                    n->runtime_data_f32 = buf_f32;
                    if (n->rt) n->rt->buffer_f32 = buf_f32;

                    lancius_node_set_owner(n, (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) ? LANCIUS_MEMORY_POOL : LANCIUS_MEMORY_ARENA);

                    if (!buf_f32) {
                        lancius_set_error(LANCIUS_ERROR_OOM);
                        continue;
                    }
                }
            } else if (!n->runtime_data) {
                if (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) {
                        n->runtime_data = (double*)(uintptr_t)((uint8_t*)schedule->static_pool + schedule->plan->offsets[n->id]);
                    } else {
                        n->runtime_data = (double*)lancius_arena_alloc(scratch, nbytes_checked, 32); /* A3 */
                    }
                /* A2: record buffer ownership */
                lancius_node_set_owner(n, (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) ? LANCIUS_MEMORY_POOL : LANCIUS_MEMORY_ARENA);
                if (!n->runtime_data) {
                    lancius_set_error(LANCIUS_ERROR_OOM);
                    continue;
                }
            }
        }

        uint32_t task_count = 0;
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST) continue;
            if (n->dtype == LANCIUS_DTYPE_FP32) {
                if (!n->runtime_data_f32) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); continue; }
            } else {
                if (!n->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); continue; }
            }
            task_count++;
        }

        if (task_count == 0) { lancius_pool_wait(pool, 0); continue; }

        lancius_parallel_task* tasks = (lancius_parallel_task*)malloc(sizeof(lancius_parallel_task) * task_count);
        if (!tasks) { lancius_set_error(LANCIUS_ERROR_OOM); return; }

        uint32_t t = 0;
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST) continue;
            if (n->dtype == LANCIUS_DTYPE_FP32) {
                if (!n->runtime_data_f32) continue;
            } else {
                if (!n->runtime_data) continue;
            }
            /* Buffers verified above; missing here means OOM path already set error. */
            tasks[t].node = n;
            tasks[t].error = LANCIUS_ERROR_OK;
            lancius_pool_submit(pool, execute_node_math_trampoline, &tasks[t]);
            t++;
        }
        lancius_pool_wait(pool, 0);

        for (uint32_t i = 0; i < task_count; i++) {
            if (tasks[i].error != LANCIUS_ERROR_OK) {
                lancius_set_error(tasks[i].error);
                break;
            }
        }
        free(tasks);
    }
}


void lancius_schedule_attach_pool(lancius_schedule* schedule, void* flat_buffer, lancius_memory_plan* plan) {
    if (!schedule) return;
    schedule->static_pool = flat_buffer;
    schedule->plan = plan;
}

void lancius_schedule_destroy(lancius_schedule* schedule) {
    if (!schedule) return;
    for (uint32_t w = 0; w < schedule->wave_count; w++) free(schedule->waves[w].nodes);
    free(schedule->waves); free(schedule);
}

size_t lancius_schedule_peak_memory(lancius_schedule* schedule) {
    if (!schedule) return 0;
    size_t peak = 0;
    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        size_t wave_mem = 0;
        lancius_wave* wave = &schedule->waves[w];
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            if (!n) continue;
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) {
                size_t b = 0;
                /* Despot truth: 0 meant both corrupt and empty; set error so
                 * execute_static_bounded cannot treat it as "any buffer fits". */
                if (!lancius_node_bytes_checked(n, &b)) { lancius_set_error(LANCIUS_ERROR_LIMIT); return 0; }
                if (wave_mem > SIZE_MAX - b) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return 0; }
                wave_mem += b;
            }
        }
        if (wave_mem > peak) peak = wave_mem;
    }
    return peak;
}

// =====================================================================
// PREP FOR PHASE 3: STATIC MEMORY LIVENESS ANALYZER
// =====================================================================
lancius_liveness_profile lancius_analyze_liveness(const lancius_graph* g) {
    lancius_liveness_profile profile = {0, 0, 0};
    if (!g) return profile;

    lancius_schedule* sched = lancius_ir_schedule(g);
    if (!sched) return profile;

    for(uint32_t w=0; w<sched->wave_count; w++) {
        size_t wave_mem = 0;
        for(uint32_t i=0; i<sched->waves[w].node_count; i++) {
            lancius_node* n = sched->waves[w].nodes[i];
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) {
                size_t b = 0;
                if (!lancius_node_bytes_checked(n, &b)) { lancius_set_error(LANCIUS_ERROR_LIMIT); lancius_schedule_destroy(sched); return profile; }
                if (b > SIZE_MAX - wave_mem) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); lancius_schedule_destroy(sched); return profile; }
                wave_mem += b;
                profile.tensor_count++;
            }
        }
        if (wave_mem > profile.peak_memory_bytes) profile.peak_memory_bytes = wave_mem;
        profile.total_allocs += sched->waves[w].node_count;
    }
    lancius_schedule_destroy(sched);
    return profile;
}

// =====================================================================
// V9C STATIC FLAT BUFFER EXECUTOR (Microcontroller Mandate)
// =====================================================================
void lancius_schedule_execute_static(lancius_schedule* schedule, void* flat_buffer) {
    if (!schedule || !flat_buffer) return;
    /* Despot V6 truth: 32B AVX2 alignment. Plan path requires aligned base
     * (offsets are 32-aligned); bump path aligns start internally. */
    uintptr_t _base = (uintptr_t)flat_buffer;
    size_t _base_pad = (32u - (_base & 31u)) & 31u;

    /* v11A1 Task 8: use attached memory plan when available. */
    if (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled) {
        if (_base_pad != 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        for (uint32_t w = 0; w < schedule->wave_count; w++) {
            lancius_wave* wave = &schedule->waves[w];

            for (uint32_t i = 0; i < wave->node_count; i++) {
                lancius_node* n = wave->nodes[i];
                if (!n) continue;
                if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) continue;
                if (n->id >= schedule->plan->max_id) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); continue; }
                if (!schedule->plan->is_pooled[n->id]) continue;
                size_t nbytes = 0;
                if (!lancius_node_bytes_checked(n, &nbytes)) { lancius_set_error(LANCIUS_ERROR_LIMIT); continue; }
                size_t off = schedule->plan->offsets[n->id];
                if (off > schedule->plan->peak_memory || nbytes > schedule->plan->peak_memory - off) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); continue; }
                if (n->dtype == LANCIUS_DTYPE_FP32) {
                    n->runtime_data_f32 = (float*)(uintptr_t)((uint8_t*)flat_buffer + off);
                } else {
                    n->runtime_data = (double*)(uintptr_t)((uint8_t*)flat_buffer + off);
                }
                lancius_node_set_owner(n, LANCIUS_MEMORY_POOL);
                lancius_runtime_sync_from_legacy(n);
            }

            for (uint32_t i = 0; i < wave->node_count; i++) {
                lancius_node* n = wave->nodes[i];
                if (!n) continue;
                if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) continue;
                if (n->id >= schedule->plan->max_id) continue;
                if (!schedule->plan->is_pooled[n->id]) continue;
                /* Despot truth: never execute a node whose pool assignment
                 * failed above (stale/NULL buffer). */
                if (n->dtype == LANCIUS_DTYPE_FP32) { if (!n->runtime_data_f32) continue; }
                else { if (!n->runtime_data) continue; }
                execute_node_math(n);
            }
        }
    return;
    }


    // Simple bump pointer over the flat buffer
    // Despot V6: start at aligned delta so (base+offset) stays 32B-aligned.
    size_t offset = _base_pad;

    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        lancius_wave* wave = &schedule->waves[w];

        // 1. Assign memory to all intermediate nodes in this wave
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            if (!n) continue;
            if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) continue;

            size_t size = 0;
            if (!lancius_node_bytes_checked(n, &size)) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }

            // Align to 32 bytes for AVX2/SIMD
            size_t aligned = (offset + 31) & ~(size_t)31;
            if (aligned < offset) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
            offset = aligned;
            if (size > SIZE_MAX - offset) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }

            // Assign the flat buffer pointer directly to the node
            if (n->dtype == LANCIUS_DTYPE_FP32) {
                n->runtime_data_f32 = (float*)(uintptr_t)((char*)flat_buffer + offset);
                n->runtime_data = NULL;
            } else {
                n->runtime_data = (double*)(uintptr_t)((char*)flat_buffer + offset);
            }

                /* A1: mirror static pool buffer into runtime state */
                if (n->rt) {
                    if (n->dtype == LANCIUS_DTYPE_FP32) {
                        n->rt->buffer = NULL;
                        n->rt->buffer_f32 = n->runtime_data_f32;
                    } else {
                        n->rt->buffer = n->runtime_data;
                    }
                    n->rt->offset = offset;
                }
                lancius_node_set_owner(n, LANCIUS_MEMORY_POOL); /* A2 static */

                offset += size;
        }

        // 2. Execute the math for the wave
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            if (!n) continue;
            if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) continue;
            if (n->dtype == LANCIUS_DTYPE_FP32) { if (!n->runtime_data_f32) continue; }
            else { if (!n->runtime_data) continue; }

            // Reuse the exact same math router from the standard executor
            execute_node_math(n);
        }
    }
}

/* v11S H2 fix: bounded static executor validates buffer size */
void lancius_schedule_execute_static_bounded(lancius_schedule* schedule, void* flat_buffer, size_t buffer_size) {
    if (!schedule || !flat_buffer) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    size_t required = lancius_schedule_static_memory_required(schedule);
    /* Despot truth: required==0 with sticky error means sizing failed;
     * executing anyway would under-alloc and OOB. */
    if (lancius_get_error() != LANCIUS_ERROR_OK) return;
    if (buffer_size < required) {
        lancius_set_error(LANCIUS_ERROR_OVERFLOW);
        return;
    }
    lancius_schedule_execute_static(schedule, flat_buffer);
}

static void execute_permute(lancius_node* n) {
    if (!n || !n->inputs || n->input_count == 0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }

    const lancius_node* in = n->inputs[0];
    const double* x = in ? in->runtime_data : NULL;
    double* y = n->runtime_data;

    if (!x || !y) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (!in || in->ndim != 4 || n->ndim != 4) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }

    size_t in_shape[4] = {1, 1, 1, 1};
    size_t out_shape[4] = {1, 1, 1, 1};

    for (uint8_t i = 0; i < in->ndim && i < 4; i++) in_shape[i] = in->shape[i];
    for (uint8_t i = 0; i < n->ndim && i < 4; i++) out_shape[i] = n->shape[i];

    /* Despot truth: stride products are checked; corrupt shapes fail loud. */
    size_t in_stride[4];
    in_stride[3] = 1;
    in_stride[2] = in_shape[3];
    if (in_shape[2] != 0 && in_stride[2] > SIZE_MAX / in_shape[2]) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    in_stride[1] = in_shape[2] * in_stride[2];
    if (in_shape[1] != 0 && in_stride[1] > SIZE_MAX / in_shape[1]) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    in_stride[0] = in_shape[1] * in_stride[1];

    uint32_t axes[4] = {
        n->axes[0],
        n->axes[1],
        n->axes[2],
        n->axes[3]
    };

    if (lancius_validate_permutation(axes, 4) != LANCIUS_ERROR_OK) { lancius_set_error(LANCIUS_ERROR_INVALID_PERMUTATION); return; }
    /* Despot truth: out shape must correspond to in shape via axes; else OOB. */
    for (int d = 0; d < 4; d++) {
        if (out_shape[d] != in_shape[axes[d]]) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
    }

    for (size_t i0 = 0; i0 < out_shape[0]; i0++) {
        for (size_t i1 = 0; i1 < out_shape[1]; i1++) {
            for (size_t i2 = 0; i2 < out_shape[2]; i2++) {
                for (size_t i3 = 0; i3 < out_shape[3]; i3++) {

                    size_t out_idx, in_idx = 0;
                    size_t out_indices[4] = {i0, i1, i2, i3};
                    /* Checked: ((i0*S1+i1)*S2+i2)*S3+i3 must not wrap. */
                    if (out_shape[1] && i0 > (SIZE_MAX - i1) / out_shape[1]) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
                    {
                        size_t t0 = i0 * out_shape[1] + i1;
                        if (out_shape[2] && t0 > (SIZE_MAX - i2) / out_shape[2]) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
                        size_t t1 = t0 * out_shape[2] + i2;
                        if (out_shape[3] && t1 > (SIZE_MAX - i3) / out_shape[3]) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
                        out_idx = t1 * out_shape[3] + i3;
                    }

                    for (int d = 0; d < 4; d++) {
                        size_t add;
                        if (out_indices[d] && in_stride[axes[d]] > SIZE_MAX / out_indices[d]) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
                        add = out_indices[d] * in_stride[axes[d]];
                        if (in_idx > SIZE_MAX - add) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
                        in_idx += add;
                    }

                    y[out_idx] = x[in_idx];
                }
            }
        }
    }
}

static void execute_matmul_batched(lancius_node* n) {
    if (!n || n->input_count < 2) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }

    const lancius_node* a = n->inputs[0];
    const lancius_node* b = n->inputs[1];

    const double* A = a ? a->runtime_data : NULL;
    const double* B = b ? b->runtime_data : NULL;
    double* C = n->runtime_data;

    if (!A || !B || !C) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (!a || !b || a->ndim != 3 || b->ndim != 3) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return; }
    if (a->shape[0] != b->shape[0] || a->shape[2] != b->shape[1]) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
    if (n->shape[0] != a->shape[0] || n->shape[1] != a->shape[1] || n->shape[2] != b->shape[2]) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }

    size_t batches = a->shape[0];
    size_t M = a->shape[1];
    size_t K = a->shape[2];
    size_t N = b->shape[2];
    if (batches == 0 || M == 0 || K == 0 || N == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
    if (M > SIZE_MAX / K || M * K > SIZE_MAX / N) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    /* Despot truth: batch offsets are checked; overflow fails loud, never wraps. */
    size_t a_batch_elems = 0, b_batch_elems = 0, c_batch_elems = 0;
    if (!lancius_checked_mul_size(M, K, &a_batch_elems)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (!lancius_checked_mul_size(K, N, &b_batch_elems)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (!lancius_checked_mul_size(M, N, &c_batch_elems)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    size_t a_total = 0, b_total = 0, c_total = 0;
    if (!lancius_checked_mul_size(batches, a_batch_elems, &a_total)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (!lancius_checked_mul_size(batches, b_batch_elems, &b_total)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    if (!lancius_checked_mul_size(batches, c_batch_elems, &c_total)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
    (void)a_total; (void)b_total; (void)c_total;

    for (size_t batch = 0; batch < batches; batch++) {
        size_t a_off = 0, b_off = 0, c_off = 0;
        if (!lancius_checked_mul_size(batch, a_batch_elems, &a_off) ||
            !lancius_checked_mul_size(batch, b_batch_elems, &b_off) ||
            !lancius_checked_mul_size(batch, c_batch_elems, &c_off)) {
            lancius_set_error(LANCIUS_ERROR_OVERFLOW);
            return;
        }
        const double* A_batch = A + a_off;
        const double* B_batch = B + b_off;
        double* C_batch = C + c_off;

        kernel_matmul(C_batch, A_batch, B_batch, M, K, N);
    }
}

size_t lancius_schedule_static_memory_required(lancius_schedule* schedule) {
    if (!schedule) return 0;

    size_t offset = 0;

    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        lancius_wave* wave = &schedule->waves[w];

        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            if (!n) continue;

            if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) {
                continue;
            }

            size_t bytes = 0;
            /* Despot truth: 0 is ambiguous (corrupt vs empty); set error so
             * bounded executor cannot treat it as "any buffer fits". */
            if (!lancius_node_bytes_checked(n, &bytes)) { lancius_set_error(LANCIUS_ERROR_LIMIT); return 0; }

            if (offset > SIZE_MAX - 31) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return 0; }
            offset = (offset + 31) & ~(size_t)31;

            if (bytes > SIZE_MAX - offset) {
                lancius_set_error(LANCIUS_ERROR_OVERFLOW);
                return 0;
            }

            offset += bytes;
        }
    }

    return offset;
}

void lancius_schedule_execute_profiled(lancius_schedule* schedule,
                                       lancius_arena* scratch,
                                       lancius_profiler* p) {
    if (!schedule) return;
    lancius_profiler* saved = tls_profiler;
    tls_profiler = p;
    lancius_schedule_execute(schedule, scratch);
    tls_profiler = saved;
}

void lancius_schedule_execute_anomaly(lancius_schedule* schedule, lancius_arena* scratch,
                                      FILE* err) {
    if (!schedule) return;
    FILE* saved = tls_anomaly_err;
    tls_anomaly_err = err ? err : stderr;
    lancius_schedule_execute(schedule, scratch);
    tls_anomaly_err = saved;
}
