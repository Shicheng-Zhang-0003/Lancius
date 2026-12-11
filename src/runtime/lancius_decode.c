#include "lancius/lancius_decode.h"
#include "lancius/lancius_error.h"
#include "lancius/lancius_scheduler.h"
#include "lancius/lancius_transformer.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    lancius_node* attention;
    lancius_kv_cache* cache;
} decode_layer;

struct lancius_decode_session {
    lancius_graph* g;           /* borrowed */
    lancius_schedule* sched;    /* owned */
    lancius_arena* arena;       /* owned */
    lancius_node* tok;
    lancius_node* pos;          /* NULL for cache-position (RoPE) models */
    lancius_node* out;
    decode_layer* layers;
    size_t layer_count;
    lancius_node** bound_nodes; /* every node bound to a cache (attn/gqa/rope) */
    size_t bound_count;
    size_t vocab;
    size_t max_seq;
    size_t batch;
    size_t paged_block_size; /* 0 = contiguous cache */
    size_t fed;                 /* single-sequence adapter state */
    double* tok_buf;            /* [batch] */
    double* pos_buf;            /* [batch] */
};

static size_t node_elems(const lancius_node* n) {
    size_t e = 1;
    for (uint8_t i = 0; i < n->ndim; i++) {
        if (n->shape[i] == 0 || e > SIZE_MAX / n->shape[i]) return 0;
        e *= n->shape[i];
    }
    return e;
}

static int is_input_like(const lancius_node* n) {
    return n && (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST);
}

/* The unique unconsumed [batch,V] node, V > 1. */
static lancius_node* find_output(lancius_graph* g, size_t batch) {
    unsigned char* consumed = (unsigned char*)calloc(g->node_count, 1);
    if (!consumed) return NULL;
    for (uint32_t i = 0; i < g->node_count; i++) {
        const lancius_node* n = g->nodes[i];
        for (uint32_t j = 0; j < n->input_count; j++) {
            const lancius_node* in = n->inputs[j];
            if (in && in->id < g->node_count) consumed[in->id] = 1;
        }
    }
    lancius_node* out = NULL;
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        if (consumed[n->id] || is_input_like(n) || n->op == LANCIUS_OP_NOP) continue;
        if (n->ndim == 2 && n->shape[0] == batch && n->shape[1] > 1) {
            if (out) { out = NULL; break; } /* ambiguous */
            out = n;
        }
    }
    free(consumed);
    return out;
}

/* Resolve the token/position id inputs from EMBEDDING nodes. */
static int find_io(lancius_decode_session* s, size_t requested_max_seq) {
    lancius_graph* g = s->g;
    lancius_node* tok = NULL;
    lancius_node* pos = NULL;
    size_t vocab = s->out->shape[1];
    size_t pos_rows = 0;

    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        if (n->op != LANCIUS_OP_EMBEDDING) continue;
        if (n->input_count < 2 || !n->inputs[0] || !n->inputs[1]) continue;
        lancius_node* ids = (lancius_node*)n->inputs[0];
        lancius_node* w = (lancius_node*)n->inputs[1];
        if (w->op != LANCIUS_OP_INPUT || w->ndim != 2) continue;
        if (node_elems(ids) != s->batch) {
            /* Every embedding in a decode graph is fed exactly `batch` ids;
             * skipping one would leave an input silently unfed. */
            lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
            return -1;
        }

        if (w->shape[0] == vocab) {
            if (tok && tok != ids) {
                lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
                return -1;
            }
            tok = ids;
        } else {
            if (pos && pos != ids) {
                lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
                return -1;
            }
            pos = ids;
            pos_rows = w->shape[0];
        }
    }

    if (!tok) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }

    s->tok = tok;
    s->pos = pos;
    if (requested_max_seq == 0) {
        if (!pos || pos_rows == 0) {
            /* No learned position table: the caller must state a bound. */
            lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
            return -1;
        }
        s->max_seq = pos_rows;
    } else {
        if (pos && requested_max_seq > pos_rows) {
            /* Learned positions cannot address beyond their table. */
            lancius_set_error(LANCIUS_ERROR_LIMIT);
            return -1;
        }
        s->max_seq = requested_max_seq;
    }
    if (s->max_seq == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    return 0;
}

static int bind_node(lancius_decode_session* s, lancius_node* n, lancius_kv_cache* cache) {
    lancius_node_bind_transformer_state(n, cache);
    s->bound_nodes[s->bound_count++] = n;
    return 0;
}

static int find_attention(lancius_decode_session* s) {
    size_t count = 0;
    for (uint32_t i = 0; i < s->g->node_count; i++) {
        lancius_node* n = s->g->nodes[i];
        if (n->op == LANCIUS_OP_ATTENTION || n->op == LANCIUS_OP_GQA) count++;
    }
    s->layers = (decode_layer*)calloc(count ? count : 1, sizeof(decode_layer));
    s->bound_nodes = (lancius_node**)calloc(s->g->node_count ? s->g->node_count : 1,
                                            sizeof(lancius_node*));
    if (!s->layers || !s->bound_nodes) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }

    for (uint32_t i = 0; i < s->g->node_count; i++) {
        lancius_node* n = s->g->nodes[i];
        if (n->op != LANCIUS_OP_ATTENTION && n->op != LANCIUS_OP_GQA) continue;
        if (n->ndim != 3 || n->shape[0] != s->batch || n->shape[2] == 0) {
            lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
            return -1;
        }
        /* ATTENTION stores every head; GQA stores only the KV heads. */
        size_t heads = (n->op == LANCIUS_OP_GQA) ? (size_t)n->kernel_w : (size_t)n->shape[1];
        if (heads == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
        lancius_kv_cache* cache = s->paged_block_size
            ? lancius_kv_cache_create_paged(s->max_seq, heads, n->shape[2],
                                            LANCIUS_DTYPE_FP64, s->batch, s->paged_block_size)
            : lancius_kv_cache_create_batched(s->max_seq, heads, n->shape[2],
                                              LANCIUS_DTYPE_FP64, s->batch);
        if (!cache) return -1;
        bind_node(s, n, cache);
        s->layers[s->layer_count].attention = n;
        s->layers[s->layer_count].cache = cache;
        s->layer_count++;
    }

    /* RoPE takes its absolute position from the cache bound to its node.
     * RoPE nodes precede the attention they feed in topological order, so
     * each one belongs to the next attention layer's cache. Without this,
     * every decode step would rotate as position 0. */
    size_t layer = 0;
    for (uint32_t i = 0; i < s->g->node_count && layer < s->layer_count; i++) {
        lancius_node* n = s->g->nodes[i];
        if (n->op == LANCIUS_OP_ROPE) {
            if (bind_node(s, n, s->layers[layer].cache) != 0) return -1;
        } else if (n->op == LANCIUS_OP_ATTENTION || n->op == LANCIUS_OP_GQA) {
            layer++;
        }
    }
    return 0;
}

lancius_decode_session* lancius_decode_session_create(lancius_graph* g, size_t max_seq) {
    return lancius_decode_session_create_batched(g, max_seq, 1);
}

lancius_decode_session* lancius_decode_session_create_batched(lancius_graph* g, size_t max_seq, size_t batch) {
    return lancius_decode_session_create_batched_paged(g, max_seq, batch, 0);
}

lancius_decode_session* lancius_decode_session_create_batched_paged(lancius_graph* g, size_t max_seq,
                                                                    size_t batch, size_t block_size) {
    if (!g) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (batch == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }
    lancius_decode_session* s = (lancius_decode_session*)calloc(1, sizeof(*s));
    if (!s) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    s->g = g;
    s->batch = batch;
    s->paged_block_size = block_size;

    s->out = find_output(g, batch);
    if (!s->out) {
        lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
        goto fail;
    }
    s->vocab = s->out->shape[1];
    if (find_io(s, max_seq) != 0) goto fail;
    if (s->pos && s->pos->ndim != 2) {
        lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
        goto fail;
    }
    if (find_attention(s) != 0) goto fail;

    /* The session owns the token/position feeds. Rebinding safely releases
     * any dummy weights the loader materialized for them. */
    s->tok_buf = (double*)calloc(batch, sizeof(double));
    s->pos_buf = (double*)calloc(batch, sizeof(double));
    if (!s->tok_buf || !s->pos_buf) { lancius_set_error(LANCIUS_ERROR_OOM); goto fail; }
    lancius_node_bind_external(s->tok, s->tok_buf);
    if (s->pos) lancius_node_bind_external(s->pos, s->pos_buf);

    s->sched = lancius_ir_schedule(g);
    s->arena = lancius_arena_create(64 * 1024 * 1024);
    if (!s->sched || !s->arena) goto fail;
    return s;

fail:
    lancius_decode_session_destroy(s);
    return NULL;
}

void lancius_decode_session_destroy(lancius_decode_session* s) {
    if (!s) return;
    /* Unbind every node before its cache goes away. */
    for (size_t i = 0; i < s->bound_count; i++)
        if (s->bound_nodes[i]) lancius_node_bind_transformer_state(s->bound_nodes[i], NULL);
    free(s->bound_nodes);
    for (size_t i = 0; i < s->layer_count; i++)
        if (s->layers[i].cache) lancius_kv_cache_destroy(s->layers[i].cache);
    free(s->layers);
    free(s->tok_buf);
    free(s->pos_buf);
    if (s->sched) lancius_schedule_destroy(s->sched);
    if (s->arena) lancius_arena_destroy(s->arena);
    free(s);
}

size_t lancius_decode_session_vocab(const lancius_decode_session* s) {
    return s ? s->vocab : 0;
}

size_t lancius_decode_session_max_seq(const lancius_decode_session* s) {
    return s ? s->max_seq : 0;
}

size_t lancius_decode_session_layer_count(const lancius_decode_session* s) {
    return s ? s->layer_count : 0;
}

size_t lancius_decode_session_batch(const lancius_decode_session* s) {
    return s ? s->batch : 0;
}

int lancius_decode_session_reset(lancius_decode_session* s) {
    if (!s) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    for (size_t i = 0; i < s->layer_count; i++) lancius_kv_cache_reset(s->layers[i].cache);
    s->fed = 0;
    return 0;
}

int lancius_decode_session_reset_at(lancius_decode_session* s, size_t index) {
    if (!s) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (index >= s->batch) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    for (size_t i = 0; i < s->layer_count; i++)
        if (lancius_kv_cache_reset_at(s->layers[i].cache, index) != 0) return -1;
    if (index == 0) s->fed = 0;
    return 0;
}

/* Clear stale arena outputs without touching weights/CONST/cache bindings. */
static void clear_outputs(lancius_graph* g) {
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
    }
}

int lancius_decode_session_step(lancius_decode_session* s, uint32_t token,
                                size_t pos, double* logits_out) {
    if (!s) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (s->batch != 1) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    return lancius_decode_session_step_batched(s, &token, &pos, logits_out);
}

int lancius_decode_session_step_batched(lancius_decode_session* s,
                                        const uint32_t* tokens,
                                        const size_t* positions,
                                        double* logits_out) {
    if (!s || !tokens || !logits_out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (s->pos && !positions) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    for (size_t b = 0; b < s->batch; b++) {
        if (tokens[b] >= s->vocab) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (positions && positions[b] >= s->max_seq) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    }

    for (size_t b = 0; b < s->batch; b++) {
        s->tok_buf[b] = (double)tokens[b];
        if (s->pos) s->pos_buf[b] = (double)positions[b];
    }
    clear_outputs(s->g);
    lancius_arena_reset(s->arena);
    lancius_clear_error();
    lancius_schedule_execute(s->sched, s->arena);
    if (lancius_get_error() != LANCIUS_ERROR_OK) return -1;
    if (!s->out->runtime_data) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    memcpy(logits_out, s->out->runtime_data, s->vocab * s->batch * sizeof(double));
    return 0;
}

int lancius_decode_logits_fn(void* ctx, const uint32_t* tokens, size_t n_tokens,
                             double* logits_out) {
    lancius_decode_session* s = (lancius_decode_session*)ctx;
    if (!s || !tokens || !logits_out) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return -1;
    }
    /* A causal decode graph needs at least one token to produce logits;
     * callers with an empty prompt must seed a BOS token themselves. */
    if (n_tokens == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (n_tokens > s->max_seq) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (n_tokens != s->fed + 1) lancius_decode_session_reset(s);
    for (size_t i = s->fed; i < n_tokens; i++) {
        if (lancius_decode_session_step(s, tokens[i], i, logits_out) != 0) return -1;
    }
    s->fed = n_tokens;
    return 0;
}

int lancius_decode_score_sequence(lancius_decode_session* s,
                                  const uint32_t* tokens, size_t n_tokens,
                                  double* logprob_out) {
    if (!s || !tokens || !logprob_out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (n_tokens == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (n_tokens > s->max_seq) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (lancius_decode_session_reset(s) != 0) return -1;

    double* logits = (double*)malloc(s->vocab * sizeof(double));
    if (!logits) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }

    double total = 0.0;
    for (size_t i = 0; i + 1 < n_tokens; i++) {
        if (tokens[i + 1] >= s->vocab) {
            free(logits);
            lancius_set_error(LANCIUS_ERROR_NUMERICAL);
            return -1;
        }
        if (lancius_decode_session_step(s, tokens[i], i, logits) != 0) { free(logits); return -1; }
        double m = logits[0];
        for (size_t v = 1; v < s->vocab; v++) if (logits[v] > m) m = logits[v];
        double sum = 0.0;
        for (size_t v = 0; v < s->vocab; v++) sum += exp(logits[v] - m);
        if (!(sum > 0.0) || !isfinite(sum) || !isfinite(m)) {
            free(logits);
            lancius_set_error(LANCIUS_ERROR_NUMERICAL);
            return -1;
        }
        total += (logits[tokens[i + 1]] - m) - log(sum);
    }
    free(logits);
    s->fed = n_tokens;
    *logprob_out = total;
    return 0;
}

int lancius_decode_batched_logits_fn(void* ctx, const uint32_t* tokens,
                                     size_t stride, size_t n_tokens,
                                     size_t batch, double* logits_out) {
    lancius_decode_batch_adapter* a = (lancius_decode_batch_adapter*)ctx;
    if (!a || !a->session || !tokens || !logits_out) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return -1;
    }
    lancius_decode_session* s = a->session;
    if (batch != s->batch) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (n_tokens == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (n_tokens > s->max_seq) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (n_tokens != a->fed + 1) {
        if (lancius_decode_session_reset(s) != 0) return -1;
        a->fed = 0;
    }

    uint32_t* tok = (uint32_t*)malloc(batch * sizeof(uint32_t));
    size_t* pos = (size_t*)malloc(batch * sizeof(size_t));
    if (!tok || !pos) { free(tok); free(pos); lancius_set_error(LANCIUS_ERROR_OOM); return -1; }

    for (size_t i = a->fed; i < n_tokens; i++) {
        for (size_t b = 0; b < batch; b++) {
            tok[b] = tokens[b * stride + i];
            pos[b] = i;
        }
        if (lancius_decode_session_step_batched(s, tok, pos, logits_out) != 0) {
            free(tok);
            free(pos);
            return -1;
        }
    }
    free(tok);
    free(pos);
    a->fed = n_tokens;
    return 0;
}
