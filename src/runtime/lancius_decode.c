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

int lancius_decode_session_copy_slot(lancius_decode_session* s, size_t dst, size_t src) {
    if (!s) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (dst >= s->batch || src >= s->batch) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    for (size_t i = 0; i < s->layer_count; i++)
        if (lancius_kv_cache_copy_at(s->layers[i].cache, dst, s->layers[i].cache, src) != 0) return -1;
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

static int beam_core(lancius_decode_session* s,
                     const uint32_t* prompt, size_t prompt_len,
                     const lancius_beam_config_t* cfg,
                     lancius_score_fn value, void* value_ctx,
                     uint32_t* out_tokens, size_t out_cap, size_t* out_len,
                     double* best_logprob, double* best_value) {
    if (!s || !prompt || !cfg || !out_tokens || !out_len) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1;
    }
    size_t B = cfg->beam_width;
    if (B == 0 || s->batch != 2 * B) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (prompt_len == 0 || prompt_len > s->max_seq) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (cfg->max_new == 0 || cfg->max_new > s->max_seq - prompt_len) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (out_cap < prompt_len + cfg->max_new) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (s->vocab > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }

    const size_t V = s->vocab;
    const size_t max_total = prompt_len + cfg->max_new;
    const double inv_t = cfg->temperature > 0.0 ? 1.0 / cfg->temperature : 1.0;

    uint32_t* seq = (uint32_t*)malloc(B * max_total * sizeof(uint32_t));
    size_t* seq_len = (size_t*)calloc(B, sizeof(size_t));
    double* score = (double*)malloc(B * sizeof(double));
    uint32_t* fin_seq = (uint32_t*)malloc(B * max_total * sizeof(uint32_t));
    size_t* fin_len = (size_t*)calloc(B, sizeof(size_t));
    double* fin_score = (double*)malloc(B * sizeof(double));
    uint32_t* tok = (uint32_t*)malloc(2 * B * sizeof(uint32_t));
    size_t* pos = (size_t*)malloc(2 * B * sizeof(size_t));
    double* logits = (double*)malloc(2 * B * V * sizeof(double));
    if (!seq || !seq_len || !score || !fin_seq || !fin_len || !fin_score ||
        !tok || !pos || !logits) {
        free(seq); free(seq_len); free(score); free(fin_seq); free(fin_len); free(fin_score);
        free(tok); free(pos); free(logits);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return -1;
    }
    size_t nfin = 0;
    int rc = -1;

    /* Start every beam from an empty cache and the same prompt. */
    if (lancius_decode_session_reset(s) != 0) goto out;
    for (size_t t = 0; t < prompt_len; t++) {
        for (size_t b = 0; b < 2 * B; b++) {
            tok[b] = b < B ? prompt[t] : 0;
            pos[b] = b < B ? t : 0;
        }
        if (lancius_decode_session_step_batched(s, tok, pos, logits) != 0) goto out;
    }
    for (size_t b = 0; b < B; b++) {
        memcpy(seq + b * max_total, prompt, prompt_len * sizeof(uint32_t));
        seq_len[b] = prompt_len;
        score[b] = 0.0;
    }

    size_t cur = 0;      /* current beam half */
    for (size_t step = 0; step < cfg->max_new; step++) {
        size_t other = cur == 0 ? B : 0;

        /* Top-B candidates over all active beams (EOS goes to the finished
         * list and is skipped for the active beams). */
        int32_t pick_b[256];
        uint32_t pick_v[256];
        double pick_s[256];
        size_t npick = 0;
        if (B > 256) goto out;
        unsigned char* used = (unsigned char*)calloc(B * V, 1);
        if (!used) { lancius_set_error(LANCIUS_ERROR_OOM); goto out; }
        size_t active = 0;
        for (size_t b = 0; b < B; b++) if (seq_len[b] > 0) active++;
        size_t want = B < active * V ? B : active * V;
        int exhausted = 0;
        for (size_t it = 0; it < want && !exhausted; it++) {
            double best = -INFINITY;
            size_t bb = 0, bv = 0;
            int found = 0;
            for (size_t b = 0; b < B; b++) {
                if (seq_len[b] == 0) continue;
                const double* row = logits + (cur + b) * V;
                double m = row[0];
                for (size_t v = 1; v < V; v++) if (row[v] > m) m = row[v];
                double sum = 0.0;
                for (size_t v = 0; v < V; v++) sum += exp((row[v] - m) * inv_t);
                if (!(sum > 0.0) || !isfinite(sum) || !isfinite(m)) { free(used); lancius_set_error(LANCIUS_ERROR_NUMERICAL); goto out; }
                for (size_t v = 0; v < V; v++) {
                    if (used[b * V + v]) continue;
                    double lp = ((row[v] - m) * inv_t) - log(sum);
                    double cs = score[b] + lp;
                    if (!found || cs > best) { best = cs; bb = b; bv = v; found = 1; }
                }
            }
            if (!found) { exhausted = 1; break; }
            used[bb * V + bv] = 1;
            if (cfg->has_eos && bv == cfg->eos_token) {
                /* keep the best B finished hypotheses by score */
                size_t worst = 0;
                for (size_t f = 1; f < nfin; f++) if (fin_score[f] < fin_score[worst]) worst = f;
                if (nfin < B || best > fin_score[worst]) {
                    size_t at = nfin < B ? nfin : worst;
                    memcpy(fin_seq + at * max_total, seq + bb * max_total, seq_len[bb] * sizeof(uint32_t));
                    fin_seq[at * max_total + seq_len[bb]] = bv;
                    fin_len[at] = seq_len[bb] + 1;
                    fin_score[at] = best;
                    if (nfin < B) nfin++;
                }
                continue;
            }
            pick_b[npick] = (int32_t)bb;
            pick_v[npick] = bv;
            pick_s[npick] = best;
            npick++;
        }
        free(used);
        if (npick == 0) break;

        /* Branch: copy each parent's cache into the next half and extend. */
        for (size_t i = 0; i < npick; i++) {
            size_t pb = (size_t)pick_b[i];
            if (lancius_decode_session_copy_slot(s, other + i, cur + pb) != 0) goto out;
            memcpy(seq + i * max_total, seq + pb * max_total, seq_len[pb] * sizeof(uint32_t));
            seq[i * max_total + seq_len[pb]] = pick_v[i];
            seq_len[i] = seq_len[pb] + 1;
            score[i] = pick_s[i];
        }
        for (size_t i = npick; i < B; i++) seq_len[i] = 0;

        /* Feed the chosen tokens for the next step; the old half is reset. */
        for (size_t b = 0; b < 2 * B; b++) {
            if (b >= other && b < other + npick) {
                tok[b] = seq[(b - other) * max_total + seq_len[b - other] - 1];
                pos[b] = seq_len[b - other] - 1;
            } else {
                if (lancius_decode_session_reset_at(s, b) != 0) goto out;
                tok[b] = 0;
                pos[b] = 0;
            }
        }
        if (lancius_decode_session_step_batched(s, tok, pos, logits) != 0) goto out;
        cur = other;
    }

    /* Pick among the finished and still-active hypotheses: by raw LM score,
     * or by the value callback when one is given (verifier-guided search). */
    {
        int have = 0;
        double best_rank = -INFINITY;
        double best_lm = 0.0;
        uint32_t* best_seq = NULL;
        size_t best_len = 0;
        for (int pass = 0; pass < 2; pass++) {
            size_t count = pass == 0 ? nfin : B;
            for (size_t i = 0; i < count; i++) {
                uint32_t* cand_seq;
                size_t cand_len;
                double cand_lm;
                if (pass == 0) {
                    cand_seq = fin_seq + i * max_total;
                    cand_len = fin_len[i];
                    cand_lm = fin_score[i];
                } else {
                    if (seq_len[i] == 0) continue;
                    cand_seq = seq + i * max_total;
                    cand_len = seq_len[i];
                    cand_lm = score[i];
                }
                double rank = cand_lm;
                if (value) {
                    if (value(value_ctx, cand_seq, cand_len, &rank) != 0) goto out;
                    if (!isfinite(rank)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); goto out; }
                }
                if (!have || rank > best_rank) {
                    have = 1;
                    best_rank = rank;
                    best_lm = cand_lm;
                    best_seq = cand_seq;
                    best_len = cand_len;
                }
            }
        }
        if (!have) { lancius_set_error(LANCIUS_ERROR_INTERNAL); goto out; }
        memcpy(out_tokens, best_seq, best_len * sizeof(uint32_t));
        *out_len = best_len;
        if (best_logprob) *best_logprob = best_lm;
        if (best_value) *best_value = best_rank;
        rc = 0;
    }

out:
    free(seq); free(seq_len); free(score); free(fin_seq); free(fin_len); free(fin_score);
    free(tok); free(pos); free(logits);
    return rc;
}

int lancius_generate_beam(lancius_decode_session* s,
                          const uint32_t* prompt, size_t prompt_len,
                          const lancius_beam_config_t* cfg,
                          uint32_t* out_tokens, size_t out_cap, size_t* out_len,
                          double* best_logprob) {
    return beam_core(s, prompt, prompt_len, cfg, NULL, NULL, out_tokens, out_cap, out_len,
                     best_logprob, NULL);
}

int lancius_generate_beam_ranked(lancius_decode_session* s,
                                 const uint32_t* prompt, size_t prompt_len,
                                 const lancius_beam_config_t* cfg,
                                 lancius_score_fn value, void* value_ctx,
                                 uint32_t* out_tokens, size_t out_cap, size_t* out_len,
                                 double* best_logprob, double* best_value) {
    if (!value) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    return beam_core(s, prompt, prompt_len, cfg, value, value_ctx, out_tokens, out_cap, out_len,
                     best_logprob, best_value);
}

/* ---------------- MCTS ---------------- */

typedef struct {
    int32_t parent;
    int32_t children[64];
    uint32_t token;
    uint32_t depth;
    uint32_t n_children;
    uint32_t visits;
    double value_sum;
    double prior;
} mcts_node;

/* Feed `path` into slot 0 (other slots get pads) and leave its logits in
 * `logits_out` ([batch * vocab]). */
static int mcts_forward_path(lancius_decode_session* s, const uint32_t* path,
                             size_t path_len, uint32_t* tok, size_t* pos,
                             double* logits_out) {
    if (lancius_decode_session_reset(s) != 0) return -1;
    for (size_t t = 0; t < path_len; t++) {
        for (size_t b = 0; b < s->batch; b++) {
            tok[b] = b == 0 ? path[t] : 0;
            pos[b] = b == 0 ? t : 0;
        }
        if (lancius_decode_session_step_batched(s, tok, pos, logits_out) != 0) return -1;
    }
    return 0;
}

int lancius_generate_mcts(lancius_decode_session* s,
                          const uint32_t* prompt, size_t prompt_len,
                          const lancius_mcts_config_t* cfg,
                          lancius_score_fn value, void* value_ctx,
                          uint32_t* out_tokens, size_t out_cap, size_t* out_len,
                          double* best_value) {
    if (!s || !prompt || !cfg || !value || !out_tokens || !out_len) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1;
    }
    if (cfg->simulations == 0 || cfg->max_children == 0 || cfg->max_children > 64 ||
        cfg->max_nodes < 1 + cfg->max_children || cfg->max_new == 0) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1;
    }
    if (prompt_len == 0 || prompt_len > s->max_seq || cfg->max_new > s->max_seq - prompt_len) {
        lancius_set_error(LANCIUS_ERROR_LIMIT); return -1;
    }
    if (out_cap < prompt_len + cfg->max_new) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (!(cfg->c_puct >= 0.0) || !isfinite(cfg->c_puct)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    const size_t V = s->vocab;
    const size_t max_total = prompt_len + cfg->max_new;

    mcts_node* nodes = (mcts_node*)calloc(cfg->max_nodes, sizeof(mcts_node));
    uint32_t* path = (uint32_t*)malloc(max_total * sizeof(uint32_t));
    double* lpv = (double*)malloc(V * sizeof(double));
    uint32_t* tok = (uint32_t*)malloc(s->batch * sizeof(uint32_t));
    size_t* pos = (size_t*)malloc(s->batch * sizeof(size_t));
    double* logits = (double*)malloc(s->batch * V * sizeof(double));
    if (!nodes || !path || !lpv || !tok || !pos || !logits) {
        free(nodes); free(path); free(lpv); free(tok); free(pos); free(logits);
        lancius_set_error(LANCIUS_ERROR_OOM); return -1;
    }
    size_t used = 1;
    nodes[0].parent = -1;
    nodes[0].depth = 0;
    int rc = -1;

    for (size_t sim = 0; sim < cfg->simulations; sim++) {
        /* Selection. */
        int32_t node = 0;
        size_t path_len = prompt_len;
        memcpy(path, prompt, prompt_len * sizeof(uint32_t));
        for (;;) {
            mcts_node* nd = &nodes[node];
            int terminal = (nd->depth >= cfg->max_new) ||
                           (cfg->has_eos && path_len > prompt_len && path[path_len - 1] == cfg->eos_token);
            if (terminal || nd->n_children < cfg->max_children || nd->n_children == 0) break;
            int32_t pick = -1;
            double best = -INFINITY;
            for (uint32_t c = 0; c < nd->n_children; c++) {
                mcts_node* ch = &nodes[nd->children[c]];
                double q = ch->visits ? ch->value_sum / (double)ch->visits : 0.0;
                double u = cfg->c_puct * ch->prior * sqrt((double)nd->visits) / (1.0 + (double)ch->visits);
                if (q + u > best) { best = q + u; pick = (int32_t)nd->children[c]; }
            }
            if (pick < 0) break;
            node = pick;
            path[path_len++] = nodes[node].token;
        }

        double v = 0.0;
        mcts_node* nd = &nodes[node];
        int terminal = (nd->depth >= cfg->max_new) ||
                       (cfg->has_eos && path_len > prompt_len && path[path_len - 1] == cfg->eos_token);
        if (terminal) {
            if (value(value_ctx, path, path_len, &v) != 0) goto out;
            if (!isfinite(v)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); goto out; }
            for (int32_t n = node; n != -1; n = nodes[n].parent) {
                nodes[n].visits++;
                nodes[n].value_sum += v;
            }
            continue;
        }

        if (mcts_forward_path(s, path, path_len, tok, pos, logits) != 0) goto out;
        double m = logits[0];
        for (size_t t = 1; t < V; t++) if (logits[t] > m) m = logits[t];
        double sum = 0.0;
        for (size_t t = 0; t < V; t++) sum += exp(logits[t] - m);
        if (!(sum > 0.0) || !isfinite(sum) || !isfinite(m)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); goto out; }
        for (size_t t = 0; t < V; t++) lpv[t] = (logits[t] - m) - log(sum);

        /* Expansion: highest-prior token that is not a child yet. */
        int32_t best_tok = -1;
        double best_lp = -INFINITY;
        for (size_t t = 0; t < V; t++) {
            int is_child = 0;
            for (uint32_t c = 0; c < nd->n_children; c++)
                if (nodes[nd->children[c]].token == (uint32_t)t) { is_child = 1; break; }
            if (is_child) continue;
            if (lpv[t] > best_lp) { best_lp = lpv[t]; best_tok = (int32_t)t; }
        }
        if (best_tok < 0 || used >= cfg->max_nodes) {
            /* Nothing to expand: evaluate the leaf itself. */
            if (value(value_ctx, path, path_len, &v) != 0) goto out;
            if (!isfinite(v)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); goto out; }
            for (int32_t n = node; n != -1; n = nodes[n].parent) {
                nodes[n].visits++;
                nodes[n].value_sum += v;
            }
            continue;
        }

        int32_t child = (int32_t)used++;
        mcts_node* ch = &nodes[child];
        ch->parent = node;
        ch->token = (uint32_t)best_tok;
        ch->depth = nd->depth + 1;
        ch->prior = exp(best_lp);
        nd->children[nd->n_children++] = child;
        path[path_len++] = (uint32_t)best_tok;

        if (value(value_ctx, path, path_len, &v) != 0) goto out;
        if (!isfinite(v)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); goto out; }
        for (int32_t n = child; n != -1; n = nodes[n].parent) {
            nodes[n].visits++;
            nodes[n].value_sum += v;
        }
    }

    /* Most-visited path from the root. */
    {
        size_t path_len = prompt_len;
        memcpy(path, prompt, prompt_len * sizeof(uint32_t));
        int32_t node = 0;
        for (;;) {
            mcts_node* nd = &nodes[node];
            int32_t pick = -1;
            uint32_t best_visits = 0;
            double best_q = -INFINITY;
            for (uint32_t c = 0; c < nd->n_children; c++) {
                mcts_node* ch = &nodes[nd->children[c]];
                double q = ch->visits ? ch->value_sum / (double)ch->visits : -INFINITY;
                if (ch->visits > best_visits || (ch->visits == best_visits && q > best_q)) {
                    best_visits = ch->visits;
                    best_q = q;
                    pick = (int32_t)nd->children[c];
                }
            }
            if (pick < 0) break;
            node = pick;
            path[path_len++] = nodes[node].token;
        }
        memcpy(out_tokens, path, path_len * sizeof(uint32_t));
        *out_len = path_len;
        if (best_value) {
            mcts_node* nd = &nodes[node];
            *best_value = nd->visits ? nd->value_sum / (double)nd->visits : 0.0;
        }
        rc = 0;
    }

out:
    free(nodes); free(path); free(lpv); free(tok); free(pos); free(logits);
    return rc;
}
