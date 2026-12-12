#include "lancius/lancius_layers.h"
#include "lancius/lancius_error.h"
#include "lancius/lancius_framework.h"
#include <math.h>
#include <stdlib.h>

#include <stdint.h>

/* [S,D] -> [S,H,Dh] with S inferred (Dh = D / H). */
static lancius_node* split_heads(lancius_graph* g, const lancius_node* x, uint32_t heads, size_t dh) {
    return lancius_reshape_infer(g, x, 3, 0, heads, dh, 1);
}

/* [S,H,Dh] -> [S,D]. */
static lancius_node* merge_heads(lancius_graph* g, const lancius_node* x, size_t dim) {
    return lancius_reshape_infer(g, x, 2, 0, dim, 1, 1);
}

lancius_node* lancius_layer_mha(lancius_graph* g, const lancius_node* x,
                                const lancius_node* wq, const lancius_node* wk,
                                const lancius_node* wv, const lancius_node* wo,
                                uint32_t n_heads) {
    if (!g || !x || !wq || !wk || !wv || !wo) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (x->ndim != 2 || n_heads == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return NULL; }
    size_t dim = x->shape[1];
    if (dim == 0 || dim % n_heads != 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL; }
    size_t dh = dim / n_heads;
    lancius_node* q = lancius_matmul(g, x, wq);
    lancius_node* k = lancius_matmul(g, x, wk);
    lancius_node* v = lancius_matmul(g, x, wv);
    lancius_node* q3 = q ? split_heads(g, q, n_heads, dh) : NULL;
    lancius_node* k3 = k ? split_heads(g, k, n_heads, dh) : NULL;
    lancius_node* v3 = v ? split_heads(g, v, n_heads, dh) : NULL;
    lancius_node* att = (q3 && k3 && v3) ? lancius_attention(g, q3, k3, v3) : NULL;
    lancius_node* merged = att ? merge_heads(g, att, dim) : NULL;
    return merged ? lancius_matmul(g, merged, wo) : NULL;
}

lancius_node* lancius_layer_cross_mha(lancius_graph* g, const lancius_node* x,
                                      const lancius_node* kv,
                                      const lancius_node* wq, const lancius_node* wk,
                                      const lancius_node* wv, const lancius_node* wo,
                                      uint32_t n_heads, const lancius_node* mask) {
    if (!g || !x || !kv || !wq || !wk || !wv || !wo) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (x->ndim != 2 || kv->ndim != 2 || n_heads == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return NULL; }
    size_t dim = x->shape[1];
    if (dim == 0 || dim % n_heads != 0 || kv->shape[1] != dim) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL; }
    size_t dh = dim / n_heads;
    lancius_node* q = lancius_matmul(g, x, wq);
    lancius_node* k = lancius_matmul(g, kv, wk);
    lancius_node* v = lancius_matmul(g, kv, wv);
    lancius_node* q3 = q ? split_heads(g, q, n_heads, dh) : NULL;
    lancius_node* k3 = k ? split_heads(g, k, n_heads, dh) : NULL;
    lancius_node* v3 = v ? split_heads(g, v, n_heads, dh) : NULL;
    lancius_node* att = (q3 && k3 && v3) ? lancius_cross_attention_sdpa(g, q3, k3, v3, mask) : NULL;
    lancius_node* merged = att ? merge_heads(g, att, dim) : NULL;
    return merged ? lancius_matmul(g, merged, wo) : NULL;
}

lancius_node* lancius_layer_gqa(lancius_graph* g, const lancius_node* x,
                                const lancius_node* wq, const lancius_node* wk,
                                const lancius_node* wv, const lancius_node* wo,
                                uint32_t n_heads_q, uint32_t n_heads_kv) {
    if (!g || !x || !wq || !wk || !wv || !wo) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (x->ndim != 2 || n_heads_q == 0 || n_heads_kv == 0 || n_heads_q % n_heads_kv != 0) {
        lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return NULL;
    }
    size_t dim = x->shape[1];
    if (dim == 0 || dim % n_heads_q != 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL; }
    size_t dh = dim / n_heads_q;
    size_t dq = n_heads_q * dh, dkv = n_heads_kv * dh;
    lancius_node* q = lancius_matmul(g, x, wq);
    lancius_node* k = lancius_matmul(g, x, wk);
    lancius_node* v = lancius_matmul(g, x, wv);
    lancius_node* q3 = q ? split_heads(g, q, n_heads_q, dh) : NULL;
    lancius_node* k3 = k ? split_heads(g, k, n_heads_kv, dh) : NULL;
    lancius_node* v3 = v ? split_heads(g, v, n_heads_kv, dh) : NULL;
    lancius_node* att = (q3 && k3 && v3) ? lancius_gqa(g, q3, k3, v3, n_heads_q, n_heads_kv) : NULL;
    lancius_node* merged = att ? merge_heads(g, att, dq) : NULL;
    (void)dkv;
    return merged ? lancius_matmul(g, merged, wo) : NULL;
}

lancius_node* lancius_layer_decoder_block(lancius_graph* g, const lancius_node* x,
                                          const lancius_node* memory,
                                          const lancius_node* gamma1,
                                          const lancius_node* wq, const lancius_node* wk,
                                          const lancius_node* wv, const lancius_node* wo,
                                          const lancius_node* gamma2,
                                          const lancius_node* cwq, const lancius_node* cwk,
                                          const lancius_node* cwv, const lancius_node* cwo,
                                          const lancius_node* gamma3,
                                          const lancius_node* w1, const lancius_node* w2,
                                          uint32_t n_heads, const lancius_node* mask) {
    if (!g || !x || !memory || !gamma1 || !gamma2 || !gamma3) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    lancius_node* h1 = lancius_rmsnorm(g, x, gamma1);
    lancius_node* a = h1 ? lancius_layer_mha(g, h1, wq, wk, wv, wo, n_heads) : NULL;
    lancius_node* x1 = a ? lancius_add(g, x, a) : NULL;
    lancius_node* h2 = x1 ? lancius_rmsnorm(g, x1, gamma2) : NULL;
    lancius_node* ca = h2 ? lancius_layer_cross_mha(g, h2, memory, cwq, cwk, cwv, cwo, n_heads, mask) : NULL;
    lancius_node* x2 = ca ? lancius_add(g, x1, ca) : NULL;
    lancius_node* h3 = x2 ? lancius_rmsnorm(g, x2, gamma3) : NULL;
    lancius_node* m = h3 ? lancius_layer_mlp(g, h3, w1, w2, 1) : NULL;
    return m ? lancius_add(g, x2, m) : NULL;
}

lancius_node* lancius_layer_mlp(lancius_graph* g, const lancius_node* x,
                                const lancius_node* w1, const lancius_node* w2,
                                int gelu) {
    if (!g || !x || !w1 || !w2) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (x->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return NULL; }
    lancius_node* h = lancius_matmul(g, x, w1);
    lancius_node* act = h ? (gelu ? lancius_gelu(g, h) : lancius_tanh(g, h)) : NULL;
    return act ? lancius_matmul(g, act, w2) : NULL;
}

lancius_node* lancius_layer_transformer_block(lancius_graph* g, const lancius_node* x,
                                              const lancius_node* gamma1,
                                              const lancius_node* wq, const lancius_node* wk,
                                              const lancius_node* wv, const lancius_node* wo,
                                              const lancius_node* gamma2,
                                              const lancius_node* w1, const lancius_node* w2,
                                              uint32_t n_heads) {
    if (!g || !x || !gamma1 || !gamma2) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    lancius_node* h1 = lancius_rmsnorm(g, x, gamma1);
    lancius_node* a = h1 ? lancius_layer_mha(g, h1, wq, wk, wv, wo, n_heads) : NULL;
    lancius_node* x1 = a ? lancius_add(g, x, a) : NULL;
    lancius_node* h2 = x1 ? lancius_rmsnorm(g, x1, gamma2) : NULL;
    lancius_node* m = h2 ? lancius_layer_mlp(g, h2, w1, w2, 1) : NULL;
    return m ? lancius_add(g, x1, m) : NULL;
}

/* ---------------- parameter-owning layers ---------------- */

struct lancius_layer {
    lancius_module_t* mod; /* owned */
    lancius_layer_config cfg;
};

static int layer_cfg_valid(const lancius_layer_config* cfg) {
    if (!cfg || cfg->d_model == 0) return 0;
    switch (cfg->kind) {
        case LANCIUS_LAYER_RMSNORM: return 1;
        case LANCIUS_LAYER_MLP: return cfg->d_ff > 0;
        case LANCIUS_LAYER_MHA:
        case LANCIUS_LAYER_CROSS_MHA:
            return cfg->n_heads > 0 && cfg->d_model % cfg->n_heads == 0;
        case LANCIUS_LAYER_GQA:
            return cfg->n_heads > 0 && cfg->n_heads_kv > 0 &&
                   cfg->n_heads % cfg->n_heads_kv == 0 && cfg->d_model % cfg->n_heads == 0;
        case LANCIUS_LAYER_TRANSFORMER_BLOCK:
        case LANCIUS_LAYER_DECODER_BLOCK:
            return cfg->n_heads > 0 && cfg->d_model % cfg->n_heads == 0 && cfg->d_ff > 0;
    }
    return 0;
}

static lancius_param_t* mk_param(lancius_layer* l, const char* name, size_t rows, size_t cols,
                                 double scale, int ones, lancius_rng_t* rng) {
    lancius_param_t* p = lancius_module_add_param(l->mod, name, rows * cols, 1);
    if (!p) return NULL;
    for (size_t i = 0; i < p->n; i++) p->data[i] = ones ? 1.0 : 0.0;
    if (!ones && rng) lancius_rng_fill_gauss(rng, p->data, p->n, scale);
    return p;
}

lancius_layer* lancius_layer_create(const char* name, const lancius_layer_config* cfg,
                                    lancius_rng_t* rng) {
    if (!name || !layer_cfg_valid(cfg)) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }
    lancius_layer* l = (lancius_layer*)calloc(1, sizeof(*l));
    if (!l) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    l->cfg = *cfg;
    l->mod = lancius_module_create(name);
    if (!l->mod) { free(l); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }

    const size_t d = cfg->d_model;
    const size_t ff = cfg->d_ff;
    const double ws = sqrt(2.0 / (double)(2 * d));
    const double wf = ff ? sqrt(2.0 / (double)(d + ff)) : ws;
    const uint32_t hq = cfg->n_heads;
    const uint32_t hkv = cfg->n_heads_kv;
    const size_t dh = hq ? d / hq : 0;
    const size_t dkv = (size_t)hkv * dh;
    lancius_param_t* p = NULL;
    int ok = 1;

    switch (cfg->kind) {
        case LANCIUS_LAYER_RMSNORM:
            ok = mk_param(l, "g", 1, d, 0.0, 1, rng) != NULL;
            break;
        case LANCIUS_LAYER_MHA:
        case LANCIUS_LAYER_CROSS_MHA:
            ok = mk_param(l, "wq", d, d, ws, 0, rng) && mk_param(l, "wk", d, d, ws, 0, rng) &&
                 mk_param(l, "wv", d, d, ws, 0, rng) && mk_param(l, "wo", d, d, ws, 0, rng);
            break;
        case LANCIUS_LAYER_GQA:
            ok = mk_param(l, "wq", d, d, ws, 0, rng) &&
                 mk_param(l, "wk", d, dkv, ws, 0, rng) &&
                 mk_param(l, "wv", d, dkv, ws, 0, rng) &&
                 mk_param(l, "wo", d, d, ws, 0, rng);
            break;
        case LANCIUS_LAYER_MLP:
            ok = mk_param(l, "w1", d, ff, wf, 0, rng) && mk_param(l, "w2", ff, d, wf, 0, rng);
            break;
        case LANCIUS_LAYER_TRANSFORMER_BLOCK:
            ok = mk_param(l, "n1.g", 1, d, 0.0, 1, rng) &&
                 mk_param(l, "wq", d, d, ws, 0, rng) && mk_param(l, "wk", d, d, ws, 0, rng) &&
                 mk_param(l, "wv", d, d, ws, 0, rng) && mk_param(l, "wo", d, d, ws, 0, rng) &&
                 mk_param(l, "n2.g", 1, d, 0.0, 1, rng) &&
                 mk_param(l, "w1", d, ff, wf, 0, rng) && mk_param(l, "w2", ff, d, wf, 0, rng);
            break;
        case LANCIUS_LAYER_DECODER_BLOCK:
            ok = mk_param(l, "n1.g", 1, d, 0.0, 1, rng) &&
                 mk_param(l, "wq", d, d, ws, 0, rng) && mk_param(l, "wk", d, d, ws, 0, rng) &&
                 mk_param(l, "wv", d, d, ws, 0, rng) && mk_param(l, "wo", d, d, ws, 0, rng) &&
                 mk_param(l, "n2.g", 1, d, 0.0, 1, rng) &&
                 mk_param(l, "cwq", d, d, ws, 0, rng) && mk_param(l, "cwk", d, d, ws, 0, rng) &&
                 mk_param(l, "cwv", d, d, ws, 0, rng) && mk_param(l, "cwo", d, d, ws, 0, rng) &&
                 mk_param(l, "n3.g", 1, d, 0.0, 1, rng) &&
                 mk_param(l, "w1", d, ff, wf, 0, rng) && mk_param(l, "w2", ff, d, wf, 0, rng);
            break;
    }
    (void)p;
    if (!ok) {
        lancius_layer_destroy(l);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return NULL;
    }
    return l;
}

void lancius_layer_destroy(lancius_layer* layer) {
    if (!layer) return;
    lancius_module_destroy(layer->mod);
    free(layer);
}

lancius_module_t* lancius_layer_module(const lancius_layer* layer) {
    return layer ? layer->mod : NULL;
}

lancius_layer_kind lancius_layer_kind_of(const lancius_layer* layer) {
    return layer ? layer->cfg.kind : LANCIUS_LAYER_RMSNORM;
}

size_t lancius_layer_num_params(const lancius_layer* layer) {
    if (!layer) return 0;
    size_t total = 0;
    for (size_t i = 0; i < layer->mod->nparams; i++) total += layer->mod->params[i].n;
    return total;
}

static lancius_node* bind_weight(lancius_graph* g, lancius_module_t* mod, const char* name,
                                 size_t rows, size_t cols) {
    lancius_param_t* p = lancius_module_find_param(mod, name);
    if (!p || p->n != rows * cols) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL; }
    lancius_node* n = lancius_input(g, rows, cols);
    if (n) lancius_node_bind_external(n, p->data);
    return n;
}

lancius_node* lancius_layer_forward(lancius_layer* l, lancius_graph* g, const lancius_node* x) {
    if (!l || !g || !x) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    const lancius_layer_config* cfg = &l->cfg;
    const size_t d = cfg->d_model;
    const uint32_t h = cfg->n_heads;
    switch (cfg->kind) {
        case LANCIUS_LAYER_RMSNORM: {
            lancius_node* gm = bind_weight(g, l->mod, "g", 1, d);
            return gm ? lancius_rmsnorm(g, x, gm) : NULL;
        }
        case LANCIUS_LAYER_MHA: {
            lancius_node* wq = bind_weight(g, l->mod, "wq", d, d);
            lancius_node* wk = bind_weight(g, l->mod, "wk", d, d);
            lancius_node* wv = bind_weight(g, l->mod, "wv", d, d);
            lancius_node* wo = bind_weight(g, l->mod, "wo", d, d);
            return (wq && wk && wv && wo) ? lancius_layer_mha(g, x, wq, wk, wv, wo, h) : NULL;
        }
        case LANCIUS_LAYER_GQA: {
            size_t dh = d / h;
            size_t dkv = (size_t)cfg->n_heads_kv * dh;
            lancius_node* wq = bind_weight(g, l->mod, "wq", d, d);
            lancius_node* wk = bind_weight(g, l->mod, "wk", d, dkv);
            lancius_node* wv = bind_weight(g, l->mod, "wv", d, dkv);
            lancius_node* wo = bind_weight(g, l->mod, "wo", d, d);
            return (wq && wk && wv && wo)
                ? lancius_layer_gqa(g, x, wq, wk, wv, wo, h, cfg->n_heads_kv) : NULL;
        }
        case LANCIUS_LAYER_MLP: {
            lancius_node* w1 = bind_weight(g, l->mod, "w1", d, cfg->d_ff);
            lancius_node* w2 = bind_weight(g, l->mod, "w2", cfg->d_ff, d);
            return (w1 && w2) ? lancius_layer_mlp(g, x, w1, w2, cfg->gelu) : NULL;
        }
        case LANCIUS_LAYER_TRANSFORMER_BLOCK: {
            lancius_node* g1 = bind_weight(g, l->mod, "n1.g", 1, d);
            lancius_node* wq = bind_weight(g, l->mod, "wq", d, d);
            lancius_node* wk = bind_weight(g, l->mod, "wk", d, d);
            lancius_node* wv = bind_weight(g, l->mod, "wv", d, d);
            lancius_node* wo = bind_weight(g, l->mod, "wo", d, d);
            lancius_node* g2 = bind_weight(g, l->mod, "n2.g", 1, d);
            lancius_node* w1 = bind_weight(g, l->mod, "w1", d, cfg->d_ff);
            lancius_node* w2 = bind_weight(g, l->mod, "w2", cfg->d_ff, d);
            if (!g1 || !wq || !wk || !wv || !wo || !g2 || !w1 || !w2) return NULL;
            return lancius_layer_transformer_block(g, x, g1, wq, wk, wv, wo, g2, w1, w2, h);
        }
        default:
            lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
            return NULL;
    }
}

lancius_node* lancius_layer_forward_cond(lancius_layer* l, lancius_graph* g,
                                         const lancius_node* x, const lancius_node* memory,
                                         const lancius_node* mask) {
    if (!l || !g || !x || !memory) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    const lancius_layer_config* cfg = &l->cfg;
    const size_t d = cfg->d_model;
    const uint32_t h = cfg->n_heads;
    switch (cfg->kind) {
        case LANCIUS_LAYER_CROSS_MHA: {
            lancius_node* wq = bind_weight(g, l->mod, "wq", d, d);
            lancius_node* wk = bind_weight(g, l->mod, "wk", d, d);
            lancius_node* wv = bind_weight(g, l->mod, "wv", d, d);
            lancius_node* wo = bind_weight(g, l->mod, "wo", d, d);
            return (wq && wk && wv && wo)
                ? lancius_layer_cross_mha(g, x, memory, wq, wk, wv, wo, h, mask) : NULL;
        }
        case LANCIUS_LAYER_DECODER_BLOCK: {
            lancius_node* g1 = bind_weight(g, l->mod, "n1.g", 1, d);
            lancius_node* wq = bind_weight(g, l->mod, "wq", d, d);
            lancius_node* wk = bind_weight(g, l->mod, "wk", d, d);
            lancius_node* wv = bind_weight(g, l->mod, "wv", d, d);
            lancius_node* wo = bind_weight(g, l->mod, "wo", d, d);
            lancius_node* g2 = bind_weight(g, l->mod, "n2.g", 1, d);
            lancius_node* cwq = bind_weight(g, l->mod, "cwq", d, d);
            lancius_node* cwk = bind_weight(g, l->mod, "cwk", d, d);
            lancius_node* cwv = bind_weight(g, l->mod, "cwv", d, d);
            lancius_node* cwo = bind_weight(g, l->mod, "cwo", d, d);
            lancius_node* g3 = bind_weight(g, l->mod, "n3.g", 1, d);
            lancius_node* w1 = bind_weight(g, l->mod, "w1", d, cfg->d_ff);
            lancius_node* w2 = bind_weight(g, l->mod, "w2", cfg->d_ff, d);
            if (!g1 || !wq || !wk || !wv || !wo || !g2 || !cwq || !cwk || !cwv || !cwo ||
                !g3 || !w1 || !w2) return NULL;
            return lancius_layer_decoder_block(g, x, memory, g1, wq, wk, wv, wo, g2,
                                               cwq, cwk, cwv, cwo, g3, w1, w2, h, mask);
        }
        default:
            lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
            return NULL;
    }
}
