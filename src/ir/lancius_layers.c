#include "lancius/lancius_layers.h"
#include "lancius/lancius_error.h"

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
