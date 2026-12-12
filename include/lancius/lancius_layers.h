/**
 * @file lancius_layers.h
 * @brief Reusable transformer layers built from IR primitives.
 *
 * These are graph builders, not parameter containers: every weight is a
 * caller-supplied node (an INPUT bound to a buffer or the output of another
 * block), so a layer adds no hidden state and trains through the ordinary
 * VJPs. Shapes use the repo's 2-D [tokens, features] convention, and the
 * internal reshapes are inferred, so a layer follows a respecialized
 * sequence length (see lancius_graph_propagate_shapes).
 */
#ifndef LANCIUS_LAYERS_H
#define LANCIUS_LAYERS_H

#include "lancius/lancius_ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Causal multi-head self-attention: x [S,D] -> [S,D].
 * wq/wk/wv/wo are [D,D]; n_heads must divide D.
 */
lancius_node* lancius_layer_mha(lancius_graph* g, const lancius_node* x,
                                const lancius_node* wq, const lancius_node* wk,
                                const lancius_node* wv, const lancius_node* wo,
                                uint32_t n_heads);

/*
 * Cross multi-head attention: x [Tq,D] attends to kv [Sk,D] -> [Tq,D].
 * wq/wk/wv/wo are [D,D]; `mask` may be NULL or [Tq,Sk] additive.
 */
lancius_node* lancius_layer_cross_mha(lancius_graph* g, const lancius_node* x,
                                      const lancius_node* kv,
                                      const lancius_node* wq, const lancius_node* wk,
                                      const lancius_node* wv, const lancius_node* wo,
                                      uint32_t n_heads, const lancius_node* mask);

/*
 * Feed-forward block: x [S,D] -> [S,D] via w1 [D,Hd], activation, w2 [Hd,D].
 * `gelu` 0 selects tanh.
 */
lancius_node* lancius_layer_mlp(lancius_graph* g, const lancius_node* x,
                                const lancius_node* w1, const lancius_node* w2,
                                int gelu);

/*
 * Pre-norm transformer block with residuals:
 *   x + MHA(RMSNorm(x)) then x + MLP(RMSNorm(x)).
 * gamma1/gamma2 are [1,D].
 */
lancius_node* lancius_layer_transformer_block(lancius_graph* g, const lancius_node* x,
                                              const lancius_node* gamma1,
                                              const lancius_node* wq, const lancius_node* wk,
                                              const lancius_node* wv, const lancius_node* wo,
                                              const lancius_node* gamma2,
                                              const lancius_node* w1, const lancius_node* w2,
                                              uint32_t n_heads);

/*
 * Grouped-query attention: x [S,D] -> [S,D] with hq query heads and hkv KV
 * heads. wq is [D, hq*dh], wk/wv are [D, hkv*dh], wo is [hq*dh, D].
 */
lancius_node* lancius_layer_gqa(lancius_graph* g, const lancius_node* x,
                                const lancius_node* wq, const lancius_node* wk,
                                const lancius_node* wv, const lancius_node* wo,
                                uint32_t n_heads_q, uint32_t n_heads_kv);

/*
 * Decoder layer with both attention kinds (pre-norm, residuals):
 *   x + MHA(norm(x)); x2 + CrossMHA(norm(x2), memory); x3 + MLP(norm(x3)).
 * memory is [Sm, D]; `mask` may be NULL or [S, Sm] additive.
 */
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
                                          uint32_t n_heads, const lancius_node* mask);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_LAYERS_H */
