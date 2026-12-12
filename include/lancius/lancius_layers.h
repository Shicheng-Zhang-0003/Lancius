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
#include "lancius/lancius_framework.h"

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

/*
 * Parameter-owning layers.
 *
 * The builders above are pure graph functions: the caller owns every weight.
 * A lancius_layer_t wraps one of them together with an owned module subtree
 * holding its parameters, so a model is a stack of layers that can be
 * initialized, optimized, checkpointed and rebuilt without the caller
 * tracking weight nodes by hand.
 */
typedef struct lancius_layer lancius_layer;

typedef enum {
    LANCIUS_LAYER_RMSNORM = 0,   /* g [1,d]                       */
    LANCIUS_LAYER_MHA,           /* wq/wk/wv/wo [d,d]              */
    LANCIUS_LAYER_GQA,           /* wq [d,hq*dh], wk/wv [d,hkv*dh], wo [hq*dh,d] */
    LANCIUS_LAYER_MLP,           /* w1 [d,ff], w2 [ff,d]           */
    LANCIUS_LAYER_TRANSFORMER_BLOCK, /* n1.g + MHA + n2.g + MLP    */
    LANCIUS_LAYER_CROSS_MHA,     /* wq/wk/wv/wo [d,d] over memory  */
    LANCIUS_LAYER_DECODER_BLOCK  /* n1.g + MHA + n2.g + cross + n3.g + MLP */
} lancius_layer_kind;

typedef struct {
    lancius_layer_kind kind;
    size_t d_model;
    size_t d_ff;       /* MLP / blocks */
    uint32_t n_heads;  /* MHA / blocks / cross */
    uint32_t n_heads_kv; /* GQA only */
    int gelu;          /* MLP activation: 0 tanh, 1 gelu */
} lancius_layer_config;

/*
 * Create a layer with its own module subtree and parameters. With `rng` the
 * weights are initialized (Gaussian for matrices, ones for norms);
 * otherwise they stay zero and the caller initializes them.
 */
lancius_layer* lancius_layer_create(const char* name, const lancius_layer_config* cfg,
                                    lancius_rng_t* rng);
void lancius_layer_destroy(lancius_layer* layer);

/* Borrowed: the layer keeps ownership. Attach it to a model tree if you want
 * one root for the optimizer/checkpoint, but do not destroy it twice. */
lancius_module_t* lancius_layer_module(const lancius_layer* layer);
lancius_layer_kind lancius_layer_kind_of(const lancius_layer* layer);
size_t lancius_layer_num_params(const lancius_layer* layer);

/* Build this layer's slice of `g` over x [S,d]. */
lancius_node* lancius_layer_forward(lancius_layer* layer, lancius_graph* g, const lancius_node* x);
/* Conditional layers (cross attention / decoder block): x [Tq,d] attends to
 * memory [Sm,d]; `mask` may be NULL or [Tq,Sm] additive. */
lancius_node* lancius_layer_forward_cond(lancius_layer* layer, lancius_graph* g,
                                         const lancius_node* x, const lancius_node* memory,
                                         const lancius_node* mask);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_LAYERS_H */
