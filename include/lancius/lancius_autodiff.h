/**
 * @file lancius_autodiff.h
 * @brief Symbolic Auto-Diff: Generates exact backward pass vector-Jacobian products (VJPs) on the SSA graph.
 */
#ifndef Lancius_LANCIUS_AUTODIFF_H
#define Lancius_LANCIUS_AUTODIFF_H
#include "lancius/lancius_ir.h"
#include "lancius/lancius_scheduler.h"
/* Post-backward gradient hook: called once per non-NULL gradient node (in
 * forward-id order) with the node's mutable gradient buffer. Return 0 to
 * continue or nonzero to abort the hook pass with an error. Hooks run after
 * the backward schedule has executed, so they inspect/clip the harvested
 * gradients rather than intercepting them mid-propagation. */
typedef int (*lancius_grad_hook_fn)(void* ctx, uint32_t fwd_id, double* grad, size_t n);

typedef struct {
    lancius_graph* graph;
    lancius_node* loss_node;
    lancius_node** grad_nodes;
    /* Forward node id -> its clone in `graph` (NULL for nodes the backward
     * pass does not clone). Used to locate second-order gradients. */
    lancius_node** fwd_clones;
    uint32_t max_id;
    /* Registered gradient hooks (see lancius_training_graph_add_grad_hook). */
    lancius_grad_hook_fn hook_fn[8];
    void* hook_ctx[8];
    size_t n_hooks;
} lancius_training_graph;

lancius_training_graph* lancius_ir_autodiff(lancius_graph* fwd_g, lancius_node* loss_node);
void lancius_training_graph_destroy(lancius_training_graph* tg);

/*
 * Gradient checkpointing: same graph and same exact gradients, but forward
 * activations are stored only at segment boundaries (every segment_size
 * forward nodes); each segment is recomputed just before its VJPs run. The
 * memory planner then reuses buffers across segments, trading ~2x forward
 * compute for O(segments + segment_size) activation memory instead of
 * O(depth). segment_size 0 is the ordinary autodiff.
 */
lancius_training_graph* lancius_ir_autodiff_checkpointed(lancius_graph* fwd_g, lancius_node* loss_node,
                                                        size_t segment_size);

/*
 * Mixed-precision autodiff: build the ordinary backward graph, then store its
 * intermediates as `activation_dtype` (FP32 halves activation memory). The
 * loss node and every harvested gradient node stay FP64, so callers read them
 * as doubles and no loss scaling is needed (compute is still FP64).
 * LANCIUS_DTYPE_FP64 is the same as lancius_ir_autodiff.
 */
lancius_training_graph* lancius_ir_autodiff_mixed(lancius_graph* fwd_g, lancius_node* loss_node,
                                                 lancius_dtype activation_dtype);

/*
 * Higher-order gradients: the backward graph is itself a differentiable graph
 * built from ordinary forward ops, so differentiating a gradient node again
 * gives second-order derivatives (Hessian-vector products, penalty terms,
 * gradient-of-gradient meta-objectives).
 *
 *   lancius_training_graph* t1 = lancius_ir_autodiff(g, loss);
 *   ... execute t1, grad = t1->grad_nodes[x->id] ...
 *   lancius_training_graph* t2 = lancius_ir_autodiff_grad(t1, grad);
 *   ... execute t2, g2 = lancius_second_grad(t2, t1, x->id) ...
 */
/*
 * Seeded autodiff: the backward starts from `seed_buffer` (same element count
 * as the loss node) instead of the constant 1. With a one-hot seed, the
 * backward yields that sample's gradient; lancius_per_sample_grads loops it.
 */
lancius_training_graph* lancius_ir_autodiff_seeded(lancius_graph* fwd_g, lancius_node* loss_node,
                                                  double* seed_buffer);

/*
 * Per-sample gradients (the practical core of vmap for parameters): runs the
 * seeded backward `batch` times, once per row with a one-hot seed, and writes
 * `batch` copies of `param`'s gradient into out [batch, param elements].
 * `seed_buffer` must be the buffer given to lancius_ir_autodiff_seeded and
 * hold `batch` entries (loss rows == batch).
 */
int lancius_per_sample_grads(lancius_training_graph* tg, lancius_node* param,
                             lancius_schedule* bwd, lancius_arena* ar,
                             double* seed_buffer, size_t batch, double* out);

lancius_training_graph* lancius_ir_autodiff_grad(lancius_training_graph* tg, lancius_node* grad_node);

/*
 * Register a post-backward gradient hook (up to 8, run in registration
 * order). Call lancius_training_graph_apply_grad_hooks after the backward
 * schedule executed; it returns 0, or -1 when a hook aborted.
 */
int lancius_training_graph_add_grad_hook(lancius_training_graph* tg,
                                         lancius_grad_hook_fn fn, void* ctx);
int lancius_training_graph_apply_grad_hooks(lancius_training_graph* tg);
/* The second-order gradient node for forward input `fwd_id` (NULL when the
 * node was not cloned or has no gradient). */
lancius_node* lancius_second_grad(lancius_training_graph* outer,
                                 const lancius_training_graph* inner,
                                 uint32_t fwd_id);
#endif
