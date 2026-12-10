/**
 * @file lancius_autodiff.h
 * @brief Symbolic Auto-Diff: Generates exact backward pass vector-Jacobian products (VJPs) on the SSA graph.
 */
#ifndef Lancius_LANCIUS_AUTODIFF_H
#define Lancius_LANCIUS_AUTODIFF_H
#include "lancius/lancius_ir.h"
typedef struct {
    lancius_graph* graph;
    lancius_node* loss_node;
    lancius_node** grad_nodes;
    uint32_t max_id;
} lancius_training_graph;

lancius_training_graph* lancius_ir_autodiff(lancius_graph* fwd_g, lancius_node* loss_node);
void lancius_training_graph_destroy(lancius_training_graph* tg);

/*
 * Mixed-precision autodiff: build the ordinary backward graph, then store its
 * intermediates as `activation_dtype` (FP32 halves activation memory). The
 * loss node and every harvested gradient node stay FP64, so callers read them
 * as doubles and no loss scaling is needed (compute is still FP64).
 * LANCIUS_DTYPE_FP64 is the same as lancius_ir_autodiff.
 */
lancius_training_graph* lancius_ir_autodiff_mixed(lancius_graph* fwd_g, lancius_node* loss_node,
                                                 lancius_dtype activation_dtype);
#endif
