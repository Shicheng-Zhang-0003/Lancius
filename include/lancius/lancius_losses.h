/**
 * @file lancius_losses.h
 * @brief Loss builders for judge ("recognition") models, composed from
 *        differentiable primitives.
 *
 * These are graph builders, not new opcodes: every node is an existing op
 * with an exact VJP, so the losses train through the normal autodiff path
 * and serialize like any other graph.
 */
#ifndef LANCIUS_LOSSES_H
#define LANCIUS_LOSSES_H

#include "lancius/lancius_ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Binary cross-entropy with logits, mean over all elements:
 *
 *   mean( max(x,0) - x*y + log(1 + exp(-|x|)) )
 *
 * The max/abs form is numerically stable for large |x| (no exp overflow).
 * `logits` and `targets` must have identical shapes; targets are typically
 * 0/1 but soft targets in [0,1] are mathematically valid.
 * Returns a [1,1] scalar node, or NULL with a thread-local error.
 */
lancius_node* lancius_bce_with_logits(lancius_graph* g,
                                      const lancius_node* logits,
                                      const lancius_node* targets);

/*
 * Pairwise margin ranking loss, mean over elements:
 *
 *   mean( relu(margin - (positive - negative)) )
 *
 * Use it to train a judge that must score a correct candidate above a wrong
 * one. Shapes must match elementwise; a scalar margin is broadcast.
 * Returns a [1,1] scalar node, or NULL with a thread-local error.
 */
lancius_node* lancius_margin_ranking(lancius_graph* g,
                                     const lancius_node* positive,
                                     const lancius_node* negative,
                                     double margin);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_LOSSES_H */
