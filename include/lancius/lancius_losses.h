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

/*
 * Advantage-weighted policy objective (GRPO/PPO-style), mean over rows:
 *
 *   mean_r( advantage[r] * nll[r] )   with ignored rows contributing 0
 *
 * `logits` is [R,V], `ids` is [R,1] (integer ids or ignore_index), and
 * `advantages` is [R,1] (a group-normalized reward, a margin, or any
 * per-sequence weight). The gradient is
 * advantage[r] * (softmax - onehot) / R, so no separate RL engine is needed.
 */
lancius_node* lancius_advantage_ce(lancius_graph* g,
                                  const lancius_node* logits,
                                  const lancius_node* ids,
                                  const lancius_node* advantages,
                                  double ignore_index);

/*
 * Per-row KL divergence between two categorical distributions given as
 * logits, [R,1] rows:
 *
 *   KL(p || q) = sum_v softmax(p)_v * (log softmax(p)_v - log softmax(q)_v)
 *
 * Use it as the reference-model term of a policy objective:
 * loss = advantage_ce(...) + beta * mean(KL(policy || reference)).
 * log p and log q come from a stable log-softmax over the row, so the row
 * is finite for every finite logit pair (a probability that underflows to 0
 * multiplies a finite log-probability: 0 * finite = 0).
 */
lancius_node* lancius_kl_rows(lancius_graph* g,
                              const lancius_node* logits_p,
                              const lancius_node* logits_q);

/*
 * GRPO objective, mean over rows:
 *   advantage_ce(logits, ids, advantages) + beta * mean_r KL(policy || ref)
 * `ref_logits` is the frozen reference model's [R,V] output on the same ids;
 * beta 0 drops the reference term.
 */
lancius_node* lancius_grpo_loss(lancius_graph* g,
                                const lancius_node* logits,
                                const lancius_node* ids,
                                const lancius_node* advantages,
                                const lancius_node* ref_logits,
                                double beta,
                                double ignore_index);

/*
 * PPO clipped surrogate, mean over rows:
 *   -mean_r( min(ratio_r * A_r, clip(ratio_r, 1-eps, 1+eps) * A_r) )
 * with ratio_r = exp(old_nll_r - nll_r) (old_nll is [R,1], the behavior
 * policy's NLL of the sampled tokens). One update epoch; iterate externally.
 */
lancius_node* lancius_ppo_loss(lancius_graph* g,
                               const lancius_node* logits,
                               const lancius_node* ids,
                               const lancius_node* old_nll,
                               const lancius_node* advantages,
                               double clip_eps,
                               double ignore_index);

/*
 * DPO pairwise preference loss, mean over rows:
 *   -log sigmoid( beta * ((lp_c - lp_r) - (lp_ref_c - lp_ref_r)) )
 * where lp = -per-row NLL. Chosen and rejected sequences share their ids
 * tensors with their reference counterparts.
 */
lancius_node* lancius_dpo_loss(lancius_graph* g,
                               const lancius_node* policy_chosen_logits,
                               const lancius_node* policy_rejected_logits,
                               const lancius_node* ref_chosen_logits,
                               const lancius_node* ref_rejected_logits,
                               const lancius_node* chosen_ids,
                               const lancius_node* rejected_ids,
                               double beta,
                               double ignore_index);

/*
 * Generalized advantage estimation (host-side, no graph):
 *
 *   delta_t     = rewards[t] + gamma * values[t+1] - values[t]
 *   advantages[t] = delta_t + gamma * lambda * advantages[t+1]
 *   returns[t]  = advantages[t] + values[t]
 *
 * values has n entries; values[n] is the bootstrap and is taken as 0, so
 * append the terminal value to `values` (or pass n+1 rewards/values) when
 * the episode is truncated. advantages and returns each hold n doubles and
 * may alias neither rewards nor values.
 */
int lancius_gae(const double* rewards, const double* values, size_t n,
                double gamma, double lambda, double* advantages, double* returns);

/*
 * Clipped value loss, mean over elements:
 *   mean( max( (v - ret)^2, (clip(v, old +/- eps) - ret)^2 ) )
 * `values` and `old_values` and `returns` share a shape.
 */
lancius_node* lancius_ppo_value_loss(lancius_graph* g,
                                     const lancius_node* values,
                                     const lancius_node* old_values,
                                     const lancius_node* returns,
                                     double clip_eps);

/*
 * Bradley-Terry pairwise reward loss, mean over rows:
 *   -log sigmoid(chosen_r - rejected_r)
 * `chosen` and `rejected` are [R,1] reward logits for the preferred and
 * dispreferred samples. This is what a reward model trains with (the judge
 * head of train_create_judge is one such model).
 */
lancius_node* lancius_pairwise_reward_loss(lancius_graph* g,
                                          const lancius_node* chosen,
                                          const lancius_node* rejected);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_LOSSES_H */
