#include "lancius/lancius_losses.h"
#include "lancius/lancius_error.h"

#include <math.h>

/* Element count with overflow guard; 0 means invalid/empty. */
static size_t loss_elems(const lancius_node* n) {
    size_t e = 1;
    for (uint8_t i = 0; i < n->ndim; i++) {
        if (n->shape[i] == 0 || e > SIZE_MAX / n->shape[i]) return 0;
        e *= n->shape[i];
    }
    return e;
}

static int same_shape(const lancius_node* a, const lancius_node* b) {
    if (a->ndim != b->ndim) return 0;
    for (uint8_t i = 0; i < a->ndim; i++) if (a->shape[i] != b->shape[i]) return 0;
    return 1;
}

lancius_node* lancius_bce_with_logits(lancius_graph* g,
                                      const lancius_node* logits,
                                      const lancius_node* targets) {
    if (!g || !logits || !targets) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (logits->ndim == 0 || logits->ndim > 4) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return NULL; }
    if (!same_shape(logits, targets)) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL; }
    size_t n = loss_elems(logits);
    if (n == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }
    const uint8_t nd = logits->ndim;

    /* max(x,0) - x*y + log(1 + exp(-|x|)), mean over elements. */
    lancius_node* neg_one = lancius_const_scalar(g, -1.0, nd);
    lancius_node* pos = lancius_relu(g, logits);
    lancius_node* neg = neg_one ? lancius_mul(g, logits, neg_one) : NULL;
    lancius_node* negpart = neg ? lancius_relu(g, neg) : NULL;
    lancius_node* absn = (pos && negpart) ? lancius_add(g, pos, negpart) : NULL;
    lancius_node* negabs = absn ? lancius_mul(g, absn, lancius_const_scalar(g, -1.0, nd)) : NULL;
    lancius_node* e = negabs ? lancius_exp(g, negabs) : NULL;
    lancius_node* one = lancius_const_scalar(g, 1.0, nd);
    lancius_node* ep1 = (e && one) ? lancius_add(g, e, one) : NULL;
    lancius_node* l1p = ep1 ? lancius_log(g, ep1) : NULL;
    lancius_node* xy = lancius_mul(g, logits, targets);
    lancius_node* rxy = (pos && xy) ? lancius_sub(g, pos, xy) : NULL;
    lancius_node* per = (rxy && l1p) ? lancius_add(g, rxy, l1p) : NULL;
    lancius_node* tot = per ? lancius_sum(g, per) : NULL;
    lancius_node* inv = lancius_const_scalar(g, 1.0 / (double)n, 2);
    return (tot && inv) ? lancius_mul(g, tot, inv) : NULL;
}

lancius_node* lancius_margin_ranking(lancius_graph* g,
                                     const lancius_node* positive,
                                     const lancius_node* negative,
                                     double margin) {
    if (!g || !positive || !negative) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (!isfinite(margin)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return NULL; }
    if (positive->ndim == 0 || positive->ndim > 4) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return NULL; }
    if (!same_shape(positive, negative)) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL; }
    size_t n = loss_elems(positive);
    if (n == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }
    const uint8_t nd = positive->ndim;

    /* mean(relu(margin - (positive - negative))). */
    lancius_node* diff = lancius_sub(g, positive, negative);
    lancius_node* m = lancius_const_scalar(g, margin, nd);
    lancius_node* t = (diff && m) ? lancius_sub(g, m, diff) : NULL;
    lancius_node* r = t ? lancius_relu(g, t) : NULL;
    lancius_node* tot = r ? lancius_sum(g, r) : NULL;
    lancius_node* inv = lancius_const_scalar(g, 1.0 / (double)n, 2);
    return (tot && inv) ? lancius_mul(g, tot, inv) : NULL;
}

lancius_node* lancius_advantage_ce(lancius_graph* g,
                                  const lancius_node* logits,
                                  const lancius_node* ids,
                                  const lancius_node* advantages,
                                  double ignore_index) {
    if (!g || !logits || !ids || !advantages) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (logits->ndim != 2 || advantages->ndim != 2 ||
        advantages->shape[0] != logits->shape[0] || advantages->shape[1] != 1) {
        lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
        return NULL;
    }
    lancius_node* rows = lancius_cross_entropy_tokens_rows(g, logits, ids, ignore_index);
    lancius_node* weighted = rows ? lancius_mul(g, rows, advantages) : NULL;
    lancius_node* total = weighted ? lancius_sum(g, weighted) : NULL;
    lancius_node* inv = lancius_const_scalar(g, 1.0 / (double)logits->shape[0], 2);
    return (total && inv) ? lancius_mul(g, total, inv) : NULL;
}

lancius_node* lancius_kl_rows(lancius_graph* g,
                              const lancius_node* logits_p,
                              const lancius_node* logits_q) {
    if (!g || !logits_p || !logits_q) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (logits_p->ndim != 2 || logits_q->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return NULL; }
    if (!same_shape(logits_p, logits_q)) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL; }
    /* KL(p || q) = sum_c p_c * (log p_c - log q_c), with log p and log q from
     * the stable log-softmax.  p_c = exp(log p_c) may underflow to 0, but the
     * log-probabilities stay finite, so the product is 0, never 0 * -inf. */
    lancius_node* lp = lancius_log_softmax(g, logits_p);
    lancius_node* lq = lancius_log_softmax(g, logits_q);
    lancius_node* sp = lp ? lancius_exp(g, lp) : NULL;
    lancius_node* diff = (lp && lq) ? lancius_sub(g, lp, lq) : NULL;
    lancius_node* prod = (sp && diff) ? lancius_mul(g, sp, diff) : NULL;
    return prod ? lancius_sum_axis1(g, prod) : NULL;
}

/* Scalar mean of a [R,1] node. */
static lancius_node* mean_rows(lancius_graph* g, lancius_node* rows, size_t R) {
    lancius_node* total = rows ? lancius_sum(g, rows) : NULL;
    lancius_node* inv = lancius_const_scalar(g, 1.0 / (double)R, 2);
    return (total && inv) ? lancius_mul(g, total, inv) : NULL;
}

lancius_node* lancius_grpo_loss(lancius_graph* g,
                                const lancius_node* logits,
                                const lancius_node* ids,
                                const lancius_node* advantages,
                                const lancius_node* ref_logits,
                                double beta,
                                double ignore_index) {
    if (!g || !logits || !ids || !advantages) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (!isfinite(beta) || beta < 0.0) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return NULL; }
    size_t R = logits->ndim == 2 ? logits->shape[0] : 0;
    if (R == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }
    lancius_node* adv = lancius_advantage_ce(g, logits, ids, advantages, ignore_index);
    if (!adv) return NULL;
    if (beta == 0.0 || !ref_logits) return adv;
    if (ref_logits->ndim != 2 || !same_shape(logits, ref_logits)) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL; }
    lancius_node* kl = lancius_kl_rows(g, logits, ref_logits);
    lancius_node* kl_mean = mean_rows(g, kl, R);
    lancius_node* b = lancius_const_scalar(g, beta, 2);
    lancius_node* scaled = (kl_mean && b) ? lancius_mul(g, kl_mean, b) : NULL;
    return scaled ? lancius_add(g, adv, scaled) : NULL;
}

lancius_node* lancius_ppo_loss(lancius_graph* g,
                               const lancius_node* logits,
                               const lancius_node* ids,
                               const lancius_node* old_nll,
                               const lancius_node* advantages,
                               double clip_eps,
                               double ignore_index) {
    if (!g || !logits || !ids || !old_nll || !advantages) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (logits->ndim != 2 || old_nll->ndim != 2 || advantages->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return NULL; }
    size_t R = logits->shape[0];
    if (R == 0 || old_nll->shape[0] != R || advantages->shape[0] != R ||
        old_nll->shape[1] != 1 || advantages->shape[1] != 1) {
        lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL;
    }
    if (!(clip_eps > 0.0) || clip_eps >= 1.0 || !isfinite(clip_eps)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return NULL; }

    /* ratio = exp(old_nll - nll); no comparison op needed: max/min via relu. */
    lancius_node* nll = lancius_cross_entropy_tokens_rows(g, logits, ids, ignore_index);
    lancius_node* diff = nll ? lancius_sub(g, old_nll, nll) : NULL;
    lancius_node* ratio = diff ? lancius_exp(g, diff) : NULL;
    if (!ratio) return NULL;
    lancius_node* lo = lancius_const(g, 1.0 - clip_eps, R, 1);
    lancius_node* hi = lancius_const(g, 1.0 + clip_eps, R, 1);
    lancius_node* lifted = (lo && ratio) ? lancius_add(g, lo, lancius_relu(g, lancius_sub(g, ratio, lo))) : NULL;
    lancius_node* clipped = (lifted && hi) ? lancius_sub(g, lifted, lancius_relu(g, lancius_sub(g, lifted, hi))) : NULL;
    lancius_node* s1 = ratio ? lancius_mul(g, ratio, advantages) : NULL;
    lancius_node* s2 = (clipped && advantages) ? lancius_mul(g, clipped, advantages) : NULL;
    lancius_node* mn = (s1 && s2) ? lancius_sub(g, s1, lancius_relu(g, lancius_sub(g, s1, s2))) : NULL;
    lancius_node* m = mean_rows(g, mn, R);
    if (!m) return NULL;
    lancius_node* neg = lancius_const_scalar(g, -1.0, 2);
    return lancius_mul(g, m, neg);
}

lancius_node* lancius_dpo_loss(lancius_graph* g,
                               const lancius_node* policy_chosen_logits,
                               const lancius_node* policy_rejected_logits,
                               const lancius_node* ref_chosen_logits,
                               const lancius_node* ref_rejected_logits,
                               const lancius_node* chosen_ids,
                               const lancius_node* rejected_ids,
                               double beta,
                               double ignore_index) {
    if (!g || !policy_chosen_logits || !policy_rejected_logits ||
        !ref_chosen_logits || !ref_rejected_logits || !chosen_ids || !rejected_ids) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL;
    }
    if (policy_chosen_logits->ndim != 2 || !same_shape(policy_chosen_logits, policy_rejected_logits) ||
        !same_shape(policy_chosen_logits, ref_chosen_logits) ||
        !same_shape(policy_chosen_logits, ref_rejected_logits)) {
        lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL;
    }
    if (!(beta > 0.0) || !isfinite(beta)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return NULL; }
    size_t R = policy_chosen_logits->shape[0];
    if (R == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }

    lancius_node* pc = lancius_cross_entropy_tokens_rows(g, policy_chosen_logits, chosen_ids, ignore_index);
    lancius_node* pr = lancius_cross_entropy_tokens_rows(g, policy_rejected_logits, rejected_ids, ignore_index);
    lancius_node* rc = lancius_cross_entropy_tokens_rows(g, ref_chosen_logits, chosen_ids, ignore_index);
    lancius_node* rr = lancius_cross_entropy_tokens_rows(g, ref_rejected_logits, rejected_ids, ignore_index);
    /* diff = (lp_c - lp_r) - (lp_ref_c - lp_ref_r) with lp = -nll. */
    lancius_node* pol = (pc && pr) ? lancius_sub(g, pr, pc) : NULL;
    lancius_node* ref = (rc && rr) ? lancius_sub(g, rr, rc) : NULL;
    lancius_node* diff = (pol && ref) ? lancius_sub(g, pol, ref) : NULL;
    lancius_node* b = lancius_const_scalar(g, beta, 2);
    lancius_node* x = (diff && b) ? lancius_mul(g, diff, b) : NULL;
    lancius_node* ones = lancius_const(g, 1.0, R, 1);
    /* BCE-with-logits already returns the mean over its [R,1] elements,
     * which is exactly the mean DPO term. */
    return (x && ones) ? lancius_bce_with_logits(g, x, ones) : NULL;
}

int lancius_gae(const double* rewards, const double* values, size_t n,
                double gamma, double lambda, double* advantages, double* returns) {
    if (!rewards || !values || !advantages || !returns) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!(gamma >= 0.0) || gamma > 1.0 || !(lambda >= 0.0) || lambda > 1.0) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1;
    }
    double next = 0.0;
    for (size_t i = n; i-- > 0;) {
        /* values[n] is the bootstrap; treated as 0 after the last step. */
        double v_next = (i + 1 < n) ? values[i + 1] : 0.0;
        double delta = rewards[i] + gamma * v_next - values[i];
        next = delta + gamma * lambda * next;
        advantages[i] = next;
        returns[i] = next + values[i];
    }
    return 0;
}

lancius_node* lancius_ppo_value_loss(lancius_graph* g,
                                     const lancius_node* values,
                                     const lancius_node* old_values,
                                     const lancius_node* returns,
                                     double clip_eps) {
    if (!g || !values || !old_values || !returns) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (!same_shape(values, old_values) || !same_shape(values, returns)) {
        lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL;
    }
    if (!(clip_eps > 0.0) || !isfinite(clip_eps)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return NULL; }
    size_t ne = loss_elems(values);
    if (ne == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }
    const uint8_t nd = values->ndim;

    /* err1^2 */
    lancius_node* e1 = lancius_sub(g, values, returns);
    lancius_node* l1 = e1 ? lancius_mul(g, e1, e1) : NULL;
    /* clip values into [old-eps, old+eps] via relu */
    lancius_node* lo = lancius_const_scalar(g, -clip_eps, nd);
    lancius_node* hi = lancius_const_scalar(g, clip_eps, nd);
    lancius_node* shifted = lo ? lancius_add(g, old_values, lo) : NULL;
    lancius_node* upper = hi ? lancius_add(g, old_values, hi) : NULL;
    lancius_node* lifted = (values && shifted) ? lancius_add(g, shifted, lancius_relu(g, lancius_sub(g, values, shifted))) : NULL;
    lancius_node* clipped = (lifted && upper) ? lancius_sub(g, lifted, lancius_relu(g, lancius_sub(g, lifted, upper))) : NULL;
    lancius_node* e2 = clipped ? lancius_sub(g, clipped, returns) : NULL;
    lancius_node* l2 = e2 ? lancius_mul(g, e2, e2) : NULL;
    /* max(l1, l2) = l1 + relu(l2 - l1) */
    lancius_node* mx = (l1 && l2) ? lancius_add(g, l1, lancius_relu(g, lancius_sub(g, l2, l1))) : NULL;
    lancius_node* tot = mx ? lancius_sum(g, mx) : NULL;
    lancius_node* inv = lancius_const_scalar(g, 1.0 / (double)ne, 2);
    return (tot && inv) ? lancius_mul(g, tot, inv) : NULL;
}

lancius_node* lancius_pairwise_reward_loss(lancius_graph* g,
                                          const lancius_node* chosen,
                                          const lancius_node* rejected) {
    if (!g || !chosen || !rejected) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (chosen->ndim != 2 || !same_shape(chosen, rejected)) {
        lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
        return NULL;
    }
    if (loss_elems(chosen) == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }
    lancius_node* diff = lancius_sub(g, chosen, rejected);
    lancius_node* ones = lancius_const(g, 1.0, chosen->shape[0], chosen->shape[1]);
    /* -log sigmoid(diff) is exactly BCE-with-logits against 1. */
    return (diff && ones) ? lancius_bce_with_logits(g, diff, ones) : NULL;
}
