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
