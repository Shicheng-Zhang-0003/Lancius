/* audit_embedding_bwd -- gradient check for LANCIUS_OP_EMBEDDING.
 *
 * Builds idx[2,3] x W[4,2] -> EMBEDDING -> MSE(target), differentiates
 * with lancius_ir_autodiff, and compares the weight gradient against
 * the hand-derived scatter-add expectation
 *   dL/dW[id,:] = sum_{p: idx[p]=id} 2*(out[p,:]-target[p,:])/(P*D)
 * and against finite differences of the forward loss.
 * Also checks: out-of-range ids fail loud (no silent clamp).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <lancius.h>
#include <lancius/lancius_autodiff.h>

static int fails = 0;
#define CHECK(cond, msg) do { \
    if (cond) printf("  PASS: %s\n", msg); \
    else { printf("  FAIL: %s\n", msg); fails++; } } while (0)

int main(void){
    const size_t B=2, S=3, V=4, D=2, P=B*S;
    double idxv[6] = {0,2,1, 2,0,2};
    double W0[8]  = {0.1,-0.2, 0.3,0.4, -0.5,0.6, 0.7,-0.8};
    double T[12]  = {0.05,0.1, -0.3,0.2, 0.4,-0.1, 0.2,0.5, -0.6,0.3, 0.1,-0.4};
    double W[8]; memcpy(W, W0, sizeof W);

    lancius_graph* g = lancius_graph_create();
    if (!g) { printf("FAIL: graph create\n"); return 1; }
    lancius_node* ni = lancius_input(g, B, S);
    lancius_node* nw = lancius_input(g, V, D);
    lancius_node* nt = lancius_input_3d(g, B, S, D);
    lancius_node_bind_external(ni, idxv);
    lancius_node_bind_external(nw, W);
    lancius_node_bind_external(nt, T);
    lancius_node* emb = lancius_embedding(g, ni, nw);
    if (!emb) { printf("FAIL: lancius_embedding builder: %s\n",
                       lancius_error_string(lancius_get_error())); return 1; }
    CHECK(emb->shape[0]==B && emb->shape[1]==S && emb->shape[2]==D,
          "embedding output shape [B,S,D]");
    lancius_node* loss = lancius_mse(g, emb, nt);
    if (!loss) { printf("FAIL: mse builder\n"); return 1; }
    lancius_training_graph* tg = lancius_ir_autodiff(g, loss);
    if (!tg) { printf("FAIL: autodiff: %s\n",
                      lancius_error_string(lancius_get_error())); return 1; }
    lancius_schedule* bs = lancius_ir_schedule(tg->graph);
    lancius_arena* ar = lancius_arena_create(64u*1024u*1024u);
    if (!bs || !ar) { printf("FAIL: schedule/arena\n"); return 1; }
    lancius_schedule_execute(bs, ar);
    CHECK(lancius_get_error()==LANCIUS_ERROR_OK, "training execute clean");
    lancius_node* gw = tg->grad_nodes[nw->id];
    CHECK(gw && gw->runtime_data != NULL, "weight grad node present");
    if (!gw || !gw->runtime_data) return 1;

    /* Expected scatter-add gradient (independent hand derivation). */
    double expect[8] = {0};
    double pe = (double)(P*D);
    for (size_t p = 0; p < P; p++) {
        long id = (long)idxv[p];
        for (size_t d = 0; d < D; d++) {
            double out = W0[id*D+d];
            expect[id*D+d] += 2.0*(out - T[p*D+d])/pe;
        }
    }
    double maxdiff = 0.0;
    for (size_t i = 0; i < V*D; i++) {
        double d = fabs(gw->runtime_data[i] - expect[i]);
        if (d > maxdiff) maxdiff = d;
    }
    char buf[128]; snprintf(buf, sizeof buf,
                            "scatter-add grad matches hand derivation (maxdiff=%.3e)", maxdiff);
    CHECK(maxdiff < 1e-12, buf);

    /* Finite-difference cross-check on two entries (id 2 reused 3x). */
    double base_loss = tg->loss_node->runtime_data[0];
    int fd_ok = 1;
    {
        /* forward-only loss via the same training graph loss node is not
         * recomputed on perturb; use analytic loss from W0/T directly. */
        double l0 = 0.0;
        for (size_t p = 0; p < P; p++) {
            long id = (long)idxv[p];
            for (size_t d = 0; d < D; d++) { double e = W0[id*D+d]-T[p*D+d]; l0 += e*e; }
        }
        l0 /= pe;
        if (fabs(l0 - base_loss) > 1e-12) fd_ok = 0;
        const double eps = 1e-6;
        size_t probe[2] = {4, 5}; /* W[2,0], W[2,1] */
        for (int q = 0; q < 2; q++) {
            size_t i = probe[q];
            double Wp[8]; memcpy(Wp, W0, sizeof Wp); Wp[i] += eps;
            double lp = 0.0;
            for (size_t p = 0; p < P; p++) {
                long id = (long)idxv[p];
                for (size_t d = 0; d < D; d++) { double e = Wp[id*D+d]-T[p*D+d]; lp += e*e; }
            }
            lp /= pe;
            double numeric = (lp - l0)/eps;
            if (fabs(numeric - gw->runtime_data[i]) > 1e-5) fd_ok = 0;
        }
    }
    CHECK(fd_ok, "finite-difference grad check (reused id rows)");

    /* Out-of-range id must fail loud, not clamp. */
    lancius_clear_error();
    idxv[0] = 99.0;
    lancius_arena_reset(ar);
    lancius_schedule_execute(bs, ar);
    CHECK(lancius_get_error() != LANCIUS_ERROR_OK,
          "out-of-range id fails loud");

    lancius_schedule_destroy(bs);
    lancius_arena_destroy(ar);
    lancius_training_graph_destroy(tg);

    /* Serialization round-trip: inference graph with EMBEDDING forward
     * must save (v2) and reload executing identically. */
    {
        lancius_graph* ig = lancius_graph_create();
        lancius_node* ii = lancius_input(ig, B, S);
        lancius_node* iw = lancius_input(ig, V, D);
        lancius_node_bind_external(ii, idxv);
        idxv[0] = 0.0; /* restore valid id for the inference graph */
        lancius_node_bind_external(iw, W);
        lancius_node* ie = lancius_embedding(ig, ii, iw);
        int src = ie && lancius_graph_save(ig, "/tmp/emb_audit.lancius") == 0;
        lancius_graph_destroy(ig);
        lancius_graph* lg = src ? lancius_graph_load("/tmp/emb_audit.lancius") : NULL;
        CHECK(lg != NULL, "embedding graph saves and reloads");
        if (lg) {
            lancius_node* li = NULL; lancius_node* lo = NULL;
            for (uint32_t i = 0; i < lg->node_count; i++) {
                lancius_node* nd = lg->nodes[i];
                if (nd && nd->op == LANCIUS_OP_INPUT && nd->ndim == 2 &&
                    nd->shape[0] == B && nd->shape[1] == S) li = nd;
                if (nd && nd->op == LANCIUS_OP_EMBEDDING) lo = nd;
            }
            lancius_arena* ar2 = lancius_arena_create(16u*1024u*1024u);
            lancius_schedule* sch2 = li ? lancius_ir_schedule(lg) : NULL;
            CHECK(li && lo && sch2, "reloaded embedding graph schedulable");
            if (li && lo && sch2) {
                lancius_node_bind_external(li, idxv);
                lancius_schedule_execute(sch2, ar2);
                double md = 0.0;
                for (size_t p = 0; p < P; p++) {
                    long id = (long)idxv[p];
                    for (size_t d = 0; d < D; d++) {
                        double dd = fabs(lo->runtime_data[p*D+d] - W0[id*D+d]);
                        if (dd > md) md = dd;
                    }
                }
                char b2[128]; snprintf(b2, sizeof b2,
                    "reloaded embedding output matches (maxdiff=%.3e)", md);
                CHECK(md < 1e-12, b2);
            }
            if (sch2) lancius_schedule_destroy(sch2);
            if (ar2) lancius_arena_destroy(ar2);
            lancius_graph_destroy(lg);
        }
    }
    lancius_graph_destroy(g);
    printf("EMBEDDING BWD AUDIT: %s (%d failures)\n", fails ? "FAIL" : "ALL PROOFS HOLD", fails);
    return fails != 0;
}
