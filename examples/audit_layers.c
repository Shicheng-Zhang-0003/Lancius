/*
 * audit_layers: the reusable layer library.
 *
 * 1. MHA forward against a naive O(S^2) multi-head reference written here
 * 2. cross-MHA shape/parity against a naive reference
 * 3. transformer block: shape preserved and a central-difference gradient
 *    check through autodiff
 * 4. argument contracts
 *
 * Exit 0 iff every check passes.
 */
#include <lancius.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int g_checks = 0;
static int g_fails = 0;

static void check(int cond, const char* what) {
    g_checks++;
    if (!cond) { g_fails++; printf("  FAIL: %s\n", what); }
}

static void fill_rand(double* p, size_t n, unsigned seed) {
    unsigned x = seed;
    for (size_t i = 0; i < n; i++) {
        x = x * 1664525u + 1013904223u;
        p[i] = ((double)(x >> 8) / 16777216.0) - 0.5;
    }
}

static void naive_matmul(double* out, const double* a, const double* b, size_t M, size_t K, size_t N) {
    for (size_t r = 0; r < M; r++)
        for (size_t c = 0; c < N; c++) {
            double acc = 0.0;
            for (size_t k = 0; k < K; k++) acc += a[r * K + k] * b[k * N + c];
            out[r * N + c] = acc;
        }
}

/* Naive causal multi-head attention over projections (independent of the IR). */
static void naive_mha(double* out, const double* x, const double* wq, const double* wk,
                      const double* wv, const double* wo, size_t S, size_t D, size_t H) {
    size_t dh = D / H;
    double* q = malloc(S * D * sizeof(double));
    double* k = malloc(S * D * sizeof(double));
    double* v = malloc(S * D * sizeof(double));
    double* merged = malloc(S * D * sizeof(double));
    naive_matmul(q, x, wq, S, D, D);
    naive_matmul(k, x, wk, S, D, D);
    naive_matmul(v, x, wv, S, D, D);
    double scale = 1.0 / sqrt((double)dh);
    for (size_t i = 0; i < S; i++) {
        for (size_t h = 0; h < H; h++) {
            double scores[64];
            double mx = -INFINITY;
            for (size_t j = 0; j <= i; j++) {
                double s = 0.0;
                for (size_t d = 0; d < dh; d++) s += q[i * D + h * dh + d] * k[j * D + h * dh + d];
                s *= scale;
                scores[j] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (size_t j = 0; j <= i; j++) { scores[j] = exp(scores[j] - mx); sum += scores[j]; }
            for (size_t j = 0; j <= i; j++) scores[j] /= sum;
            for (size_t d = 0; d < dh; d++) {
                double acc = 0.0;
                for (size_t j = 0; j <= i; j++) acc += scores[j] * v[j * D + h * dh + d];
                merged[i * D + h * dh + d] = acc;
            }
        }
    }
    naive_matmul(out, merged, wo, S, D, D);
    free(q); free(k); free(v); free(merged);
}

/* Naive cross-attention: q [Tq,D], kv [Sk,D]. */
static void naive_cross(double* out, const double* x, const double* kv, const double* wq,
                        const double* wk, const double* wv, const double* wo,
                        size_t Tq, size_t Sk, size_t D, size_t H) {
    size_t dh = D / H;
    double* q = malloc(Tq * D * sizeof(double));
    double* k = malloc(Sk * D * sizeof(double));
    double* v = malloc(Sk * D * sizeof(double));
    double* merged = malloc(Tq * D * sizeof(double));
    naive_matmul(q, x, wq, Tq, D, D);
    naive_matmul(k, kv, wk, Sk, D, D);
    naive_matmul(v, kv, wv, Sk, D, D);
    double scale = 1.0 / sqrt((double)dh);
    for (size_t i = 0; i < Tq; i++) {
        for (size_t h = 0; h < H; h++) {
            double scores[64];
            double mx = -INFINITY;
            for (size_t j = 0; j < Sk; j++) {
                double s = 0.0;
                for (size_t d = 0; d < dh; d++) s += q[i * D + h * dh + d] * k[j * D + h * dh + d];
                s *= scale;
                scores[j] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (size_t j = 0; j < Sk; j++) { scores[j] = exp(scores[j] - mx); sum += scores[j]; }
            for (size_t j = 0; j < Sk; j++) scores[j] /= sum;
            for (size_t d = 0; d < dh; d++) {
                double acc = 0.0;
                for (size_t j = 0; j < Sk; j++) acc += scores[j] * v[j * D + h * dh + d];
                merged[i * D + h * dh + d] = acc;
            }
        }
    }
    naive_matmul(out, merged, wo, Tq, D, D);
    free(q); free(k); free(v); free(merged);
}

/* Run `sched` fresh and copy `out`'s buffer. */
static int run_out(lancius_schedule* sched, lancius_arena* ar, lancius_node* out, double** data) {
    for (uint32_t w = 0; w < sched->wave_count; w++)
        for (uint32_t i = 0; i < sched->waves[w].node_count; i++) {
            lancius_node* n = sched->waves[w].nodes[i];
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
        }
    lancius_clear_error();
    lancius_schedule_execute(sched, ar);
    if (lancius_get_error() != LANCIUS_ERROR_OK || !out->runtime_data) return -1;
    size_t elems = 0;
    if (!lancius_node_elements_checked(out, &elems) || elems == 0) return -1;
    *data = (double*)malloc(elems * sizeof(double));
    if (!*data) return -1;
    memcpy(*data, out->runtime_data, elems * sizeof(double));
    return 0;
}

static int run_loss_value(lancius_schedule* sched, lancius_arena* ar, lancius_node* out, double* value) {
    for (uint32_t w = 0; w < sched->wave_count; w++)
        for (uint32_t i = 0; i < sched->waves[w].node_count; i++) {
            lancius_node* n = sched->waves[w].nodes[i];
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
        }
    lancius_clear_error();
    lancius_schedule_execute(sched, ar);
    if (lancius_get_error() != LANCIUS_ERROR_OK || !out->runtime_data) return -1;
    *value = out->runtime_data[0];
    return 0;
}

/* Max relative error of d(loss)/d(param) against central differences. */
static double grad_max_rel(lancius_graph* g, lancius_node* loss, lancius_node* param,
                           lancius_schedule* fwd, lancius_arena* ar) {
    lancius_training_graph* tg = lancius_ir_autodiff(g, loss);
    if (!tg) return -1.0;
    lancius_schedule* bwd = lancius_ir_schedule(tg->graph);
    if (!bwd) { lancius_training_graph_destroy(tg); return -1.0; }
    for (uint32_t w = 0; w < bwd->wave_count; w++)
        for (uint32_t i = 0; i < bwd->waves[w].node_count; i++) {
            lancius_node* n = bwd->waves[w].nodes[i];
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
        }
    lancius_clear_error();
    lancius_schedule_execute(bwd, ar);
    if (lancius_get_error() != LANCIUS_ERROR_OK) {
        lancius_schedule_destroy(bwd);
        lancius_training_graph_destroy(tg);
        return -1.0;
    }
    lancius_node* gn = tg->grad_nodes[param->id];
    size_t ne = 0;
    (void)lancius_node_elements_checked(param, &ne);
    if (!gn || !gn->runtime_data || ne == 0) {
        lancius_schedule_destroy(bwd);
        lancius_training_graph_destroy(tg);
        return -1.0;
    }
    double* ag = (double*)malloc(ne * sizeof(double));
    if (!ag) { lancius_schedule_destroy(bwd); lancius_training_graph_destroy(tg); return -1.0; }
    memcpy(ag, gn->runtime_data, ne * sizeof(double));
    lancius_arena_reset(ar);

    const double eps = 1e-6;
    double worst = 0.0;
    for (size_t i = 0; i < ne; i++) {
        double orig = param->runtime_data[i];
        double lp = 0.0, lm = 0.0;
        param->runtime_data[i] = orig + eps;
        int okp = run_loss_value(fwd, ar, loss, &lp) == 0;
        lancius_arena_reset(ar);
        param->runtime_data[i] = orig - eps;
        int okm = run_loss_value(fwd, ar, loss, &lm) == 0;
        lancius_arena_reset(ar);
        param->runtime_data[i] = orig;
        if (!okp || !okm) { worst = 1e9; break; }
        double fd = (lp - lm) / (2.0 * eps);
        /* Scale-aware absolute metric: finite differences carry ~1e-10
         * absolute noise, so a pure relative error explodes near zero. */
        double rel = fabs(ag[i] - fd) / (1.0 + fabs(fd));
        if (rel > worst) worst = rel;
    }
    free(ag);
    lancius_schedule_destroy(bwd);
    lancius_training_graph_destroy(tg);
    return worst;
}

int main(void) {
    printf("================================================================\n");
    printf("  Lancius layer library audit\n");
    printf("================================================================\n");

    enum { S = 4, D = 6, H = 3 };
    double x[S * D], wq[D * D], wk[D * D], wv[D * D], wo[D * D], gamma1[D], gamma2[D], w1[D * 8], w2[8 * D];
    fill_rand(x, S * D, 1);
    fill_rand(wq, D * D, 2);
    fill_rand(wk, D * D, 3);
    fill_rand(wv, D * D, 4);
    fill_rand(wo, D * D, 5);
    fill_rand(gamma1, D, 6);
    fill_rand(gamma2, D, 7);
    fill_rand(w1, D * 8, 8);
    fill_rand(w2, 8 * D, 9);

    /* ---- 1. MHA vs naive ---- */
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, S, D);
        lancius_node* WQ = lancius_input(g, D, D);
        lancius_node* WK = lancius_input(g, D, D);
        lancius_node* WV = lancius_input(g, D, D);
        lancius_node* WO = lancius_input(g, D, D);
        lancius_node* out = (X && WQ && WK && WV && WO)
            ? lancius_layer_mha(g, X, WQ, WK, WV, WO, H) : NULL;
        check(out != NULL && out->ndim == 2 && out->shape[0] == S && out->shape[1] == D,
              "MHA builds with the input shape");
        lancius_schedule* s = lancius_ir_schedule(g);
        lancius_arena* ar = lancius_arena_create(16 * 1024 * 1024);
        if (out && s && ar) {
            X->runtime_data = x; WQ->runtime_data = wq; WK->runtime_data = wk;
            WV->runtime_data = wv; WO->runtime_data = wo;
            double* got = NULL;
            check(run_out(s, ar, out, &got) == 0, "MHA executes");
            if (got) {
                double want[S * D];
                naive_mha(want, x, wq, wk, wv, wo, S, D, H);
                double worst = 0.0;
                for (size_t i = 0; i < S * D; i++) {
                    double d = fabs(got[i] - want[i]);
                    if (d > worst) worst = d;
                }
                check(worst < 1e-12, "MHA matches the naive multi-head reference");
                if (worst >= 1e-12) printf("        max abs diff %.3e\n", worst);
                free(got);
            }
        } else {
            check(0, "MHA schedule allocates");
        }
        if (s) lancius_schedule_destroy(s);
        if (ar) lancius_arena_destroy(ar);
        lancius_graph_destroy(g);
    }

    /* ---- 2. cross-MHA vs naive ---- */
    {
        enum { TQ = 3, SK = 5 };
        double kv[SK * D];
        fill_rand(kv, SK * D, 11);
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, TQ, D);
        lancius_node* KV = lancius_input(g, SK, D);
        lancius_node* WQ = lancius_input(g, D, D);
        lancius_node* WK = lancius_input(g, D, D);
        lancius_node* WV = lancius_input(g, D, D);
        lancius_node* WO = lancius_input(g, D, D);
        lancius_node* out = (X && KV && WQ && WK && WV && WO)
            ? lancius_layer_cross_mha(g, X, KV, WQ, WK, WV, WO, H, NULL) : NULL;
        check(out != NULL && out->shape[0] == TQ && out->shape[1] == D,
              "cross-MHA builds with [Tq,D]");
        lancius_schedule* s = lancius_ir_schedule(g);
        lancius_arena* ar = lancius_arena_create(16 * 1024 * 1024);
        if (out && s && ar) {
            X->runtime_data = x; KV->runtime_data = kv;
            WQ->runtime_data = wq; WK->runtime_data = wk; WV->runtime_data = wv; WO->runtime_data = wo;
            double* got = NULL;
            check(run_out(s, ar, out, &got) == 0, "cross-MHA executes");
            if (got) {
                double want[TQ * D];
                naive_cross(want, x, kv, wq, wk, wv, wo, TQ, SK, D, H);
                double worst = 0.0;
                for (size_t i = 0; i < TQ * D; i++) {
                    double d = fabs(got[i] - want[i]);
                    if (d > worst) worst = d;
                }
                check(worst < 1e-12, "cross-MHA matches the naive reference");
                free(got);
            }
        } else {
            check(0, "cross-MHA schedule allocates");
        }
        if (s) lancius_schedule_destroy(s);
        if (ar) lancius_arena_destroy(ar);
        lancius_graph_destroy(g);
    }

    /* ---- 3. transformer block: shape + gradient ---- */
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, S, D);
        lancius_node* G1 = lancius_input(g, 1, D);
        lancius_node* G2 = lancius_input(g, 1, D);
        lancius_node* WQ = lancius_input(g, D, D);
        lancius_node* WK = lancius_input(g, D, D);
        lancius_node* WV = lancius_input(g, D, D);
        lancius_node* WO = lancius_input(g, D, D);
        lancius_node* W1 = lancius_input(g, D, 8);
        lancius_node* W2 = lancius_input(g, 8, D);
        lancius_node* blk = (X && G1 && G2 && WQ && WK && WV && WO && W1 && W2)
            ? lancius_layer_transformer_block(g, X, G1, WQ, WK, WV, WO, G2, W1, W2, H) : NULL;
        check(blk != NULL && blk->shape[0] == S && blk->shape[1] == D,
              "transformer block preserves the shape");
        if (blk) {
            lancius_node* loss = lancius_sum(g, blk);
            X->runtime_data = x; G1->runtime_data = gamma1; G2->runtime_data = gamma2;
            WQ->runtime_data = wq; WK->runtime_data = wk; WV->runtime_data = wv; WO->runtime_data = wo;
            W1->runtime_data = w1; W2->runtime_data = w2;
            lancius_schedule* f = lancius_ir_schedule(g);
            lancius_arena* ar = lancius_arena_create(64 * 1024 * 1024);
            check(loss != NULL && f != NULL && ar != NULL, "block loss and schedule build");
            if (loss && f && ar) {
                double rel = grad_max_rel(g, loss, WQ, f, ar);
                check(rel >= 0.0 && rel < 1e-8, "block d/dWq matches central differences");
                if (rel >= 1e-8) printf("        max scaled error %.3e\n", rel);
            }
            if (f) lancius_schedule_destroy(f);
            if (ar) lancius_arena_destroy(ar);
        }
        lancius_graph_destroy(g);
    }

    /* ---- 4. GQA layer ---- */
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, S, D);
        lancius_node* WQ = lancius_input(g, D, D);
        lancius_node* WK = lancius_input(g, D, 2);
        lancius_node* WV = lancius_input(g, D, 2);
        lancius_node* WO = lancius_input(g, D, D);
        lancius_node* out = (X && WQ && WK && WV && WO)
            ? lancius_layer_gqa(g, X, WQ, WK, WV, WO, 6, 2) : NULL;
        check(out != NULL && out->shape[0] == S && out->shape[1] == D, "GQA layer preserves the shape");
        if (out) {
            lancius_node* loss = lancius_sum(g, out);
            X->runtime_data = x; WQ->runtime_data = wq; WK->runtime_data = wk;
            WV->runtime_data = wv; WO->runtime_data = wo;
            lancius_schedule* f = lancius_ir_schedule(g);
            lancius_arena* ar = lancius_arena_create(64 * 1024 * 1024);
            if (loss && f && ar) {
                double rel = grad_max_rel(g, loss, WQ, f, ar);
                check(rel >= 0.0 && rel < 1e-8, "GQA layer d/dWq matches central differences");
                if (rel >= 1e-8) printf("        max scaled error %.3e\n", rel);
            } else {
                check(0, "GQA layer schedules allocate");
            }
            if (f) lancius_schedule_destroy(f);
            if (ar) lancius_arena_destroy(ar);
        }
        lancius_graph_destroy(g);
    }

    /* ---- 5. decoder block (self + cross + mlp) ---- */
    {
        enum { SM = 3 };
        double mem[SM * D];
        double cwq[D * D], cwk[D * D], cwv[D * D], cwo[D * D];
        fill_rand(mem, SM * D, 21);
        fill_rand(cwq, D * D, 22);
        fill_rand(cwk, D * D, 23);
        fill_rand(cwv, D * D, 24);
        fill_rand(cwo, D * D, 25);
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, S, D);
        lancius_node* MEM = lancius_input(g, SM, D);
        lancius_node* G1 = lancius_input(g, 1, D);
        lancius_node* G2 = lancius_input(g, 1, D);
        lancius_node* G3 = lancius_input(g, 1, D);
        lancius_node* WQ = lancius_input(g, D, D);
        lancius_node* WK = lancius_input(g, D, D);
        lancius_node* WV = lancius_input(g, D, D);
        lancius_node* WO = lancius_input(g, D, D);
        lancius_node* CWQ = lancius_input(g, D, D);
        lancius_node* CWK = lancius_input(g, D, D);
        lancius_node* CWV = lancius_input(g, D, D);
        lancius_node* CWO = lancius_input(g, D, D);
        lancius_node* W1 = lancius_input(g, D, 8);
        lancius_node* W2 = lancius_input(g, 8, D);
        lancius_node* out = (X && MEM && G1 && G2 && G3 && WQ && WK && WV && WO &&
                             CWQ && CWK && CWV && CWO && W1 && W2)
            ? lancius_layer_decoder_block(g, X, MEM, G1, WQ, WK, WV, WO, G2,
                                          CWQ, CWK, CWV, CWO, G3, W1, W2, H, NULL) : NULL;
        check(out != NULL && out->shape[0] == S && out->shape[1] == D,
              "decoder block preserves the shape");
        if (out) {
            lancius_node* loss = lancius_sum(g, out);
            X->runtime_data = x; MEM->runtime_data = mem;
            G1->runtime_data = gamma1; G2->runtime_data = gamma2; G3->runtime_data = gamma1;
            WQ->runtime_data = wq; WK->runtime_data = wk; WV->runtime_data = wv; WO->runtime_data = wo;
            CWQ->runtime_data = cwq; CWK->runtime_data = cwk; CWV->runtime_data = cwv; CWO->runtime_data = cwo;
            W1->runtime_data = w1; W2->runtime_data = w2;
            lancius_schedule* f = lancius_ir_schedule(g);
            lancius_arena* ar = lancius_arena_create(64 * 1024 * 1024);
            if (loss && f && ar) {
                double rel = grad_max_rel(g, loss, CWQ, f, ar);
                check(rel >= 0.0 && rel < 1e-8, "decoder block d/dCwq matches central differences");
                if (rel >= 1e-8) printf("        max scaled error %.3e\n", rel);
            } else {
                check(0, "decoder block schedules allocate");
            }
            if (f) lancius_schedule_destroy(f);
            if (ar) lancius_arena_destroy(ar);
        }
        lancius_graph_destroy(g);
    }

    /* ---- 6. parameter-owning layers ---- */
    {
        lancius_rng_t rng;
        lancius_rng_seed(&rng, 123);
        lancius_layer_config cfg_mha = {LANCIUS_LAYER_MHA, D, 0, H, 0, 1};
        lancius_layer* lm = lancius_layer_create("mha", &cfg_mha, &rng);
        check(lm != NULL, "MHA layer object creates");
        if (lm) {
            check(lancius_layer_kind_of(lm) == LANCIUS_LAYER_MHA, "layer reports its kind");
            check(lancius_layer_num_params(lm) == 4 * D * D, "MHA layer owns 4*D*D params");
            check(lancius_layer_module(lm) != NULL &&
                  lancius_module_find_param(lancius_layer_module(lm), "wq") != NULL,
                  "layer module exposes its params");

            /* The object build must equal the function build with the same weights. */
            lancius_graph* g1 = lancius_graph_create();
            lancius_graph* g2 = lancius_graph_create();
            lancius_node* X1 = lancius_input(g1, S, D);
            lancius_node* X2 = lancius_input(g2, S, D);
            lancius_node* o1 = X1 ? lancius_layer_forward(lm, g1, X1) : NULL;
            lancius_module_t* lmod = lancius_layer_module(lm);
            lancius_node* W[D] = {0};
            lancius_node* WQ = NULL; lancius_node* WK = NULL; lancius_node* WV = NULL; lancius_node* WO = NULL;
            (void)W;
            lancius_param_t* pp;
            if ((pp = lancius_module_find_param(lmod, "wq"))) { WQ = lancius_input(g2, D, D); if (WQ) lancius_node_bind_external(WQ, pp->data); }
            if ((pp = lancius_module_find_param(lmod, "wk"))) { WK = lancius_input(g2, D, D); if (WK) lancius_node_bind_external(WK, pp->data); }
            if ((pp = lancius_module_find_param(lmod, "wv"))) { WV = lancius_input(g2, D, D); if (WV) lancius_node_bind_external(WV, pp->data); }
            if ((pp = lancius_module_find_param(lmod, "wo"))) { WO = lancius_input(g2, D, D); if (WO) lancius_node_bind_external(WO, pp->data); }
            lancius_node* o2 = (X2 && WQ && WK && WV && WO)
                ? lancius_layer_mha(g2, X2, WQ, WK, WV, WO, H) : NULL;
            check(o1 != NULL && o2 != NULL, "both MHA builds succeed");
            lancius_schedule* s1 = lancius_ir_schedule(g1);
            lancius_schedule* s2 = lancius_ir_schedule(g2);
            lancius_arena* a1 = lancius_arena_create(16 * 1024 * 1024);
            lancius_arena* a2 = lancius_arena_create(16 * 1024 * 1024);
            if (o1 && o2 && s1 && s2 && a1 && a2) {
                X1->runtime_data = x;
                X2->runtime_data = x;
                double* d1 = NULL;
                double* d2 = NULL;
                int r1 = run_out(s1, a1, o1, &d1);
                int r2 = run_out(s2, a2, o2, &d2);
                check(r1 == 0 && r2 == 0, "both MHA graphs execute");
                if (r1 == 0 && r2 == 0)
                    check(memcmp(d1, d2, S * D * sizeof(double)) == 0,
                          "layer object is bit-identical to the function build");
                free(d1);
                free(d2);
            } else {
                check(0, "MHA comparison schedules allocate");
            }
            if (s1) lancius_schedule_destroy(s1);
            if (s2) lancius_schedule_destroy(s2);
            if (a1) lancius_arena_destroy(a1);
            if (a2) lancius_arena_destroy(a2);
            lancius_graph_destroy(g1);
            lancius_graph_destroy(g2);
            lancius_layer_destroy(lm);
        }

        /* Param counts per kind. */
        lancius_layer_config c1 = {LANCIUS_LAYER_RMSNORM, D, 0, H, 0, 1};
        lancius_layer* l1 = lancius_layer_create("n", &c1, &rng);
        check(l1 && lancius_layer_num_params(l1) == D, "RMSNorm layer owns D params");
        if (l1) lancius_layer_destroy(l1);

        lancius_layer_config c2 = {LANCIUS_LAYER_GQA, D, 0, 6, 2, 1};
        lancius_layer* l2 = lancius_layer_create("gqa", &c2, &rng);
        check(l2 && lancius_layer_num_params(l2) == D * D + 2 * D * 2 + D * D,
              "GQA layer owns the KV-head-sized projections");
        if (l2) lancius_layer_destroy(l2);

        lancius_layer_config c3 = {LANCIUS_LAYER_DECODER_BLOCK, D, 8, H, 0, 1};
        lancius_layer* l3 = lancius_layer_create("dec", &c3, &rng);
        check(l3 && lancius_layer_num_params(l3) == 3 * D + 8 * D * D + 2 * D * 8,
              "decoder block owns norms, both attention kinds and the MLP");
        if (l3) {
            lancius_graph* g3 = lancius_graph_create();
            lancius_node* X3 = lancius_input(g3, S, D);
            lancius_node* MEM = lancius_input(g3, 3, D);
            lancius_node* o3 = (X3 && MEM) ? lancius_layer_forward_cond(l3, g3, X3, MEM, NULL) : NULL;
            check(o3 != NULL && o3->shape[0] == S && o3->shape[1] == D,
                  "decoder layer object builds forward_cond");
            lancius_layer_config c4 = {LANCIUS_LAYER_MHA, D, 0, H, 0, 1};
            lancius_clear_error();
            check(lancius_layer_forward(l3, g3, X3) == NULL, "conditional layer rejects plain forward");
            check(lancius_get_error() == LANCIUS_ERROR_INVALID_MODEL, "plain-forward error is INVALID_MODEL");
            (void)c4;
            lancius_graph_destroy(g3);
            lancius_layer_destroy(l3);
        }

        lancius_clear_error();
        lancius_layer_config bad = {LANCIUS_LAYER_MHA, D, 0, 4, 0, 1}; /* 4 does not divide 6 */
        check(lancius_layer_create("bad", &bad, NULL) == NULL, "bad head count is rejected");
        check(lancius_get_error() == LANCIUS_ERROR_INVALID_SHAPE, "bad layer config error is INVALID_SHAPE");
    }

    /* ---- 7. contracts ---- */
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, S, 5); /* 5 is not divisible by H=3 */
        lancius_node* W = lancius_input(g, 5, 5);
        lancius_clear_error();
        check(lancius_layer_mha(g, X, W, W, W, W, H) == NULL, "MHA rejects heads that do not divide D");
        check(lancius_get_error() == LANCIUS_ERROR_SHAPE_MISMATCH, "head mismatch error is SHAPE_MISMATCH");
        lancius_graph_destroy(g);
    }

    printf("================================================================\n");
    printf("  LAYER AUDIT COMPLETE: %d checks, %d failures\n", g_checks, g_fails);
    printf("================================================================\n");
    return g_fails == 0 ? 0 : 1;
}
