/* R3-2 gate: TRANSPOSE_BATCHED + GELU/LayerNorm/RMSNorm/MATMUL_BATCHED VJPs.
 * Proves exact values, v2 roundtrip, and analytic-vs-finite-difference
 * agreement for every new backward. Exits 1 on divergence (no false-green).
 */
// R3-2 proof: TRANSPOSE_BATCHED values + GELU/LN/RMSN/MATMUL_BATCHED VJPs
// vs finite differences + v2 roundtrip of TRANSPOSE_BATCHED.
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <string.h>
#include <math.h>
#include <lancius.h>

/* Scratch directory for this audit's save/load probes.
 *
 * This used to be the literal /tmp/opencode/, which is a path that exists only
 * on the machine the audits were written on. On a GitHub runner the directory
 * does not exist, lancius_graph_save returns an IO error, and `make check`
 * fails on "v2 save ..." -- so the gate could never pass anywhere but the
 * author's laptop, which is the exact failure a standing gate exists to
 * prevent. LANCIUS_SCRATCH overrides it; the default is repo-relative and
 * created on demand. */
static const char* lancius_scratch_dir(void) {
    const char* s = getenv("LANCIUS_SCRATCH");
    if (!s || !*s) s = "temp/scratch";
    /* mkdir(2) does NOT create parent directories, and a fresh checkout has no
     * temp/ at all, so creating only the leaf is not enough -- the first fix
     * here passed locally precisely because temp/ already existed here and
     * failed on the runner for exactly that reason. Walk the chain instead. */
    char buf[512];
    size_t n = strlen(s);
    if (n >= sizeof buf) n = sizeof buf - 1;
    memcpy(buf, s, n);
    buf[n] = '\0';
    for (size_t i = 1; i <= n; i++) {
        if (buf[i] == '/' || buf[i] == '\0') {
            char save = buf[i];
            buf[i] = '\0';
            mkdir(buf, 0777);          /* EEXIST is the normal case */
            buf[i] = save;
        }
    }
    return s;
}static int checks = 0;
static int failures = 0;
#define CHECK(cond, msg) \
    do { \
        checks++; \
        if (!(cond)) { \
            printf("  FAIL: %s (err=%d)\n", msg, (int)lancius_get_error()); \
            failures++; \
        } \
    } while (0)

static lancius_arena* sc = NULL;
// forward loss helper: zero non-inputs, execute, read scalar, reset
static double floss(lancius_schedule* fs, lancius_node* loss) {
    for (uint32_t w = 0; w < fs->wave_count; w++)
        for (uint32_t k = 0; k < fs->waves[w].node_count; k++) {
            lancius_node* n = fs->waves[w].nodes[k];
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
        }
    lancius_schedule_execute(fs, sc);
    double l = loss->runtime_data ? loss->runtime_data[0] : 1e300;
    lancius_arena_reset(sc);
    return l;
}
// compare analytic grad of param P (n elems) vs central differences
static void gradcheck(lancius_graph* g, lancius_schedule* fs, lancius_training_graph* tg,
                      lancius_node* P, size_t n, const char* name) {
    lancius_schedule* bs = lancius_ir_schedule(tg->graph);
    lancius_schedule_execute(bs, sc);
    lancius_node* gP = tg->grad_nodes[P->id];
    double* ana = NULL;
    if (gP && gP->runtime_data) {
        ana = malloc(n * sizeof(double));
        memcpy(ana, gP->runtime_data, n * sizeof(double));
    }
    lancius_arena_reset(sc);
    CHECK(ana != NULL, name);
    if (!ana) { lancius_schedule_destroy(bs); return; }
    double maxrel = 0.0;
    for (size_t i = 0; i < n; i++) {
        lancius_node* L = tg->loss_node;
        (void)L;
        // find loss node in fwd graph: last node
        lancius_node* loss = g->nodes[g->node_count - 1];
        P->runtime_data[i] += 1e-5;
        double lp = floss(fs, loss);
        P->runtime_data[i] -= 2e-5;
        double lm = floss(fs, loss);
        P->runtime_data[i] += 1e-5;
        double fd = (lp - lm) / 2e-5;
        double rel = fabs(ana[i] - fd) / (fabs(ana[i]) + fabs(fd) + 1e-8);
        if (rel > maxrel) maxrel = rel;
    }
    printf("  maxrel %s: %e\n", name, maxrel);
    char msg[128];
    snprintf(msg, sizeof(msg), "%s finite-diff", name);
    CHECK(maxrel < 1e-4, msg);
    free(ana);
    lancius_schedule_destroy(bs);
}
static void t_transpose_batched(void) {
    lancius_graph* g = lancius_graph_create();
    lancius_node* X = lancius_input_3d(g, 2, 2, 3);
    double xd[12]; for (int i = 0; i < 12; i++) xd[i] = (double)(i + 1);
    X->runtime_data = malloc(sizeof(xd)); memcpy(X->runtime_data, xd, sizeof(xd));
    lancius_node* T = lancius_transpose_batched(g, X);
    CHECK(T && T->shape[0] == 2 && T->shape[1] == 3 && T->shape[2] == 2, "tbatch shape");
    lancius_schedule* s = lancius_ir_schedule(g);
    lancius_schedule_execute(s, sc);
    lancius_arena_reset(sc);
    // T[0,0,:] = X[0,:,0] = [1,4]; T[1,2,:] = X[1,:,2] = [9,12]
    int ok = T && T->runtime_data && fabs(T->runtime_data[0] - 1.0) < 1e-12
        && fabs(T->runtime_data[1] - 4.0) < 1e-12
        && fabs(T->runtime_data[10] - 9.0) < 1e-12 && fabs(T->runtime_data[11] - 12.0) < 1e-12;
    CHECK(ok, "tbatch values");
    lancius_clear_error();
    char sp[512]; snprintf(sp, sizeof sp, "%s/r3_tbatch.lancius", lancius_scratch_dir());
    CHECK(lancius_graph_save(g, sp) == 0, "tbatch v2 save");
    lancius_graph* g2 = lancius_graph_load(sp);
    CHECK(g2 && g2->node_count == 2, "tbatch v2 roundtrip");
    if (g2) lancius_graph_destroy(g2);
    lancius_schedule_destroy(s);
    free(X->runtime_data); lancius_graph_destroy(g);
}
static void t_gelu(void) {
    lancius_graph* g = lancius_graph_create();
    lancius_node* X = lancius_input(g, 2, 4);
    lancius_node* Y = lancius_input(g, 2, 4);
    double xd[8] = {-2.0, -0.5, 0.0, 0.5, 1.0, 2.0, -1.0, 0.25};
    double yd[8] = {0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8};
    X->runtime_data = malloc(sizeof(xd)); memcpy(X->runtime_data, xd, sizeof(xd));
    Y->runtime_data = malloc(sizeof(yd)); memcpy(Y->runtime_data, yd, sizeof(yd));
    lancius_node* G = lancius_gelu(g, X);
    lancius_node* L = lancius_mse(g, G, Y);
    lancius_schedule* fs = lancius_ir_schedule(g);
    lancius_training_graph* tg = lancius_ir_autodiff(g, L);
    CHECK(tg != NULL, "gelu trains");
    if (tg) {
        gradcheck(g, fs, tg, X, 8, "gelu");
        lancius_training_graph_destroy(tg);
    }
    lancius_schedule_destroy(fs);
    free(X->runtime_data); free(Y->runtime_data); lancius_graph_destroy(g);
}
static void t_layernorm(void) {
    lancius_graph* g = lancius_graph_create();
    lancius_node* X = lancius_input(g, 2, 3);
    lancius_node* Gm = lancius_input(g, 1, 3);
    lancius_node* B = lancius_input(g, 1, 3);
    lancius_node* Y = lancius_input(g, 2, 3);
    double xd[6] = {0.5, -1.0, 2.0, 0.1, 0.2, 0.3};
    double gd[3] = {1.0, 0.5, 2.0};
    double bd[3] = {0.1, -0.1, 0.0};
    double yd[6] = {0.0, 0.5, -0.5, 0.2, -0.2, 0.1};
    X->runtime_data = malloc(sizeof(xd)); memcpy(X->runtime_data, xd, sizeof(xd));
    Gm->runtime_data = malloc(sizeof(gd)); memcpy(Gm->runtime_data, gd, sizeof(gd));
    B->runtime_data = malloc(sizeof(bd)); memcpy(B->runtime_data, bd, sizeof(bd));
    Y->runtime_data = malloc(sizeof(yd)); memcpy(Y->runtime_data, yd, sizeof(yd));
    lancius_node* N = lancius_layernorm(g, X, Gm, B);
    lancius_node* L = lancius_mse(g, N, Y);
    lancius_schedule* fs = lancius_ir_schedule(g);
    lancius_training_graph* tg = lancius_ir_autodiff(g, L);
    CHECK(tg != NULL, "layernorm trains (x+gamma+beta)");
    if (tg) {
        gradcheck(g, fs, tg, X, 6, "layernorm-x");
        gradcheck(g, fs, tg, Gm, 3, "layernorm-gamma");
        gradcheck(g, fs, tg, B, 3, "layernorm-beta");
        lancius_training_graph_destroy(tg);
    }
    lancius_schedule_destroy(fs);
    free(X->runtime_data); free(Gm->runtime_data); free(B->runtime_data); free(Y->runtime_data);
    lancius_graph_destroy(g);
}
static void t_rmsnorm(void) {
    lancius_graph* g = lancius_graph_create();
    lancius_node* X = lancius_input(g, 2, 4);
    lancius_node* Gm = lancius_input(g, 1, 4);
    lancius_node* Y = lancius_input(g, 2, 4);
    double xd[8] = {0.5, -1.0, 2.0, 0.1, -0.3, 0.7, 1.2, -0.9};
    double gd[4] = {1.0, 0.5, 2.0, 1.5};
    double yd[8] = {0.0, 0.5, -0.5, 0.2, -0.2, 0.1, 0.4, -0.4};
    X->runtime_data = malloc(sizeof(xd)); memcpy(X->runtime_data, xd, sizeof(xd));
    Gm->runtime_data = malloc(sizeof(gd)); memcpy(Gm->runtime_data, gd, sizeof(gd));
    Y->runtime_data = malloc(sizeof(yd)); memcpy(Y->runtime_data, yd, sizeof(yd));
    lancius_node* N = lancius_rmsnorm(g, X, Gm);
    lancius_node* L = lancius_mse(g, N, Y);
    lancius_schedule* fs = lancius_ir_schedule(g);
    lancius_training_graph* tg = lancius_ir_autodiff(g, L);
    CHECK(tg != NULL, "rmsnorm trains (x+gamma)");
    if (tg) {
        gradcheck(g, fs, tg, X, 8, "rmsnorm-x");
        gradcheck(g, fs, tg, Gm, 4, "rmsnorm-gamma");
        lancius_training_graph_destroy(tg);
    }
    lancius_schedule_destroy(fs);
    free(X->runtime_data); free(Gm->runtime_data); free(Y->runtime_data);
    lancius_graph_destroy(g);
}
static void t_broadcast_vjp(void) {
    /* NumPy trailing-rank broadcast VJP. The 4-D path exercises both a middle
     * and a trailing reduction (d=1 and d=3), which the old implicit 2-D
     * broadcast gradient path never reached. */
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input_3d(g, 2, 1, 4);
        lancius_node* Y = lancius_input_3d(g, 2, 3, 4);
        double xd[8], yd[24];
        for (int i = 0; i < 8; i++) xd[i] = 0.1 * ((double)i - 3.0);
        for (int i = 0; i < 24; i++) yd[i] = 0.05 * ((double)i - 7.0);
        X->runtime_data = malloc(sizeof(xd)); memcpy(X->runtime_data, xd, sizeof(xd));
        Y->runtime_data = malloc(sizeof(yd)); memcpy(Y->runtime_data, yd, sizeof(yd));
        size_t shape3[3] = {2, 3, 4};
        lancius_node* B = lancius_broadcast_to_shape(g, X, shape3, 3);
        CHECK(B && B->ndim == 3 && B->shape[0] == 2 && B->shape[1] == 3 && B->shape[2] == 4,
              "broadcast3 builds");
        lancius_node* L = lancius_mse(g, B, Y);
        lancius_schedule* fs = lancius_ir_schedule(g);
        lancius_training_graph* tg = lancius_ir_autodiff(g, L);
        CHECK(tg != NULL, "broadcast3 trains");
        if (tg) {
            gradcheck(g, fs, tg, X, 8, "broadcast3-x");
            lancius_training_graph_destroy(tg);
        }
        lancius_schedule_destroy(fs);
        free(X->runtime_data); free(Y->runtime_data); lancius_graph_destroy(g);
    }
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input_4d(g, 2, 1, 4, 1);
        lancius_node* Y = lancius_input_4d(g, 2, 3, 4, 5);
        double xd[8], yd[120];
        for (int i = 0; i < 8; i++) xd[i] = 0.01 * ((double)i - 3.0);
        for (int i = 0; i < 120; i++) yd[i] = 0.003 * ((double)i - 7.0);
        X->runtime_data = malloc(sizeof(xd)); memcpy(X->runtime_data, xd, sizeof(xd));
        Y->runtime_data = malloc(sizeof(yd)); memcpy(Y->runtime_data, yd, sizeof(yd));
        size_t shape4[4] = {2, 3, 4, 5};
        lancius_node* B = lancius_broadcast_to_shape(g, X, shape4, 4);
        CHECK(B && B->ndim == 4 && B->shape[0] == 2 && B->shape[1] == 3
              && B->shape[2] == 4 && B->shape[3] == 5, "broadcast4 builds");
        lancius_node* L = lancius_mse(g, B, Y);
        lancius_schedule* fs = lancius_ir_schedule(g);
        lancius_training_graph* tg = lancius_ir_autodiff(g, L);
        CHECK(tg != NULL, "broadcast4 trains");
        if (tg) {
            gradcheck(g, fs, tg, X, 8, "broadcast4-x");
            lancius_training_graph_destroy(tg);
        }
        lancius_schedule_destroy(fs);
        free(X->runtime_data); free(Y->runtime_data); lancius_graph_destroy(g);
    }
}
static void t_matmul_batched(void) {
    lancius_graph* g = lancius_graph_create();
    lancius_node* A = lancius_input_3d(g, 2, 2, 3);
    lancius_node* B = lancius_input_3d(g, 2, 3, 2);
    lancius_node* Y = lancius_input_3d(g, 2, 2, 2);
    double ad[12], bd[12], yd[8];
    for (int i = 0; i < 12; i++) { ad[i] = 0.1 * (i - 5); bd[i] = 0.1 * (i - 3); }
    for (int i = 0; i < 8; i++) yd[i] = (i % 2) ? 0.5 : -0.5;
    A->runtime_data = malloc(sizeof(ad)); memcpy(A->runtime_data, ad, sizeof(ad));
    B->runtime_data = malloc(sizeof(bd)); memcpy(B->runtime_data, bd, sizeof(bd));
    Y->runtime_data = malloc(sizeof(yd)); memcpy(Y->runtime_data, yd, sizeof(yd));
    lancius_node* M = lancius_matmul_batched(g, A, B);
    lancius_node* L = lancius_mse(g, M, Y);
    lancius_schedule* fs = lancius_ir_schedule(g);
    lancius_training_graph* tg = lancius_ir_autodiff(g, L);
    CHECK(tg != NULL, "matmul_batched trains (was fail-loud)");
    if (tg) {
        gradcheck(g, fs, tg, A, 12, "bmm-A");
        gradcheck(g, fs, tg, B, 12, "bmm-B");
        lancius_training_graph_destroy(tg);
    }
    lancius_schedule_destroy(fs);
    free(A->runtime_data); free(B->runtime_data); free(Y->runtime_data);
    lancius_graph_destroy(g);
}
/* Higher-order gradients: differentiate the backward graph again.
 * f(x) = x^3 -> f' = 3x^2, f'' = 6x; f(x) = tanh(x) -> f' = 1-t^2,
 * f'' = -2t(1-t^2). Exact values, no finite differences. */
static void t_higher_order(void) {
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, 1, 1);
        lancius_node* A = lancius_mul(g, X, X);
        lancius_node* L = lancius_mul(g, A, X);
        CHECK(g && X && A && L, "higher-order graph builds");
        if (!L) { lancius_graph_destroy(g); return; }
        double xv = 3.0;
        X->runtime_data = &xv;
        lancius_training_graph* t1 = lancius_ir_autodiff(g, L);
        CHECK(t1 != NULL, "first-order graph builds");
        if (t1) {
            lancius_schedule* s1 = lancius_ir_schedule(t1->graph);
            CHECK(s1 != NULL, "first-order schedule builds");
            if (s1) {
                double g1 = floss(s1, t1->grad_nodes[X->id]);
                CHECK(fabs(g1 - 27.0) < 1e-12, "first derivative of x^3 is 3x^2");
                lancius_training_graph* t2 = lancius_ir_autodiff_grad(t1, t1->grad_nodes[X->id]);
                CHECK(t2 != NULL, "second-order graph builds");
                if (t2) {
                    lancius_schedule* s2 = lancius_ir_schedule(t2->graph);
                    CHECK(s2 != NULL, "second-order schedule builds");
                    if (s2) {
                        lancius_node* g2n = lancius_second_grad(t2, t1, X->id);
                        CHECK(g2n != NULL, "second-order gradient node is addressable");
                        if (g2n) {
                            double g2 = floss(s2, g2n);
                            CHECK(fabs(g2 - 18.0) < 1e-12, "second derivative of x^3 is 6x");
                        }
                        lancius_schedule_destroy(s2);
                    }
                    lancius_training_graph_destroy(t2);
                }
                lancius_schedule_destroy(s1);
            }
            lancius_training_graph_destroy(t1);
        }
        lancius_graph_destroy(g);
    }
    {
        /* x^4: every VJP is a forward op (MUL), so it is twice differentiable.
         * f' = 4x^3, f'' = 12x^2. */
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, 1, 1);
        lancius_node* A = X ? lancius_mul(g, X, X) : NULL;
        lancius_node* L = A ? lancius_mul(g, A, A) : NULL;
        CHECK(L != NULL, "x^4 graph builds");
        if (L) {
            double xv = 2.0;
            X->runtime_data = &xv;
            lancius_training_graph* t1 = lancius_ir_autodiff(g, L);
            lancius_schedule* s1 = t1 ? lancius_ir_schedule(t1->graph) : NULL;
            if (t1 && s1) {
                double g1 = floss(s1, t1->grad_nodes[X->id]);
                CHECK(fabs(g1 - 32.0) < 1e-12, "first derivative of x^4 is 4x^3");
                lancius_training_graph* t2 = lancius_ir_autodiff_grad(t1, t1->grad_nodes[X->id]);
                lancius_schedule* s2 = t2 ? lancius_ir_schedule(t2->graph) : NULL;
                if (t2 && s2) {
                    lancius_node* g2n = lancius_second_grad(t2, t1, X->id);
                    double g2 = g2n ? floss(s2, g2n) : 1e300;
                    CHECK(fabs(g2 - 48.0) < 1e-12, "second derivative of x^4 is 12x^2");
                } else {
                    CHECK(0, "x^4 second-order graph builds");
                }
                if (s2) lancius_schedule_destroy(s2);
                if (t2) lancius_training_graph_destroy(t2);
            } else {
                CHECK(0, "x^4 first-order graph builds");
            }
            if (s1) lancius_schedule_destroy(s1);
            if (t1) lancius_training_graph_destroy(t1);
        }
        lancius_graph_destroy(g);
    }
    {
        /* tanh's VJP is TANH_BWD, a backward artifact: second-order
         * differentiation must refuse it loudly, never return a wrong value. */
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, 1, 1);
        lancius_node* T = X ? lancius_tanh(g, X) : NULL;
        CHECK(T != NULL, "tanh graph builds");
        if (T) {
            double xv = 0.7;
            X->runtime_data = &xv;
            lancius_training_graph* t1 = lancius_ir_autodiff(g, T);
            lancius_schedule* s1 = t1 ? lancius_ir_schedule(t1->graph) : NULL;
            if (t1 && s1) {
                (void)floss(s1, t1->grad_nodes[X->id]);
                lancius_clear_error();
                lancius_training_graph* t2 = lancius_ir_autodiff_grad(t1, t1->grad_nodes[X->id]);
                CHECK(t2 == NULL, "second-order through tanh is refused");
                CHECK(lancius_get_error() == LANCIUS_ERROR_INVALID_MODEL,
                      "refusal error is INVALID_MODEL");
                if (t2) lancius_training_graph_destroy(t2);
            } else {
                CHECK(0, "tanh first-order graph builds");
            }
            if (s1) lancius_schedule_destroy(s1);
            if (t1) lancius_training_graph_destroy(t1);
        }
        lancius_graph_destroy(g);
    }
}

/* Per-sample gradients: a per-row loss with a one-hot seed gives exactly that
 * sample's gradient, and summing the rows matches the ordinary backward. */
static void t_per_sample(void) {
    enum { B = 3, D = 2 };
    double X[B * D], Y[B], W[D];
    for (int i = 0; i < B * D; i++) X[i] = 0.2 * (double)(i + 1) - 0.4;
    for (int i = 0; i < B; i++) Y[i] = 0.3 - 0.1 * (double)i;
    W[0] = 0.5;
    W[1] = -0.25;

    lancius_graph* g = lancius_graph_create();
    lancius_node* xn = lancius_input(g, B, D);
    lancius_node* wn = lancius_input(g, D, 1);
    lancius_node* yn = lancius_input(g, B, 1);
    lancius_node* pred = (xn && wn) ? lancius_matmul(g, xn, wn) : NULL;
    lancius_node* diff = (pred && yn) ? lancius_sub(g, pred, yn) : NULL;
    lancius_node* rows = diff ? lancius_mul(g, diff, diff) : NULL; /* [B,1] */
    CHECK(rows != NULL, "per-sample loss graph builds");
    if (!rows) { lancius_graph_destroy(g); return; }
    xn->runtime_data = X;
    wn->runtime_data = W;
    yn->runtime_data = Y;

    double seed[B] = {0};
    lancius_training_graph* tg = lancius_ir_autodiff_seeded(g, rows, seed);
    CHECK(tg != NULL, "seeded autodiff builds");
    if (!tg) { lancius_graph_destroy(g); return; }
    lancius_schedule* bwd = lancius_ir_schedule(tg->graph);
    lancius_arena* ar = lancius_arena_create(16 * 1024 * 1024);
    CHECK(bwd && ar, "seeded backward schedules");

    if (bwd && ar) {
        double per[B * D];
        CHECK(lancius_per_sample_grads(tg, wn, bwd, ar, seed, B, per) == 0,
              "per-sample gradients run");
        int ok = 1;
        for (int r = 0; r < B; r++) {
            double pr = X[r * D] * W[0] + X[r * D + 1] * W[1] - Y[r];
            for (int d = 0; d < D; d++) {
                double want = 2.0 * pr * X[r * D + d];
                if (fabs(per[r * D + d] - want) > 1e-12 * (1.0 + fabs(want))) ok = 0;
            }
        }
        CHECK(ok, "each per-sample gradient is 2*(x.w - y)*x");

        /* Sum of per-sample grads == gradient of the summed loss. */
        double sum[D] = {0, 0};
        for (int r = 0; r < B; r++) for (int d = 0; d < D; d++) sum[d] += per[r * D + d];
        double ones[B] = {1, 1, 1};
        lancius_training_graph* tg1 = lancius_ir_autodiff_seeded(g, rows, ones);
        lancius_schedule* b1 = tg1 ? lancius_ir_schedule(tg1->graph) : NULL;
        if (b1) {
            for (uint32_t w = 0; w < b1->wave_count; w++)
                for (uint32_t k = 0; k < b1->waves[w].node_count; k++) {
                    lancius_node* n = b1->waves[w].nodes[k];
                    if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
                }
            lancius_clear_error();
            lancius_schedule_execute(b1, ar);
            lancius_node* gw = tg1 ? tg1->grad_nodes[wn->id] : NULL;
            int sum_ok = gw && gw->runtime_data;
            if (sum_ok)
                for (int d = 0; d < D; d++)
                    if (fabs(sum[d] - gw->runtime_data[d]) > 1e-12 * (1.0 + fabs(gw->runtime_data[d]))) sum_ok = 0;
            CHECK(sum_ok, "per-sample grads sum to the summed-loss gradient");
        } else {
            CHECK(0, "ones-seed backward builds");
        }
        if (b1) lancius_schedule_destroy(b1);
        if (tg1) lancius_training_graph_destroy(tg1);
    }
    if (bwd) lancius_schedule_destroy(bwd);
    if (ar) lancius_arena_destroy(ar);
    lancius_training_graph_destroy(tg);
    lancius_graph_destroy(g);
}

typedef struct { size_t calls; double cap; } hook_ctx_t;

static int cap_hook(void* ctx, uint32_t fwd_id, double* grad, size_t n) {
    (void)fwd_id;
    hook_ctx_t* h = (hook_ctx_t*)ctx;
    h->calls++;
    for (size_t i = 0; i < n; i++) {
        if (grad[i] > h->cap) grad[i] = h->cap;
        else if (grad[i] < -h->cap) grad[i] = -h->cap;
    }
    return 0;
}

static int abort_hook(void* ctx, uint32_t fwd_id, double* grad, size_t n) {
    (void)ctx; (void)fwd_id; (void)grad; (void)n;
    return 1;
}

/* Post-backward grad hooks: they see every harvested gradient, can modify it,
 * and can abort. */
static void t_grad_hooks(void) {
    lancius_graph* g = lancius_graph_create();
    lancius_node* X = lancius_input(g, 2, 2);
    lancius_node* W = lancius_input(g, 2, 1);
    lancius_node* P = (X && W) ? lancius_matmul(g, X, W) : NULL;
    lancius_node* L = P ? lancius_sum(g, P) : NULL;
    CHECK(L != NULL, "hook graph builds");
    if (!L) { lancius_graph_destroy(g); return; }
    double xd[4] = {0.5, -1.0, 2.0, 0.25};
    double wd[2] = {3.0, -2.0};
    X->runtime_data = xd;
    W->runtime_data = wd;
    lancius_training_graph* tg = lancius_ir_autodiff(g, L);
    lancius_schedule* bwd = tg ? lancius_ir_schedule(tg->graph) : NULL;
    CHECK(tg && bwd, "hook backward schedules");
    if (tg && bwd) {
        lancius_arena_reset(sc);
        lancius_schedule_execute(bwd, sc);
        size_t live = 0;
        for (uint32_t i = 0; i < tg->max_id; i++)
            if (tg->grad_nodes[i] && tg->grad_nodes[i]->runtime_data) live++;

        hook_ctx_t h = {0, 0.5};
        CHECK(lancius_training_graph_add_grad_hook(tg, cap_hook, &h) == 0, "hook registered");
        CHECK(lancius_training_graph_apply_grad_hooks(tg) == 0, "hooks apply");
        CHECK(h.calls == live, "the hook saw every harvested gradient");
        int capped = 1;
        for (uint32_t i = 0; i < tg->max_id; i++) {
            lancius_node* gn = tg->grad_nodes[i];
            if (!gn || !gn->runtime_data) continue;
            size_t n = 0;
            (void)lancius_node_elements_checked(gn, &n);
            for (size_t k = 0; k < n; k++)
                if (fabs(gn->runtime_data[k]) > 0.5 + 1e-15) capped = 0;
        }
        CHECK(capped, "the hook's clipping is visible in the grads");

        CHECK(lancius_training_graph_add_grad_hook(tg, abort_hook, NULL) == 0, "abort hook registered");
        lancius_clear_error();
        CHECK(lancius_training_graph_apply_grad_hooks(tg) != 0, "an aborting hook fails the pass");
        CHECK(lancius_get_error() != LANCIUS_ERROR_OK, "abort sets an error");

        int rc = 0;
        for (int i = 0; i < 8; i++) rc = lancius_training_graph_add_grad_hook(tg, cap_hook, &h);
        CHECK(rc != 0, "the hook list is bounded");
    }
    if (bwd) lancius_schedule_destroy(bwd);
    if (tg) lancius_training_graph_destroy(tg);
    lancius_graph_destroy(g);
}

int main(void) {
    printf("TRAIN BACKWARD AUDIT (R3-2)\n");
    sc = lancius_arena_create(64 * 1024 * 1024);
    t_transpose_batched();
    t_gelu();
    t_layernorm();
    t_rmsnorm();
    t_matmul_batched();
    t_broadcast_vjp();
    t_higher_order();
    t_per_sample();
    t_grad_hooks();
    lancius_arena_destroy(sc);
    printf("TRAIN BACKWARD AUDIT COMPLETE: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
