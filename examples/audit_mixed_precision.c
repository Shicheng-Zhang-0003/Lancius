/*
 * audit_mixed_precision: FP32 activation storage with exact FP64 compute.
 *
 * The policy: intermediate nodes may be stored as FP32 (half the memory),
 * but every op still computes in FP64 on widened operands. Weights, the loss
 * and harvested gradients stay FP64, so no loss scaling is involved.
 *
 * Checks:
 *   1. graph policy API (marks activations, leaves INPUT/CONST, rejects bad)
 *   2. forward equivalence: the same graph in FP64 vs FP32 storage agrees
 *      within the accumulated rounding budget
 *   3. single-op exactness: an FP32-stored op equals the FP64 result rounded
 *      to float, bit for bit
 *   4. mixed autodiff: loss and gradient outputs stay FP64, intermediates
 *      are FP32, and one-step gradients match the FP64 graph
 *   5. training equivalence: SGD steps on a linear-regression loss end at
 *      the same place (within rounding) for both modes
 *   6. parallel execution of a mixed graph is bit-identical to serial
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
    if (!cond) {
        g_fails++;
        printf("  FAIL: %s\n", what);
    }
}

static void check_close(double got, double want, double tol, const char* what) {
    g_checks++;
    double err = fabs(got - want);
    if (!(err <= tol * (1.0 + fabs(want)))) {
        g_fails++;
        printf("  FAIL: %s (got %.17g want %.17g err %.3e)\n", what, got, want, err);
    }
}

static void fill_rand(double* p, size_t n, unsigned seed) {
    unsigned x = seed;
    for (size_t i = 0; i < n; i++) {
        x = x * 1664525u + 1013904223u;
        p[i] = ((double)(x >> 8) / 16777216.0) - 0.5;
    }
}

static size_t nelems(const lancius_node* n) {
    size_t e = 1;
    for (uint8_t i = 0; i < n->ndim; i++) e *= n->shape[i];
    return e;
}

static int exec(lancius_schedule* s, lancius_arena* ar) {
    /* Arena-owned results are invalid after an arena reset; drop every
       activation pointer (INPUT/CONST are externally owned and kept). */
    for (uint32_t w = 0; w < s->wave_count; w++)
        for (uint32_t k = 0; k < s->waves[w].node_count; k++) {
            lancius_node* n = s->waves[w].nodes[k];
            if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) continue;
            n->runtime_data = NULL;
            n->runtime_data_f32 = NULL;
        }
    lancius_clear_error();
    lancius_schedule_execute(s, ar);
    return lancius_get_error() == LANCIUS_ERROR_OK ? 0 : -1;
}

/* -------------------- 1. graph policy -------------------- */
static void audit_policy(void) {
    printf("[1/6] graph policy API\n");
    lancius_graph* g = lancius_graph_create();
    lancius_node* A = lancius_input(g, 2, 2);
    lancius_node* B = lancius_input(g, 2, 2);
    lancius_node* C = lancius_add(g, A, B);
    lancius_node* K = lancius_const_scalar(g, 2.0, 2);
    lancius_node* D = K ? lancius_mul(g, C, K) : NULL;
    check(A && B && C && K && D, "policy graph builds");
    if (!D) { lancius_graph_destroy(g); return; }

    size_t changed = lancius_graph_set_activation_dtype(g, LANCIUS_DTYPE_FP32);
    check(changed == 2, "policy marks exactly C and D (consts excluded)");
    check(A->dtype == LANCIUS_DTYPE_FP64 && B->dtype == LANCIUS_DTYPE_FP64,
          "policy leaves INPUT nodes FP64");
    check(C->dtype == LANCIUS_DTYPE_FP32 && D->dtype == LANCIUS_DTYPE_FP32,
          "policy marks intermediate nodes FP32");

    check(lancius_graph_set_activation_dtype(g, LANCIUS_DTYPE_FP64) == 2,
          "policy can switch back to FP64");
    check(C->dtype == LANCIUS_DTYPE_FP64 && D->dtype == LANCIUS_DTYPE_FP64,
          "switch back restores FP64");

    lancius_clear_error();
    check(lancius_graph_set_activation_dtype(g, LANCIUS_DTYPE_INT8) == 0,
          "policy rejects INT8");
    check(lancius_get_error() == LANCIUS_ERROR_UNSUPPORTED_DTYPE,
          "policy INT8 error is UNSUPPORTED_DTYPE");
    lancius_clear_error();
    check(lancius_graph_set_activation_dtype(NULL, LANCIUS_DTYPE_FP32) == 0,
          "policy rejects NULL graph");
    check(lancius_get_error() == LANCIUS_ERROR_NULL_PTR, "policy NULL error is NULL_PTR");
    lancius_graph_destroy(g);
}

/* -------------------- 2. forward equivalence -------------------- */
typedef struct {
    lancius_graph* g;
    lancius_schedule* s;
    lancius_arena* ar;
    lancius_node* A;
    lancius_node* B;
    lancius_node* G;
    lancius_node* out;
} fwd_fixture;

static int build_fwd(fwd_fixture* f, int fp32) {
    memset(f, 0, sizeof(*f));
    f->g = lancius_graph_create();
    if (!f->g) return -1;
    f->A = lancius_input(f->g, 4, 4);
    f->B = lancius_input(f->g, 4, 4);
    f->G = lancius_input(f->g, 1, 4);
    lancius_node* h1 = (f->A && f->B) ? lancius_matmul(f->g, f->A, f->B) : NULL;
    lancius_node* h2 = h1 ? lancius_rmsnorm(f->g, h1, f->G) : NULL;
    lancius_node* h3 = h2 ? lancius_gelu(f->g, h2) : NULL;
    lancius_node* h4 = h3 ? lancius_softmax(f->g, h3) : NULL;
    f->out = (h4 && h1) ? lancius_add(f->g, h4, h1) : NULL;
    if (!f->out) return -1;
    if (fp32) lancius_graph_set_activation_dtype(f->g, LANCIUS_DTYPE_FP32);
    f->s = lancius_ir_schedule(f->g);
    f->ar = lancius_arena_create(16 * 1024 * 1024);
    return (f->s && f->ar) ? 0 : -1;
}

static void destroy_fwd(fwd_fixture* f) {
    if (f->s) lancius_schedule_destroy(f->s);
    if (f->ar) lancius_arena_destroy(f->ar);
    if (f->g) lancius_graph_destroy(f->g);
}

static void audit_forward_equiv(void) {
    printf("[2/6] forward equivalence (FP64 vs FP32 storage)\n");
    double a[16], b[16], gam[4];
    fill_rand(a, 16, 11);
    fill_rand(b, 16, 22);
    fill_rand(gam, 4, 33);

    fwd_fixture f64, f32;
    if (build_fwd(&f64, 0) != 0 || build_fwd(&f32, 1) != 0) {
        check(0, "forward fixtures build");
        destroy_fwd(&f64);
        destroy_fwd(&f32);
        return;
    }
    for (int k = 0; k < 2; k++) {
        fwd_fixture* f = k ? &f32 : &f64;
        f->A->runtime_data = a;
        f->B->runtime_data = b;
        f->G->runtime_data = gam;
    }
    int ok1 = exec(f64.s, f64.ar) == 0;
    int ok2 = exec(f32.s, f32.ar) == 0;
    check(ok1 && ok2, "both forward graphs execute");
    if (ok1 && ok2) {
        size_t n = nelems(f64.out);
        double worst = 0.0;
        for (size_t i = 0; i < n; i++) {
            double d = fabs(f64.out->runtime_data[i] - (double)f32.out->runtime_data_f32[i]);
            if (d > worst) worst = d;
        }
        /* Four FP32 roundings, values O(1): 1e-5 is a generous, honest budget. */
        check(worst < 1e-5, "FP32-storage output matches FP64 within rounding");
        if (worst >= 1e-5) printf("        max abs diff %.3e\n", worst);
        check(f32.out->runtime_data_f32 != NULL && f32.out->runtime_data == NULL,
              "FP32-stored node keeps its result in runtime_data_f32");
    }
    destroy_fwd(&f64);
    destroy_fwd(&f32);
}

/* -------------------- 3. single-op exactness -------------------- */
static void audit_exact_rounding(void) {
    printf("[3/6] single-op exactness\n");
    enum { N = 8 };
    float in32[N];
    double in64[N], out64[N];
    unsigned x = 77;
    for (int i = 0; i < N; i++) {
        x = x * 1664525u + 1013904223u;
        in32[i] = (float)(((double)(x >> 8) / 16777216.0) - 0.5);
        in64[i] = (double)in32[i]; /* exactly the widened operands */
    }

    lancius_graph* g = lancius_graph_create();
    lancius_node* X = lancius_input(g, N, 1);
    lancius_node* Y = X ? lancius_gelu(g, X) : NULL;
    check(Y != NULL, "exactness graph builds");
    if (!Y) { lancius_graph_destroy(g); return; }
    X->runtime_data = in64;
    Y->dtype = LANCIUS_DTYPE_FP32;
    if (Y->rt) Y->rt->dtype = LANCIUS_DTYPE_FP32;
    lancius_schedule* s = lancius_ir_schedule(g);
    lancius_arena* ar = lancius_arena_create(8 * 1024 * 1024);
    check(s && ar, "exactness schedule allocates");
    if (s && ar && exec(s, ar) == 0) {
        kernel_gelu(out64, in64, N);
        int exact = 1;
        for (int i = 0; i < N; i++)
            if (Y->runtime_data_f32[i] != (float)out64[i]) exact = 0;
        check(exact, "FP32-stored GELU is the FP64 result rounded to float");
    } else {
        check(0, "exactness graph executes");
    }
    if (s) lancius_schedule_destroy(s);
    if (ar) lancius_arena_destroy(ar);
    lancius_graph_destroy(g);
}

/* -------------------- 4/5. mixed autodiff + training -------------------- */
typedef struct {
    lancius_graph* g;
    lancius_node *X, *W, *Y;
    lancius_node* loss;
    lancius_schedule* fwd;
    lancius_arena* ar;
} reg_fixture;

/* loss = mean((X @ W - Y)^2), shape [8,4] @ [4,1] -> [8,1]. */
static int build_reg(reg_fixture* f) {
    memset(f, 0, sizeof(*f));
    f->g = lancius_graph_create();
    if (!f->g) return -1;
    f->X = lancius_input(f->g, 8, 4);
    f->W = lancius_input(f->g, 4, 1);
    f->Y = lancius_input(f->g, 8, 1);
    lancius_node* pred = (f->X && f->W) ? lancius_matmul(f->g, f->X, f->W) : NULL;
    lancius_node* diff = (pred && f->Y) ? lancius_sub(f->g, pred, f->Y) : NULL;
    lancius_node* sq = diff ? lancius_mul(f->g, diff, diff) : NULL;
    lancius_node* tot = sq ? lancius_sum(f->g, sq) : NULL;
    lancius_node* inv = lancius_const_scalar(f->g, 1.0 / 8.0, 2);
    f->loss = (tot && inv) ? lancius_mul(f->g, tot, inv) : NULL;
    if (!f->loss) return -1;
    f->fwd = lancius_ir_schedule(f->g);
    f->ar = lancius_arena_create(16 * 1024 * 1024);
    return (f->fwd && f->ar) ? 0 : -1;
}

static void destroy_reg(reg_fixture* f) {
    if (f->fwd) lancius_schedule_destroy(f->fwd);
    if (f->ar) lancius_arena_destroy(f->ar);
    if (f->g) lancius_graph_destroy(f->g);
}

static void audit_mixed_autodiff(void) {
    printf("[4/6] mixed autodiff contract\n");
    double xd[32], wd[4], yd[8];
    fill_rand(xd, 32, 44);
    fill_rand(wd, 4, 55);
    fill_rand(yd, 8, 66);

    reg_fixture f;
    if (build_reg(&f) != 0) { check(0, "regression fixture builds"); destroy_reg(&f); return; }
    f.X->runtime_data = xd;
    f.W->runtime_data = wd;
    f.Y->runtime_data = yd;

    lancius_training_graph* tg64 = lancius_ir_autodiff(f.g, f.loss);
    lancius_training_graph* tg32 = lancius_ir_autodiff_mixed(f.g, f.loss, LANCIUS_DTYPE_FP32);
    check(tg64 != NULL, "FP64 autodiff builds");
    check(tg32 != NULL, "mixed autodiff builds");
    if (tg64 && tg32) {
        check(tg32->loss_node && tg32->loss_node->dtype == LANCIUS_DTYPE_FP64,
              "mixed loss node stays FP64");
        int grads64 = 1, f32_seen = 0;
        for (uint32_t i = 0; i < tg32->max_id; i++) {
            lancius_node* gn = tg32->grad_nodes[i];
            if (gn && gn->dtype != LANCIUS_DTYPE_FP64) grads64 = 0;
        }
        check(grads64, "mixed harvested gradients stay FP64");
        for (uint32_t i = 0; i < tg32->graph->node_count; i++) {
            lancius_node* n = tg32->graph->nodes[i];
            if (n && n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST &&
                n->op != LANCIUS_OP_NOP && n->dtype == LANCIUS_DTYPE_FP32) f32_seen = 1;
        }
        check(f32_seen, "mixed graph has FP32-stored intermediates");

        lancius_schedule* b64 = lancius_ir_schedule(tg64->graph);
        lancius_schedule* b32 = lancius_ir_schedule(tg32->graph);
        check(b64 && b32, "both backward schedules build");
        if (b64 && b32) {
            int ok1 = exec(b64, f.ar) == 0;
            double l64 = ok1 && tg64->loss_node->runtime_data ? tg64->loss_node->runtime_data[0] : NAN;
            double g64v = ok1 && tg64->grad_nodes[f.W->id] && tg64->grad_nodes[f.W->id]->runtime_data
                        ? tg64->grad_nodes[f.W->id]->runtime_data[0] : NAN;
            int ok2 = exec(b32, f.ar) == 0;
            double l32 = ok2 && tg32->loss_node->runtime_data ? tg32->loss_node->runtime_data[0] : NAN;
            double g32v = ok2 && tg32->grad_nodes[f.W->id] && tg32->grad_nodes[f.W->id]->runtime_data
                        ? tg32->grad_nodes[f.W->id]->runtime_data[0] : NAN;
            check(ok1 && ok2, "both backward graphs execute");
            check_close(l32, l64, 1e-5, "mixed loss matches FP64");
            check_close(g32v, g64v, 1e-5, "mixed dW matches FP64");
        }
        if (b64) lancius_schedule_destroy(b64);
        if (b32) lancius_schedule_destroy(b32);
    }
    lancius_clear_error();
    check(lancius_ir_autodiff_mixed(f.g, f.loss, LANCIUS_DTYPE_INT8) == NULL,
          "mixed autodiff rejects INT8");
    check(lancius_get_error() == LANCIUS_ERROR_UNSUPPORTED_DTYPE,
          "mixed INT8 error is UNSUPPORTED_DTYPE");
    lancius_training_graph* tg_plain = lancius_ir_autodiff_mixed(f.g, f.loss, LANCIUS_DTYPE_FP64);
    check(tg_plain != NULL, "mixed autodiff with FP64 is the plain path");
    if (tg_plain) lancius_training_graph_destroy(tg_plain);

    if (tg64) lancius_training_graph_destroy(tg64);
    if (tg32) lancius_training_graph_destroy(tg32);
    destroy_reg(&f);
}

/* -------------------- 5. training equivalence -------------------- */
static void audit_training_equiv(void) {
    printf("[5/6] training equivalence over SGD steps\n");
    enum { STEPS = 20 };
    double xd[32], yd[8], w_init[4];
    fill_rand(xd, 32, 71);
    fill_rand(yd, 8, 72);
    fill_rand(w_init, 4, 73);

    double w64[4], w32[4];
    memcpy(w64, w_init, sizeof(w64));
    memcpy(w32, w_init, sizeof(w32));

    reg_fixture f;
    if (build_reg(&f) != 0) { check(0, "training fixture builds"); destroy_reg(&f); return; }
    f.X->runtime_data = xd;
    f.Y->runtime_data = yd;
    f.W->runtime_data = w64;

    lancius_training_graph* tg64 = lancius_ir_autodiff(f.g, f.loss);
    lancius_training_graph* tg32 = lancius_ir_autodiff_mixed(f.g, f.loss, LANCIUS_DTYPE_FP32);
    lancius_schedule* b64 = tg64 ? lancius_ir_schedule(tg64->graph) : NULL;
    lancius_schedule* b32 = tg32 ? lancius_ir_schedule(tg32->graph) : NULL;
    check(tg64 && tg32 && b64 && b32, "training graphs and schedules build");
    if (tg64 && tg32 && b64 && b32) {
        const double lr = 0.05;
        int ok = 1;
        for (int step = 0; step < STEPS && ok; step++) {
            f.W->runtime_data = w64;
            lancius_arena_reset(f.ar);
            if (exec(b64, f.ar) != 0) { ok = 0; break; }
            double g64[4];
            lancius_node* gn64 = tg64->grad_nodes[f.W->id];
            if (!gn64 || !gn64->runtime_data) { ok = 0; break; }
            memcpy(g64, gn64->runtime_data, sizeof(g64));

            f.W->runtime_data = w32;
            lancius_arena_reset(f.ar);
            if (exec(b32, f.ar) != 0) { ok = 0; break; }
            double g32[4];
            lancius_node* gn32 = tg32->grad_nodes[f.W->id];
            if (!gn32 || !gn32->runtime_data) { ok = 0; break; }
            memcpy(g32, gn32->runtime_data, sizeof(g32));

            for (int i = 0; i < 4; i++) {
                w64[i] -= lr * g64[i];
                w32[i] -= lr * g32[i];
            }
        }
        check(ok, "both training loops step");
        if (ok) {
            double worst = 0.0;
            for (int i = 0; i < 4; i++) {
                double d = fabs(w64[i] - w32[i]);
                if (d > worst) worst = d;
            }
            check(worst < 1e-3, "mixed SGD tracks FP64 SGD within rounding");
            if (worst >= 1e-3) printf("        max |dW| %.3e\n", worst);

            /* And the loss really went down. */
            f.W->runtime_data = w64;
            lancius_arena_reset(f.ar);
            double l1 = NAN, l0 = NAN;
            if (exec(f.fwd, f.ar) == 0 && f.loss->runtime_data) l1 = f.loss->runtime_data[0];
            memcpy(w64, w_init, sizeof(w64));
            lancius_arena_reset(f.ar);
            if (exec(f.fwd, f.ar) == 0 && f.loss->runtime_data) l0 = f.loss->runtime_data[0];
            check(isfinite(l0) && isfinite(l1) && l1 < l0, "training reduces the loss");
        }
    }
    if (b64) lancius_schedule_destroy(b64);
    if (b32) lancius_schedule_destroy(b32);
    if (tg64) lancius_training_graph_destroy(tg64);
    if (tg32) lancius_training_graph_destroy(tg32);
    destroy_reg(&f);
}

/* -------------------- 6. parallel parity -------------------- */
static void audit_parallel_parity(void) {
    printf("[6/6] parallel execution of a mixed graph\n");
    double a[16], b[16], gam[4];
    fill_rand(a, 16, 91);
    fill_rand(b, 16, 92);
    fill_rand(gam, 4, 93);

    fwd_fixture par, ser;
    if (build_fwd(&par, 1) != 0 || build_fwd(&ser, 1) != 0) {
        check(0, "parallel fixtures build");
        destroy_fwd(&par);
        destroy_fwd(&ser);
        return;
    }
    for (int k = 0; k < 2; k++) {
        fwd_fixture* f = k ? &ser : &par;
        f->A->runtime_data = a;
        f->B->runtime_data = b;
        f->G->runtime_data = gam;
    }
    lancius_pool* pool = lancius_pool_create(4);
    check(pool != NULL, "thread pool creates");
    if (pool) {
        lancius_clear_error();
        lancius_schedule_execute_parallel(par.s, par.ar, pool);
        int okp = lancius_get_error() == LANCIUS_ERROR_OK;
        int oks = exec(ser.s, ser.ar) == 0;
        check(okp && oks, "parallel and serial runs execute");
        if (okp && oks) {
            size_t n = nelems(ser.out);
            int identical = 1;
            for (size_t i = 0; i < n; i++)
                if (ser.out->runtime_data_f32[i] != par.out->runtime_data_f32[i]) identical = 0;
            check(identical, "parallel mixed execution is bit-identical to serial");
        }
        lancius_pool_destroy(pool);
    }
    destroy_fwd(&par);
    destroy_fwd(&ser);
}

int main(void) {
    printf("================================================================\n");
    printf("  Lancius mixed-precision audit\n");
    printf("================================================================\n");
    audit_policy();
    audit_forward_equiv();
    audit_exact_rounding();
    audit_mixed_autodiff();
    audit_training_equiv();
    audit_parallel_parity();
    printf("================================================================\n");
    printf("  MIXED PRECISION AUDIT COMPLETE: %d checks, %d failures\n", g_checks, g_fails);
    printf("================================================================\n");
    return g_fails == 0 ? 0 : 1;
}
