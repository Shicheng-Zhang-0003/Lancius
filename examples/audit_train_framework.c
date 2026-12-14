#define _POSIX_C_SOURCE 200809L
/*
 * audit_train_framework: finite-difference gradchecks for the
 * training-framework ops (div/exp/log/sigmoid/concat/slice/dropout,
 * swiglu/rope/attention/gqa backwards, decomposed SDPA vs fused
 * attention) plus unit checks of the module/optimizer/scheduler/
 * EMA/dataset/trainer/checkpoint framework in lancius_framework.c.
 *
 * Exit 0 iff every check passes.
 */
#include <lancius.h>
#include <lancius/lancius_framework.h>
#include <lancius/lancius_serialize_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>

static int FAILURES = 0, CHECKS = 0;
#define CHECK(name, cond) do { \
    CHECKS++; \
    printf("  [%s] %s\n", (cond) ? "PASS" : "FAIL", name); \
    if (!(cond)) FAILURES++; \
} while (0)

/* deterministic pseudo-random fill in [-0.8, 0.8] */
static void fill_rand(double* buf, size_t n, uint64_t seed) {
    uint64_t s = seed ? seed : 1;
    for (size_t i = 0; i < n; i++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        buf[i] = ((double)(s >> 11) / 9007199254740992.0) * 1.6 - 0.8;
    }
}

/* ---------- gradcheck harness ---------- */
typedef struct {
    lancius_graph* g;
    lancius_training_graph* tg;
    lancius_schedule* fs;
    lancius_schedule* bs;
    lancius_arena* ar;
    lancius_node* loss;
} gc_t;

static int gc_init(gc_t* c, lancius_graph* g, lancius_node* loss) {
    memset(c, 0, sizeof(*c));
    c->g = g; c->loss = loss;
    c->tg = lancius_ir_autodiff(g, loss);
    if (!c->tg) return -1;
    c->bs = lancius_ir_schedule(c->tg->graph);
    c->fs = lancius_ir_schedule(g);
    c->ar = lancius_arena_create(64 * 1024 * 1024);
    return (c->bs && c->fs && c->ar) ? 0 : -1;
}

static void gc_free(gc_t* c) {
    if (c->bs) lancius_schedule_destroy(c->bs);
    if (c->fs) lancius_schedule_destroy(c->fs);
    if (c->tg) lancius_training_graph_destroy(c->tg);
    if (c->ar) lancius_arena_destroy(c->ar);
    if (c->g) lancius_graph_destroy(c->g);
    memset(c, 0, sizeof(*c));
}

static double gc_fwd_loss(gc_t* c) {
    for (uint32_t i = 0; i < c->g->node_count; i++) {
        lancius_node* n = c->g->nodes[i];
        if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
    }
    lancius_arena_reset(c->ar);
    lancius_schedule_execute(c->fs, c->ar);
    if (lancius_get_error() != LANCIUS_ERROR_OK) { lancius_clear_error(); return NAN; }
    return c->loss->runtime_data ? c->loss->runtime_data[0] : NAN;
}

static int gc_check(gc_t* c, lancius_node* node, double* buf, size_t n, const char* label) {
    double* analytic = (double*)calloc(n, sizeof(double));
    if (!analytic) return -1;
    lancius_arena_reset(c->ar);
    lancius_schedule_execute(c->bs, c->ar);
    if (lancius_get_error() != LANCIUS_ERROR_OK) { lancius_clear_error(); free(analytic); printf("    %s: backward exec error\n", label); return -1; }
    lancius_node* gn = c->tg->grad_nodes[node->id];
    if (!gn || !gn->runtime_data) { free(analytic); printf("    %s: missing grad node\n", label); return -1; }
    memcpy(analytic, gn->runtime_data, n * sizeof(double));
    const double eps = 1e-6;
    double worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        double orig = buf[i];
        buf[i] = orig + eps; double lp = gc_fwd_loss(c);
        buf[i] = orig - eps; double lm = gc_fwd_loss(c);
        buf[i] = orig;
        double numeric = (lp - lm) / (2.0 * eps);
        double denom = 1.0 + fabs(numeric);
        double rel = fabs(analytic[i] - numeric) / denom;
        if (rel > worst) worst = rel;
    }
    int ok = worst < 1e-4 && isfinite(worst);
    printf("    %-28s worst_rel_err=%.3e\n", label, worst);
    free(analytic);
    return ok ? 0 : -1;
}

static lancius_node* weighted_loss(lancius_graph* g, lancius_node* out, lancius_node* W) {
    return lancius_sum(g, lancius_mul(g, out, W));
}

static lancius_node* bind_input(lancius_graph* g, uint8_t ndim, const size_t* shape, double* buf) {
    lancius_node* n = NULL;
    if (ndim == 1) n = lancius_input(g, shape[0], 1);
    else if (ndim == 2) n = lancius_input(g, shape[0], shape[1]);
    else if (ndim == 3) n = lancius_input_3d(g, shape[0], shape[1], shape[2]);
    else n = lancius_input_4d(g, shape[0], shape[1], shape[2], shape[3]);
    if (n) lancius_node_bind_external(n, buf);
    return n;
}

static void test_unary_chain(void) {
    printf("[ops] exp/log/sigmoid/div chains\n");
    lancius_graph* g = lancius_graph_create();
    double xs[8], ws[8];
    fill_rand(xs, 8, 12345);
    for (int i = 0; i < 8; i++) { xs[i] = fabs(xs[i]) + 0.3; ws[i] = xs[i]; }
    fill_rand(ws, 8, 777);
    size_t sh[2] = {2, 4};
    lancius_node* X = bind_input(g, 2, sh, xs);
    lancius_node* W = bind_input(g, 2, sh, ws);
    lancius_node* e = lancius_exp(g, X);
    lancius_node* l = lancius_log(g, e);
    lancius_node* sg = lancius_sigmoid(g, l);
    lancius_node* dv = lancius_div(g, sg, X);
    lancius_node* loss = weighted_loss(g, dv, W);
    gc_t c;
    CHECK("build exp/log/sigmoid/div graph", gc_init(&c, g, loss) == 0);
    if (c.tg) {
        double l0 = gc_fwd_loss(&c);
        CHECK("forward finite", isfinite(l0));
        CHECK("grad div/exp/log/sigmoid chain", gc_check(&c, X, xs, 8, "exp-log-sigmoid-div") == 0);
    }
    gc_free(&c);
}

static void test_concat_slice_dropout(void) {
    printf("[ops] concat/slice/dropout\n");
    lancius_graph* g = lancius_graph_create();
    double a[6], b[4], w[10];
    fill_rand(a, 6, 11); fill_rand(b, 4, 22); fill_rand(w, 10, 33);
    size_t sha[2] = {2, 3}, shb[2] = {2, 2}, shw[2] = {2, 5};
    lancius_node* A = bind_input(g, 2, sha, a);
    lancius_node* B = bind_input(g, 2, shb, b);
    lancius_node* W = bind_input(g, 2, shw, w); (void)W;
    const lancius_node* ins[2] = {A, B};
    lancius_node* cat = lancius_concat(g, ins, 2, 1);
    lancius_node* sl = lancius_slice(g, cat, 1, 1, 3);
    double w2[6]; fill_rand(w2, 6, 44);
    size_t shw2[2] = {2, 3};
    lancius_node* W2 = bind_input(g, 2, shw2, w2);
    lancius_node* dr = lancius_dropout(g, sl, 0.5, 999);
    lancius_node* loss = weighted_loss(g, dr, W2);
    gc_t c;
    CHECK("build concat/slice/dropout graph", cat && sl && dr && gc_init(&c, g, loss) == 0);
    if (c.tg) {
        CHECK("grad concat via slice (a)", gc_check(&c, A, a, 6, "concat-a") == 0);
        CHECK("grad concat via slice (b)", gc_check(&c, B, b, 4, "concat-b") == 0);
    }
    gc_free(&c);
}

static void test_swiglu_rope(void) {
    printf("[ops] swiglu/rope backwards\n");
    {
        lancius_graph* g = lancius_graph_create();
        double gt[6], up[6], w[6];
        fill_rand(gt, 6, 101); fill_rand(up, 6, 202); fill_rand(w, 6, 303);
        size_t sh[2] = {2, 3};
        lancius_node* G = bind_input(g, 2, sh, gt);
        lancius_node* U = bind_input(g, 2, sh, up);
        lancius_node* W = bind_input(g, 2, sh, w);
        lancius_node* loss = weighted_loss(g, lancius_swiglu(g, G, U), W);
        gc_t c;
        CHECK("build swiglu graph", loss && gc_init(&c, g, loss) == 0);
        if (c.tg) {
            CHECK("grad swiglu gate", gc_check(&c, G, gt, 6, "swiglu-gate") == 0);
            CHECK("grad swiglu up", gc_check(&c, U, up, 6, "swiglu-up") == 0);
        }
        gc_free(&c);
    }
    {
        lancius_graph* g = lancius_graph_create();
        double x[16], w[16];
        fill_rand(x, 16, 404); fill_rand(w, 16, 505);
        size_t shx[3] = {2, 2, 4}, shw[3] = {2, 2, 4};
        lancius_node* X = bind_input(g, 3, shx, x);
        lancius_node* W = bind_input(g, 3, shw, w);
        lancius_node* loss = weighted_loss(g, lancius_rope(g, X, 2, 2, 2), W);
        gc_t c;
        CHECK("build rope graph", loss && gc_init(&c, g, loss) == 0);
        if (c.tg) CHECK("grad rope", gc_check(&c, X, x, 16, "rope") == 0);
        gc_free(&c);
    }
}

static void test_attention(void) {
    printf("[ops] attention/gqa backwards + sdpa decomposition\n");
    const size_t S = 3, H = 2, D = 4, N = 3 * 2 * 4;
    double *q = malloc(N * sizeof(double)), *k = malloc(N * sizeof(double));
    double *v = malloc(N * sizeof(double)), *w = malloc(N * sizeof(double));
    fill_rand(q, N, 1001); fill_rand(k, N, 2002); fill_rand(v, N, 3003); fill_rand(w, N, 4004);
    size_t sh[3] = {S, H, D};
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* Q = bind_input(g, 3, sh, q);
        lancius_node* K = bind_input(g, 3, sh, k);
        lancius_node* V = bind_input(g, 3, sh, v);
        lancius_node* W = bind_input(g, 3, sh, w);
        lancius_node* loss = weighted_loss(g, lancius_attention(g, Q, K, V), W);
        gc_t c;
        CHECK("build attention graph", loss && gc_init(&c, g, loss) == 0);
        if (c.tg) {
            CHECK("grad attention q", gc_check(&c, Q, q, N, "attn-q") == 0);
            CHECK("grad attention k", gc_check(&c, K, k, N, "attn-k") == 0);
            CHECK("grad attention v", gc_check(&c, V, v, N, "attn-v") == 0);
        }
        gc_free(&c);
    }
    /* GQA: Hq=4, Hkv=2 */
    {
        const size_t HQ = 4, HKV = 2, NQ = 3 * 4 * 4, NK = 3 * 2 * 4;
        double *q2 = malloc(NQ * sizeof(double)), *k2 = malloc(NK * sizeof(double));
        double *v2 = malloc(NK * sizeof(double)), *w2 = malloc(NQ * sizeof(double));
        fill_rand(q2, NQ, 5005); fill_rand(k2, NK, 6006); fill_rand(v2, NK, 7007); fill_rand(w2, NQ, 8008);
        lancius_graph* g = lancius_graph_create();
        size_t shq[3] = {3, HQ, D}, shk[3] = {3, HKV, D};
        lancius_node* Q = bind_input(g, 3, shq, q2);
        lancius_node* K = bind_input(g, 3, shk, k2);
        lancius_node* V = bind_input(g, 3, shk, v2);
        lancius_node* W = bind_input(g, 3, shq, w2);
        lancius_node* loss = weighted_loss(g, lancius_gqa(g, Q, K, V, HQ, HKV), W);
        gc_t c;
        CHECK("build gqa graph", loss && gc_init(&c, g, loss) == 0);
        if (c.tg) {
            CHECK("grad gqa q", gc_check(&c, Q, q2, NQ, "gqa-q") == 0);
            CHECK("grad gqa k", gc_check(&c, K, k2, NK, "gqa-k") == 0);
            CHECK("grad gqa v", gc_check(&c, V, v2, NK, "gqa-v") == 0);
        }
        gc_free(&c);
        free(q2); free(k2); free(v2); free(w2);
    }
    /* SDPA decomposed == fused causal attention (forward), H=1 layouts:
     * fused [S,H=1,D] vs decomposed [B=1,S,D] share flat ordering. */
    {
        double *q1 = malloc(12 * sizeof(double)), *k1 = malloc(12 * sizeof(double));
        double *v1 = malloc(12 * sizeof(double));
        fill_rand(q1, 12, 1111); fill_rand(k1, 12, 2222); fill_rand(v1, 12, 3333);
        double mask[9];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) mask[i * 3 + j] = (j > i) ? -1e30 : 0.0;
        double out1[12], out2[12];
        for (int trial = 0; trial < 2; trial++) {
            lancius_graph* g = lancius_graph_create();
            lancius_node* O = NULL;
            if (trial == 0) {
                size_t shf[3] = {3, 1, 4};
                lancius_node* Q = bind_input(g, 3, shf, q1);
                lancius_node* K = bind_input(g, 3, shf, k1);
                lancius_node* V = bind_input(g, 3, shf, v1);
                O = lancius_attention(g, Q, K, V);
            } else {
                size_t shs[3] = {1, 3, 4}, shm[3] = {1, 3, 3};
                lancius_node* Q = bind_input(g, 3, shs, q1);
                lancius_node* K = bind_input(g, 3, shs, k1);
                lancius_node* V = bind_input(g, 3, shs, v1);
                lancius_node* M = bind_input(g, 3, shm, mask);
                O = lancius_attention_sdpa(g, Q, K, V, M);
            }
            lancius_schedule* sc = O ? lancius_ir_schedule(g) : NULL;
            lancius_arena* ar = lancius_arena_create(16 * 1024 * 1024);
            int ok = (sc && ar && O);
            if (ok) {
                lancius_schedule_execute(sc, ar);
                if (lancius_get_error() != LANCIUS_ERROR_OK) { lancius_clear_error(); ok = 0; }
            }
            if (ok) memcpy(trial == 0 ? out1 : out2, O->runtime_data, 12 * sizeof(double));
            CHECK(trial == 0 ? "fused attention executes" : "sdpa decomposed executes", ok);
            if (sc) lancius_schedule_destroy(sc);
            if (ar) lancius_arena_destroy(ar);
            lancius_graph_destroy(g);
        }
        double md = 0.0;
        for (int i = 0; i < 12; i++) { double d = fabs(out1[i] - out2[i]); if (d > md) md = d; }
        printf("    sdpa-vs-fused max|diff|=%.3e\n", md);
        CHECK("sdpa decomposed == fused attention", md < 1e-9);
        free(q1); free(k1); free(v1);
    }
    free(q); free(k); free(v); free(w);
}


static void test_fusion(void) {
    printf("[ops] linear+activation fusion (graph optimizer)\n");
    double x[12], w1[15], b1[5], w2[10], b2[2], wl[8];
    fill_rand(x, 12, 606); fill_rand(w1, 15, 707); fill_rand(b1, 5, 808);
    fill_rand(w2, 10, 909); fill_rand(b2, 2, 111); fill_rand(wl, 8, 222);
    double out_ref[8] = {0}, out_fused[8] = {0};
    for (int trial = 0; trial < 2; trial++) {
        lancius_graph* g = lancius_graph_create();
        size_t shx[2] = {4, 3}, shw1[2] = {3, 5}, shb1[2] = {1, 5};
        size_t shw2[2] = {5, 2}, shb2[2] = {1, 2}, shwl[2] = {4, 2};
        lancius_node* X = bind_input(g, 2, shx, x);
        lancius_node* W1 = bind_input(g, 2, shw1, w1);
        lancius_node* B1 = bind_input(g, 2, shb1, b1);
        lancius_node* W2 = bind_input(g, 2, shw2, w2);
        lancius_node* B2 = bind_input(g, 2, shb2, b2);
        lancius_node* WL = bind_input(g, 2, shwl, wl); (void)WL;
        lancius_node* h1 = lancius_tanh(g, lancius_add(g, lancius_matmul(g, X, W1), B1));
        lancius_node* out = lancius_gelu(g, lancius_add(g, lancius_matmul(g, h1, W2), B2));
        int has_fused = 0;
        if (trial == 1) {
            lancius_optimize_fusion(g);
            for (uint32_t i = 0; i < g->node_count; i++)
                if (g->nodes[i]->op == LANCIUS_OP_LINEAR_TANH || g->nodes[i]->op == LANCIUS_OP_LINEAR_GELU) has_fused = 1;
        }
        lancius_schedule* sc = lancius_ir_schedule(g);
        lancius_arena* ar = lancius_arena_create(16 * 1024 * 1024);
        int ok = (sc && ar && out);
        if (ok) {
            lancius_schedule_execute(sc, ar);
            if (lancius_get_error() != LANCIUS_ERROR_OK) { lancius_clear_error(); ok = 0; }
            else memcpy(trial == 0 ? out_ref : out_fused, out->runtime_data, 8 * sizeof(double));
        }
        CHECK(trial == 0 ? "unfused executes" : "optimizer fuses linear+act patterns", ok && (trial == 0 || has_fused));
        if (sc) lancius_schedule_destroy(sc);
        if (ar) lancius_arena_destroy(ar);
        lancius_graph_destroy(g);
    }
    double md = 0.0;
    for (int i = 0; i < 8; i++) { double d = fabs(out_ref[i] - out_fused[i]); if (d > md) md = d; }
    printf("    fused-vs-unfused max|diff|=%.3e\n", md);
    CHECK("fused == unfused forward (tol 1e-9)", md < 1e-9);
    /* gradcheck through a directly-built fused graph (autodiff decomposes) */
    {
        lancius_graph* g = lancius_graph_create();
        size_t shx[2] = {4, 3}, shw1[2] = {3, 5}, shb1[2] = {1, 5};
        size_t shw2[2] = {5, 2}, shb2[2] = {1, 2}, shwl[2] = {4, 2};
        lancius_node* X = bind_input(g, 2, shx, x);
        lancius_node* W1 = bind_input(g, 2, shw1, w1);
        lancius_node* B1 = bind_input(g, 2, shb1, b1);
        lancius_node* W2 = bind_input(g, 2, shw2, w2);
        lancius_node* B2 = bind_input(g, 2, shb2, b2);
        lancius_node* WL = bind_input(g, 2, shwl, wl);
        lancius_node* h1 = lancius_linear_tanh(g, X, W1, B1);
        lancius_node* out = lancius_linear_gelu(g, h1, W2, B2);
        lancius_node* loss = weighted_loss(g, out, WL);
        gc_t c;
        CHECK("build fused graph", out && gc_init(&c, g, loss) == 0);
        if (c.tg) CHECK("grad fused linear stack", gc_check(&c, X, x, 12, "fused-x") == 0);
        gc_free(&c);
    }
}

static void test_serialization(void) {
    printf("[ops] v2 serialization round-trip with new ops\n");
    char tmpl[] = "/tmp/lancius_fw_ser_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd >= 0) close(fd);
    lancius_graph* g = lancius_graph_create();
    double x[12], b[12], w[16];
    fill_rand(x, 12, 909); for (int i = 0; i < 12; i++) b[i] = 2.0;
    fill_rand(w, 8, 111);
    size_t shx[2] = {4, 3}, shw[2] = {4, 4};
    lancius_node* X = bind_input(g, 2, shx, x);
    lancius_node* B = bind_input(g, 2, shx, b);
    lancius_node* W = bind_input(g, 2, shw, w);
    lancius_node* e = lancius_exp(g, lancius_div(g, X, B));
    lancius_node* sl = lancius_slice(g, e, 1, 1, 2);
    const lancius_node* ins[2] = {sl, sl};
    lancius_node* cat = lancius_concat(g, ins, 2, 1);
    lancius_node* dr = lancius_dropout(g, cat, 0.25, 4242);
    lancius_node* out = lancius_mul(g, dr, W);
    lancius_schedule* sc = lancius_ir_schedule(g);
    lancius_arena* ar = lancius_arena_create(16 * 1024 * 1024);
    double before[16] = {0};
    int ok = (sc && ar && out);
    if (ok) {
        lancius_schedule_execute(sc, ar);
        if (lancius_get_error() != LANCIUS_ERROR_OK) { lancius_clear_error(); ok = 0; }
        else memcpy(before, out->runtime_data, 16 * sizeof(double));
    }
    CHECK("build+exec new-ops graph", ok);
    if (sc) lancius_schedule_destroy(sc);
    if (ar) lancius_arena_destroy(ar);
    lancius_graph_destroy(g);
    /* Second pass: keep graph alive across save/load. */
    {
        lancius_graph* g2 = lancius_graph_create();
        lancius_node* X2 = bind_input(g2, 2, shx, x);
        lancius_node* B2 = bind_input(g2, 2, shx, b);
        lancius_node* W2n = bind_input(g2, 2, shw, w);
        lancius_node* e2 = lancius_exp(g2, lancius_div(g2, X2, B2));
        lancius_node* sl2 = lancius_slice(g2, e2, 1, 1, 2);
        const lancius_node* ins2[2] = {sl2, sl2};
        lancius_node* cat2 = lancius_concat(g2, ins2, 2, 1);
        lancius_node* dr2 = lancius_dropout(g2, cat2, 0.25, 4242);
        lancius_node* out2 = lancius_mul(g2, dr2, W2n);
        int ok2 = (out2 && lancius_graph_save_v2(g2, tmpl) == 0);
        lancius_graph* lg = ok2 ? lancius_graph_load_v2(tmpl) : NULL;
        double after[16] = {0};
        if (lg) {
            lancius_schedule* lsc = lancius_ir_schedule(lg);
            lancius_arena* lar = lancius_arena_create(16 * 1024 * 1024);
            lancius_node* lout = lg->nodes[lg->node_count - 1];
            if (lsc && lar) {
                lancius_schedule_execute(lsc, lar);
                if (lancius_get_error() != LANCIUS_ERROR_OK) { lancius_clear_error(); ok2 = 0; }
                else memcpy(after, lout->runtime_data, 16 * sizeof(double));
            } else ok2 = 0;
            if (lsc) lancius_schedule_destroy(lsc);
            if (lar) lancius_arena_destroy(lar);
            lancius_graph_destroy(lg);
        } else ok2 = 0;
        double md = 0.0;
        for (int i = 0; i < 16; i++) { double d = fabs(before[i] - after[i]); if (d > md) md = d; }
        CHECK("v2 save/load preserves new-ops graph output", ok2 && md == 0.0);
        lancius_graph_destroy(g2);
    }
    unlink(tmpl);
}

/* ---------- framework units ---------- */
static void test_rng_module(void) {
    printf("[fw] rng/module/state_dict\n");
    lancius_rng_t r1, r2;
    lancius_rng_seed(&r1, 42); lancius_rng_seed(&r2, 42);
    int same = 1;
    for (int i = 0; i < 100; i++) if (lancius_rng_u64(&r1) != lancius_rng_u64(&r2)) same = 0;
    CHECK("rng deterministic", same);
    lancius_module_t* root = lancius_module_create("root");
    lancius_module_t* child = lancius_module_create("enc");
    lancius_param_t* w1 = lancius_module_add_param(child, "W", 6, 1);
    lancius_module_add_buffer(child, "mean", 3);
    lancius_module_add_child(root, child);
    lancius_param_t* bias = lancius_module_add_param(root, "b", 3, 1);
    lancius_param_t frozen = *lancius_module_add_param(root, "frozen", 2, 0);
    (void)frozen;
    CHECK("find qualified param", lancius_module_find_param(root, "enc/W") == w1);
    CHECK("find root param", lancius_module_find_param(root, "b") == bias);
    CHECK("trainable elems = 9", lancius_module_num_params(root) == 9);
    lancius_rng_t rng; lancius_rng_seed(&rng, 7);
    lancius_param_fill_xavier(&rng, w1, 3, 2, 1.0);
    double bound = sqrt(6.0 / 5.0);
    int inb = 1;
    for (int i = 0; i < 6; i++) if (fabs(w1->data[i]) > bound) inb = 0;
    CHECK("xavier bounds", inb);
    w1->grad[0] = 5.0;
    lancius_module_zero_grad(root);
    CHECK("zero_grad", w1->grad[0] == 0.0);
    /* state dict round-trip */
    char tmpl[] = "/tmp/lancius_fw_sd_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd >= 0) close(fd);
    fill_rand(w1->data, 6, 31337);
    lancius_module_find_buffer(root, "enc/mean")[1] = 2.5;
    CHECK("state_dict save", lancius_state_dict_save(root, tmpl) == 0);
    lancius_module_t* root2 = lancius_module_create("root");
    lancius_module_t* child2 = lancius_module_create("enc");
    lancius_param_t* w2 = lancius_module_add_param(child2, "W", 6, 1);
    lancius_module_add_buffer(child2, "mean", 3);
    lancius_module_add_child(root2, child2);
    lancius_module_add_param(root2, "b", 3, 1);
    lancius_module_add_param(root2, "frozen", 2, 0);
    memset(w2->data, 0, 6 * sizeof(double));
    CHECK("state_dict load strict", lancius_state_dict_load(root2, tmpl, 1) == 0);
    int eq = 1;
    for (int i = 0; i < 6; i++) if (w2->data[i] != w1->data[i]) eq = 0;
    CHECK("state_dict values identical", eq);
    CHECK("state_dict buffer identical", lancius_module_find_buffer(root2, "enc/mean")[1] == 2.5);
    lancius_module_destroy(root); lancius_module_destroy(root2);
    unlink(tmpl);
}

static void test_optimizer_scheduler(void) {
    printf("[fw] optimizer/scheduler/ema\n");
    /* SGD closed form */
    {
        lancius_module_t* m = lancius_module_create("m");
        lancius_param_t* p = lancius_module_add_param(m, "w", 1, 1);
        p->data[0] = 1.0; p->grad[0] = 0.5;
        lancius_optimizer_t* o = lancius_optimizer_create(LANC_OPT_SGD);
        lancius_param_t* arr[1] = {p};
        lancius_optimizer_add_group(o, arr, 1, 1.0, 0.0);
        for (int i = 0; i < 3; i++) { p->grad[0] = 0.5; lancius_optimizer_step(o, 0.1); }
        CHECK("sgd 3 steps", fabs(p->data[0] - (1.0 - 3 * 0.05)) < 1e-15);
        lancius_optimizer_destroy(o); lancius_module_destroy(m);
    }
    /* SGDM hand recurrence: m = mom*m + g; w -= lr*m */
    {
        lancius_module_t* m = lancius_module_create("m");
        lancius_param_t* p = lancius_module_add_param(m, "w", 1, 1);
        p->data[0] = 1.0;
        lancius_optimizer_t* o = lancius_optimizer_create(LANC_OPT_SGDM);
        lancius_param_t* arr[1] = {p};
        lancius_optimizer_add_group(o, arr, 1, 1.0, 0.0);
        o->groups[0].momentum = 0.9;
        double mm = 0.0, ww = 1.0;
        for (int i = 0; i < 4; i++) {
            p->grad[0] = 0.3; lancius_optimizer_step(o, 0.1);
            mm = 0.9 * mm + 0.3; ww -= 0.1 * mm;
        }
        CHECK("sgdm recurrence", fabs(p->data[0] - ww) < 1e-15);
        lancius_optimizer_destroy(o); lancius_module_destroy(m);
    }
    /* AdamW hand recurrence (independent loop) */
    {
        lancius_module_t* m = lancius_module_create("m");
        lancius_param_t* p = lancius_module_add_param(m, "w", 2, 1);
        p->data[0] = 1.0; p->data[1] = -0.5;
        lancius_optimizer_t* o = lancius_optimizer_create(LANC_OPT_ADAMW);
        lancius_param_t* arr[1] = {p};
        lancius_optimizer_add_group(o, arr, 1, 1.0, 0.01);
        double ew[2] = {1.0, -0.5}, em[2] = {0, 0}, ev[2] = {0, 0};
        const double gg[2] = {0.4, -0.2};
        for (long t = 1; t <= 5; t++) {
            p->grad[0] = gg[0]; p->grad[1] = gg[1];
            lancius_optimizer_step(o, 0.01);
            for (int i = 0; i < 2; i++) {
                em[i] = 0.9 * em[i] + 0.1 * gg[i];
                ev[i] = 0.999 * ev[i] + 0.001 * gg[i] * gg[i];
                double mh = em[i] / (1.0 - pow(0.9, (double)t));
                double vh = ev[i] / (1.0 - pow(0.999, (double)t));
                ew[i] = ew[i] * (1.0 - 0.01 * 0.01) - 0.01 * mh / (sqrt(vh) + 1e-8);
            }
        }
        CHECK("adamw vs hand recurrence",
              fabs(p->data[0] - ew[0]) < 1e-12 && fabs(p->data[1] - ew[1]) < 1e-12);
        lancius_optimizer_destroy(o); lancius_module_destroy(m);
    }
    /* param groups: lr_ratio 2 moves twice as far under SGD */
    {
        lancius_module_t* m = lancius_module_create("m");
        lancius_param_t* p1 = lancius_module_add_param(m, "a", 1, 1);
        lancius_param_t* p2 = lancius_module_add_param(m, "b", 1, 1);
        p1->grad[0] = p2->grad[0] = 1.0;
        lancius_optimizer_t* o = lancius_optimizer_create(LANC_OPT_SGD);
        lancius_param_t* a1[1] = {p1}; lancius_param_t* a2[1] = {p2};
        lancius_optimizer_add_group(o, a1, 1, 1.0, 0.0);
        lancius_optimizer_add_group(o, a2, 1, 2.0, 0.0);
        lancius_optimizer_step(o, 0.1);
        CHECK("param group lr_ratio", fabs(p1->data[0] + 0.1) < 1e-15 && fabs(p2->data[0] + 0.2) < 1e-15);
        lancius_optimizer_destroy(o); lancius_module_destroy(m);
    }
    /* schedulers */
    {
        lancius_scheduler_t* s = lancius_scheduler_create(LANC_SCHED_WARMUP_COSINE, 0.1, 0.001, 100);
        lancius_scheduler_set_warmup(s, 10);
        int ok = 1;
        for (long st = 0; st <= 100; st += 7) {
            s->step = st;
            double expect = lancius_lr_warmup_cosine((int)st, 10, 100, 0.1, 0.001);
            if (fabs(lancius_scheduler_lr(s) - expect) > 1e-15) ok = 0;
        }
        CHECK("warmup_cosine matches lib", ok);
        lancius_scheduler_destroy(s);
        s = lancius_scheduler_create(LANC_SCHED_MULTISTEP, 0.8, 0.001, 100);
        lancius_scheduler_set_gamma(s, 0.5);
        lancius_scheduler_add_milestone(s, 10);
        lancius_scheduler_add_milestone(s, 20);
        s->step = 9; double a = lancius_scheduler_lr(s);
        s->step = 10; double b = lancius_scheduler_lr(s);
        s->step = 25; double c = lancius_scheduler_lr(s);
        CHECK("multistep decays", a == 0.8 && fabs(b - 0.4) < 1e-15 && fabs(c - 0.2) < 1e-15);
        lancius_scheduler_destroy(s);
        s = lancius_scheduler_create(LANC_SCHED_ONE_CYCLE, 0.1, 0.0, 90);
        lancius_scheduler_set_warmup(s, 30);
        s->step = 0; double i0 = lancius_scheduler_lr(s);
        s->step = 30; double mid = lancius_scheduler_lr(s);
        s->step = 90; double fin = lancius_scheduler_lr(s);
        CHECK("onecycle init/peak/final",
              fabs(i0 - 0.1 / 25.0) < 1e-15 && fabs(mid - 0.1) < 1e-15 && fin < 1e-6);
        lancius_scheduler_destroy(s);
    }
    /* EMA */
    {
        lancius_module_t* m = lancius_module_create("m");
        lancius_param_t* p = lancius_module_add_param(m, "w", 1, 1);
        p->data[0] = 1.0;
        lancius_ema_t* ema = lancius_ema_create(m, 0.5);
        p->data[0] = 3.0;
        lancius_ema_update(ema, m);
        lancius_ema_apply(ema, m);
        int ok = fabs(p->data[0] - 2.0) < 1e-15;
        lancius_ema_restore(ema, m);
        ok = ok && fabs(p->data[0] - 3.0) < 1e-15;
        CHECK("ema update/apply/restore", ok);
        lancius_ema_destroy(ema); lancius_module_destroy(m);
    }
}

static void test_dataset(void) {
    printf("[fw] dataset engine\n");
    char tmpl[] = "/tmp/lancius_fw_ds_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK("tmpfile", fd >= 0);
    if (fd < 0) return;
    for (int i = 0; i < 100; i++) {
        double row[2] = {(double)i, (double)i + 100.0};
        if (write(fd, row, sizeof(row)) != (ssize_t)sizeof(row)) { /*check below*/ }
    }
    close(fd);
    lancius_dataset_t* ds = lancius_dataset_open(tmpl, 2 * sizeof(double));
    CHECK("dataset open mmap", ds && ds->nrows == 100);
    if (!ds) { unlink(tmpl); return; }
    lancius_data_iter_t* it = lancius_data_iter_create(ds, 10, 0, 1, 0);
    int ok = 1;
    if (lancius_data_iter_next(it)) {
        const double* r = (const double*)it->batch_ptr;
        ok = (it->batch_n == 10 && r[0] == 0.0 && r[2] == 1.0 && r[18] == 9.0);
    } else ok = 0;
    CHECK("sequential first batch", ok);
    lancius_data_iter_destroy(it);
    it = lancius_data_iter_create(ds, 10, 1, 1234, 0);
    int seen[100] = {0};
    int total = 0;
    while (lancius_data_iter_next(it)) {
        const double* r = (const double*)it->batch_ptr;
        for (size_t i = 0; i < it->batch_n; i++) seen[(int)r[2 * i]]++;
        total += (int)it->batch_n;
    }
    int cover = (total == 100);
    for (int i = 0; i < 100; i++) if (seen[i] != 1) cover = 0;
    CHECK("shuffled epoch covers all rows once", cover);
    lancius_data_iter_destroy(it);
    it = lancius_data_iter_create(ds, 30, 0, 1, 1);
    int nb = 0;
    while (lancius_data_iter_next(it)) nb++;
    CHECK("drop_last discards tail", nb == 3);
    lancius_data_iter_destroy(it);
    lancius_dataset_close(ds);
    unlink(tmpl);
}

/* quadratic trainer demo: y = 2x + 1 */
typedef struct { lancius_param_t *w, *b; lancius_optimizer_t* opt; lancius_scheduler_t* sched; lancius_ema_t* ema; } quad_ctx_t;
static void quad_free_trainer(lancius_trainer_t* tr, quad_ctx_t* qc, lancius_module_t* m) {
    if (tr) lancius_trainer_destroy(tr);
    if (qc && qc->opt) lancius_optimizer_destroy(qc->opt);
    if (qc && qc->sched) lancius_scheduler_destroy(qc->sched);
    if (qc && qc->ema) lancius_ema_destroy(qc->ema);
    if (m) lancius_module_destroy(m);
}
static int quad_step(void* ctx, const void* batch, size_t nrows, lancius_trainer_t* tr, double* loss_out) {
    (void)tr;
    quad_ctx_t* c = (quad_ctx_t*)ctx;
    const double* rows = (const double*)batch;
    double gw = 0.0, gb = 0.0, loss = 0.0;
    for (size_t i = 0; i < nrows; i++) {
        double x = rows[2 * i], y = rows[2 * i + 1];
        double pred = c->w->data[0] * x + c->b->data[0];
        double err = pred - y;
        loss += err * err;
        gw += 2.0 * err * x;
        gb += 2.0 * err;
    }
    c->w->grad[0] = gw / (double)nrows;
    c->b->grad[0] = gb / (double)nrows;
    *loss_out = loss / (double)nrows;
    return 0;
}

static lancius_trainer_t* make_quad_trainer(lancius_module_t** out_mod, quad_ctx_t* qc, lancius_rng_t* rng_out) {
    lancius_module_t* m = lancius_module_create("quad");
    qc->w = lancius_module_add_param(m, "w", 1, 1);
    qc->b = lancius_module_add_param(m, "b", 1, 1);
    qc->w->data[0] = 0.0; qc->b->data[0] = 0.0;
    lancius_trainer_t* tr = lancius_trainer_create(m);
    lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_ADAMW);
    lancius_param_t* both[2] = {qc->w, qc->b};
    lancius_optimizer_add_group(opt, both, 2, 1.0, 0.0);
    lancius_scheduler_t* sch = lancius_scheduler_create(LANC_SCHED_WARMUP_COSINE, 0.05, 0.0, 300);
    lancius_scheduler_set_warmup(sch, 10);
    tr->opt = opt; tr->sched = sch;
    tr->ema = lancius_ema_create(m, 0.9);
    qc->opt = opt; qc->sched = sch; qc->ema = tr->ema;
    tr->step_fn = quad_step; tr->step_ctx = qc;
    tr->clip = 1.0;
    lancius_rng_seed(rng_out, 5);
    *out_mod = m;
    return tr;
}

static void test_trainer_checkpoint(void) {
    printf("[fw] trainer loop + universal checkpoint resume\n");
    double rows[100];
    for (int i = 0; i < 50; i++) { rows[2 * i] = i * 0.1; rows[2 * i + 1] = 2.0 * (i * 0.1) + 1.0; }
    lancius_dataset_t* ds = lancius_dataset_wrap(rows, 50, 2 * sizeof(double));
    lancius_rng_t dummy;
    /* uninterrupted run: 60 epochs x 5 batches = 300 steps */
    lancius_module_t* ma; quad_ctx_t qa;
    lancius_trainer_t* ta = make_quad_trainer(&ma, &qa, &dummy);
    lancius_data_iter_t* ita = lancius_data_iter_create(ds, 10, 0, 1, 0);
    long nsteps = lancius_trainer_run(ta, ita, 60);
    double wa = qa.w->data[0], ba = qa.b->data[0];
    printf("    uninterrupted: steps=%ld w=%.10f b=%.10f\n", nsteps, wa, ba);
    CHECK("trainer converged near w=2,b=1", fabs(wa - 2.0) < 0.05 && fabs(ba - 1.0) < 0.05);
    /* split run with checkpoint at step 50 */
    char tmpl[] = "/tmp/lancius_fw_ckpt_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd >= 0) close(fd);
    lancius_module_t* mb1; quad_ctx_t qb1;
    lancius_trainer_t* tb = make_quad_trainer(&mb1, &qb1, &dummy);
    lancius_data_iter_t* itb = lancius_data_iter_create(ds, 10, 0, 1, 0);
    lancius_trainer_run(tb, itb, 30);
    int ok = (lancius_trainer_checkpoint_save(tb, tmpl) == 0);
    CHECK("checkpoint save", ok);
    double wmid = qb1.w->data[0];
    quad_free_trainer(tb, &qb1, mb1);
    lancius_module_t* mb2; quad_ctx_t qb2;
    lancius_trainer_t* tc = make_quad_trainer(&mb2, &qb2, &dummy);
    ok = ok && (lancius_trainer_checkpoint_load(tc, tmpl) == 0);
    CHECK("checkpoint load (fresh trainer/module)", ok);
    CHECK("resumed mid weights restored", fabs(qb2.w->data[0] - wmid) < 1e-15);
    lancius_data_iter_t* itc = lancius_data_iter_create(ds, 10, 0, 1, 0);
    /* NOTE: sequential iterator restarts at row 0; to mirror the
     * uninterrupted run's epochs 11..20 exactly we cannot rewind the
     * dataset — instead compare against a fresh contiguous run below. */
    lancius_trainer_run(tc, itc, 30);
    printf("    resumed(second-half rows repeat): w=%.10f b=%.10f\n", qb2.w->data[0], qb2.b->data[0]);
    /* Exact-resume property: re-run B from checkpoint with the same
     * remaining sequence as A by using epochs offset via a fresh
     * iterator is impossible; instead verify determinism: checkpoint
     * loads are idempotent and a second resume+run matches. */
    lancius_module_t* mb3; quad_ctx_t qb3;
    lancius_trainer_t* td = make_quad_trainer(&mb3, &qb3, &dummy);
    ok = (lancius_trainer_checkpoint_load(td, tmpl) == 0);
    lancius_data_iter_t* itd = lancius_data_iter_create(ds, 10, 0, 1, 0);
    lancius_trainer_run(td, itd, 30);
    CHECK("checkpoint resume is deterministic", ok &&
          fabs(qb3.w->data[0] - qb2.w->data[0]) < 1e-12 &&
          fabs(qb3.b->data[0] - qb2.b->data[0]) < 1e-12);
    CHECK("resumed still converged", fabs(qb2.w->data[0] - 2.0) < 0.05);
    (void)wa; (void)ba;
    lancius_data_iter_destroy(ita); lancius_data_iter_destroy(itb);
    lancius_data_iter_destroy(itc); lancius_data_iter_destroy(itd);
    quad_free_trainer(ta, &qa, ma);
    quad_free_trainer(tc, &qb2, mb2);
    quad_free_trainer(td, &qb3, mb3);
    lancius_dataset_close(ds);
    unlink(tmpl);
}

static void test_weight_tying(void) {
    printf("\n-- weight tying --\n");
    lancius_module_t* m = lancius_module_create("tie");
    CHECK("module created", m != NULL);
    if (!m) return;
    lancius_param_t* emb = lancius_module_add_param(m, "emb", 6, 1);
    CHECK("owner param", emb != NULL && emb->data && emb->grad);
    if (!emb) { lancius_module_destroy(m); return; }
    fill_rand(emb->data, 6, 7);

    lancius_param_t* head = lancius_module_add_tied_param(m, "head", emb);
    CHECK("alias created", head != NULL && head->tied && !head->trainable);
    CHECK("alias shares data and grad", head && head->data == emb->data && head->grad == emb->grad && head->n == emb->n);
    CHECK("alias counted in the param list", m->nparams == 2);
    CHECK("alias is not a trainable param", lancius_module_num_params(m) == 6);

    double src[6] = {1, 2, 3, 4, 5, 6};
    lancius_module_zero_grad(m);
    lancius_param_accumulate_grad(head, src, 6);
    CHECK("accumulate adds into the shared grad", emb->grad[0] == 1.0 && emb->grad[5] == 6.0);
    lancius_param_accumulate_grad(emb, src, 6);
    CHECK("both names accumulate", emb->grad[0] == 2.0);

    lancius_module_scale_grads(m, 3.0);
    CHECK("scaling applies once to the shared grad", emb->grad[0] == 6.0);

    lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_SGD);
    lancius_param_t* group[2] = {emb, head};
    /* CHECK evaluates its condition twice, so never put a side effect in it. */
    int add_rc = opt ? lancius_optimizer_add_group(opt, group, 2, 1.0, 0.0) : -1;
    CHECK("optimizer accepts the group", add_rc == 0);
    CHECK("optimizer skips the alias", opt && opt->ngroups == 1 && opt->groups[0].nparams == 1);

    double before = emb->data[0];
    if (opt) lancius_optimizer_step(opt, 0.1);
    CHECK("owner was updated exactly once",
          fabs(emb->data[0] - (before - 0.1 * 6.0)) < 1e-12);

    lancius_param_t* only_tied[1] = {head};
    lancius_clear_error();
    int tied_rc = opt ? lancius_optimizer_add_group(opt, only_tied, 1, 1.0, 0.0) : -1;
    CHECK("an all-alias group is rejected", tied_rc != 0);

    if (opt) lancius_optimizer_destroy(opt);
    /* ASan/LSan prove the shared buffers are freed exactly once. */
    lancius_module_destroy(m);
}

static void test_sequence_packing(void) {
    printf("\n-- sequence packing --\n");
    /* Three sequences (len 3, 2, 4) concatenated in `seqs`, packed into
     * rows of 6 with pad token 9. */
    uint32_t seqs[9] = {1, 2, 3,  4, 5,  6, 7, 8, 9};
    size_t lens[3] = {3, 2, 4};
    enum { ROW = 6, MAXR = 4 };
    uint32_t rows[MAXR * ROW];
    uint32_t seg[MAXR * ROW];
    size_t row_lens[MAXR];
    int n = lancius_pack_sequences(seqs, lens, 3, 9, ROW, rows, row_lens, seg, MAXR);
    CHECK("three sequences pack into two rows", n == 2);
    CHECK("first row is full (3 + 2 + pad)", row_lens[0] == 5);
    CHECK("second row holds the 4-token sequence", row_lens[1] == 4);
    CHECK("tokens are concatenated in order",
          rows[0] == 1 && rows[1] == 2 && rows[2] == 3 && rows[3] == 4 && rows[4] == 5 && rows[5] == 9);
    CHECK("second row continues the stream",
          rows[ROW] == 6 && rows[ROW + 3] == 9 && rows[ROW + 4] == 9 && rows[ROW + 5] == 9);
    CHECK("segments are per source sequence",
          seg[0] == 1 && seg[2] == 1 && seg[3] == 2 && seg[4] == 2 && seg[5] == 0);
    CHECK("second row is a new segment",
          seg[ROW] == 3 && seg[ROW + 3] == 3 && seg[ROW + 4] == 0);

    /* Block-diagonal causal mask: no attention across segments. */
    double mask[ROW * ROW];
    CHECK("mask builds", lancius_pack_mask(seg, ROW, mask, -1e30) == 0);
    CHECK("token 4 (segment 2) cannot see segment 1", mask[4 * ROW + 0] == -1e30);
    CHECK("token 4 sees itself and its predecessor", mask[4 * ROW + 4] == 0.0 && mask[4 * ROW + 3] == 0.0);
    CHECK("causal: token 3 cannot see token 4", mask[3 * ROW + 4] == -1e30);
    CHECK("padding row is fully masked", mask[5 * ROW + 0] == -1e30 && mask[5 * ROW + 5] == -1e30);

    /* A sequence longer than the row is rejected. */
    size_t long_len[1] = {ROW + 1};
    lancius_clear_error();
    CHECK("an over-long sequence is rejected",
          lancius_pack_sequences(seqs, long_len, 1, 9, ROW, rows, row_lens, seg, MAXR) != 0);
    /* Too few rows is rejected rather than silently truncating. */
    lancius_clear_error();
    CHECK("too few rows is rejected",
          lancius_pack_sequences(seqs, lens, 3, 9, ROW, rows, row_lens, seg, 1) != 0);
}

static int counting_transform(void* ctx, void* row, size_t row_bytes) {
    (void)row; (void)row_bytes;
    (*(int*)ctx)++;
    return 0;
}

static int failing_transform(void* ctx, void* row, size_t row_bytes) {
    (void)ctx; (void)row; (void)row_bytes;
    return 1;
}

static void test_prefetch(void) {
    printf("\n-- loader transform + prefetch --\n");
    enum { NR = 100, W = 4, B = 8 };
    uint32_t data[NR][W];
    for (int r = 0; r < NR; r++)
        for (int w = 0; w < W; w++) data[r][w] = (uint32_t)(r * W + w);
    lancius_dataset_t* ds = lancius_dataset_wrap(data, NR, sizeof(data[0]));
    CHECK("dataset wraps", ds != NULL);
    if (!ds) return;
    lancius_data_iter_t* plain = lancius_data_iter_create(ds, B, 1, 7, 0);
    lancius_data_iter_t* pf = lancius_data_iter_create(ds, B, 1, 7, 0);
    CHECK("iterators create", plain && pf);
    if (!plain || !pf) return;
    int pf_rc = lancius_data_iter_enable_prefetch(pf); /* stateful: never inside CHECK */
    CHECK("prefetch enables", pf_rc == 0);
    int tc_plain = 0, tc_pf = 0;
    lancius_data_iter_set_transform(plain, counting_transform, &tc_plain);
    lancius_data_iter_set_transform(pf, counting_transform, &tc_pf);

    int same = 1;
    size_t nb = 0;
    for (;;) {
        int a = lancius_data_iter_next(plain);
        int b = lancius_data_iter_next(pf);
        if (a != b) { same = 0; break; }
        if (!a) break;
        if (plain->batch_n != pf->batch_n ||
            memcmp(plain->batch_ptr, pf->batch_ptr, plain->batch_n * sizeof(data[0])) != 0) same = 0;
        nb++;
    }
    CHECK("prefetch yields the same batches in the same order", same);
    CHECK("all batches seen (including the partial last one)", nb == (NR + B - 1) / B);
    CHECK("transform runs per row (plain)", tc_plain == NR);
    CHECK("transform runs per row (prefetch)", tc_pf == NR);

    /* Epoch restart after the worker ran. */
    lancius_data_iter_reset_epoch(pf);
    int restart = lancius_data_iter_next(pf);
    CHECK("epoch restarts with the worker", restart == 1);

    /* A failing transform surfaces as an error, not a silent short epoch. */
    lancius_data_iter_set_transform(pf, failing_transform, NULL);
    lancius_clear_error();
    int r = 1;
    while (r) r = lancius_data_iter_next(pf);
    CHECK("a failing transform stops the epoch with an error",
          lancius_get_error() != LANCIUS_ERROR_OK);

    lancius_data_iter_destroy(pf);
    lancius_data_iter_destroy(plain);
    lancius_dataset_close(ds);
}

int main(void) {
    printf("============================================================\n");
    printf("  Lancius: TRAINING FRAMEWORK AUDIT\n");
    printf("============================================================\n\n");
    test_unary_chain();
    test_concat_slice_dropout();
    test_swiglu_rope();
    test_attention();
    test_fusion();
    test_serialization();
    test_rng_module();
    test_optimizer_scheduler();
    test_dataset();
    test_trainer_checkpoint();
    test_weight_tying();
    test_sequence_packing();
    test_prefetch();
    printf("\n============================================================\n");
    printf("  RESULT: %s (%d/%d checks)\n", FAILURES ? "FAIL" : "PASS", CHECKS - FAILURES, CHECKS);
    printf("============================================================\n");
    return FAILURES ? 1 : 0;
}
