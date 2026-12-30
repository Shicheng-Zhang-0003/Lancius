/* train_exact6: trains the seven exact-structure primitives with the central
 * Lancius training framework (modules, AdamW optimizer, graph + autodiff)
 * and verifies them exactly against lancius_exact.h.
 *
 *   1 generator-first      exact sample checks + free-parameter diversity
 *   2 exact projection     learned proposal MLP stack + exact projection
 *                          layer after every proposal (idempotent, residual)
 *   3 basis/support        learned gate selector + exact 2x2 solve
 *   4 exact gates          learned decision tree vs float MLP baseline
 *   5 orbit space          canonical form / section / conjugator checks
 *   6 residual reward      move-policy MLP trained on exact residual drops,
 *                          evaluated by greedy rollouts on wild tasks
 *   7 unique normal form   canonical pair rank / unrank / reconstruction
 *
 * Deterministic (fixed seeds, single-thread graph execution). Exits 1 if
 * any trained component misses its exact acceptance threshold.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include <lancius.h>
#include "lancius/lancius_framework.h"
#include "lancius/lancius_exact.h"
#include "lancius/lancius_error.h"

static int FAILS = 0;
#define REQUIRE(cond, msg) do { \
    if (!(cond)) { printf("  REQUIRE FAIL: %s (line %d)\n", msg, __LINE__); FAILS++; } \
} while (0)

static void die(const char* msg) {
    fprintf(stderr, "FATAL: %s (%s)\n", msg, lancius_error_string(lancius_get_error()));
    exit(2);
}

static lancius_rat_t R(int64_t n, int64_t d) {
    lancius_rat_t r;
    if (lancius_rat_set(&r, n, d) != 0) die("rational");
    return r;
}
static lancius_rat_t I(int64_t v) { return lancius_rat_from_i64(v); }

static int arr_eq(const lancius_rat_t* a, const lancius_rat_t* b, size_t n) {
    for (size_t i = 0; i < n; i++) if (lancius_rat_eq(&a[i], &b[i]) != 1) return 0;
    return 1;
}

/* ===================== framework MLP helper ============================== */

typedef struct {
    lancius_module_t* mod;
    lancius_param_t *W1, *b1, *W2, *b2;
    lancius_graph* g;
    lancius_training_graph* tg;
    lancius_schedule *fs, *bs;
    lancius_arena* ar;
    lancius_node *NW1, *NB1, *NW2, *NB2, *out_node;
    double *Xbuf, *Ybuf;
    size_t N, F, A;
} mlp_t;

static int mlp_init(mlp_t* m, size_t N, size_t F, size_t H, size_t A, int softmax,
                    uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->N = N; m->F = F; m->A = A;
    m->mod = lancius_module_create("exact_mlp");
    m->W1 = lancius_module_add_param(m->mod, "W1", F * H, 1);
    m->b1 = lancius_module_add_param(m->mod, "b1", H, 1);
    m->W2 = lancius_module_add_param(m->mod, "W2", H * A, 1);
    m->b2 = lancius_module_add_param(m->mod, "b2", A, 1);
    if (!m->mod || !m->W1 || !m->b1 || !m->W2 || !m->b2) return -1;
    lancius_rng_t rng;
    lancius_rng_seed(&rng, seed);
    lancius_param_fill_xavier(&rng, m->W1, F, H, 0.8);
    lancius_param_fill_xavier(&rng, m->W2, H, A, 0.8);
    m->Xbuf = (double*)calloc(N * F, sizeof(double));
    m->Ybuf = (double*)calloc(N * A, sizeof(double));
    m->g = lancius_graph_create();
    if (!m->Xbuf || !m->Ybuf || !m->g) return -1;
    lancius_node* NX = lancius_input(m->g, N, F);
    lancius_node* NY = lancius_input(m->g, N, A);
    m->NW1 = lancius_input(m->g, F, H);
    m->NB1 = lancius_input(m->g, 1, H);
    m->NW2 = lancius_input(m->g, H, A);
    m->NB2 = lancius_input(m->g, 1, A);
    if (!NX || !NY || !m->NW1 || !m->NB1 || !m->NW2 || !m->NB2) return -1;
    lancius_node_bind_external(NX, m->Xbuf);
    lancius_node_bind_external(NY, m->Ybuf);
    lancius_node_bind_external(m->NW1, m->W1->data);
    lancius_node_bind_external(m->NB1, m->b1->data);
    lancius_node_bind_external(m->NW2, m->W2->data);
    lancius_node_bind_external(m->NB2, m->b2->data);
    lancius_node* mm1 = lancius_matmul(m->g, NX, m->NW1);
    lancius_node* add1 = mm1 ? lancius_add(m->g, mm1, m->NB1) : NULL;
    lancius_node* h = add1 ? lancius_tanh(m->g, add1) : NULL;
    lancius_node* mm2 = h ? lancius_matmul(m->g, h, m->NW2) : NULL;
    lancius_node* add2 = mm2 ? lancius_add(m->g, mm2, m->NB2) : NULL;
    lancius_node* out = softmax && add2 ? lancius_softmax(m->g, add2) : add2;
    m->out_node = out;
    lancius_node* loss = out ? lancius_mse(m->g, out, NY) : NULL;
    if (!loss) return -1;
    m->tg = lancius_ir_autodiff(m->g, loss);
    if (!m->tg) return -1;
    m->fs = lancius_ir_schedule(m->g);
    m->bs = lancius_ir_schedule(m->tg->graph);
    m->ar = lancius_arena_create(8 * 1024 * 1024);
    return (m->fs && m->bs && m->ar) ? 0 : -1;
}

static void mlp_free(mlp_t* m) {
    if (m->bs) lancius_schedule_destroy(m->bs);
    if (m->fs) lancius_schedule_destroy(m->fs);
    if (m->tg) lancius_training_graph_destroy(m->tg);
    if (m->ar) lancius_arena_destroy(m->ar);
    if (m->g) lancius_graph_destroy(m->g);
    if (m->mod) lancius_module_destroy(m->mod);
    free(m->Xbuf);
    free(m->Ybuf);
}

/* Reset stale graph outputs and run one schedule on the shared arena. */
static int mlp_exec(mlp_t* m, lancius_schedule* sched, int clear_outputs) {
    if (clear_outputs) {
        for (uint32_t i = 0; i < m->g->node_count; i++) {
            lancius_node* nd = m->g->nodes[i];
            if (nd->op != LANCIUS_OP_INPUT && nd->op != LANCIUS_OP_CONST) nd->rt->buffer = NULL;
        }
    }
    lancius_arena_reset(m->ar);
    lancius_clear_error();
    lancius_schedule_execute(sched, m->ar);
    return lancius_get_error() == LANCIUS_ERROR_OK ? 0 : -1;
}

/* Forward for n <= N rows; remaining rows are zero-padded. */
static int mlp_forward(mlp_t* m, const double* X, size_t n, double* out) {
    if (n > m->N) return -1;
    memset(m->Xbuf, 0, m->N * m->F * sizeof(double));
    memcpy(m->Xbuf, X, n * m->F * sizeof(double));
    if (mlp_exec(m, m->fs, 1) != 0 || !m->out_node->rt->buffer) return -1;
    memcpy(out, m->out_node->rt->buffer, n * m->A * sizeof(double));
    return 0;
}

static int mlp_train(mlp_t* m, const double* X, const double* Y, int steps,
                     double lr, double* first_out, double* last_out) {
    lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_ADAMW);
    lancius_param_t* ps[4] = { m->W1, m->b1, m->W2, m->b2 };
    if (!opt || lancius_optimizer_add_group(opt, ps, 4, 1.0, 1e-4) != 0) {
        if (opt) lancius_optimizer_destroy(opt);
        return -1;
    }
    memcpy(m->Xbuf, X, m->N * m->F * sizeof(double));
    memcpy(m->Ybuf, Y, m->N * m->A * sizeof(double));
    double first = 0.0, last = 0.0;
    for (int it = 0; it < steps; it++) {
        lancius_module_zero_grad(m->mod);
        if (mlp_exec(m, m->bs, 0) != 0 || !m->tg->loss_node ||
            !m->tg->loss_node->rt->buffer) {
            lancius_optimizer_destroy(opt);
            return -1;
        }
        double loss = m->tg->loss_node->rt->buffer[0];
        if (!isfinite(loss)) { lancius_optimizer_destroy(opt); return -1; }
        if (it == 0) first = loss;
        last = loss;
        lancius_node* bnodes[4] = { m->NW1, m->NB1, m->NW2, m->NB2 };
        for (int b = 0; b < 4; b++) {
            lancius_node* gn = m->tg->grad_nodes[bnodes[b]->id];
            if (!gn || !gn->rt->buffer) { lancius_optimizer_destroy(opt); return -1; }
            memcpy(ps[b]->grad, gn->rt->buffer, ps[b]->n * sizeof(double));
        }
        lancius_optimizer_step(opt, lr);
    }
    lancius_optimizer_destroy(opt);
    if (first_out) *first_out = first;
    if (last_out) *last_out = last;
    return 0;
}

static double slog(double x) { return x < 0 ? -log1p(-x) : log1p(x); }

static int double_to_rat(double v, int64_t scale, lancius_rat_t* out) {
    double z = v * (double)scale;
    if (!isfinite(z) || fabs(z) > 1e15) return -1;
    return lancius_rat_set(out, (int64_t)llround(z), scale);
}

/* ===================== 1. projection stack (train) ======================= */

#define NPROJ_TRAIN 96
#define NPROJ_TEST 64
#define PROJ_SCALE 64

/* Quantize a proposer split, measure pre-projection badness, require the
 * projected result to be accepted and idempotent, and count exact matches. */
static void eval_proj_split(const lancius_rat_t* r1, const lancius_rat_t* r2,
                            const double* raw, const double* target_f,
                            size_t n, double* prev, int* valid_out,
                            double* bad_sum, double* mse_sum) {
    int valid = 0;
    for (size_t i = 0; i < n; i++) {
        lancius_rat_t draft[3], proj[3], again[3], target[3];
        lancius_quad_ctx_t qc;
        lancius_projection_t qp;
        if (lancius_projection_init_quad_roots(&qp, &qc, &r1[i], &r2[i]) != 0) die("proj init");
        for (int j = 0; j < 3; j++) {
            if (double_to_rat(raw[i * 3 + (size_t)j], PROJ_SCALE, &draft[j]) != 0) die("quantize");
            if (target_f) {
                double d = raw[i * 3 + (size_t)j] - target_f[i * 3 + (size_t)j];
                *mse_sum += d * d;
            }
        }
        int bad = lancius_projection_residual(&qp, draft);
        if (bad < 0) die("proj residual");
        *bad_sum += (double)bad;
        if (lancius_projection_apply(&qp, draft, proj) != 0) die("proj apply");
        if (lancius_projection_residual(&qp, proj) != 0) die("proj result residual");
        if (lancius_projection_apply(&qp, proj, again) != 0 || !arr_eq(proj, again, 3))
            die("proj idempotence");
        for (int j = 0; j < 3; j++) prev[i * 3 + (size_t)j] = lancius_rat_to_double(&proj[j]);
        if (lancius_quad_from_roots(&r1[i], &r2[i], target) != 0) die("roots");
        if (lancius_quad_canonical(proj, draft) == 0 && arr_eq(draft, target, 3)) valid++;
    }
    *valid_out = valid;
}

static void section_projection(void) {
    printf("[1/7] exact projection stack (quad-from-roots proposer)\n");
    lancius_rng_t rng;
    lancius_rng_seed(&rng, 6001u);
    lancius_rat_t tr1[NPROJ_TRAIN], tr2[NPROJ_TRAIN];
    for (int i = 0; i < NPROJ_TRAIN; i++) {
        int64_t n1 = (int64_t)(lancius_rng_u64(&rng) % 9u) - 4;
        int64_t n2 = (int64_t)(lancius_rng_u64(&rng) % 9u) - 4;
        int64_t d1 = 1 + (int64_t)(lancius_rng_u64(&rng) % 2u);
        int64_t d2 = 1 + (int64_t)(lancius_rng_u64(&rng) % 2u);
        if (n1 == 0) n1 = 1;
        if (n2 == 0) n2 = -1;
        tr1[i] = R(n1, d1);
        tr2[i] = R(n2, d2);
    }
    lancius_rat_t te1[NPROJ_TEST], te2[NPROJ_TEST];
    for (int i = 0; i < NPROJ_TEST; i++) {
        if (i < 16) {
            te1[i] = R((int64_t)(lancius_rng_u64(&rng) % 7u) - 3, 1);
            te2[i] = R((int64_t)(lancius_rng_u64(&rng) % 7u) + 1, 2);
        } else {
            int64_t base = 100000000LL + 7919LL * (i - 16);
            te1[i] = R((i % 2) ? -base : base, 1 + (int64_t)(i % 3));
            te2[i] = R(base - 1000003LL * (i % 5), 1 + (int64_t)((i + 1) % 2));
        }
    }
    double prev_train[NPROJ_TRAIN * 3], prev_test[NPROJ_TEST * 3];
    memset(prev_train, 0, sizeof(prev_train));
    memset(prev_test, 0, sizeof(prev_test));
    double layer_loss0[3], layer_loss1[3];
    int all_valid = 1;

    for (int layer = 0; layer < 3; layer++) {
        size_t F = (layer == 0) ? 2u : 5u;
        double XF[NPROJ_TRAIN * 5], YF[NPROJ_TRAIN * 3];
        for (int i = 0; i < NPROJ_TRAIN; i++) {
            double r1 = lancius_rat_to_double(&tr1[i]);
            double r2 = lancius_rat_to_double(&tr2[i]);
            double* row = &XF[i * F];
            row[0] = r1; row[1] = r2;
            if (layer > 0) {
                row[2] = prev_train[i * 3 + 0];
                row[3] = prev_train[i * 3 + 1];
                row[4] = prev_train[i * 3 + 2];
            }
            double sum = r1 + r2, prod = r1 * r2;
            YF[i * 3 + 0] = 1.0;
            YF[i * 3 + 1] = -sum;
            YF[i * 3 + 2] = prod;
        }
        mlp_t mlp;
        if (mlp_init(&mlp, NPROJ_TRAIN, F, 24, 3, 0, 7100u + (uint64_t)layer) != 0) die("proj mlp init");
        double first = 0.0, last = 0.0;
        if (mlp_train(&mlp, XF, YF, 600, 0.02, &first, &last) != 0) die("proj mlp train");
        layer_loss0[layer] = first;
        layer_loss1[layer] = last;

        double rawt[NPROJ_TRAIN * 3], rawq[NPROJ_TEST * 3];
        if (mlp_forward(&mlp, XF, NPROJ_TRAIN, rawt) != 0) die("proj train forward");
        double XQ[NPROJ_TEST * 5];
        for (int i = 0; i < NPROJ_TEST; i++) {
            double r1 = lancius_rat_to_double(&te1[i]);
            double r2 = lancius_rat_to_double(&te2[i]);
            double* row = &XQ[i * F];
            row[0] = r1; row[1] = r2;
            if (layer > 0) {
                row[2] = prev_test[i * 3 + 0];
                row[3] = prev_test[i * 3 + 1];
                row[4] = prev_test[i * 3 + 2];
            }
        }
        if (mlp_forward(&mlp, XQ, NPROJ_TEST, rawq) != 0) die("proj test forward");

        int valid_train = 0, valid_test = 0;
        double bad_train = 0.0, bad_test = 0.0, mse_train = 0.0;
        eval_proj_split(tr1, tr2, rawt, YF, NPROJ_TRAIN, prev_train,
                        &valid_train, &bad_train, &mse_train);
        eval_proj_split(te1, te2, rawq, NULL, NPROJ_TEST, prev_test,
                        &valid_test, &bad_test, NULL);
        if (valid_train != NPROJ_TRAIN || valid_test != NPROJ_TEST) all_valid = 0;
        printf("  layer %d: train_mse %.5f -> %.5f | pre-proj badness train %.2f test %.2f"
               " | post-proj valid train %d/%d test %d/%d\n",
               layer + 1, first, last, bad_train / NPROJ_TRAIN, bad_test / NPROJ_TEST,
               valid_train, NPROJ_TRAIN, valid_test, NPROJ_TEST);
        mlp_free(&mlp);
    }
    lancius_rng_t irng;
    lancius_rng_seed(&irng, 88u);
    lancius_quad_ctx_t qcx;
    lancius_projection_t qpx;
    lancius_rat_t qr1 = R(1, 2), qr2 = R(-3, 1);
    size_t checked = 0;
    if (lancius_projection_init_quad_roots(&qpx, &qcx, &qr1, &qr2) != 0) die("proj idem init");
    int idem = lancius_projection_check_idempotent(&qpx, &irng, 200, &checked);
    printf("  exact projection idempotence: %s over %zu random bad drafts\n",
           idem == 1 ? "P(P(x))=P(x)" : "FAIL", checked);
    int all_fell = 1;
    for (int i = 0; i < 3; i++) if (!(layer_loss1[i] < layer_loss0[i])) all_fell = 0;
    REQUIRE(all_valid, "every layer's exact projection accepts all train + wild prompts");
    REQUIRE(idem == 1 && checked == 200, "projection layer idempotence");
    REQUIRE(all_fell, "trained proposal loss falls in every layer");
    REQUIRE(layer_loss1[2] <= layer_loss1[0] + 1e-9, "proposal loss does not rise across layers");
}

/* ====================== 2. quad exact gates (train) ====================== */

#define NQ_TRAIN 64
#define NQ_WILD 32

static void build_quad_sets(lancius_rat_t* ta, lancius_rat_t* tb, lancius_rat_t* tc, int* label,
                            int n, int wild) {
    lancius_rng_t rng;
    lancius_rng_seed(&rng, wild ? 5522u : 5511u);
    int made = 0;
    int counts[4] = { 0, 0, 0, 0 };
    int guard = 0;
    while (made < n && guard++ < 100000) {
        lancius_rat_t A, B, C;
        int want = wild ? (made % 4) : -1;
        if (wild) {
            int64_t big = 1000000LL;
            if (want == 0) {
                int64_t r1 = big + 13 * made, r2 = -big - 7 * made - 1;
                A = I(1); B = I(-(r1 + r2)); C = I(r1 * r2);
            } else if (want == 1) {
                int64_t r = (made % 8 < 4 ? 1 : -1) * (big + 11 * made);
                A = I(1); B = I(-2 * r); C = I(r * r);
            } else if (want == 2) {
                int64_t b = (int64_t)(made % 11) - 5;
                A = I(1); B = I(b); C = I(-(big * big + 1000LL * (made + 1) + 3));
            } else {
                int64_t b = (int64_t)(made % 9) - 4;
                A = I(1); B = I(b); C = I(big * big + 17 * (made + 1) + 1);
            }
        } else {
            int a = 1 + (int)(lancius_rng_u64(&rng) % 3u);
            int b = (int)(lancius_rng_u64(&rng) % 17u) - 8;
            int c = (int)(lancius_rng_u64(&rng) % 25u) - 12;
            A = I(a); B = I(b); C = I(c);
        }
        int lab = lancius_quad_case(&A, &B, &C);
        if (lab < 0) die("quad case");
        if (!wild && counts[lab] >= n / 4) continue;
        if (wild && lab != want) continue;
        ta[made] = A; tb[made] = B; tc[made] = C; label[made] = lab;
        counts[lab]++;
        made++;
    }
    if (made != n) die("quad dataset incomplete");
}

static void section_gates(void) {
    printf("[2/7] exact gates (decision tree) + float MLP baseline\n");
    lancius_rat_t ta[NQ_TRAIN], tb[NQ_TRAIN], tc[NQ_TRAIN], wa[NQ_WILD], wb[NQ_WILD], wc[NQ_WILD];
    int yt[NQ_TRAIN], yw[NQ_WILD];
    build_quad_sets(ta, tb, tc, yt, NQ_TRAIN, 0);
    build_quad_sets(wa, wb, wc, yw, NQ_WILD, 1);
    int X[NQ_TRAIN * 3];
    for (int i = 0; i < NQ_TRAIN; i++) {
        if (lancius_quad_predicates(&ta[i], &tb[i], &tc[i], &X[i * 3]) != 0) die("preds");
    }
    lancius_gate_tree_t tree;
    memset(&tree, 0, sizeof(tree));
    if (lancius_gate_fit(&tree, X, yt, NQ_TRAIN, 3, 4) != 0) die("gate fit");
    int train_ok = 0, wild_ok = 0, cert_ok = 0;
    for (int i = 0; i < NQ_TRAIN; i++) {
        int pr[3], cs;
        lancius_rat_t c1, c2;
        if (lancius_quad_predicates(&ta[i], &tb[i], &tc[i], pr) != 0) die("preds");
        if (lancius_gate_eval(&tree, pr) == yt[i]) train_ok++;
        if (lancius_quad_solve(&ta[i], &tb[i], &tc[i], &cs, &c1, &c2) == 0 && cs == yt[i] &&
            lancius_quad_check_cert(&ta[i], &tb[i], &tc[i], yt[i], &c1, &c2) == 1) cert_ok++;
    }
    for (int i = 0; i < NQ_WILD; i++) {
        int pr[3], cs;
        lancius_rat_t c1, c2;
        if (lancius_quad_predicates(&wa[i], &wb[i], &wc[i], pr) != 0) die("preds");
        int pred = lancius_gate_eval(&tree, pr);
        if (pred == yw[i]) wild_ok++;
        if (lancius_quad_solve(&wa[i], &wb[i], &wc[i], &cs, &c1, &c2) == 0 && cs == yw[i] &&
            lancius_quad_check_cert(&wa[i], &wb[i], &wc[i], yw[i], &c1, &c2) == 1) cert_ok++;
    }
    int depth = lancius_gate_depth(&tree);
    printf("  exact gate tree: depth %d | train %d/%d | wild huge %d/%d | certificates %d/%d\n",
           depth, train_ok, NQ_TRAIN, wild_ok, NQ_WILD, cert_ok, NQ_TRAIN + NQ_WILD);
    lancius_gate_tree_free(&tree);

    /* Float MLP baseline trained on the same small-coefficient data. */
    double XF[NQ_TRAIN * 3], YF[NQ_TRAIN * 4], XW[NQ_WILD * 3];
    for (int i = 0; i < NQ_TRAIN; i++) {
        XF[i * 3 + 0] = slog(lancius_rat_to_double(&ta[i]));
        XF[i * 3 + 1] = slog(lancius_rat_to_double(&tb[i]));
        XF[i * 3 + 2] = slog(lancius_rat_to_double(&tc[i]));
        for (int c = 0; c < 4; c++) YF[i * 4 + c] = (c == yt[i]) ? 1.0 : 0.0;
    }
    for (int i = 0; i < NQ_WILD; i++) {
        XW[i * 3 + 0] = slog(lancius_rat_to_double(&wa[i]));
        XW[i * 3 + 1] = slog(lancius_rat_to_double(&wb[i]));
        XW[i * 3 + 2] = slog(lancius_rat_to_double(&wc[i]));
    }
    mlp_t base;
    if (mlp_init(&base, NQ_TRAIN, 3, 24, 4, 1, 8801u) != 0) die("baseline init");
    double l0 = 0.0, l1 = 0.0;
    if (mlp_train(&base, XF, YF, 400, 0.02, &l0, &l1) != 0) die("baseline train");
    double outt[NQ_TRAIN * 4], outw[NQ_WILD * 4];
    if (mlp_forward(&base, XF, NQ_TRAIN, outt) != 0) die("baseline fwd");
    if (mlp_forward(&base, XW, NQ_WILD, outw) != 0) die("baseline wild fwd");
    int btrain = 0, bwild = 0;
    for (int i = 0; i < NQ_TRAIN; i++) {
        int arg = 0;
        for (int c = 1; c < 4; c++) if (outt[i * 4 + c] > outt[i * 4 + arg]) arg = c;
        if (arg == yt[i]) btrain++;
    }
    for (int i = 0; i < NQ_WILD; i++) {
        int arg = 0;
        for (int c = 1; c < 4; c++) if (outw[i * 4 + c] > outw[i * 4 + arg]) arg = c;
        if (arg == yw[i]) bwild++;
    }
    printf("  float MLP baseline: loss %.4f -> %.4f | train acc %.3f | wild huge acc %.3f\n",
           l0, l1, (double)btrain / NQ_TRAIN, (double)bwild / NQ_WILD);
    mlp_free(&base);
    REQUIRE(train_ok == NQ_TRAIN, "gate tree exact on training set");
    REQUIRE(wild_ok == NQ_WILD, "gate tree exact on wild huge coefficients");
    REQUIRE(cert_ok == NQ_TRAIN + NQ_WILD, "all exact certificates verify");
}

/* =================== 3. support selector + solve (train) ================= */

#define NH_TASKS 8
#define NH_RANDOM 40

static void section_support(void) {
    printf("[3/7] basis/support selector + exact linear solve\n");
    lancius_hermite_ctx_t tasks[NH_TASKS];
    int64_t vals[NH_TASKS][4] = {
        { 0, 7, 2, 5 }, { 5, -5, 3, -1 }, { 2, 5, 3, -1 }, { 10000, 20001, 3, -1 },
        { 0, -9, 4, 7 }, { 7, -7, -3, 2 }, { 10000, 20001, -1000000, 1000000000 },
        { 3, 8, 1, 1 }
    };
    int X[NH_TASKS * 2], y[NH_TASKS];
    for (int i = 0; i < NH_TASKS; i++) {
        tasks[i].t0 = I(vals[i][0]); tasks[i].t1 = I(vals[i][1]);
        tasks[i].u = I(vals[i][2]); tasks[i].v = I(vals[i][3]);
        int pr[2];
        if (lancius_hermite_predicates(&tasks[i], pr) != 0) die("hermite preds");
        int mask = lancius_support_hermite_mask(&tasks[i]);
        if (mask <= 0) die("hermite mask");
        int support = (mask & 1) ? 0 : 1;
        X[i * 2] = pr[0]; X[i * 2 + 1] = pr[1]; y[i] = support;
    }
    lancius_gate_tree_t tree;
    memset(&tree, 0, sizeof(tree));
    if (lancius_gate_fit(&tree, X, y, NH_TASKS, 2, 2) != 0) die("support gate fit");
    int ok = 0;
    for (int i = 0; i < NH_TASKS; i++) {
        int pr[2];
        if (lancius_hermite_predicates(&tasks[i], pr) != 0) die("hermite preds");
        int support = lancius_gate_eval(&tree, pr);
        int mask = lancius_support_hermite_mask(&tasks[i]);
        lancius_rat_t poly[3];
        if (support >= 0 && (mask & (1 << support)) &&
            lancius_support_hermite_solve(&tasks[i], support, poly) == 1) ok++;
    }
    lancius_rng_t rng;
    lancius_rng_seed(&rng, 9201u);
    int rok = 0;
    for (int t = 0; t < NH_RANDOM; t++) {
        int64_t t0 = (int64_t)(lancius_rng_u64(&rng) % 40001u) - 20000;
        int64_t t1 = (int64_t)(lancius_rng_u64(&rng) % 40001u) - 20000;
        if (t1 == t0) t1 = t0 + 1;
        lancius_hermite_ctx_t h;
        h.t0 = I(t0); h.t1 = I(t1);
        h.u = I((int64_t)(lancius_rng_u64(&rng) % 41u) - 20);
        h.v = I((int64_t)(lancius_rng_u64(&rng) % 41u) - 20);
        if (h.u.num == 0 && h.v.num == 0) h.v = I(1); /* nonzero interpolant exists */
        int pr[2];
        if (lancius_hermite_predicates(&h, pr) != 0) die("hermite preds");
        int support = lancius_gate_eval(&tree, pr);
        int mask = lancius_support_hermite_mask(&h);
        lancius_rat_t poly[3];
        if (support >= 0 && mask > 0 && (mask & (1 << support)) &&
            lancius_support_hermite_solve(&h, support, poly) == 1) {
            lancius_rat_t e0, e1;
            if (lancius_poly_eval(poly, 3, &h.t0, &e0) == 0 &&
                lancius_poly_eval(poly, 3, &h.t1, &e1) == 0 &&
                lancius_rat_eq(&e0, &h.u) == 1 && lancius_rat_eq(&e1, &h.v) == 1) rok++;
        }
    }
    printf("  support gate tree: depth %d | fixed tasks %d/%d | random/huge tasks %d/%d\n",
           lancius_gate_depth(&tree), ok, NH_TASKS, rok, NH_RANDOM);
    lancius_gate_tree_free(&tree);
    REQUIRE(ok == NH_TASKS, "support selector picks a valid support on every regime");
    REQUIRE(rok == NH_RANDOM, "support selector + exact solve accepted on 40 random/huge tasks");
}

/* ================== 4. generators + orbit space (check) ================== */

static void section_generators_orbits(void) {
    printf("[4/7] generator-first checks + orbit space canonical/section\n");
    lancius_rng_t rng;
    lancius_rng_seed(&rng, 4401u);
    lancius_rat_t r1 = R(1, 2), r2 = R(-3, 1);
    int gen_ok = 0;
    for (int kind = 0; kind < 3; kind++) {
        lancius_quad_gen_ctx_t qc;
        lancius_generator_t g;
        if (lancius_gen_init_quad_roots(&g, &qc, &r1, &r2, kind) != 0) die("quad gen");
        size_t uniq = 0;
        if (lancius_generator_verify(&g, 24, &rng) == 1 &&
            lancius_gen_quad_roots_symbolic_verify(&r1, &r2, kind) == 1 &&
            lancius_generator_distinct(&g, 24, &rng, &uniq) == 0) gen_ok++;
    }
    lancius_rat_t T = I(5), D = I(6);
    int mat_ok = 0;
    for (int form = 0; form <= 4; form++) {
        lancius_mat_gen_ctx_t mc;
        lancius_generator_t g;
        if (lancius_gen_init_matrix(&g, &mc, &T, &D, form) != 0) die("mat gen");
        size_t uniq = 0;
        if (lancius_generator_verify(&g, 24, &rng) == 1 &&
            lancius_generator_distinct(&g, 24, &rng, &uniq) == 0) mat_ok++;
    }
    lancius_rat_t C[4], z[4], M[4], can[4], Pc[4], back[4];
    if (lancius_mat2_companion(&T, &D, C) != 0) die("companion");
    int orb_ok = 0, sec_ok = 0, tested = 0;
    for (int t = 0; t < 32 && tested < 24; t++) {
        for (int i = 0; i < 4; i++)
            z[i] = R((int64_t)(lancius_rng_u64(&rng) % 9u) - 4, 1 + (int64_t)(t % 3));
        int r = lancius_mat2_orbit_section(C, z, M);
        if (r == 1) continue; /* singular P is excluded from the section domain */
        if (r < 0) die("orbit section");
        tested++;
        if (lancius_mat2_canonical(M, can) == 0 && arr_eq(can, C, 4) &&
            lancius_mat2_same_orbit(M, C) == 1) orb_ok++;
        int is_scalar = -1;
        if (lancius_mat2_conjugator(M, Pc, &is_scalar) == 1 && is_scalar == 0 &&
            lancius_mat2_conjugate(Pc, C, back) == 0 && arr_eq(back, M, 4)) sec_ok++;
    }
    lancius_rat_t Sm[4] = { I(7), I(0), I(0), I(7) }, Scan[4];
    int scalar_ok = lancius_mat2_canonical(Sm, Scan) == 0 && arr_eq(Scan, Sm, 4) &&
                    lancius_mat2_same_orbit(Sm, Sm) == 1 && lancius_mat2_same_orbit(Sm, C) == 0;
    printf("  generators verified: quad %d/3, matrix %d/5 | orbit canon %d/%d,"
           " exact conjugators %d/%d, scalar flag %d\n", gen_ok, mat_ok, orb_ok, tested,
           sec_ok, tested, scalar_ok);
    REQUIRE(gen_ok == 3 && mat_ok == 5, "all quad/matrix generators pass exact sampling");
    REQUIRE(tested == 24 && orb_ok == tested && sec_ok == tested && scalar_ok,
            "orbit canonical form, section and conjugator exact");
}

/* ================ 5. residual descent game policies (train) ============== */

#define G3_F 7
#define G4_F 6
#define MAX_GAME_SAMPLES 768

typedef struct {
    int g3;
    lancius_exact_game_t game;
    lancius_g3_game_ctx_t c3;
    lancius_g4_game_ctx_t c4;
} game_task_t;

static int game_task_init_g3(game_task_t* gt, int64_t t0, int64_t u, int64_t v, int distinct) {
    memset(gt, 0, sizeof(*gt));
    gt->g3 = 1;
    lancius_rat_t T0 = I(t0), U = I(u), V = I(v);
    return lancius_game_init_g3(&gt->game, &gt->c3, &T0, &U, &V, distinct);
}

static int game_task_init_g4(game_task_t* gt, int64_t Tn, int64_t Td, int64_t Dn, int64_t Dd) {
    memset(gt, 0, sizeof(*gt));
    gt->g3 = 0;
    lancius_rat_t T = R(Tn, Td), D = R(Dn, Dd);
    return lancius_game_init_g4(&gt->game, &gt->c4, &T, &D);
}

/* Exact per-move dense rewards + state flags are the policy input; the label
 * is the expert move (largest exact penalty drop, ties to lowest index). */
static int game_features(const game_task_t* gt, const lancius_rat_t* state,
                         double* feat, int* applicable, int* label_out) {
    const lancius_exact_game_t* g = &gt->game;
    lancius_rat_t next[16];
    int pen = g->penalty(g->ctx, state);
    if (pen < 0) return -1;
    int nm = g->nmoves;
    for (int m = 0; m < nm; m++) {
        double rw = 0.0;
        int ap = lancius_game_reward(g, state, m, next, &rw);
        if (ap < 0) return -1;
        applicable[m] = (ap == 1);
        feat[m] = (ap == 1) ? rw : 0.0;
    }
    if (gt->g3) {
        int pz = (state[0].num == 0 && state[1].num == 0 && state[2].num == 0);
        int qz = (state[3].num == 0 && state[4].num == 0 && state[5].num == 0);
        feat[nm + 0] = (pz || qz) ? 1.0 : 0.0;
        feat[nm + 1] = (applicable[2] || applicable[3]) ? 1.0 : 0.0;
        feat[nm + 2] = (pen == 0) ? 1.0 : 0.0;
    } else {
        lancius_rat_t tr, det, bc;
        if (lancius_rat_add(&state[0], &state[3], &tr) != 0) return -1;
        if (lancius_rat_mul(&state[0], &state[3], &det) != 0) return -1;
        if (lancius_rat_mul(&state[1], &state[2], &bc) != 0) return -1;
        if (lancius_rat_sub(&det, &bc, &det) != 0) return -1;
        int tb = lancius_rat_eq(&tr, &gt->c4.T) == 1 ? 0 : 1;
        int db = lancius_rat_eq(&det, &gt->c4.D) == 1 ? 0 : 1;
        int az = (state[1].num == 0 || state[2].num == 0) ? 1 : 0;
        feat[nm + 0] = (double)tb;
        feat[nm + 1] = (double)db;
        feat[nm + 2] = (double)az;
    }
    int best = -1;
    double best_r = 0.0;
    for (int m = 0; m < nm; m++) {
        if (!applicable[m]) continue;
        if (feat[m] > best_r) { best_r = feat[m]; best = m; }
    }
    *label_out = best;
    return 0;
}

static void rand_draft(lancius_rng_t* rng, size_t n, lancius_rat_t* out) {
    for (size_t i = 0; i < n; i++) {
        int64_t num = (int64_t)(lancius_rng_u64(rng) % 9u) - 4;
        int64_t den = 1 + (int64_t)(lancius_rng_u64(rng) % 2u);
        out[i] = R(num, den);
    }
}

static int collect_from_draft(const game_task_t* gt, const lancius_rat_t* draft,
                              double* X, int* Y, size_t F, size_t* n) {
    lancius_rat_t cur[16], next[16];
    size_t ns = gt->game.nstate;
    memcpy(cur, draft, ns * sizeof(lancius_rat_t));
    for (int step = 0; step < 7; step++) {
        int acc = lancius_game_accept(&gt->game, cur);
        if (acc < 0) return -1;
        if (acc == 1) return 0;
        double feat[G3_F];
        int applicable[8];
        int label = -1;
        if (game_features(gt, cur, feat, applicable, &label) != 0) return -1;
        if (label >= 0 && *n < MAX_GAME_SAMPLES) {
            memcpy(&X[*n * F], feat, F * sizeof(double));
            Y[*n] = label;
            (*n)++;
        }
        int mv = -1;
        double rw = 0.0;
        int em = lancius_game_expert_move(&gt->game, cur, &mv, &rw);
        if (em < 0) return -1;
        if (em == 0) return 0;
        double r2 = 0.0;
        if (lancius_game_reward(&gt->game, cur, mv, next, &r2) != 1) return -1;
        memcpy(cur, next, ns * sizeof(lancius_rat_t));
    }
    return 0;
}

static size_t collect_g3(double* X, int* Y, lancius_rng_t* rng) {
    size_t n = 0;
    int64_t tasks[9][4] = {
        { 0, 3, 5, 1 }, { 2, 3, -1, 1 }, { 7, 2, 2, 1 }, { 0, 0, 0, 1 }, { 2, 0, 0, 1 },
        { 10001, 7, -4, 1 }, { 5, -2, 3, 0 }, { 2, 5, 5, 1 }, { 3, 3, 3, 0 }
    };
    for (int ti = 0; ti < 9; ti++) {
        int64_t t0 = tasks[ti][0], u = tasks[ti][1], v = tasks[ti][2];
        game_task_t gt;
        if (game_task_init_g3(&gt, t0, u, v, (int)tasks[ti][3]) != 0) die("g3 train task");
        lancius_rat_t drafts[6][6];
        int nd = 0;
        for (int i = 0; i < 6; i++) drafts[nd][i] = I(0);
        nd++;
        drafts[nd][0] = I(u - t0 + 3); drafts[nd][1] = I(1); drafts[nd][2] = I(0);
        drafts[nd][3] = I(v - t0 - 2); drafts[nd][4] = I(1); drafts[nd][5] = I(0);
        nd++;
        if (u != 0) {
            lancius_rat_t lam = R(v, u), pc[3] = { I(u - t0), I(1), I(0) };
            for (int j = 0; j < 3; j++) {
                if (lancius_rat_mul(&pc[j], &lam, &drafts[nd][3 + j]) != 0) die("prop draft");
                drafts[nd][j] = pc[j];
            }
            nd++;
        }
        for (int k = 0; k < 2; k++) { rand_draft(rng, 6, drafts[nd]); nd++; }
        for (int d = 0; d < nd; d++) {
            if (collect_from_draft(&gt, drafts[d], X, Y, G3_F, &n) != 0) die("g3 collect");
        }
    }
    return n;
}

static size_t collect_g4(double* X, int* Y, lancius_rng_t* rng) {
    size_t n = 0;
    int64_t tasks[6][4] = {
        { 5, 1, 6, 1 }, { 2, 1, 1, 1 }, { 0, 1, 0, 1 },
        { 7, 1, 0, 1 }, { 100003, 1, 1000003, 1 }, { -3, 1, -10, 1 }
    };
    for (int ti = 0; ti < 6; ti++) {
        game_task_t gt;
        if (game_task_init_g4(&gt, tasks[ti][0], tasks[ti][1], tasks[ti][2], tasks[ti][3]) != 0)
            die("g4 train task");
        lancius_rat_t drafts[8][4];
        int nd = 0;
        for (int i = 0; i < 4; i++) drafts[nd][i] = I(0);
        nd++;
        drafts[nd][0] = I(1); drafts[nd][1] = I(0); drafts[nd][2] = I(0); drafts[nd][3] = I(1); nd++;
        drafts[nd][0] = I(1); drafts[nd][1] = I(1); drafts[nd][2] = I(0); drafts[nd][3] = I(1); nd++;
        drafts[nd][0] = I(1); drafts[nd][1] = I(2); drafts[nd][2] = I(3); drafts[nd][3] = I(4); nd++;
        for (int k = 0; k < 3; k++) { rand_draft(rng, 4, drafts[nd]); nd++; }
        for (int d = 0; d < nd; d++) {
            if (collect_from_draft(&gt, drafts[d], X, Y, G4_F, &n) != 0) die("g4 collect");
        }
    }
    return n;
}

static int train_policy(int is_g3, const double* X, const int* Y, size_t n, mlp_t* mlp,
                        double* l0, double* l1) {
    size_t F = is_g3 ? (size_t)G3_F : (size_t)G4_F;
    size_t A = is_g3 ? 4u : 3u;
    double* Yoh = (double*)calloc(n * A, sizeof(double));
    if (!Yoh) return -1;
    for (size_t i = 0; i < n; i++) {
        if (Y[i] < 0 || (size_t)Y[i] >= A) { free(Yoh); return -1; }
        Yoh[i * A + (size_t)Y[i]] = 1.0;
    }
    int rc = mlp_init(mlp, n, F, 24, A, 1, is_g3 ? 3301u : 3302u);
    if (rc == 0) rc = mlp_train(mlp, X, Yoh, 500, 0.02, l0, l1);
    free(Yoh);
    return rc;
}

static int policy_rollout(const game_task_t* gt, const mlp_t* pol, const lancius_rat_t* start,
                          int max_steps, int* steps_out, double* total_out) {
    lancius_rat_t cur[16], next[16];
    size_t ns = gt->game.nstate;
    memcpy(cur, start, ns * sizeof(lancius_rat_t));
    double total = 0.0;
    for (int s = 0; s < max_steps; s++) {
        int acc = lancius_game_accept(&gt->game, cur);
        if (acc < 0) return -1;
        if (acc == 1) { *steps_out = s; *total_out = total; return 1; }
        double feat[G3_F];
        int applicable[8];
        int label = -1;
        if (game_features(gt, cur, feat, applicable, &label) != 0) return -1;
        double probs[8];
        if (mlp_forward((mlp_t*)pol, feat, 1, probs) != 0) return -1;
        int A = gt->g3 ? 4 : 3;
        int best = -1;
        double bestv = -1e300;
        for (int m = 0; m < A; m++) {
            if (applicable[m] && probs[m] > bestv) { bestv = probs[m]; best = m; }
        }
        if (best < 0) return 0;
        double rw = 0.0;
        int ap = lancius_game_reward(&gt->game, cur, best, next, &rw);
        if (ap != 1) return -1;
        memcpy(cur, next, ns * sizeof(lancius_rat_t));
        total += rw;
    }
    int acc = lancius_game_accept(&gt->game, cur);
    if (acc != 1) return acc;
    *steps_out = max_steps;
    *total_out = total;
    return 1;
}

static void section_residual_games(void) {
    printf("[5/7] exact residual dense-reward descent (policy training)\n");
    lancius_rng_t rng;
    lancius_rng_seed(&rng, 3101u);
    static double X3[MAX_GAME_SAMPLES * G3_F];
    static int Y3[MAX_GAME_SAMPLES];
    static double X4[MAX_GAME_SAMPLES * G4_F];
    static int Y4[MAX_GAME_SAMPLES];
    size_t n3 = collect_g3(X3, Y3, &rng);
    size_t n4 = collect_g4(X4, Y4, &rng);
    printf("  collected expert states: G3 %zu, G4 %zu\n", n3, n4);
    mlp_t p3, p4;
    double l30 = 0.0, l31 = 0.0, l40 = 0.0, l41 = 0.0;
    if (train_policy(1, X3, Y3, n3, &p3, &l30, &l31) != 0) die("g3 policy train");
    if (train_policy(0, X4, Y4, n4, &p4, &l40, &l41) != 0) die("g4 policy train");
    printf("  policy loss G3 %.4f -> %.4f | G4 %.4f -> %.4f\n", l30, l31, l40, l41);

    int64_t g3tasks[5][4] = {
        { 1000003, 7, -4, 1 }, { 0, 100000, -100000, 1 }, { 2, 0, 0, 1 },
        { 10001, 5, 5, 0 }, { 17, -9, 13, 1 }
    };
    int total = 0, ok = 0;
    double stepsum = 0.0;
    for (int ti = 0; ti < 5; ti++) {
        int64_t t0 = g3tasks[ti][0], u = g3tasks[ti][1], v = g3tasks[ti][2];
        game_task_t gt;
        if (game_task_init_g3(&gt, t0, u, v, (int)g3tasks[ti][3]) != 0) die("g3 wild task");
        lancius_rat_t drafts[7][6];
        int nd = 0;
        for (int i = 0; i < 6; i++) drafts[nd][i] = I(0);
        nd++;
        drafts[nd][0] = I(u - t0 + 5); drafts[nd][1] = I(1); drafts[nd][2] = I(0);
        drafts[nd][3] = I(v - t0 - 4); drafts[nd][4] = I(1); drafts[nd][5] = I(0);
        nd++;
        if (u != 0) {
            lancius_rat_t lam = R(v, u), pc[3] = { I(u - t0), I(1), I(0) };
            for (int j = 0; j < 3; j++) {
                if (lancius_rat_mul(&pc[j], &lam, &drafts[nd][3 + j]) != 0) die("g3 draft");
                drafts[nd][j] = pc[j];
            }
            nd++;
        }
        for (int k = 0; k < 3; k++) { rand_draft(&rng, 6, drafts[nd]); nd++; }
        for (int d = 0; d < nd; d++) {
            total++;
            int st = 0;
            double tot = 0.0;
            if (policy_rollout(&gt, &p3, drafts[d], 12, &st, &tot) == 1) {
                ok++; stepsum += (double)st;
            }
        }
    }
    printf("  G3 policy wild rollouts: %d/%d solved, mean steps %.2f\n",
           ok, total, ok ? stepsum / (double)ok : 0.0);

    int64_t g4tasks[6][4] = {
        { 100003, 1, 1000003, 1 }, { 5, 2, 6, 1 }, { 2, 1, 1, 1 },
        { 7, 1, 0, 1 }, { -3, 1, -10, 1 }, { 1000003, 1, 7, 1 }
    };
    int total4 = 0, ok4 = 0;
    double stepsum4 = 0.0;
    for (int ti = 0; ti < 6; ti++) {
        game_task_t gt;
        if (game_task_init_g4(&gt, g4tasks[ti][0], g4tasks[ti][1], g4tasks[ti][2],
                              g4tasks[ti][3]) != 0) die("g4 wild task");
        lancius_rat_t drafts[8][4];
        int nd = 0;
        for (int i = 0; i < 4; i++) drafts[nd][i] = I(0);
        nd++;
        drafts[nd][0] = I(1); drafts[nd][1] = I(0); drafts[nd][2] = I(0); drafts[nd][3] = I(1); nd++;
        drafts[nd][0] = I(1); drafts[nd][1] = I(1); drafts[nd][2] = I(0); drafts[nd][3] = I(1); nd++;
        drafts[nd][0] = I(1); drafts[nd][1] = I(2); drafts[nd][2] = I(3); drafts[nd][3] = I(4); nd++;
        for (int k = 0; k < 4; k++) { rand_draft(&rng, 4, drafts[nd]); nd++; }
        for (int d = 0; d < nd; d++) {
            total4++;
            int st = 0;
            double tot = 0.0;
            if (policy_rollout(&gt, &p4, drafts[d], 12, &st, &tot) == 1) {
                ok4++; stepsum4 += (double)st;
            }
        }
    }
    printf("  G4 policy wild rollouts: %d/%d solved, mean steps %.2f\n",
           ok4, total4, ok4 ? stepsum4 / (double)ok4 : 0.0);
    REQUIRE(n3 > 0 && n4 > 0, "expert state collection nonempty");
    REQUIRE(ok == total && total > 0, "G3 residual policy solves all wild rollouts");
    REQUIRE(ok4 == total4 && total4 > 0, "G4 residual policy solves all wild rollouts");
    REQUIRE(ok && stepsum / (double)ok <= 4.0, "G3 mean steps <= 4");
    REQUIRE(ok4 && stepsum4 / (double)ok4 <= 5.0, "G4 mean steps <= 5");
    mlp_free(&p3);
    mlp_free(&p4);
}

/* ===================== 6. unique normal form ============================ */

static void section_normal_form(void) {
    printf("[6/7] unique normal form (canonical code + rank/unrank)\n");
    lancius_rat_t grid[16];
    int ng = 0;
    for (int d = 1; d <= 3; d++) {
        for (int n = -2; n <= 2; n++) {
            if (d > 1 && (n == 0 || n % d == 0)) continue;
            grid[ng++] = R(n, d);
        }
    }
    int64_t ranks[128];
    int nr = 0, pairs = 0, pass = 0, dup = 0;
    for (int i = 0; i < ng; i++) {
        for (int j = i; j < ng; j++) {
            pairs++;
            int64_t rk = 0, rk2 = 0;
            lancius_rat_t back[2], sorted[2], monic[3], direct[3], scaled[3], can[3];
            int ok = 1;
            if (lancius_roots_rank(&grid[i], &grid[j], &rk) != 0 || rk < 0) ok = 0;
            if (ok && (lancius_roots_rank(&grid[j], &grid[i], &rk2) != 0 || rk2 != rk)) ok = 0;
            if (ok) {
                for (int k = 0; k < nr; k++) if (ranks[k] == rk) { dup = 1; ok = 0; break; }
            }
            if (ok) ranks[nr++] = rk;
            if (ok && (lancius_roots_normalize(&grid[i], &grid[j], sorted) != 0 ||
                       lancius_roots_unrank(rk, back) != 0 || !arr_eq(back, sorted, 2) ||
                       lancius_quad_from_roots(&back[0], &back[1], monic) != 0 ||
                       lancius_quad_from_roots(&grid[i], &grid[j], direct) != 0 ||
                       !arr_eq(monic, direct, 3))) ok = 0;
            if (ok) {
                lancius_rat_t three = I(3);
                for (int k = 0; k < 3; k++)
                    if (lancius_rat_mul(&direct[k], &three, &scaled[k]) != 0) ok = 0;
                if (!ok || lancius_quad_canonical(scaled, can) != 0 || !arr_eq(can, direct, 3)) ok = 0;
            }
            if (ok) pass++;
        }
    }
    printf("  canonical root pairs: %d/%d pass (unique ranks %d, duplicates %d)\n",
           pass, pairs, nr, dup);
    REQUIRE(pass == pairs && dup == 0 && pairs > 0,
            "normal form rank/unrank injective and canonical");
}

int main(void) {
    printf("============================================================\n");
    printf("  Lancius train_exact6: exact-structure primitives trainer\n");
    printf("============================================================\n");
    section_projection();
    section_gates();
    section_support();
    section_generators_orbits();
    section_residual_games();
    section_normal_form();
    printf("[7/7] summary\n");
    if (FAILS) {
        printf("TRAIN_EXACT6: FAIL (%d requirement(s) failed)\n", FAILS);
        return 1;
    }
    printf("TRAIN_EXACT6: ALL PRIMITIVES TRAINED AND EXACTLY VERIFIED\n");
    return 0;
}
