/*
 * audit_checkpointing: segmented recomputation for the backward pass.
 *
 * lancius_ir_autodiff_checkpointed(g, loss, segment) keeps only segment
 * boundary activations alive and recomputes each segment just before its
 * VJPs. The graph must be scheduled in insertion order
 * (lancius_ir_schedule_ordered) for the recompute to sit next to its VJPs;
 * with the default ASAP schedule the recompute is hoisted and memory does
 * not improve (a useful negative control, checked below).
 *
 * Checks:
 *   1. the insertion-ordered schedule is dependency-correct (executes)
 *   2. checkpointed loss and every gradient are bit-identical to plain
 *   3. the memory plan peak drops by a real factor with ordered scheduling
 *   4. the ASAP schedule is the negative control (no significant drop)
 *   5. segment size edge cases (0 = plain, >= node count = one segment)
 *
 * Exit 0 iff every check passes.
 */
#include <lancius.h>
#include <lancius/lancius_autodiff.h>
#include <lancius/lancius_memory_planner.h>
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

static void fill_rand(double* p, size_t n, unsigned seed) {
    unsigned x = seed;
    for (size_t i = 0; i < n; i++) {
        x = x * 1664525u + 1013904223u;
        p[i] = ((double)(x >> 8) / 16777216.0) - 0.5;
    }
}

enum { NLAYERS = 64, N = 8 };

typedef struct {
    lancius_graph* g;
    lancius_node* X;
    lancius_node* W[NLAYERS];
    lancius_node* loss;
} model_t;

static int build_model(model_t* m) {
    memset(m, 0, sizeof(*m));
    m->g = lancius_graph_create();
    if (!m->g) return -1;
    m->X = lancius_input(m->g, N, N);
    lancius_node* h = m->X;
    for (int i = 0; i < NLAYERS; i++) {
        m->W[i] = lancius_input(m->g, N, N);
        lancius_node* mm = (h && m->W[i]) ? lancius_mul(m->g, h, m->W[i]) : NULL;
        h = mm ? lancius_gelu(m->g, mm) : NULL;
        if (!h) return -1;
    }
    m->loss = lancius_sum(m->g, h);
    return m->loss ? 0 : -1;
}

/* Execute `sched` with fresh arena buffers and report the loss and the
 * gradient of X plus every W (flattened). */
static int run_backward(lancius_training_graph* tg, lancius_schedule* sched,
                        size_t n_params, double** grads_out, double* loss_out) {
    lancius_arena* ar = lancius_arena_create(512 * 1024 * 1024);
    if (!ar) return -1;
    for (uint32_t w = 0; w < sched->wave_count; w++)
        for (uint32_t k = 0; k < sched->waves[w].node_count; k++) {
            lancius_node* n = sched->waves[w].nodes[k];
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
        }
    lancius_clear_error();
    lancius_schedule_execute(sched, ar);
    int ok = lancius_get_error() == LANCIUS_ERROR_OK;
    if (ok) {
        *loss_out = tg->loss_node->runtime_data[0];
        for (size_t i = 0; i < n_params; i++) {
            lancius_node* gn = tg->grad_nodes[i];
            if (!gn || !gn->runtime_data) { ok = 0; break; }
            memcpy(grads_out[i], gn->runtime_data, N * N * sizeof(double));
        }
    }
    lancius_arena_destroy(ar);
    return ok ? 0 : -1;
}

int main(void) {
    printf("================================================================\n");
    printf("  Lancius checkpointing audit\n");
    printf("================================================================\n");

    model_t m;
    if (build_model(&m) != 0) { printf("MODEL BUILD FAILED\n"); return 1; }
    double xd[N * N], wd[NLAYERS][N * N];
    fill_rand(xd, N * N, 1);
    for (int i = 0; i < NLAYERS; i++) fill_rand(wd[i], N * N, 10 + (unsigned)i);
    m.X->runtime_data = xd;
    for (int i = 0; i < NLAYERS; i++) m.W[i]->runtime_data = wd[i];

    lancius_training_graph* plain = lancius_ir_autodiff(m.g, m.loss);
    lancius_training_graph* ckpt = lancius_ir_autodiff_checkpointed(m.g, m.loss, 8);
    check(plain != NULL && ckpt != NULL, "plain and checkpointed graphs build");
    if (!plain || !ckpt) return 1;

    lancius_schedule* s_plain = lancius_ir_schedule(plain->graph);
    lancius_schedule* s_ckpt_asap = lancius_ir_schedule(ckpt->graph);
    lancius_schedule* s_plain_ord = lancius_ir_schedule_ordered(plain->graph);
    lancius_schedule* s_ckpt_ord = lancius_ir_schedule_ordered(ckpt->graph);
    check(s_plain && s_ckpt_asap && s_plain_ord && s_ckpt_ord, "all schedules build");
    if (!s_plain || !s_ckpt_asap || !s_plain_ord || !s_ckpt_ord) return 1;

    lancius_memory_plan* p_plain = lancius_build_memory_plan(s_plain, plain->graph);
    lancius_memory_plan* p_ckpt_asap = lancius_build_memory_plan(s_ckpt_asap, ckpt->graph);
    lancius_memory_plan* p_plain_ord = lancius_build_memory_plan(s_plain_ord, plain->graph);
    lancius_memory_plan* p_ckpt_ord = lancius_build_memory_plan(s_ckpt_ord, ckpt->graph);
    check(p_plain && p_ckpt_asap && p_plain_ord && p_ckpt_ord, "memory plans build");

    /* Reference: plain graph, default schedule. */
    size_t n_params = 1 + NLAYERS;
    lancius_node** ref_nodes = (lancius_node**)malloc(n_params * sizeof(*ref_nodes));
    ref_nodes[0] = m.X;
    for (int i = 0; i < NLAYERS; i++) ref_nodes[1 + i] = m.W[i];
    double** ref_grads = (double**)malloc(n_params * sizeof(double*));
    double** got_grads = (double**)malloc(n_params * sizeof(double*));
    for (size_t i = 0; i < n_params; i++) {
        ref_grads[i] = (double*)malloc(N * N * sizeof(double));
        got_grads[i] = (double*)malloc(N * N * sizeof(double));
    }
    double ref_loss = 0.0;
    int ok_ref = run_backward(plain, s_plain, n_params, ref_grads, &ref_loss) == 0;
    check(ok_ref, "plain backward executes");

    /* 1. ordered schedule is dependency-correct on the plain graph. */
    double ord_loss = 0.0;
    int ok_ord = run_backward(plain, s_plain_ord, n_params, got_grads, &ord_loss) == 0;
    check(ok_ord, "insertion-ordered schedule executes");
    if (ok_ref && ok_ord) {
        int same = (ord_loss == ref_loss);
        for (size_t i = 0; i < n_params && same; i++)
            if (memcmp(ref_grads[i], got_grads[i], N * N * sizeof(double)) != 0) same = 0;
        check(same, "ordered schedule gives bit-identical loss and grads");
    }

    /* 2. checkpointed graph: bit-identical results (both schedules). */
    double ck_loss = 0.0;
    int ok_ck = run_backward(ckpt, s_ckpt_ord, n_params, got_grads, &ck_loss) == 0;
    check(ok_ck, "checkpointed backward executes (ordered)");
    if (ok_ref && ok_ck) {
        int same = (ck_loss == ref_loss);
        for (size_t i = 0; i < n_params && same; i++)
            if (memcmp(ref_grads[i], got_grads[i], N * N * sizeof(double)) != 0) same = 0;
        check(same, "checkpointed loss and grads are bit-identical to plain");
    }
    double ck_asap_loss = 0.0;
    int ok_ck_asap = run_backward(ckpt, s_ckpt_asap, n_params, got_grads, &ck_asap_loss) == 0;
    check(ok_ck_asap && ok_ref && ck_asap_loss == ref_loss,
          "checkpointed graph is correct with the ASAP schedule too");

    /* 3/4. Memory: ordered scheduling realizes the checkpoint win; ASAP
     * (which hoists recompute) is the negative control. */
    if (p_plain && p_ckpt_ord) {
        double ratio = (double)p_ckpt_ord->peak_memory / (double)p_plain->peak_memory;
        printf("  peak: plain %zu bytes, checkpointed (ordered) %zu bytes (%.2fx)\n",
               p_plain->peak_memory, p_ckpt_ord->peak_memory, ratio);
        check(ratio < 0.75, "checkpointing cuts the planned peak by >= 25%");
    }
    if (p_plain && p_ckpt_asap) {
        double ratio = (double)p_ckpt_asap->peak_memory / (double)p_plain->peak_memory;
        printf("  control: checkpointed (ASAP) %zu bytes (%.2fx)\n",
               p_ckpt_asap->peak_memory, ratio);
        check(ratio > 0.9, "ASAP control: no significant drop (recompute is hoisted)");
    }
    if (p_plain && p_plain_ord) {
        check(p_plain_ord->peak_memory <= p_plain->peak_memory,
              "ordered scheduling never increases the plain peak");
    }

    /* 5. Segment size edge cases. */
    {
        lancius_training_graph* t0 = lancius_ir_autodiff_checkpointed(m.g, m.loss, 0);
        check(t0 != NULL && t0->graph->node_count == plain->graph->node_count,
              "segment 0 is the plain graph");
        if (t0) lancius_training_graph_destroy(t0);

        lancius_training_graph* tbig = lancius_ir_autodiff_checkpointed(m.g, m.loss, 100000);
        check(tbig != NULL, "one giant segment builds");
        if (tbig) {
            lancius_schedule* sb = lancius_ir_schedule_ordered(tbig->graph);
            double lb = 0.0;
            int okb = sb && run_backward(tbig, sb, n_params, got_grads, &lb) == 0;
            check(okb, "one giant segment executes");
            if (okb && ok_ref) {
                int same = (lb == ref_loss);
                for (size_t i = 0; i < n_params && same; i++)
                    if (memcmp(ref_grads[i], got_grads[i], N * N * sizeof(double)) != 0) same = 0;
                check(same, "one giant segment is still bit-exact");
            }
            if (sb) lancius_schedule_destroy(sb);
            lancius_training_graph_destroy(tbig);
        }
    }

    for (size_t i = 0; i < n_params; i++) { free(ref_grads[i]); free(got_grads[i]); }
    free(ref_grads); free(got_grads); free(ref_nodes);
    if (p_plain) lancius_memory_plan_destroy(p_plain);
    if (p_ckpt_asap) lancius_memory_plan_destroy(p_ckpt_asap);
    if (p_plain_ord) lancius_memory_plan_destroy(p_plain_ord);
    if (p_ckpt_ord) lancius_memory_plan_destroy(p_ckpt_ord);
    lancius_schedule_destroy(s_plain);
    lancius_schedule_destroy(s_ckpt_asap);
    lancius_schedule_destroy(s_plain_ord);
    lancius_schedule_destroy(s_ckpt_ord);
    lancius_training_graph_destroy(plain);
    lancius_training_graph_destroy(ckpt);
    lancius_graph_destroy(m.g);

    printf("================================================================\n");
    printf("  CHECKPOINTING AUDIT COMPLETE: %d checks, %d failures\n", g_checks, g_fails);
    printf("================================================================\n");
    return g_fails == 0 ? 0 : 1;
}
