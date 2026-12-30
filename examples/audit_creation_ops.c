/*
 * audit_creation_ops: gates for the generation/creation line.
 *
 * Covers:
 *   1. op-registry completeness and flag consistency
 *   2. sparse token cross-entropy forward vs closed form
 *   3. sparse token cross-entropy gradient vs central differences
 *   4. WHERE forward and VJP mask semantics
 *   5. sampler determinism / truncation / error contracts
 *   6. model-agnostic generation loop (greedy + EOS)
 *   7. KV-cache prefill + decode parity against full-context attention
 *   8. v2 serialization round-trip (and backward-op rejection)
 *   9. decode-session introspection and error contracts
 *  10. tokenizer encode/decode contracts
 *  11. safetensors read/write + hostile headers
 *  12. judge losses (BCE-with-logits, margin ranking) forward + gradient
 *  13. batched KV-cache decode (per-sequence lengths + session parity)
 *  14. paged KV cache (block pool parity, slot reset, overflow)
 *  15. per-row NLL + advantage-weighted CE (forward + gradient)
 *
 * Exit 0 iff every check passes.
 */
#include <lancius.h>
#include <lancius/lancius_sampling.h>
#include <lancius/lancius_decode.h>
#include <lancius/lancius_op_registry.h>
#include <lancius/lancius_serialize_v2.h>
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

static const double kIgnore = -1.0;

/* Recompute the scalar mean NLL directly, independent of the library. */
static double reference_ce_tokens(const double* logits, const double* ids,
                                  size_t rows, size_t cols) {
    double total = 0.0;
    size_t valid = 0;
    for (size_t r = 0; r < rows; r++) {
        if (ids[r] == kIgnore) continue;
        size_t t = (size_t)ids[r];
        double m = logits[r * cols];
        for (size_t c = 1; c < cols; c++) if (logits[r * cols + c] > m) m = logits[r * cols + c];
        double s = 0.0;
        for (size_t c = 0; c < cols; c++) s += exp(logits[r * cols + c] - m);
        total -= (logits[r * cols + t] - m) - log(s);
        valid++;
    }
    return valid ? total / (double)valid : 0.0;
}

/* Run a forward schedule with a reset of all non-input buffers, mirroring
 * the pattern used by test_grad_check (arena scratch is invalidated). */
static int run_loss(lancius_schedule* sched, lancius_arena* scratch, lancius_node* out, double* value) {
    for (uint32_t w = 0; w < sched->wave_count; w++) {
        for (uint32_t k = 0; k < sched->waves[w].node_count; k++) {
            lancius_node* n = sched->waves[w].nodes[k];
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->rt->buffer = NULL;
        }
    }
    lancius_clear_error(); /* errors are sticky per thread; a prior test must not leak in */
    lancius_schedule_execute(sched, scratch);
    if (lancius_get_error() != LANCIUS_ERROR_OK) return -1;
    if (!out->rt->buffer) return -1;
    *value = out->rt->buffer[0];
    return 0;
}

static void write_bytes_file(const char* path, const char* bytes, size_t n);

/* -------------------- 1. registry -------------------- */
static void audit_registry(void) {
    printf("[1/15] op registry\n");
    size_t n = lancius_op_registry_count();
    check(n == (size_t)LANCIUS_OP_LOG_SOFTMAX_BWD + 1, "registry covers every enum id");

    for (size_t i = 0; i < n; i++) {
        const lancius_op_info* info = lancius_op_info_get((lancius_opcode)i);
        check(info != NULL, "op info present");
        if (!info) continue;
        check(info->name != NULL && info->name[0] != '\0', "op has a name");
        check(info->min_rank <= info->max_rank && info->max_rank <= 4, "rank bounds sane");
        check(info->arity <= 8, "arity sane");
        int bw = (info->flags & LANCIUS_OPF_BACKWARD) != 0;
        int persist = (info->flags & LANCIUS_OPF_PERSISTABLE) != 0;
        int diff = (info->flags & LANCIUS_OPF_DIFFERENTIABLE) != 0;
        check(bw == lancius_op_is_backward((lancius_opcode)i), "backward flag agrees");
        check(persist == lancius_op_is_persistable((lancius_opcode)i), "persistable flag agrees");
        check(!(bw && persist), "no op is both backward and persistable");
        check(!(bw && diff), "no backward op claims its own VJP");
        if (persist) {
            check((uint32_t)i <= (uint32_t)LANCIUS_MODEL_OP_LOG_SOFTMAX, "persistable op has a model-format id");
        }
    }
    check(lancius_op_is_backward(LANCIUS_OP_CE_TOKENS_BWD), "CE_TOKENS_BWD is backward");
    check(lancius_op_is_differentiable(LANCIUS_OP_CE_TOKENS), "CE_TOKENS is differentiable");
    check(lancius_op_is_differentiable(LANCIUS_OP_WHERE), "WHERE is differentiable");
    check(lancius_op_is_differentiable(LANCIUS_OP_CE_TOKENS_ROWS), "CE_TOKENS_ROWS is differentiable");
    check(lancius_op_is_backward(LANCIUS_OP_CE_TOKENS_ROWS_BWD), "CE_TOKENS_ROWS_BWD is backward");
    check(lancius_op_is_differentiable(LANCIUS_OP_LOG_SOFTMAX), "LOG_SOFTMAX is differentiable");
    check(lancius_op_is_backward(LANCIUS_OP_LOG_SOFTMAX_BWD), "LOG_SOFTMAX_BWD is backward");
    check(strcmp(lancius_op_name(LANCIUS_OP_LOG_SOFTMAX), "log_softmax") == 0,
          "log_softmax name lookup works");
    check(strcmp(lancius_op_name(LANCIUS_OP_CE_TOKENS), "ce_tokens") == 0, "name lookup works");
}

/* -------------------- 2/3. sparse CE -------------------- */
static void audit_ce_tokens(void) {
    printf("[2/15] sparse token cross-entropy (forward)\n");
    enum { R = 4, C = 5 };
    const double logits_data[R * C] = {
         0.2, -0.4,  1.1,  0.3, -0.7,
         1.7,  0.1, -0.2,  0.4,  0.9,
        -0.3,  0.8,  0.0,  1.2, -1.1,
         0.5,  2.0, -0.6,  0.7,  0.2
    };
    const double ids_data[R] = {2.0, 0.0, kIgnore, 4.0};
    const double want = reference_ce_tokens(logits_data, ids_data, R, C);

    lancius_graph* g = lancius_graph_create();
    check(g != NULL, "graph create");
    if (!g) return;
    lancius_node* logits = lancius_input(g, R, C);
    lancius_node* ids = lancius_input(g, R, 1);
    lancius_node* loss = lancius_cross_entropy_tokens(g, logits, ids, kIgnore);
    check(logits && ids && loss, "CE graph builds");
    if (!logits || !ids || !loss) { lancius_graph_destroy(g); return; }

    logits->rt->buffer = (double*)malloc(sizeof(logits_data));
    ids->rt->buffer = (double*)malloc(sizeof(ids_data));
    memcpy(logits->rt->buffer, logits_data, sizeof(logits_data));
    memcpy(ids->rt->buffer, ids_data, sizeof(ids_data));

    lancius_schedule* sched = lancius_ir_schedule(g);
    lancius_arena* scratch = lancius_arena_create(16 * 1024 * 1024);
    double got = 0.0;
    check(sched && scratch, "CE schedule + arena");
    if (sched && scratch) {
        check(run_loss(sched, scratch, loss, &got) == 0, "CE executes");
        check_close(got, want, 1e-13, "CE mean NLL matches closed form");
        check_close(loss->rt->buffer[0], want, 1e-13, "CE output buffer matches");
    }

    /* All-ignored batch must fail loud, not train on zero. */
    ids->rt->buffer[0] = kIgnore;
    ids->rt->buffer[1] = kIgnore;
    ids->rt->buffer[3] = kIgnore;
    lancius_clear_error();
    double dummy = 0.0;
    check(run_loss(sched, scratch, loss, &dummy) != 0, "all-ignored batch is an error");
    check(lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "all-ignored error is NUMERICAL");

    /* Out-of-vocabulary id is corrupt, not skipped. */
    ids->rt->buffer[0] = (double)C;
    lancius_clear_error();
    check(run_loss(sched, scratch, loss, &dummy) != 0, "OOV id is an error");
    check(lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "OOV error is NUMERICAL");

    if (scratch) lancius_arena_destroy(scratch);
    if (sched) lancius_schedule_destroy(sched);
    free(logits->rt->buffer);
    free(ids->rt->buffer);
    lancius_graph_destroy(g);
}

static void audit_ce_tokens_grad(void) {
    printf("[3/15] sparse token cross-entropy (gradient)\n");
    enum { R = 3, C = 4 };
    const double ids_data[R] = {1.0, kIgnore, 3.0};
    double x_data[R * C] = {
         0.3, -0.2,  0.8,  0.1,
        -0.5,  0.4,  1.2, -0.9,
         0.7, -1.1,  0.2,  0.6
    };
    double w_data[C * C] = {
         0.11, -0.21,  0.31,  0.05,
        -0.13,  0.17, -0.07,  0.23,
         0.19,  0.02, -0.29,  0.14,
        -0.03,  0.27,  0.09, -0.16
    };

    lancius_graph* g = lancius_graph_create();
    check(g != NULL, "grad graph create");
    if (!g) return;
    lancius_node* X = lancius_input(g, R, C);
    lancius_node* W = lancius_input(g, C, C);
    lancius_node* logits = lancius_matmul(g, X, W);
    lancius_node* ids = lancius_input(g, R, 1);
    lancius_node* loss = lancius_cross_entropy_tokens(g, logits, ids, kIgnore);
    check(X && W && logits && ids && loss, "CE+matmul graph builds");
    if (!X || !W || !logits || !ids || !loss) { lancius_graph_destroy(g); return; }

    X->rt->buffer = (double*)malloc(sizeof(x_data));
    W->rt->buffer = (double*)malloc(sizeof(w_data));
    ids->rt->buffer = (double*)malloc(sizeof(ids_data));
    memcpy(X->rt->buffer, x_data, sizeof(x_data));
    memcpy(W->rt->buffer, w_data, sizeof(w_data));
    memcpy(ids->rt->buffer, ids_data, sizeof(ids_data));

    lancius_schedule* fwd = lancius_ir_schedule(g);
    lancius_arena* scratch = lancius_arena_create(16 * 1024 * 1024);
    check(fwd && scratch, "grad schedules allocate");
    if (!fwd || !scratch) {
        lancius_graph_destroy(g);
        return;
    }

    lancius_training_graph* tg = lancius_ir_autodiff(g, loss);
    check(tg != NULL, "CE autodiff builds");
    if (!tg) {
        lancius_schedule_destroy(fwd);
        lancius_arena_destroy(scratch);
        lancius_graph_destroy(g);
        return;
    }
    lancius_schedule* bwd = lancius_ir_schedule(tg->graph);
    check(bwd != NULL, "CE backward schedules");
    if (!bwd) {
        lancius_training_graph_destroy(tg);
        lancius_schedule_destroy(fwd);
        lancius_arena_destroy(scratch);
        lancius_graph_destroy(g);
        return;
    }

    for (uint32_t w = 0; w < bwd->wave_count; w++) {
        for (uint32_t k = 0; k < bwd->waves[w].node_count; k++) {
            lancius_node* n = bwd->waves[w].nodes[k];
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->rt->buffer = NULL;
        }
    }
    lancius_schedule_execute(bwd, scratch);
    check(lancius_get_error() == LANCIUS_ERROR_OK, "CE backward executes");

    double* ag_ptr = tg->grad_nodes[W->id] ? tg->grad_nodes[W->id]->rt->buffer : NULL;
    check(ag_ptr != NULL, "CE produced dL/dW");
    if (!ag_ptr) {
        lancius_schedule_destroy(bwd);
        lancius_training_graph_destroy(tg);
        lancius_schedule_destroy(fwd);
        lancius_arena_destroy(scratch);
        lancius_graph_destroy(g);
        return;
    }
    double ag[C * C];
    memcpy(ag, ag_ptr, sizeof(ag));
    lancius_arena_reset(scratch);

    const double eps = 1e-6;
    double max_rel = 0.0;
    double fwd_loss = 0.0;
    check(run_loss(fwd, scratch, loss, &fwd_loss) == 0, "CE forward reruns");
    for (size_t i = 0; i < C * C; i++) {
        double orig = W->rt->buffer[i];
        W->rt->buffer[i] = orig + eps;
        double lp = 0.0;
        if (run_loss(fwd, scratch, loss, &lp) != 0) { max_rel = 1e9; break; }
        W->rt->buffer[i] = orig - eps;
        double lm = 0.0;
        if (run_loss(fwd, scratch, loss, &lm) != 0) { max_rel = 1e9; break; }
        W->rt->buffer[i] = orig;
        double fd = (lp - lm) / (2.0 * eps);
        double rel = fabs(ag[i] - fd) / (fabs(ag[i]) + fabs(fd) + 1e-10);
        if (rel > max_rel) max_rel = rel;
    }
    check(max_rel < 2e-5, "CE analytic grad matches central differences");
    if (max_rel >= 2e-5) printf("        max relative error %.3e\n", max_rel);
    (void)fwd_loss;

    lancius_schedule_destroy(bwd);
    lancius_training_graph_destroy(tg);
    lancius_schedule_destroy(fwd);
    lancius_arena_destroy(scratch);
    free(X->rt->buffer);
    free(W->rt->buffer);
    free(ids->rt->buffer);
    lancius_graph_destroy(g);
}

/* -------------------- 4. WHERE -------------------- */
static void audit_where(void) {
    printf("[4/15] WHERE forward + VJP\n");
    enum { R = 2, C = 3 };
    const double cond_data[R * C] = {1, 0, 1, 1, 0, 0};
    const double a_data[R * C] = {1, 2, 3, 4, 5, 6};
    const double b_data[R * C] = {10, 20, 30, 40, 50, 60};

    lancius_graph* g = lancius_graph_create();
    check(g != NULL, "WHERE graph create");
    if (!g) return;
    lancius_node* cond = lancius_input(g, R, C);
    lancius_node* A = lancius_input(g, R, C);
    lancius_node* B = lancius_input(g, R, C);
    lancius_node* out = lancius_where(g, cond, A, B);
    lancius_node* loss = lancius_sum(g, out);
    check(cond && A && B && out && loss, "WHERE graph builds");
    if (!cond || !A || !B || !out || !loss) { lancius_graph_destroy(g); return; }

    cond->rt->buffer = (double*)malloc(sizeof(cond_data));
    A->rt->buffer = (double*)malloc(sizeof(a_data));
    B->rt->buffer = (double*)malloc(sizeof(b_data));
    memcpy(cond->rt->buffer, cond_data, sizeof(cond_data));
    memcpy(A->rt->buffer, a_data, sizeof(a_data));
    memcpy(B->rt->buffer, b_data, sizeof(b_data));

    lancius_schedule* fwd = lancius_ir_schedule(g);
    lancius_arena* scratch = lancius_arena_create(16 * 1024 * 1024);
    check(fwd && scratch, "WHERE schedules allocate");
    if (fwd && scratch) {
        double ignore = 0.0;
        check(run_loss(fwd, scratch, loss, &ignore) == 0, "WHERE executes");
        const double expect[R * C] = {1, 20, 3, 4, 50, 60};
        int ok = 1;
        for (size_t i = 0; i < R * C; i++) {
            if (fabs(out->rt->buffer[i] - expect[i]) > 1e-15) ok = 0;
        }
        check(ok, "WHERE selects elementwise");

        lancius_training_graph* tg = lancius_ir_autodiff(g, loss);
        check(tg != NULL, "WHERE autodiff builds");
        if (tg) {
            lancius_schedule* bwd = lancius_ir_schedule(tg->graph);
            check(bwd != NULL, "WHERE backward schedules");
            if (bwd) {
                for (uint32_t w = 0; w < bwd->wave_count; w++) {
                    for (uint32_t k = 0; k < bwd->waves[w].node_count; k++) {
                        lancius_node* n = bwd->waves[w].nodes[k];
                        if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->rt->buffer = NULL;
                    }
                }
                lancius_schedule_execute(bwd, scratch);
                check(lancius_get_error() == LANCIUS_ERROR_OK, "WHERE backward executes");
                double* ga = tg->grad_nodes[A->id] ? tg->grad_nodes[A->id]->rt->buffer : NULL;
                double* gb = tg->grad_nodes[B->id] ? tg->grad_nodes[B->id]->rt->buffer : NULL;
                check(ga && gb, "WHERE produced both operand grads");
                if (ga && gb) {
                    int ok_a = 1, ok_b = 1;
                    for (size_t i = 0; i < R * C; i++) {
                        if (fabs(ga[i] - cond_data[i]) > 1e-15) ok_a = 0;
                        if (fabs(gb[i] - (1.0 - cond_data[i])) > 1e-15) ok_b = 0;
                    }
                    check(ok_a, "dL/dA is the keep mask");
                    check(ok_b, "dL/dB is the drop mask");
                }
                lancius_schedule_destroy(bwd);
            }
            lancius_training_graph_destroy(tg);
        }
    }

    if (scratch) lancius_arena_destroy(scratch);
    if (fwd) lancius_schedule_destroy(fwd);
    free(cond->rt->buffer);
    free(A->rt->buffer);
    free(B->rt->buffer);
    lancius_graph_destroy(g);
}

/* -------------------- 5. sampling -------------------- */
static void audit_sampling(void) {
    printf("[5/15] sampling contracts\n");
    const double logits[4] = {0.1, 2.0, -1.0, 0.5};
    uint32_t tok = 999;
    check(lancius_sample_argmax(logits, 4, &tok) == 0 && tok == 1, "argmax picks the max");

    lancius_sampler_t s;
    lancius_sampler_seed(&s, 1234);
    lancius_sample_config_t greedy = {0.0, 0, 1.0, 1.0, 0.0, 0.0, 0.0};
    check(lancius_sample_token(&s, logits, 4, &greedy, &tok) == 0 && tok == 1,
          "temperature<=0 is greedy");

    lancius_sample_config_t top1 = {1.0, 1, 1.0, 1.0, 0.0, 0.0, 0.0};
    check(lancius_sample_token(&s, logits, 4, &top1, &tok) == 0 && tok == 1,
          "top_k=1 is greedy");

    lancius_sample_config_t full = {1.0, 0, 1.0, 1.0, 0.0, 0.0, 0.0};
    lancius_sampler_t s1, s2;
    lancius_sampler_seed(&s1, 777);
    lancius_sampler_seed(&s2, 777);
    int same = 1;
    for (int i = 0; i < 64; i++) {
        uint32_t a = 0, b = 0;
        if (lancius_sample_token(&s1, logits, 4, &full, &a) != 0) { same = 0; break; }
        if (lancius_sample_token(&s2, logits, 4, &full, &b) != 0) { same = 0; break; }
        if (a != b) { same = 0; break; }
        if (a > 3) { same = 0; break; }
    }
    check(same, "sampling is deterministic for a seed and stays in vocab");

    lancius_sample_config_t nucleus = {1.0, 0, 0.5, 1.0, 0.0, 0.0, 0.0};
    int always = 1;
    for (int i = 0; i < 32; i++) {
        if (lancius_sample_token(&s1, logits, 4, &nucleus, &tok) != 0 || tok != 1) { always = 0; break; }
    }
    check(always, "top_p keeps a dominant token");

    const double bad[4] = {0.1, NAN, 0.0, 0.0};
    lancius_clear_error();
    check(lancius_sample_token(&s1, bad, 4, &full, &tok) != 0, "NaN logits rejected");
    check(lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "NaN sampling error is NUMERICAL");

    lancius_sample_config_t bad_cfg = {1.0, 0, 1.5, 1.0, 0.0, 0.0, 0.0};
    lancius_clear_error();
    check(lancius_sample_token(&s1, logits, 4, &bad_cfg, &tok) != 0, "top_p>1 rejected");

    /* Top-p must renormalize the nucleus. With probs [0.5, 0.3, 0.2] and
     * top_p=0.7 the kept set is {0,1} renormalized to [0.625, 0.375]. For a
     * uniform draw in [0.5, 0.625) the pre-fix code divided by the full mass
     * and fell through to the last kept token (1); the correct pick is 0. */
    {
        const double probs[3] = {0.5, 0.3, 0.2};
        double lg[3];
        for (int i = 0; i < 3; i++) lg[i] = log(probs[i]);
        lancius_sample_config_t cfg = {1.0, 0, 0.7, 1.0, 0.0, 0.0, 0.0};
        uint64_t found = 0;
        for (uint64_t seed = 1; seed < 100000; seed++) {
            lancius_sampler_t peek;
            lancius_sampler_seed(&peek, seed);
            double u = lancius_sampler_uniform(&peek);
            if (u >= 0.5 && u < 0.625) { found = seed; break; }
        }
        check(found != 0, "found a seed with a draw in the ambiguous nucleus range");
        if (found) {
            lancius_sampler_t sn;
            lancius_sampler_seed(&sn, found);
            uint32_t picked = 999;
            check(lancius_sample_token(&sn, lg, 3, &cfg, &picked) == 0 && picked == 0,
                  "top_p renormalizes the nucleus (no tail-fallback bias)");
        }
    }

    /* History penalties apply before truncation, even in greedy mode.
     * logits [5,4,3], history {0,0,1}, rep 3, presence 2, freq 1:
     *   0: 5/3 - 2 - 2*1 = -2.333
     *   1: 4/3 - 2 - 1*1 = -1.667
     *   2: 3 (untouched) -> argmax 2. */
    {
        const double pl[3] = {5.0, 4.0, 3.0};
        uint32_t hist[3] = {0, 0, 1};
        lancius_sample_config_t pen = {0.0, 0, 1.0, 3.0, 2.0, 1.0, 0.0};
        lancius_sampler_t sp;
        lancius_sampler_seed(&sp, 5);
        check(lancius_sample_token_with_history(&sp, pl, 3, &pen, hist, 3, &tok) == 0 && tok == 2,
              "history penalties change the greedy pick");
        check(lancius_sample_token_with_history(&sp, pl, 3, &pen, NULL, 0, &tok) == 0 && tok == 0,
              "no history means no penalty");

        lancius_sample_config_t rep = {0.0, 0, 1.0, 5.0, 0.0, 0.0, 0.0};
        const double rl[3] = {2.0, 0.0, 1.0};
        uint32_t h0[1] = {0};
        check(lancius_sample_token_with_history(&sp, rl, 3, &rep, h0, 1, &tok) == 0 && tok == 2,
              "repetition penalty demotes a repeated token");

        lancius_clear_error();
        {
            uint32_t bad[1] = {7};
            check(lancius_sample_token_with_history(&sp, pl, 3, &pen, bad, 1, &tok) != 0,
                  "out-of-range history token rejected");
        }
        check(lancius_get_error() == LANCIUS_ERROR_NUMERICAL,
              "history token error is NUMERICAL");

        lancius_sample_config_t bad_rep = {1.0, 0, 1.0, NAN, 0.0, 0.0, 0.0};
        lancius_clear_error();
        check(lancius_sample_token_with_history(&sp, pl, 3, &bad_rep, hist, 3, &tok) != 0,
              "NaN repetition penalty rejected");

        /* min_p: probs [0.5,0.3,0.2], min_p 0.7 keeps only token 0. */
        lancius_sample_config_t mp = {1.0, 0, 1.0, 1.0, 0.0, 0.0, 0.7};
        const double ml[3] = {log(0.5), log(0.3), log(0.2)};
        int always0 = 1;
        for (int i = 0; i < 32; i++) {
            if (lancius_sample_token(&s1, ml, 3, &mp, &tok) != 0 || tok != 0) { always0 = 0; break; }
        }
        check(always0, "min_p keeps only the dominant token");

        lancius_sample_config_t bad_mp = {1.0, 0, 1.0, 1.0, 0.0, 0.0, 1.5};
        lancius_clear_error();
        check(lancius_sample_token(&s1, ml, 3, &bad_mp, &tok) != 0, "min_p>1 rejected");
    }

    /* -INFINITY entries are masked-out logits (grammar filters rely on it),
     * not corrupt values; an all-masked row has no legal choice. */
    {
        const double masked[3] = {1.0, -INFINITY, 0.5};
        check(lancius_sample_argmax(masked, 3, &tok) == 0 && tok == 0,
              "argmax skips a -inf mask");
        lancius_sampler_t sm;
        lancius_sampler_seed(&sm, 3);
        int never = 1;
        for (int i = 0; i < 32; i++) {
            if (lancius_sample_token(&sm, masked, 3, &full, &tok) != 0 || tok == 1) never = 0;
        }
        check(never, "sampler never picks a -inf masked token");
        const double allmask[3] = {-INFINITY, -INFINITY, -INFINITY};
        lancius_clear_error();
        check(lancius_sample_argmax(allmask, 3, &tok) != 0, "all-masked argmax fails");
        lancius_clear_error();
        check(lancius_sample_token(&sm, allmask, 3, &full, &tok) != 0, "all-masked sampling fails");
    }
}

/* -------------------- 6. generation loop -------------------- */
static int toy_logits(void* ctx, const uint32_t* tokens, size_t n_tokens, double* logits_out) {
    (void)tokens;
    int* calls = (int*)ctx;
    (*calls)++;
    /* Next token is n_tokens % 5, with a clear margin. */
    for (int i = 0; i < 5; i++) logits_out[i] = (i == (int)(n_tokens % 5)) ? 8.0 : 0.0;
    return 0;
}

/* Token preferences for the DFA test: c > b > a > EOS > x. */
/* Sum grammar: prefers '+' > "12" > digits. */
static int grammar_sum_logits(void* ctx, const uint32_t* tokens, size_t n_tokens, double* out) {
    (void)ctx; (void)tokens; (void)n_tokens;
    out[0] = 1.0;  /* 1 */
    out[1] = 1.0;  /* 2 */
    out[2] = 5.0;  /* + */
    out[3] = 4.0;  /* x */
    out[4] = 2.0;  /* 12 */
    return 0;
}

static int grammar_logits(void* ctx, const uint32_t* tokens, size_t n_tokens, double* out) {
    (void)ctx; (void)tokens; (void)n_tokens;
    out[0] = 1.0;  /* a */
    out[1] = 2.0;  /* b */
    out[2] = 3.0;  /* c */
    out[3] = 0.0;  /* EOS */
    out[4] = -1.0; /* x */
    return 0;
}

typedef struct {
    uint32_t allow_mask; /* bit i set = token i allowed */
    int abort;
} filter_ctx_t;

static int toy_filter(void* ctx, const uint32_t* tokens, size_t n_tokens,
                      double* logits, size_t vocab) {
    (void)tokens; (void)n_tokens;
    filter_ctx_t* f = (filter_ctx_t*)ctx;
    if (f->abort) return 1;
    for (size_t i = 0; i < vocab; i++)
        if (!(f->allow_mask & (1u << i))) logits[i] = -INFINITY;
    return 0;
}

typedef struct { int calls; } vary_ctx_t;

static int vary_logits(void* ctx, const uint32_t* tokens, size_t n_tokens, double* out) {
    (void)tokens; (void)n_tokens;
    vary_ctx_t* v = (vary_ctx_t*)ctx;
    int pick = v->calls++ % 3;
    for (int i = 0; i < 3; i++) out[i] = (i == pick) ? 5.0 : 0.0;
    return 0;
}

typedef struct { int calls; } vary_answer_ctx_t;

/* Each candidate is peaked at (candidate index % 3), one call per token. */
static int vary_answer_logits(void* ctx, const uint32_t* tokens, size_t n_tokens, double* out) {
    (void)tokens;
    vary_answer_ctx_t* c = (vary_answer_ctx_t*)ctx;
    int pick = (c->calls++ / 3) % 3;
    for (int i = 0; i < 5; i++) out[i] = (i == pick) ? 9.0 : 0.0;
    (void)n_tokens;
    return 0;
}

static int last_token_answer(void* ctx, const uint32_t* tokens, size_t n, uint32_t* answer) {
    (void)ctx;
    if (n == 0) return -1;
    *answer = tokens[n - 1];
    return 0;
}

typedef struct { uint32_t target[8]; size_t n; } mcts_target_t;

static int target_value(void* ctx, const uint32_t* tokens, size_t n, double* out) {
    mcts_target_t* t = (mcts_target_t*)ctx;
    double v = 0.0;
    for (size_t i = 0; i < n && i < t->n; i++) if (tokens[i] == t->target[i]) v += 1.0;
    *out = v;
    return 0;
}

typedef struct { int calls; } score_ctx_t;

static int sum_score(void* ctx, const uint32_t* tokens, size_t n_tokens, double* score_out) {
    score_ctx_t* sc = (score_ctx_t*)ctx;
    sc->calls++;
    double v = 0.0;
    for (size_t i = 0; i < n_tokens; i++) v += (double)tokens[i];
    *score_out = v;
    return 0;
}

static int fail_score(void* ctx, const uint32_t* tokens, size_t n_tokens, double* score_out) {
    (void)ctx; (void)tokens; (void)n_tokens; (void)score_out;
    return 1;
}

typedef struct {
    uint32_t tok[8];
    size_t idx[8];
    size_t n;
    size_t stop_at;
} stream_ctx_t;

static int stream_cb(void* ctx, uint32_t token, size_t index) {
    stream_ctx_t* sc = (stream_ctx_t*)ctx;
    if (sc->n < 8) { sc->tok[sc->n] = token; sc->idx[sc->n] = index; }
    sc->n++;
    return (sc->stop_at && sc->n >= sc->stop_at) ? 1 : 0;
}

static void audit_generate(void) {
    printf("[6/15] generation loop\n");
    lancius_sampler_t s;
    lancius_sampler_seed(&s, 42);
    lancius_sample_config_t greedy = {0.0, 0, 1.0, 1.0, 0.0, 0.0, 0.0};
    uint32_t out[8];
    size_t out_len = 0;
    int calls = 0;

    check(lancius_generate(&s, toy_logits, &calls, 5,
                           NULL, 0, 4, &greedy, 0, 0,
                           out, 8, &out_len) == 0, "generate runs");
    check(out_len == 4, "generate produced max_new tokens");
    check(out[0] == 0 && out[1] == 1 && out[2] == 2 && out[3] == 3,
          "greedy generate follows the toy logits");
    check(calls == 4, "logits callback called once per new token");

    uint32_t prompt[2] = {1, 2};
    calls = 0;
    check(lancius_generate(&s, toy_logits, &calls, 5,
                           prompt, 2, 4, &greedy, 4, 1,
                           out, 8, &out_len) == 0, "prompted generate runs");
    /* Callback sees n=2 -> token 2; n=3 -> 3; n=4 -> 4 (EOS) */
    check(out_len == 5 && out[2] == 2 && out[3] == 3 && out[4] == 4,
          "prompt is preserved and EOS stops generation");

    calls = 0;
    lancius_clear_error();
    check(lancius_generate(&s, toy_logits, &calls, 5,
                           NULL, 0, 5, &greedy, 0, 0,
                           out, 3, &out_len) != 0, "short output buffer rejected");

    /* Streaming: tokens and indices arrive in order; a nonzero callback
     * return stops generation early but is still success. */
    {
        stream_ctx_t sc;
        memset(&sc, 0, sizeof(sc));
        sc.stop_at = 2;
        calls = 0;
        check(lancius_generate_stream(&s, toy_logits, &calls, 5,
                                      prompt, 2, 4, &greedy, 0, 0,
                                      stream_cb, &sc, out, 8, &out_len) == 0,
              "streaming generate runs");
        check(sc.n == 2 && out_len == 4, "callback stop ends generation early");
        check(sc.tok[0] == 2 && sc.tok[1] == 3 && sc.idx[0] == 2 && sc.idx[1] == 3,
              "stream callback gets tokens and indices in order");

        memset(&sc, 0, sizeof(sc));
        calls = 0;
        check(lancius_generate_stream(&s, toy_logits, &calls, 5,
                                      prompt, 2, 4, &greedy, 0, 0,
                                      stream_cb, &sc, out, 8, &out_len) == 0 &&
              sc.n == 4 && out_len == 6,
              "stream without stop emits every token");

    /* DFA-constrained decoding: the token language a+ b* c EOS*. */
    {
        enum { NA = 0, N1 = 1, N2 = 2, NDONE = 3, NST = 4, GV = 5 };
        /* vocab: 0='a' 1='b' 2='c' 3=EOS 4='x' */
        uint32_t accept[1] = {NDONE};
        lancius_token_dfa* dfa = lancius_token_dfa_create(NST, GV, NA, accept, 1);
        check(dfa != NULL, "token DFA creates");
        if (dfa) {
            check(lancius_token_dfa_set_transition(dfa, NA, 0, N1) == 0 &&
                  lancius_token_dfa_set_transition(dfa, N1, 0, N1) == 0 &&
                  lancius_token_dfa_set_transition(dfa, N1, 1, N2) == 0 &&
                  lancius_token_dfa_set_transition(dfa, N2, 1, N2) == 0 &&
                  lancius_token_dfa_set_transition(dfa, N1, 2, NDONE) == 0 &&
                  lancius_token_dfa_set_transition(dfa, N2, 2, NDONE) == 0 &&
                  lancius_token_dfa_set_transition(dfa, NDONE, 3, NDONE) == 0,
                  "DFA transitions defined");
            check(lancius_token_dfa_allowed(dfa, NA) == 1, "the start state allows only 'a'");
            check(lancius_token_dfa_n_states(dfa) == NST && lancius_token_dfa_vocab(dfa) == GV,
                  "DFA geometry accessors");

            double lg[GV] = {1, 1, 1, 1, 1};
            check(lancius_token_dfa_filter(dfa, NULL, 0, lg, GV) == 0 &&
                  lg[0] == 1.0 && lg[1] == -INFINITY && lg[3] == -INFINITY,
                  "filter masks tokens with no transition");
            uint32_t st = 0;
            check(lancius_token_dfa_state(dfa, (uint32_t[]){0, 1, 2}, 3, &st) == 0 && st == NDONE,
                  "state walks the history");
            check(lancius_token_dfa_is_accept(dfa, NDONE) == 1 &&
                  lancius_token_dfa_is_accept(dfa, N1) == 0, "accept states");

            double lg2[GV] = {0, 0, 0, 0, 0};
            lancius_clear_error();
            check(lancius_token_dfa_filter(dfa, (uint32_t[]){1}, 1, lg2, GV) != 0,
                  "a history that left the DFA is rejected");
            check(lancius_get_error() == LANCIUS_ERROR_INVALID_MODEL,
                  "invalid history error is INVALID_MODEL");

            /* Greedy generation prefers c > b > a > eos > x, so the grammar
             * forces a, c, eos even though b would win unconstrained. */
            lancius_sampler_t sd;
            lancius_sampler_seed(&sd, 17);
            lancius_sample_config_t greedy = {0.0, 0, 1.0, 1.0, 0.0, 0.0, 0.0};
            uint32_t seq_out[10];
            size_t sl = 0;
            calls = 0;
            check(lancius_generate_constrained(&sd, grammar_logits, &calls,
                                               lancius_token_dfa_filter, dfa, GV,
                                               NULL, 0, 6, &greedy, 3, 1,
                                               NULL, NULL, seq_out, 10, &sl) == 0,
                  "DFA-constrained generation runs");
            check(sl == 3 && seq_out[0] == 0 && seq_out[1] == 2 && seq_out[2] == 3,
                  "the grammar forces a c EOS");

            lancius_token_dfa_destroy(dfa);
        }

        /* A dead-end state fails loud instead of sampling an all-masked row. */
        lancius_token_dfa* dead = lancius_token_dfa_create(1, 3, 0, NULL, 0);
        check(dead != NULL, "dead-end DFA creates");
        if (dead) {
            double dl[3] = {0, 0, 0};
            lancius_clear_error();
            check(lancius_token_dfa_filter(dead, NULL, 0, dl, 3) != 0, "dead end is rejected");
            check(lancius_get_error() == LANCIUS_ERROR_INVALID_MODEL, "dead end error is INVALID_MODEL");
            lancius_token_dfa_destroy(dead);
        }
        lancius_clear_error();
        check(lancius_token_dfa_create((size_t)1 << 40, 2, 0, NULL, 0) == NULL, "oversized DFA is rejected");
        check(lancius_get_error() == LANCIUS_ERROR_LIMIT, "oversized DFA error is LIMIT");
    }

    /* Compile a character DFA ([0-9]+ (\+ [0-9]+)*) to a token DFA over a
     * small vocabulary and generate with it. */
    {
        const char* vpath = "/tmp/audit_grammar_vocab.txt";
        const char vocab_text[] = "1\n2\n+\nx\n12\n";
        write_bytes_file(vpath, vocab_text, sizeof(vocab_text) - 1);
        lancius_tokenizer* tk = lancius_tokenizer_load(vpath);
        check(tk != NULL && lancius_tokenizer_vocab(tk) == 5, "grammar vocabulary loads (5 tokens)");
        if (tk) {
            char tbuf[8];
            size_t tlen = 0;
            check(lancius_tokenizer_token(tk, 4, tbuf, sizeof(tbuf), &tlen) == 0 &&
                  tlen == 2 && tbuf[0] == '1' && tbuf[1] == '2', "token bytes are exposed");

            lancius_char_dfa* cd = lancius_char_dfa_create(3, 0);
            check(cd != NULL, "char DFA creates");
            if (cd) {
                int ok = lancius_char_dfa_set_range(cd, 0, '0', '9' + 1, 1) == 0 &&
                         lancius_char_dfa_set_range(cd, 1, '0', '9' + 1, 1) == 0 &&
                         lancius_char_dfa_set_transition(cd, 1, '+', 2) == 0 &&
                         lancius_char_dfa_set_range(cd, 2, '0', '9' + 1, 1) == 0 &&
                         lancius_char_dfa_set_accept(cd, 1, 1) == 0;
                check(ok, "char DFA is defined");

                lancius_token_dfa* td = lancius_token_dfa_compile(cd, tk, 64);
                check(td != NULL, "token DFA compiles");
                if (td) {
                    check(lancius_token_dfa_allowed(td, 0) == 3, "start state allows exactly the numeric tokens");
                    double probe[5] = {0, 0, 0, 0, 0};
                    check(lancius_token_dfa_filter(td, NULL, 0, probe, 5) == 0 &&
                          probe[0] == 0 && probe[2] == -INFINITY && probe[3] == -INFINITY,
                          "compiled filter masks '+' at the start and 'x' always");
                    uint32_t st = 0;
                    check(lancius_token_dfa_state(td, (uint32_t[]){0, 2, 4}, 3, &st) == 0 &&
                          lancius_token_dfa_is_accept(td, st), "digit + digit is accepted");

                    lancius_sampler_t sg;
                    lancius_sampler_seed(&sg, 3);
                    lancius_sample_config_t greedy = {0.0, 0, 1.0, 1.0, 0.0, 0.0, 0.0};
                    uint32_t seq[4];
                    size_t sl = 0;
                    int calls = 0;
                    check(lancius_generate_constrained(&sg, grammar_sum_logits, &calls,
                                                       lancius_token_dfa_filter, td, 5,
                                                       NULL, 0, 3, &greedy, 0, 0,
                                                       NULL, NULL, seq, 4, &sl) == 0,
                          "generation under the compiled grammar runs");
                    check(sl == 3 && seq[0] == 4 && seq[1] == 2 && seq[2] == 4,
                          "grammar forces 12 + 12");
                    uint32_t end = 0;
                    check(lancius_token_dfa_state(td, seq, sl, &end) == 0 &&
                          lancius_token_dfa_is_accept(td, end), "generated sequence is in the language");

                    lancius_clear_error();
                    check(lancius_token_dfa_compile(cd, tk, 1) == NULL, "too few states is rejected");
                    check(lancius_get_error() == LANCIUS_ERROR_LIMIT, "state cap error is LIMIT");
                    lancius_token_dfa_destroy(td);
                }
                lancius_char_dfa_destroy(cd);
            }
            lancius_tokenizer_destroy(tk);
        }
        remove(vpath);
    }

    /* Byte-level BPE: train merges, reload, encode by rank, decode back. */
    {
        const char* vpath = "/tmp/audit_bpe_vocab.txt";
        const char* mpath = "/tmp/audit_bpe_merges.txt";
        const char text[] = "abababababababcabcabcabc";
        check(lancius_bpe_train(text, sizeof(text) - 1, 262, vpath, mpath) == 0, "BPE training runs");
        lancius_tokenizer* bt = lancius_tokenizer_load_bpe(vpath, mpath);
        check(bt != NULL, "BPE vocabulary + merges load");
        if (bt) {
            check(lancius_tokenizer_merge_count(bt) > 0, "merges were learned");
            check(lancius_tokenizer_vocab(bt) == 256 + lancius_tokenizer_merge_count(bt),
                  "vocabulary size follows the merges");
            uint32_t ids[64];
            size_t n = 0;
            check(lancius_tokenizer_encode(bt, text, sizeof(text) - 1, ids, 64, &n) == 0,
                  "BPE encoding runs");
            check(n < sizeof(text) - 1, "BPE shrinks the raw byte count");
            char back[64];
            size_t bn = 0;
            check(lancius_tokenizer_decode(bt, ids, n, back, 64, &bn) == 0 &&
                  bn == sizeof(text) - 1 && memcmp(back, text, bn) == 0,
                  "BPE encode/decode round-trips");
            /* The most frequent pair 'a','b' must merge first: token 256 is
             * the first learned merge and holds "ab". (The encoded text may
             * start with a later, larger merge, so check the token itself.) */
            char m0[8];
            size_t m0n = 0;
            check(lancius_tokenizer_token(bt, 256, m0, sizeof(m0), &m0n) == 0 &&
                  m0n == 2 && m0[0] == 'a' && m0[1] == 'b',
                  "the first merge is the most frequent pair (ab)");

            lancius_clear_error();
            check(lancius_bpe_train(text, sizeof(text) - 1, 256, vpath, mpath) != 0,
                  "vocab_size <= 256 is rejected");
            check(lancius_get_error() == LANCIUS_ERROR_INVALID_SHAPE, "BPE size error is INVALID_SHAPE");
            lancius_tokenizer_destroy(bt);
        }
        remove(vpath);
        remove(mpath);
    }

    /* JSON grammar: bounded-depth value DFA, then token compilation.
     * Valid/invalid strings are checked against the char DFA directly. */
    {
        lancius_char_dfa* jd = lancius_json_char_dfa(2);
        check(jd != NULL, "JSON grammar builds");
        if (jd) {
            const char* good[] = {
                "{}", "[]", " {\"a\": 1} ", "[1,2,3]", "{\"a\":[true,null]}",
                "\"hi\"", " 12.5e3 ", "{\"a\":{\"b\":1}}", "[\"x\\n\"]",
                "-0.5", "0", "true", "false", "null"
            };
            const char* bad[] = {
                "{", "[1,]", "{\"a\" 1}", "tru", "01", "\"unterminated",
                "{\"a\":1,}", "[[[1]]]", "1 2", "[}", "nul", ""
            };
            int good_ok = 1, bad_ok = 1;
            for (size_t i = 0; i < sizeof(good) / sizeof(good[0]); i++) {
                uint32_t st = 0;
                if (lancius_char_dfa_match(jd, good[i], strlen(good[i]), &st) != 0 ||
                    !lancius_char_dfa_accepts(jd, st)) good_ok = 0;
            }
            check(good_ok, "valid JSON is accepted");
            for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
                uint32_t st = 0;
                lancius_clear_error();
                int matched = lancius_char_dfa_match(jd, bad[i], strlen(bad[i]), &st) == 0;
                if (matched && lancius_char_dfa_accepts(jd, st)) bad_ok = 0;
            }
            check(bad_ok, "invalid JSON is rejected");
            lancius_clear_error();

            /* Compile against a JSON-ish vocabulary and probe the masks.
             * vocab: 0:{ 1:} 2:[ 3:] 4:: 5:, 6:1 7:"a" 8:true 9:x */
            const char* jpath = "/tmp/audit_json_vocab.txt";
            const char jv[] = "{\n}\n[\n]\n:\n,\n1\n\"a\"\ntrue\nx\n";
            write_bytes_file(jpath, jv, sizeof(jv) - 1);
            lancius_tokenizer* tkj = lancius_tokenizer_load(jpath);
            check(tkj != NULL && lancius_tokenizer_vocab(tkj) == 10, "JSON vocabulary loads");
            if (tkj) {
                lancius_token_dfa* jt = lancius_token_dfa_compile(jd, tkj, 4096);
                check(jt != NULL, "JSON token grammar compiles");
                if (jt) {
                    double lg[10];
                    for (int i = 0; i < 10; i++) lg[i] = 0.0;
                    check(lancius_token_dfa_filter(jt, NULL, 0, lg, 10) == 0 &&
                          lg[0] == 0 && lg[2] == 0 && lg[6] == 0 && lg[7] == 0 && lg[8] == 0 &&
                          lg[1] == -INFINITY && lg[3] == -INFINITY && lg[4] == -INFINITY &&
                          lg[5] == -INFINITY && lg[9] == -INFINITY,
                          "start allows openers/values only");
                    for (int i = 0; i < 10; i++) lg[i] = 0.0;
                    check(lancius_token_dfa_filter(jt, (uint32_t[]){0}, 1, lg, 10) == 0 &&
                          lg[1] == 0 && lg[7] == 0 && lg[0] == -INFINITY && lg[6] == -INFINITY,
                          "after '{' only a key or '}'");
                    for (int i = 0; i < 10; i++) lg[i] = 0.0;
                    check(lancius_token_dfa_filter(jt, (uint32_t[]){0, 7}, 2, lg, 10) == 0 &&
                          lg[4] == 0 && lg[6] == -INFINITY && lg[1] == -INFINITY,
                          "after a key only ':'");
                    for (int i = 0; i < 10; i++) lg[i] = 0.0;
                    check(lancius_token_dfa_filter(jt, (uint32_t[]){0, 7, 4}, 3, lg, 10) == 0 &&
                          lg[6] == 0 && lg[8] == 0 && lg[0] == 0 &&
                          lg[1] == -INFINITY && lg[5] == -INFINITY,
                          "after ':' a value starts");
                    lancius_token_dfa_destroy(jt);
                }
                lancius_tokenizer_destroy(tkj);
            }
            remove(jpath);
            lancius_char_dfa_destroy(jd);
        }
    }

    /* Majority vote (self-consistency): 4 samples, answers 0,1,2,0. */
    {
        vary_answer_ctx_t vc = {0};
        uint32_t mout[8];
        size_t mlen = 0, votes = 0;
        uint32_t answer = 999;
        check(lancius_generate_majority(&s, vary_answer_logits, &vc, 5, NULL, 0, 3, &greedy,
                                        0, 0, last_token_answer, NULL, 4,
                                        mout, 8, &mlen, &answer, &votes) == 0,
              "majority vote runs");
        check(answer == 0 && votes == 2, "majority vote picks the most frequent answer");
        check(mlen == 3 && mout[2] == 0, "majority vote returns a completion of the winner");
        lancius_clear_error();
        check(lancius_generate_majority(&s, vary_answer_logits, &vc, 5, NULL, 0, 3, &greedy,
                                        0, 0, last_token_answer, NULL, 0,
                                        mout, 8, &mlen, &answer, &votes) != 0,
              "zero samples are rejected");
    }

    /* Rejection sampling: accept up to max_accept passing candidates. */
    {
        enum { STRIDE = 8, NACC = 3 };
        uint32_t acc[NACC][STRIDE];
        size_t acc_len[NACC];
        size_t nacc = 0;
        score_ctx_t rs = {0};
        lancius_sample_config_t full = {1.0, 0, 1.0, 1.0, 0.0, 0.0, 0.0};
        lancius_sampler_t sr;
        lancius_sampler_seed(&sr, 31);
        calls = 0;
        check(lancius_rejection_sample(&sr, toy_logits, &calls, 5, NULL, 0, 4, &full,
                                       0, 0, sum_score, &rs, 5, 0.0,
                                       &acc[0][0], STRIDE, NACC, acc_len, &nacc) == 0,
              "rejection sampling runs");
        check(nacc == NACC && rs.calls == NACC, "keeps max_accept candidates and stops scoring");
        check(acc_len[0] == 4 && acc[0][0] == 0 && acc[0][1] == 1, "accepted sequence is the generated one");

        lancius_sampler_t ss;
        lancius_sampler_seed(&ss, 31);
        uint32_t solo[STRIDE];
        size_t solo_len = 0;
        check(lancius_generate(&ss, toy_logits, &calls, 5, NULL, 0, 4, &full,
                               0, 0, solo, STRIDE, &solo_len) == 0 &&
              solo_len == acc_len[0] && memcmp(solo, acc[0], solo_len * sizeof(uint32_t)) == 0,
              "first accepted candidate equals a standalone draw");

        nacc = 99;
        lancius_sampler_seed(&sr, 5);
        check(lancius_rejection_sample(&sr, toy_logits, &calls, 5, NULL, 0, 4, &full,
                                       0, 0, sum_score, &rs, 5, 1e9,
                                       &acc[0][0], STRIDE, NACC, acc_len, &nacc) == 0 && nacc == 0,
              "a high threshold rejects everything");
    }
    }

    /* Constrained generation: the filter owns the admissible token set. */
    {
        filter_ctx_t fc = {0x15, 0}; /* allow 0, 2, 4 */
        calls = 0;
        check(lancius_generate_constrained(&s, toy_logits, &calls, toy_filter, &fc, 5,
                                           NULL, 0, 4, &greedy, 0, 0, NULL, NULL,
                                           out, 8, &out_len) == 0, "constrained generation runs");
        int allowed = 1;
        for (size_t i = 0; i < 4; i++)
            if (!(fc.allow_mask & (1u << out[i]))) allowed = 0;
        check(allowed, "filter kept every token in the allowed set");
        /* Unconstrained greedy would pick 1 at n=1; the filter removes it and
         * the tie between 0 and 2 resolves to the lowest index. */
        check(out[0] == 0 && out[1] == 0, "filter overrides the unconstrained argmax");

        fc.allow_mask = 0; /* everything masked: -inf logits must fail loud */
        calls = 0;
        lancius_clear_error();
        check(lancius_generate_constrained(&s, toy_logits, &calls, toy_filter, &fc, 5,
                                           NULL, 0, 2, &greedy, 0, 0, NULL, NULL,
                                           out, 8, &out_len) != 0,
              "all-masked generation fails loud");

        fc.allow_mask = 0x1f;
        fc.abort = 1;
        calls = 0;
        lancius_clear_error();
        check(lancius_generate_constrained(&s, toy_logits, &calls, toy_filter, &fc, 5,
                                           NULL, 0, 2, &greedy, 0, 0, NULL, NULL,
                                           out, 8, &out_len) != 0,
              "filter abort fails generation");
        check(lancius_get_error() != LANCIUS_ERROR_OK, "filter abort sets an error");
    }

    /* Best-of-N: the judge picks the highest-scoring candidate. */
    {
        score_ctx_t sc2 = {0};
        vary_ctx_t vc = {0};
        lancius_sampler_t sb;
        lancius_sampler_seed(&sb, 9);
        double best = -1.0;
        lancius_sample_config_t greedy2 = {0.0, 0, 1.0, 1.0, 0.0, 0.0, 0.0};
        check(lancius_generate_best_of(&sb, vary_logits, &vc, 3, NULL, 0, 1, &greedy2,
                                       0, 0, sum_score, &sc2, 3, out, 8, &out_len, &best) == 0,
              "best-of runs");
        check(sc2.calls == 3, "best-of scored every candidate");
        check(out_len == 1 && out[0] == 2 && best == 2.0,
              "best-of keeps the highest-scoring candidate");

        lancius_clear_error();
        check(lancius_generate_best_of(&sb, vary_logits, &vc, 3, NULL, 0, 1, &greedy2,
                                       0, 0, sum_score, &sc2, 0, out, 8, &out_len, &best) != 0,
              "best-of rejects zero candidates");
        lancius_clear_error();
        check(lancius_generate_best_of(&sb, vary_logits, &vc, 3, NULL, 0, 1, &greedy2,
                                       0, 0, fail_score, &sc2, 2, out, 8, &out_len, &best) != 0,
              "best-of propagates a scorer failure");
    }
}

/* -------------------- 7. KV cache -------------------- */
static void fill_rand(double* p, size_t n, unsigned seed) {
    unsigned x = seed;
    for (size_t i = 0; i < n; i++) {
        x = x * 1664525u + 1013904223u;
        p[i] = ((double)(x >> 8) / 16777216.0) - 0.5;
    }
}

static void audit_kv_cache(void) {
    printf("[7/15] KV-cache prefill + decode parity\n");
    enum { HEADS = 2, DIM = 4, PROMPT = 3 };

    double q3[PROMPT * HEADS * DIM], k3[PROMPT * HEADS * DIM], v3[PROMPT * HEADS * DIM];
    double q1[HEADS * DIM], k1[HEADS * DIM], v1[HEADS * DIM];
    fill_rand(q3, PROMPT * HEADS * DIM, 11);
    fill_rand(k3, PROMPT * HEADS * DIM, 22);
    fill_rand(v3, PROMPT * HEADS * DIM, 33);
    fill_rand(q1, HEADS * DIM, 44);
    fill_rand(k1, HEADS * DIM, 55);
    fill_rand(v1, HEADS * DIM, 66);

    /* Full-context reference: 4 tokens in one attention call. */
    double q4[4 * HEADS * DIM], k4[4 * HEADS * DIM], v4[4 * HEADS * DIM];
    memcpy(q4, q3, sizeof(q3)); memcpy(q4 + 3 * HEADS * DIM, q1, sizeof(q1));
    memcpy(k4, k3, sizeof(k3)); memcpy(k4 + 3 * HEADS * DIM, k1, sizeof(k1));
    memcpy(v4, v3, sizeof(v3)); memcpy(v4 + 3 * HEADS * DIM, v1, sizeof(v1));

    lancius_graph* gf = lancius_graph_create();
    lancius_node* qf = lancius_input_3d(gf, 4, HEADS, DIM);
    lancius_node* kf = lancius_input_3d(gf, 4, HEADS, DIM);
    lancius_node* vf = lancius_input_3d(gf, 4, HEADS, DIM);
    lancius_node* af = lancius_attention(gf, qf, kf, vf);
    lancius_schedule* sf = lancius_ir_schedule(gf);
    lancius_arena* scratch = lancius_arena_create(32 * 1024 * 1024);
    double full[4 * HEADS * DIM];
    int ok_full = 0;
    if (gf && qf && kf && vf && af && sf && scratch) {
        qf->rt->buffer = q4; kf->rt->buffer = k4; vf->rt->buffer = v4;
        lancius_clear_error();
        lancius_schedule_execute(sf, scratch);
        if (lancius_get_error() == LANCIUS_ERROR_OK) {
            memcpy(full, af->rt->buffer, sizeof(full));
            ok_full = 1;
        }
    }
    check(ok_full, "full-context attention reference runs");
    if (scratch) lancius_arena_destroy(scratch);
    if (sf) lancius_schedule_destroy(sf);
    if (gf) lancius_graph_destroy(gf);

    lancius_kv_cache* cache = lancius_kv_cache_create(8, HEADS, DIM, LANCIUS_DTYPE_FP64);
    check(cache != NULL, "KV cache creates");

    /* Prefill: 3 tokens through a bound cache. */
    lancius_graph* gp = lancius_graph_create();
    lancius_node* qp = lancius_input_3d(gp, PROMPT, HEADS, DIM);
    lancius_node* kp = lancius_input_3d(gp, PROMPT, HEADS, DIM);
    lancius_node* vp = lancius_input_3d(gp, PROMPT, HEADS, DIM);
    lancius_node* ap = lancius_attention(gp, qp, kp, vp);
    lancius_schedule* sp = lancius_ir_schedule(gp);
    lancius_arena* scratch_p = lancius_arena_create(32 * 1024 * 1024);
    double prefill[PROMPT * HEADS * DIM];
    int ok_prefill = 0;
    if (gp && qp && kp && vp && ap && sp && scratch_p && cache) {
        qp->rt->buffer = q3; kp->rt->buffer = k3; vp->rt->buffer = v3;
        lancius_node_bind_transformer_state(ap, cache);
        lancius_clear_error();
        lancius_schedule_execute(sp, scratch_p);
        if (lancius_get_error() == LANCIUS_ERROR_OK) {
            memcpy(prefill, ap->rt->buffer, sizeof(prefill));
            ok_prefill = 1;
        }
    }
    check(ok_prefill, "cache prefill executes");
    check(lancius_kv_cache_seq_len(cache) == PROMPT, "prefill appended all prompt tokens");
    if (ok_full && ok_prefill) {
        check(memcmp(prefill, full, sizeof(prefill)) == 0,
              "prefill output is bit-identical to full-context rows 0..2");
    }
    if (scratch_p) lancius_arena_destroy(scratch_p);
    if (sp) lancius_schedule_destroy(sp);
    if (gp) lancius_graph_destroy(gp);

    /* Decode: one token through a bound cache; must equal full-context row 3. */
    lancius_graph* gd = lancius_graph_create();
    lancius_node* qd = lancius_input_3d(gd, 1, HEADS, DIM);
    lancius_node* kd = lancius_input_3d(gd, 1, HEADS, DIM);
    lancius_node* vd = lancius_input_3d(gd, 1, HEADS, DIM);
    lancius_node* ad = lancius_attention(gd, qd, kd, vd);
    lancius_schedule* sd = lancius_ir_schedule(gd);
    lancius_arena* scratch_d = lancius_arena_create(32 * 1024 * 1024);
    double decoded[HEADS * DIM];
    int ok_decode = 0;
    if (gd && qd && kd && vd && ad && sd && scratch_d && cache) {
        qd->rt->buffer = q1; kd->rt->buffer = k1; vd->rt->buffer = v1;
        lancius_node_bind_transformer_state(ad, cache);
        lancius_clear_error();
        lancius_schedule_execute(sd, scratch_d);
        if (lancius_get_error() == LANCIUS_ERROR_OK) {
            memcpy(decoded, ad->rt->buffer, sizeof(decoded));
            ok_decode = 1;
        }
    }
    check(ok_decode, "cache decode executes");
    check(lancius_kv_cache_seq_len(cache) == PROMPT + 1, "decode appended exactly one token");
    if (ok_full && ok_decode) {
        const double* want = full + 3 * HEADS * DIM;
        double max_abs = 0.0;
        for (int i = 0; i < HEADS * DIM; i++) {
            double d = fabs(decoded[i] - want[i]);
            if (d > max_abs) max_abs = d;
        }
        check(max_abs < 1e-14, "decode output matches full-context last row");
        if (max_abs >= 1e-14) printf("        max abs diff %.3e\n", max_abs);
    }

    /* The cache must refuse to overflow its max sequence length. */
    if (cache) {
        double junk[HEADS * DIM] = {0};
        size_t before = lancius_kv_cache_seq_len(cache);
        size_t room = 8 - before;
        for (size_t i = 0; i < room; i++) (void)lancius_kv_cache_append(cache, junk, junk, 1);
        check(lancius_kv_cache_seq_len(cache) == 8, "cache fills to capacity");
        lancius_clear_error();
        check(lancius_kv_cache_append(cache, junk, junk, 1) != 0, "cache overflow is refused");
        check(lancius_get_error() != LANCIUS_ERROR_OK, "overflow sets an error");
        check(lancius_kv_cache_seq_len(cache) == 8, "failed append left length unchanged");
    }

    if (scratch_d) lancius_arena_destroy(scratch_d);
    if (sd) lancius_schedule_destroy(sd);
    if (gd) lancius_graph_destroy(gd);
    if (cache) lancius_kv_cache_destroy(cache);

    /* GQA decode: the cache stores KV heads only, and the last-row output
     * must match full-context GQA exactly. */
    {
        enum { HQ = 4, HKV = 2, GD = 2, GP = 4, GS = GP + 1 };
        double qp[GP * HQ * GD], kp[GP * HKV * GD], vp[GP * HKV * GD];
        double qn[HQ * GD], kn[HKV * GD], vn[HKV * GD];
        double qall[GS * HQ * GD], kall[GS * HKV * GD], vall[GS * HKV * GD];
        fill_rand(qp, GP * HQ * GD, 71);
        fill_rand(kp, GP * HKV * GD, 72);
        fill_rand(vp, GP * HKV * GD, 73);
        fill_rand(qn, HQ * GD, 74);
        fill_rand(kn, HKV * GD, 75);
        fill_rand(vn, HKV * GD, 76);
        memcpy(qall, qp, sizeof(qp)); memcpy(qall + GP * HQ * GD, qn, sizeof(qn));
        memcpy(kall, kp, sizeof(kp)); memcpy(kall + GP * HKV * GD, kn, sizeof(kn));
        memcpy(vall, vp, sizeof(vp)); memcpy(vall + GP * HKV * GD, vn, sizeof(vn));

        lancius_graph* gg = lancius_graph_create();
        lancius_node* qf = lancius_input_3d(gg, GS, HQ, GD);
        lancius_node* kf = lancius_input_3d(gg, GS, HKV, GD);
        lancius_node* vf = lancius_input_3d(gg, GS, HKV, GD);
        lancius_node* ag = (qf && kf && vf) ? lancius_gqa(gg, qf, kf, vf, HQ, HKV) : NULL;
        lancius_schedule* sgf = lancius_ir_schedule(gg);
        lancius_arena* arf = lancius_arena_create(32 * 1024 * 1024);
        double gfull[GS * HQ * GD];
        int gok_full = 0;
        if (gg && ag && sgf && arf) {
            qf->rt->buffer = qall; kf->rt->buffer = kall; vf->rt->buffer = vall;
            lancius_clear_error();
            lancius_schedule_execute(sgf, arf);
            if (lancius_get_error() == LANCIUS_ERROR_OK) {
                memcpy(gfull, ag->rt->buffer, sizeof(gfull));
                gok_full = 1;
            }
        }
        check(gok_full, "full-context GQA reference runs");
        if (arf) lancius_arena_destroy(arf);
        if (sgf) lancius_schedule_destroy(sgf);
        if (gg) lancius_graph_destroy(gg);

        lancius_kv_cache* gc = lancius_kv_cache_create(8, HKV, GD, LANCIUS_DTYPE_FP64);
        check(gc != NULL, "GQA KV cache creates with KV heads");

        lancius_graph* g1 = lancius_graph_create();
        lancius_node* q1 = lancius_input_3d(g1, GP, HQ, GD);
        lancius_node* k1 = lancius_input_3d(g1, GP, HKV, GD);
        lancius_node* v1 = lancius_input_3d(g1, GP, HKV, GD);
        lancius_node* a1 = (q1 && k1 && v1 && gc) ? lancius_gqa(g1, q1, k1, v1, HQ, HKV) : NULL;
        lancius_schedule* sg1 = lancius_ir_schedule(g1);
        lancius_arena* ar1 = lancius_arena_create(32 * 1024 * 1024);
        double gpre[GP * HQ * GD];
        int gok_pre = 0;
        if (g1 && a1 && sg1 && ar1) {
            q1->rt->buffer = qp; k1->rt->buffer = kp; v1->rt->buffer = vp;
            lancius_node_bind_transformer_state(a1, gc);
            lancius_clear_error();
            lancius_schedule_execute(sg1, ar1);
            if (lancius_get_error() == LANCIUS_ERROR_OK) {
                memcpy(gpre, a1->rt->buffer, sizeof(gpre));
                gok_pre = 1;
            }
        }
        check(gok_pre, "GQA cache prefill executes");
        check(gc && lancius_kv_cache_seq_len(gc) == GP, "GQA prefill appended all prompt tokens");
        if (gok_full && gok_pre) {
            check(memcmp(gpre, gfull, sizeof(gpre)) == 0,
                  "GQA prefill is bit-identical to full-context rows 0..3");
        }
        if (ar1) lancius_arena_destroy(ar1);
        if (sg1) lancius_schedule_destroy(sg1);
        if (g1) lancius_graph_destroy(g1);

        lancius_graph* g2 = lancius_graph_create();
        lancius_node* q2 = lancius_input_3d(g2, 1, HQ, GD);
        lancius_node* k2 = lancius_input_3d(g2, 1, HKV, GD);
        lancius_node* v2 = lancius_input_3d(g2, 1, HKV, GD);
        lancius_node* a2 = (q2 && k2 && v2 && gc) ? lancius_gqa(g2, q2, k2, v2, HQ, HKV) : NULL;
        lancius_schedule* sg2 = lancius_ir_schedule(g2);
        lancius_arena* ar2 = lancius_arena_create(32 * 1024 * 1024);
        double gdec[HQ * GD];
        int gok_dec = 0;
        if (g2 && a2 && sg2 && ar2) {
            q2->rt->buffer = qn; k2->rt->buffer = kn; v2->rt->buffer = vn;
            lancius_node_bind_transformer_state(a2, gc);
            lancius_clear_error();
            lancius_schedule_execute(sg2, ar2);
            if (lancius_get_error() == LANCIUS_ERROR_OK) {
                memcpy(gdec, a2->rt->buffer, sizeof(gdec));
                gok_dec = 1;
            }
        }
        check(gok_dec, "GQA cache decode executes");
        check(gc && lancius_kv_cache_seq_len(gc) == GS, "GQA decode appended exactly one token");
        if (gok_full && gok_dec) {
            const double* want = gfull + GP * HQ * GD;
            double max_abs = 0.0;
            for (int i = 0; i < HQ * GD; i++) {
                double d = fabs(gdec[i] - want[i]);
                if (d > max_abs) max_abs = d;
            }
            check(max_abs < 1e-14, "GQA decode matches full-context last row");
            if (max_abs >= 1e-14) printf("        max abs diff %.3e\n", max_abs);
        }
        if (ar2) lancius_arena_destroy(ar2);
        if (sg2) lancius_schedule_destroy(sg2);
        if (g2) lancius_graph_destroy(g2);
        if (gc) lancius_kv_cache_destroy(gc);
    }

    /* FP32 cache storage: half the bytes, widened on read by the scheduler.
     * The decode output must match the FP64 cache within rounding. */
    {
        enum { FH = 2, FD = 4, FT = 4 };
        lancius_kv_cache* c64 = lancius_kv_cache_create(8, FH, FD, LANCIUS_DTYPE_FP64);
        lancius_kv_cache* c32 = lancius_kv_cache_create(8, FH, FD, LANCIUS_DTYPE_FP32);
        check(c64 && c32, "FP32 cache creates");
        check(c32 && lancius_kv_cache_dtype(c32) == LANCIUS_DTYPE_FP32, "cache reports FP32");
        lancius_clear_error();
        check(lancius_kv_cache_create_paged(8, FH, FD, LANCIUS_DTYPE_FP32, 1, 2) == NULL,
              "paged cache rejects FP32");
        check(lancius_get_error() == LANCIUS_ERROR_UNSUPPORTED_DTYPE,
              "paged FP32 error is UNSUPPORTED_DTYPE");

        double hist[FT][FH * FD], qv[FH * FD];
        fill_rand(&hist[0][0], FT * FH * FD, 301);
        fill_rand(qv, FH * FD, 302);
        check(c32 && lancius_kv_cache_append(c32, hist, hist, FT) == 0, "FP32 cache appends");
        check(c64 && lancius_kv_cache_append(c64, hist, hist, FT) == 0, "FP64 cache appends");

        size_t len32 = 0;
        const float* kf = c32 ? (const float*)lancius_kv_cache_k_buffer_f32(c32, &len32) : NULL;
        check(kf && len32 == FT && kf[0] == (float)hist[0][0] && kf[FH * FD] == (float)hist[1][0],
              "FP32 cache stores rounded values");

        lancius_graph* gf = lancius_graph_create();
        lancius_node* qf = lancius_input_3d(gf, 1, FH, FD);
        lancius_node* kf_in = lancius_input_3d(gf, 1, FH, FD);
        lancius_node* vf = lancius_input_3d(gf, 1, FH, FD);
        lancius_node* af = (qf && kf_in && vf) ? lancius_attention(gf, qf, kf_in, vf) : NULL;
        lancius_schedule* sf = lancius_ir_schedule(gf);
        lancius_arena* arf = lancius_arena_create(16 * 1024 * 1024);
        check(af && sf && arf, "FP32 cache decode graph builds");
        if (af && sf && arf && c64 && c32) {
            double out64[FH * FD], out32[FH * FD];
            for (int mode = 0; mode < 2; mode++) {
                lancius_arena_reset(arf);
                for (uint32_t wi = 0; wi < gf->node_count; wi++) {
                    lancius_node* nn = gf->nodes[wi];
                    if (nn->op != LANCIUS_OP_INPUT && nn->op != LANCIUS_OP_CONST) nn->rt->buffer = NULL;
                }
                lancius_node_bind_transformer_state(af, mode ? c32 : c64);
                qf->rt->buffer = qv;
                kf_in->rt->buffer = qv;
                vf->rt->buffer = qv;
                lancius_clear_error();
                lancius_schedule_execute(sf, arf);
                if (lancius_get_error() != LANCIUS_ERROR_OK) { check(0, "FP32 cache decode executes"); }
                memcpy(mode ? out32 : out64, af->rt->buffer, sizeof(out64));
            }
            double worst = 0.0;
            for (int i = 0; i < FH * FD; i++) {
                double d = fabs(out64[i] - out32[i]);
                if (d > worst) worst = d;
            }
            check(worst < 1e-5, "FP32 cache decode matches FP64 within rounding");
            if (worst >= 1e-5) printf("        max abs diff %.3e\n", worst);
        }
        if (arf) lancius_arena_destroy(arf);
        if (sf) lancius_schedule_destroy(sf);
        lancius_graph_destroy(gf);
        if (c64) lancius_kv_cache_destroy(c64);
        if (c32) lancius_kv_cache_destroy(c32);
    }
}

/* -------------------- 8. v2 serialization round-trip -------------------- */
static void audit_serialize_new_ops(void) {
    printf("[8/15] v2 serialization round-trip\n");
    enum { R = 3, C = 4 };
    const double logits_data[R * C] = {
         0.2, -0.1,  0.7,  0.0,
        -0.4,  0.9,  0.3, -0.8,
         1.1,  0.2, -0.5,  0.4
    };
    const double ids_data[R] = {1.0, 3.0, 0.0};

    lancius_graph* g = lancius_graph_create();
    check(g != NULL, "round-trip graph create");
    if (!g) return;
    lancius_node* logits = lancius_input(g, R, C);
    lancius_node* ids = lancius_input(g, R, 1);
    lancius_node* loss = lancius_cross_entropy_tokens(g, logits, ids, kIgnore);
    check(logits && ids && loss, "round-trip CE graph builds");
    if (!logits || !ids || !loss) { lancius_graph_destroy(g); return; }
    logits->rt->buffer = (double*)malloc(sizeof(logits_data));
    ids->rt->buffer = (double*)malloc(sizeof(ids_data));
    memcpy(logits->rt->buffer, logits_data, sizeof(logits_data));
    memcpy(ids->rt->buffer, ids_data, sizeof(ids_data));

    const char* path = "/tmp/audit_ce_tokens_roundtrip.lancius";
    check(lancius_graph_save_v2(g, path) == 0, "CE_TOKENS graph saves");
    lancius_graph* loaded = lancius_graph_load_v2(path);
    check(loaded != NULL, "CE_TOKENS graph loads");
    if (loaded) {
        check(loaded->node_count == g->node_count, "node count survives");
        lancius_node* ll = NULL;
        lancius_node* li = NULL;
        for (uint32_t i = 0; i < loaded->node_count; i++) {
            lancius_node* n = loaded->nodes[i];
            if (n->op == LANCIUS_OP_CE_TOKENS) ll = n;
            if (n->op == LANCIUS_OP_INPUT && n->ndim == 2 && n->shape[1] == 1) li = n;
        }
        check(ll != NULL, "CE_TOKENS node reconstructed");
        check(li != NULL, "id input reconstructed");
        if (ll) {
            check(ll->attr_val == kIgnore, "ignore_index attr survives");
            check(ll->input_count == 2, "CE_TOKENS arity survives");
            check(ll->ndim == 2 && ll->shape[0] == 1 && ll->shape[1] == 1,
                  "CE_TOKENS scalar shape survives");
        }
        if (ll && li) {
            check(li->rt->buffer != NULL, "loaded id input is materialized");
            if (li->rt->buffer) {
                memcpy(li->rt->buffer, ids_data, sizeof(ids_data));
                lancius_node* lin = (lancius_node*)ll->inputs[0];
                check(lin && lin->op == LANCIUS_OP_INPUT && lin->rt->buffer != NULL,
                      "loaded logits input is materialized");
                if (lin && lin->op == LANCIUS_OP_INPUT && lin->rt->buffer) {
                    lancius_schedule* s = lancius_ir_schedule(loaded);
                    lancius_arena* a = lancius_arena_create(16 * 1024 * 1024);
                    check(s && a, "loaded graph schedules");
                    if (s && a) {
                        lancius_clear_error();
                        lancius_schedule_execute(s, a);
                        check(lancius_get_error() == LANCIUS_ERROR_OK, "loaded graph executes");
                        double want = reference_ce_tokens(logits_data, ids_data, R, C);
                        check_close(ll->rt->buffer[0], want, 1e-13,
                                    "loaded graph reproduces the loss");
                    }
                    if (s) lancius_schedule_destroy(s);
                    if (a) lancius_arena_destroy(a);
                }
            }
        }
        lancius_graph_destroy(loaded);
    }
    remove(path);

    /* A training-only backward op may be saved but must never load. */
    lancius_graph* gb = lancius_graph_create();
    if (gb) {
        lancius_node* xb = lancius_input(gb, R, C);
        lancius_node* ib = lancius_input(gb, R, 1);
        lancius_node* gs = lancius_const_scalar(gb, 1.0, 2);
        lancius_node* bw = lancius_cross_entropy_tokens_bwd(gb, xb, ib, gs, kIgnore);
        check(xb && ib && gs && bw, "backward-op graph builds");
        if (xb && ib && gs && bw) {
            const char* bpath = "/tmp/audit_ce_tokens_bwd_reject.lancius";
            check(lancius_graph_save_v2(gb, bpath) == 0, "backward-op graph saves");
            lancius_clear_error();
            lancius_graph* bad = lancius_graph_load_v2(bpath);
            check(bad == NULL, "loader rejects a backward op");
            check(lancius_get_error() != LANCIUS_ERROR_OK, "rejection sets an error");
            if (bad) lancius_graph_destroy(bad);
            remove(bpath);
        }
        lancius_graph_destroy(gb);
    }

    free(logits->rt->buffer);
    free(ids->rt->buffer);
    lancius_graph_destroy(g);
}

/* -------------------- 9. decode session -------------------- */
static void audit_decode_session(void) {
    printf("[9/15] decode session introspection\n");
    enum { DV = 6, DD = 4, DP = 3 };
    double emb[DV * DD], posw[DP * DD], head[DD * DV];
    for (int i = 0; i < DV * DD; i++) emb[i] = 0.01 * (i + 1);
    for (int i = 0; i < DP * DD; i++) posw[i] = -0.02 * (i + 1);
    for (int i = 0; i < DD * DV; i++) head[i] = 0.03 * ((i % 5) - 2);

    lancius_graph* g = lancius_graph_create();
    check(g != NULL, "decode graph create");
    if (!g) return;
    lancius_node* tok = lancius_input(g, 1, 1);
    lancius_node* pos = lancius_input(g, 1, 1);
    lancius_node* embW = lancius_input(g, DV, DD);
    lancius_node* posW = lancius_input(g, DP, DD);
    lancius_node* headW = lancius_input(g, DD, DV);
    lancius_node* e1 = lancius_embedding(g, tok, embW);
    lancius_node* e2 = lancius_embedding(g, pos, posW);
    lancius_node* x3 = (e1 && e2) ? lancius_add(g, e1, e2) : NULL;
    lancius_node* x = x3 ? lancius_reshape(g, x3, 2, 1, DD, 1, 1) : NULL;
    lancius_node* logits = x ? lancius_matmul(g, x, headW) : NULL;
    check(tok && pos && embW && posW && headW && e1 && e2 && x3 && x && logits,
          "decode graph builds");
    if (!logits) { lancius_graph_destroy(g); return; }
    lancius_node_bind_external(embW, emb);
    lancius_node_bind_external(posW, posw);
    lancius_node_bind_external(headW, head);

    lancius_decode_session* sess = lancius_decode_session_create(g, 0);
    check(sess != NULL, "session infers vocab/max_seq");
    if (sess) {
        check(lancius_decode_session_vocab(sess) == DV, "session vocab");
        check(lancius_decode_session_max_seq(sess) == DP, "session max_seq from pos table");
        check(lancius_decode_session_layer_count(sess) == 0, "session reports zero layers");

        double out[DV];
        check(lancius_decode_session_step(sess, 2, 0, out) == 0, "session step executes");
        int finite = 1;
        for (int i = 0; i < DV; i++) if (!isfinite(out[i])) finite = 0;
        check(finite, "session logits are finite");

        /* score_sequence against the closed-form log-probability of the same
         * graph (independent of the session). */
        {
            uint32_t sq[3] = {2, 5, 1};
            double want_lp = 0.0;
            for (int i = 0; i + 1 < 3; i++) {
                double lg[DV];
                for (int v = 0; v < DV; v++) {
                    double acc = 0.0;
                    for (int d = 0; d < DD; d++)
                        acc += (emb[sq[i] * DD + d] + posw[i * DD + d]) * head[d * DV + v];
                    lg[v] = acc;
                }
                double m = lg[0];
                for (int v = 1; v < DV; v++) if (lg[v] > m) m = lg[v];
                double sum = 0.0;
                for (int v = 0; v < DV; v++) sum += exp(lg[v] - m);
                want_lp += (lg[sq[i + 1]] - m) - log(sum);
            }
            double got_lp = 0.0;
            check(lancius_decode_score_sequence(sess, sq, 3, &got_lp) == 0,
                  "score_sequence runs");
            check(fabs(got_lp - want_lp) < 1e-12,
                  "score_sequence matches the closed-form log-prob");
        }

        lancius_clear_error();
        check(lancius_decode_session_step(sess, DV, 0, out) != 0, "out-of-vocab token rejected");
        check(lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "token error is NUMERICAL");

        lancius_clear_error();
        check(lancius_decode_session_step(sess, 1, DP, out) != 0, "position past max_seq rejected");
        check(lancius_get_error() == LANCIUS_ERROR_LIMIT, "position error is LIMIT");

        check(lancius_decode_session_reset(sess) == 0, "session reset");
        check(lancius_decode_session_step(sess, 0, 0, out) == 0, "step after reset");
        lancius_decode_session_destroy(sess);
    }
    lancius_graph_destroy(g);

    /* No position embedding: max_seq must be supplied explicitly. */
    lancius_graph* g2 = lancius_graph_create();
    if (g2) {
        lancius_node* t2 = lancius_input(g2, 1, 1);
        lancius_node* w2 = lancius_input(g2, DV, DD);
        lancius_node* h2 = lancius_input(g2, DD, DV);
        lancius_node* e3 = lancius_embedding(g2, t2, w2);
        lancius_node* x2 = e3 ? lancius_reshape(g2, e3, 2, 1, DD, 1, 1) : NULL;
        lancius_node* o2 = x2 ? lancius_matmul(g2, x2, h2) : NULL;
        check(o2 != NULL, "position-free graph builds");
        if (o2) {
            lancius_node_bind_external(w2, emb);
            lancius_node_bind_external(h2, head);
            lancius_clear_error();
            check(lancius_decode_session_create(g2, 0) == NULL,
                  "position-free graph needs an explicit max_seq");
            check(lancius_get_error() == LANCIUS_ERROR_INVALID_MODEL,
                  "missing max_seq error is INVALID_MODEL");
            lancius_decode_session* s2 = lancius_decode_session_create(g2, 4);
            check(s2 != NULL, "explicit max_seq accepts a position-free graph");
            if (s2) {
                check(lancius_decode_session_max_seq(s2) == 4, "explicit max_seq honored");
                double out[DV];
                check(lancius_decode_session_step(s2, 1, 3, out) == 0, "position-free step");
                lancius_decode_session_destroy(s2);
            }
        }
        lancius_graph_destroy(g2);
    }

    /* Two unconsumed [1,V] roots are ambiguous. */
    lancius_graph* g3 = lancius_graph_create();
    if (g3) {
        lancius_node* t3 = lancius_input(g3, 1, 1);
        lancius_node* w3 = lancius_input(g3, DV, DD);
        lancius_node* h3 = lancius_input(g3, DD, DV);
        lancius_node* e4 = lancius_embedding(g3, t3, w3);
        lancius_node* x3b = e4 ? lancius_reshape(g3, e4, 2, 1, DD, 1, 1) : NULL;
        lancius_node* o3 = x3b ? lancius_matmul(g3, x3b, h3) : NULL;
        lancius_node* o4 = x3b ? lancius_matmul(g3, x3b, h3) : NULL;
        check(o3 && o4, "two-root graph builds");
        if (o3 && o4) {
            lancius_clear_error();
            check(lancius_decode_session_create(g3, 4) == NULL, "ambiguous output rejected");
            check(lancius_get_error() == LANCIUS_ERROR_INVALID_MODEL,
                  "ambiguous output error is INVALID_MODEL");
        }
        lancius_graph_destroy(g3);
    }

    /* RoPE + KV cache through the session: each decode step must rotate at
     * its absolute position (cache length), matching the same row of a
     * full-context graph. Without the session binding RoPE to the layer's
     * cache, every step would rotate as position 0. */
    {
        enum { RV = 4, RS = 4, RD = 2 }; /* vocab, seq, rope half-dim */
        double emb[RV * 2 * RD], head[RD * RV];
        double vv[RS][RD], toks[RS];
        fill_rand(emb, RV * 2 * RD, 81);
        fill_rand(head, RD * RV, 82);
        for (int i = 0; i < RS; i++) {
            toks[i] = (double)(i % RV);
            fill_rand(vv[i], RD, 83 + i);
        }

        /* Full-context reference. */
        double full[RS * RV];
        {
            lancius_graph* gf = lancius_graph_create();
            lancius_node* tf = lancius_input(gf, RS, 1);
            lancius_node* ewf = lancius_input(gf, RV, 2 * RD);
            lancius_node* vf = lancius_input_3d(gf, RS, 1, RD);
            lancius_node* hf = lancius_input(gf, RD, RV);
            lancius_node* ef = (tf && ewf) ? lancius_embedding(gf, tf, ewf) : NULL;
            lancius_node* qkf = ef ? lancius_rope(gf, ef, RS, 1, RD) : NULL;
            lancius_node* qf = qkf ? lancius_slice(gf, qkf, 2, 0, RD) : NULL;
            lancius_node* kf = qkf ? lancius_slice(gf, qkf, 2, RD, RD) : NULL;
            lancius_node* af = (qf && kf && vf) ? lancius_attention(gf, qf, kf, vf) : NULL;
            lancius_node* af2 = af ? lancius_reshape(gf, af, 2, RS, RD, 1, 1) : NULL;
            lancius_node* lf = (af2 && hf) ? lancius_matmul(gf, af2, hf) : NULL;
            lancius_schedule* sf = lancius_ir_schedule(gf);
            lancius_arena* arf = lancius_arena_create(32 * 1024 * 1024);
            int ok = 0;
            if (lf && sf && arf) {
                tf->rt->buffer = toks;
                ewf->rt->buffer = emb;
                vf->rt->buffer = &vv[0][0];
                hf->rt->buffer = head;
                lancius_clear_error();
                lancius_schedule_execute(sf, arf);
                if (lancius_get_error() == LANCIUS_ERROR_OK && lf->rt->buffer) {
                    memcpy(full, lf->rt->buffer, sizeof(full));
                    ok = 1;
                }
            }
            check(ok, "full-context RoPE attention reference runs");
            if (arf) lancius_arena_destroy(arf);
            if (sf) lancius_schedule_destroy(sf);
            lancius_graph_destroy(gf);
        }

        /* Same graph, one token at a time, through the decode session. */
        lancius_graph* gd = lancius_graph_create();
        lancius_node* td = lancius_input(gd, 1, 1);
        lancius_node* ewd = lancius_input(gd, RV, 2 * RD);
        lancius_node* vd = lancius_input_3d(gd, 1, 1, RD);
        lancius_node* hd = lancius_input(gd, RD, RV);
        lancius_node* ed = (td && ewd) ? lancius_embedding(gd, td, ewd) : NULL;
        lancius_node* qkd = ed ? lancius_rope(gd, ed, 1, 1, RD) : NULL;
        lancius_node* qd = qkd ? lancius_slice(gd, qkd, 2, 0, RD) : NULL;
        lancius_node* kd = qkd ? lancius_slice(gd, qkd, 2, RD, RD) : NULL;
        lancius_node* ad = (qd && kd && vd) ? lancius_attention(gd, qd, kd, vd) : NULL;
        lancius_node* ad2 = ad ? lancius_reshape(gd, ad, 2, 1, RD, 1, 1) : NULL;
        lancius_node* ld = (ad2 && hd) ? lancius_matmul(gd, ad2, hd) : NULL;
        check(ld != NULL, "RoPE decode graph builds");
        if (ld) {
            ewd->rt->buffer = emb;
            hd->rt->buffer = head;
            lancius_decode_session* s = lancius_decode_session_create(gd, RS);
            check(s != NULL, "RoPE decode session creates (explicit max_seq)");
            if (s) {
                check(lancius_decode_session_layer_count(s) == 1, "RoPE session binds one layer");
                int ok = 1;
                double worst = 0.0;
                for (int p = 0; p < RS; p++) {
                    double out[RV];
                    vd->rt->buffer = vv[p];
                    if (lancius_decode_session_step(s, (uint32_t)toks[p], (size_t)p, out) != 0) { ok = 0; break; }
                    for (int i = 0; i < RV; i++) {
                        double d = fabs(out[i] - full[p * RV + i]);
                        if (d > worst) worst = d;
                    }
                }
                check(ok && worst < 1e-12, "RoPE decode positions match full-context rows");
                if (worst >= 1e-12) printf("        max abs diff %.3e\n", worst);
                lancius_decode_session_destroy(s);
            }
        }
        lancius_graph_destroy(gd);
    }
}

/* Deterministic decode fixture for the CLI gate: the graph maps one token id
 * to logits whose argmax is that same id (one-hot embedding and transposed
 * head). Greedy generation therefore echoes the prompt, which makes
 * `lancius generate` testable without training. */
static int write_decode_fixture(const char* path, size_t vocab, size_t batch) {
    enum { FP = 8 };
    const size_t FD = vocab;
    double* emb = (double*)calloc(vocab * FD, sizeof(double));
    double* posw = (double*)calloc(FP * FD, sizeof(double));
    double* head = (double*)calloc(FD * vocab, sizeof(double));
    if (!emb || !posw || !head) { free(emb); free(posw); free(head); return 1; }
    for (size_t i = 0; i < vocab; i++) emb[i * FD + i] = 1.0;
    for (size_t i = 0; i < FD; i++) head[i * vocab + i] = 1.0;

    lancius_graph* g = lancius_graph_create();
    int rc = 1;
    if (!g) goto out;
    lancius_node* tok = lancius_input(g, batch, 1);
    lancius_node* pos = lancius_input(g, batch, 1);
    lancius_node* embW = lancius_input(g, vocab, FD);
    lancius_node* posW = lancius_input(g, FP, FD);
    lancius_node* headW = lancius_input(g, FD, vocab);
    lancius_node* e1 = (tok && embW) ? lancius_embedding(g, tok, embW) : NULL;
    lancius_node* e2 = (pos && posW) ? lancius_embedding(g, pos, posW) : NULL;
    lancius_node* a = (e1 && e2) ? lancius_add(g, e1, e2) : NULL;
    lancius_node* x = a ? lancius_reshape(g, a, 2, batch, FD, 1, 1) : NULL;
    if (!x || !headW || !lancius_matmul(g, x, headW)) {
        fprintf(stderr, "fixture build failed: %s\n", lancius_error_string(lancius_get_error()));
        lancius_graph_destroy(g);
        goto out;
    }
    lancius_node_bind_external(embW, emb);
    lancius_node_bind_external(posW, posw);
    lancius_node_bind_external(headW, head);
    rc = lancius_graph_save_v2(g, path);
    if (rc != 0)
        fprintf(stderr, "fixture save failed: %s\n", lancius_error_string(lancius_get_error()));
    lancius_graph_destroy(g);
out:
    free(emb);
    free(posw);
    free(head);
    return rc == 0 ? 0 : 1;
}

/* -------------------- 10. tokenizer -------------------- */
static void write_bytes_file(const char* path, const char* bytes, size_t n) {
    FILE* f = fopen(path, "wb");
    if (!f) return;
    if (n) fwrite(bytes, 1, n, f);
    fclose(f);
}

static void audit_tokenizer(void) {
    printf("[10/15] tokenizer\n");
    const char* path = "/tmp/audit_tokenizer_vocab.txt";

    lancius_tokenizer* bt = lancius_tokenizer_byte_level();
    check(bt != NULL, "byte-level tokenizer creates");
    if (bt) {
        uint32_t ids[4];
        size_t n = 0;
        char back[4];
        size_t bn = 0;
        const char txt[3] = {'h', 'i', (char)0xFF};
        check(lancius_tokenizer_vocab(bt) == 256, "byte-level vocab is 256");
        check(lancius_tokenizer_is_byte_level(bt) == 1, "byte-level reports itself");
        check(lancius_tokenizer_encode(bt, txt, 3, ids, 4, &n) == 0 && n == 3, "byte encode");
        check(ids[0] == 'h' && ids[1] == 'i' && ids[2] == 255, "byte ids are byte values");
        check(lancius_tokenizer_decode(bt, ids, 3, back, 4, &bn) == 0 && bn == 3 &&
              memcmp(back, txt, 3) == 0, "byte round-trip");
        lancius_clear_error();
        {
            uint32_t bad = 256;
            check(lancius_tokenizer_decode(bt, &bad, 1, back, 4, &bn) != 0, "byte id 256 rejected");
        }
        check(lancius_get_error() == LANCIUS_ERROR_INVALID_MODEL, "byte id error is INVALID_MODEL");
        check(lancius_tokenizer_encode(bt, txt, 3, ids, 2, &n) != 0, "byte encode cap enforced");
        lancius_tokenizer_destroy(bt);
    }

    /* a, b, ab, newline, NUL -- escapes are decoded from the file */
    const char vocab_text[] = "a\nb\nab\n\\n\n\\x00\n";
    write_bytes_file(path, vocab_text, sizeof(vocab_text) - 1);
    lancius_tokenizer* t = lancius_tokenizer_load(path);
    check(t != NULL, "vocab tokenizer loads");
    if (t) {
        uint32_t ids[8];
        size_t n = 0;
        char out[8];
        size_t on = 0;
        check(lancius_tokenizer_vocab(t) == 5, "vocab count is 5");
        check(lancius_tokenizer_is_byte_level(t) == 0, "vocab tokenizer is not byte level");
        check(lancius_tokenizer_encode(t, "aba", 3, ids, 8, &n) == 0 && n == 2 &&
              ids[0] == 2 && ids[1] == 0,
              "greedy longest match (ab beats a+b)");
        check(lancius_tokenizer_encode(t, "\n", 1, ids, 8, &n) == 0 && n == 1 && ids[0] == 3,
              "escaped newline token");
        check(lancius_tokenizer_encode(t, "\0", 1, ids, 8, &n) == 0 && n == 1 && ids[0] == 4,
              "escaped NUL token");
        uint32_t seq[3] = {2, 3, 4};
        check(lancius_tokenizer_decode(t, seq, 3, out, 8, &on) == 0 && on == 4 &&
              out[0] == 'a' && out[1] == 'b' && out[2] == '\n' && out[3] == 0,
              "decode ab + newline + NUL");
        lancius_clear_error();
        check(lancius_tokenizer_encode(t, "z", 1, ids, 8, &n) != 0, "unencodable text rejected");
        check(lancius_get_error() == LANCIUS_ERROR_INVALID_MODEL, "unencodable error is INVALID_MODEL");
        lancius_clear_error();
        {
            uint32_t bad = 5;
            check(lancius_tokenizer_decode(t, &bad, 1, out, 8, &on) != 0, "unknown id rejected");
        }
        check(lancius_get_error() == LANCIUS_ERROR_INVALID_MODEL, "unknown id error is INVALID_MODEL");
        check(lancius_tokenizer_decode(t, seq, 3, out, 2, &on) != 0, "decode cap enforced");
        check(lancius_tokenizer_encode(t, "ab", 2, ids, 0, &n) != 0, "encode cap enforced");
        lancius_tokenizer_destroy(t);
    }

    write_bytes_file(path, "a\na\n", 4);
    lancius_clear_error();
    check(lancius_tokenizer_load(path) == NULL, "duplicate token rejected");
    check(lancius_get_error() == LANCIUS_ERROR_INVALID_MODEL, "duplicate error is INVALID_MODEL");
    write_bytes_file(path, "a\n\nb\n", 5);
    lancius_clear_error();
    check(lancius_tokenizer_load(path) == NULL, "interior blank line rejected");
    write_bytes_file(path, "", 0);
    lancius_clear_error();
    check(lancius_tokenizer_load(path) == NULL, "empty vocab rejected");
    write_bytes_file(path, "\\q\n", 3);
    lancius_clear_error();
    check(lancius_tokenizer_load(path) == NULL, "bad escape rejected");
    write_bytes_file(path, "\\x0\n", 4);
    lancius_clear_error();
    check(lancius_tokenizer_load(path) == NULL, "short hex escape rejected");
    remove(path);
    lancius_clear_error();
    check(lancius_tokenizer_load("/tmp/no_such_vocab.txt") == NULL, "missing vocab rejected");
    check(lancius_get_error() == LANCIUS_ERROR_IO, "missing vocab error is IO");
}

/* -------------------- 11. safetensors -------------------- */
static void write_st_raw(const char* path, const char* json, const void* data, size_t data_len) {
    FILE* f = fopen(path, "wb");
    if (!f) return;
    uint64_t len = strlen(json);
    uint8_t lb[8];
    for (int i = 0; i < 8; i++) lb[i] = (uint8_t)(len >> (8 * i));
    fwrite(lb, 1, 8, f);
    fwrite(json, 1, (size_t)len, f);
    if (data && data_len) fwrite(data, 1, data_len, f);
    fclose(f);
}

static void audit_safetensors(void) {
    printf("[11/15] safetensors read/write\n");
    const char* path = "/tmp/audit_st.safetensors";
    const char* bad = "/tmp/audit_st_bad.safetensors";

    double w64[4] = {1.5, -2.25, 3.0, 0.125};
    float w32[3] = {0.5f, -1.0f, 2.0f};
    int32_t wi32[2] = {7, -3};
    uint8_t wu8[4] = {0, 1, 254, 255};
    uint16_t wf16[5] = {0x3C00, 0xC000, 0x3800, 0x0001, 0x7C00};
    uint16_t wbf16[3] = {0x3F80, 0xC000, 0x3F00};
    uint64_t sh22[2] = {2, 2}, sh3[1] = {3}, sh2[1] = {2}, sh4[1] = {4}, sh5[1] = {5};
    lancius_st_tensor ts[6] = {
        {"w64", LANCIUS_ST_F64, 2, sh22, w64},
        {"w32", LANCIUS_ST_F32, 1, sh3, w32},
        {"wi32", LANCIUS_ST_I32, 1, sh2, wi32},
        {"wu8", LANCIUS_ST_U8, 1, sh4, wu8},
        {"wf16", LANCIUS_ST_F16, 1, sh5, wf16},
        {"wbf16", LANCIUS_ST_BF16, 1, sh3, wbf16},
    };
    check(lancius_safetensors_save(path, ts, 6) == 0, "safetensors save");

    lancius_safetensors* st = lancius_safetensors_open(path);
    check(st != NULL, "safetensors open");
    if (st) {
        const char* name = NULL;
        lancius_st_dtype dt = LANCIUS_ST_BOOL;
        uint32_t rank = 0;
        const uint64_t* shape = NULL;
        check(lancius_safetensors_count(st) == 6, "safetensors count");
        check(lancius_safetensors_info(st, 0, &name, &dt, &rank, &shape) == 0 &&
              strcmp(name, "w64") == 0 && dt == LANCIUS_ST_F64 && rank == 2 &&
              shape[0] == 2 && shape[1] == 2, "safetensors info");
        check(lancius_safetensors_elements(st, 0) == 4, "safetensors elements");
        check(lancius_safetensors_info(st, 6, &name, &dt, &rank, &shape) != 0, "info index bound");

        double v[5];
        check(lancius_safetensors_read_f64(st, "w64", v, 4) == 0 && v[0] == 1.5 &&
              v[1] == -2.25 && v[2] == 3.0 && v[3] == 0.125, "read F64");
        check(lancius_safetensors_read_f64(st, "w32", v, 3) == 0 && v[0] == 0.5 &&
              v[1] == -1.0 && v[2] == 2.0, "read F32");
        check(lancius_safetensors_read_f64(st, "wi32", v, 2) == 0 && v[0] == 7.0 &&
              v[1] == -3.0, "read I32");
        check(lancius_safetensors_read_f64(st, "wu8", v, 4) == 0 && v[0] == 0.0 &&
              v[1] == 1.0 && v[2] == 254.0 && v[3] == 255.0, "read U8");
        check(lancius_safetensors_read_f64(st, "wf16", v, 5) == 0 && v[0] == 1.0 &&
              v[1] == -2.0 && v[2] == 0.5 && v[3] == ldexp(1.0, -24) && isinf(v[4]),
              "read F16 (incl. subnormal and inf)");
        check(lancius_safetensors_read_f64(st, "wbf16", v, 3) == 0 && v[0] == 1.0 &&
              v[1] == -2.0 && v[2] == 0.5, "read BF16");
        lancius_clear_error();
        check(lancius_safetensors_read_f64(st, "w64", v, 3) != 0, "short read buffer rejected");
        check(lancius_get_error() == LANCIUS_ERROR_LIMIT, "short buffer error is LIMIT");
        lancius_clear_error();
        check(lancius_safetensors_read_f64(st, "nope", v, 5) != 0, "unknown tensor rejected");
        check(lancius_get_error() == LANCIUS_ERROR_INVALID_MODEL,
              "unknown tensor error is INVALID_MODEL");

        lancius_graph* g = lancius_graph_create();
        lancius_node* n = lancius_input(g, 2, 2);
        check(lancius_safetensors_bind_node(st, "w64", n) == 0 && n->rt->buffer &&
              n->rt->buffer[0] == 1.5 && n->rt->buffer[3] == 0.125,
              "bind_node copies weights into the graph");
        lancius_node* badn = lancius_input(g, 2, 3);
        lancius_clear_error();
        check(lancius_safetensors_bind_node(st, "w64", badn) != 0, "bind_node shape mismatch");
        check(lancius_get_error() == LANCIUS_ERROR_SHAPE_MISMATCH,
              "bind shape error is SHAPE_MISMATCH");
        lancius_graph_destroy(g);
        lancius_safetensors_close(st);
    }

    /* Hostile headers must fail loud, never return partial data. */
    unsigned char blob[16] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
                              0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10};
    struct { const char* json; size_t data_len; } cases[] = {
        {"{", 16},
        {"{\"t\":{\"dtype\":\"F8\",\"shape\":[2],\"data_offsets\":[0,16]}}", 16},
        {"{\"t\":{\"dtype\":\"F64\",\"shape\":[2],\"data_offsets\":[0,16]}}", 8},
        {"{\"a\":{\"dtype\":\"F64\",\"shape\":[1],\"data_offsets\":[0,8]},\"b\":{\"dtype\":\"F64\",\"shape\":[1],\"data_offsets\":[4,12]}}", 16},
        {"{\"a\":{\"dtype\":\"F64\",\"shape\":[1],\"data_offsets\":[0,8]},\"a\":{\"dtype\":\"F64\",\"shape\":[1],\"data_offsets\":[8,16]}}", 16},
        {"{\"t\":{\"dtype\":\"F64\",\"shape\":[2],\"data_offsets\":[0,8]}}", 16},
        {"{}x", 16},
        {"{\"t\":{\"dtype\":\"F64\",\"shape\":[1],\"data_offsets\":[0,8],\"extra\":1}}", 16},
        {"{\"t\":{\"dtype\":\"F64\",\"shape\":[1],\"data_offsets\":[-1,7]}}", 16},
        {"[]", 16},
        {"{\"t\":{\"dtype\":\"F64\",\"shape\":[1]}}", 16},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        write_st_raw(bad, cases[i].json, blob, cases[i].data_len);
        lancius_clear_error();
        lancius_safetensors* bst = lancius_safetensors_open(bad);
        if (bst) lancius_safetensors_close(bst);
        check(bst == NULL, "hostile safetensors header rejected");
        check(lancius_get_error() == LANCIUS_ERROR_INVALID_MODEL,
              "hostile header error is INVALID_MODEL");
    }

    /* A valid minimal file with one tensor reads back exactly. */
    write_st_raw(bad, "{\"t\":{\"dtype\":\"F64\",\"shape\":[1],\"data_offsets\":[0,8]}}", blob, 16);
    lancius_safetensors* mst = lancius_safetensors_open(bad);
    check(mst != NULL, "minimal valid safetensors opens");
    if (mst) {
        double mv = 0.0;
        double want;
        memcpy(&want, blob, sizeof(want));
        check(lancius_safetensors_read_f64(mst, "t", &mv, 1) == 0 && mv == want,
              "minimal valid tensor reads back");
        lancius_safetensors_close(mst);
    }
    write_st_raw(bad, "{}", NULL, 0);
    lancius_safetensors* est = lancius_safetensors_open(bad);
    check(est != NULL && lancius_safetensors_count(est) == 0, "empty header opens with zero tensors");
    if (est) lancius_safetensors_close(est);

    /* Writer contracts. */
    lancius_clear_error();
    check(lancius_safetensors_save(bad, ts, 6) == 0, "writer accepts unique names");
    lancius_st_tensor dup[2] = {ts[0], ts[0]};
    lancius_clear_error();
    check(lancius_safetensors_save(bad, dup, 2) != 0, "writer rejects duplicate names");
    check(lancius_get_error() == LANCIUS_ERROR_INVALID_MODEL, "duplicate name error is INVALID_MODEL");
    lancius_st_tensor bad_shape = ts[0];
    uint64_t zero_dim[2] = {2, 0};
    bad_shape.shape = zero_dim;
    lancius_clear_error();
    check(lancius_safetensors_save(bad, &bad_shape, 1) != 0, "writer rejects zero dims");

    remove(path);
    remove(bad);
}

/* CLI bridges used by tools/audit/audit_safetensors.py for cross-language
 * verification: C reads a file written by NumPy, and C writes a file that
 * Python parses. */
static int dump_safetensors(const char* path) {
    lancius_safetensors* st = lancius_safetensors_open(path);
    if (!st) return 1;
    size_t count = lancius_safetensors_count(st);
    for (size_t i = 0; i < count; i++) {
        const char* name = NULL;
        lancius_st_dtype dt = LANCIUS_ST_BOOL;
        uint32_t rank = 0;
        const uint64_t* shape = NULL;
        if (lancius_safetensors_info(st, i, &name, &dt, &rank, &shape) != 0) {
            lancius_safetensors_close(st);
            return 1;
        }
        printf("TENSOR %s %s %u", name, lancius_st_dtype_name(dt), rank);
        for (uint32_t d = 0; d < rank; d++) printf(" %llu", (unsigned long long)shape[d]);
        size_t n = lancius_safetensors_elements(st, i);
        double* vals = n ? (double*)malloc(n * sizeof(double)) : NULL;
        if (n && !vals) { lancius_safetensors_close(st); return 1; }
        if (lancius_safetensors_read_f64(st, name, vals, n) != 0) {
            free(vals);
            lancius_safetensors_close(st);
            return 1;
        }
        for (size_t v = 0; v < n; v++) printf(" %.17g", vals[v]);
        printf("\n");
        free(vals);
    }
    lancius_safetensors_close(st);
    return 0;
}

static int write_safetensors_fixture(const char* path) {
    double a[4] = {1.5, -2.25, 3.0, 0.125};
    float b[3] = {0.5f, -1.0f, 2.0f};
    int32_t c[2] = {7, -3};
    uint8_t d[4] = {0, 1, 254, 255};
    uint64_t sa[2] = {2, 2}, sb[1] = {3}, sc[1] = {2}, sd[1] = {4};
    lancius_st_tensor ts[4] = {
        {"a", LANCIUS_ST_F64, 2, sa, a},
        {"b", LANCIUS_ST_F32, 1, sb, b},
        {"c", LANCIUS_ST_I32, 1, sc, c},
        {"d", LANCIUS_ST_U8, 1, sd, d},
    };
    return lancius_safetensors_save(path, ts, 4) == 0 ? 0 : 1;
}

/* -------------------- 12. judge losses -------------------- */
/* Max relative error of the analytic d(loss)/d(param) against central
 * differences, or -1 on setup/execution failure. */
static double loss_grad_max_rel(lancius_graph* g, lancius_node* loss, lancius_node* param,
                                lancius_schedule* fwd, lancius_arena* scratch) {
    lancius_training_graph* tg = lancius_ir_autodiff(g, loss);
    if (!tg) return -1.0;
    lancius_schedule* bwd = lancius_ir_schedule(tg->graph);
    if (!bwd) { lancius_training_graph_destroy(tg); return -1.0; }
    for (uint32_t w = 0; w < bwd->wave_count; w++)
        for (uint32_t k = 0; k < bwd->waves[w].node_count; k++) {
            lancius_node* n = bwd->waves[w].nodes[k];
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->rt->buffer = NULL;
        }
    lancius_clear_error();
    lancius_schedule_execute(bwd, scratch);
    if (lancius_get_error() != LANCIUS_ERROR_OK) {
        lancius_schedule_destroy(bwd);
        lancius_training_graph_destroy(tg);
        return -1.0;
    }
    double* gp = tg->grad_nodes[param->id] ? tg->grad_nodes[param->id]->rt->buffer : NULL;
    if (!gp) { lancius_schedule_destroy(bwd); lancius_training_graph_destroy(tg); return -1.0; }
    size_t n = 1;
    for (uint8_t i = 0; i < param->ndim; i++) n *= param->shape[i];
    double* ag = (double*)malloc(n * sizeof(double));
    if (!ag) { lancius_schedule_destroy(bwd); lancius_training_graph_destroy(tg); return -1.0; }
    memcpy(ag, gp, n * sizeof(double));
    lancius_arena_reset(scratch);

    const double eps = 1e-6;
    double max_rel = 0.0;
    for (size_t i = 0; i < n; i++) {
        double orig = param->rt->buffer[i];
        double lp = 0.0, lm = 0.0;
        param->rt->buffer[i] = orig + eps;
        if (run_loss(fwd, scratch, loss, &lp) != 0) { max_rel = 1e9; break; }
        param->rt->buffer[i] = orig - eps;
        if (run_loss(fwd, scratch, loss, &lm) != 0) { max_rel = 1e9; break; }
        param->rt->buffer[i] = orig;
        double fd = (lp - lm) / (2.0 * eps);
        double rel = fabs(ag[i] - fd) / (fabs(ag[i]) + fabs(fd) + 1e-10);
        if (rel > max_rel) max_rel = rel;
    }
    free(ag);
    lancius_schedule_destroy(bwd);
    lancius_training_graph_destroy(tg);
    return max_rel;
}

static void audit_judge_losses(void) {
    printf("[12/15] judge losses (BCE-with-logits + margin ranking)\n");
    double x_data[4] = {0.3, -0.7, 1.1, 0.2};
    double w_data[4] = {0.5, -0.3, 0.2, 0.8};
    double y_data[4] = {1.0, 0.0, 1.0, 0.0};
    double z_data[4] = {0.1, 0.4, -0.2, 0.3};

    lancius_graph* g = lancius_graph_create();
    check(g != NULL, "judge loss graph create");
    if (!g) return;
    lancius_node* X = lancius_input(g, 2, 2);
    lancius_node* W = lancius_input(g, 2, 2);
    lancius_node* Y = lancius_input(g, 2, 2);
    lancius_node* Z = lancius_input(g, 2, 2);
    lancius_node* logits = (X && W) ? lancius_matmul(g, X, W) : NULL;
    lancius_node* bce = logits ? lancius_bce_with_logits(g, logits, Y) : NULL;
    lancius_node* margin = logits ? lancius_margin_ranking(g, logits, Z, 0.5) : NULL;
    check(bce != NULL, "BCE-with-logits builds");
    check(margin != NULL, "margin ranking builds");
    if (!X || !W || !Y || !Z || !logits || !bce || !margin) { lancius_graph_destroy(g); return; }

    X->rt->buffer = (double*)malloc(sizeof(x_data));
    W->rt->buffer = (double*)malloc(sizeof(w_data));
    Y->rt->buffer = (double*)malloc(sizeof(y_data));
    Z->rt->buffer = (double*)malloc(sizeof(z_data));
    memcpy(X->rt->buffer, x_data, sizeof(x_data));
    memcpy(W->rt->buffer, w_data, sizeof(w_data));
    memcpy(Y->rt->buffer, y_data, sizeof(y_data));
    memcpy(Z->rt->buffer, z_data, sizeof(z_data));

    lancius_schedule* fwd = lancius_ir_schedule(g);
    lancius_arena* scratch = lancius_arena_create(16 * 1024 * 1024);
    check(fwd && scratch, "judge loss schedules allocate");
    if (!fwd || !scratch) {
        lancius_graph_destroy(g);
        return;
    }

    /* Closed forms, independent of the graph composition. */
    double lg[4];
    for (int r = 0; r < 2; r++)
        for (int c = 0; c < 2; c++)
            lg[r * 2 + c] = x_data[r * 2] * w_data[c] + x_data[r * 2 + 1] * w_data[2 + c];
    double want_bce = 0.0;
    for (int i = 0; i < 4; i++) {
        double v = lg[i];
        double sp = v > 0 ? v + log1p(exp(-v)) : log1p(exp(v));
        want_bce += sp - v * y_data[i];
    }
    want_bce /= 4.0;
    double want_margin = 0.0;
    for (int i = 0; i < 4; i++) {
        double t = 0.5 - (lg[i] - z_data[i]);
        want_margin += t > 0.0 ? t : 0.0;
    }
    want_margin /= 4.0;

    double got = 0.0;
    check(run_loss(fwd, scratch, bce, &got) == 0, "BCE forward runs");
    check_close(got, want_bce, 1e-12, "BCE forward matches the stable closed form");
    check(run_loss(fwd, scratch, margin, &got) == 0, "margin forward runs");
    check_close(got, want_margin, 1e-12, "margin forward matches the closed form");

    double r1 = loss_grad_max_rel(g, bce, W, fwd, scratch);
    check(r1 >= 0.0 && r1 < 2e-5, "BCE analytic grad matches central differences");
    if (r1 >= 2e-5) printf("        max relative error %.3e\n", r1);
    double r2 = loss_grad_max_rel(g, margin, W, fwd, scratch);
    check(r2 >= 0.0 && r2 < 2e-5, "margin analytic grad matches central differences");
    if (r2 >= 2e-5) printf("        max relative error %.3e\n", r2);

    /* Shape/argument contracts. */
    lancius_node* M = lancius_input(g, 2, 3);
    lancius_clear_error();
    check(lancius_bce_with_logits(g, logits, M) == NULL, "BCE rejects shape mismatch");
    check(lancius_get_error() == LANCIUS_ERROR_SHAPE_MISMATCH, "BCE mismatch error is SHAPE_MISMATCH");
    lancius_clear_error();
    check(lancius_margin_ranking(g, logits, Z, NAN) == NULL, "margin rejects a NaN margin");
    check(lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "margin NaN error is NUMERICAL");

    lancius_schedule_destroy(fwd);
    lancius_arena_destroy(scratch);
    free(X->rt->buffer);
    free(W->rt->buffer);
    free(Y->rt->buffer);
    free(Z->rt->buffer);
    lancius_graph_destroy(g);

    /* KL rows: closed form per row, then a gradient check. */
    {
        enum { KR = 2, KC = 4 };
        const double p_data[KR * KC] = {0.5, -0.2, 1.0, 0.3, -0.7, 0.4, 0.2, 0.9};
        const double q_data[KR * KC] = {0.1, 0.3, -0.4, 0.8, 0.6, -0.5, 0.2, 0.0};
        lancius_graph* gk = lancius_graph_create();
        lancius_node* P = lancius_input(gk, KR, KC);
        lancius_node* Q = lancius_input(gk, KR, KC);
        lancius_node* kl = (P && Q) ? lancius_kl_rows(gk, P, Q) : NULL;
        check(kl != NULL && kl->ndim == 2 && kl->shape[0] == KR && kl->shape[1] == 1,
              "KL rows builds [R,1]");
        if (kl) {
            P->rt->buffer = (double*)malloc(sizeof(p_data));
            Q->rt->buffer = (double*)malloc(sizeof(q_data));
            memcpy(P->rt->buffer, p_data, sizeof(p_data));
            memcpy(Q->rt->buffer, q_data, sizeof(q_data));
            lancius_schedule* sk = lancius_ir_schedule(gk);
            lancius_arena* ak = lancius_arena_create(16 * 1024 * 1024);
            check(sk && ak, "KL schedule allocates");
            if (sk && ak) {
                double ignored = 0.0;
                check(run_loss(sk, ak, kl, &ignored) == 0, "KL rows executes");
                int ok = 1;
                for (int r = 0; r < KR; r++) {
                    double mp = -INFINITY, mq = -INFINITY;
                    for (int c = 0; c < KC; c++) {
                        if (p_data[r * KC + c] > mp) mp = p_data[r * KC + c];
                        if (q_data[r * KC + c] > mq) mq = q_data[r * KC + c];
                    }
                    double sp = 0.0, sq = 0.0;
                    for (int c = 0; c < KC; c++) {
                        sp += exp(p_data[r * KC + c] - mp);
                        sq += exp(q_data[r * KC + c] - mq);
                    }
                    double want = 0.0;
                    for (int c = 0; c < KC; c++) {
                        double lp = (p_data[r * KC + c] - mp) - log(sp);
                        double lq = (q_data[r * KC + c] - mq) - log(sq);
                        want += exp(lp) * (lp - lq);
                    }
                    if (fabs(kl->rt->buffer[r] - want) > 1e-13 * (1.0 + fabs(want))) ok = 0;
                }
                check(ok, "KL rows matches sum p (log p - log q)");
            }
            if (sk) lancius_schedule_destroy(sk);
            if (ak) lancius_arena_destroy(ak);
            free(P->rt->buffer);
            free(Q->rt->buffer);
        }
        lancius_graph_destroy(gk);
    }

    /* KL gradient through a matmul parameter. */
    {
        enum { KR = 2, KC = 4, KD = 3 };
        double x_data[KR * KD], w_data[KD * KC], q2_data[KR * KC];
        fill_rand(x_data, KR * KD, 411);
        fill_rand(w_data, KD * KC, 412);
        fill_rand(q2_data, KR * KC, 413);
        lancius_graph* gg = lancius_graph_create();
        lancius_node* X = lancius_input(gg, KR, KD);
        lancius_node* W = lancius_input(gg, KD, KC);
        lancius_node* Q = lancius_input(gg, KR, KC);
        lancius_node* lg = (X && W) ? lancius_matmul(gg, X, W) : NULL;
        lancius_node* kl = (lg && Q) ? lancius_kl_rows(gg, lg, Q) : NULL;
        lancius_node* loss = kl ? lancius_sum(gg, kl) : NULL;
        check(loss != NULL, "KL grad graph builds");
        if (loss) {
            X->rt->buffer = x_data;
            W->rt->buffer = w_data;
            Q->rt->buffer = q2_data;
            lancius_schedule* f2 = lancius_ir_schedule(gg);
            lancius_arena* a2 = lancius_arena_create(16 * 1024 * 1024);
            check(f2 && a2, "KL grad schedules allocate");
            if (f2 && a2) {
                double rel = loss_grad_max_rel(gg, loss, W, f2, a2);
                check(rel >= 0.0 && rel < 2e-5, "KL analytic grad matches central differences");
                if (rel >= 2e-5) printf("        max relative error %.3e\n", rel);
            }
            if (f2) lancius_schedule_destroy(f2);
            if (a2) lancius_arena_destroy(a2);
        }
        lancius_graph_destroy(gg);
    }

    /* KL rows at extreme finite logits: with softmax-then-log a probability
     * underflows to 0 and 0 * log(0) is NaN.  The stable log-softmax keeps the
     * log-probabilities finite, so the row is finite and matches the closed
     * form computed from the shifted logits. */
    {
        enum { KR = 2, KC = 4 };
        const double p_data[KR * KC] = {0.0, 1000.0, -1000.0, 3.0,
                                        500.0, 500.0, 499.0, 1.0};
        const double q_data[KR * KC] = {0.0, -1000.0, 1000.0, 2.0,
                                        -500.0, 1.0, 0.0, -499.0};
        lancius_graph* gk = lancius_graph_create();
        lancius_node* P = lancius_input(gk, KR, KC);
        lancius_node* Q = lancius_input(gk, KR, KC);
        lancius_node* kl = (P && Q) ? lancius_kl_rows(gk, P, Q) : NULL;
        check(kl != NULL && kl->ndim == 2 && kl->shape[0] == KR && kl->shape[1] == 1,
              "extreme KL rows builds [R,1]");
        if (kl) {
            P->rt->buffer = (double*)malloc(sizeof(p_data));
            Q->rt->buffer = (double*)malloc(sizeof(q_data));
            memcpy(P->rt->buffer, p_data, sizeof(p_data));
            memcpy(Q->rt->buffer, q_data, sizeof(q_data));
            lancius_schedule* sk = lancius_ir_schedule(gk);
            lancius_arena* ak = lancius_arena_create(16 * 1024 * 1024);
            check(sk && ak, "extreme KL schedule allocates");
            if (sk && ak) {
                double ignored = 0.0;
                check(run_loss(sk, ak, kl, &ignored) == 0, "extreme KL rows executes");
                int ok = 1;
                for (int r = 0; r < KR; r++) {
                    double mp = -INFINITY, mq = -INFINITY;
                    for (int c = 0; c < KC; c++) {
                        if (p_data[r * KC + c] > mp) mp = p_data[r * KC + c];
                        if (q_data[r * KC + c] > mq) mq = q_data[r * KC + c];
                    }
                    double sp = 0.0, sq = 0.0;
                    for (int c = 0; c < KC; c++) {
                        sp += exp(p_data[r * KC + c] - mp);
                        sq += exp(q_data[r * KC + c] - mq);
                    }
                    double want = 0.0;
                    for (int c = 0; c < KC; c++) {
                        double lp = (p_data[r * KC + c] - mp) - log(sp);
                        double lq = (q_data[r * KC + c] - mq) - log(sq);
                        want += exp(lp) * (lp - lq);
                    }
                    double got = kl->rt->buffer[r];
                    if (!isfinite(got) || fabs(got - want) > 1e-9 * (1.0 + fabs(want))) ok = 0;
                }
                check(ok, "KL rows finite and exact at a 2000-logit gap");
            }
            if (sk) lancius_schedule_destroy(sk);
            if (ak) lancius_arena_destroy(ak);
            free(P->rt->buffer);
            free(Q->rt->buffer);
        }
        lancius_graph_destroy(gk);
    }

    /* RL objectives (GRPO / PPO-clipped / DPO) against manual formulas. */
    {
        enum { RR = 2, RC = 4, RD = 3 };
        double x_data[RR * RD], w_data[RD * RC], adv_data[RR] = {0.8, -0.4};
        double ref_data[RR * RC], old_nll[RR] = {1.2, 0.7};
        double ids_c[RR] = {1.0, 3.0}, ids_r[RR] = {2.0, 0.0};
        fill_rand(x_data, RR * RD, 421);
        fill_rand(w_data, RD * RC, 422);
        fill_rand(ref_data, RR * RC, 423);

        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, RR, RD);
        lancius_node* W = lancius_input(g, RD, RC);
        lancius_node* ADV = lancius_input(g, RR, 1);
        lancius_node* REF = lancius_input(g, RR, RC);
        lancius_node* OLD = lancius_input(g, RR, 1);
        lancius_node* IDC = lancius_input(g, RR, 1);
        lancius_node* IDR = lancius_input(g, RR, 1);
        lancius_node* logits = (X && W) ? lancius_matmul(g, X, W) : NULL;
        lancius_node* grpo = logits ? lancius_grpo_loss(g, logits, IDC, ADV, REF, 0.3, kIgnore) : NULL;
        lancius_node* ppo = logits ? lancius_ppo_loss(g, logits, IDC, OLD, ADV, 0.2, kIgnore) : NULL;
        lancius_node* dpo = logits ? lancius_dpo_loss(g, logits, logits, REF, REF, IDC, IDR, 0.1, kIgnore) : NULL;
        check(grpo && ppo && dpo, "RL objectives build");
        if (!grpo || !ppo || !dpo) { lancius_graph_destroy(g); return; }
        X->rt->buffer = x_data; W->rt->buffer = w_data; ADV->rt->buffer = adv_data;
        REF->rt->buffer = ref_data; OLD->rt->buffer = old_nll;
        IDC->rt->buffer = ids_c; IDR->rt->buffer = ids_r;

        lancius_schedule* fwd = lancius_ir_schedule(g);
        lancius_arena* scratch = lancius_arena_create(16 * 1024 * 1024);
        check(fwd && scratch, "RL objective schedules allocate");
        if (fwd && scratch) {
            /* Manual formulas on the same numbers. */
            double lg[RR * RC];
            for (int r = 0; r < RR; r++)
                for (int c = 0; c < RC; c++) {
                    double acc = 0.0;
                    for (int d = 0; d < RD; d++) acc += x_data[r * RD + d] * w_data[d * RC + c];
                    lg[r * RC + c] = acc;
                }
            double nll_c[RR], nll_r[RR], nll_ref_c[RR], nll_ref_r[RR], kl[RR];
            for (int r = 0; r < RR; r++) {
                double* rows[4] = {lg + r * RC, lg + r * RC, ref_data + r * RC, ref_data + r * RC};
                double* ids[4] = {&ids_c[r], &ids_r[r], &ids_c[r], &ids_r[r]};
                double* dst[4] = {&nll_c[r], &nll_r[r], &nll_ref_c[r], &nll_ref_r[r]};
                for (int t = 0; t < 4; t++) {
                    double m = rows[t][0];
                    for (int c = 1; c < RC; c++) if (rows[t][c] > m) m = rows[t][c];
                    double sum = 0.0;
                    for (int c = 0; c < RC; c++) sum += exp(rows[t][c] - m);
                    *dst[t] = -(((rows[t][(size_t)*ids[t]] - m)) - log(sum));
                }
                double mp = lg[r * RC], mq = ref_data[r * RC];
                for (int c = 1; c < RC; c++) { if (lg[r * RC + c] > mp) mp = lg[r * RC + c]; if (ref_data[r * RC + c] > mq) mq = ref_data[r * RC + c]; }
                double sp = 0.0, sq = 0.0;
                for (int c = 0; c < RC; c++) { sp += exp(lg[r * RC + c] - mp); sq += exp(ref_data[r * RC + c] - mq); }
                double kv = 0.0;
                for (int c = 0; c < RC; c++) {
                    double lp = (lg[r * RC + c] - mp) - log(sp);
                    double lq = (ref_data[r * RC + c] - mq) - log(sq);
                    kv += exp(lp) * (lp - lq);
                }
                kl[r] = kv;
            }
            double want_grpo = 0.0, want_ppo = 0.0, want_dpo = 0.0;
            for (int r = 0; r < RR; r++) {
                want_grpo += adv_data[r] * nll_c[r] + 0.3 * kl[r];
                double ratio = exp(old_nll[r] - nll_c[r]);
                double clipped = ratio < 0.8 ? 0.8 : (ratio > 1.2 ? 1.2 : ratio);
                double a = adv_data[r];
                double s1 = ratio * a, s2 = clipped * a;
                want_ppo += -(s1 < s2 ? s1 : s2);
                double diff = ((nll_r[r] - nll_c[r]) - (nll_ref_r[r] - nll_ref_c[r]));
                want_dpo += -log(1.0 / (1.0 + exp(-0.1 * diff)));
            }
            want_grpo /= (double)RR;
            want_ppo /= (double)RR;
            want_dpo /= (double)RR;

            double got = 0.0;
            check(run_loss(fwd, scratch, grpo, &got) == 0, "GRPO executes");
            check_close(got, want_grpo, 1e-12, "GRPO matches advantage CE + beta * KL");
            check(run_loss(fwd, scratch, ppo, &got) == 0, "PPO executes");
            check_close(got, want_ppo, 1e-12, "PPO matches the clipped surrogate");
            check(run_loss(fwd, scratch, dpo, &got) == 0, "DPO executes");
            check_close(got, want_dpo, 1e-12, "DPO matches the pairwise preference loss");

            double r1 = loss_grad_max_rel(g, grpo, W, fwd, scratch);
            check(r1 >= 0.0 && r1 < 2e-5, "GRPO analytic grad matches central differences");
            double r2 = loss_grad_max_rel(g, ppo, W, fwd, scratch);
            check(r2 >= 0.0 && r2 < 2e-5, "PPO analytic grad matches central differences");
            double r3 = loss_grad_max_rel(g, dpo, W, fwd, scratch);
            check(r3 >= 0.0 && r3 < 2e-5, "DPO analytic grad matches central differences");
            if (r1 >= 2e-5 || r2 >= 2e-5 || r3 >= 2e-5) printf("        grad rel err %.3e %.3e %.3e\n", r1, r2, r3);
        }
        if (fwd) lancius_schedule_destroy(fwd);
        if (scratch) lancius_arena_destroy(scratch);
        lancius_graph_destroy(g);
    }

    /* GAE against the closed form A_t = sum_l (gamma*lambda)^l delta_{t+l}. */
    {
        const double rewards[4] = {1.0, 0.5, -0.2, 2.0};
        const double values[4] = {0.3, -0.1, 0.4, 0.2};
        const double gamma = 0.9, lambda = 0.8;
        double adv[4], ret[4];
        check(lancius_gae(rewards, values, 4, gamma, lambda, adv, ret) == 0, "GAE runs");
        int ok = 1;
        for (int t = 0; t < 4; t++) {
            double want = 0.0, disc = 1.0;
            for (int l = 0; t + l < 4; l++) {
                double vn = (t + l + 1 < 4) ? values[t + l + 1] : 0.0;
                double delta = rewards[t + l] + gamma * vn - values[t + l];
                want += disc * delta;
                disc *= gamma * lambda;
            }
            if (fabs(adv[t] - want) > 1e-13 * (1.0 + fabs(want))) ok = 0;
            if (fabs(ret[t] - (want + values[t])) > 1e-13 * (1.0 + fabs(want))) ok = 0;
        }
        check(ok, "GAE matches the discounted-delta closed form");
        lancius_clear_error();
        check(lancius_gae(rewards, values, 4, 1.5, 0.8, adv, ret) != 0, "GAE rejects gamma > 1");
    }

    /* Clipped value loss: closed form + gradient. */
    {
        enum { VR = 3 };
        const double vdat[VR] = {0.2, -0.4, 1.0};
        const double odat[VR] = {0.1, -0.2, 0.9};
        const double rdat[VR] = {0.5, 0.3, 0.0};
        const double eps = 0.2;
        lancius_graph* gv = lancius_graph_create();
        lancius_node* V = lancius_input(gv, VR, 1);
        lancius_node* O = lancius_input(gv, VR, 1);
        lancius_node* RET = lancius_input(gv, VR, 1);
        lancius_node* vl = (V && O && RET) ? lancius_ppo_value_loss(gv, V, O, RET, eps) : NULL;
        check(vl != NULL, "clipped value loss builds");
        if (vl) {
            V->rt->buffer = (double*)malloc(sizeof(vdat));
            O->rt->buffer = (double*)malloc(sizeof(odat));
            RET->rt->buffer = (double*)malloc(sizeof(rdat));
            memcpy(V->rt->buffer, vdat, sizeof(vdat));
            memcpy(O->rt->buffer, odat, sizeof(odat));
            memcpy(RET->rt->buffer, rdat, sizeof(rdat));
            lancius_schedule* fv = lancius_ir_schedule(gv);
            lancius_arena* av = lancius_arena_create(16 * 1024 * 1024);
            check(fv && av, "value loss schedule allocates");
            if (fv && av) {
                double got = 0.0;
                check(run_loss(fv, av, vl, &got) == 0, "value loss executes");
                double want = 0.0;
                for (int i = 0; i < VR; i++) {
                    double e1 = vdat[i] - rdat[i];
                    double cl = vdat[i] < odat[i] - eps ? odat[i] - eps : (vdat[i] > odat[i] + eps ? odat[i] + eps : vdat[i]);
                    double e2 = cl - rdat[i];
                    want += (e1 * e1 > e2 * e2) ? e1 * e1 : e2 * e2;
                }
                want /= (double)VR;
                check_close(got, want, 1e-13, "value loss matches the clipped closed form");
                double rel = loss_grad_max_rel(gv, vl, V, fv, av);
                check(rel >= 0.0 && rel < 2e-5, "value loss analytic grad matches central differences");
            }
            if (fv) lancius_schedule_destroy(fv);
            if (av) lancius_arena_destroy(av);
            free(V->rt->buffer);
            free(O->rt->buffer);
            free(RET->rt->buffer);
        }
        lancius_graph_destroy(gv);
    }

    /* Pairwise reward loss (Bradley-Terry): closed form + gradient. */
    {
        enum { PR = 3 };
        const double cdat[PR] = {0.5, -0.2, 1.0};
        const double rdat[PR] = {0.1, 0.3, 0.4};
        lancius_graph* gp = lancius_graph_create();
        lancius_node* C = lancius_input(gp, PR, 1);
        lancius_node* RJ = lancius_input(gp, PR, 1);
        lancius_node* pl = (C && RJ) ? lancius_pairwise_reward_loss(gp, C, RJ) : NULL;
        check(pl != NULL, "pairwise reward loss builds");
        if (pl) {
            C->rt->buffer = (double*)malloc(sizeof(cdat));
            RJ->rt->buffer = (double*)malloc(sizeof(rdat));
            memcpy(C->rt->buffer, cdat, sizeof(cdat));
            memcpy(RJ->rt->buffer, rdat, sizeof(rdat));
            lancius_schedule* fp = lancius_ir_schedule(gp);
            lancius_arena* ap = lancius_arena_create(16 * 1024 * 1024);
            check(fp && ap, "pairwise reward schedule allocates");
            if (fp && ap) {
                double got = 0.0;
                check(run_loss(fp, ap, pl, &got) == 0, "pairwise reward loss executes");
                double want = 0.0;
                for (int i = 0; i < PR; i++)
                    want += -log(1.0 / (1.0 + exp(-(cdat[i] - rdat[i]))));
                want /= (double)PR;
                check_close(got, want, 1e-13, "pairwise reward loss matches -log sigmoid");
                double rel = loss_grad_max_rel(gp, pl, C, fp, ap);
                check(rel >= 0.0 && rel < 2e-5, "pairwise reward analytic grad matches central differences");
                if (rel >= 2e-5) printf("        max relative error %.3e\n", rel);
            }
            if (fp) lancius_schedule_destroy(fp);
            if (ap) lancius_arena_destroy(ap);
            free(C->rt->buffer);
            free(RJ->rt->buffer);
        }
        lancius_graph_destroy(gp);
    }
}

/* -------------------- 13. batched KV-cache decode -------------------- */
typedef struct {
    lancius_graph* g;
    lancius_decode_session* sess;
    lancius_node *tok, *pos, *embW, *posW, *headW;
} batch_fixture;

/* A decode graph [B,1] -> [B,V] whose attention is q=emb(tok), k=q, v=emb(pos)
 * so the cache state depends on the whole fed history. B=1 is the reference. */
static int build_batch_fixture(batch_fixture* r, size_t B, size_t V, size_t P,
                               size_t H, size_t D, double* emb, double* posw, double* head) {
    const size_t HD = H * D;
    memset(r, 0, sizeof(*r));
    r->g = lancius_graph_create();
    if (!r->g) return -1;
    r->tok = lancius_input(r->g, B, 1);
    r->pos = lancius_input(r->g, B, 1);
    r->embW = lancius_input(r->g, V, HD);
    r->posW = lancius_input(r->g, P, HD);
    r->headW = lancius_input(r->g, HD, V);
    lancius_node* e = (r->tok && r->embW) ? lancius_embedding(r->g, r->tok, r->embW) : NULL;
    lancius_node* pe = (r->pos && r->posW) ? lancius_embedding(r->g, r->pos, r->posW) : NULL;
    lancius_node* q = e ? lancius_reshape(r->g, e, 3, B, H, D, 1) : NULL;
    lancius_node* v = pe ? lancius_reshape(r->g, pe, 3, B, H, D, 1) : NULL;
    lancius_node* att = (q && v) ? lancius_attention(r->g, q, q, v) : NULL;
    lancius_node* att2 = att ? lancius_reshape(r->g, att, 2, B, HD, 1, 1) : NULL;
    lancius_node* out = (att2 && r->headW) ? lancius_matmul(r->g, att2, r->headW) : NULL;
    if (!out) return -1;
    lancius_node_bind_external(r->embW, emb);
    lancius_node_bind_external(r->posW, posw);
    lancius_node_bind_external(r->headW, head);
    r->sess = lancius_decode_session_create_batched(r->g, 0, B);
    return r->sess ? 0 : -1;
}

static void destroy_batch_fixture(batch_fixture* r) {
    if (r->sess) lancius_decode_session_destroy(r->sess);
    if (r->g) lancius_graph_destroy(r->g);
}

static void audit_batched_decode(void) {
    printf("[13/15] batched KV-cache decode\n");
    enum { H = 2, D = 4, B = 3, MAXS = 8 };
    const size_t HD = H * D;

    /* ---- cache API ---- */
    {
        lancius_kv_cache* c = lancius_kv_cache_create_batched(MAXS, H, D, LANCIUS_DTYPE_FP64, B);
        check(c != NULL, "batched cache creates");
        if (c) {
            double k[4][H * D], v[4][H * D];
            fill_rand(&k[0][0], 4 * H * D, 91);
            fill_rand(&v[0][0], 4 * H * D, 92);
            check(lancius_kv_cache_batch(c) == B, "cache reports batch");
            check(lancius_kv_cache_append_at(c, 0, k, v, 2) == 0, "append_at sequence 0");
            check(lancius_kv_cache_append_at(c, 2, k, v, 3) == 0, "append_at sequence 2");
            check(lancius_kv_cache_seq_len_at(c, 0) == 2 && lancius_kv_cache_seq_len_at(c, 1) == 0 &&
                  lancius_kv_cache_seq_len_at(c, 2) == 3, "per-sequence lengths are independent");
            check(lancius_kv_cache_seq_len(c) == 2, "scalar length is sequence 0");
            check(lancius_kv_cache_next_position_at(c, 2) == 3, "next position is per sequence");
            size_t lens[3];
            check(lancius_kv_cache_k_buffer_at(c, 2, &lens[2]) != NULL && lens[2] == 3,
                  "buffer_at reports the sequence length");
            check(lancius_kv_cache_k_buffer_at(c, 3, &lens[2]) == NULL, "buffer_at rejects index");

            double kb_all[B][H * D], vb_all[B][H * D];
            fill_rand(&kb_all[0][0], B * H * D, 93);
            fill_rand(&vb_all[0][0], B * H * D, 94);
            check(lancius_kv_cache_append_batched(c, kb_all, vb_all, 1) == 0,
                  "append_batched appends to every sequence");
            check(lancius_kv_cache_seq_len_at(c, 0) == 3 && lancius_kv_cache_seq_len_at(c, 1) == 1 &&
                  lancius_kv_cache_seq_len_at(c, 2) == 4, "append_batched advanced all lengths");

            /* Fill sequence 1 to capacity, then a batched append must fail
             * without changing any length. */
            double junk[H * D] = {0};
            while (lancius_kv_cache_seq_len_at(c, 1) < MAXS)
                check(lancius_kv_cache_append_at(c, 1, junk, junk, 1) == 0, "fill sequence 1");
            size_t before0 = lancius_kv_cache_seq_len_at(c, 0);
            lancius_clear_error();
            check(lancius_kv_cache_append_batched(c, kb_all, vb_all, 1) != 0,
                  "append_batched refuses to overflow one sequence");
            check(lancius_kv_cache_seq_len_at(c, 0) == before0 &&
                  lancius_kv_cache_seq_len_at(c, 2) == 4, "failed append changed nothing");

            lancius_clear_error();
            check(lancius_kv_cache_append(c, junk, junk, 1) != 0, "legacy append rejects a batched cache");
            check(lancius_get_error() == LANCIUS_ERROR_INVALID_SHAPE,
                  "legacy append error is INVALID_SHAPE");

            lancius_kv_cache_reset(c);
            check(lancius_kv_cache_seq_len_at(c, 0) == 0 && lancius_kv_cache_seq_len_at(c, 2) == 0,
                  "reset clears every sequence");
            lancius_kv_cache_destroy(c);
        }
    }

    /* ---- batched session parity against per-sequence sessions ---- */
    {
        enum { V = 8, P = 16, T = 5 };
        double emb[8 * 8], posw[16 * 8], head[8 * 8];
        fill_rand(emb, V * HD, 101);
        fill_rand(posw, P * HD, 102);
        for (size_t i = 0; i < HD; i++)
            for (size_t j = 0; j < V; j++) head[i * V + j] = (i == j) ? 1.0 : 0.0;

        batch_fixture batched;
        int okb = (build_batch_fixture(&batched, B, V, P, H, D, emb, posw, head) == 0);
        check(okb, "batched decode session builds");
        check(okb && lancius_decode_session_batch(batched.sess) == B, "session reports batch");
        check(okb && lancius_decode_session_layer_count(batched.sess) == 1, "batched session binds one layer");

        batch_fixture refs[B];
        int okr = 1;
        for (size_t b = 0; b < B; b++)
            if (build_batch_fixture(&refs[b], 1, V, P, H, D, emb, posw, head) != 0) okr = 0;
        check(okr, "per-sequence reference sessions build");

        if (okb && okr) {
            int parity = 1;
            double worst = 0.0;
            for (size_t step = 0; step < T && parity; step++) {
                uint32_t bt[B];
                size_t bp[B];
                for (size_t b = 0; b < B; b++) {
                    bt[b] = (uint32_t)((step + 2 * b) % V);
                    bp[b] = step + b;
                }
                double lg[B * V];
                if (lancius_decode_session_step_batched(batched.sess, bt, bp, lg) != 0) { parity = 0; break; }
                for (size_t b = 0; b < B; b++) {
                    double want[V];
                    if (lancius_decode_session_step(refs[b].sess, bt[b], bp[b], want) != 0) { parity = 0; break; }
                    for (size_t i = 0; i < V; i++) {
                        double d = fabs(lg[b * V + i] - want[i]);
                        if (d > worst) worst = d;
                    }
                }
            }
            check(parity && worst == 0.0, "batched decode is bit-identical to per-sequence decode");
            if (worst != 0.0) printf("        max abs diff %.3e\n", worst);

            /* Error contracts. */
            uint32_t bad_t[B] = {0, (uint32_t)V, 0};
            size_t bp[B] = {0, 0, 0};
            double lg[B * V];
            lancius_clear_error();
            check(lancius_decode_session_step_batched(batched.sess, bad_t, bp, lg) != 0,
                  "out-of-vocabulary batch token rejected");
            check(lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "batch token error is NUMERICAL");
            uint32_t bt[B] = {0, 0, 0};
            size_t bad_p[B] = {0, 0, (size_t)P};
            lancius_clear_error();
            check(lancius_decode_session_step_batched(batched.sess, bt, bad_p, lg) != 0,
                  "out-of-range batch position rejected");
            check(lancius_get_error() == LANCIUS_ERROR_LIMIT, "batch position error is LIMIT");
            lancius_clear_error();
            {
                double one[V];
                check(lancius_decode_session_step(batched.sess, 0, 0, one) != 0,
                      "scalar step rejects a batched session");
            }
            check(lancius_get_error() == LANCIUS_ERROR_INVALID_SHAPE,
                  "scalar step on batch error is INVALID_SHAPE");
            lancius_clear_error();
            check(lancius_decode_session_create_batched(batched.g, 0, B + 1) == NULL,
                  "session rejects a batch that the graph does not have");
            check(lancius_get_error() == LANCIUS_ERROR_INVALID_MODEL,
                  "batch mismatch error is INVALID_MODEL");

            /* Batched greedy generation matches per-sequence generation. */
            lancius_clear_error();
            lancius_decode_session_reset(batched.sess);
            for (size_t b = 0; b < B; b++) lancius_decode_session_reset(refs[b].sess);
            enum { STRIDE = 8, MAXNEW = 3 };
            uint32_t prompt[2] = {1, 2};
            uint32_t rows[B][STRIDE];
            size_t lens[B];
            int active[B] = {1, 1, 1};
            lancius_sampler_t sb;
            lancius_sampler_seed(&sb, 77);
            lancius_sample_config_t gr = {0.0, 0, 1.0, 1.0, 0.0, 0.0, 0.0};
            lancius_decode_batch_adapter ad = {batched.sess, 0};
            check(lancius_generate_batched(&sb, lancius_decode_batched_logits_fn, &ad,
                                           V, B, prompt, 2, STRIDE, MAXNEW, &gr, 0, 0,
                                           active, &rows[0][0], lens) == 0,
                  "batched generation runs");
            int match = 1;
            for (size_t b = 0; b < B; b++) {
                lancius_sampler_t ss;
                lancius_sampler_seed(&ss, 77);
                uint32_t single[STRIDE];
                size_t sl = 0;
                if (lancius_generate(&ss, lancius_decode_logits_fn, refs[b].sess, V,
                                     prompt, 2, MAXNEW, &gr, 0, 0, single, STRIDE, &sl) != 0) {
                    match = 0;
                    continue;
                }
                if (sl != lens[b]) match = 0;
                for (size_t i = 0; i < sl && i < lens[b]; i++)
                    if (single[i] != rows[b][i]) match = 0;
            }
            check(match, "batched generation matches per-sequence generation");

            /* EOS deactivates only its own row; all rows still match the
             * per-sequence run with the same EOS. */
            uint32_t eos = rows[0][2];
            lancius_decode_session_reset(batched.sess);
            for (size_t b = 0; b < B; b++) lancius_decode_session_reset(refs[b].sess);
            int active2[B] = {1, 1, 1};
            uint32_t rows2[B][STRIDE];
            size_t lens2[B];
            lancius_sampler_seed(&sb, 77);
            lancius_decode_batch_adapter ad2 = {batched.sess, 0};
            check(lancius_generate_batched(&sb, lancius_decode_batched_logits_fn, &ad2,
                                           V, B, prompt, 2, STRIDE, MAXNEW, &gr, eos, 1,
                                           active2, &rows2[0][0], lens2) == 0,
                  "batched generation with EOS runs");
            check(active2[0] == 0 && lens2[0] == 3, "EOS row stops after emitting EOS");
            int match2 = 1;
            for (size_t b = 0; b < B; b++) {
                lancius_sampler_t ss;
                lancius_sampler_seed(&ss, 77);
                uint32_t single[STRIDE];
                size_t sl = 0;
                if (lancius_generate(&ss, lancius_decode_logits_fn, refs[b].sess, V,
                                     prompt, 2, MAXNEW, &gr, eos, 1, single, STRIDE, &sl) != 0) {
                    match2 = 0;
                    continue;
                }
                if (sl != lens2[b]) match2 = 0;
                for (size_t i = 0; i < sl && i < lens2[b]; i++)
                    if (single[i] != rows2[b][i]) match2 = 0;
            }
            check(match2, "EOS batched rows match per-sequence generation");
        }

        for (size_t b = 0; b < B; b++) destroy_batch_fixture(&refs[b]);
        destroy_batch_fixture(&batched);
    }

    /* Beam search against exhaustive enumeration of the same model. The
     * fixture keeps a real attention cache, so branching exercises the cache
     * copies. Width 4 over two steps is exact: the global best pair is always
     * in the top-4 of its second step. */
    {
        enum { BV = 4, BD = 4, BP = 8, BW = 4 };
        double emb[BV * BD], posw[BP * BD], head[BD * BV];
        fill_rand(emb, BV * BD, 501);
        fill_rand(posw, BP * BD, 502);
        fill_rand(head, BD * BV, 503);

        batch_fixture bf;
        int ok = (build_batch_fixture(&bf, 2 * BW, BV, BP, 1, BD, emb, posw, head) == 0);
        check(ok, "beam fixture builds (batch 2*width)");

        if (ok) {
            uint32_t prompt = 2;
            enum { STEPS = 2 };
            double best_ref = -INFINITY;
            uint32_t ref_seq[STEPS] = {0, 0};

            /* Enumerate every continuation with the session itself. */
            for (uint32_t t1 = 0; t1 < BV; t1++)
                for (uint32_t t2 = 0; t2 < BV; t2++) {
                    uint32_t cand[STEPS] = {t1, t2};
                    double sc = 0.0;
                    int good = 1;
                    if (lancius_decode_session_reset(bf.sess) != 0) good = 0;
                    for (int t = 0; good && t <= STEPS; t++) {
                        uint32_t tok[2 * BW];
                        size_t pos[2 * BW];
                        for (size_t b = 0; b < 2 * BW; b++) { tok[b] = 0; pos[b] = 0; }
                        tok[0] = (t == 0) ? prompt : cand[t - 1];
                        pos[0] = (size_t)t;
                        double lg[2 * BW * BV];
                        if (lancius_decode_session_step_batched(bf.sess, tok, pos, lg) != 0) { good = 0; break; }
                        if (t == STEPS) break;
                        double m = lg[0];
                        for (int v = 1; v < BV; v++) if (lg[v] > m) m = lg[v];
                        double sum = 0.0;
                        for (int v = 0; v < BV; v++) sum += exp(lg[v] - m);
                        sc += (lg[cand[t]] - m) - log(sum);
                    }
                    if (good && sc > best_ref) {
                        best_ref = sc;
                        ref_seq[0] = t1;
                        ref_seq[1] = t2;
                    }
                }

            lancius_beam_config_t bc = {BW, STEPS, 0.0, 0, 0};
            uint32_t out[8];
            size_t out_len = 0;
            double best_lp = 0.0;
            check(lancius_generate_beam(bf.sess, &prompt, 1, &bc, out, 8, &out_len, &best_lp) == 0,
                  "beam search runs");
            check(out_len == 1 + STEPS && out[0] == prompt, "beam output is prompt + new tokens");
            check(fabs(best_lp - best_ref) < 1e-12, "beam finds the enumerated best log-prob");
            if (out_len == 3) {
                check(out[1] == ref_seq[0] && out[2] == ref_seq[1],
                      "beam returns the best sequence (no score ties expected)");
            }

            /* Verifier-guided beam: the raw winner is among the scored
             * candidates, so the ranked pick can only improve on it. */
            score_ctx_t vc = {0};
            uint32_t rout[8];
            size_t rlen = 0;
            double rlp = 0.0, rval = 0.0;
            check(lancius_generate_beam_ranked(bf.sess, &prompt, 1, &bc, sum_score, &vc,
                                               rout, 8, &rlen, &rlp, &rval) == 0,
                  "ranked beam runs");
            double raw_val = 0.0, rank_val = 0.0;
            for (size_t i = 0; i < out_len; i++) raw_val += out[i];
            for (size_t i = 0; i < rlen; i++) rank_val += rout[i];
            check(rank_val >= raw_val, "ranked beam is at least as good as raw beam by value");
            check(fabs(rval - rank_val) < 1e-12, "ranked beam reports the winning value");

            lancius_beam_config_t bad = {BW + 1, STEPS, 0.0, 0, 0};
            lancius_clear_error();
            check(lancius_generate_beam(bf.sess, &prompt, 1, &bad, out, 8, &out_len, &best_lp) != 0,
                  "beam rejects a mismatched session batch");
            check(lancius_get_error() == LANCIUS_ERROR_INVALID_SHAPE,
                  "beam batch error is INVALID_SHAPE");
        }
        destroy_batch_fixture(&bf);
    }

    /* MCTS with a value model: brute force the best 2-token continuation and
     * require the search to find it. c_puct = 0 makes the visit counts exact. */
    {
        enum { MV = 4, MD = 4, MP = 8 };
        double emb[MV * MD], posw[MP * MD], head[MD * MV];
        fill_rand(emb, MV * MD, 601);
        fill_rand(posw, MP * MD, 602);
        fill_rand(head, MD * MV, 603);
        batch_fixture mf;
        int ok = (build_batch_fixture(&mf, 1, MV, MP, 1, MD, emb, posw, head) == 0);
        check(ok, "MCTS fixture builds (batch 1)");
        if (ok) {
            mcts_target_t target = {{1, 3, 2}, 3};
            uint32_t prompt = 1;
            double best_ref = -1.0;
            for (uint32_t t1 = 0; t1 < MV; t1++)
                for (uint32_t t2 = 0; t2 < MV; t2++) {
                    uint32_t sq[3] = {prompt, t1, t2};
                    double v = 0.0;
                    (void)target_value(&target, sq, 3, &v);
                    if (v > best_ref) best_ref = v;
                }
            lancius_mcts_config_t mc = {300, MV, 32, 2, 0.0, 0, 0};
            uint32_t out[8];
            size_t out_len = 0;
            double bv = 0.0;
            check(lancius_generate_mcts(mf.sess, &prompt, 1, &mc, target_value, &target,
                                       out, 8, &out_len, &bv) == 0,
                  "MCTS runs");
            check(out_len == 3 && out[0] == prompt, "MCTS returns prompt + 2 tokens");
            double got_v = 0.0;
            (void)target_value(&target, out, out_len, &got_v);
            check(got_v == best_ref, "MCTS finds the brute-force best sequence");
            check(fabs(bv - got_v) < 1e-12, "MCTS reports the value of the returned sequence");

            /* Exploration on: must still run and stay consistent. */
            lancius_mcts_config_t mc2 = {100, 2, 16, 2, 1.5, 0, 0};
            check(lancius_generate_mcts(mf.sess, &prompt, 1, &mc2, target_value, &target,
                                       out, 8, &out_len, &bv) == 0 && isfinite(bv),
                  "MCTS runs with exploration and fewer children");

            lancius_mcts_config_t bad = {0, MV, 32, 2, 0.0, 0, 0};
            lancius_clear_error();
            check(lancius_generate_mcts(mf.sess, &prompt, 1, &bad, target_value, &target,
                                       out, 8, &out_len, &bv) != 0,
                  "MCTS rejects zero simulations");
            check(lancius_get_error() == LANCIUS_ERROR_INVALID_SHAPE,
                  "MCTS zero-simulation error is INVALID_SHAPE");

            lancius_mcts_config_t deep = {10, MV, 32, 100, 0.0, 0, 0};
            lancius_clear_error();
            check(lancius_generate_mcts(mf.sess, &prompt, 1, &deep, target_value, &target,
                                       out, 8, &out_len, &bv) != 0,
                  "MCTS rejects a depth beyond the position bound");
        }
        destroy_batch_fixture(&mf);
    }
}

/* -------------------- 14. paged KV cache -------------------- */
static void clear_activations(lancius_graph* g) {
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) continue;
        n->rt->buffer = NULL;
        n->rt->buffer_f32 = NULL;
    }
}

static void audit_paged_cache(void) {
    printf("[14/15] paged KV cache\n");
    enum { H = 2, D = 4, MAXS = 8, NTOK = 5 };

    lancius_kv_cache* cont = lancius_kv_cache_create(MAXS, H, D, LANCIUS_DTYPE_FP64);
    lancius_kv_cache* paged = lancius_kv_cache_create_paged(MAXS, H, D, LANCIUS_DTYPE_FP64, 1, 3);
    check(cont && paged, "contiguous and paged caches create");
    check(lancius_kv_cache_is_paged(paged) == 1 && lancius_kv_cache_is_paged(cont) == 0,
          "caches report their mode");
    check(lancius_kv_cache_block_size(paged) == 3 &&
          lancius_kv_cache_blocks_per_seq(paged) == 3, "paged geometry (8/3 -> 3 blocks)");
    if (!cont || !paged) { if (cont) lancius_kv_cache_destroy(cont); if (paged) lancius_kv_cache_destroy(paged); return; }

    lancius_graph* g = lancius_graph_create();
    lancius_node* q = lancius_input_3d(g, 1, H, D);
    lancius_node* k = lancius_input_3d(g, 1, H, D);
    lancius_node* v = lancius_input_3d(g, 1, H, D);
    lancius_node* a = (q && k && v) ? lancius_attention(g, q, k, v) : NULL;
    lancius_schedule* s = lancius_ir_schedule(g);
    lancius_arena* ar = lancius_arena_create(16 * 1024 * 1024);
    check(a && s && ar, "paged parity graph builds");

    double qd[NTOK][H * D], kd[NTOK][H * D], vd[NTOK][H * D];
    fill_rand(&qd[0][0], NTOK * H * D, 201);
    fill_rand(&kd[0][0], NTOK * H * D, 202);
    fill_rand(&vd[0][0], NTOK * H * D, 203);

    if (a && s && ar) {
        int parity = 1;
        double worst = 0.0;
        for (int t = 0; t < NTOK; t++) {
            /* run the same decode step against each cache */
            double out_c[H * D], out_p[H * D];
            for (int mode = 0; mode < 2; mode++) {
                lancius_kv_cache* c = mode ? paged : cont;
                lancius_arena_reset(ar);
                clear_activations(g);
                lancius_node_bind_transformer_state(a, c);
                q->rt->buffer = qd[t];
                k->rt->buffer = kd[t];
                v->rt->buffer = vd[t];
                lancius_clear_error();
                lancius_schedule_execute(s, ar);
                if (lancius_get_error() != LANCIUS_ERROR_OK) { parity = 0; break; }
                memcpy(mode ? out_p : out_c, a->rt->buffer, sizeof(out_c));
            }
            for (int i = 0; i < H * D; i++) {
                double d = fabs(out_c[i] - out_p[i]);
                if (d > worst) worst = d;
            }
        }
        check(parity, "paged and contiguous decode both execute");
        check(parity && worst == 0.0, "paged decode is bit-identical to contiguous");
        if (worst != 0.0) printf("        max abs diff %.3e\n", worst);
        check(lancius_kv_cache_seq_len(paged) == NTOK && lancius_kv_cache_seq_len(cont) == NTOK,
              "both caches hold the same length");
        check(lancius_kv_cache_blocks_used(paged) == 2, "5 tokens in 3-token blocks use 2 blocks");
        check(lancius_kv_cache_blocks_capacity(paged) >= 2, "pool grew to fit");
    }

    /* Reset one slot returns its blocks and clears its length only. */
    {
        lancius_kv_cache* bc = lancius_kv_cache_create_paged(MAXS, H, D, LANCIUS_DTYPE_FP64, 3, 2);
        check(bc != NULL, "batched paged cache creates");
        if (bc) {
            double data[2][2][H * D];
            fill_rand(&data[0][0][0], 2 * 2 * H * D, 210);
            check(lancius_kv_cache_append_at(bc, 0, data[0], data[1], 2) == 0, "append_at slot 0");
            check(lancius_kv_cache_append_at(bc, 2, data[0], data[1], 2) == 0, "append_at slot 2");
            size_t used_before = lancius_kv_cache_blocks_used(bc);
            check(used_before == 2, "two slots hold one block each");
            check(lancius_kv_cache_reset_at(bc, 0) == 0, "reset_at slot 0");
            check(lancius_kv_cache_seq_len_at(bc, 0) == 0 &&
                  lancius_kv_cache_seq_len_at(bc, 2) == 2, "reset_at cleared only its slot");
            check(lancius_kv_cache_blocks_used(bc) == used_before - 1, "reset_at returned its block");
            check(lancius_kv_cache_append_at(bc, 0, data[0], data[1], 2) == 0,
                  "the freed slot is reusable");
            lancius_kv_cache_destroy(bc);
        }
    }

    /* Overflow and geometry contracts. */
    if (cont && paged) {
        double junk[H * D] = {0};
        while (lancius_kv_cache_seq_len(paged) < MAXS) (void)lancius_kv_cache_append(paged, junk, junk, 1);
        lancius_clear_error();
        check(lancius_kv_cache_append(paged, junk, junk, 1) != 0, "paged overflow refused");
    }
    lancius_clear_error();
    check(lancius_kv_cache_create_paged(MAXS, H, D, LANCIUS_DTYPE_FP64, 1, 0) == NULL,
          "zero block size rejected");

    if (ar) lancius_arena_destroy(ar);
    if (s) lancius_schedule_destroy(s);
    lancius_graph_destroy(g);
    lancius_kv_cache_destroy(cont);
    lancius_kv_cache_destroy(paged);
}

/* -------------------- 15. per-row NLL + advantage CE -------------------- */
static void audit_ce_rows(void) {
    printf("[15/15] per-row NLL + advantage CE\n");
    enum { R = 3, C = 4 };
    const double logits_data[R * C] = {
         0.2, -0.4,  1.1,  0.3,
         1.7,  0.1, -0.2,  0.4,
        -0.3,  0.8,  0.0,  1.2
    };
    const double ids_data[R] = {2.0, kIgnore, 1.0};
    const double adv_data[R] = {1.5, 0.0, -0.5};

    /* Closed-form per-row NLL. */
    double want_rows[R];
    for (int r = 0; r < R; r++) {
        if (ids_data[r] == kIgnore) { want_rows[r] = 0.0; continue; }
        const double* row = logits_data + r * C;
        double m = row[0];
        for (int c = 1; c < C; c++) if (row[c] > m) m = row[c];
        double sum = 0.0;
        for (int c = 0; c < C; c++) sum += exp(row[c] - m);
        want_rows[r] = -((row[(size_t)ids_data[r]] - m) - log(sum));
    }
    double want_loss = 0.0;
    for (int r = 0; r < R; r++) want_loss += adv_data[r] * want_rows[r];
    want_loss /= (double)R;

    lancius_graph* g = lancius_graph_create();
    check(g != NULL, "rows graph create");
    if (!g) return;
    lancius_node* logits = lancius_input(g, R, C);
    lancius_node* ids = lancius_input(g, R, 1);
    lancius_node* adv = lancius_input(g, R, 1);
    lancius_node* rows = (logits && ids) ? lancius_cross_entropy_tokens_rows(g, logits, ids, kIgnore) : NULL;
    lancius_node* loss = (logits && ids && adv) ? lancius_advantage_ce(g, logits, ids, adv, kIgnore) : NULL;
    check(rows && loss, "rows + advantage CE build");
    if (!rows || !loss) { lancius_graph_destroy(g); return; }
    check(rows->ndim == 2 && rows->shape[0] == R && rows->shape[1] == 1, "rows output is [R,1]");

    logits->rt->buffer = (double*)malloc(sizeof(logits_data));
    ids->rt->buffer = (double*)malloc(sizeof(ids_data));
    adv->rt->buffer = (double*)malloc(sizeof(adv_data));
    memcpy(logits->rt->buffer, logits_data, sizeof(logits_data));
    memcpy(ids->rt->buffer, ids_data, sizeof(ids_data));
    memcpy(adv->rt->buffer, adv_data, sizeof(adv_data));

    lancius_schedule* sched = lancius_ir_schedule(g);
    lancius_arena* scratch = lancius_arena_create(16 * 1024 * 1024);
    check(sched && scratch, "rows schedule + arena");
    if (sched && scratch) {
        double ignored = 0.0;
        check(run_loss(sched, scratch, loss, &ignored) == 0, "rows graph executes");
        int rows_ok = 1;
        for (int r = 0; r < R; r++)
            if (fabs(rows->rt->buffer[r] - want_rows[r]) > 1e-13 * (1.0 + fabs(want_rows[r]))) rows_ok = 0;
        check(rows_ok, "per-row NLL matches the closed form (ignored row is 0)");
        check_close(loss->rt->buffer[0], want_loss, 1e-13, "advantage CE matches mean(A * nll)");

        /* Corrupt ids must fail loud, not skip. */
        ids->rt->buffer[0] = (double)C;
        lancius_clear_error();
        double dummy = 0.0;
        check(run_loss(sched, scratch, loss, &dummy) != 0, "OOV id is an error");
        check(lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "rows OOV error is NUMERICAL");
        ids->rt->buffer[0] = 2.0;
    }
    if (scratch) lancius_arena_destroy(scratch);
    if (sched) lancius_schedule_destroy(sched);
    free(logits->rt->buffer);
    free(ids->rt->buffer);
    free(adv->rt->buffer);
    lancius_graph_destroy(g);

    /* v2 round-trip keeps the rows op and its [R,1] shape. */
    {
        const char* path = "/tmp/audit_ce_rows_roundtrip.lancius";
        lancius_graph* rg = lancius_graph_create();
        lancius_node* rl = lancius_input(rg, R, C);
        lancius_node* ri = lancius_input(rg, R, 1);
        lancius_node* rr = (rl && ri) ? lancius_cross_entropy_tokens_rows(rg, rl, ri, kIgnore) : NULL;
        check(rr != NULL && lancius_graph_save_v2(rg, path) == 0, "rows graph saves");
        lancius_graph* lg = lancius_graph_load_v2(path);
        check(lg != NULL, "rows graph loads");
        if (lg) {
            lancius_node* found = NULL;
            for (uint32_t i = 0; i < lg->node_count; i++)
                if (lg->nodes[i]->op == LANCIUS_OP_CE_TOKENS_ROWS) { found = lg->nodes[i]; break; }
            check(found && found->input_count == 2 && found->shape[0] == R && found->shape[1] == 1,
                  "loaded rows op keeps its operands and shape");
            lancius_graph_destroy(lg);
        }
        remove(path);
        lancius_graph_destroy(rg);
    }

    /* Gradient: d(advantage CE)/dW against central differences. */
    {
        double x_data[R * C], w_data[C * C];
        fill_rand(x_data, R * C, 401);
        fill_rand(w_data, C * C, 402);
        lancius_graph* gg = lancius_graph_create();
        lancius_node* X = lancius_input(gg, R, C);
        lancius_node* W = lancius_input(gg, C, C);
        lancius_node* IDS = lancius_input(gg, R, 1);
        lancius_node* ADV = lancius_input(gg, R, 1);
        lancius_node* lg = (X && W) ? lancius_matmul(gg, X, W) : NULL;
        lancius_node* l2 = (lg && IDS && ADV) ? lancius_advantage_ce(gg, lg, IDS, ADV, kIgnore) : NULL;
        check(l2 != NULL, "advantage CE grad graph builds");
        if (l2) {
            X->rt->buffer = x_data;
            W->rt->buffer = w_data;
            IDS->rt->buffer = (double*)malloc(sizeof(ids_data));
            ADV->rt->buffer = (double*)malloc(sizeof(adv_data));
            memcpy(IDS->rt->buffer, ids_data, sizeof(ids_data));
            memcpy(ADV->rt->buffer, adv_data, sizeof(adv_data));
            lancius_schedule* f2 = lancius_ir_schedule(gg);
            lancius_arena* a2 = lancius_arena_create(16 * 1024 * 1024);
            check(f2 && a2, "advantage CE grad schedules allocate");
            if (f2 && a2) {
                double rel = loss_grad_max_rel(gg, l2, W, f2, a2);
                check(rel >= 0.0 && rel < 2e-5, "advantage CE analytic grad matches central differences");
                if (rel >= 2e-5) printf("        max relative error %.3e\n", rel);
            }
            if (f2) lancius_schedule_destroy(f2);
            if (a2) lancius_arena_destroy(a2);
            free(IDS->rt->buffer);
            free(ADV->rt->buffer);
        }
        lancius_graph_destroy(gg);
    }
}

int main(int argc, char** argv) {
    if (argc == 3 && strcmp(argv[1], "--write-decode-fixture") == 0)
        return write_decode_fixture(argv[2], 4, 1);
    if (argc == 3 && strcmp(argv[1], "--write-byte-fixture") == 0)
        return write_decode_fixture(argv[2], 256, 1);
    if (argc == 4 && strcmp(argv[1], "--write-batch-fixture") == 0) {
        char* ep = NULL;
        unsigned long b = strtoul(argv[3], &ep, 10);
        if (!ep || *ep || b == 0 || b > 64) { fprintf(stderr, "batch must be 1..64\n"); return 2; }
        return write_decode_fixture(argv[2], 4, (size_t)b);
    }
    if (argc == 3 && strcmp(argv[1], "--read-safetensors") == 0)
        return dump_safetensors(argv[2]);
    if (argc == 3 && strcmp(argv[1], "--write-safetensors-fixture") == 0)
        return write_safetensors_fixture(argv[2]);
    if (argc != 1) {
        fprintf(stderr, "usage: audit_creation_ops [--write-decode-fixture PATH | --write-byte-fixture PATH | --write-batch-fixture PATH B | --read-safetensors PATH | --write-safetensors-fixture PATH]\n");
        return 2;
    }
    printf("================================================================\n");
    printf("  Lancius creation/generation audit\n");
    printf("================================================================\n");

    audit_registry();
    audit_ce_tokens();
    audit_ce_tokens_grad();
    audit_where();
    audit_sampling();
    audit_generate();
    audit_kv_cache();
    audit_serialize_new_ops();
    audit_decode_session();
    audit_tokenizer();
    audit_safetensors();
    audit_judge_losses();
    audit_batched_decode();
    audit_paged_cache();
    audit_ce_rows();

    printf("================================================================\n");
    printf("  CREATION AUDIT COMPLETE: %d checks, %d failures\n", g_checks, g_fails);
    printf("================================================================\n");
    return g_fails == 0 ? 0 : 1;
}
