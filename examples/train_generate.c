/*
 * train_generate: the end-to-end "train then generate" proof.
 *
 * Why this binary exists
 * ----------------------
 * The training framework could train transformer LMs before this line, but
 * only with one-hot targets and no way to sample from the result. This
 * binary closes the loop:
 *
 *   1. Train the induction/copy task with sparse token cross-entropy
 *      (CE_TOKENS). Targets are integer ids [B*S], not [B*S,V] one-hot
 *      rows, so target memory is V times smaller.
 *   2. Evaluate held-out teacher-forced next-token accuracy.
 *   3. Build a separate 1-token decode graph that shares the trained
 *      parameter buffers, binds one KV cache per layer, and drives it with
 *      the model-agnostic sampling/generation API.
 *   4. Assert that cache decode produces the same tokens as teacher-forced
 *      greedy decode on the same context, and that the copy task is solved.
 *
 * Task: rows are [a,b,c,a,b,c], tokens in [0,V). Train on windows of the
 * first 5 tokens to predict the next token. Generate from prompt [a,b,c];
 * a correct model must emit [a,b,c].
 *
 * Usage:
 *   train_generate [--epochs N] [--lr L] [--seed S] [--min-acc F]
 *                  [--min-copy F] [--export PATH]
 * Exit 0 iff held-out next-token accuracy >= --min-acc and generated copy
 * accuracy >= --min-copy and cache decode matches teacher-forced decode.
 */
#include <lancius.h>
#include <lancius/lancius_framework.h>
#include <lancius/lancius_sampling.h>
#include <lancius/lancius_serialize_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define VOCAB 16
#define SEQIN 5
#define SEQLEN 6
#define DIM 32
#define HID 128
#define BATCH 32
#define NLAYERS 2
#define MAXCTX 8

typedef struct { lancius_node* node; lancius_param_t* param; } binding_t;

typedef struct {
    lancius_module_t* mod;
    lancius_graph* g;
    lancius_training_graph* tg;
    lancius_schedule* fwd_sched;
    lancius_schedule* bwd_sched;
    lancius_arena* arena;
    lancius_node* tok_in;
    lancius_node* pos_in;
    lancius_node* mask_in;
    lancius_node* ids_in;
    lancius_node* logits;
    binding_t binds[64];
    int nbinds;
    double* tok_buf;    /* [BATCH*SEQIN] */
    double* pos_buf;    /* [SEQIN] */
    double* mask_buf;   /* [SEQIN*SEQIN] */
    double* ids_buf;    /* [BATCH*SEQIN] */
    lancius_rng_t* rng;
} trainctx_t;

/* ---------------- training graph ---------------- */

static lancius_node* add_param_node(trainctx_t* c, lancius_module_t* parent, const char* name,
                                    size_t rows, size_t cols, double scale) {
    lancius_param_t* p = lancius_module_add_param(parent, name, rows * cols, 1);
    if (!p) return NULL;
    lancius_rng_fill_gauss(c->rng, p->data, rows * cols, scale);
    lancius_node* n = lancius_input(c->g, rows, cols);
    if (!n) return NULL;
    lancius_node_bind_external(n, p->data);
    if (c->nbinds < 64) {
        c->binds[c->nbinds].node = n;
        c->binds[c->nbinds].param = p;
        c->nbinds++;
    }
    return n;
}

static lancius_node* linear3(trainctx_t* c, lancius_module_t* parent, const char* name,
                             lancius_node* x, size_t in_d, size_t out_d, double scale) {
    lancius_node* W = add_param_node(c, parent, name, in_d, out_d, scale);
    if (!W) return NULL;
    lancius_node* xf = lancius_reshape(c->g, x, 2, BATCH * SEQIN, in_d, 1, 1);
    if (!xf) return NULL;
    lancius_node* y = lancius_matmul(c->g, xf, W);
    if (!y) return NULL;
    return lancius_reshape(c->g, y, 3, BATCH, SEQIN, out_d, 1);
}

static lancius_node* rms3(trainctx_t* c, lancius_module_t* parent, const char* name, lancius_node* x) {
    char nm[64];
    snprintf(nm, sizeof(nm), "%s.g", name);
    lancius_param_t* g = lancius_module_add_param(parent, nm, DIM, 1);
    if (!g) return NULL;
    for (int i = 0; i < DIM; i++) g->data[i] = 1.0;
    lancius_node* gn = lancius_input(c->g, 1, DIM);
    if (!gn) return NULL;
    lancius_node_bind_external(gn, g->data);
    if (c->nbinds < 64) { c->binds[c->nbinds].node = gn; c->binds[c->nbinds].param = g; c->nbinds++; }
    return lancius_rmsnorm(c->g, x, gn);
}

static int build_model(trainctx_t* c) {
    lancius_graph* g = c->g;
    double xscale = sqrt(2.0 / (VOCAB + DIM));
    lancius_node* embW = add_param_node(c, c->mod, "emb", VOCAB, DIM, xscale);
    lancius_node* posW = add_param_node(c, c->mod, "pos", SEQIN, DIM, xscale);
    lancius_node* tok = lancius_input(g, BATCH, SEQIN);
    lancius_node* pos = lancius_input(g, 1, SEQIN);
    lancius_node* mask = lancius_input_3d(g, 1, SEQIN, SEQIN);
    lancius_node* ids = lancius_input(g, BATCH * SEQIN, 1);
    if (!embW || !posW || !tok || !pos || !mask || !ids) return -1;
    c->tok_in = tok; c->pos_in = pos; c->mask_in = mask; c->ids_in = ids;
    lancius_node_bind_external(tok, c->tok_buf);
    lancius_node_bind_external(pos, c->pos_buf);
    lancius_node_bind_external(mask, c->mask_buf);
    lancius_node_bind_external(ids, c->ids_buf);
    lancius_node* e1 = lancius_embedding(g, tok, embW);
    lancius_node* e2 = lancius_embedding(g, pos, posW);
    lancius_node* x = lancius_add(g, e1, e2);
    if (!x) return -1;
    double ls = sqrt(2.0 / (DIM + DIM));
    for (int L = 0; L < NLAYERS; L++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "L%d", L);
        lancius_module_t* lm = lancius_module_create(nm);
        if (!lm || !lancius_module_add_child(c->mod, lm)) return -1;
        lancius_node* h = rms3(c, lm, "n1", x);
        lancius_node* q = h ? linear3(c, lm, "wq", h, DIM, DIM, ls) : NULL;
        lancius_node* k = h ? linear3(c, lm, "wk", h, DIM, DIM, ls) : NULL;
        lancius_node* v = h ? linear3(c, lm, "wv", h, DIM, DIM, ls) : NULL;
        lancius_node* att = (q && k && v) ? lancius_attention_sdpa(g, q, k, v, mask) : NULL;
        lancius_node* wo = att ? linear3(c, lm, "wo", att, DIM, DIM, ls) : NULL;
        x = wo ? lancius_add(g, x, wo) : NULL;
        if (!x) return -1;
        lancius_node* h2 = rms3(c, lm, "n2", x);
        lancius_node* m1 = h2 ? linear3(c, lm, "w1", h2, DIM, HID, sqrt(2.0 / (DIM + HID))) : NULL;
        lancius_node* act = m1 ? lancius_gelu(g, m1) : NULL;
        lancius_node* m2 = act ? linear3(c, lm, "w2", act, HID, DIM, sqrt(2.0 / (HID + DIM))) : NULL;
        x = m2 ? lancius_add(g, x, m2) : NULL;
        if (!x) return -1;
    }
    lancius_module_t* fin = lancius_module_create("fin");
    if (!fin || !lancius_module_add_child(c->mod, fin)) return -1;
    lancius_node* h = rms3(c, fin, "nf", x);
    if (!h) return -1;
    lancius_node* headW = add_param_node(c, fin, "head", DIM, VOCAB, sqrt(2.0 / (DIM + VOCAB)));
    lancius_node* hf = lancius_reshape(g, h, 2, BATCH * SEQIN, DIM, 1, 1);
    if (!headW || !hf) return -1;
    c->logits = lancius_matmul(g, hf, headW);
    if (!c->logits) return -1;
    /* Sparse targets: one integer id per row, no [B*S,V] one-hot tensor. */
    lancius_node* loss = lancius_cross_entropy_tokens(g, c->logits, ids, -1.0);
    if (!loss) return -1;
    c->tg = lancius_ir_autodiff(g, loss);
    if (!c->tg) return -1;
    c->fwd_sched = lancius_ir_schedule(g);
    c->bwd_sched = lancius_ir_schedule(c->tg->graph);
    return (c->fwd_sched && c->bwd_sched) ? 0 : -1;
}

/* ---------------- data ---------------- */

static void fill_batch(trainctx_t* c, const int32_t* rows, size_t nrows) {
    for (size_t r = 0; r < nrows; r++) {
        const int32_t* row = rows + r * SEQLEN;
        for (int s = 0; s < SEQIN; s++) c->tok_buf[r * SEQIN + s] = (double)row[s];
        for (int s = 0; s < SEQIN; s++) c->ids_buf[r * SEQIN + s] = (double)row[s + 1];
    }
}

static int train_step(void* ctx, const void* batch_rows, size_t nrows, lancius_trainer_t* tr, double* loss_out) {
    (void)tr;
    trainctx_t* c = (trainctx_t*)ctx;
    if (nrows != BATCH) return -2;
    fill_batch(c, (const int32_t*)batch_rows, nrows);
    lancius_arena_reset(c->arena);
    lancius_schedule_execute(c->bwd_sched, c->arena);
    if (lancius_get_error() != LANCIUS_ERROR_OK) { lancius_clear_error(); return -3; }
    if (!c->tg->loss_node || !c->tg->loss_node->runtime_data) return -4;
    double loss = c->tg->loss_node->runtime_data[0];
    if (!isfinite(loss)) return -5;
    for (int i = 0; i < c->nbinds; i++) {
        lancius_node* gn = c->tg->grad_nodes[c->binds[i].node->id];
        if (!gn || !gn->runtime_data) return -6;
        memcpy(c->binds[i].param->grad, gn->runtime_data,
               c->binds[i].param->n * sizeof(double));
    }
    *loss_out = loss;
    return 0;
}

static void log_cb(void* ctx, long step, double loss, double lr) {
    (void)ctx;
    printf("  step %ld  loss %.4f  lr %.5f\n", step, loss, lr);
}

static void clear_non_inputs(lancius_graph* g) {
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
    }
}

static double eval_accuracy(trainctx_t* c, const int32_t* rows, size_t nrows, int from_pos) {
    size_t correct = 0, total = 0;
    for (size_t base = 0; base < nrows; base += BATCH) {
        size_t nb = nrows - base < BATCH ? nrows - base : BATCH;
        for (size_t r = 0; r < BATCH; r++) {
            const int32_t* row = rows + (base + (r < nb ? r : nb - 1)) * SEQLEN;
            for (int s = 0; s < SEQIN; s++) c->tok_buf[r * SEQIN + s] = (double)row[s];
            for (int s = 0; s < SEQIN; s++) c->ids_buf[r * SEQIN + s] = (double)row[s + 1];
        }
        clear_non_inputs(c->g);
        lancius_arena_reset(c->arena);
        lancius_clear_error();
        lancius_schedule_execute(c->fwd_sched, c->arena);
        if (lancius_get_error() != LANCIUS_ERROR_OK) return -1.0;
        const double* lg = c->logits->runtime_data;
        if (!lg) return -1.0;
        for (size_t r = 0; r < nb; r++) {
            const int32_t* row = rows + (base + r) * SEQLEN;
            for (int s = from_pos; s < SEQIN; s++) {
                const double* lp = lg + (r * SEQIN + s) * VOCAB;
                int best = 0;
                for (int vv = 1; vv < VOCAB; vv++) if (lp[vv] > lp[best]) best = vv;
                if (best == row[s + 1]) correct++;
                total++;
            }
        }
    }
    return total ? (double)correct / (double)total : 0.0;
}

/* ---------------- decode graph (shared params, KV cache) ---------------- */

static lancius_node* pnode(lancius_graph* g, lancius_module_t* mod, const char* name,
                           size_t rows, size_t cols) {
    lancius_param_t* p = lancius_module_find_param(mod, name);
    if (!p || p->n != rows * cols) {
        lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
        return NULL;
    }
    lancius_node* n = lancius_input(g, rows, cols);
    if (!n) return NULL;
    lancius_node_bind_external(n, p->data);
    return n;
}

static lancius_node* dlinear(lancius_graph* g, const char* name, size_t in_d, size_t out_d,
                             lancius_module_t* mod, lancius_node* x) {
    lancius_node* w = pnode(g, mod, name, in_d, out_d);
    return w ? lancius_matmul(g, x, w) : NULL;
}

/* Build the 1-token decode graph from the trained buffers. The graph has no
 * cache bound yet: lancius_decode_session_create inspects it and binds one
 * cache per ATTENTION node, so this exact graph can be saved and reloaded. */
static lancius_graph* build_decode(lancius_module_t* mod) {
    lancius_graph* g = lancius_graph_create();
    if (!g) return NULL;
    lancius_node* tok = lancius_input(g, 1, 1);
    lancius_node* pos = lancius_input(g, 1, 1);
    if (!tok || !pos) goto fail;

    lancius_node* embW = pnode(g, mod, "emb", VOCAB, DIM);
    lancius_node* posW = pnode(g, mod, "pos", SEQIN, DIM);
    if (!embW || !posW) goto fail;
    lancius_node* e1 = lancius_embedding(g, tok, embW);
    lancius_node* e2 = lancius_embedding(g, pos, posW);
    lancius_node* x3 = (e1 && e2) ? lancius_add(g, e1, e2) : NULL;
    lancius_node* x = x3 ? lancius_reshape(g, x3, 2, 1, DIM, 1, 1) : NULL;
    if (!x) goto fail;

    for (int L = 0; L < NLAYERS; L++) {
        char nm[80];
        snprintf(nm, sizeof(nm), "L%d/n1.g", L);
        lancius_node* g1 = pnode(g, mod, nm, 1, DIM);
        lancius_node* h = g1 ? lancius_rmsnorm(g, x, g1) : NULL;
        snprintf(nm, sizeof(nm), "L%d/wq", L);
        lancius_node* q2 = h ? dlinear(g, nm, DIM, DIM, mod, h) : NULL;
        snprintf(nm, sizeof(nm), "L%d/wk", L);
        lancius_node* k2 = h ? dlinear(g, nm, DIM, DIM, mod, h) : NULL;
        snprintf(nm, sizeof(nm), "L%d/wv", L);
        lancius_node* v2 = h ? dlinear(g, nm, DIM, DIM, mod, h) : NULL;
        lancius_node* q3 = q2 ? lancius_reshape(g, q2, 3, 1, 1, DIM, 1) : NULL;
        lancius_node* k3 = k2 ? lancius_reshape(g, k2, 3, 1, 1, DIM, 1) : NULL;
        lancius_node* v3 = v2 ? lancius_reshape(g, v2, 3, 1, 1, DIM, 1) : NULL;
        lancius_node* att3 = (q3 && k3 && v3) ? lancius_attention(g, q3, k3, v3) : NULL;
        lancius_node* att2 = att3 ? lancius_reshape(g, att3, 2, 1, DIM, 1, 1) : NULL;
        if (!att2) goto fail;
        snprintf(nm, sizeof(nm), "L%d/wo", L);
        lancius_node* wo = dlinear(g, nm, DIM, DIM, mod, att2);
        x = wo ? lancius_add(g, x, wo) : NULL;
        if (!x) goto fail;
        snprintf(nm, sizeof(nm), "L%d/n2.g", L);
        lancius_node* g2 = pnode(g, mod, nm, 1, DIM);
        lancius_node* h2 = g2 ? lancius_rmsnorm(g, x, g2) : NULL;
        snprintf(nm, sizeof(nm), "L%d/w1", L);
        lancius_node* m1 = h2 ? dlinear(g, nm, DIM, HID, mod, h2) : NULL;
        lancius_node* act = m1 ? lancius_gelu(g, m1) : NULL;
        snprintf(nm, sizeof(nm), "L%d/w2", L);
        lancius_node* m2 = act ? dlinear(g, nm, HID, DIM, mod, act) : NULL;
        x = m2 ? lancius_add(g, x, m2) : NULL;
        if (!x) goto fail;
    }
    lancius_node* gf = pnode(g, mod, "fin/nf.g", 1, DIM);
    lancius_node* hf = gf ? lancius_rmsnorm(g, x, gf) : NULL;
    lancius_node* head = hf ? pnode(g, mod, "fin/head", DIM, VOCAB) : NULL;
    if (!head || !lancius_matmul(g, hf, head)) goto fail;
    return g;

fail:
    lancius_graph_destroy(g);
    return NULL;
}

/* Teacher-forced greedy next tokens at positions start..start+count-1. */
static int teacher_forced_next(trainctx_t* c, const int32_t* window,
                               int start, int count, int32_t* out) {
    for (size_t r = 0; r < BATCH; r++) {
        for (int s = 0; s < SEQIN; s++) c->tok_buf[r * SEQIN + s] = (double)window[s];
        for (int s = 0; s < SEQIN; s++) c->ids_buf[r * SEQIN + s] = (double)window[s + 1];
    }
    clear_non_inputs(c->g);
    lancius_arena_reset(c->arena);
    lancius_clear_error();
    lancius_schedule_execute(c->fwd_sched, c->arena);
    if (lancius_get_error() != LANCIUS_ERROR_OK) return -1;
    const double* lg = c->logits->runtime_data;
    if (!lg) return -1;
    for (int j = 0; j < count; j++) {
        const double* lp = lg + (size_t)(start + j) * VOCAB;
        int best = 0;
        for (int vv = 1; vv < VOCAB; vv++) if (lp[vv] > lp[best]) best = vv;
        out[j] = best;
    }
    return 0;
}

int main(int argc, char** argv) {
    long epochs = 4;
    double lr = 0.003, min_acc = 0.95, min_copy = 0.95;
    uint64_t seed = 1;
    const char* export_path = NULL;
    const char* decode_export_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--epochs") && i + 1 < argc) epochs = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--min-acc") && i + 1 < argc) min_acc = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--min-copy") && i + 1 < argc) min_copy = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--export") && i + 1 < argc) export_path = argv[++i];
        else if (!strcmp(argv[i], "--export-decode") && i + 1 < argc) decode_export_path = argv[++i];
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            printf("usage: train_generate [--epochs N] [--lr L] [--seed S] [--min-acc F] [--min-copy F] [--export PATH] [--export-decode PATH]\n");
            return 0;
        } else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 2; }
    }
    if (epochs <= 0 || !(lr > 0.0) || min_acc < 0.0 || min_acc > 1.0 ||
        min_copy < 0.0 || min_copy > 1.0) {
        fprintf(stderr, "bad hyperparams\n");
        return 2;
    }

    trainctx_t c;
    memset(&c, 0, sizeof(c));
    lancius_rng_t rng;
    lancius_rng_seed(&rng, seed * 7919 + 13);
    c.rng = &rng;
    c.mod = lancius_module_create("traingen");
    c.g = lancius_graph_create();
    c.tok_buf = (double*)calloc(BATCH * SEQIN, sizeof(double));
    c.pos_buf = (double*)calloc(SEQIN, sizeof(double));
    c.mask_buf = (double*)calloc(SEQIN * SEQIN, sizeof(double));
    c.ids_buf = (double*)calloc(BATCH * SEQIN, sizeof(double));
    if (!c.mod || !c.g || !c.tok_buf || !c.pos_buf || !c.mask_buf || !c.ids_buf) {
        fprintf(stderr, "alloc fail\n"); return 1;
    }
    for (int s = 0; s < SEQIN; s++) c.pos_buf[s] = (double)s;
    for (int i = 0; i < SEQIN; i++)
        for (int j = 0; j < SEQIN; j++)
            c.mask_buf[i * SEQIN + j] = (j > i) ? -1e30 : 0.0;
    if (build_model(&c) != 0) {
        fprintf(stderr, "build failed: %s\n", lancius_error_string(lancius_get_error()));
        return 1;
    }
    c.arena = lancius_arena_create(256 * 1024 * 1024);
    if (!c.arena) { fprintf(stderr, "arena fail\n"); return 1; }

    const size_t NTRAIN = 4096, NEVAL = 256;
    int32_t* train_rows = (int32_t*)malloc(NTRAIN * SEQLEN * sizeof(int32_t));
    int32_t* eval_rows = (int32_t*)malloc(NEVAL * SEQLEN * sizeof(int32_t));
    if (!train_rows || !eval_rows) { fprintf(stderr, "alloc fail\n"); return 1; }
    lancius_rng_t drng;
    lancius_rng_seed(&drng, seed * 104729 + 7);
    for (size_t i = 0; i < NTRAIN; i++) {
        int a = (int)(lancius_rng_uniform(&drng) * VOCAB);
        int b = (int)(lancius_rng_uniform(&drng) * VOCAB);
        int cc = (int)(lancius_rng_uniform(&drng) * VOCAB);
        int32_t* r = train_rows + i * SEQLEN;
        r[0] = a; r[1] = b; r[2] = cc; r[3] = a; r[4] = b; r[5] = cc;
    }
    lancius_rng_seed(&drng, seed * 99991 + 3);
    for (size_t i = 0; i < NEVAL; i++) {
        int a = (int)(lancius_rng_uniform(&drng) * VOCAB);
        int b = (int)(lancius_rng_uniform(&drng) * VOCAB);
        int cc = (int)(lancius_rng_uniform(&drng) * VOCAB);
        int32_t* r = eval_rows + i * SEQLEN;
        r[0] = a; r[1] = b; r[2] = cc; r[3] = a; r[4] = b; r[5] = cc;
    }

    lancius_dataset_t* ds = lancius_dataset_wrap(train_rows, NTRAIN, SEQLEN * sizeof(int32_t));
    lancius_data_iter_t* it = lancius_data_iter_create(ds, BATCH, 1, seed, 0);
    if (!ds || !it) { fprintf(stderr, "dataset fail\n"); return 1; }

    lancius_trainer_t* tr = lancius_trainer_create(c.mod);
    lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_ADAMW);
    lancius_param_t* allp[64];
    size_t nall = 0;
    for (int i = 0; i < c.nbinds; i++) if (c.binds[i].param->trainable) allp[nall++] = c.binds[i].param;
    if (lancius_optimizer_add_group(opt, allp, nall, 1.0, 0.0) != 0) { fprintf(stderr, "opt group fail\n"); return 1; }
    long steps_per_epoch = (long)((NTRAIN + BATCH - 1) / BATCH);
    long total_steps = epochs * steps_per_epoch;
    lancius_scheduler_t* sch = lancius_scheduler_create(LANC_SCHED_WARMUP_COSINE, lr, lr * 0.01, total_steps);
    lancius_scheduler_set_warmup(sch, total_steps / 20 > 0 ? total_steps / 20 : 1);
    tr->opt = opt; tr->sched = sch;
    tr->ema = lancius_ema_create(c.mod, 0.999);
    tr->step_fn = train_step; tr->step_ctx = &c;
    tr->clip = 1.0;
    tr->log_fn = log_cb; tr->log_every = 200;

    printf("train_generate: epochs=%ld steps=%ld params=%zu\n",
           epochs, total_steps, lancius_module_num_params(c.mod));
    printf("target memory: ids %.1f KiB; one-hot %.1f KiB here, %.1f MiB at V=32768\n",
           (double)(BATCH * SEQIN * sizeof(double)) / 1024.0,
           (double)(BATCH * SEQIN * VOCAB * sizeof(double)) / 1024.0,
           (double)(BATCH * SEQIN * 32768 * sizeof(double)) / (1024.0 * 1024.0));

    long done = lancius_trainer_run(tr, it, epochs);
    if (done < 0) { fprintf(stderr, "training failed: %s\n", lancius_error_string(lancius_get_error())); return 1; }
    printf("training done: optimizer steps=%ld (trainer step=%ld)\n", done, tr->step);

    double acc_all = eval_accuracy(&c, eval_rows, NEVAL, 0);
    double acc = eval_accuracy(&c, eval_rows, NEVAL, 2);
    printf("held-out teacher-forced acc: all positions %.4f, induction positions %.4f (chance %.4f)\n",
           acc_all, acc, 1.0 / VOCAB);

    /* ---- decode graph from the trained buffers: save, reload, inspect ---- */
    lancius_graph* dg = build_decode(c.mod);
    if (!dg) {
        fprintf(stderr, "decode graph build failed: %s\n", lancius_error_string(lancius_get_error()));
        return 1;
    }
    const char* dpath = decode_export_path ? decode_export_path
                                           : "/tmp/opencode/train_generate_decode.lancius";
    if (lancius_graph_save_v2(dg, dpath) != 0) {
        fprintf(stderr, "decode export failed: %s\n", lancius_error_string(lancius_get_error()));
        return 1;
    }
    lancius_graph* dloaded = lancius_graph_load_v2(dpath);
    if (!dloaded) {
        fprintf(stderr, "decode reload failed: %s\n", lancius_error_string(lancius_get_error()));
        return 1;
    }
    lancius_graph_destroy(dg);
    dg = dloaded;
    if (!decode_export_path) remove(dpath);

    lancius_decode_session* sess = lancius_decode_session_create(dg, 0);
    if (!sess) {
        fprintf(stderr, "decode session failed: %s\n", lancius_error_string(lancius_get_error()));
        return 1;
    }
    if (lancius_decode_session_vocab(sess) != VOCAB ||
        lancius_decode_session_max_seq(sess) != SEQIN ||
        lancius_decode_session_layer_count(sess) != NLAYERS) {
        fprintf(stderr, "decode session introspection mismatch (vocab=%zu max_seq=%zu layers=%zu)\n",
                lancius_decode_session_vocab(sess),
                lancius_decode_session_max_seq(sess),
                lancius_decode_session_layer_count(sess));
        return 1;
    }
    if (decode_export_path) printf("decode model exported: %s\n", decode_export_path);
    else printf("decode model saved/reloaded (introspection: vocab=%zu max_seq=%zu layers=%zu)\n",
                lancius_decode_session_vocab(sess),
                lancius_decode_session_max_seq(sess),
                lancius_decode_session_layer_count(sess));

    /* Greedy sampling: cache decode must match teacher-forced greedy. */
    lancius_sampler_t samp;
    lancius_sampler_seed(&samp, seed * 1337 + 5);
    lancius_sample_config_t greedy = {0.0, 0, 1.0, 1.0, 0.0, 0.0, 0.0};
    size_t gen_ok = 0, parity_ok = 0, checked = 0;
    const size_t NGEN = 64;
    for (size_t i = 0; i < NGEN; i++) {
        const int32_t* row = eval_rows + (i % NEVAL) * SEQLEN;
        uint32_t prompt[3] = {(uint32_t)row[0], (uint32_t)row[1], (uint32_t)row[2]};
        int32_t window[SEQLEN] = {row[0], row[1], row[2], row[3], row[4], row[5]};
        int32_t want[3];
        if (teacher_forced_next(&c, window, 2, 3, want) != 0) {
            fprintf(stderr, "teacher-forced decode failed: %s\n", lancius_error_string(lancius_get_error()));
            return 1;
        }
        uint32_t out[8];
        size_t out_len = 0;
        if (lancius_generate(&samp, lancius_decode_logits_fn, sess, VOCAB,
                             prompt, 3, 3, &greedy, 0, 0,
                             out, 8, &out_len) != 0) {
            fprintf(stderr, "generation failed: %s\n", lancius_error_string(lancius_get_error()));
            return 1;
        }
        if (out_len != 6) { fprintf(stderr, "generation length %zu != 6\n", out_len); return 1; }
        int gen_match = (out[3] == (uint32_t)row[0] &&
                         out[4] == (uint32_t)row[1] &&
                         out[5] == (uint32_t)row[2]);
        int parity = (out[3] == (uint32_t)want[0] &&
                      out[4] == (uint32_t)want[1] &&
                      out[5] == (uint32_t)want[2]);
        if (gen_match) gen_ok++;
        if (parity) parity_ok++;
        checked++;
        if (i < 5) {
            printf("  gen[%zu] prompt %u %u %u -> %u %u %u (teacher-forced %d %d %d)%s\n",
                   i, prompt[0], prompt[1], prompt[2], out[3], out[4], out[5],
                   want[0], want[1], want[2], parity ? "" : "  <-- parity mismatch");
        }
    }
    double copy_acc = checked ? (double)gen_ok / (double)checked : 0.0;
    double parity_acc = checked ? (double)parity_ok / (double)checked : 0.0;
    printf("cache generate: copy acc=%.4f  teacher-forced parity=%.4f  (%zu prompts)\n",
           copy_acc, parity_acc, checked);

    /* A temperature/top-k/top-p sanity check: sampled tokens stay in range. */
    {
        lancius_sample_config_t sample_cfg = {0.8, 8, 0.95, 1.0, 0.0, 0.0, 0.0};
        uint32_t sp[3] = {(uint32_t)eval_rows[0], (uint32_t)eval_rows[1], (uint32_t)eval_rows[2]};
        int in_range = 1;
        for (size_t i = 0; i < 16; i++) {
            uint32_t out[8];
            size_t out_len = 0;
            if (lancius_generate(&samp, lancius_decode_logits_fn, sess, VOCAB,
                                 sp, 3, 3, &sample_cfg,
                                 0, 0, out, 8, &out_len) != 0) { in_range = 0; break; }
            for (size_t j = 0; j < out_len; j++) if (out[j] >= VOCAB) in_range = 0;
        }
        printf("sampled generation in-vocab: %s\n", in_range ? "yes" : "NO");
        if (!in_range) return 1;
    }

    if (export_path) {
        if (lancius_graph_save_v2(c.g, export_path) != 0) {
            fprintf(stderr, "export failed: %s\n", lancius_error_string(lancius_get_error()));
            return 1;
        }
        printf("training graph exported: %s\n", export_path);
    }

    int pass = (acc >= min_acc) && (copy_acc >= min_copy) && (parity_acc == 1.0);
    printf("RESULT: %s (induction acc %.4f >= %.4f, copy %.4f >= %.4f, parity %.4f == 1.0)\n",
           pass ? "PASS" : "FAIL", acc, min_acc, copy_acc, min_copy, parity_acc);
    lancius_decode_session_destroy(sess);
    lancius_graph_destroy(dg);
    return pass ? 0 : 1;
}
