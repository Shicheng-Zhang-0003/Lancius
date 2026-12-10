/*
 * train_create_judge: one mathematician, two abilities.
 *
 * The model is a shared transformer body with two heads:
 *
 *   - a CREATION head: next-token logits over the whole sequence, trained
 *     with sparse token cross-entropy (CE_TOKENS);
 *   - a JUDGEMENT head: a scalar validity score at the last position,
 *     trained with binary cross-entropy (BCE-with-logits).
 *
 * Task: equations over digits. A sequence is
 *     [a, '+', b, '=', c, EOS]
 * with a, b in 0..4. It is VALID iff c == a + b. Training rows are 80%
 * valid and 20% corrupted, so the creator is imperfect on purpose and the
 * judge has something to judge.
 *
 * After joint training the gate:
 *   1. measures judge accuracy on held-out rows,
 *   2. builds a 1-token decode graph (creation head + judgement head) from
 *      the trained buffers and runs it through a decode session,
 *   3. for every (a, b) prompt, samples 8 continuations and keeps the one
 *      the judge scores highest,
 *   4. requires the judge-guided pick to solve more prompts than the first
 *      raw sample, and above an absolute floor.
 *
 * Usage:
 *   train_create_judge [--epochs N] [--lr L] [--seed S] [--candidates N]
 *                      [--min-judge F] [--min-best F] [--export-decode PATH]
 * Exit 0 iff judge acc >= --min-judge and best-of acc >= --min-best and
 * best-of >= raw.
 */
#include <lancius.h>
#include <lancius/lancius_framework.h>
#include <lancius/lancius_decode.h>
#include <lancius/lancius_sampling.h>
#include <lancius/lancius_serialize_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define VOCAB 13    /* 0..9 digits, 10 '+', 11 '=', 12 EOS */
#define SEQ 6
#define DIM 32
#define HID 96
#define BATCH 16
#define NLAYERS 2

#define TOK_PLUS 10
#define TOK_EQ 11
#define TOK_EOS 12
#define MAXCAND 8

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
    lancius_node* ids_in;    /* creation targets [B*SEQ,1] */
    lancius_node* label_in;   /* judgement targets [B,1] */
    lancius_node* logits;     /* creation head [B*SEQ,V] */
    lancius_node* judge;      /* judgement head [B,1] */
    lancius_node* loss;
    binding_t binds[64];
    int nbinds;
    double* tok_buf;
    double* pos_buf;
    double* mask_buf;
    double* ids_buf;
    double* label_buf;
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
    lancius_node* xf = lancius_reshape(c->g, x, 2, BATCH * SEQ, in_d, 1, 1);
    if (!xf) return NULL;
    lancius_node* y = lancius_matmul(c->g, xf, W);
    if (!y) return NULL;
    return lancius_reshape(c->g, y, 3, BATCH, SEQ, out_d, 1);
}

static lancius_node* rms3(trainctx_t* c, lancius_module_t* parent, const char* name, lancius_node* x) {
    char nm[64];
    snprintf(nm, sizeof(nm), "%s.g", name);
    lancius_param_t* gm = lancius_module_add_param(parent, nm, DIM, 1);
    if (!gm) return NULL;
    for (int i = 0; i < DIM; i++) gm->data[i] = 1.0;
    lancius_node* gn = lancius_input(c->g, 1, DIM);
    if (!gn) return NULL;
    lancius_node_bind_external(gn, gm->data);
    if (c->nbinds < 64) { c->binds[c->nbinds].node = gn; c->binds[c->nbinds].param = gm; c->nbinds++; }
    return lancius_rmsnorm(c->g, x, gn);
}

static int build_model(trainctx_t* c) {
    lancius_graph* g = c->g;
    double xscale = sqrt(2.0 / (VOCAB + DIM));
    lancius_node* embW = add_param_node(c, c->mod, "emb", VOCAB, DIM, xscale);
    lancius_node* posW = add_param_node(c, c->mod, "pos", SEQ, DIM, xscale);
    lancius_node* tok = lancius_input(g, BATCH, SEQ);
    lancius_node* pos = lancius_input(g, 1, SEQ);
    lancius_node* mask = lancius_input_3d(g, 1, SEQ, SEQ);
    lancius_node* ids = lancius_input(g, BATCH * SEQ, 1);
    lancius_node* label = lancius_input(g, BATCH, 1);
    if (!embW || !posW || !tok || !pos || !mask || !ids || !label) return -1;
    c->tok_in = tok; c->pos_in = pos; c->mask_in = mask; c->ids_in = ids; c->label_in = label;
    lancius_node_bind_external(tok, c->tok_buf);
    lancius_node_bind_external(pos, c->pos_buf);
    lancius_node_bind_external(mask, c->mask_buf);
    lancius_node_bind_external(ids, c->ids_buf);
    lancius_node_bind_external(label, c->label_buf);

    lancius_node* e1 = lancius_embedding(g, tok, embW);
    lancius_node* e2 = lancius_embedding(g, pos, posW);
    lancius_node* x = (e1 && e2) ? lancius_add(g, e1, e2) : NULL;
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

    /* Creation head: next-token logits at every position. */
    lancius_node* hf = lancius_reshape(g, h, 2, BATCH * SEQ, DIM, 1, 1);
    lancius_node* headW = add_param_node(c, fin, "head", DIM, VOCAB, sqrt(2.0 / (DIM + VOCAB)));
    c->logits = (hf && headW) ? lancius_matmul(g, hf, headW) : NULL;
    if (!c->logits) return -1;
    lancius_node* ce = lancius_cross_entropy_tokens(g, c->logits, ids, -1.0);
    if (!ce) return -1;

    /* Judgement head: one validity logit from the last position. */
    lancius_node* last = lancius_slice(g, h, 1, SEQ - 1, 1);
    lancius_node* last2 = last ? lancius_reshape(g, last, 2, BATCH, DIM, 1, 1) : NULL;
    lancius_node* jw = add_param_node(c, fin, "judge", DIM, 1, sqrt(2.0 / (DIM + 1)));
    c->judge = (last2 && jw) ? lancius_matmul(g, last2, jw) : NULL;
    if (!c->judge) return -1;
    lancius_node* bce = lancius_bce_with_logits(g, c->judge, label);
    if (!bce) return -1;

    /* One root: creation + judgement. Both are [1,1] scalars. */
    c->loss = lancius_add(g, ce, bce);
    if (!c->loss) return -1;
    c->tg = lancius_ir_autodiff(g, c->loss);
    if (!c->tg) return -1;
    c->fwd_sched = lancius_ir_schedule(g);
    c->bwd_sched = lancius_ir_schedule(c->tg->graph);
    return (c->fwd_sched && c->bwd_sched) ? 0 : -1;
}

/* ---------------- data ---------------- */

typedef struct {
    uint8_t tok[SEQ];
    double label;
} row_t;

static void gen_rows(row_t* rows, size_t n, uint64_t seed) {
    lancius_rng_t rng;
    lancius_rng_seed(&rng, seed);
    for (size_t i = 0; i < n; i++) {
        int a = (int)(lancius_rng_uniform(&rng) * 5.0);
        int b = (int)(lancius_rng_uniform(&rng) * 5.0);
        int c = a + b;
        int corrupt = lancius_rng_uniform(&rng) < 0.2;
        if (corrupt) {
            c = (c + 3) % 10;
            if (c == a + b) c = (c + 1) % 10;
        }
        row_t* r = &rows[i];
        r->tok[0] = (uint8_t)a;
        r->tok[1] = TOK_PLUS;
        r->tok[2] = (uint8_t)b;
        r->tok[3] = TOK_EQ;
        r->tok[4] = (uint8_t)c;
        r->tok[5] = TOK_EOS;
        r->label = corrupt ? 0.0 : 1.0;
    }
}

static void fill_batch(trainctx_t* c, const row_t* rows, size_t nrows) {
    for (size_t r = 0; r < nrows; r++) {
        const row_t* row = &rows[r];
        for (int s = 0; s < SEQ; s++) {
            c->tok_buf[r * SEQ + s] = (double)row->tok[s];
            /* Predict the next token; the last position has no target. */
            c->ids_buf[r * SEQ + s] = (s + 1 < SEQ) ? (double)row->tok[s + 1] : -1.0;
        }
        c->label_buf[r] = row->label;
    }
}

static int train_step(void* ctx, const void* batch_rows, size_t nrows, lancius_trainer_t* tr, double* loss_out) {
    (void)tr;
    trainctx_t* c = (trainctx_t*)ctx;
    if (nrows != BATCH) return -2;
    fill_batch(c, (const row_t*)batch_rows, nrows);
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

/* ---------------- decode graph ---------------- */

static lancius_node* pnode(lancius_graph* g, lancius_module_t* mod, const char* name,
                           size_t rows, size_t cols) {
    lancius_param_t* p = lancius_module_find_param(mod, name);
    if (!p || p->n != rows * cols) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL; }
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

typedef struct {
    lancius_graph* g;
    lancius_node* judge; /* judgement logit of the last fed position */
} decode_t;

/* 1-token graph with both heads. The judge output [1,1] is not a [1,V]
 * root, so the decode session still finds the creation logits uniquely. */
static int build_decode(decode_t* d, lancius_module_t* mod) {
    memset(d, 0, sizeof(*d));
    lancius_graph* g = lancius_graph_create();
    if (!g) return -1;
    d->g = g;
    lancius_node* tok = lancius_input(g, 1, 1);
    lancius_node* pos = lancius_input(g, 1, 1);
    if (!tok || !pos) return -1;
    lancius_node* embW = pnode(g, mod, "emb", VOCAB, DIM);
    lancius_node* posW = pnode(g, mod, "pos", SEQ, DIM);
    if (!embW || !posW) return -1;
    lancius_node* e1 = lancius_embedding(g, tok, embW);
    lancius_node* e2 = lancius_embedding(g, pos, posW);
    lancius_node* x3 = (e1 && e2) ? lancius_add(g, e1, e2) : NULL;
    lancius_node* x = x3 ? lancius_reshape(g, x3, 2, 1, DIM, 1, 1) : NULL;
    if (!x) return -1;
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
        if (!att2) return -1;
        snprintf(nm, sizeof(nm), "L%d/wo", L);
        lancius_node* wo = dlinear(g, nm, DIM, DIM, mod, att2);
        x = wo ? lancius_add(g, x, wo) : NULL;
        if (!x) return -1;
        snprintf(nm, sizeof(nm), "L%d/n2.g", L);
        lancius_node* g2 = pnode(g, mod, nm, 1, DIM);
        lancius_node* h2 = g2 ? lancius_rmsnorm(g, x, g2) : NULL;
        snprintf(nm, sizeof(nm), "L%d/w1", L);
        lancius_node* m1 = h2 ? dlinear(g, nm, DIM, HID, mod, h2) : NULL;
        lancius_node* act = m1 ? lancius_gelu(g, m1) : NULL;
        snprintf(nm, sizeof(nm), "L%d/w2", L);
        lancius_node* m2 = act ? dlinear(g, nm, HID, DIM, mod, act) : NULL;
        x = m2 ? lancius_add(g, x, m2) : NULL;
        if (!x) return -1;
    }
    lancius_node* gf = pnode(g, mod, "fin/nf.g", 1, DIM);
    lancius_node* hf = gf ? lancius_rmsnorm(g, x, gf) : NULL;
    lancius_node* head = hf ? pnode(g, mod, "fin/head", DIM, VOCAB) : NULL;
    if (!head || !lancius_matmul(g, hf, head)) return -1;
    lancius_node* jw = pnode(g, mod, "fin/judge", DIM, 1);
    d->judge = (hf && jw) ? lancius_matmul(g, hf, jw) : NULL;
    return d->judge ? 0 : -1;
}

int main(int argc, char** argv) {
    long epochs = 30;
    double lr = 0.003, min_judge = 0.95, min_best = 0.9;
    uint64_t seed = 1;
    size_t n_candidates = 8;
    const char* decode_export_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--epochs") && i + 1 < argc) epochs = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--candidates") && i + 1 < argc) n_candidates = (size_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--min-judge") && i + 1 < argc) min_judge = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--min-best") && i + 1 < argc) min_best = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--export-decode") && i + 1 < argc) decode_export_path = argv[++i];
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            printf("usage: train_create_judge [--epochs N] [--lr L] [--seed S] [--candidates N] [--min-judge F] [--min-best F] [--export-decode PATH]\n");
            return 0;
        } else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 2; }
    }
    if (epochs <= 0 || !(lr > 0.0) || n_candidates == 0 || n_candidates > MAXCAND) {
        fprintf(stderr, "bad hyperparams (candidates 1..%d)\n", MAXCAND);
        return 2;
    }

    trainctx_t c;
    memset(&c, 0, sizeof(c));
    lancius_rng_t rng;
    lancius_rng_seed(&rng, seed * 7919 + 13);
    c.rng = &rng;
    c.mod = lancius_module_create("mathmind");
    c.g = lancius_graph_create();
    c.tok_buf = (double*)calloc(BATCH * SEQ, sizeof(double));
    c.pos_buf = (double*)calloc(SEQ, sizeof(double));
    c.mask_buf = (double*)calloc(SEQ * SEQ, sizeof(double));
    c.ids_buf = (double*)calloc(BATCH * SEQ, sizeof(double));
    c.label_buf = (double*)calloc(BATCH, sizeof(double));
    if (!c.mod || !c.g || !c.tok_buf || !c.pos_buf || !c.mask_buf || !c.ids_buf || !c.label_buf) {
        fprintf(stderr, "alloc fail\n"); return 1;
    }
    for (int s = 0; s < SEQ; s++) c.pos_buf[s] = (double)s;
    for (int i = 0; i < SEQ; i++)
        for (int j = 0; j < SEQ; j++)
            c.mask_buf[i * SEQ + j] = (j > i) ? -1e30 : 0.0;
    if (build_model(&c) != 0) {
        fprintf(stderr, "build failed: %s\n", lancius_error_string(lancius_get_error()));
        return 1;
    }
    c.arena = lancius_arena_create(256 * 1024 * 1024);
    if (!c.arena) { fprintf(stderr, "arena fail\n"); return 1; }

    const size_t NTRAIN = 512, NEVAL = 128;
    row_t* train_rows = (row_t*)malloc(NTRAIN * sizeof(row_t));
    row_t* eval_rows = (row_t*)malloc(NEVAL * sizeof(row_t));
    if (!train_rows || !eval_rows) { fprintf(stderr, "alloc fail\n"); return 1; }
    gen_rows(train_rows, NTRAIN, seed * 104729 + 7);
    gen_rows(eval_rows, NEVAL, seed * 99991 + 3);

    lancius_dataset_t* ds = lancius_dataset_wrap(train_rows, NTRAIN, sizeof(row_t));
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
    tr->log_fn = log_cb; tr->log_every = 100;

    printf("train_create_judge: epochs=%ld steps=%ld params=%zu losses=CE_TOKENS+BCE\n",
           epochs, total_steps, lancius_module_num_params(c.mod));
    long done = lancius_trainer_run(tr, it, epochs);
    if (done < 0) { fprintf(stderr, "training failed: %s\n", lancius_error_string(lancius_get_error())); return 1; }
    printf("training done: optimizer steps=%ld\n", done);

    /* ---- judge accuracy on held-out rows (teacher-forced, one batch) ---- */
    double judge_acc = 0.0;
    {
        size_t correct = 0, total = 0;
        for (size_t base = 0; base < NEVAL; base += BATCH) {
            size_t nb = NEVAL - base < BATCH ? NEVAL - base : BATCH;
            row_t pad[BATCH];
            for (size_t r = 0; r < BATCH; r++) pad[r] = eval_rows[base + (r < nb ? r : nb - 1)];
            fill_batch(&c, pad, BATCH);
            for (uint32_t i = 0; i < c.g->node_count; i++) {
                lancius_node* n = c.g->nodes[i];
                if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
            }
            lancius_arena_reset(c.arena);
            lancius_clear_error();
            lancius_schedule_execute(c.fwd_sched, c.arena);
            if (lancius_get_error() != LANCIUS_ERROR_OK) { fprintf(stderr, "judge eval failed\n"); return 1; }
            const double* jl = c.judge->runtime_data;
            if (!jl) { fprintf(stderr, "judge output missing\n"); return 1; }
            for (size_t r = 0; r < nb; r++) {
                int pred = jl[r] > 0.0;
                if ((double)pred == eval_rows[base + r].label) correct++;
                total++;
            }
        }
        judge_acc = total ? (double)correct / (double)total : 0.0;
    }
    printf("held-out judge accuracy: %.4f\n", judge_acc);

    /* ---- decode graph: save, reload, inspect ---- */
    decode_t dec;
    if (build_decode(&dec, c.mod) != 0) {
        fprintf(stderr, "decode build failed: %s\n", lancius_error_string(lancius_get_error()));
        return 1;
    }
    const char* dpath = decode_export_path ? decode_export_path : "/tmp/opencode/mathmind_decode.lancius";
    if (lancius_graph_save_v2(dec.g, dpath) != 0) { fprintf(stderr, "decode export failed\n"); return 1; }
    lancius_graph* dloaded = lancius_graph_load_v2(dpath);
    if (!dloaded) { fprintf(stderr, "decode reload failed\n"); return 1; }
    lancius_graph_destroy(dec.g);
    dec.g = dloaded;
    if (!decode_export_path) remove(dpath);
    lancius_decode_session* sess = lancius_decode_session_create(dec.g, 0);
    if (!sess) { fprintf(stderr, "decode session failed: %s\n", lancius_error_string(lancius_get_error())); return 1; }

    /* The judge node belongs to the reloaded graph; find it by op. */
    lancius_node* judge_node = NULL;
    for (uint32_t i = 0; i < dec.g->node_count; i++) {
        lancius_node* n = dec.g->nodes[i];
        if (n->op == LANCIUS_OP_MATMUL && n->ndim == 2 && n->shape[0] == 1 && n->shape[1] == 1) {
            if (judge_node) { judge_node = NULL; break; }
            judge_node = n;
        }
    }
    if (!judge_node) { fprintf(stderr, "judge head not found in decode graph\n"); return 1; }

    /* Judge a full equation: reset, feed all tokens, read the judge logit. */
    lancius_sampler_t samp;
    lancius_sampler_seed(&samp, seed * 1337 + 5);
    lancius_sample_config_t cfg = {1.0, 0, 1.0, 1.0, 0.0, 0.0, 0.0};

    /* best-of-N over all (a,b) prompts. */
    size_t raw_ok = 0, best_ok = 0, prompts = 0, valid = 0;
    for (int a = 0; a < 5; a++) {
        for (int b = 0; b < 5; b++) {
            int want = a + b;
            uint32_t prompt[3] = {(uint32_t)a, TOK_PLUS, (uint32_t)b};
            uint32_t cand[MAXCAND][SEQ];
            size_t cand_len[MAXCAND];
            double cand_score[MAXCAND];
            size_t made = 0;
            for (size_t i = 0; i < n_candidates; i++) {
                uint32_t out[SEQ];
                size_t out_len = 0;
                if (lancius_generate(&samp, lancius_decode_logits_fn, sess, VOCAB,
                                     prompt, 3, 3, &cfg, TOK_EOS, 1,
                                     out, SEQ, &out_len) != 0) {
                    fprintf(stderr, "generation failed: %s\n", lancius_error_string(lancius_get_error()));
                    return 1;
                }
                memcpy(cand[i], out, out_len * sizeof(uint32_t));
                cand_len[i] = out_len;
                /* Judge the candidate padded to SEQ with EOS. */
                uint32_t full[SEQ];
                for (int t = 0; t < SEQ; t++)
                    full[t] = (size_t)t < out_len ? out[t] : (uint32_t)TOK_EOS;
                if (lancius_decode_session_reset(sess) != 0) return 1;
                double lg[VOCAB];
                for (int t = 0; t < SEQ; t++) {
                    if (lancius_decode_session_step(sess, full[t], (size_t)t, lg) != 0) return 1;
                }
                if (!judge_node->runtime_data) { fprintf(stderr, "judge score missing\n"); return 1; }
                cand_score[i] = judge_node->runtime_data[0];
                made++;
            }
            if (made == 0) continue;
            size_t best = 0;
            for (size_t i = 1; i < made; i++) if (cand_score[i] > cand_score[best]) best = i;
            int raw_hit = (cand_len[0] >= 5 && cand[0][3] == TOK_EQ && (int)cand[0][4] == want);
            int best_hit = (cand_len[best] >= 5 && cand[best][3] == TOK_EQ && (int)cand[best][4] == want);
            int any_valid = 0;
            for (size_t i = 0; i < made; i++)
                if (cand_len[i] >= 5 && cand[i][3] == TOK_EQ) any_valid++;
            prompts++;
            if (raw_hit) raw_ok++;
            if (best_hit) best_ok++;
            if (any_valid) valid++;
        }
    }
    double raw_acc = prompts ? (double)raw_ok / (double)prompts : 0.0;
    double best_acc = prompts ? (double)best_ok / (double)prompts : 0.0;
    double valid_acc = prompts ? (double)valid / (double)prompts : 0.0;
    printf("creation: %zu prompts, well-formed %.4f, raw sample acc %.4f, judge best-of acc %.4f\n",
           prompts, valid_acc, raw_acc, best_acc);
    if (decode_export_path) printf("decode model exported: %s\n", decode_export_path);

    int pass = (judge_acc >= min_judge) && (best_acc >= min_best) && (best_acc >= raw_acc);
    printf("RESULT: %s (judge %.4f >= %.4f, best-of %.4f >= %.4f, best-of %.4f >= raw %.4f)\n",
           pass ? "PASS" : "FAIL", judge_acc, min_judge, best_acc, min_best, best_acc, raw_acc);
    /* Teardown: the sanitizer gate requires a leak-free exit. */
    lancius_decode_session_destroy(sess);
    lancius_graph_destroy(dec.g);
    lancius_data_iter_destroy(it);
    lancius_dataset_close(ds);
    {
        lancius_ema_t* ema = tr->ema;
        lancius_trainer_destroy(tr);
        lancius_ema_destroy(ema);
    }
    lancius_scheduler_destroy(sch);
    lancius_optimizer_destroy(opt);
    lancius_schedule_destroy(c.fwd_sched);
    lancius_schedule_destroy(c.bwd_sched);
    lancius_training_graph_destroy(c.tg);
    lancius_arena_destroy(c.arena);
    lancius_graph_destroy(c.g);
    lancius_module_destroy(c.mod);
    free(c.tok_buf);
    free(c.pos_buf);
    free(c.mask_buf);
    free(c.ids_buf);
    free(c.label_buf);
    free(train_rows);
    free(eval_rows);
    return pass ? 0 : 1;
}
