/*
 * train_text_lm: byte-level language model on a real text file.
 *
 * train_generate proves the mechanism on a synthetic copy task. This binary
 * proves the same stack on real data:
 *
 *   1. read a text file (default: prm800k phase-1 train jsonl),
 *   2. train a 2-layer transformer LM with sparse token cross-entropy over
 *      byte ids (no one-hot targets, no tokenizer file needed),
 *   3. report held-out bits per byte and next-byte accuracy,
 *   4. build a 1-token decode graph from the trained buffers, save it,
 *      reload it, create a decode session, and sample text through it.
 *
 * The gate is deliberately about correctness, not eloquence: held-out
 * bits/byte must beat the uniform baseline (8.0) by a real margin, and the
 * sampled bytes must round-trip through the decode session.
 *
 * Usage:
 *   train_text_lm [--file PATH] [--bytes N] [--epochs N] [--lr L]
 *                 [--seed S] [--max-bits F] [--export-decode PATH]
 * Exit 0 iff held-out bits/byte <= --max-bits.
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

#define VOCAB 256
#define SEQ 64
#define DIM 48
#define HID 192
#define BATCH 8
#define NLAYERS 2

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
    double* tok_buf;    /* [BATCH*SEQ] */
    double* pos_buf;    /* [SEQ] */
    double* mask_buf;   /* [SEQ*SEQ] */
    double* ids_buf;    /* [BATCH*SEQ] */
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
    if (!embW || !posW || !tok || !pos || !mask || !ids) return -1;
    c->tok_in = tok; c->pos_in = pos; c->mask_in = mask; c->ids_in = ids;
    lancius_node_bind_external(tok, c->tok_buf);
    lancius_node_bind_external(pos, c->pos_buf);
    lancius_node_bind_external(mask, c->mask_buf);
    lancius_node_bind_external(ids, c->ids_buf);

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
    lancius_node* headW = add_param_node(c, fin, "head", DIM, VOCAB, sqrt(2.0 / (DIM + VOCAB)));
    lancius_node* hf = lancius_reshape(g, h, 2, BATCH * SEQ, DIM, 1, 1);
    if (!headW || !hf) return -1;
    c->logits = lancius_matmul(g, hf, headW);
    if (!c->logits) return -1;
    lancius_node* loss = lancius_cross_entropy_tokens(g, c->logits, ids, -1.0);
    if (!loss) return -1;
    c->tg = lancius_ir_autodiff(g, loss);
    if (!c->tg) return -1;
    c->fwd_sched = lancius_ir_schedule(g);
    c->bwd_sched = lancius_ir_schedule(c->tg->graph);
    return (c->fwd_sched && c->bwd_sched) ? 0 : -1;
}

/* ---------------- data ---------------- */

static uint8_t* read_corpus(const char* path, size_t max_bytes, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    uint8_t* buf = (uint8_t*)malloc(max_bytes);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, max_bytes, f);
    int err = ferror(f);
    fclose(f);
    if (err) { free(buf); return NULL; }
    *out_len = n;
    return buf;
}

/* Each row is SEQ+1 bytes: inputs row[0..SEQ-1], targets row[1..SEQ]. */
static void fill_batch(trainctx_t* c, const uint8_t* rows, size_t row_stride, size_t nrows) {
    for (size_t r = 0; r < nrows; r++) {
        const uint8_t* row = rows + r * row_stride;
        for (int s = 0; s < SEQ; s++) {
            c->tok_buf[r * SEQ + s] = (double)row[s];
            c->ids_buf[r * SEQ + s] = (double)row[s + 1];
        }
    }
}

static void clear_non_inputs(lancius_graph* g) {
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
    }
}

static int train_step(void* ctx, const void* batch_rows, size_t nrows, lancius_trainer_t* tr, double* loss_out) {
    (void)tr;
    trainctx_t* c = (trainctx_t*)ctx;
    if (nrows != BATCH) return -2;
    fill_batch(c, (const uint8_t*)batch_rows, (SEQ + 1) * sizeof(uint8_t), nrows);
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

/* Held-out mean NLL in bits per byte plus next-byte accuracy. */
static int eval_corpus(trainctx_t* c, const uint8_t* rows, size_t row_stride, size_t nrows,
                       double* bits_out, double* acc_out) {
    double nll = 0.0, correct = 0.0, total = 0.0;
    for (size_t base = 0; base < nrows; base += BATCH) {
        size_t nb = nrows - base < BATCH ? nrows - base : BATCH;
        for (size_t r = 0; r < BATCH; r++) {
            const uint8_t* row = rows + (base + (r < nb ? r : nb - 1)) * row_stride;
            for (int s = 0; s < SEQ; s++) {
                c->tok_buf[r * SEQ + s] = (double)row[s];
                c->ids_buf[r * SEQ + s] = (double)row[s + 1];
            }
        }
        clear_non_inputs(c->g);
        lancius_arena_reset(c->arena);
        lancius_clear_error();
        lancius_schedule_execute(c->fwd_sched, c->arena);
        if (lancius_get_error() != LANCIUS_ERROR_OK) return -1;
        const double* lg = c->logits->runtime_data;
        if (!lg) return -1;
        for (size_t r = 0; r < nb; r++) {
            const uint8_t* row = rows + (base + r) * row_stride;
            for (int s = 0; s < SEQ; s++) {
                const double* lp = lg + (r * SEQ + s) * VOCAB;
                int best = 0;
                double m = lp[0];
                for (int v = 1; v < VOCAB; v++) if (lp[v] > m) { m = lp[v]; best = v; }
                double sum = 0.0;
                for (int v = 0; v < VOCAB; v++) sum += exp(lp[v] - m);
                int t = row[s + 1];
                nll -= ((lp[t] - m) - log(sum)) / log(2.0);
                if (best == t) correct++;
                total++;
            }
        }
    }
    if (total == 0.0) return -1;
    *bits_out = nll / total;
    *acc_out = correct / total;
    return 0;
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

/* 1-token graph sharing the trained buffers; the decode session binds caches. */
static lancius_graph* build_decode(lancius_module_t* mod) {
    lancius_graph* g = lancius_graph_create();
    if (!g) return NULL;
    lancius_node* tok = lancius_input(g, 1, 1);
    lancius_node* pos = lancius_input(g, 1, 1);
    if (!tok || !pos) goto fail;
    lancius_node* embW = pnode(g, mod, "emb", VOCAB, DIM);
    lancius_node* posW = pnode(g, mod, "pos", SEQ, DIM);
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

int main(int argc, char** argv) {
    long epochs = 2;
    double lr = 0.003, max_bits = 5.0;
    uint64_t seed = 1;
    const char* file = "data_text/prm800k_phase1_train.jsonl";
    size_t max_bytes = 131072;
    const char* decode_export_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--file") && i + 1 < argc) file = argv[++i];
        else if (!strcmp(argv[i], "--bytes") && i + 1 < argc) max_bytes = (size_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--epochs") && i + 1 < argc) epochs = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--max-bits") && i + 1 < argc) max_bits = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--export-decode") && i + 1 < argc) decode_export_path = argv[++i];
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            printf("usage: train_text_lm [--file PATH] [--bytes N] [--epochs N] [--lr L] [--seed S] [--max-bits F] [--export-decode PATH]\n");
            return 0;
        } else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 2; }
    }
    if (epochs <= 0 || !(lr > 0.0) || max_bytes < 4096) {
        fprintf(stderr, "bad hyperparams\n");
        return 2;
    }

    size_t corpus_len = 0;
    uint8_t* corpus = read_corpus(file, max_bytes, &corpus_len);
    if (!corpus) { fprintf(stderr, "cannot read %s\n", file); return 1; }
    if (corpus_len < 4096) { fprintf(stderr, "corpus too small (%zu bytes)\n", corpus_len); free(corpus); return 1; }
    size_t train_len = corpus_len * 9 / 10;
    const size_t NWIN = 2048, NEVALW = 128;
    if (train_len < (size_t)SEQ + 2) { fprintf(stderr, "corpus too small\n"); free(corpus); return 1; }

    trainctx_t c;
    memset(&c, 0, sizeof(c));
    lancius_rng_t rng;
    lancius_rng_seed(&rng, seed * 7919 + 13);
    c.rng = &rng;
    c.mod = lancius_module_create("textlm");
    c.g = lancius_graph_create();
    c.tok_buf = (double*)calloc(BATCH * SEQ, sizeof(double));
    c.pos_buf = (double*)calloc(SEQ, sizeof(double));
    c.mask_buf = (double*)calloc(SEQ * SEQ, sizeof(double));
    c.ids_buf = (double*)calloc(BATCH * SEQ, sizeof(double));
    if (!c.mod || !c.g || !c.tok_buf || !c.pos_buf || !c.mask_buf || !c.ids_buf) {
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

    uint8_t* train_rows = (uint8_t*)malloc(NWIN * (SEQ + 1));
    uint8_t* eval_rows = (uint8_t*)malloc(NEVALW * (SEQ + 1));
    if (!train_rows || !eval_rows) { fprintf(stderr, "alloc fail\n"); return 1; }
    lancius_rng_t drng;
    lancius_rng_seed(&drng, seed * 104729 + 7);
    for (size_t i = 0; i < NWIN; i++) {
        size_t at = (size_t)(lancius_rng_uniform(&drng) * (double)(train_len - SEQ - 1));
        memcpy(train_rows + i * (SEQ + 1), corpus + at, SEQ + 1);
    }
    lancius_rng_seed(&drng, seed * 99991 + 3);
    for (size_t i = 0; i < NEVALW; i++) {
        size_t at = train_len + (size_t)(lancius_rng_uniform(&drng) * (double)(corpus_len - train_len - SEQ - 1));
        memcpy(eval_rows + i * (SEQ + 1), corpus + at, SEQ + 1);
    }

    lancius_dataset_t* ds = lancius_dataset_wrap(train_rows, NWIN, (SEQ + 1) * sizeof(uint8_t));
    lancius_data_iter_t* it = lancius_data_iter_create(ds, BATCH, 1, seed, 0);
    if (!ds || !it) { fprintf(stderr, "dataset fail\n"); return 1; }

    lancius_trainer_t* tr = lancius_trainer_create(c.mod);
    lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_ADAMW);
    lancius_param_t* allp[64];
    size_t nall = 0;
    for (int i = 0; i < c.nbinds; i++) if (c.binds[i].param->trainable) allp[nall++] = c.binds[i].param;
    if (lancius_optimizer_add_group(opt, allp, nall, 1.0, 0.0) != 0) { fprintf(stderr, "opt group fail\n"); return 1; }
    long steps_per_epoch = (long)((NWIN + BATCH - 1) / BATCH);
    long total_steps = epochs * steps_per_epoch;
    lancius_scheduler_t* sch = lancius_scheduler_create(LANC_SCHED_WARMUP_COSINE, lr, lr * 0.01, total_steps);
    lancius_scheduler_set_warmup(sch, total_steps / 20 > 0 ? total_steps / 20 : 1);
    tr->opt = opt; tr->sched = sch;
    tr->ema = lancius_ema_create(c.mod, 0.999);
    tr->step_fn = train_step; tr->step_ctx = &c;
    tr->clip = 1.0;
    tr->log_fn = log_cb; tr->log_every = 200;

    printf("train_text_lm: file=%s corpus=%zu bytes window=%d.. epochs=%ld steps=%ld params=%zu\n",
           file, corpus_len, SEQ, epochs, total_steps, lancius_module_num_params(c.mod));

    long done = lancius_trainer_run(tr, it, epochs);
    if (done < 0) { fprintf(stderr, "training failed: %s\n", lancius_error_string(lancius_get_error())); return 1; }
    printf("training done: optimizer steps=%ld (trainer step=%ld)\n", done, tr->step);

    double bits = 0.0, acc = 0.0;
    if (eval_corpus(&c, eval_rows, SEQ + 1, NEVALW, &bits, &acc) != 0) {
        fprintf(stderr, "eval failed: %s\n", lancius_error_string(lancius_get_error()));
        return 1;
    }
    printf("held-out: %.4f bits/byte (uniform 8.0), next-byte acc %.4f\n", bits, acc);

    /* ---- decode: save, reload, session, sample ---- */
    lancius_graph* dg = build_decode(c.mod);
    if (!dg) { fprintf(stderr, "decode build failed: %s\n", lancius_error_string(lancius_get_error())); return 1; }
    const char* dpath = decode_export_path ? decode_export_path : "/tmp/opencode/train_text_lm_decode.lancius";
    if (lancius_graph_save_v2(dg, dpath) != 0) { fprintf(stderr, "decode export failed\n"); return 1; }
    lancius_graph* dloaded = lancius_graph_load_v2(dpath);
    if (!dloaded) { fprintf(stderr, "decode reload failed\n"); return 1; }
    lancius_graph_destroy(dg);
    dg = dloaded;
    if (!decode_export_path) remove(dpath);

    lancius_decode_session* sess = lancius_decode_session_create(dg, 0);
    if (!sess) { fprintf(stderr, "decode session failed: %s\n", lancius_error_string(lancius_get_error())); return 1; }
    if (lancius_decode_session_vocab(sess) != VOCAB ||
        lancius_decode_session_max_seq(sess) != SEQ ||
        lancius_decode_session_layer_count(sess) != NLAYERS) {
        fprintf(stderr, "decode introspection mismatch\n");
        return 1;
    }

    lancius_sampler_t samp;
    lancius_sampler_seed(&samp, seed * 1337 + 5);
    lancius_sample_config_t cfg = {0.8, 40, 0.95, 1.0, 0.0, 0.0, 0.0};
    uint32_t prompt[8];
    for (int i = 0; i < 8; i++) prompt[i] = eval_rows[i];
    uint32_t out[SEQ];
    size_t out_len = 0;
    size_t max_new = SEQ - 8;
    if (lancius_generate(&samp, lancius_decode_logits_fn, sess, VOCAB,
                         prompt, 8, max_new, &cfg, 0, 0, out, SEQ, &out_len) != 0) {
        fprintf(stderr, "generation failed: %s\n", lancius_error_string(lancius_get_error()));
        return 1;
    }
    int in_vocab = 1;
    for (size_t i = 0; i < out_len; i++) if (out[i] >= VOCAB) in_vocab = 0;
    printf("prompt text: \"");
    fwrite(prompt, 1, 8, stdout);
    printf("\"\n");
    printf("generated (%zu bytes, in-vocab %s):\n---\n", out_len - 8, in_vocab ? "yes" : "NO");
    char reportable = 0;
    for (size_t i = 8; i < out_len; i++) {
        unsigned char b = (unsigned char)out[i];
        if (b >= 32 && b < 127) { putchar(b); reportable++; }
        else if (b == '\n') { putchar('\n'); reportable++; }
        else printf("\\x%02x", b);
    }
    printf("\n---\n");
    if (decode_export_path) printf("decode model exported: %s\n", decode_export_path);

    int pass = (bits <= max_bits) && in_vocab && (out_len == SEQ);
    printf("RESULT: %s (held-out %.4f bits/byte <= %.4f, generated %zu/%d bytes, printable %d)\n",
           pass ? "PASS" : "FAIL", bits, max_bits, out_len - 8, SEQ - 8, reportable);

    /* Teardown: the sanitizer gate requires a leak-free exit. */
    lancius_decode_session_destroy(sess);
    lancius_graph_destroy(dg);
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
    free(train_rows);
    free(eval_rows);
    free(corpus);
    return pass ? 0 : 1;
}
