/*
 * train_seq_copy: tiny trainable transformer LM trained through the
 * lancius training framework (module params, AdamW + warmup-cosine
 * scheduler, dataset iterator, universal checkpoint).
 *
 * Task: induction/copy. Each row is a random triple repeated twice
 * ([a,b,c,a,b,c], tokens in [0,V)); the model sees positions 0..4 and
 * must predict tokens 1..5 (next-token). Solving position 3->4
 * requires an induction head (attend to the previous occurrence).
 *
 * Architecture (all Lancius-native, fully differentiable):
 *   token emb + pos emb -> [block x2: RMSNorm -> decomposed SDPA
 *   (matmul_batched/softmax primitives) + residual -> RMSNorm ->
 *   GELU MLP + residual] -> RMSNorm -> LM head -> cross-entropy.
 *
 * Usage:
 *   train_seq_copy [--epochs N] [--lr L] [--seed S] [--min-acc F]
 *                  [--export PATH] [--save-ckpt PATH]
 * Exit 0 iff held-out next-token accuracy >= --min-acc.
 */
#include <lancius.h>
#include <lancius/lancius_framework.h>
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
    lancius_node* tgt_in;
    lancius_node* logits;
    binding_t binds[64];
    int nbinds;
    double* tok_buf;    /* [BATCH*SEQIN] */
    double* pos_buf;    /* [SEQIN] */
    double* mask_buf;   /* [SEQIN*SEQIN] */
    double* tgt_buf;    /* [BATCH*SEQIN*VOCAB] */
    lancius_rng_t* rng;
} seqctx_t;

static lancius_node* add_param_node(seqctx_t* c, lancius_module_t* parent, const char* name,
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

static lancius_node* linear3(seqctx_t* c, lancius_module_t* parent, const char* name,
                             lancius_node* x /*[B,S,D]*/, size_t in_d, size_t out_d, double scale) {
    /* reshape [B*S, in] -> matmul -> reshape [B,S,out] */
    lancius_node* W = add_param_node(c, parent, name, in_d, out_d, scale);
    if (!W) return NULL;
    lancius_node* xf = lancius_reshape(c->g, x, 2, BATCH * SEQIN, in_d, 1, 1);
    if (!xf) return NULL;
    lancius_node* y = lancius_matmul(c->g, xf, W);
    if (!y) return NULL;
    return lancius_reshape(c->g, y, 3, BATCH, SEQIN, out_d, 1);
}

static lancius_node* rms3(seqctx_t* c, lancius_module_t* parent, const char* name, lancius_node* x) {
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

static int build_model(seqctx_t* c) {
    lancius_graph* g = c->g;
    double xscale = sqrt(2.0 / (VOCAB + DIM));
    lancius_node* embW = add_param_node(c, c->mod, "emb", VOCAB, DIM, xscale);
    lancius_node* posW = add_param_node(c, c->mod, "pos", SEQIN, DIM, xscale);
    lancius_node* tok = lancius_input(g, BATCH, SEQIN);
    lancius_node* pos = lancius_input(g, 1, SEQIN);
    lancius_node* mask = lancius_input_3d(g, 1, SEQIN, SEQIN);
    lancius_node* tgt = lancius_input(g, BATCH * SEQIN, VOCAB);
    if (!embW || !posW || !tok || !pos || !mask || !tgt) return -1;
    c->tok_in = tok; c->pos_in = pos; c->mask_in = mask; c->tgt_in = tgt;
    lancius_node_bind_external(tok, c->tok_buf);
    lancius_node_bind_external(pos, c->pos_buf);
    lancius_node_bind_external(mask, c->mask_buf);
    lancius_node_bind_external(tgt, c->tgt_buf);
    lancius_node* e1 = lancius_embedding(g, tok, embW);
    lancius_node* e2 = lancius_embedding(g, pos, posW);
    lancius_node* x = lancius_add(g, e1, e2);
    if (!x) return -1;
    double ls = sqrt(2.0 / (DIM + DIM));
    for (int L = 0; L < NLAYERS; L++) {
        char nm[64], nb[64];
        snprintf(nm, sizeof(nm), "L%d", L);
        lancius_module_t* lm = lancius_module_create(nm);
        if (!lm || !lancius_module_add_child(c->mod, lm)) return -1;
        lancius_node* h = rms3(c, lm, "n1", x);
        snprintf(nb, sizeof(nb), "wq");
        lancius_node* q = h ? linear3(c, lm, nb, h, DIM, DIM, ls) : NULL;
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
    lancius_node* loss = lancius_cross_entropy(g, c->logits, tgt);
    if (!loss) return -1;
    c->tg = lancius_ir_autodiff(g, loss);
    if (!c->tg) return -1;
    c->fwd_sched = lancius_ir_schedule(g);
    c->bwd_sched = lancius_ir_schedule(c->tg->graph);
    return (c->fwd_sched && c->bwd_sched) ? 0 : -1;
}

static void fill_batch(seqctx_t* c, const int32_t* rows, size_t nrows) {
    for (size_t r = 0; r < nrows; r++) {
        const int32_t* row = rows + r * SEQLEN;
        for (int s = 0; s < SEQIN; s++) c->tok_buf[r * SEQIN + s] = (double)row[s];
        for (int s = 0; s < SEQIN; s++) {
            double* t = c->tgt_buf + (r * SEQIN + s) * VOCAB;
            memset(t, 0, VOCAB * sizeof(double));
            t[row[s + 1]] = 1.0;
        }
    }
}

static int seq_step(void* ctx, const void* batch_rows, size_t nrows, lancius_trainer_t* tr, double* loss_out) {
    (void)tr;
    seqctx_t* c = (seqctx_t*)ctx;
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

static double eval_accuracy(seqctx_t* c, const int32_t* rows, size_t nrows,
                            int next_only, const int32_t* prompt_row) {
    /* Runs forward graph in batches of BATCH (prompt_row mode: all
     * rows identical to prompt_row window input, compare position
     * SEQIN-1 prediction to prompt_row[SEQIN]). */
    lancius_arena* ar = c->arena;
    size_t correct = 0, total = 0;
    for (size_t base = 0; base < nrows; base += BATCH) {
        size_t nb = nrows - base < BATCH ? nrows - base : BATCH;
        for (size_t r = 0; r < BATCH; r++) {
            const int32_t* row = prompt_row ? prompt_row : rows + (base + (r < nb ? r : nb - 1)) * SEQLEN;
            for (int s = 0; s < SEQIN; s++) c->tok_buf[r * SEQIN + s] = (double)row[s];
        }
        for (uint32_t i = 0; i < c->g->node_count; i++) {
            lancius_node* n = c->g->nodes[i];
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
        }
        lancius_arena_reset(ar);
        lancius_schedule_execute(c->fwd_sched, ar);
        if (lancius_get_error() != LANCIUS_ERROR_OK) { lancius_clear_error(); return -1.0; }
        const double* lg = c->logits->runtime_data;
        if (!lg) return -1.0;
        for (size_t r = 0; r < nb; r++) {
            const int32_t* row = prompt_row ? prompt_row : rows + (base + r) * SEQLEN;
            for (int s = 0; s < SEQIN; s++) {
                if (next_only && s != SEQIN - 1) continue;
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

int main(int argc, char** argv) {
    long epochs = 30;
    double lr = 0.003, min_acc = 0.5;
    uint64_t seed = 1;
    const char* export_path = NULL;
    const char* ckpt_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--epochs") && i + 1 < argc) epochs = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--min-acc") && i + 1 < argc) min_acc = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--export") && i + 1 < argc) export_path = argv[++i];
        else if (!strcmp(argv[i], "--save-ckpt") && i + 1 < argc) ckpt_path = argv[++i];
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            printf("usage: train_seq_copy [--epochs N] [--lr L] [--seed S] [--min-acc F] [--export PATH] [--save-ckpt PATH]\n");
            return 0;
        } else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 2; }
    }
    if (epochs <= 0 || !(lr > 0.0)) { fprintf(stderr, "bad hyperparams\n"); return 2; }

    seqctx_t c;
    memset(&c, 0, sizeof(c));
    lancius_rng_t rng;
    lancius_rng_seed(&rng, seed * 7919 + 13);
    c.rng = &rng;
    c.mod = lancius_module_create("seqcopy");
    c.g = lancius_graph_create();
    c.tok_buf = (double*)calloc(BATCH * SEQIN, sizeof(double));
    c.pos_buf = (double*)calloc(SEQIN, sizeof(double));
    c.mask_buf = (double*)calloc(SEQIN * SEQIN, sizeof(double));
    c.tgt_buf = (double*)calloc(BATCH * SEQIN * VOCAB, sizeof(double));
    if (!c.mod || !c.g || !c.tok_buf || !c.pos_buf || !c.mask_buf || !c.tgt_buf) { fprintf(stderr, "alloc fail\n"); return 1; }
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

    /* dataset: repeating triples, generated in memory */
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
    tr->step_fn = seq_step; tr->step_ctx = &c;
    tr->clip = 1.0;
    tr->log_fn = log_cb; tr->log_every = 200;

    printf("train_seq_copy: epochs=%ld steps=%ld params=%zu\n",
           epochs, total_steps, lancius_module_num_params(c.mod));
    long done = lancius_trainer_run(tr, it, epochs);
    if (done < 0) { fprintf(stderr, "training failed: %s\n", lancius_error_string(lancius_get_error())); return 1; }
    printf("training done: optimizer steps=%ld (trainer step=%ld)\n", done, tr->step);

    if (ckpt_path) {
        if (lancius_trainer_checkpoint_save(tr, ckpt_path) != 0) {
            fprintf(stderr, "checkpoint save failed: %s\n", lancius_error_string(lancius_get_error()));
            return 1;
        }
        printf("checkpoint saved: %s\n", ckpt_path);
    }

    double acc_all = eval_accuracy(&c, eval_rows, NEVAL, 0, NULL);
    double acc_next = eval_accuracy(&c, eval_rows, NEVAL, 1, NULL);
    printf("held-out teacher-forced acc=%.4f  next-token acc=%.4f (chance %.4f)\n",
           acc_all, acc_next, 1.0 / VOCAB);

    /* greedy rollout demo on one eval row: prompt = first 5 tokens */
    {
        int32_t win[SEQIN];
        memcpy(win, eval_rows, SEQIN * sizeof(int32_t));
        int32_t prompt_row[SEQLEN];
        memcpy(prompt_row, win, SEQIN * sizeof(int32_t));
        prompt_row[SEQIN] = eval_rows[SEQIN];
        double* save_tok = (double*)malloc(BATCH * SEQIN * sizeof(double));
        memcpy(save_tok, c.tok_buf, BATCH * SEQIN * sizeof(double));
        /* single-row next-token via eval helper on a 1-row slice */
        double one = eval_accuracy(&c, prompt_row, 1, 1, NULL);
        printf("greedy next-token on eval[0] (prompt %d %d %d %d %d -> %d): %s\n",
               win[0], win[1], win[2], win[3], win[4], eval_rows[SEQIN],
               one >= 0.5 ? "correct" : "wrong");
        memcpy(c.tok_buf, save_tok, BATCH * SEQIN * sizeof(double));
        free(save_tok);
    }

    if (export_path) {
        if (lancius_graph_save_v2(c.g, export_path) != 0) {
            fprintf(stderr, "export failed: %s\n", lancius_error_string(lancius_get_error()));
            return 1;
        }
        printf("exported: %s\n", export_path);
    }

    int pass = (acc_next >= min_acc);
    printf("RESULT: %s (next-token acc %.4f >= %.4f required)\n",
           pass ? "PASS" : "FAIL", acc_next, min_acc);
    return pass ? 0 : 1;
}
