/*
 * train_dpo: direct preference optimization on equation pairs.
 *
 * The third trainer-level loop, after SFT and GRPO:
 *
 *   1. SFT on the equation language.
 *   2. Snapshot a frozen reference copy.
 *   3. DPO: each preference pair (chosen = valid equation, rejected =
 *      corrupted) is run through the policy and the reference; the pairwise
 *      loss raises the chosen log-prob relative to the rejected one, with a
 *      KL anchor to the reference.
 *   4. Gate: preference accuracy (does the policy score chosen above
 *      rejected?) must improve and clear a floor.
 *
 * The policy graph processes both members of every pair in one batch
 * (chosen rows first, then rejected) and slices the two halves, so one body
 * serves both and the pairing is explicit in the graph.
 *
 * Usage:
 *   train_dpo [--sft-epochs N] [--dpo-iters N] [--lr L] [--beta B]
 *             [--seed S] [--min-after F]
 */
#include <lancius.h>
#include <lancius/lancius_framework.h>
#include <lancius/lancius_decode.h>
#include <lancius/lancius_sampling.h>
#include <lancius/lancius_losses.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define VOCAB 13
#define SEQ 6
#define DIM 32
#define HID 96
#define PAIRS 8
#define ROWS (2 * PAIRS)
#define HALF (PAIRS * SEQ)
#define NLAYERS 2
#define TOK_PLUS 10
#define TOK_EQ 11
#define TOK_EOS 12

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
    lancius_node* ref_c_in;
    lancius_node* ref_r_in;
    lancius_node* logits;
    lancius_node* loss;
    binding_t binds[64];
    int nbinds;
    int reuse_params;
    double* tok_buf;
    double* pos_buf;
    double* mask_buf;
    double* ids_buf;
    double* ref_c_buf;
    double* ref_r_buf;
    lancius_graph* ref_g;
    lancius_schedule* ref_sched;
    lancius_arena* ref_arena;
    lancius_node* ref_logits;
    double last_loss;
    lancius_rng_t* rng;
} ctx_t;


/* The reference tree mirrors the policy tree exactly (same builder, same
 * order), so copy parameters positionally. Unqualified names are ambiguous
 * across layers, so a name lookup would be wrong even if it found one. */
static int sync_tree(lancius_module_t* dst, lancius_module_t* src) {
    if (dst->nparams != src->nparams || dst->nchildren != src->nchildren) return -1;
    for (size_t i = 0; i < dst->nparams; i++) {
        if (dst->params[i].n != src->params[i].n) return -1;
        memcpy(dst->params[i].data, src->params[i].data, dst->params[i].n * sizeof(double));
    }
    for (size_t c = 0; c < dst->nchildren; c++)
        if (sync_tree(dst->children[c], src->children[c]) != 0) return -1;
    return 0;
}

static void clear_activations(lancius_graph* g);

static lancius_module_t* child_or_create(lancius_module_t* parent, const char* name) {
    for (size_t i = 0; i < parent->nchildren; i++)
        if (strcmp(parent->children[i]->name, name) == 0) return parent->children[i];
    lancius_module_t* m = lancius_module_create(name);
    return m ? lancius_module_add_child(parent, m) : NULL;
}

static lancius_node* add_param_node(ctx_t* c, lancius_module_t* parent, const char* name,
                                    size_t rows, size_t cols, double scale) {
    lancius_param_t* p;
    if (c->reuse_params) {
        p = lancius_module_find_param(parent, name);
        if (!p || p->n != rows * cols) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL; }
    } else {
        p = lancius_module_add_param(parent, name, rows * cols, 1);
        if (!p) return NULL;
        lancius_rng_fill_gauss(c->rng, p->data, rows * cols, scale);
    }
    lancius_node* n = lancius_input(c->g, rows, cols);
    if (!n) return NULL;
    lancius_node_bind_external(n, p->data);
    if (c->nbinds < 64) { c->binds[c->nbinds].node = n; c->binds[c->nbinds].param = p; c->nbinds++; }
    return n;
}

static lancius_node* linear3(ctx_t* c, lancius_module_t* parent, const char* name,
                             lancius_node* x, size_t in_d, size_t out_d, double scale) {
    lancius_node* W = add_param_node(c, parent, name, in_d, out_d, scale);
    if (!W) return NULL;
    lancius_node* xf = lancius_reshape_infer(c->g, x, 2, 0, in_d, 1, 1);
    if (!xf) return NULL;
    lancius_node* y = lancius_matmul(c->g, xf, W);
    if (!y) return NULL;
    return lancius_reshape_infer(c->g, y, 3, 0, SEQ, out_d, 1);
}

static lancius_node* rms3(ctx_t* c, lancius_module_t* parent, const char* name, lancius_node* x) {
    char nm[64];
    snprintf(nm, sizeof(nm), "%s.g", name);
    lancius_param_t* gm;
    if (c->reuse_params) {
        gm = lancius_module_find_param(parent, nm);
        if (!gm || gm->n != DIM) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL; }
    } else {
        gm = lancius_module_add_param(parent, nm, DIM, 1);
        if (!gm) return NULL;
        for (int i = 0; i < DIM; i++) gm->data[i] = 1.0;
    }
    lancius_node* gn = lancius_input(c->g, 1, DIM);
    if (!gn) return NULL;
    lancius_node_bind_external(gn, gm->data);
    if (c->nbinds < 64) { c->binds[c->nbinds].node = gn; c->binds[c->nbinds].param = gm; c->nbinds++; }
    return lancius_rmsnorm(c->g, x, gn);
}

/* rows = ROWS for both modes. dpo: 4-way preference root; else plain CE. */
static int build_model(ctx_t* c, lancius_module_t* mod, int dpo, double beta) {
    c->mod = mod;
    lancius_graph* g = c->g;
    double xscale = sqrt(2.0 / (VOCAB + DIM));
    lancius_node* embW = add_param_node(c, mod, "emb", VOCAB, DIM, xscale);
    lancius_node* posW = add_param_node(c, mod, "pos", SEQ, DIM, xscale);
    lancius_node* tok = lancius_input(g, ROWS, SEQ);
    lancius_node* pos = lancius_input(g, 1, SEQ);
    lancius_node* mask = lancius_input_3d(g, 1, SEQ, SEQ);
    lancius_node* ids = lancius_input(g, ROWS * SEQ, 1);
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
        lancius_module_t* lm = child_or_create(mod, nm);
        if (!lm) return -1;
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
    lancius_module_t* fin = child_or_create(mod, "fin");
    if (!fin) return -1;
    lancius_node* h = rms3(c, fin, "nf", x);
    if (!h) return -1;
    lancius_node* headW = add_param_node(c, fin, "head", DIM, VOCAB, sqrt(2.0 / (DIM + VOCAB)));
    lancius_node* hf = lancius_reshape_infer(g, h, 2, 0, DIM, 1, 1);
    if (!headW || !hf) return -1;
    c->logits = lancius_matmul(g, hf, headW);
    if (!c->logits) return -1;

    if (!dpo) {
        c->loss = lancius_cross_entropy_tokens(g, c->logits, ids, -1.0);
    } else {
        lancius_node* ref_c = lancius_input(g, HALF, VOCAB);
        lancius_node* ref_r = lancius_input(g, HALF, VOCAB);
        if (!ref_c || !ref_r) return -1;
        c->ref_c_in = ref_c;
        c->ref_r_in = ref_r;
        lancius_node_bind_external(ref_c, c->ref_c_buf);
        lancius_node_bind_external(ref_r, c->ref_r_buf);
        /* rows 0..HALF-1 are chosen, HALF..ROWS*SEQ-1 rejected */
        lancius_node* lc = lancius_slice(g, c->logits, 0, 0, HALF);
        lancius_node* lr = lancius_slice(g, c->logits, 0, HALF, HALF);
        lancius_node* idc = lancius_slice(g, ids, 0, 0, HALF);
        lancius_node* idr = lancius_slice(g, ids, 0, HALF, HALF);
        if (!lc || !lr || !idc || !idr) return -1;
        c->loss = lancius_dpo_loss(g, lc, lr, ref_c, ref_r, idc, idr, beta, -1.0);
    }
    if (!c->loss) return -1;
    c->tg = lancius_ir_autodiff(g, c->loss);
    if (!c->tg) return -1;
    c->fwd_sched = lancius_ir_schedule(g);
    c->bwd_sched = lancius_ir_schedule(c->tg->graph);
    return (c->fwd_sched && c->bwd_sched) ? 0 : -1;
}

/* ---------------- data ---------------- */

typedef struct { uint8_t chosen[SEQ]; uint8_t rejected[SEQ]; } pair_t;

static void fill_eq(uint8_t* row, int a, int b, int c) {
    row[0] = (uint8_t)a; row[1] = TOK_PLUS; row[2] = (uint8_t)b;
    row[3] = TOK_EQ; row[4] = (uint8_t)c; row[5] = TOK_EOS;
}

static void gen_pairs(pair_t* pairs, size_t n, uint64_t seed) {
    lancius_rng_t rng;
    lancius_rng_seed(&rng, seed);
    for (size_t i = 0; i < n; i++) {
        int a = (int)(lancius_rng_uniform(&rng) * 5.0);
        int b = (int)(lancius_rng_uniform(&rng) * 5.0);
        int c = a + b;
        int bad = (c + 1 + (int)(lancius_rng_uniform(&rng) * 8.0)) % 10;
        if (bad == c) bad = (bad + 1) % 10;
        fill_eq(pairs[i].chosen, a, b, c);
        fill_eq(pairs[i].rejected, a, b, bad);
    }
}

/* Chosen pairs occupy rows 0..PAIRS-1, rejected rows PAIRS..ROWS-1. */
static void fill_pair_batch(ctx_t* c, const pair_t* pairs, size_t npairs) {
    for (size_t r = 0; r < npairs; r++) {
        for (int half = 0; half < 2; half++) {
            size_t row = half * PAIRS + r;
            const uint8_t* toks = half ? pairs[r].rejected : pairs[r].chosen;
            for (int s = 0; s < SEQ; s++) {
                c->tok_buf[row * SEQ + s] = (double)toks[s];
                c->ids_buf[row * SEQ + s] = (s + 1 < SEQ) ? (double)toks[s + 1] : -1.0;
            }
        }
    }
}

static int sft_step(void* ctx, const void* batch_rows, size_t nrows, lancius_trainer_t* tr, double* loss_out) {
    (void)tr;
    ctx_t* c = (ctx_t*)ctx;
    if (nrows != ROWS) return -2;
    const pair_t* pairs = (const pair_t*)batch_rows;
    for (size_t r = 0; r < nrows; r++) {
        for (int s = 0; s < SEQ; s++) {
            c->tok_buf[r * SEQ + s] = (double)pairs[r].chosen[s];
            c->ids_buf[r * SEQ + s] = (s + 1 < SEQ) ? (double)pairs[r].chosen[s + 1] : -1.0;
        }
    }
    lancius_arena_reset(c->arena);
    lancius_schedule_execute(c->bwd_sched, c->arena);
    if (lancius_get_error() != LANCIUS_ERROR_OK) { lancius_clear_error(); return -3; }
    double loss = c->tg->loss_node && c->tg->loss_node->runtime_data ? c->tg->loss_node->runtime_data[0] : NAN;
    if (!isfinite(loss)) return -5;
    for (int i = 0; i < c->nbinds; i++) {
        lancius_node* gn = c->tg->grad_nodes[c->binds[i].node->id];
        if (!gn || !gn->runtime_data) return -6;
        memcpy(c->binds[i].param->grad, gn->runtime_data, c->binds[i].param->n * sizeof(double));
    }
    *loss_out = loss;
    return 0;
}

static int dpo_step(void* ctx, const void* batch_rows, size_t nrows, lancius_trainer_t* tr, double* loss_out) {
    (void)tr;
    ctx_t* c = (ctx_t*)ctx;
    if (nrows != PAIRS || !c->ref_sched || !c->ref_logits) return -2;
    fill_pair_batch(c, (const pair_t*)batch_rows, nrows);

    lancius_arena_reset(c->ref_arena);
    clear_activations(c->ref_g);
    lancius_clear_error();
    lancius_schedule_execute(c->ref_sched, c->ref_arena);
    if (lancius_get_error() != LANCIUS_ERROR_OK || !c->ref_logits->runtime_data) { lancius_clear_error(); return -7; }
    memcpy(c->ref_c_buf, c->ref_logits->runtime_data, HALF * VOCAB * sizeof(double));
    memcpy(c->ref_r_buf, c->ref_logits->runtime_data + HALF * VOCAB, HALF * VOCAB * sizeof(double));

    lancius_arena_reset(c->arena);
    lancius_schedule_execute(c->bwd_sched, c->arena);
    if (lancius_get_error() != LANCIUS_ERROR_OK) { lancius_clear_error(); return -3; }
    double loss = c->tg->loss_node && c->tg->loss_node->runtime_data ? c->tg->loss_node->runtime_data[0] : NAN;
    if (!isfinite(loss)) return -5;
    c->last_loss = loss;
    for (int i = 0; i < c->nbinds; i++) {
        lancius_node* gn = c->tg->grad_nodes[c->binds[i].node->id];
        if (!gn || !gn->runtime_data) return -6;
        memcpy(c->binds[i].param->grad, gn->runtime_data, c->binds[i].param->n * sizeof(double));
    }
    *loss_out = loss;
    return 0;
}

static void log_cb(void* ctx, long step, double loss, double lr) {
    (void)ctx;
    printf("  step %ld  loss %.4f  lr %.5f\n", step, loss, lr);
}

static void clear_activations(lancius_graph* g) {
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) { n->runtime_data = NULL; n->runtime_data_f32 = NULL; }
    }
}

/* ---------------- decode graph (eval only) ---------------- */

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

/* Preference accuracy: does the policy score the chosen sequence higher? */
static double preference_accuracy(lancius_decode_session* sess, const pair_t* pairs, size_t n) {
    size_t ok = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t ch[SEQ], rj[SEQ];
        for (int s = 0; s < SEQ; s++) { ch[s] = pairs[i].chosen[s]; rj[s] = pairs[i].rejected[s]; }
        double lp_c = 0.0, lp_r = 0.0;
        if (lancius_decode_score_sequence(sess, ch, SEQ, &lp_c) != 0) return -1.0;
        if (lancius_decode_score_sequence(sess, rj, SEQ, &lp_r) != 0) return -1.0;
        if (lp_c > lp_r) ok++;
    }
    return n ? (double)ok / (double)n : 0.0;
}

int main(int argc, char** argv) {
    long sft_epochs = 2, dpo_iters = 20;
    double lr = 0.0005, beta = 0.1, min_after = 0.9;
    uint64_t seed = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--sft-epochs") && i + 1 < argc) sft_epochs = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--dpo-iters") && i + 1 < argc) dpo_iters = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--beta") && i + 1 < argc) beta = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--min-after") && i + 1 < argc) min_after = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            printf("usage: train_dpo [--sft-epochs N] [--dpo-iters N] [--lr L] [--beta B] [--seed S] [--min-after F]\n");
            return 0;
        } else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 2; }
    }
    if (sft_epochs < 0 || dpo_iters < 0 || !(lr > 0.0) || beta <= 0.0) { fprintf(stderr, "bad hyperparams\n"); return 2; }

    ctx_t c;
    memset(&c, 0, sizeof(c));
    lancius_rng_t rng;
    lancius_rng_seed(&rng, seed * 7919 + 13);
    c.rng = &rng;
    c.g = lancius_graph_create();
    lancius_module_t* policy = lancius_module_create("policy");
    c.tok_buf = (double*)calloc(ROWS * SEQ, sizeof(double));
    c.pos_buf = (double*)calloc(SEQ, sizeof(double));
    c.mask_buf = (double*)calloc(SEQ * SEQ, sizeof(double));
    c.ids_buf = (double*)calloc(ROWS * SEQ, sizeof(double));
    if (!c.g || !policy || !c.tok_buf || !c.pos_buf || !c.mask_buf || !c.ids_buf) { fprintf(stderr, "alloc fail\n"); return 1; }
    for (int s = 0; s < SEQ; s++) c.pos_buf[s] = (double)s;
    for (int i = 0; i < SEQ; i++)
        for (int j = 0; j < SEQ; j++)
            c.mask_buf[i * SEQ + j] = (j > i) ? -1e30 : 0.0;
    if (build_model(&c, policy, 0, 0.0) != 0) { fprintf(stderr, "sft build: %s\n", lancius_error_string(lancius_get_error())); return 1; }
    c.arena = lancius_arena_create(256 * 1024 * 1024);
    if (!c.arena) { fprintf(stderr, "arena fail\n"); return 1; }

    /* ---- SFT ---- */
    {
        enum { NSFT = 512 };
        pair_t* rows = (pair_t*)malloc(NSFT * sizeof(pair_t));
        if (!rows) return 1;
        gen_pairs(rows, NSFT, seed * 104729 + 7);
        lancius_dataset_t* ds = lancius_dataset_wrap(rows, NSFT, sizeof(pair_t));
        lancius_data_iter_t* it = lancius_data_iter_create(ds, ROWS, 1, seed, 0);
        lancius_trainer_t* tr = lancius_trainer_create(policy);
        lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_ADAMW);
        lancius_param_t* allp[64];
        size_t nall = 0;
        for (int i = 0; i < c.nbinds; i++) if (c.binds[i].param->trainable) allp[nall++] = c.binds[i].param;
        if (!ds || !it || !tr || !opt || lancius_optimizer_add_group(opt, allp, nall, 1.0, 0.0) != 0) { fprintf(stderr, "sft setup fail\n"); return 1; }
        long spe = (long)((NSFT + ROWS - 1) / ROWS);
        long total = sft_epochs * spe;
        const double sft_lr = 0.003;
        lancius_scheduler_t* sch = lancius_scheduler_create(LANC_SCHED_WARMUP_COSINE, sft_lr, sft_lr * 0.01, total > 0 ? total : 1);
        lancius_scheduler_set_warmup(sch, total / 20 > 0 ? total / 20 : 1);
        tr->opt = opt; tr->sched = sch;
        tr->step_fn = sft_step; tr->step_ctx = &c;
        tr->clip = 1.0;
        tr->log_fn = log_cb; tr->log_every = 200;
        printf("train_dpo: sft epochs=%ld steps=%ld params=%zu\n", sft_epochs, total, lancius_module_num_params(policy));
        if (lancius_trainer_run(tr, it, sft_epochs) < 0) { fprintf(stderr, "sft failed\n"); return 1; }
        printf("sft done\n");
        lancius_trainer_destroy(tr);
        lancius_optimizer_destroy(opt);
        lancius_scheduler_destroy(sch);
        lancius_data_iter_destroy(it);
        lancius_dataset_close(ds);
        free(rows);
    }

    /* ---- reference snapshot + decode session ---- */
    lancius_module_t* ref = lancius_module_create("ref");
    if (!ref) return 1;
    lancius_graph* dg = build_decode(policy);
    if (!dg) { fprintf(stderr, "decode build failed\n"); return 1; }
    lancius_decode_session* sess = lancius_decode_session_create(dg, 0);
    if (!sess) { fprintf(stderr, "decode session failed\n"); return 1; }

    pair_t eval_pairs[64];
    gen_pairs(eval_pairs, 64, seed * 777 + 3);
    double before = preference_accuracy(sess, eval_pairs, 64);
    printf("pre-DPO preference accuracy: %.4f\n", before);

    /* ---- DPO graph (same policy params) ---- */
    ctx_t p;
    memset(&p, 0, sizeof(p));
    p.rng = &rng;
    p.g = lancius_graph_create();
    p.tok_buf = c.tok_buf;
    p.pos_buf = c.pos_buf;
    p.mask_buf = c.mask_buf;
    p.ids_buf = c.ids_buf;
    p.ref_c_buf = (double*)calloc(HALF * VOCAB, sizeof(double));
    p.ref_r_buf = (double*)calloc(HALF * VOCAB, sizeof(double));
    if (!p.g || !p.ref_c_buf || !p.ref_r_buf) { fprintf(stderr, "dpo alloc fail\n"); return 1; }
    p.reuse_params = 1;
    if (build_model(&p, policy, 1, beta) != 0) { fprintf(stderr, "dpo build: %s\n", lancius_error_string(lancius_get_error())); return 1; }
    p.arena = lancius_arena_create(256 * 1024 * 1024);
    if (!p.arena) { fprintf(stderr, "dpo arena fail\n"); return 1; }

    ctx_t rr;
    memset(&rr, 0, sizeof(rr));
    rr.rng = &rng;
    rr.g = lancius_graph_create();
    rr.tok_buf = c.tok_buf;
    rr.pos_buf = c.pos_buf;
    rr.mask_buf = c.mask_buf;
    rr.ids_buf = c.ids_buf;
    if (!rr.g) return 1;
    if (build_model(&rr, ref, 0, 0.0) != 0) { fprintf(stderr, "ref build failed\n"); return 1; }
    if (sync_tree(ref, policy) != 0) { fprintf(stderr, "ref sync failed\n"); return 1; }
    lancius_arena* ref_arena = lancius_arena_create(256 * 1024 * 1024);
    if (!ref_arena) return 1;
    p.ref_g = rr.g;
    p.ref_sched = rr.fwd_sched;
    p.ref_logits = rr.logits;
    p.ref_arena = ref_arena;

    lancius_trainer_t* tr = lancius_trainer_create(policy);
    lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_ADAMW);
    lancius_param_t* allp[64];
    size_t nall = 0;
    for (int i = 0; i < p.nbinds; i++) if (p.binds[i].param->trainable) allp[nall++] = p.binds[i].param;
    if (!tr || !opt || lancius_optimizer_add_group(opt, allp, nall, 1.0, 0.0) != 0) { fprintf(stderr, "dpo trainer setup fail\n"); return 1; }
    long dpo_steps = dpo_iters * 32;
    lancius_scheduler_t* dsch = lancius_scheduler_create(LANC_SCHED_WARMUP_COSINE, lr, lr * 0.005, dpo_steps > 0 ? dpo_steps : 1);
    lancius_scheduler_set_warmup(dsch, dpo_steps / 20 > 0 ? dpo_steps / 20 : 1);
    tr->opt = opt; tr->sched = dsch;
    tr->step_fn = dpo_step; tr->step_ctx = &p;
    tr->clip = 1.0;
    tr->log_fn = log_cb; tr->log_every = 1000000;

    /* ---- DPO loop ---- */
    {
        enum { NPAIR = 256 };
        pair_t* pairs = (pair_t*)malloc(NPAIR * sizeof(pair_t));
        if (!pairs) return 1;
        gen_pairs(pairs, NPAIR, seed * 31337 + 11);
        for (long it = 0; it < dpo_iters; it++) {
            lancius_dataset_t* ds = lancius_dataset_wrap(pairs, NPAIR, sizeof(pair_t));
            lancius_data_iter_t* dit = lancius_data_iter_create(ds, PAIRS, 1, seed + (uint64_t)it + 1, 0);
            if (!ds || !dit) { fprintf(stderr, "dpo dataset fail\n"); return 1; }
            if (lancius_trainer_run(tr, dit, 1) < 0) { fprintf(stderr, "dpo step failed: %s\n", lancius_error_string(lancius_get_error())); return 1; }
            lancius_data_iter_destroy(dit);
            lancius_dataset_close(ds);
        }
        printf("dpo done: %ld iters, last loss %.4f\n", dpo_iters, p.last_loss);
        free(pairs);
    }

    double after = preference_accuracy(sess, eval_pairs, 64);
    printf("post-DPO preference accuracy: %.4f\n", after);
    int pass = (after >= min_after) && (after >= before);
    printf("RESULT: %s (after %.4f >= max(min %.4f, before %.4f))\n",
           pass ? "PASS" : "FAIL", after, min_after, before);

    /* Teardown (sanitizer-clean). */
    lancius_decode_session_destroy(sess);
    lancius_graph_destroy(dg);
    lancius_trainer_destroy(tr);
    lancius_optimizer_destroy(opt);
    lancius_scheduler_destroy(dsch);
    lancius_training_graph_destroy(p.tg);
    lancius_schedule_destroy(p.fwd_sched);
    lancius_schedule_destroy(p.bwd_sched);
    lancius_arena_destroy(p.arena);
    lancius_graph_destroy(p.g);
    free(p.ref_c_buf);
    free(p.ref_r_buf);
    if (rr.tg) lancius_training_graph_destroy(rr.tg);
    if (rr.fwd_sched) lancius_schedule_destroy(rr.fwd_sched);
    if (rr.bwd_sched) lancius_schedule_destroy(rr.bwd_sched);
    lancius_graph_destroy(rr.g);
    lancius_arena_destroy(ref_arena);
    lancius_module_destroy(ref);
    lancius_module_destroy(policy);
    lancius_training_graph_destroy(c.tg);
    lancius_schedule_destroy(c.fwd_sched);
    lancius_schedule_destroy(c.bwd_sched);
    lancius_arena_destroy(c.arena);
    lancius_graph_destroy(c.g);
    free(c.tok_buf);
    free(c.pos_buf);
    free(c.mask_buf);
    free(c.ids_buf);
    return pass ? 0 : 1;
}
