/*
 * train_ppo: proximal policy optimization with a value head and GAE.
 *
 * The last piece of the RL stack: unlike GRPO (group-relative, no critic),
 * PPO learns a value function and uses generalized advantage estimation.
 *
 *   1. SFT on the equation language.
 *   2. Rollout: sample one completion per prompt, run the policy forward to
 *      get per-token log-probs and values, reward the answer with an exact
 *      checker, and compute GAE advantages / returns.
 *   3. Minibatch epochs over the rollout with the clipped surrogate plus a
 *      clipped value loss (KL is not used: the clip is the trust region).
 *   4. Gate: exact match must not regress and must clear a floor.
 *
 * Usage:
 *   train_ppo [--sft-epochs N] [--ppo-iters N] [--epochs-per-rollout N]
 *              [--lr L] [--clip E] [--vf F] [--gamma G] [--lambda L]
 *              [--seed S] [--min-after F]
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
#define BATCH 16
#define NLAYERS 2
#define TOK_PLUS 10
#define TOK_EQ 11
#define TOK_EOS 12
#define MAXROLL 64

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
    lancius_node* old_nll_in;
    lancius_node* old_val_in;
    lancius_node* adv_in;
    lancius_node* ret_in;
    lancius_node* logits;
    lancius_node* value;
    lancius_node* loss;
    binding_t binds[64];
    int nbinds;
    int reuse_params;
    double* tok_buf;
    double* pos_buf;
    double* mask_buf;
    double* ids_buf;
    double* old_nll_buf;
    double* old_val_buf;
    double* adv_buf;
    double* ret_buf;
    lancius_rng_t* rng;
} ctx_t;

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

/* mode 0: SFT (CE root). mode 1: PPO (clipped surrogate + value loss). */
static int build_model(ctx_t* c, lancius_module_t* mod, int ppo, double clip_eps, double vf_coef) {
    c->mod = mod;
    lancius_graph* g = c->g;
    double xscale = sqrt(2.0 / (VOCAB + DIM));
    lancius_node* embW = add_param_node(c, mod, "emb", VOCAB, DIM, xscale);
    lancius_node* posW = add_param_node(c, mod, "pos", SEQ, DIM, xscale);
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

    if (!ppo) {
        c->loss = lancius_cross_entropy_tokens(g, c->logits, ids, -1.0);
    } else {
        lancius_node* old_nll = lancius_input(g, BATCH * SEQ, 1);
        lancius_node* old_val = lancius_input(g, BATCH * SEQ, 1);
        lancius_node* adv = lancius_input(g, BATCH * SEQ, 1);
        lancius_node* ret = lancius_input(g, BATCH * SEQ, 1);
        /* The value head is new in the PPO graph, so it cannot be "reused":
         * create it once if the module does not have it. */
        lancius_param_t* pv = lancius_module_find_param(fin, "value");
        if (!pv) {
            pv = lancius_module_add_param(fin, "value", DIM, 1);
            if (pv) lancius_rng_fill_gauss(c->rng, pv->data, DIM, sqrt(2.0 / (DIM + 1)));
        }
        lancius_node* wv = pv ? lancius_input(g, DIM, 1) : NULL;
        if (wv) {
            lancius_node_bind_external(wv, pv->data);
            if (c->nbinds < 64) { c->binds[c->nbinds].node = wv; c->binds[c->nbinds].param = pv; c->nbinds++; }
        }
        if (!old_nll || !old_val || !adv || !ret || !wv) return -1;
        c->old_nll_in = old_nll; c->old_val_in = old_val; c->adv_in = adv; c->ret_in = ret;
        lancius_node_bind_external(old_nll, c->old_nll_buf);
        lancius_node_bind_external(old_val, c->old_val_buf);
        lancius_node_bind_external(adv, c->adv_buf);
        lancius_node_bind_external(ret, c->ret_buf);
        c->value = lancius_matmul(g, hf, wv);
        if (!c->value) return -1;
        lancius_node* pl = lancius_ppo_loss(g, c->logits, ids, old_nll, adv, clip_eps, -1.0);
        lancius_node* vl = lancius_ppo_value_loss(g, c->value, old_val, ret, clip_eps);
        lancius_node* vf = lancius_const_scalar(g, vf_coef, 2);
        lancius_node* vterm = (vl && vf) ? lancius_mul(g, vl, vf) : NULL;
        c->loss = (pl && vterm) ? lancius_add(g, pl, vterm) : NULL;
    }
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
    double old_nll[SEQ];
    double old_val[SEQ];
    double adv[SEQ];
    double ret[SEQ];
} row_t;

static void fill_eq(uint8_t* row, int a, int b, int c) {
    row[0] = (uint8_t)a; row[1] = TOK_PLUS; row[2] = (uint8_t)b;
    row[3] = TOK_EQ; row[4] = (uint8_t)c; row[5] = TOK_EOS;
}

static void sft_rows(row_t* rows, size_t n, uint64_t seed) {
    lancius_rng_t rng;
    lancius_rng_seed(&rng, seed);
    for (size_t i = 0; i < n; i++) {
        int a = (int)(lancius_rng_uniform(&rng) * 5.0);
        int b = (int)(lancius_rng_uniform(&rng) * 5.0);
        int c = a + b;
        if (lancius_rng_uniform(&rng) < 0.1) c = (c + 3) % 10;
        memset(&rows[i], 0, sizeof(rows[i]));
        fill_eq(rows[i].tok, a, b, c);
    }
}

static void fill_batch(ctx_t* c, const row_t* rows, size_t nrows) {
    for (size_t r = 0; r < nrows; r++) {
        const row_t* row = &rows[r];
        for (int s = 0; s < SEQ; s++) {
            c->tok_buf[r * SEQ + s] = (double)row->tok[s];
            c->ids_buf[r * SEQ + s] = (s + 1 < SEQ) ? (double)row->tok[s + 1] : -1.0;
            if (c->old_nll_buf) c->old_nll_buf[r * SEQ + s] = row->old_nll[s];
            if (c->old_val_buf) c->old_val_buf[r * SEQ + s] = row->old_val[s];
            if (c->adv_buf) c->adv_buf[r * SEQ + s] = row->adv[s];
            if (c->ret_buf) c->ret_buf[r * SEQ + s] = row->ret[s];
        }
    }
}

static int train_step(void* ctx, const void* batch_rows, size_t nrows, lancius_trainer_t* tr, double* loss_out) {
    (void)tr;
    ctx_t* c = (ctx_t*)ctx;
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

static int greedy_correct(lancius_decode_session* sess, int a, int b) {
    if (lancius_decode_session_reset(sess) != 0) return -1;
    uint32_t prompt[4] = {(uint32_t)a, TOK_PLUS, (uint32_t)b, TOK_EQ};
    uint32_t out[SEQ];
    size_t out_len = 0;
    lancius_sampler_t s;
    lancius_sampler_seed(&s, 1);
    lancius_sample_config_t greedy = {0.0, 0, 1.0, 1.0, 0.0, 0.0, 0.0};
    if (lancius_generate(&s, lancius_decode_logits_fn, sess, VOCAB, prompt, 4, 2,
                         &greedy, TOK_EOS, 1, out, SEQ, &out_len) != 0) return -1;
    if (out_len < 5) return 0;
    return out[4] == (uint32_t)(a + b);
}

/* ---------------- rollout + GAE ---------------- */

/* Run the policy forward over the rows currently in the token buffer. */
static int forward_batch(ctx_t* p) {
    lancius_arena_reset(p->arena);
    clear_activations(p->g);
    lancius_clear_error();
    lancius_schedule_execute(p->fwd_sched, p->arena);
    if (lancius_get_error() != LANCIUS_ERROR_OK || !p->logits->runtime_data || !p->value->runtime_data)
        return -1;
    return 0;
}

/* Fill rows[0..n) with sampled sequences plus old log-probs, values, GAE
 * advantages and returns. Returns the number of rows written. */
static int collect_rollout(ctx_t* p, lancius_decode_session* sess, lancius_sampler_t* samp,
                           const lancius_sample_config_t* cfg, row_t* rows, size_t max_rows,
                           double gamma, double lambda) {
    size_t written = 0;
    /* One completion per prompt, padded to full batches. */
    size_t nseq = 0;
    uint8_t seqs[25][SEQ];
    for (int a = 0; a < 5; a++) {
        for (int b = 0; b < 5; b++) {
            uint32_t prompt[4] = {(uint32_t)a, TOK_PLUS, (uint32_t)b, TOK_EQ};
            uint32_t out[SEQ];
            size_t out_len = 0;
            if (lancius_generate(samp, lancius_decode_logits_fn, sess, VOCAB, prompt, 4, 2,
                                 cfg, TOK_EOS, 1, out, SEQ, &out_len) != 0) {
                fprintf(stderr, "rollout generate failed: %s\n", lancius_error_string(lancius_get_error()));
                return -1;
            }
            for (int s = 0; s < SEQ; s++) seqs[nseq][s] = (uint8_t)(s < (int)out_len ? out[s] : TOK_EOS);
            nseq++;
        }
    }
    for (size_t base = 0; base < nseq; base += BATCH) {
        for (size_t r = 0; r < BATCH; r++) {
            size_t src = (base + r < nseq) ? (base + r) : (nseq - 1);
            for (int s = 0; s < SEQ; s++) p->tok_buf[r * SEQ + s] = (double)seqs[src][s];
        }
        if (forward_batch(p) != 0) {
            fprintf(stderr, "rollout forward failed: %s\n", lancius_error_string(lancius_get_error()));
            return -1;
        }
        for (size_t r = 0; r < BATCH && written < max_rows; r++) {
            size_t src = (base + r < nseq) ? (base + r) : (nseq - 1);
            row_t* row = &rows[written++];
            memset(row, 0, sizeof(*row));
            memcpy(row->tok, seqs[src], SEQ);
            double values[SEQ], rewards[SEQ], adv[SEQ], ret[SEQ];
            for (int s = 0; s < SEQ; s++) {
                values[s] = p->value->runtime_data[r * SEQ + s];
                rewards[s] = 0.0;
            }
            for (int s = 0; s + 1 < SEQ; s++) {
                const double* lg = p->logits->runtime_data + (r * SEQ + s) * VOCAB;
                double m = lg[0];
                for (int v = 1; v < VOCAB; v++) if (lg[v] > m) m = lg[v];
                double sum = 0.0;
                for (int v = 0; v < VOCAB; v++) sum += exp(lg[v] - m);
                row->old_nll[s] = -((lg[row->tok[s + 1]] - m) - log(sum));
                row->old_val[s] = values[s];
            }
            int a = row->tok[0], b = row->tok[2];
            rewards[4] = (row->tok[4] == (uint8_t)(a + b)) ? 1.0 : 0.0;
            if (lancius_gae(rewards, values, SEQ - 1, gamma, lambda, adv, ret) != 0) return -1;
            for (int s = 0; s < SEQ - 1; s++) {
                row->adv[s] = adv[s];
                row->ret[s] = ret[s];
            }
            /* The last position has no target: neutralize its value loss. */
            row->old_val[SEQ - 1] = values[SEQ - 1];
            row->ret[SEQ - 1] = values[SEQ - 1];
        }
    }
    /* Standard PPO stabilization: normalize advantages across the rollout
     * (the returns stay unnormalized for the value loss). */
    {
        double m = 0.0, var = 0.0;
        size_t cnt = 0;
        for (size_t r = 0; r < written; r++)
            for (int s = 0; s < SEQ - 1; s++) { m += rows[r].adv[s]; cnt++; }
        if (cnt) {
            m /= (double)cnt;
            for (size_t r = 0; r < written; r++)
                for (int s = 0; s < SEQ - 1; s++) { double d = rows[r].adv[s] - m; var += d * d; }
            var /= (double)cnt;
            double sd = sqrt(var) + 1e-8;
            for (size_t r = 0; r < written; r++)
                for (int s = 0; s < SEQ - 1; s++) rows[r].adv[s] = (rows[r].adv[s] - m) / sd;
        }
    }
    return (int)written;
}

int main(int argc, char** argv) {
    long sft_epochs = 6, ppo_iters = 25, epochs_per_rollout = 4;
    double lr = 0.0001, clip_eps = 0.2, vf_coef = 0.1, gamma = 1.0, lambda = 0.95, min_after = 0.8;
    uint64_t seed = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--sft-epochs") && i + 1 < argc) sft_epochs = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--ppo-iters") && i + 1 < argc) ppo_iters = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--epochs-per-rollout") && i + 1 < argc) epochs_per_rollout = strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--clip") && i + 1 < argc) clip_eps = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--vf") && i + 1 < argc) vf_coef = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--gamma") && i + 1 < argc) gamma = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--lambda") && i + 1 < argc) lambda = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--min-after") && i + 1 < argc) min_after = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            printf("usage: train_ppo [--sft-epochs N] [--ppo-iters N] [--epochs-per-rollout N] [--lr L] [--clip E] [--vf F] [--gamma G] [--lambda L] [--seed S] [--min-after F]\n");
            return 0;
        } else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 2; }
    }
    if (sft_epochs < 0 || ppo_iters < 0 || epochs_per_rollout < 1 || !(lr > 0.0) ||
        !(clip_eps > 0.0) || clip_eps >= 1.0 || vf_coef < 0.0 || gamma < 0.0 || gamma > 1.0 ||
        lambda < 0.0 || lambda > 1.0) {
        fprintf(stderr, "bad hyperparams\n"); return 2;
    }

    ctx_t c;
    memset(&c, 0, sizeof(c));
    lancius_rng_t rng;
    lancius_rng_seed(&rng, seed * 7919 + 13);
    c.rng = &rng;
    c.g = lancius_graph_create();
    lancius_module_t* policy = lancius_module_create("policy");
    c.tok_buf = (double*)calloc(BATCH * SEQ, sizeof(double));
    c.pos_buf = (double*)calloc(SEQ, sizeof(double));
    c.mask_buf = (double*)calloc(SEQ * SEQ, sizeof(double));
    c.ids_buf = (double*)calloc(BATCH * SEQ, sizeof(double));
    if (!c.g || !policy || !c.tok_buf || !c.pos_buf || !c.mask_buf || !c.ids_buf) { fprintf(stderr, "alloc fail\n"); return 1; }
    for (int s = 0; s < SEQ; s++) c.pos_buf[s] = (double)s;
    for (int i = 0; i < SEQ; i++)
        for (int j = 0; j < SEQ; j++)
            c.mask_buf[i * SEQ + j] = (j > i) ? -1e30 : 0.0;
    if (build_model(&c, policy, 0, 0.0, 0.0) != 0) { fprintf(stderr, "sft build: %s\n", lancius_error_string(lancius_get_error())); return 1; }
    c.arena = lancius_arena_create(256 * 1024 * 1024);
    if (!c.arena) { fprintf(stderr, "arena fail\n"); return 1; }

    /* ---- SFT ---- */
    {
        enum { NSFT = 512 };
        row_t* rows = (row_t*)malloc(NSFT * sizeof(row_t));
        if (!rows) return 1;
        sft_rows(rows, NSFT, seed * 104729 + 7);
        lancius_dataset_t* ds = lancius_dataset_wrap(rows, NSFT, sizeof(row_t));
        lancius_data_iter_t* it = lancius_data_iter_create(ds, BATCH, 1, seed, 0);
        lancius_trainer_t* tr = lancius_trainer_create(policy);
        lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_ADAMW);
        lancius_param_t* allp[64];
        size_t nall = 0;
        for (int i = 0; i < c.nbinds; i++) if (c.binds[i].param->trainable) allp[nall++] = c.binds[i].param;
        if (!ds || !it || !tr || !opt || lancius_optimizer_add_group(opt, allp, nall, 1.0, 0.0) != 0) { fprintf(stderr, "sft setup fail\n"); return 1; }
        long spe = (long)((NSFT + BATCH - 1) / BATCH);
        long total = sft_epochs * spe;
        const double sft_lr = 0.003;
        lancius_scheduler_t* sch = lancius_scheduler_create(LANC_SCHED_WARMUP_COSINE, sft_lr, sft_lr * 0.01, total > 0 ? total : 1);
        lancius_scheduler_set_warmup(sch, total / 20 > 0 ? total / 20 : 1);
        tr->opt = opt; tr->sched = sch;
        tr->step_fn = train_step; tr->step_ctx = &c;
        tr->clip = 1.0;
        tr->log_fn = log_cb; tr->log_every = 200;
        printf("train_ppo: sft epochs=%ld steps=%ld params=%zu\n", sft_epochs, total, lancius_module_num_params(policy));
        if (lancius_trainer_run(tr, it, sft_epochs) < 0) { fprintf(stderr, "sft failed\n"); return 1; }
        printf("sft done\n");
        lancius_trainer_destroy(tr);
        lancius_optimizer_destroy(opt);
        lancius_scheduler_destroy(sch);
        lancius_data_iter_destroy(it);
        lancius_dataset_close(ds);
        free(rows);
    }

    /* ---- decode session ---- */
    lancius_graph* dg = build_decode(policy);
    if (!dg) { fprintf(stderr, "decode build failed\n"); return 1; }
    lancius_decode_session* sess = lancius_decode_session_create(dg, 0);
    if (!sess) { fprintf(stderr, "decode session failed\n"); return 1; }

    double before = 0.0;
    {
        size_t ok = 0, total = 0;
        for (int a = 0; a < 5; a++)
            for (int b = 0; b < 5; b++) {
                int r = greedy_correct(sess, a, b);
                if (r > 0) ok++;
                total++;
            }
        before = (double)ok / (double)total;
    }
    printf("pre-PPO exact-match: %.4f\n", before);

    /* ---- PPO graph ---- */
    ctx_t p;
    memset(&p, 0, sizeof(p));
    p.rng = &rng;
    p.g = lancius_graph_create();
    p.tok_buf = c.tok_buf;
    p.pos_buf = c.pos_buf;
    p.mask_buf = c.mask_buf;
    p.ids_buf = c.ids_buf;
    p.old_nll_buf = (double*)calloc(BATCH * SEQ, sizeof(double));
    p.old_val_buf = (double*)calloc(BATCH * SEQ, sizeof(double));
    p.adv_buf = (double*)calloc(BATCH * SEQ, sizeof(double));
    p.ret_buf = (double*)calloc(BATCH * SEQ, sizeof(double));
    if (!p.g || !p.old_nll_buf || !p.old_val_buf || !p.adv_buf || !p.ret_buf) { fprintf(stderr, "ppo alloc fail\n"); return 1; }
    p.reuse_params = 1;
    if (build_model(&p, policy, 1, clip_eps, vf_coef) != 0) { fprintf(stderr, "ppo build: %s\n", lancius_error_string(lancius_get_error())); return 1; }
    p.arena = lancius_arena_create(256 * 1024 * 1024);
    if (!p.arena) { fprintf(stderr, "ppo arena fail\n"); return 1; }

    lancius_trainer_t* tr = lancius_trainer_create(policy);
    lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_ADAMW);
    lancius_param_t* allp[64];
    size_t nall = 0;
    for (int i = 0; i < p.nbinds; i++) if (p.binds[i].param->trainable) allp[nall++] = p.binds[i].param;
    if (!tr || !opt || lancius_optimizer_add_group(opt, allp, nall, 1.0, 0.0) != 0) { fprintf(stderr, "ppo trainer setup fail\n"); return 1; }
    long ppo_steps = ppo_iters * epochs_per_rollout * (long)((25 + BATCH - 1) / BATCH);
    lancius_scheduler_t* psch = lancius_scheduler_create(LANC_SCHED_WARMUP_COSINE, lr, lr * 0.005, ppo_steps > 0 ? ppo_steps : 1);
    lancius_scheduler_set_warmup(psch, ppo_steps / 20 > 0 ? ppo_steps / 20 : 1);
    tr->opt = opt; tr->sched = psch;
    tr->step_fn = train_step; tr->step_ctx = &p;
    tr->clip = 1.0;
    tr->log_fn = log_cb; tr->log_every = 1000000;

    lancius_sampler_t sampler;
    lancius_sampler_seed(&sampler, seed * 1337 + 5);
    lancius_sample_config_t sample_cfg = {1.0, 0, 1.0, 1.0, 0.0, 0.0, 0.0};
    row_t rows[MAXROLL];

    for (long iter = 0; iter < ppo_iters; iter++) {
        int nrows = collect_rollout(&p, sess, &sampler, &sample_cfg, rows, MAXROLL, gamma, lambda);
        if (nrows <= 0 || nrows % BATCH != 0) { fprintf(stderr, "rollout failed (%d)\n", nrows); return 1; }
        lancius_dataset_t* ds = lancius_dataset_wrap(rows, (size_t)nrows, sizeof(row_t));
        lancius_data_iter_t* it = lancius_data_iter_create(ds, BATCH, 1, seed + (uint64_t)iter + 1, 0);
        if (!ds || !it) { fprintf(stderr, "rollout dataset fail\n"); return 1; }
        if (lancius_trainer_run(tr, it, epochs_per_rollout) < 0) { fprintf(stderr, "ppo step failed: %s\n", lancius_error_string(lancius_get_error())); return 1; }
        lancius_data_iter_destroy(it);
        lancius_dataset_close(ds);
        if ((iter + 1) % 5 == 0) printf("  ppo iter %ld  loss %.4f\n", iter + 1, p.tg->loss_node && p.tg->loss_node->runtime_data ? p.tg->loss_node->runtime_data[0] : 0.0);
    }

    double after = 0.0;
    {
        size_t ok = 0, total = 0;
        for (int a = 0; a < 5; a++)
            for (int b = 0; b < 5; b++) {
                int r = greedy_correct(sess, a, b);
                if (r > 0) ok++;
                total++;
            }
        after = (double)ok / (double)total;
    }
    printf("post-PPO exact-match: %.4f\n", after);

    int pass = (after >= min_after) && (after >= before);
    printf("RESULT: %s (after %.4f >= max(min %.4f, before %.4f))\n",
           pass ? "PASS" : "FAIL", after, min_after, before);

    /* Teardown. */
    lancius_decode_session_destroy(sess);
    lancius_graph_destroy(dg);
    lancius_trainer_destroy(tr);
    lancius_optimizer_destroy(opt);
    lancius_scheduler_destroy(psch);
    lancius_training_graph_destroy(p.tg);
    lancius_schedule_destroy(p.fwd_sched);
    lancius_schedule_destroy(p.bwd_sched);
    lancius_arena_destroy(p.arena);
    lancius_graph_destroy(p.g);
    free(p.old_nll_buf);
    free(p.old_val_buf);
    free(p.adv_buf);
    free(p.ret_buf);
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
