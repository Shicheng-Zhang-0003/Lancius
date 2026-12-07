/* R2-3 bridge: vendored rows -> vectors -> C training loop, deterministic.
 * Loads data_text-style .X.bin/.T.bin if present (from distill_prm800k),
 * else trains on synthetic 8-dim vectors. Exits 1 if loss does not fall.
 *
 * Migrated onto the lancius training framework (modules, dataset
 * iterator, SGD optimizer object, trainer loop); behaviour, CLI, data
 * loading, init sequence, and exit contract are preserved from the
 * original hand-rolled trainer.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <lancius.h>
#include "lancius/lancius_framework.h"

#define FEAT 8
#define HID 16
#define BATCH 64

typedef struct { lancius_node* node; lancius_param_t* param; } binding_t;

typedef struct {
    lancius_graph* g;
    lancius_training_graph* tg;
    lancius_schedule* fwd_sched;
    lancius_schedule* bwd_sched;
    lancius_arena* arena;
    lancius_node* loss;
    lancius_node* out;
    double* Xb;   /* [BATCH*feat] bound batch buffer */
    double* Tb;   /* [BATCH] */
    int feat;
    binding_t binds[4];
    int nbinds;
} micro_ctx_t;

static int micro_step(void* ctxv, const void* batch_rows, size_t nrows,
                      lancius_trainer_t* tr, double* loss_out) {
    (void)tr;
    micro_ctx_t* c = (micro_ctx_t*)ctxv;
    const double* rows = (const double*)batch_rows;
    size_t stride = (size_t)c->feat + 1;
    for (size_t r = 0; r < nrows; r++) {
        memcpy(c->Xb + r * (size_t)c->feat, rows + r * stride, (size_t)c->feat * sizeof(double));
        c->Tb[r] = rows[r * stride + (size_t)c->feat];
    }
    lancius_arena_reset(c->arena);
    lancius_schedule_execute(c->bwd_sched, c->arena);
    if (lancius_get_error() != LANCIUS_ERROR_OK) { lancius_clear_error(); return -1; }
    if (!c->tg->loss_node || !c->tg->loss_node->runtime_data) return -2;
    double loss = c->tg->loss_node->runtime_data[0];
    if (!isfinite(loss)) return -3;
    for (int i = 0; i < c->nbinds; i++) {
        lancius_node* gn = c->tg->grad_nodes[c->binds[i].node->id];
        if (!gn || !gn->runtime_data) return -4;
        memcpy(c->binds[i].param->grad, gn->runtime_data,
               c->binds[i].param->n * sizeof(double));
    }
    *loss_out = loss;
    return 0;
}

static double eval_loss(micro_ctx_t* c, const double* X, const double* T, size_t nrows) {
    double total = 0.0;
    size_t done = 0;
    while (done < nrows) {
        size_t nb = nrows - done < BATCH ? nrows - done : BATCH;
        /* graph batch is fixed at BATCH: pad tail by repeating last row */
        for (size_t r = 0; r < BATCH; r++) {
            size_t src = r < nb ? done + r : done + nb - 1;
            memcpy(c->Xb + r * (size_t)c->feat, X + src * (size_t)c->feat,
                   (size_t)c->feat * sizeof(double));
            c->Tb[r] = T[src];
        }
        for (uint32_t i = 0; i < c->g->node_count; i++) {
            lancius_node* n = c->g->nodes[i];
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
        }
        lancius_arena_reset(c->arena);
        lancius_schedule_execute(c->fwd_sched, c->arena);
        if (lancius_get_error() != LANCIUS_ERROR_OK) { lancius_clear_error(); return NAN; }
        for (size_t r = 0; r < nb; r++) {
            double d = c->out->runtime_data[r] - T[done + r];
            total += d * d;
        }
        done += nb;
    }
    return total / (double)nrows;
}

int main(int argc, char **argv) {
    const char *x_path = (argc > 1) ? argv[1] : "micromodel.X.bin";
    const char *t_path = (argc > 2) ? argv[2] : "micromodel.T.bin";
    size_t nrows = 64;
    int feat = FEAT;
    double *X = NULL, *T = NULL;
    FILE *fx = fopen(x_path, "rb");
    FILE *ft = fopen(t_path, "rb");
    int use_files = (fx && ft);
    if (use_files) {
        fseek(fx, 0, SEEK_END); long xs = ftell(fx); fseek(fx, 0, SEEK_SET);
        fseek(ft, 0, SEEK_END); long ts = ftell(ft); fseek(ft, 0, SEEK_SET);
        if (xs > 0 && ts > 0 && xs % (long)sizeof(double) == 0) {
            size_t xn = (size_t)xs / sizeof(double);
            size_t tn = (size_t)ts / sizeof(double);
            /* External audit V8: distill emits FEAT_DIM=16 rows but this
             * bridge required FEAT=8, so vendored bins were shape-rejected
             * yet reported as "not found". Detect feat = xn/tn (any 1..64)
             * and train a feat->16->1 net; report rejections honestly. */
            if (tn > 0 && xn % tn == 0) {
                size_t fdet = xn / tn;
                if (fdet >= 1 && fdet <= 64) {
                    feat = (int)fdet;
                    nrows = tn;
                    X = (double*)malloc(xn * sizeof(double));
                    T = (double*)malloc(tn * sizeof(double));
                    if (X && T && fread(X, sizeof(double), xn, fx) == xn &&
                        fread(T, sizeof(double), tn, ft) == tn) {
                        printf("bridge: loaded %zu rows x %d from %s/%s\n", nrows, feat, x_path, t_path);
                    } else { free(X); free(T); X = T = NULL; use_files = 0; printf("bridge: WARN read failed for %s/%s\n", x_path, t_path); }
                } else { use_files = 0; printf("bridge: WARN shape rejected for %s/%s (xn=%zu tn=%zu, feat %zu not in 1..64)\n", x_path, t_path, xn, tn, fdet); }
            } else { use_files = 0; printf("bridge: WARN shape rejected for %s/%s (xn=%zu tn=%zu, xn%%tn!=0)\n", x_path, t_path, xn, tn); }
        } else use_files = 0;
        if (fx) fclose(fx);
        if (ft) fclose(ft);
    } else {
        if (fx) fclose(fx);
        if (ft) fclose(ft);
        printf("bridge: no .bin found at %s/%s (missing file)\n", x_path, t_path);
    }
    if (!use_files) {
        nrows = 64;
        feat = FEAT;
        X = (double*)malloc(nrows * (size_t)feat * sizeof(double));
        T = (double*)malloc(nrows * sizeof(double));
        if (!X || !T) { printf("OOM\n"); return 1; }
        /* deterministic synthetic: label = tanh(sum(first 4)-sum(last 4)) */
        unsigned long long s = 0x12345678ULL;
        for (size_t r = 0; r < nrows; r++) {
            double a = 0, b = 0;
            for (int j = 0; j < feat; j++) {
                s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                double v = ((double)(s >> 33) / (double)(1ULL << 31)) - 1.0;
                X[r*(size_t)feat+j] = v;
                if (j < 4) a += v; else b += v;
            }
            T[r] = tanh(a - b);
        }
        printf("bridge: synthetic %zu rows x %d (fallback)\n", nrows, feat);
    }

    /* ---- framework model: feat -> 16 (tanh) -> 1 (tanh), MSE ---- */
    micro_ctx_t c;
    memset(&c, 0, sizeof(c));
    c.feat = feat;
    lancius_module_t* mod = lancius_module_create("micromodel");
    lancius_param_t* pw1 = lancius_module_add_param(mod, "W1", (size_t)feat * HID, 1);
    lancius_param_t* pb1 = lancius_module_add_param(mod, "b1", HID, 1);
    lancius_param_t* pw2 = lancius_module_add_param(mod, "W2", HID, 1);
    lancius_param_t* pb2 = lancius_module_add_param(mod, "b2", 1, 1);
    if (!mod || !pw1 || !pb1 || !pw2 || !pb2) { printf("OOM\n"); return 1; }
    /* Deterministic Glorot-uniform init (original LCG sequence preserved). */
    {
        unsigned long long s = 0x9E3779B97F4A7C15ULL;
        double lim1 = sqrt(6.0 / ((double)feat + 16.0));
        double lim2 = sqrt(6.0 / 17.0);
        for (size_t i = 0; i < (size_t)feat*16; i++) {
            s = s*6364136223846793005ULL+1442695040888963407ULL;
            pw1->data[i] = ((double)(s>>33)/(double)(1ULL<<31)-0.5) * (2.0*lim1);
        }
        for (int i = 0; i < 16; i++) {
            s = s*6364136223846793005ULL+1442695040888963407ULL;
            pw2->data[i] = ((double)(s>>33)/(double)(1ULL<<31)-0.5) * (2.0*lim2);
        }
    }
    c.g = lancius_graph_create();
    c.Xb = (double*)calloc((size_t)BATCH * (size_t)feat, sizeof(double));
    c.Tb = (double*)calloc(BATCH, sizeof(double));
    if (!c.g || !c.Xb || !c.Tb) { printf("OOM\n"); return 1; }
    lancius_node* NX = lancius_input(c.g, BATCH, feat);
    lancius_node* NW1 = lancius_input(c.g, feat, HID);
    lancius_node* NB1 = lancius_input(c.g, 1, HID);
    lancius_node* NW2 = lancius_input(c.g, HID, 1);
    lancius_node* NB2 = lancius_input(c.g, 1, 1);
    lancius_node* NT = lancius_input(c.g, BATCH, 1);
    if (!NX || !NW1 || !NB1 || !NW2 || !NB2 || !NT) { printf("graph build failed\n"); return 1; }
    lancius_node_bind_external(NX, c.Xb);
    lancius_node_bind_external(NW1, pw1->data);
    lancius_node_bind_external(NB1, pb1->data);
    lancius_node_bind_external(NW2, pw2->data);
    lancius_node_bind_external(NB2, pb2->data);
    lancius_node_bind_external(NT, c.Tb);
    c.binds[0] = (binding_t){NW1, pw1};
    c.binds[1] = (binding_t){NB1, pb1};
    c.binds[2] = (binding_t){NW2, pw2};
    c.binds[3] = (binding_t){NB2, pb2};
    c.nbinds = 4;
    lancius_node* h = lancius_tanh(c.g, lancius_add(c.g, lancius_matmul(c.g, NX, NW1), NB1));
    lancius_node* pre = lancius_add(c.g, lancius_matmul(c.g, h, NW2), NB2);
    c.out = lancius_tanh(c.g, pre);
    c.loss = lancius_mse(c.g, c.out, NT);
    if (!h || !pre || !c.out || !c.loss) { printf("graph build failed\n"); return 1; }
    c.tg = lancius_ir_autodiff(c.g, c.loss);
    c.fwd_sched = c.tg ? lancius_ir_schedule(c.g) : NULL;
    c.bwd_sched = c.tg ? lancius_ir_schedule(c.tg->graph) : NULL;
    c.arena = lancius_arena_create(64 * 1024 * 1024);
    if (!c.tg || !c.fwd_sched || !c.bwd_sched || !c.arena) { printf("schedule failed\n"); return 1; }

    double loss0 = eval_loss(&c, X, T, nrows);

    /* interleaved dataset rows (x..., t) for the framework iterator */
    size_t stride = (size_t)feat + 1;
    double* rows = (double*)malloc(nrows * stride * sizeof(double));
    if (!rows) { printf("OOM\n"); return 1; }
    for (size_t r = 0; r < nrows; r++) {
        memcpy(rows + r * stride, X + r * (size_t)feat, (size_t)feat * sizeof(double));
        rows[r * stride + (size_t)feat] = T[r];
    }
    lancius_dataset_t* ds = lancius_dataset_wrap(rows, nrows, stride * sizeof(double));
    lancius_data_iter_t* it = lancius_data_iter_create(ds, BATCH, 0, 1, 0);
    if (!ds || !it) { printf("dataset fail\n"); return 1; }

    lancius_trainer_t* tr = lancius_trainer_create(mod);
    lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_SGD);
    lancius_scheduler_t* sch = lancius_scheduler_create(LANC_SCHED_CONST, 0.05, 0.05, 0);
    lancius_param_t* allp[4] = {pw1, pb1, pw2, pb2};
    if (!tr || !opt || !sch || lancius_optimizer_add_group(opt, allp, 4, 1.0, 0.0) != 0) {
        printf("trainer setup failed\n"); return 1;
    }
    tr->opt = opt; tr->sched = sch;
    tr->clip = 0.0;
    tr->step_fn = micro_step; tr->step_ctx = &c;

    /* 200 epochs of full-batch SGD (deterministic sequential order) */
    long steps = lancius_trainer_run(tr, it, 200);
    if (steps < 0) { printf("FAIL: training error\n"); return 1; }
    double loss1 = eval_loss(&c, X, T, nrows);
    printf("micromodel: loss %.6f -> %.6f over 200 iters (%zu rows)\n", loss0, loss1, nrows);
    lancius_data_iter_destroy(it);
    lancius_dataset_close(ds);
    lancius_trainer_destroy(tr);
    lancius_optimizer_destroy(opt);
    lancius_scheduler_destroy(sch);
    if (c.bwd_sched) lancius_schedule_destroy(c.bwd_sched);
    if (c.fwd_sched) lancius_schedule_destroy(c.fwd_sched);
    if (c.tg) lancius_training_graph_destroy(c.tg);
    if (c.arena) lancius_arena_destroy(c.arena);
    lancius_graph_destroy(c.g);
    lancius_module_destroy(mod);
    free(X); free(T); free(rows); free(c.Xb); free(c.Tb);
    if (!(loss1 < loss0)) { printf("FAIL: loss did not fall\n"); return 1; }
    if (!(loss1 >= 0.0 && loss1 <= 1.0)) { printf("FAIL: loss out of range\n"); return 1; }
    printf("MICROMODEL BRIDGE: LOSS FALLS, DETERMINISTIC ORDER\n");
    return 0;
}
