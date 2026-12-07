/**
 * @file alu_verify_inprocess.c
 * @brief In-process ALU verification bridge for 2M4 / 1I8.
 *
 * Loads the 64-ALU ensemble used by the 2M4 combined system:
 *
 *     generation_2/2M/2M4/models/alu_<family>_clone<1..8>.lancius
 *
 * with automatic fallbacks so the same bridge also works against the raw
 * 1I8 outputs and the base I7 model tree:
 *
 *     <dir>/alu_<fam>_clone<N>.lancius      (64 files, preferred)
 *     <dir>/<fam>/alu_<fam>_graph3d.lancius (1I8 family output)
 *     <dir>/alu_<fam>_graph3d.lancius
 *     <dir>/alu_<fam>.lancius               (base I7 / 2M3 tree)
 *
 * Every clone is loaded as an independent graph, schedule and scratch
 * buffer.  That is deliberate: the 2M4 combined model is specified as
 * 64 ALUs (8 families x 8 clones), not 8 ALUs reused 8 times.  It also
 * makes cleanup trivially correct (one owner per allocation) - the previous
 * version shared one graph across all 8 clone slots and then freed it 8
 * times, which segfaulted on shutdown.
 *
 * API:
 *   lancius_verify_init(models_dir)              -> 0 on success
 *   lancius_verify_one(fam, clone, feat, dim,
 *                      *verdict, *confidence)    -> 0 on success
 *   lancius_verify_ensemble(fam, feat, dim,
 *                           *median, verdicts[8],
 *                           *confidence)          -> 0 on success
 *   lancius_verify_counts(*families, *clones)
 *   lancius_verify_family_index(name)            -> 0..7 or -1
 *   lancius_verify_family_name(index)            -> const char *
 *   lancius_verify_model_path(fam, clone, buf, n)
 *   lancius_verify_cleanup()
 */

#define _GNU_SOURCE
#include "lancius.h"
#include "lancius/lancius_ir.h"
#include "lancius/lancius_scheduler.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define VERIFY_FAMILIES 8
#define VERIFY_CLONES   8
#define VERIFY_TOTAL    (VERIFY_FAMILIES * VERIFY_CLONES)
#define FEAT_DIM        65
#define NCLASS          5
#define BATCH_SIZE      128

static const double LEVELS[NCLASS] = {-1.0, -0.5, 0.0, 0.5, 1.0};

/* Canonical I7 corpus order: index == I7 family id stored at feature
 * coord 58 == 2M2 ISA family id (isa_family_id), so this bridge, the C CPU
 * and the corpus all agree on what "family 3" means (number_theory).
 * (Previously alphabetical, which contradicted the corpus for 6/8 families;
 * accuracy did not reveal it because the trained nets ignore coord 58.) */
static const char *FAMILY_NAMES[VERIFY_FAMILIES] = {
    "algebra", "calculus", "linear_algebra", "number_theory",
    "probability", "combinatorics", "geometry", "logic",
};

typedef struct {
    lancius_graph    *graph;
    lancius_schedule *sched;
    void             *static_buf;
    size_t            static_size;
    lancius_node     *feed_node;
    size_t            feed_elems;
    lancius_node     *out_node;
    double           *feed_data;
    char              path[4096];
    int               loaded;
    int               shared;   /* alias: does not own graph/sched/buffers */
} alu_model_t;

static alu_model_t g_models[VERIFY_FAMILIES][VERIFY_CLONES];
static int g_models_loaded = 0;
static pthread_mutex_t g_mutex = PTHREAD_MUTEX_INITIALIZER;

/* ------------------------------------------------------------------ */
/* Logits -> fluid verdict                                             */
/* ------------------------------------------------------------------ */

static void probs_from_logits(const double logits[NCLASS], double probs[NCLASS]) {
    double max_logit = logits[0];
    for (int i = 1; i < NCLASS; i++)
        if (logits[i] > max_logit) max_logit = logits[i];
    double exp_sum = 0.0;
    for (int i = 0; i < NCLASS; i++) {
        probs[i] = exp(logits[i] - max_logit);
        exp_sum += probs[i];
    }
    for (int i = 0; i < NCLASS; i++) probs[i] /= exp_sum;
}

static double verdict_from_probs(const double probs[NCLASS]) {
    double verdict = 0.0;
    for (int i = 0; i < NCLASS; i++) verdict += probs[i] * LEVELS[i];
    if (verdict > 1.0 - 1e-6) verdict = 1.0 - 1e-6;
    if (verdict < -1.0 + 1e-6) verdict = -1.0 + 1e-6;
    return verdict;
}

static double verdict_from_logits(const double logits[NCLASS]) {
    double probs[NCLASS];
    probs_from_logits(logits, probs);
    return verdict_from_probs(probs);
}

static lancius_node *find_output_node(lancius_graph *g) {
    if (!g || !g->nodes) return NULL;

    /* Prefer the logits node feeding the cross-entropy loss. */
    for (uint32_t k = 0; k < g->node_count; k++) {
        lancius_node *n = g->nodes[k];
        if (n->op == LANCIUS_OP_CROSS_ENTROPY && n->input_count > 0) {
            return (lancius_node *)n->inputs[0];
        }
    }

    /* Fallback: last computed non-input/const/nop node. */
    for (uint32_t k = g->node_count; k > 0; k--) {
        lancius_node *n = g->nodes[k - 1];
        if (n->op != LANCIUS_OP_NOP && n->op != LANCIUS_OP_INPUT &&
            n->op != LANCIUS_OP_CONST && n->runtime_data) {
            return n;
        }
    }
    return NULL;
}

/* The exported verifier expects a 128x65 batch of identical rows.  Shrink
 * the batch dimension to 1 before scheduling: the MLP weights are untouched,
 * inference work drops ~128x. */
static int shrink_batch_to_single_row(lancius_graph *g, lancius_node *feed) {
    if (!g || !g->nodes || !feed) return -1;
    for (uint32_t k = 0; k < g->node_count; k++) {
        lancius_node *n = g->nodes[k];
        if (n == feed) {
            if (n->ndim == 2 && n->shape[0] == BATCH_SIZE &&
                n->shape[1] == FEAT_DIM) {
                n->shape[0] = 1;
            }
            continue;
        }
        if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST ||
            n->op == LANCIUS_OP_NOP) {
            continue;
        }
        if (n->ndim >= 2 && n->shape[0] == BATCH_SIZE) {
            n->shape[0] = 1;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Model loading                                                       */
/* ------------------------------------------------------------------ */

static int path_exists(const char *path) {
    return access(path, R_OK) == 0;
}

static int resolve_model_path(const char *models_dir, int family, int clone,
                              char *out, size_t out_size) {
    const char *fam = FAMILY_NAMES[family];
    const char *patterns[] = {
        "%s/alu_%s_clone%d.lancius",       /* 2M4 combined model tree      */
        "%s/%s/alu_%s_graph3d.lancius",    /* raw 1I8 family output        */
        "%s/alu_%s_graph3d.lancius",       /* flat graph3d output          */
        "%s/alu_%s.lancius",               /* base I7 / 2M3 model tree     */
    };
    size_t n = sizeof(patterns) / sizeof(patterns[0]);

    for (size_t i = 0; i < n; i++) {
        int written;
        if (i == 1) {
            written = snprintf(out, out_size, patterns[i],
                               models_dir, fam, fam);
        } else {
            written = snprintf(out, out_size, patterns[i],
                               models_dir, fam, clone);
        }
        if (written > 0 && (size_t)written < out_size && path_exists(out)) {
            return 0;
        }
    }
    out[0] = '\0';
    return -1;
}

static int load_model(alu_model_t *m, const char *path) {
    memset(m, 0, sizeof(*m));

    lancius_graph *g = lancius_graph_load(path);
    if (!g) {
        fprintf(stderr, "[alu_verify] failed to load %s\n", path);
        return -1;
    }

    lancius_node *feed = NULL;
    for (uint32_t k = 0; k < g->node_count; k++) {
        lancius_node *n = g->nodes[k];
        if (n->op == LANCIUS_OP_INPUT && !n->runtime_data) {
            feed = n;
            break;
        }
    }
    if (!feed) {
        fprintf(stderr, "[alu_verify] no feed input in %s\n", path);
        lancius_graph_destroy(g);
        return -1;
    }

    size_t feed_elems = FEAT_DIM;
    if (feed->ndim == 2 && feed->shape[0] == BATCH_SIZE &&
        feed->shape[1] == FEAT_DIM) {
        shrink_batch_to_single_row(g, feed);
        feed_elems = FEAT_DIM;
    } else {
        /* Some exports keep an explicit batch dimension without the
         * canonical 128x65 shape.  Preserve its element count. */
        size_t elems = 1;
        for (int d = 0; d < feed->ndim; d++) elems *= (size_t)feed->shape[d];
        if (elems == 0) elems = FEAT_DIM;
        feed_elems = elems;
    }

    lancius_schedule *sched = lancius_ir_schedule(g);
    if (!sched) {
        fprintf(stderr, "[alu_verify] failed to schedule %s\n", path);
        lancius_graph_destroy(g);
        return -1;
    }

    double *feed_data = calloc(feed_elems, sizeof(double));
    if (!feed_data) {
        fprintf(stderr, "[alu_verify] OOM for %s\n", path);
        lancius_schedule_destroy(sched);
        lancius_graph_destroy(g);
        return -1;
    }
    lancius_node_bind_external(feed, feed_data);

    size_t need = lancius_schedule_static_memory_required(sched);
    if (need == 0) need = 1024 * 1024;
    need = (need + 31) & ~(size_t)31;

    void *static_buf = NULL;
    if (posix_memalign(&static_buf, 32, need + 32) != 0) static_buf = NULL;
    if (!static_buf) {
        fprintf(stderr, "[alu_verify] OOM for scratch %s\n", path);
        free(feed_data);
        lancius_schedule_destroy(sched);
        lancius_graph_destroy(g);
        return -1;
    }

    m->graph       = g;
    m->sched       = sched;
    m->static_buf  = static_buf;
    m->static_size = need;
    m->feed_node   = feed;
    m->feed_elems  = feed_elems;
    m->out_node    = find_output_node(g);
    m->feed_data   = feed_data;
    m->loaded      = 1;
    snprintf(m->path, sizeof(m->path), "%s", path);
    return 0;
}

static void free_model(alu_model_t *m) {
    if (!m) return;
    if (!m->shared) {
        if (m->sched)      lancius_schedule_destroy(m->sched);
        if (m->graph)      lancius_graph_destroy(m->graph);
        free(m->static_buf);
        free(m->feed_data);
    }
    memset(m, 0, sizeof(*m));
}

static int init_impl(const char *models_dir, int share_clones) {
    if (!models_dir) return -1;
    if (g_models_loaded) return 0;

    pthread_mutex_lock(&g_mutex);

    memset(g_models, 0, sizeof(g_models));
    int loaded = 0;

    int clone_count = share_clones ? 1 : VERIFY_CLONES;
    for (int f = 0; f < VERIFY_FAMILIES; f++) {
        for (int c = 1; c <= clone_count; c++) {
            char path[4096];
            if (resolve_model_path(models_dir, f, c,
                                   path, sizeof(path)) != 0) {
                fprintf(stderr,
                        "[alu_verify] missing model for %s clone %d under %s\n",
                        FAMILY_NAMES[f], c, models_dir);
                continue;
            }
            if (load_model(&g_models[f][c - 1], path) == 0) {
                loaded++;
            }
        }

        /* Aliasing clones is only used for training-time self-distillation:
         * one real graph per family is enough there, and it keeps memory at
         * ~690 MB instead of ~5.5 GB.  The 2M4 combined model itself uses
         * 64 independently loaded graphs. */
        if (share_clones && g_models[f][0].loaded) {
            for (int c = 1; c < VERIFY_CLONES; c++) {
                g_models[f][c] = g_models[f][0];
                g_models[f][c].shared = 1;
            }
        }
    }

    int wanted = share_clones ? VERIFY_FAMILIES : VERIFY_TOTAL;
    if (loaded != wanted) {
        fprintf(stderr,
                "[alu_verify] loaded %d/%d ALUs; refusing partial ensemble\n",
                loaded, wanted);
        for (int f = 0; f < VERIFY_FAMILIES; f++) {
            for (int c = 0; c < VERIFY_CLONES; c++) {
                free_model(&g_models[f][c]);
            }
        }
        pthread_mutex_unlock(&g_mutex);
        return -1;
    }

    g_models_loaded = 1;
    pthread_mutex_unlock(&g_mutex);

    fprintf(stderr,
            "[alu_verify] %d ALUs ready (%d families x %d clones%s) from %s\n",
            share_clones ? VERIFY_FAMILIES : VERIFY_TOTAL,
            VERIFY_FAMILIES, VERIFY_CLONES,
            share_clones ? ", one graph aliased across clones" : "",
            models_dir);
    return 0;
}

int lancius_verify_init(const char *models_dir) {
    return init_impl(models_dir, 0);
}

/* Training helper: one real model per family, aliased across 8 clone slots. */
int lancius_verify_init_shared(const char *models_dir) {
    return init_impl(models_dir, 1);
}

/* ------------------------------------------------------------------ */
/* Inference                                                           */
/* ------------------------------------------------------------------ */

static int execute_locked(alu_model_t *m, const double *feature_vec,
                          int feature_dim, double *verdict_out,
                          double *probs_out) {
    if (!m->loaded) return -1;

    size_t n = (size_t)feature_dim;
    if (n > FEAT_DIM) n = FEAT_DIM;
    if (n > m->feed_elems) n = m->feed_elems;
    memcpy(m->feed_data, feature_vec, n * sizeof(double));
    for (size_t i = n; i < m->feed_elems; i++) m->feed_data[i] = 0.0;

    lancius_node_bind_external(m->feed_node, m->feed_data);
    lancius_schedule_execute_static(m->sched, m->static_buf);

    if (lancius_get_error() != 0) {
        lancius_clear_error();
        return -1;
    }

    lancius_node *out = m->out_node;
    if (!out || !out->runtime_data) {
        m->out_node = find_output_node(m->graph);
        out = m->out_node;
    }

    double logits[NCLASS];
    int have_logits = 0;
    if (out && out->runtime_data) {
        for (int i = 0; i < NCLASS; i++) logits[i] = out->runtime_data[i];
        have_logits = 1;
    } else if (out && out->runtime_data_f32) {
        for (int i = 0; i < NCLASS; i++) {
            logits[i] = (double)out->runtime_data_f32[i];
        }
        have_logits = 1;
    }
    if (!have_logits) return -1;

    {
        double probs[NCLASS];
        probs_from_logits(logits, probs);
        *verdict_out = verdict_from_probs(probs);
        if (probs_out) memcpy(probs_out, probs, sizeof(probs));
    }
    return 0;
}

int lancius_verify_one(int family, int clone,
                       const double *feature_vec, int feature_dim,
                       double *verdict, float *confidence) {
    if (family < 0 || family >= VERIFY_FAMILIES) return -1;
    if (clone < 1 || clone > VERIFY_CLONES) return -1;
    if (!feature_vec || !verdict) return -1;

    pthread_mutex_lock(&g_mutex);
    double v = 0.0;
    int rc = execute_locked(&g_models[family][clone - 1],
                            feature_vec, feature_dim, &v, NULL);
    pthread_mutex_unlock(&g_mutex);

    if (rc != 0) return -1;
    *verdict = v;
    if (confidence) *confidence = (float)fabs(v);
    return 0;
}

/* Run all 8 clones of one family and return the median verdict.  This is
 * the same ensemble rule as the 2M2 VERIFYALL instruction. */
int lancius_verify_ensemble(int family, const double *feature_vec,
                            int feature_dim, double *median_out,
                            double *verdicts_out, float *confidence_out) {
    if (family < 0 || family >= VERIFY_FAMILIES) return -1;
    if (!feature_vec || !median_out) return -1;

    double verdicts[VERIFY_CLONES];
    int ok = 0;

    pthread_mutex_lock(&g_mutex);
    for (int c = 0; c < VERIFY_CLONES; c++) {
        double v = 0.0;
        if (execute_locked(&g_models[family][c],
                           feature_vec, feature_dim, &v, NULL) == 0) {
            verdicts[c] = v;
            ok++;
        } else {
            verdicts[c] = 0.0;
        }
        if (verdicts_out) verdicts_out[c] = verdicts[c];
    }
    pthread_mutex_unlock(&g_mutex);

    if (ok == 0) return -1;

    double sorted[VERIFY_CLONES];
    memcpy(sorted, verdicts, sizeof(sorted));
    for (int i = 0; i < VERIFY_CLONES - 1; i++) {
        for (int j = i + 1; j < VERIFY_CLONES; j++) {
            if (sorted[i] > sorted[j]) {
                double tmp = sorted[i];
                sorted[i] = sorted[j];
                sorted[j] = tmp;
            }
        }
    }

    /* True median of 8: average of the two middle values.  (Previously the
     * upper-middle element sorted[4], which biased the ensemble and only
     * coincidentally matched statistics.median when all clones were equal.) */
    *median_out = 0.5 * (sorted[VERIFY_CLONES / 2 - 1] + sorted[VERIFY_CLONES / 2]);
    if (confidence_out) {
        double mean_abs = 0.0;
        for (int c = 0; c < VERIFY_CLONES; c++) mean_abs += fabs(verdicts[c]);
        *confidence_out = (float)(mean_abs / VERIFY_CLONES);
    }
    return 0;
}

int lancius_verify_one_probs(int family, int clone,
                               const double *feature_vec, int feature_dim,
                               double *probs_out /*[NCLASS]*/,
                               double *verdict_out) {
    if (family < 0 || family >= VERIFY_FAMILIES) return -1;
    if (clone < 1 || clone > VERIFY_CLONES) return -1;
    if (!feature_vec || !probs_out) return -1;
    pthread_mutex_lock(&g_mutex);
    double v = 0.0;
    int rc = execute_locked(&g_models[family][clone - 1],
                            feature_vec, feature_dim, &v, probs_out);
    pthread_mutex_unlock(&g_mutex);
    if (rc != 0) return -1;
    if (verdict_out) *verdict_out = v;
    return 0;
}

/* Ensemble variant that also returns per-clone class probabilities
 * ([8][NCLASS] row-major when probs_out != NULL). The median rule is
 * identical to lancius_verify_ensemble. */
int lancius_verify_ensemble_probs(int family, const double *feature_vec,
                                  int feature_dim, double *probs_out,
                                  double *verdicts_out, double *median_out) {
    if (family < 0 || family >= VERIFY_FAMILIES) return -1;
    if (!feature_vec || !median_out) return -1;
    double verdicts[VERIFY_CLONES];
    int ok = 0;
    pthread_mutex_lock(&g_mutex);
    for (int c = 0; c < VERIFY_CLONES; c++) {
        double v = 0.0;
        double* po = probs_out ? probs_out + c * NCLASS : NULL;
        if (execute_locked(&g_models[family][c], feature_vec, feature_dim, &v, po) == 0) {
            verdicts[c] = v; ok++;
        } else {
            verdicts[c] = 0.0;
            if (po) memset(po, 0, NCLASS * sizeof(double));
        }
        if (verdicts_out) verdicts_out[c] = verdicts[c];
    }
    pthread_mutex_unlock(&g_mutex);
    if (ok == 0) return -1;
    double sorted[VERIFY_CLONES];
    memcpy(sorted, verdicts, sizeof(sorted));
    for (int i = 0; i < VERIFY_CLONES - 1; i++)
        for (int j = i + 1; j < VERIFY_CLONES; j++)
            if (sorted[i] > sorted[j]) { double tmp = sorted[i]; sorted[i] = sorted[j]; sorted[j] = tmp; }
    *median_out = 0.5 * (sorted[VERIFY_CLONES / 2 - 1] + sorted[VERIFY_CLONES / 2]);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Introspection                                                       */
/* ------------------------------------------------------------------ */

void lancius_verify_counts(int *families, int *clones) {
    if (families) *families = VERIFY_FAMILIES;
    if (clones) *clones = VERIFY_CLONES;
}

int lancius_verify_family_index(const char *name) {
    if (!name) return -1;
    for (int i = 0; i < VERIFY_FAMILIES; i++) {
        if (strcmp(name, FAMILY_NAMES[i]) == 0) return i;
    }
    return -1;
}

const char *lancius_verify_family_name(int index) {
    if (index < 0 || index >= VERIFY_FAMILIES) return NULL;
    return FAMILY_NAMES[index];
}

int lancius_verify_model_path(int family, int clone,
                              char *buf, int buf_len) {
    if (family < 0 || family >= VERIFY_FAMILIES) return -1;
    if (clone < 1 || clone > VERIFY_CLONES) return -1;
    if (!buf || buf_len <= 0) return -1;
    alu_model_t *m = &g_models[family][clone - 1];
    if (!m->loaded) return -1;
    snprintf(buf, (size_t)buf_len, "%s", m->path);
    return 0;
}

int lancius_verify_ready(void) {
    return g_models_loaded;
}

void lancius_verify_cleanup(void) {
    pthread_mutex_lock(&g_mutex);
    for (int f = 0; f < VERIFY_FAMILIES; f++) {
        for (int c = 0; c < VERIFY_CLONES; c++) {
            free_model(&g_models[f][c]);
        }
    }
    g_models_loaded = 0;
    pthread_mutex_unlock(&g_mutex);
}
