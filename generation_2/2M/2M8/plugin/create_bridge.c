/**
 * @file create_bridge.c
 * @brief In-process CREATION bridge for 2M5 dual judge+create system.
 *
 * Loads one creation graph per family:
 *     <dir>/create_<family>.lancius        (raw-in/raw-out, rows=128)
 * and runs a single raw 65-dim feature vector through it, returning
 * the created 65-dim vector.  Patterns (batch shrink, output-node
 * selection, mutex, load failure handling) mirror the 2M4 ALU bridge
 * (alu_verify_inprocess.c) so the two halves behave identically
 * operationally; only the head/output semantics differ (creation
 * graphs have a linear 65-dim output, no softmax/CE node).
 *
 * API:
 *   lancius_create_init(models_dir)                  -> 0 on success
 *   lancius_create_run(family, in65, out65)          -> 0 on success
 *   lancius_create_cleanup()
 */

#define _GNU_SOURCE
#include "lancius.h"
#include "lancius/lancius_ir.h"
#include "lancius/lancius_scheduler.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CREATE_FAMILIES 8
#define FEAT_DIM 65
#define BATCH_SIZE 128

/* Canonical I7 corpus order (== coord-58 family id). */
static const char *FAMILY_NAMES[CREATE_FAMILIES] = {
    "algebra", "calculus", "linear_algebra", "number_theory",
    "probability", "combinatorics", "geometry", "logic",
};

typedef struct {
    lancius_graph    *graph;
    lancius_schedule *sched;
    void             *static_buf;
    size_t            static_size;
    lancius_node     *feed_node;
    lancius_node     *out_node;
    double           *feed_data;
    int               loaded;
} create_model_t;

static create_model_t g_models[CREATE_FAMILIES];
static int g_loaded = 0;
static pthread_mutex_t g_mutex = PTHREAD_MUTEX_INITIALIZER;

static lancius_node *find_output_node(lancius_graph *g) {
    /* Last computed non-input/const/nop node (same rule as the ALU
     * bridge fallback; creation graphs have no CE node to prefer). */
    if (!g || !g->nodes) return NULL;
    for (uint32_t k = g->node_count; k > 0; k--) {
        lancius_node *n = g->nodes[k - 1];
        if (n->op != LANCIUS_OP_NOP && n->op != LANCIUS_OP_INPUT &&
            n->op != LANCIUS_OP_CONST)
            return n;
    }
    return NULL;
}

static int shrink_batch_to_single_row(lancius_graph *g, lancius_node *feed) {
    if (!g || !g->nodes || !feed) return -1;
    for (uint32_t k = 0; k < g->node_count; k++) {
        lancius_node *n = g->nodes[k];
        if (n == feed) {
            if (n->ndim == 2 && n->shape[0] == BATCH_SIZE && n->shape[1] == FEAT_DIM)
                n->shape[0] = 1;
            continue;
        }
        if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST ||
            n->op == LANCIUS_OP_NOP) continue;
        if (n->ndim >= 2 && n->shape[0] == BATCH_SIZE) n->shape[0] = 1;
    }
    return 0;
}

static int load_one(create_model_t *m, const char *path) {
    memset(m, 0, sizeof(*m));
    lancius_graph *g = lancius_graph_load(path);
    if (!g) {
        fprintf(stderr, "[create] failed to load %s\n", path);
        return -1;
    }
    lancius_node *feed = NULL;
    for (uint32_t k = 0; k < g->node_count; k++) {
        lancius_node *n = g->nodes[k];
        if (n->op == LANCIUS_OP_INPUT && n->ndim == 2 && n->shape[1] == FEAT_DIM) {
            feed = n;
            break;
        }
    }
    if (!feed) {
        fprintf(stderr, "[create] no [*,65] feed input in %s\n", path);
        lancius_graph_destroy(g);
        return -1;
    }
    size_t feed_elems = FEAT_DIM;
    if (feed->shape[0] == BATCH_SIZE) {
        shrink_batch_to_single_row(g, feed);
        feed_elems = FEAT_DIM;
    } else {
        size_t elems = 1;
        for (int d = 0; d < feed->ndim; d++) elems *= (size_t)feed->shape[d];
        if (elems == 0) elems = FEAT_DIM;
        feed_elems = elems;
    }
    lancius_schedule *sched = lancius_ir_schedule(g);
    if (!sched) {
        fprintf(stderr, "[create] failed to schedule %s\n", path);
        lancius_graph_destroy(g);
        return -1;
    }
    double *feed_data = calloc(feed_elems, sizeof(double));
    if (!feed_data) {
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
        free(feed_data);
        lancius_schedule_destroy(sched);
        lancius_graph_destroy(g);
        return -1;
    }
    m->graph = g;
    m->sched = sched;
    m->static_buf = static_buf;
    m->static_size = need;
    m->feed_node = feed;
    m->feed_data = feed_data;
    m->out_node = find_output_node(g);
    m->loaded = 1;
    return 0;
}

int lancius_create_init(const char *models_dir) {
    if (!models_dir) return -1;
    if (g_loaded) return 0;
    pthread_mutex_lock(&g_mutex);
    memset(g_models, 0, sizeof(g_models));
    int loaded = 0;
    for (int f = 0; f < CREATE_FAMILIES; f++) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/create_%s.lancius", models_dir, FAMILY_NAMES[f]);
        if (load_one(&g_models[f], path) == 0) loaded++;
        else fprintf(stderr, "[create] missing/unloadable %s\n", path);
    }
    pthread_mutex_unlock(&g_mutex);
    if (loaded != CREATE_FAMILIES) {
        fprintf(stderr, "[create] loaded %d/%d creation models; refusing partial set\n",
                loaded, CREATE_FAMILIES);
        return -1;
    }
    g_loaded = 1;
    fprintf(stderr, "[create] %d creation models ready from %s\n", loaded, models_dir);
    return 0;
}

int lancius_create_run(int family, const double *in65, double *out65) {
    if (family < 0 || family >= CREATE_FAMILIES || !in65 || !out65) return -1;
    if (!g_loaded) return -1;
    pthread_mutex_lock(&g_mutex);
    create_model_t *m = &g_models[family];
    int rc = -1;
    if (m->loaded) {
        memcpy(m->feed_data, in65, FEAT_DIM * sizeof(double));
        lancius_node_bind_external(m->feed_node, m->feed_data);
        lancius_schedule_execute_static(m->sched, m->static_buf);
        if (lancius_get_error() != 0) {
            lancius_clear_error();
        } else {
            lancius_node *out = m->out_node;
            if (!out || !out->runtime_data) {
                m->out_node = find_output_node(m->graph);
                out = m->out_node;
            }
            if (out && out->runtime_data) {
                memcpy(out65, out->runtime_data, FEAT_DIM * sizeof(double));
                rc = 0;
            }
        }
    }
    pthread_mutex_unlock(&g_mutex);
    return rc;
}

/* Exact sparse-label oracle (verifier5.i6_label_from_features semantics)
 * on a RAW 65-dim row.  Pure predicate logic -- in C so callers never
 * need a Python reimplementation. */
int lancius_oracle_label(const double *raw65) {
    if (!raw65) return 2;
    double r50 = raw65[50], r53 = raw65[53], r55 = raw65[55];
    double r57 = raw65[57], r59 = raw65[59], r60 = raw65[60], r61 = raw65[61];
    int struct_ok = r50 >= 0.5;
    int final_exact = r53 >= 0.5;
    int undecidable = r55 >= 0.5;
    int n_wrong = r57 > 0.5;
    int overall = r59 >= 0.5;
    if (undecidable) return 2;
    if (!struct_ok) return 0;
    if (overall) {
        if (!final_exact) return 1;
        return n_wrong ? 3 : 4;
    }
    int local_exact = r61 >= 0.5;
    int is_final = r60 >= 0.5;
    if (!final_exact) return (is_final && !local_exact) ? 1 : 4;
    if (n_wrong && !local_exact) return 3;
    return 4;
}

void lancius_create_cleanup(void) {
    pthread_mutex_lock(&g_mutex);
    for (int f = 0; f < CREATE_FAMILIES; f++) {
        create_model_t *m = &g_models[f];
        if (m->sched) lancius_schedule_destroy(m->sched);
        if (m->graph) lancius_graph_destroy(m->graph);
        free(m->static_buf);
        free(m->feed_data);
        memset(m, 0, sizeof(*m));
    }
    g_loaded = 0;
    pthread_mutex_unlock(&g_mutex);
}
