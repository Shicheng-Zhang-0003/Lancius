/**
 * @file create_bridge_2mc.c
 * @brief In-process 2MC creation bridge (pooled predicate model).
 *
 * Same operational API as 2M8's create_bridge.c:
 *   lancius_create_init(models_dir)           -> 0 on success
 *   lancius_create_run(family, in65, out65)   -> 0 on success
 *   lancius_create_cleanup()
 *
 * Difference: it loads ONE family-agnostic pooled predicate graph
 *     <models_dir>/create_2mc2_pooled_small.lancius   (raw-in, OUT=3)
 * and writes the three created predicates (final_exact, any_wrong,
 * local_exact) into out65[53], out65[57], out65[61], leaving every other
 * coordinate equal to the input.  The family argument is accepted for
 * interface parity and ignored.
 *
 * The exported graph already physically slices the masked input columns,
 * so a raw 65-dim row is bound directly.
 */

#define _GNU_SOURCE
#include "lancius.h"
#include "lancius/lancius_ir.h"
#include "lancius/lancius_scheduler.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FEAT_DIM 65
#define OUT_DIM 3
#define BATCH_SIZE 128
static const int PRED_COORDS[OUT_DIM] = {53, 57, 61};

typedef struct {
    lancius_graph    *graph;
    lancius_schedule *sched;
    void             *static_buf;
    lancius_node     *feed_node;
    lancius_node     *out_node;
    double           *feed_data;
    int               loaded;
} create_model_t;

static create_model_t g_model;
static int g_loaded = 0;
static pthread_mutex_t g_mutex = PTHREAD_MUTEX_INITIALIZER;

static lancius_node *find_output_node(lancius_graph *g) {
    if (!g || !g->nodes) return NULL;
    for (uint32_t k = g->node_count; k > 0; k--) {
        lancius_node *n = g->nodes[k - 1];
        if (n->op == LANCIUS_OP_NOP || n->op == LANCIUS_OP_INPUT ||
            n->op == LANCIUS_OP_CONST || !n->runtime_data)
            continue;
        if (n->ndim == 2 && n->shape[0] >= 1 && n->shape[1] == OUT_DIM)
            return n;
    }
    return NULL;
}

static int shrink_batch_to_single_row(lancius_graph *g, lancius_node *feed) {
    if (!g || !g->nodes || !feed) return -1;
    for (uint32_t k = 0; k < g->node_count; k++) {
        lancius_node *n = g->nodes[k];
        if (n == feed) {
            if (n->ndim == 2 && n->shape[0] == BATCH_SIZE &&
                n->shape[1] == FEAT_DIM)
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
        fprintf(stderr, "[create2mc] failed to load %s\n", path);
        return -1;
    }
    lancius_node *feed = NULL;
    for (uint32_t k = 0; k < g->node_count; k++) {
        lancius_node *n = g->nodes[k];
        if (n->op == LANCIUS_OP_INPUT && n->ndim == 2 &&
            n->shape[1] == FEAT_DIM) { feed = n; break; }
    }
    if (!feed) {
        fprintf(stderr, "[create2mc] no [*,65] feed input in %s\n", path);
        lancius_graph_destroy(g);
        return -1;
    }
    if (feed->shape[0] == BATCH_SIZE) shrink_batch_to_single_row(g, feed);
    lancius_schedule *sched = lancius_ir_schedule(g);
    if (!sched) {
        fprintf(stderr, "[create2mc] failed to schedule %s\n", path);
        lancius_graph_destroy(g);
        return -1;
    }
    double *feed_data = calloc(FEAT_DIM, sizeof(double));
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
    char path[4096];
    snprintf(path, sizeof(path), "%s/create_2mc2_pooled_small.lancius",
             models_dir);
    int rc = load_one(&g_model, path);
    pthread_mutex_unlock(&g_mutex);
    if (rc != 0) return -1;
    g_loaded = 1;
    fprintf(stderr, "[create2mc] pooled predicate model ready from %s\n",
            models_dir);
    return 0;
}

int lancius_create_run(int family, const double *in65, double *out65) {
    (void)family;
    if (!in65 || !out65) return -1;
    if (!g_loaded) return -1;
    pthread_mutex_lock(&g_mutex);
    int rc = -1;
    memcpy(g_model.feed_data, in65, FEAT_DIM * sizeof(double));
    lancius_node_bind_external(g_model.feed_node, g_model.feed_data);
    lancius_schedule_execute_static(g_model.sched, g_model.static_buf);
    if (lancius_get_error() != 0) {
        lancius_clear_error();
    } else {
        lancius_node *out = g_model.out_node;
        if (!out || !out->runtime_data) {
            g_model.out_node = find_output_node(g_model.graph);
            out = g_model.out_node;
        }
        if (out && out->runtime_data) {
            memcpy(out65, in65, FEAT_DIM * sizeof(double));
            for (int i = 0; i < OUT_DIM; i++)
                out65[PRED_COORDS[i]] = out->runtime_data[i];
            rc = 0;
        }
    }
    pthread_mutex_unlock(&g_mutex);
    return rc;
}

void lancius_create_cleanup(void) {
    pthread_mutex_lock(&g_mutex);
    if (g_model.sched) lancius_schedule_destroy(g_model.sched);
    if (g_model.graph) lancius_graph_destroy(g_model.graph);
    free(g_model.static_buf);
    free(g_model.feed_data);
    memset(&g_model, 0, sizeof(g_model));
    g_loaded = 0;
    pthread_mutex_unlock(&g_mutex);
}
