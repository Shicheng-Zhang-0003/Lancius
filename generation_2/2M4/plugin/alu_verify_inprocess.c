/**
 * @file alu_verify_inprocess.c
 * @brief In-process ALU verification via liblancius.so for 2M4/1I8 training.
 *
 * Provides a simple C API:
 *   lancius_verify_init(models_dir) -> int
 *   lancius_verify_one(family, clone, feature_vec, feature_dim, *verdict, *confidence) -> int
 *   lancius_verify_cleanup() -> void
 *
 * This avoids subprocess overhead (~2s per call -> ~6ms per call) for training.
 */

#define _GNU_SOURCE
#include "lancius.h"
#include "lancius/lancius_ir.h"
#include "lancius/lancius_scheduler.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

#define MAX_MODELS 64
#define FEAT_DIM 65
#define NCLASS 5
#define BATCH_SIZE 128

static const double LEVELS[5] = {-1.0, -0.5, 0.0, 0.5, 1.0};
static const char *FAMILY_NAMES[] = {
    "algebra", "calculus", "combinatorics", "geometry",
    "linear_algebra", "logic", "number_theory", "probability"
};

typedef struct {
    lancius_graph *graph;
    lancius_schedule *sched;
    void *static_buf;
    size_t static_size;
    lancius_node *feed_node;
    size_t feed_elems;
    lancius_node *out_node;
    double *feed_data;
    int loaded;
} alu_model_t;

static alu_model_t g_models[8][8];  /* [family][clone] */
static int g_models_loaded = 0;
static pthread_mutex_t g_mutex = PTHREAD_MUTEX_INITIALIZER;

static double verdict_from_logits(const double logits[5]) {
    double max_logit = logits[0];
    for (int i = 1; i < 5; i++)
        if (logits[i] > max_logit) max_logit = logits[i];
    double exp_sum = 0.0, probs[5];
    for (int i = 0; i < 5; i++) {
        probs[i] = exp(logits[i] - max_logit);
        exp_sum += probs[i];
    }
    double verdict = 0.0;
    for (int i = 0; i < 5; i++)
        verdict += (probs[i] / exp_sum) * LEVELS[i];
    if (verdict > 1.0 - 1e-6) verdict = 1.0 - 1e-6;
    if (verdict < -1.0 + 1e-6) verdict = -1.0 + 1e-6;
    return verdict;
}

static lancius_node *find_output_node(lancius_graph *g) {
    if (!g || !g->nodes) return NULL;
    /* First look for CROSS_ENTROPY input (the logits node) */
    for (uint32_t k = 0; k < g->node_count; k++) {
        lancius_node *n = g->nodes[k];
        if (n->op == LANCIUS_OP_CROSS_ENTROPY && n->input_count > 0) {
            return (lancius_node *)n->inputs[0];
        }
    }
    /* Fallback: last non-input, non-const, non-nop node with runtime_data */
    for (uint32_t k = g->node_count; k > 0; k--) {
        lancius_node *n = g->nodes[k - 1];
        if (n->op != LANCIUS_OP_NOP && n->op != LANCIUS_OP_INPUT &&
            n->op != LANCIUS_OP_CONST && n->runtime_data) {
            return n;
        }
    }
    return NULL;
}

static int shrink_batch_to_single_row(lancius_graph *g, lancius_node *feed) {
    if (!g || !g->nodes || !feed) return -1;
    for (uint32_t k = 0; k < g->node_count; k++) {
        lancius_node *n = g->nodes[k];
        if (n == feed) {
            if (n->ndim == 2 && n->shape[0] == BATCH_SIZE && n->shape[1] == FEAT_DIM) {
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

int lancius_verify_init(const char *models_dir) {
    if (g_models_loaded) return 0;

    for (int f = 0; f < 8; f++) {
        for (int c = 0; c < 8; c++) {
            g_models[f][c].loaded = 0;
        }
    }

    pthread_mutex_lock(&g_mutex);

    for (int f = 0; f < 8; f++) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/alu_%s.lancius",
                 models_dir, FAMILY_NAMES[f]);

        lancius_graph *g = lancius_graph_load(path);
        if (!g) {
            fprintf(stderr, "[alu_verify] failed to load %s\n", path);
            continue;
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
            continue;
        }

        size_t feed_elems = 65;
        if (feed->ndim == 2 && feed->shape[0] == BATCH_SIZE && feed->shape[1] == FEAT_DIM) {
            feed_elems = BATCH_SIZE * FEAT_DIM;
            shrink_batch_to_single_row(g, feed);
            feed_elems = FEAT_DIM;
        }

        lancius_schedule *sched = lancius_ir_schedule(g);
        if (!sched) {
            fprintf(stderr, "[alu_verify] failed to schedule %s\n", path);
            lancius_graph_destroy(g);
            continue;
        }

        double *feed_data = calloc(feed_elems, sizeof(double));
        if (!feed_data) {
            fprintf(stderr, "[alu_verify] OOM for %s\n", path);
            lancius_schedule_destroy(sched);
            lancius_graph_destroy(g);
            continue;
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
            continue;
        }

        for (int c = 0; c < 8; c++) {
            g_models[f][c].graph = g;
            g_models[f][c].sched = sched;
            g_models[f][c].static_buf = static_buf;
            g_models[f][c].static_size = need;
            g_models[f][c].feed_node = feed;
            g_models[f][c].feed_elems = feed_elems;
            g_models[f][c].out_node = find_output_node(g);
            g_models[f][c].feed_data = feed_data;
            g_models[f][c].loaded = 1;
        }
    }

    g_models_loaded = 1;
    pthread_mutex_unlock(&g_mutex);
    return 0;
}

int lancius_verify_one(int family, int clone,
                       const double *feature_vec, int feature_dim,
                       double *verdict, float *confidence) {
    if (family < 0 || family > 7 || clone < 1 || clone > 8) return -1;
    int ci = clone - 1;
    alu_model_t *m = &g_models[family][ci];
    if (!m->loaded) return -1;

    pthread_mutex_lock(&g_mutex);

    /* Copy feature data */
    size_t n = (feature_dim < 65) ? feature_dim : 65;
    memcpy(m->feed_data, feature_vec, n * sizeof(double));
    for (size_t i = n; i < m->feed_elems; i++) m->feed_data[i] = 0.0;

    /* Re-bind external data */
    lancius_node_bind_external(m->feed_node, m->feed_data);

    /* Execute */
    lancius_schedule_execute_static(m->sched, m->static_buf);

    if (lancius_get_error() != 0) {
        lancius_clear_error();
        pthread_mutex_unlock(&g_mutex);
        return -1;
    }

    /* Read output logits */
    lancius_node *out = m->out_node;
    if (!out || !out->runtime_data) {
        m->out_node = find_output_node(m->graph);
        out = m->out_node;
    }

    double logits[5];
    int have_logits = 0;
    if (out && out->runtime_data) {
        for (int i = 0; i < 5; i++) logits[i] = out->runtime_data[i];
        have_logits = 1;
    } else if (out && out->runtime_data_f32) {
        for (int i = 0; i < 5; i++) logits[i] = (double)out->runtime_data_f32[i];
        have_logits = 1;
    }

    if (!have_logits) {
        pthread_mutex_unlock(&g_mutex);
        return -1;
    }

    double v = verdict_from_logits(logits);
    *verdict = v;
    if (confidence) *confidence = (float)fabs(v);

    pthread_mutex_unlock(&g_mutex);
    return 0;
}

void lancius_verify_cleanup(void) {
    pthread_mutex_lock(&g_mutex);
    for (int f = 0; f < 8; f++) {
        for (int c = 0; c < 8; c++) {
            alu_model_t *m = &g_models[f][c];
            if (m->loaded) {
                if (m->sched) lancius_schedule_destroy(m->sched);
                if (m->graph) lancius_graph_destroy(m->graph);
                if (m->static_buf) free(m->static_buf);
                if (m->feed_data) free(m->feed_data);
                m->loaded = 0;
            }
        }
    }
    g_models_loaded = 0;
    pthread_mutex_unlock(&g_mutex);
}
