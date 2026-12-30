#include "lancius/lancius_scheduler.h"
#include "lancius/lancius_profiler.h"
#include "lancius/lancius_op_registry.h"
#include "lancius/lancius_memory_planner.h"
#include "lancius/lancius_transformer.h"
#include "lancius/lancius_vision_ops.h"
#include "lancius/lancius_kernels.h"
#include "lancius/lancius_validate.h"
#include "lancius/lancius_checked.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>

lancius_schedule* lancius_ir_schedule(const lancius_graph* g) {
    if (!g || g->node_count == 0) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return NULL; }
    lancius_schedule* sched = (lancius_schedule*)calloc(1, sizeof(lancius_schedule));
    if (!sched) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    if (g->next_id == 0 || !g->nodes) { free(sched); lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return NULL; }
    if (g->next_id > LANCIUS_MAX_TENSOR_ELEMS) { free(sched); lancius_set_error(LANCIUS_ERROR_LIMIT); return NULL; }
    uint32_t* in_degree = (uint32_t*)calloc(g->next_id, sizeof(uint32_t));
    lancius_node** queue = (lancius_node**)malloc(sizeof(lancius_node*) * (size_t)g->node_count);
    if (!in_degree || !queue) { free(in_degree); free(queue); free(sched); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }

    for (uint32_t i = 0; i < g->node_count; i++) {
        if (!g->nodes[i] || g->nodes[i]->id >= g->next_id) { free(in_degree); free(queue); free(sched->waves); free(sched); lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return NULL; }
        in_degree[g->nodes[i]->id] = g->nodes[i]->input_count;
    }

    uint32_t wave_cap = 16;
    sched->waves = (lancius_wave*)malloc(sizeof(lancius_wave) * wave_cap);
    if (!sched->waves) { free(in_degree); free(queue); free(sched); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    uint32_t processed = 0;

    while (processed < g->node_count) {
        uint32_t q_tail = 0;
        for (uint32_t i = 0; i < g->node_count; i++) {
            lancius_node* n = g->nodes[i];
            if (in_degree[n->id] == 0) {
                queue[q_tail++] = n;
                in_degree[n->id] = UINT32_MAX;
            }
        }
        if (q_tail == 0) {
            lancius_set_error(LANCIUS_ERROR_GRAPH_CYCLE);
            for (uint32_t w = 0; w < sched->wave_count; w++) free(sched->waves[w].nodes);
            free(sched->waves); free(sched);
            free(in_degree); free(queue);
            return NULL;
        }
        if (sched->wave_count >= wave_cap) {
            if (wave_cap > UINT32_MAX / 2) {
                lancius_set_error(LANCIUS_ERROR_OOM);
                for (uint32_t w = 0; w < sched->wave_count; w++) free(sched->waves[w].nodes);
                free(sched->waves); free(sched);
                free(in_degree); free(queue);
                return NULL;
            }
            wave_cap *= 2;
            lancius_wave* nw = (lancius_wave*)realloc(sched->waves, sizeof(lancius_wave) * (size_t)wave_cap);
            if (!nw) {
                lancius_set_error(LANCIUS_ERROR_OOM);
                for (uint32_t w = 0; w < sched->wave_count; w++) free(sched->waves[w].nodes);
                free(sched->waves); free(sched);
                free(in_degree); free(queue);
                return NULL;
            }
            sched->waves = nw;
        }
        lancius_wave* w = &sched->waves[sched->wave_count++];
        w->node_count = q_tail;
        w->nodes = (lancius_node**)malloc(sizeof(lancius_node*) * (size_t)q_tail);
        if (!w->nodes) {
            lancius_set_error(LANCIUS_ERROR_OOM);
            sched->wave_count--;
            for (uint32_t ww = 0; ww < sched->wave_count; ww++) free(sched->waves[ww].nodes);
            free(sched->waves); free(sched);
            free(in_degree); free(queue);
            return NULL;
        }
        memcpy(w->nodes, queue, sizeof(lancius_node*) * q_tail);

        for (uint32_t i = 0; i < g->node_count; i++) {
            lancius_node* n = g->nodes[i];
            if (in_degree[n->id] == UINT32_MAX) continue;
            bool ready = true;
            for (uint32_t j = 0; j < n->input_count; j++) {
                if (!n->inputs || !n->inputs[j] || n->inputs[j]->id >= g->next_id) { ready = false; break; }
                if (in_degree[n->inputs[j]->id] != UINT32_MAX) { ready = false; break; }
            }
            if (ready) in_degree[n->id] = 0;
        }
        processed += q_tail;
    }
    free(in_degree); free(queue);
    return sched;
}

lancius_schedule* lancius_ir_schedule_ordered(const lancius_graph* g) {
    if (!g || g->node_count == 0 || g->next_id == 0 || !g->nodes) {
        lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID);
        return NULL;
    }
    if (g->next_id > LANCIUS_MAX_TENSOR_ELEMS) { lancius_set_error(LANCIUS_ERROR_LIMIT); return NULL; }

    uint32_t* wave_of = (uint32_t*)malloc((size_t)g->next_id * sizeof(uint32_t));
    if (!wave_of) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    for (uint32_t i = 0; i < g->next_id; i++) wave_of[i] = UINT32_MAX;

    uint32_t prev = 0;
    int have_prev = 0;
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        if (!n || n->id >= g->next_id) { free(wave_of); lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return NULL; }
        uint32_t w = 0;
        for (uint32_t j = 0; j < n->input_count; j++) {
            const lancius_node* in = n->inputs ? n->inputs[j] : NULL;
            if (!in || in->id >= g->next_id || wave_of[in->id] == UINT32_MAX) {
                /* Not topologically ordered: this scheduler needs producers
                 * to appear before consumers. */
                free(wave_of);
                lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID);
                return NULL;
            }
            if (wave_of[in->id] + 1 > w) w = wave_of[in->id] + 1;
        }
        /* Preserve insertion order: a node never precedes the node before it. */
        if (have_prev && prev > w) w = prev;
        if (w == UINT32_MAX) { free(wave_of); lancius_set_error(LANCIUS_ERROR_OVERFLOW); return NULL; }
        wave_of[n->id] = w;
        prev = w;
        have_prev = 1;
    }

    uint32_t waves = prev + 1;
    uint32_t* count = (uint32_t*)calloc(waves, sizeof(uint32_t));
    uint32_t* fill = (uint32_t*)calloc(waves, sizeof(uint32_t));
    lancius_schedule* sched = (lancius_schedule*)calloc(1, sizeof(lancius_schedule));
    if (!count || !fill || !sched) {
        free(wave_of); free(count); free(fill); free(sched);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return NULL;
    }
    for (uint32_t i = 0; i < g->node_count; i++) count[wave_of[g->nodes[i]->id]]++;
    sched->waves = (lancius_wave*)malloc(sizeof(lancius_wave) * waves);
    if (!sched->waves) {
        free(wave_of); free(count); free(fill); free(sched);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return NULL;
    }
    sched->wave_count = waves;
    for (uint32_t w = 0; w < waves; w++) {
        sched->waves[w].node_count = count[w];
        sched->waves[w].nodes = count[w] ? (lancius_node**)malloc(sizeof(lancius_node*) * count[w]) : NULL;
        if (count[w] && !sched->waves[w].nodes) {
            free(wave_of); free(count); free(fill);
            lancius_schedule_destroy(sched);
            lancius_set_error(LANCIUS_ERROR_OOM);
            return NULL;
        }
    }
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        uint32_t w = wave_of[n->id];
        sched->waves[w].nodes[fill[w]++] = n;
    }
    free(wave_of); free(count); free(fill);
    return sched;
}
