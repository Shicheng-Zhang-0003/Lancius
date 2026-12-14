#include "lancius/lancius_shape_cache.h"
#include "lancius/lancius_error.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t hash;
    size_t* sig;      /* [sig_len] */
    size_t sig_len;
    lancius_memory_plan* plan;
    uint64_t age;
    int used;
} shape_entry;

struct lancius_shape_cache {
    lancius_graph* g;         /* borrowed */
    lancius_schedule* sched;  /* borrowed */
    shape_entry* entries;
    size_t cap;
    uint64_t tick;
    size_t hits;
    size_t misses;
};

lancius_shape_cache* lancius_shape_cache_create(lancius_graph* g, lancius_schedule* sched,
                                                size_t capacity) {
    if (!g || !sched || capacity == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }
    lancius_shape_cache* c = (lancius_shape_cache*)calloc(1, sizeof(*c));
    if (!c) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    c->entries = (shape_entry*)calloc(capacity, sizeof(shape_entry));
    if (!c->entries) { free(c); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    c->g = g;
    c->sched = sched;
    c->cap = capacity;
    return c;
}

void lancius_shape_cache_destroy(lancius_shape_cache* cache) {
    if (!cache) return;
    for (size_t i = 0; i < cache->cap; i++) {
        free(cache->entries[i].sig);
        if (cache->entries[i].plan) lancius_memory_plan_destroy(cache->entries[i].plan);
    }
    free(cache->entries);
    free(cache);
}

size_t lancius_shape_cache_hits(const lancius_shape_cache* cache) { return cache ? cache->hits : 0; }
size_t lancius_shape_cache_misses(const lancius_shape_cache* cache) { return cache ? cache->misses : 0; }

static uint64_t sig_hash(const size_t* sig, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)sig[i];
        h *= 1099511628211ull;
    }
    return h;
}

lancius_memory_plan* lancius_shape_cache_get(lancius_shape_cache* cache,
                                             const size_t* const* shapes,
                                             const uint8_t* ndims, size_t n_inputs) {
    if (!cache || (!shapes && n_inputs) || (!ndims && n_inputs)) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL;
    }

    /* INPUT nodes in graph order define the signature layout. */
    size_t ninputs = 0;
    for (uint32_t i = 0; i < cache->g->node_count; i++)
        if (cache->g->nodes[i] && cache->g->nodes[i]->op == LANCIUS_OP_INPUT) ninputs++;
    if (n_inputs != ninputs) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return NULL; }

    size_t sig_len = 0;
    for (size_t i = 0; i < n_inputs; i++) {
        if (ndims[i] == 0 || ndims[i] > 4 || !shapes[i]) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }
        sig_len += 1 + ndims[i];
    }
    size_t* sig = (size_t*)malloc(sig_len * sizeof(size_t));
    if (!sig) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    size_t at = 0, k = 0;
    for (uint32_t i = 0; i < cache->g->node_count; i++) {
        lancius_node* n = cache->g->nodes[i];
        if (!n || n->op != LANCIUS_OP_INPUT) continue;
        if (lancius_node_set_input_shape(n, ndims[k], shapes[k]) != 0) { free(sig); return NULL; }
        sig[at++] = ndims[k];
        for (uint8_t d = 0; d < ndims[k]; d++) sig[at++] = shapes[k][d];
        k++;
    }
    if (lancius_graph_propagate_shapes(cache->g) != 0) { free(sig); return NULL; }

    uint64_t hash = sig_hash(sig, sig_len);
    for (size_t i = 0; i < cache->cap; i++) {
        shape_entry* e = &cache->entries[i];
        if (!e->used || e->hash != hash || e->sig_len != sig_len) continue;
        if (memcmp(e->sig, sig, sig_len * sizeof(size_t)) != 0) continue;
        e->age = ++cache->tick;
        cache->hits++;
        free(sig);
        return e->plan;
    }

    cache->misses++;
    lancius_memory_plan* plan = lancius_build_memory_plan(cache->sched, cache->g);
    if (!plan) { free(sig); return NULL; }

    /* FIFO replacement: the least recently used entry loses. */
    shape_entry* victim = &cache->entries[0];
    for (size_t i = 1; i < cache->cap; i++)
        if (!cache->entries[i].used || cache->entries[i].age < victim->age) victim = &cache->entries[i];
    if (victim->plan) lancius_memory_plan_destroy(victim->plan);
    free(victim->sig);
    victim->hash = hash;
    victim->sig = sig;
    victim->sig_len = sig_len;
    victim->plan = plan;
    victim->age = ++cache->tick;
    victim->used = 1;
    return plan;
}
