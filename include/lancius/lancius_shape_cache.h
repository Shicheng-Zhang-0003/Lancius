/**
 * @file lancius_shape_cache.h
 * @brief Per-shape memory plans for a respecialized graph.
 *
 * Dynamic shapes re-derive node shapes from new INPUT shapes; the static
 * (pooled) executor then needs a memory plan for that shape. Planning is
 * cheap but not free, and in a serving loop the same few shapes recur, so
 * this cache keys plans by the concatenated INPUT shape signature.
 *
 * The cache respecializes the graph on every call (cheap) so the graph always
 * matches the returned plan. Plans are owned by the cache and borrowed by the
 * caller until their entry is evicted; attach one to a schedule with
 * lancius_schedule_attach_pool() and run the static executor.
 */
#ifndef LANCIUS_SHAPE_CACHE_H
#define LANCIUS_SHAPE_CACHE_H

#include "lancius/lancius_ir.h"
#include "lancius/lancius_scheduler.h"
#include "lancius/lancius_memory_planner.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lancius_shape_cache lancius_shape_cache;

/* `capacity` plan entries (>= 1). The graph and schedule are borrowed. */
lancius_shape_cache* lancius_shape_cache_create(lancius_graph* g, lancius_schedule* sched,
                                                size_t capacity);
void lancius_shape_cache_destroy(lancius_shape_cache* cache);

/*
 * Apply `shapes` (one per INPUT node, in graph order) to the graph, propagate
 * shapes, and return the cached memory plan for that signature (building it
 * on miss). Returns NULL with a thread-local error on a bad input count, an
 * invalid shape, or allocation failure.
 */
lancius_memory_plan* lancius_shape_cache_get(lancius_shape_cache* cache,
                                             const size_t* const* shapes,
                                             const uint8_t* ndims, size_t n_inputs);
size_t lancius_shape_cache_hits(const lancius_shape_cache* cache);
size_t lancius_shape_cache_misses(const lancius_shape_cache* cache);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_SHAPE_CACHE_H */
