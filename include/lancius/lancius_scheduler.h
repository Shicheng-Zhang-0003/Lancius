/**
 * @file lancius_scheduler.h
 * @brief Wave Scheduler: Topological dependency grouping and parallel execution dispatch.
 */
#ifndef Lancius_LANCIUS_SCHEDULER_H
#define Lancius_LANCIUS_SCHEDULER_H
#include "lancius/lancius_ir.h"
#include <stdio.h>
#include "lancius/lancius_threadpool.h"

typedef struct { lancius_node** nodes; uint32_t node_count; } lancius_wave;
struct lancius_memory_plan;
typedef struct { lancius_wave* waves; uint32_t wave_count; struct lancius_memory_plan* plan; void* static_pool; } lancius_schedule;

lancius_schedule* lancius_ir_schedule(const lancius_graph* g);

/*
 * Debug execution with anomaly detection: after every node, its output is
 * scanned for NaN/Inf; the first offender is reported to `err` (node id and
 * opcode) and the run stops with LANCIUS_ERROR_NUMERICAL. Without this mode a
 * NaN propagates silently, which makes a bad training step very hard to
 * attribute. Costs O(elements) per node, so it is debug-only.
 */
void lancius_schedule_execute_anomaly(lancius_schedule* schedule, lancius_arena* scratch,
                                      FILE* err);
/*
 * Insertion-ordered variant: waves are monotone in the graph's node order and
 * each node sits strictly after its inputs. This preserves a deliberately
 * constructed order (e.g. checkpoint recompute just before its VJPs) at the
 * cost of parallelism. Requires a topologically ordered graph.
 */
lancius_schedule* lancius_ir_schedule_ordered(const lancius_graph* g);
void lancius_schedule_execute(lancius_schedule* schedule, lancius_arena* scratch);
void lancius_schedule_execute_parallel(lancius_schedule* schedule, lancius_arena* scratch, lancius_pool* pool);
void lancius_schedule_destroy(lancius_schedule* schedule);
size_t lancius_schedule_peak_memory(lancius_schedule* schedule);

typedef struct {
    size_t peak_memory_bytes;
    size_t total_allocs;
    size_t tensor_count;
} lancius_liveness_profile;

lancius_liveness_profile lancius_analyze_liveness(const lancius_graph* g);

void lancius_schedule_execute_static(lancius_schedule* schedule, void* flat_buffer);
/* v11S H2: bounded variant validates buffer size before writing */
void lancius_schedule_execute_static_bounded(lancius_schedule* schedule, void* flat_buffer, size_t buffer_size);
size_t lancius_schedule_static_memory_required(lancius_schedule* schedule);
void lancius_schedule_attach_pool(lancius_schedule* schedule, void* flat_buffer, struct lancius_memory_plan* plan);
#endif
