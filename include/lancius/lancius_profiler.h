/**
 * @file lancius_profiler.h
 * @brief Per-op timing for schedule execution.
 *
 * A profiler aggregates wall time and call counts per opcode. Timing is
 * opt-in: the scheduler reads a thread-local profiler pointer, so an
 * unprofiled execution pays one TLS read per node and nothing else.
 *
 * The clock is CLOCK_MONOTONIC (never wall time), so results are monotone
 * and immune to clock changes. Times are in nanoseconds.
 *
 * Not thread-safe: one profiler per thread (the parallel executor profiles
 * only the serial path).
 */
#ifndef LANCIUS_PROFILER_H
#define LANCIUS_PROFILER_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "lancius/lancius_ir.h"
#include "lancius/lancius_scheduler.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lancius_profiler lancius_profiler;

lancius_profiler* lancius_profiler_create(void);
void lancius_profiler_destroy(lancius_profiler* p);

/* Clears every entry and the running totals. */
void lancius_profiler_reset(lancius_profiler* p);

/* Record one execution of `op` that took `ns` nanoseconds. */
void lancius_profiler_record(lancius_profiler* p, lancius_opcode op, uint64_t ns);

/* Per-op accessors: count and total nanoseconds (0 when never recorded). */
uint64_t lancius_profiler_count(const lancius_profiler* p, lancius_opcode op);
uint64_t lancius_profiler_ns(const lancius_profiler* p, lancius_opcode op);
uint64_t lancius_profiler_total_ns(const lancius_profiler* p);
size_t lancius_profiler_ops_seen(const lancius_profiler* p);

/* Pretty table to `out`, sorted by total time (descending). Returns the
 * number of op rows written, or -1 on an invalid stream. */
int lancius_profiler_report(const lancius_profiler* p, FILE* out);

/*
 * Execute `schedule` exactly like lancius_schedule_execute(), recording each
 * node's time into `p` (when non-NULL). Outputs are bit-identical to the
 * unprofiled run: timing never changes the math.
 */
void lancius_schedule_execute_profiled(lancius_schedule* schedule,
                                       lancius_arena* scratch,
                                       lancius_profiler* p);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_PROFILER_H */
