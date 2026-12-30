#ifndef LANCIUS_SCHEDULER_INTERNAL_H
#define LANCIUS_SCHEDULER_INTERNAL_H

#include "lancius/lancius_scheduler.h"
#include "lancius/lancius_profiler.h"
#include <stdint.h>

/* Op-dispatch entry points (lancius_scheduler_dispatch.c). */
void execute_node_math(lancius_node* n);
uint64_t profile_clock_ns(void);

#endif
