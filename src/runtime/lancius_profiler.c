#include "lancius/lancius_profiler.h"
#include "lancius/lancius_error.h"
#include "lancius/lancius_op_registry.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PROF_MAX ((size_t)LANCIUS_OP_CE_TOKENS_ROWS_BWD + 1)

struct lancius_profiler {
    uint64_t count[PROF_MAX];
    uint64_t ns[PROF_MAX];
    uint64_t total_ns;
    size_t ops_seen;
};

lancius_profiler* lancius_profiler_create(void) {
    lancius_profiler* p = (lancius_profiler*)calloc(1, sizeof(*p));
    if (!p) lancius_set_error(LANCIUS_ERROR_OOM);
    return p;
}

void lancius_profiler_destroy(lancius_profiler* p) {
    free(p);
}

void lancius_profiler_reset(lancius_profiler* p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
}

void lancius_profiler_record(lancius_profiler* p, lancius_opcode op, uint64_t ns) {
    if (!p) return;
    if ((int)op < 0 || (size_t)op >= PROF_MAX) return;
    if (p->count[op] == 0) p->ops_seen++;
    p->count[op]++;
    p->ns[op] += ns;
    p->total_ns += ns;
}

uint64_t lancius_profiler_count(const lancius_profiler* p, lancius_opcode op) {
    if (!p || (int)op < 0 || (size_t)op >= PROF_MAX) return 0;
    return p->count[op];
}

uint64_t lancius_profiler_ns(const lancius_profiler* p, lancius_opcode op) {
    if (!p || (int)op < 0 || (size_t)op >= PROF_MAX) return 0;
    return p->ns[op];
}

uint64_t lancius_profiler_total_ns(const lancius_profiler* p) {
    return p ? p->total_ns : 0;
}

size_t lancius_profiler_ops_seen(const lancius_profiler* p) {
    return p ? p->ops_seen : 0;
}

int lancius_profiler_report(const lancius_profiler* p, FILE* out) {
    if (!p || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    /* Sorted by total time: an insertion sort over the ops actually seen. */
    uint32_t order[PROF_MAX];
    size_t n = 0;
    for (uint32_t op = 0; op < (uint32_t)PROF_MAX; op++)
        if (p->count[op]) order[n++] = op;
    for (size_t i = 1; i < n; i++) {
        uint32_t key = order[i];
        size_t j = i;
        while (j > 0 && p->ns[order[j - 1]] < p->ns[key]) { order[j] = order[j - 1]; j--; }
        order[j] = key;
    }

    fprintf(out, "%-24s %8s %14s %10s\n", "op", "calls", "total_us", "pct");
    for (size_t i = 0; i < n; i++) {
        uint32_t op = order[i];
        const char* name = lancius_op_name((lancius_opcode)op);
        double pct = p->total_ns ? 100.0 * (double)p->ns[op] / (double)p->total_ns : 0.0;
        fprintf(out, "%-24s %8llu %14.1f %9.1f%%\n", name ? name : "?",
                (unsigned long long)p->count[op], (double)p->ns[op] / 1000.0, pct);
    }
    fprintf(out, "%-24s %8s %14.1f\n", "TOTAL", "",
            (double)p->total_ns / 1000.0);
    return (int)n;
}
