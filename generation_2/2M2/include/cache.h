#ifndef LANCIUS_2M2_CACHE_H
#define LANCIUS_2M2_CACHE_H

#include <stddef.h>
#include <stdint.h>
#include "isa.h"

#define CACHE_LINE_BYTES (BATCH_ELEMS * sizeof(double))

typedef struct {
    uint32_t tag;
    double   data[BATCH_SIZE][FEAT_DIM];
    int      valid;
    int      dirty;
    uint64_t lru_counter;
} cache_line_t;

typedef struct {
    cache_line_t *lines;
    size_t        size_lines;
    size_t        hits;
    size_t        misses;
    uint64_t      counter;
} l1_cache_t;

typedef struct {
    uint32_t *tags;
    double   *data;      /* size_lines * BATCH_SIZE * FEAT_DIM */
    int      *valid;
    int      *dirty;
    uint64_t *lru;
    size_t    size_lines;
    size_t    hits;
    size_t    misses;
} l2_cache_t;

typedef struct {
    l1_cache_t l1;
    l2_cache_t l2;
} memory_hierarchy_t;

/* L1 functions */
void  l1_init(l1_cache_t *c, size_t size_lines);
void  l1_free(l1_cache_t *c);
int   l1_read(l1_cache_t *c, uint32_t addr, double *out_data);
void  l1_write(l1_cache_t *c, uint32_t addr, const double *data);
void  l1_invalidate(l1_cache_t *c, uint32_t addr);
void  l1_stats(const l1_cache_t *c, size_t *hits, size_t *misses);
void  l1_reset(l1_cache_t *c);

/* L2 functions */
void  l2_init(l2_cache_t *c, size_t size_lines);
void  l2_free(l2_cache_t *c);
int   l2_read(l2_cache_t *c, uint32_t addr, double *out_data);
void  l2_write(l2_cache_t *c, uint32_t addr, const double *data);
void  l2_stats(const l2_cache_t *c, size_t *hits, size_t *misses);
void  l2_reset(l2_cache_t *c);

/* Combined memory hierarchy */
void  mem_init(memory_hierarchy_t *m, size_t l1_lines, size_t l2_lines);
void  mem_free(memory_hierarchy_t *m);
int   mem_read(memory_hierarchy_t *m, uint32_t addr, double *out_data);
void  mem_write(memory_hierarchy_t *m, uint32_t addr, const double *data);
void  mem_stats(const memory_hierarchy_t *m);
void  mem_reset(memory_hierarchy_t *m);

#endif /* LANCIUS_2M2_CACHE_H */