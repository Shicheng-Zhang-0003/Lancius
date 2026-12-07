#include "cache.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HASH_TAG(addr, size) ((addr) % (size))

/* =========================================================================
 * L1 Cache (fully associative, small)
 * ========================================================================= */

void l1_init(l1_cache_t *c, size_t size_lines) {
    c->lines = calloc(size_lines, sizeof(cache_line_t));
    c->size_lines = size_lines;
    c->hits = 0;
    c->misses = 0;
    c->counter = 0;
    for (size_t i = 0; i < size_lines; i++) {
        c->lines[i].tag = 0xFFFFFFFFu;
        c->lines[i].valid = 0;
        c->lines[i].dirty = 0;
        c->lines[i].lru_counter = 0;
    }
}

void l1_free(l1_cache_t *c) {
    free(c->lines);
    c->lines = NULL;
    c->size_lines = 0;
}

int l1_read(l1_cache_t *c, uint32_t addr, double *out_data) {
    uint32_t tag = HASH_TAG(addr, c->size_lines);
    for (size_t i = 0; i < c->size_lines; i++) {
        if (c->lines[i].valid && c->lines[i].tag == tag) {
            c->hits++;
            c->lines[i].lru_counter = c->counter++;
            memcpy(out_data, c->lines[i].data, CACHE_LINE_BYTES);
            return 1;
        }
    }
    c->misses++;
    return 0;
}

void l1_write(l1_cache_t *c, uint32_t addr, const double *data) {
    uint32_t tag = HASH_TAG(addr, c->size_lines);

    /* Find existing line or allocate LRU */
    int target = -1;
    uint64_t min_lru = c->lines[0].lru_counter;
    for (size_t i = 0; i < c->size_lines; i++) {
        if (c->lines[i].valid && c->lines[i].tag == tag) {
            target = (int)i;
            break;
        }
        if (!c->lines[i].valid) {
            target = (int)i;
            break;
        }
        if (c->lines[i].lru_counter < min_lru) {
            min_lru = c->lines[i].lru_counter;
            target = (int)i;
        }
    }

    if (target < 0) target = 0;

    c->lines[target].tag = tag;
    memcpy(c->lines[target].data, data, CACHE_LINE_BYTES);
    c->lines[target].valid = 1;
    c->lines[target].dirty = 0;
    c->lines[target].lru_counter = c->counter++;
}

void l1_invalidate(l1_cache_t *c, uint32_t addr) {
    uint32_t tag = HASH_TAG(addr, c->size_lines);
    for (size_t i = 0; i < c->size_lines; i++) {
        if (c->lines[i].valid && c->lines[i].tag == tag) {
            c->lines[i].valid = 0;
            break;
        }
    }
}

void l1_stats(const l1_cache_t *c, size_t *hits, size_t *misses) {
    *hits = c->hits;
    *misses = c->misses;
}

void l1_reset(l1_cache_t *c) {
    c->hits = 0;
    c->misses = 0;
    c->counter = 0;
    for (size_t i = 0; i < c->size_lines; i++) {
        c->lines[i].valid = 0;
        c->lines[i].tag = 0xFFFFFFFFu;
    }
}

/* =========================================================================
 * L2 Cache (larger, set-associative simulation via direct-mapped)
 * ========================================================================= */

void l2_init(l2_cache_t *c, size_t size_lines) {
    c->tags = calloc(size_lines, sizeof(uint32_t));
    c->data = calloc(size_lines * BATCH_SIZE * FEAT_DIM, sizeof(double));
    c->valid = calloc(size_lines, sizeof(int));
    c->dirty = calloc(size_lines, sizeof(int));
    c->lru = calloc(size_lines, sizeof(uint64_t));
    c->size_lines = size_lines;
    c->hits = 0;
    c->misses = 0;
    for (size_t i = 0; i < size_lines; i++) {
        c->tags[i] = 0xFFFFFFFFu;
        c->valid[i] = 0;
        c->dirty[i] = 0;
        c->lru[i] = 0;
    }
}

void l2_free(l2_cache_t *c) {
    free(c->tags);
    free(c->data);
    free(c->valid);
    free(c->dirty);
    free(c->lru);
    c->tags = NULL;
    c->data = NULL;
    c->valid = NULL;
    c->dirty = NULL;
    c->lru = NULL;
    c->size_lines = 0;
}

int l2_read(l2_cache_t *c, uint32_t addr, double *out_data) {
    uint32_t tag = HASH_TAG(addr, c->size_lines);
    size_t idx = tag; /* direct-mapped */
    if (c->valid[idx] && c->tags[idx] == tag) {
        c->hits++;
        c->lru[idx] = c->hits + c->misses; /* simple access counter */
        memcpy(out_data, c->data + idx * BATCH_SIZE * FEAT_DIM, CACHE_LINE_BYTES);
        return 1;
    }
    c->misses++;
    return 0;
}

void l2_write(l2_cache_t *c, uint32_t addr, const double *data) {
    uint32_t tag = HASH_TAG(addr, c->size_lines);
    size_t idx = tag;

    c->tags[idx] = tag;
    memcpy(c->data + idx * BATCH_SIZE * FEAT_DIM, data, CACHE_LINE_BYTES);
    c->valid[idx] = 1;
    c->dirty[idx] = 0;
    c->lru[idx] = c->hits + c->misses;
}

void l2_stats(const l2_cache_t *c, size_t *hits, size_t *misses) {
    *hits = c->hits;
    *misses = c->misses;
}

void l2_reset(l2_cache_t *c) {
    c->hits = 0;
    c->misses = 0;
    for (size_t i = 0; i < c->size_lines; i++) {
        c->valid[i] = 0;
        c->tags[i] = 0xFFFFFFFFu;
    }
}

/* =========================================================================
 * Combined Memory Hierarchy
 * ========================================================================= */

void mem_init(memory_hierarchy_t *m, size_t l1_lines, size_t l2_lines) {
    l1_init(&m->l1, l1_lines);
    l2_init(&m->l2, l2_lines);
}

void mem_free(memory_hierarchy_t *m) {
    l1_free(&m->l1);
    l2_free(&m->l2);
}

int mem_read(memory_hierarchy_t *m, uint32_t addr, double *out_data) {
    /* L1 first */
    if (l1_read(&m->l1, addr, out_data)) return 1;
    /* L2 */
    if (l2_read(&m->l2, addr, out_data)) {
        l1_write(&m->l1, addr, out_data); /* promote to L1 */
        return 1;
    }
    /* Main memory not implemented - return miss */
    return 0;
}

void mem_write(memory_hierarchy_t *m, uint32_t addr, const double *data) {
    l1_write(&m->l1, addr, data);
    l2_write(&m->l2, addr, data);
}

void mem_stats(const memory_hierarchy_t *m) {
    size_t l1_h, l1_m, l2_h, l2_m;
    l1_stats(&m->l1, &l1_h, &l1_m);
    l2_stats(&m->l2, &l2_h, &l2_m);
    printf("Cache Stats:\n");
    printf("  L1: hits=%zu misses=%zu\n", l1_h, l1_m);
    printf("  L2: hits=%zu misses=%zu\n", l2_h, l2_m);
}

void mem_reset(memory_hierarchy_t *m) {
    l1_reset(&m->l1);
    l2_reset(&m->l2);
}