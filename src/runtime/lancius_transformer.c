#include "lancius/lancius_transformer.h"
#include "lancius/lancius_ir.h"
#include "lancius/lancius_kernels.h"
#include "lancius/lancius_error.h"

#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* v12R1: the KV-cache is NOT thread-safe — all access must be serialized
 * by the caller (see lancius_transformer.h SYNCHRONIZATION CONTRACT). */
struct lancius_kv_cache {
    size_t max_seq_len;
    size_t batch;
    size_t* seq_lens; /* [batch]: per-sequence active length */
    size_t n_heads;
    size_t head_dim;
    size_t hidden_size;
    lancius_dtype dtype;

    /*
     * Contiguous mode: FP64 buffers [batch, max_seq_len, n_heads, head_dim].
     * Paged mode: the same k/v fields hold a block pool of
     * [pool_cap, block_size, n_heads, head_dim].
     */
    double* k;
    double* v;
    /* FP32 storage (dtype == LANCIUS_DTYPE_FP32): the same logical layout,
     * half the bytes. The scheduler widens on read. */
    float* kf;
    float* vf;

    /* Paged mode only. */
    int paged;
    size_t block_size;
    size_t blocks_per_seq;
    size_t pool_blocks;   /* high-water mark of handed-out block ids */
    size_t pool_cap;      /* allocated blocks */
    uint32_t* block_table; /* [batch * blocks_per_seq], UINT32_MAX = unassigned */
    uint32_t* free_list;  /* freed block ids */
    size_t free_count;
};

static size_t kv_total_blocks(const lancius_kv_cache* c) {
    return c->batch * c->blocks_per_seq;
}

static lancius_kv_cache* kv_cache_alloc(size_t max_seq_len, size_t n_heads,
                                        size_t head_dim, lancius_dtype dtype,
                                        size_t batch) {
    if (max_seq_len == 0 || n_heads == 0 || head_dim == 0 || batch == 0) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
        return NULL;
    }

    if (dtype != LANCIUS_DTYPE_FP64 && dtype != LANCIUS_DTYPE_FP32) {
        lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_DTYPE);
        return NULL;
    }

    /*
     * v11A2 Section 6:
     * RoPE requires an even head dimension.
     */
    if ((head_dim % 2) != 0) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
        return NULL;
    }

    if (n_heads > SIZE_MAX / head_dim) {
        lancius_set_error(LANCIUS_ERROR_OVERFLOW);
        return NULL;
    }

    size_t hidden_size = n_heads * head_dim;

    if (hidden_size == 0 || max_seq_len > SIZE_MAX / hidden_size) {
        lancius_set_error(LANCIUS_ERROR_OVERFLOW);
        return NULL;
    }

    lancius_kv_cache* cache = (lancius_kv_cache*)calloc(1, sizeof(lancius_kv_cache));
    if (!cache) {
        lancius_set_error(LANCIUS_ERROR_OOM);
        return NULL;
    }

    cache->max_seq_len = max_seq_len;
    cache->batch = batch;
    cache->n_heads = n_heads;
    cache->head_dim = head_dim;
    cache->hidden_size = hidden_size;
    cache->dtype = dtype;

    size_t per_seq = max_seq_len * hidden_size;
    if (batch > SIZE_MAX / per_seq) { free(cache); lancius_set_error(LANCIUS_ERROR_OVERFLOW); return NULL; }
    size_t total_elems = batch * per_seq;
    /* Despot truth: free the half-built cache instead of leaking it. */
    if (total_elems > SIZE_MAX / sizeof(double)) { free(cache); lancius_set_error(LANCIUS_ERROR_OVERFLOW); return NULL; }

    cache->seq_lens = (size_t*)calloc(batch, sizeof(size_t));
    if (dtype == LANCIUS_DTYPE_FP32) {
        cache->kf = (float*)calloc(total_elems, sizeof(float));
        cache->vf = (float*)calloc(total_elems, sizeof(float));
    } else {
        cache->k = (double*)calloc(total_elems, sizeof(double));
        cache->v = (double*)calloc(total_elems, sizeof(double));
    }

    if (!cache->seq_lens || (dtype == LANCIUS_DTYPE_FP32 ? (!cache->kf || !cache->vf)
                                                        : (!cache->k || !cache->v))) {
        free(cache->seq_lens);
        free(cache->k); free(cache->v);
        free(cache->kf); free(cache->vf);
        free(cache);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return NULL;
    }

    return cache;
}

lancius_kv_cache* lancius_kv_cache_create(
    size_t max_seq_len,
    size_t n_heads,
    size_t head_dim,
    lancius_dtype dtype
) {
    return kv_cache_alloc(max_seq_len, n_heads, head_dim, dtype, 1);
}

lancius_kv_cache* lancius_kv_cache_create_batched(
    size_t max_seq_len,
    size_t n_heads,
    size_t head_dim,
    lancius_dtype dtype,
    size_t batch
) {
    return kv_cache_alloc(max_seq_len, n_heads, head_dim, dtype, batch);
}

lancius_kv_cache* lancius_kv_cache_create_paged(
    size_t max_seq_len,
    size_t n_heads,
    size_t head_dim,
    lancius_dtype dtype,
    size_t batch,
    size_t block_size
) {
    if (block_size == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }
    if (dtype != LANCIUS_DTYPE_FP64) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_DTYPE); return NULL; }
    lancius_kv_cache* c = kv_cache_alloc(max_seq_len, n_heads, head_dim, dtype, batch);
    if (!c) return NULL;
    size_t bps = (max_seq_len + block_size - 1) / block_size;
    if (bps == 0 || batch > SIZE_MAX / bps) {
        lancius_kv_cache_destroy(c);
        lancius_set_error(LANCIUS_ERROR_OVERFLOW);
        return NULL;
    }
    c->block_table = (uint32_t*)malloc(batch * bps * sizeof(uint32_t));
    c->free_list = (uint32_t*)malloc(batch * bps * sizeof(uint32_t));
    if (!c->block_table || !c->free_list) {
        lancius_kv_cache_destroy(c);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return NULL;
    }
    for (size_t i = 0; i < batch * bps; i++) c->block_table[i] = UINT32_MAX;
    c->paged = 1;
    c->block_size = block_size;
    c->blocks_per_seq = bps;
    /* The pool starts empty and grows on demand; this is the memory win. */
    free(c->k);
    free(c->v);
    c->k = NULL;
    c->v = NULL;
    return c;
}

int lancius_kv_cache_is_paged(const lancius_kv_cache* cache) {
    return cache ? cache->paged : 0;
}

size_t lancius_kv_cache_block_size(const lancius_kv_cache* cache) {
    return (cache && cache->paged) ? cache->block_size : 0;
}

size_t lancius_kv_cache_blocks_per_seq(const lancius_kv_cache* cache) {
    return (cache && cache->paged) ? cache->blocks_per_seq : 0;
}

const uint32_t* lancius_kv_cache_block_table(const lancius_kv_cache* cache, size_t index) {
    if (!cache || !cache->paged || index >= cache->batch) return NULL;
    return cache->block_table + index * cache->blocks_per_seq;
}

const void* lancius_kv_cache_k_pool(const lancius_kv_cache* cache, size_t* blocks_out) {
    if (!cache || !cache->paged) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }
    if (blocks_out) *blocks_out = cache->pool_cap;
    return cache->k;
}

const void* lancius_kv_cache_v_pool(const lancius_kv_cache* cache, size_t* blocks_out) {
    if (!cache || !cache->paged) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }
    if (blocks_out) *blocks_out = cache->pool_cap;
    return cache->v;
}

size_t lancius_kv_cache_blocks_used(const lancius_kv_cache* cache) {
    return (cache && cache->paged) ? cache->pool_blocks - cache->free_count : 0;
}

size_t lancius_kv_cache_blocks_capacity(const lancius_kv_cache* cache) {
    return (cache && cache->paged) ? cache->pool_cap : 0;
}

/* Pop a free block or grow the pool. Returns -1 when the cache is full. */
static int paged_block_alloc(lancius_kv_cache* c) {
    if (c->free_count > 0) return (int)c->free_list[--c->free_count];
    if (c->pool_blocks >= kv_total_blocks(c)) return -1;
    if (c->pool_blocks >= c->pool_cap) {
        size_t cap = c->pool_cap ? c->pool_cap * 2 : 4;
        if (cap > kv_total_blocks(c)) cap = kv_total_blocks(c);
        size_t block_elems = c->block_size * c->hidden_size;
        if (block_elems == 0 || cap > SIZE_MAX / block_elems ||
            cap * block_elems > SIZE_MAX / sizeof(double)) return -1;
        double* nk = (double*)realloc(c->k, cap * block_elems * sizeof(double));
        if (!nk) return -1;
        c->k = nk;
        double* nv = (double*)realloc(c->v, cap * block_elems * sizeof(double));
        if (!nv) return -1;
        c->v = nv;
        c->pool_cap = cap;
    }
    return (int)c->pool_blocks++;
}

static int paged_append_at(lancius_kv_cache* c, size_t b, const double* k, const double* v,
                           size_t num_tokens) {
    for (size_t t = 0; t < num_tokens; t++) {
        size_t pos = c->seq_lens[b] + t;
        size_t bi = pos / c->block_size;
        size_t slot = pos % c->block_size;
        uint32_t blk = c->block_table[b * c->blocks_per_seq + bi];
        if (blk == UINT32_MAX) {
            int nb = paged_block_alloc(c);
            if (nb < 0) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
            blk = (uint32_t)nb;
            c->block_table[b * c->blocks_per_seq + bi] = blk;
        }
        size_t dst = (blk * c->block_size + slot) * c->hidden_size;
        memcpy(c->k + dst, k + t * c->hidden_size, c->hidden_size * sizeof(double));
        memcpy(c->v + dst, v + t * c->hidden_size, c->hidden_size * sizeof(double));
    }
    c->seq_lens[b] += num_tokens;
    return 0;
}

void lancius_kv_cache_destroy(lancius_kv_cache* cache) {
    if (!cache) {
        return;
    }

    free(cache->seq_lens);
    free(cache->block_table);
    free(cache->free_list);
    free(cache->k);
    free(cache->v);
    free(cache->kf);
    free(cache->vf);
    free(cache);
}

int lancius_kv_cache_reset_at(lancius_kv_cache* cache, size_t index) {
    if (!cache) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (index >= cache->batch) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (cache->paged) {
        for (size_t i = 0; i < cache->blocks_per_seq; i++) {
            uint32_t blk = cache->block_table[index * cache->blocks_per_seq + i];
            if (blk != UINT32_MAX) {
                cache->block_table[index * cache->blocks_per_seq + i] = UINT32_MAX;
                cache->free_list[cache->free_count++] = blk;
            }
        }
    }
    cache->seq_lens[index] = 0;
    return 0;
}

void lancius_kv_cache_reset(lancius_kv_cache* cache) {
    if (!cache) {
        return;
    }
    if (cache->paged) {
        for (size_t b = 0; b < cache->batch; b++) (void)lancius_kv_cache_reset_at(cache, b);
        return;
    }
    memset(cache->seq_lens, 0, cache->batch * sizeof(size_t));
}

size_t lancius_kv_cache_batch(const lancius_kv_cache* cache) {
    return cache ? cache->batch : 0;
}

size_t lancius_kv_cache_seq_len_at(const lancius_kv_cache* cache, size_t index) {
    if (!cache || index >= cache->batch) return 0;
    return cache->seq_lens[index];
}

size_t lancius_kv_cache_next_position_at(const lancius_kv_cache* cache, size_t index) {
    return lancius_kv_cache_seq_len_at(cache, index);
}

const void* lancius_kv_cache_k_buffer_at(const lancius_kv_cache* cache, size_t index,
                                         size_t* active_seq_len) {
    if (!cache || index >= cache->batch) { lancius_set_error(LANCIUS_ERROR_LIMIT); return NULL; }
    if (cache->paged) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP); return NULL; }
    if (active_seq_len) *active_seq_len = cache->seq_lens[index];
    return cache->k + index * cache->max_seq_len * cache->hidden_size;
}

const void* lancius_kv_cache_v_buffer_at(const lancius_kv_cache* cache, size_t index,
                                         size_t* active_seq_len) {
    if (!cache || index >= cache->batch) { lancius_set_error(LANCIUS_ERROR_LIMIT); return NULL; }
    if (cache->paged) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP); return NULL; }
    if (active_seq_len) *active_seq_len = cache->seq_lens[index];
    return cache->v + index * cache->max_seq_len * cache->hidden_size;
}

int lancius_kv_cache_copy_at(lancius_kv_cache* dst, size_t dst_index,
                             const lancius_kv_cache* src, size_t src_index) {
    if (!dst || !src) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (dst_index >= dst->batch || src_index >= src->batch) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (dst->n_heads != src->n_heads || dst->head_dim != src->head_dim ||
        dst->max_seq_len != src->max_seq_len || dst->paged != src->paged ||
        (dst->paged && dst->block_size != src->block_size)) {
        lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
        return -1;
    }
    size_t len = src->seq_lens[src_index];
    if (dst == src && dst_index == src_index) return 0;
    if (lancius_kv_cache_reset_at(dst, dst_index) != 0) return -1;

    if (!dst->paged) {
        size_t base_d = dst_index * dst->max_seq_len * dst->hidden_size;
        size_t base_s = src_index * src->max_seq_len * src->hidden_size;
        memcpy(dst->k + base_d, src->k + base_s, len * dst->hidden_size * sizeof(double));
        memcpy(dst->v + base_d, src->v + base_s, len * dst->hidden_size * sizeof(double));
    } else {
        size_t nblocks = (len + dst->block_size - 1) / dst->block_size;
        for (size_t bi = 0; bi < nblocks; bi++) {
            uint32_t sblk = src->block_table[src_index * src->blocks_per_seq + bi];
            if (sblk == UINT32_MAX) break;
            int dblk = paged_block_alloc(dst);
            if (dblk < 0) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
            dst->block_table[dst_index * dst->blocks_per_seq + bi] = (uint32_t)dblk;
            size_t off_d = (size_t)dblk * dst->block_size * dst->hidden_size;
            size_t off_s = (size_t)sblk * src->block_size * src->hidden_size;
            memcpy(dst->k + off_d, src->k + off_s, dst->block_size * dst->hidden_size * sizeof(double));
            memcpy(dst->v + off_d, src->v + off_s, dst->block_size * dst->hidden_size * sizeof(double));
        }
    }
    dst->seq_lens[dst_index] = len;
    return 0;
}

int lancius_kv_cache_append_batched(
    lancius_kv_cache* cache,
    const void* k,
    const void* v,
    size_t num_tokens
) {
    if (!cache || !k || !v || num_tokens == 0) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return -1;
    }
    if (cache->dtype != LANCIUS_DTYPE_FP64 && cache->dtype != LANCIUS_DTYPE_FP32) {
        lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_DTYPE);
        return -1;
    }
    if (num_tokens > cache->max_seq_len) {
        lancius_set_error(LANCIUS_ERROR_LIMIT);
        return -1;
    }
    if (cache->hidden_size > SIZE_MAX / num_tokens) {
        lancius_set_error(LANCIUS_ERROR_OVERFLOW);
        return -1;
    }
    size_t elems = num_tokens * cache->hidden_size;
    if (elems > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
    size_t bytes = elems * sizeof(double);

    /* Validate every sequence before writing anything: a partial append
     * would desync the batch. */
    for (size_t b = 0; b < cache->batch; b++) {
        if (cache->seq_lens[b] > cache->max_seq_len - num_tokens) {
            lancius_set_error(LANCIUS_ERROR_LIMIT);
            return -1;
        }
    }

    const double* ks = (const double*)k;
    const double* vs = (const double*)v;
    if (cache->dtype == LANCIUS_DTYPE_FP32) {
        if (cache->paged) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_DTYPE); return -1; }
        for (size_t b = 0; b < cache->batch; b++) {
            size_t base = b * cache->max_seq_len * cache->hidden_size
                        + cache->seq_lens[b] * cache->hidden_size;
            for (size_t i = 0; i < elems; i++) {
                cache->kf[base + i] = (float)ks[b * elems + i];
                cache->vf[base + i] = (float)vs[b * elems + i];
            }
            cache->seq_lens[b] += num_tokens;
        }
        return 0;
    }
    if (cache->paged) {
        for (size_t b = 0; b < cache->batch; b++)
            if (paged_append_at(cache, b, ks + b * elems, vs + b * elems, num_tokens) != 0) return -1;
        return 0;
    }
    for (size_t b = 0; b < cache->batch; b++) {
        size_t pos = cache->seq_lens[b] * cache->hidden_size;
        memcpy(cache->k + b * cache->max_seq_len * cache->hidden_size + pos,
               ks + b * elems, bytes);
        memcpy(cache->v + b * cache->max_seq_len * cache->hidden_size + pos,
               vs + b * elems, bytes);
        cache->seq_lens[b] += num_tokens;
    }
    return 0;
}

const size_t* lancius_kv_cache_seq_lens(const lancius_kv_cache* cache) {
    return cache ? cache->seq_lens : NULL;
}

int lancius_kv_cache_append_at(
    lancius_kv_cache* cache,
    size_t index,
    const void* k,
    const void* v,
    size_t num_tokens
) {
    if (!cache || !k || !v || num_tokens == 0) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return -1;
    }
    if (index >= cache->batch) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (cache->dtype != LANCIUS_DTYPE_FP64 && cache->dtype != LANCIUS_DTYPE_FP32) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_DTYPE); return -1; }
    if (num_tokens > cache->max_seq_len) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (cache->seq_lens[index] > cache->max_seq_len - num_tokens) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (cache->hidden_size > SIZE_MAX / num_tokens) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
    size_t elems = num_tokens * cache->hidden_size;
    if (elems > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
    if (cache->paged) {
        return paged_append_at(cache, index, (const double*)k, (const double*)v, num_tokens);
    }
    size_t bytes = elems * sizeof(double);
    size_t base = index * cache->max_seq_len * cache->hidden_size
                + cache->seq_lens[index] * cache->hidden_size;
    if (cache->dtype == LANCIUS_DTYPE_FP32) {
        if (cache->paged) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_DTYPE); return -1; }
        const double* kd = (const double*)k;
        const double* vd = (const double*)v;
        for (size_t i = 0; i < elems; i++) {
            cache->kf[base + i] = (float)kd[i];
            cache->vf[base + i] = (float)vd[i];
        }
    } else {
        memcpy(cache->k + base, k, bytes);
        memcpy(cache->v + base, v, bytes);
    }
    cache->seq_lens[index] += num_tokens;
    return 0;
}

int lancius_kv_cache_append(
    lancius_kv_cache* cache,
    const void* k,
    const void* v,
    size_t num_tokens
) {    if (!cache || !k || !v || num_tokens == 0) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return -1;
    }
    /* The legacy single-sequence append addresses sequence 0 only. */
    if (cache->batch != 1) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
        return -1;
    }
    return lancius_kv_cache_append_batched(cache, k, v, num_tokens);
}

size_t lancius_kv_cache_seq_len(const lancius_kv_cache* cache) {
    return cache ? cache->seq_lens[0] : 0;
}

size_t lancius_kv_cache_max_seq_len(const lancius_kv_cache* cache) {
    return cache ? cache->max_seq_len : 0;
}

size_t lancius_kv_cache_n_heads(const lancius_kv_cache* cache) {
    return cache ? cache->n_heads : 0;
}

size_t lancius_kv_cache_head_dim(const lancius_kv_cache* cache) {
    return cache ? cache->head_dim : 0;
}

size_t lancius_kv_cache_hidden_size(const lancius_kv_cache* cache) {
    return cache ? cache->hidden_size : 0;
}

const void* lancius_kv_cache_k_buffer(
    const lancius_kv_cache* cache,
    size_t* active_seq_len
) {
    if (!cache) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return NULL;
    }

    if (active_seq_len) {
        *active_seq_len = cache->seq_lens[0];
    }

    return cache->k;
}

const void* lancius_kv_cache_v_buffer(
    const lancius_kv_cache* cache,
    size_t* active_seq_len
) {
    if (!cache) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return NULL;
    }

    if (active_seq_len) {
        *active_seq_len = cache->seq_lens[0];
    }

    return cache->v;
}

lancius_dtype lancius_kv_cache_dtype(const lancius_kv_cache* cache) {
    return cache ? cache->dtype : LANCIUS_DTYPE_FP64;
}

const void* lancius_kv_cache_k_buffer_f32(const lancius_kv_cache* cache, size_t* active_seq_len) {
    if (!cache || cache->dtype != LANCIUS_DTYPE_FP32) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_DTYPE); return NULL; }
    if (active_seq_len) *active_seq_len = cache->seq_lens[0];
    return cache->kf;
}

const void* lancius_kv_cache_v_buffer_f32(const lancius_kv_cache* cache, size_t* active_seq_len) {
    if (!cache || cache->dtype != LANCIUS_DTYPE_FP32) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_DTYPE); return NULL; }
    if (active_seq_len) *active_seq_len = cache->seq_lens[0];
    return cache->vf;
}

void lancius_node_bind_transformer_state(lancius_node* n, void* state) {
    if (!n || !n->rt) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return;
    }

    n->rt->transformer_state = state;
}

size_t lancius_kv_cache_next_position(const lancius_kv_cache* cache) {
    return cache ? cache->seq_lens[0] : 0;
}

int lancius_transformer_apply_rope_token(
    lancius_kv_cache* cache,
    double* q,
    double* k,
    int position
) {
    if (!cache || !q || !k || position < 0) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return -1;
    }

    /* v12R1 fix: upper bound on the RoPE position. A position at or beyond
     * max_seq_len would rotate with frequencies the cache was never sized
     * for and desync the caller's position bookkeeping. */
    if ((size_t)position >= cache->max_seq_len) {
        lancius_set_error(LANCIUS_ERROR_LIMIT);
        return -1;
    }

    if (cache->dtype != LANCIUS_DTYPE_FP64 && cache->dtype != LANCIUS_DTYPE_FP32) {
        lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_DTYPE);
        return -1;
    }

    if (cache->head_dim == 0 || (cache->head_dim % 2) != 0) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
        return -1;
    }

    kernel_rope(
        q,
        k,
        1,
        1,
        cache->n_heads,
        cache->head_dim,
        position
    );

    return 0;
}

int lancius_kv_cache_prefill(
    lancius_kv_cache* cache,
    const void* k,
    const void* v,
    size_t prompt_len
) {
    if (!cache || !k || !v || prompt_len == 0) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return -1;
    }

    return lancius_kv_cache_append(cache, k, v, prompt_len);
}

int lancius_kv_cache_append_generation_token(
    lancius_kv_cache* cache,
    const void* k,
    const void* v
) {
    if (!cache || !k || !v) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return -1;
    }

    return lancius_kv_cache_append(cache, k, v, 1);
}
