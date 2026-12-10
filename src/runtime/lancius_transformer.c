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
     * FP64 contiguous buffers, [batch, max_seq_len, n_heads, head_dim].
     */
    double* k;
    double* v;
};

static lancius_kv_cache* kv_cache_alloc(size_t max_seq_len, size_t n_heads,
                                        size_t head_dim, lancius_dtype dtype,
                                        size_t batch) {
    if (max_seq_len == 0 || n_heads == 0 || head_dim == 0 || batch == 0) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
        return NULL;
    }

    /*
     * A2 initial KV-cache contract:
     * FP64 only. FP32 comes later in the A2 FP32 path.
     */
    if (dtype != LANCIUS_DTYPE_FP64) {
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
    cache->k = (double*)calloc(total_elems, sizeof(double));
    cache->v = (double*)calloc(total_elems, sizeof(double));

    if (!cache->seq_lens || !cache->k || !cache->v) {
        free(cache->seq_lens);
        free(cache->k);
        free(cache->v);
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

void lancius_kv_cache_destroy(lancius_kv_cache* cache) {
    if (!cache) {
        return;
    }

    free(cache->seq_lens);
    free(cache->k);
    free(cache->v);
    free(cache);
}

void lancius_kv_cache_reset(lancius_kv_cache* cache) {
    if (!cache) {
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
    if (active_seq_len) *active_seq_len = cache->seq_lens[index];
    return cache->k + index * cache->max_seq_len * cache->hidden_size;
}

const void* lancius_kv_cache_v_buffer_at(const lancius_kv_cache* cache, size_t index,
                                         size_t* active_seq_len) {
    if (!cache || index >= cache->batch) { lancius_set_error(LANCIUS_ERROR_LIMIT); return NULL; }
    if (active_seq_len) *active_seq_len = cache->seq_lens[index];
    return cache->v + index * cache->max_seq_len * cache->hidden_size;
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
    if (cache->dtype != LANCIUS_DTYPE_FP64) {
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
    if (cache->dtype != LANCIUS_DTYPE_FP64) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_DTYPE); return -1; }
    if (num_tokens > cache->max_seq_len) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (cache->seq_lens[index] > cache->max_seq_len - num_tokens) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (cache->hidden_size > SIZE_MAX / num_tokens) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
    size_t elems = num_tokens * cache->hidden_size;
    if (elems > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
    size_t bytes = elems * sizeof(double);
    size_t base = index * cache->max_seq_len * cache->hidden_size
                + cache->seq_lens[index] * cache->hidden_size;
    memcpy(cache->k + base, k, bytes);
    memcpy(cache->v + base, v, bytes);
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

    if (cache->dtype != LANCIUS_DTYPE_FP64) {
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
