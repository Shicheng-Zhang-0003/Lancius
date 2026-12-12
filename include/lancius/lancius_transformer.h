#ifndef LANCIUS_TRANSFORMER_H
#define LANCIUS_TRANSFORMER_H

#include <stddef.h>
#include "lancius/lancius_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * v11A2 transformer runtime support.
 *
 * This introduces the first real stateful transformer runtime object:
 * the KV-cache.
 *
 * A2 contract:
 *   - graph shapes remain static
 *   - active sequence length lives in the cache object
 *   - attention execution may consult the cache instead of mutated IR shapes
 *
 * SYNCHRONIZATION CONTRACT (v12R1):
 *   The KV-cache is NOT thread-safe. Concurrent append/prefill/reset calls
 *   from multiple threads race on seq_len and the k/v buffers. Callers
 *   must serialize all cache access externally (e.g., a single generation
 *   thread, or a mutex around every cache operation). The graph executor's
 *   threadpool must never be allowed to touch a cache concurrently.
 */

typedef struct lancius_kv_cache lancius_kv_cache;

lancius_kv_cache* lancius_kv_cache_create(
    size_t max_seq_len,
    size_t n_heads,
    size_t head_dim,
    lancius_dtype dtype
);

/* FP64 or FP32 (FP32 stores half the bytes; the scheduler widens on read).
 * The paged cache is FP64-only. */
lancius_dtype lancius_kv_cache_dtype(const lancius_kv_cache* cache);
/* FP32 views; NULL with UNSUPPORTED_DTYPE when the cache is FP64. */
const void* lancius_kv_cache_k_buffer_f32(const lancius_kv_cache* cache, size_t* active_seq_len);
const void* lancius_kv_cache_v_buffer_f32(const lancius_kv_cache* cache, size_t* active_seq_len);

/*
 * Batched cache: `batch` independent sequences sharing one allocation.
 * Storage is [batch, max_seq_len, n_heads, head_dim] and each sequence keeps
 * its own length, so sequences may be at different positions.
 *
 * The scalar accessors (seq_len/next_position/k_buffer/...) describe
 * sequence 0; the *_at variants address one sequence. The legacy append
 * requires batch == 1; use lancius_kv_cache_append_batched otherwise.
 */
lancius_kv_cache* lancius_kv_cache_create_batched(
    size_t max_seq_len,
    size_t n_heads,
    size_t head_dim,
    lancius_dtype dtype,
    size_t batch
);

/* 1 for a single-sequence cache, N for a batched one. */
size_t lancius_kv_cache_batch(const lancius_kv_cache* cache);

/* Length of sequence `index` (0 when out of range). */
size_t lancius_kv_cache_seq_len_at(const lancius_kv_cache* cache, size_t index);

/* Next position (= current length) of sequence `index`. */
size_t lancius_kv_cache_next_position_at(const lancius_kv_cache* cache, size_t index);

/* K/V buffer of sequence `index` ([max_seq_len, n_heads, head_dim]), with its
 * active length written to *active_seq_len when non-NULL. */
const void* lancius_kv_cache_k_buffer_at(const lancius_kv_cache* cache, size_t index,
                                         size_t* active_seq_len);
const void* lancius_kv_cache_v_buffer_at(const lancius_kv_cache* cache, size_t index,
                                         size_t* active_seq_len);

/* Append `num_tokens` to EVERY sequence from k/v laid out as
 * [batch, num_tokens, n_heads, head_dim]. Fails (changing nothing) if any
 * sequence would overflow its capacity. */
int lancius_kv_cache_append_batched(
    lancius_kv_cache* cache,
    const void* k,
    const void* v,
    size_t num_tokens
);

/* Append `num_tokens` to sequence `index` only (k/v are
 * [num_tokens, n_heads, head_dim]). This is how a prompt is prefilled into
 * one slot of a batched cache. */
int lancius_kv_cache_append_at(
    lancius_kv_cache* cache,
    size_t index,
    const void* k,
    const void* v,
    size_t num_tokens
);

/* Borrowed per-sequence length array ([batch]); valid until the next append
 * or reset. */
const size_t* lancius_kv_cache_seq_lens(const lancius_kv_cache* cache);

/* Zero one sequence's length (and, for a paged cache, return its blocks). */
int lancius_kv_cache_reset_at(lancius_kv_cache* cache, size_t index);

/*
 * Copy sequence src_index of src into slot dst_index of dst (both caches
 * must share geometry). Used by beam search to branch a beam. The
 * destination slot is reset first; src and dst may be the same cache.
 */
int lancius_kv_cache_copy_at(lancius_kv_cache* dst, size_t dst_index,
                             const lancius_kv_cache* src, size_t src_index);

/*
 * Paged cache: KV blocks are [block_size, n_heads, head_dim] and are
 * allocated on demand from a pool shared by the batch, so memory tracks
 * live tokens instead of batch * max_seq_len. Each sequence has a block
 * table; a slot's blocks are returned to the pool by reset_at.
 */
lancius_kv_cache* lancius_kv_cache_create_paged(
    size_t max_seq_len,
    size_t n_heads,
    size_t head_dim,
    lancius_dtype dtype,
    size_t batch,
    size_t block_size
);

int lancius_kv_cache_is_paged(const lancius_kv_cache* cache);
size_t lancius_kv_cache_block_size(const lancius_kv_cache* cache);
/* ceil(max_seq_len / block_size): entries per sequence's block table. */
size_t lancius_kv_cache_blocks_per_seq(const lancius_kv_cache* cache);
/* Block table of sequence `index` ([ceil(max_seq/block_size)] entries,
 * UINT32_MAX = unassigned), or NULL. */
const uint32_t* lancius_kv_cache_block_table(const lancius_kv_cache* cache, size_t index);
/* Block pool ([blocks, block_size, n_heads, head_dim]); NULL if not paged. */
const void* lancius_kv_cache_k_pool(const lancius_kv_cache* cache, size_t* blocks_out);
const void* lancius_kv_cache_v_pool(const lancius_kv_cache* cache, size_t* blocks_out);
size_t lancius_kv_cache_blocks_used(const lancius_kv_cache* cache);
size_t lancius_kv_cache_blocks_capacity(const lancius_kv_cache* cache);

void lancius_kv_cache_destroy(lancius_kv_cache* cache);

void lancius_kv_cache_reset(lancius_kv_cache* cache);

/*
 * Append num_tokens tokens to the cache.
 *
 * For v11A2 initially only FP64 is supported.
 * k and v must each contain:
 *
 *   num_tokens * n_heads * head_dim
 *
 * elements.
 *
 * Returns 0 on success, non-zero on failure.
 */
int lancius_kv_cache_append(
    lancius_kv_cache* cache,
    const void* k,
    const void* v,
    size_t num_tokens
);

size_t lancius_kv_cache_seq_len(const lancius_kv_cache* cache);
size_t lancius_kv_cache_max_seq_len(const lancius_kv_cache* cache);
size_t lancius_kv_cache_n_heads(const lancius_kv_cache* cache);
size_t lancius_kv_cache_head_dim(const lancius_kv_cache* cache);
size_t lancius_kv_cache_hidden_size(const lancius_kv_cache* cache);

const void* lancius_kv_cache_k_buffer(
    const lancius_kv_cache* cache,
    size_t* active_seq_len
);

const void* lancius_kv_cache_v_buffer(
    const lancius_kv_cache* cache,
    size_t* active_seq_len
);

/*
 * Attach a transformer runtime object to a node.
 *
 * For v11A2 this is used to bind a KV-cache to an ATTENTION node.
 */
struct lancius_node;
void lancius_node_bind_transformer_state(struct lancius_node* n, void* state);


/*
 * v11A2 Section 6:
 * RoPE position contract.
 *
 * The cache's active sequence length is the authoritative position source
 * for autoregressive generation.
 */
size_t lancius_kv_cache_next_position(const lancius_kv_cache* cache);

int lancius_transformer_apply_rope_token(
    lancius_kv_cache* cache,
    double* q,
    double* k,
    int position
);


/*
 * v11A2 Section 4:
 * Explicit prefill and generation cache paths.
 */
int lancius_kv_cache_prefill(
    lancius_kv_cache* cache,
    const void* k,
    const void* v,
    size_t prompt_len
);

int lancius_kv_cache_append_generation_token(
    lancius_kv_cache* cache,
    const void* k,
    const void* v
);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_TRANSFORMER_H */
