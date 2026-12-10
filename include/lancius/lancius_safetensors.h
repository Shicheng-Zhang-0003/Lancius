/**
 * @file lancius_safetensors.h
 * @brief Strict reader/writer for the safetensors weight format.
 *
 * safetensors is the standard checkpoint container for PyTorch/Hugging Face
 * models: an 8-byte little-endian header length, a JSON header describing
 * each tensor (dtype, shape, byte offsets), then the raw tensor data.
 *
 * This module is the bridge for moving trained weights between a Lancius
 * graph and that ecosystem:
 *
 *   - read any tensor by name, converting to FP64 (F64/F32/F16/BF16 and
 *     integer/bool dtypes are exact up to 2^53),
 *   - bind a named tensor directly into a graph INPUT node,
 *   - write named tensors back out as a safetensors file.
 *
 * The reader is strict: malformed JSON, unknown dtypes, overlapping or
 * out-of-bounds offsets, duplicate names, and size mismatches fail loud
 * with a thread-local error instead of returning partial data.
 *
 * Not thread-safe (the reader keeps one FILE* open); use one handle per
 * thread. The format is little-endian; big-endian hosts are rejected.
 */
#ifndef LANCIUS_SAFETENSORS_H
#define LANCIUS_SAFETENSORS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct lancius_node;

/* dtype names are the format's own strings (F64, F32, F16, BF16, I64, I32,
 * I16, I8, U8, BOOL). */
typedef enum {
    LANCIUS_ST_F64 = 0,
    LANCIUS_ST_F32,
    LANCIUS_ST_F16,
    LANCIUS_ST_BF16,
    LANCIUS_ST_I64,
    LANCIUS_ST_I32,
    LANCIUS_ST_I16,
    LANCIUS_ST_I8,
    LANCIUS_ST_U8,
    LANCIUS_ST_BOOL
} lancius_st_dtype;

typedef struct lancius_safetensors lancius_safetensors;

/* Open and validate the header. Returns NULL with a thread-local error on a
 * missing/short file, a header over 100 MB, invalid JSON, an unknown dtype,
 * an out-of-bounds or overlapping tensor range, or a duplicate name. */
lancius_safetensors* lancius_safetensors_open(const char* path);
void lancius_safetensors_close(lancius_safetensors* st);

size_t lancius_safetensors_count(const lancius_safetensors* st);

/* Metadata for entry `index`. `*name` and `*shape` are borrowed and live as
 * long as `st`. Returns 0, or -1 for an out-of-range index. */
int lancius_safetensors_info(const lancius_safetensors* st, size_t index,
                             const char** name, lancius_st_dtype* dtype,
                             uint32_t* rank, const uint64_t** shape);

/* Element count of entry `index` (0 on overflow/error). */
size_t lancius_safetensors_elements(const lancius_safetensors* st, size_t index);

/* Convert entry `name` to FP64 into `out` (capacity `out_n` elements).
 * Values are converted faithfully (a stored NaN stays NaN); the math layer
 * is where non-finite values are rejected. Returns 0, or -1 with a
 * thread-local error for an unknown name or a short buffer. */
int lancius_safetensors_read_f64(const lancius_safetensors* st, const char* name,
                                 double* out, size_t out_n);

/* Read `name` as FP64 and bind it to `node` (a graph INPUT). The node must be
 * FP64 with exactly the tensor's element count. The session-owned buffer is
 * released by lancius_graph_destroy like any other bound weight. */
int lancius_safetensors_bind_node(const lancius_safetensors* st, const char* name,
                                  struct lancius_node* node);

/* One tensor to write. `data` must hold elements(shape) values of `dtype`. */
typedef struct {
    const char* name;
    lancius_st_dtype dtype;
    uint32_t rank;
    const uint64_t* shape;
    const void* data;
} lancius_st_tensor;

/* Write `count` tensors. Names must be unique and non-empty; shapes must be
 * positive. Returns 0, or -1 with a thread-local error. */
int lancius_safetensors_save(const char* path, const lancius_st_tensor* tensors, size_t count);

/* Human-readable dtype name ("F32", ...), or NULL. */
const char* lancius_st_dtype_name(lancius_st_dtype dtype);
/* Byte size of one element, or 0 for an unknown dtype. */
size_t lancius_st_dtype_size(lancius_st_dtype dtype);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_SAFETENSORS_H */
