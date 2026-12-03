#ifndef LANCIUS_TYPES_H
#define LANCIUS_TYPES_H

#include <stddef.h>
#include <stdint.h>

/* A1: shared tensor/runtime contract types */

typedef enum {
    LANCIUS_DTYPE_FP64 = 0,
    LANCIUS_DTYPE_INT8 = 1,
    LANCIUS_DTYPE_FP32 = 2,
    LANCIUS_DTYPE_INT32 = 3
} lancius_dtype;

/* A3: dtype utilities */
static inline size_t lancius_dtype_size(lancius_dtype dtype) {
    switch (dtype) {
        case LANCIUS_DTYPE_FP32:  return sizeof(float);
        case LANCIUS_DTYPE_FP64:  return sizeof(double);
        case LANCIUS_DTYPE_INT8:  return sizeof(int8_t);
        case LANCIUS_DTYPE_INT32: return sizeof(int32_t);
        default:                  return 0;
    }
}

static inline const char* lancius_dtype_name(lancius_dtype dtype) {
    switch (dtype) {
        case LANCIUS_DTYPE_FP32:  return "fp32";
        case LANCIUS_DTYPE_FP64:  return "fp64";
        case LANCIUS_DTYPE_INT8:  return "int8";
        case LANCIUS_DTYPE_INT32: return "int32";
        default:                  return "unknown";
    }
}

static inline int lancius_dtype_is_valid(uint8_t code) {
    return code <= LANCIUS_DTYPE_INT32;
}

typedef enum {
    LANCIUS_MEMORY_EXTERNAL = 0,
    LANCIUS_MEMORY_ARENA = 1,
    LANCIUS_MEMORY_POOL = 2,
    LANCIUS_MEMORY_OWNED_HEAP = 3
} lancius_memory_owner;

typedef struct lancius_runtime_state {
    const void* buffer;
    const int8_t* buffer_int8;
    const float* buffer_f32;
    lancius_dtype dtype;
    double scale;
    /* v12R1: per-channel quantization scales (NULL = per-tensor .scale) */
    double* scale_per_channel;
    uint32_t scale_channels;
    lancius_memory_owner owner;

    /* A2: split ownership for legacy FP64 and INT8 buffers */
    lancius_memory_owner buffer_owner;
    lancius_memory_owner int8_owner;
    /* Despot truth: FP32 shared buffer_owner with FP64, so freeing one
     * clobbered the other (leak, or worse, free of external memory).
     * FP32 has its own owner now. */
    lancius_memory_owner f32_owner;
    size_t offset;
    uint32_t flags;
    void* transformer_state;
} lancius_runtime_state;

/* A2: ownership flag bits */
#define LANCIUS_RT_FLAG_AUTOFREE_BUFFER (1u << 0)
#define LANCIUS_RT_FLAG_AUTOFREE_INT8   (1u << 1)

#endif /* LANCIUS_TYPES_H */
