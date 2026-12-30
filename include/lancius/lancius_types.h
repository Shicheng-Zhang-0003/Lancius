#ifndef LANCIUS_TYPES_H
#define LANCIUS_TYPES_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* A1: shared tensor/runtime contract types */

typedef enum {
    LANCIUS_DTYPE_FP64 = 0,
    LANCIUS_DTYPE_INT8 = 1,
    LANCIUS_DTYPE_FP32 = 2,
    LANCIUS_DTYPE_INT32 = 3,
    /* 16-bit brain float: FP32's exponent with 7 mantissa bits. Storage only
     * (2 bytes per element); compute widens exactly. */
    LANCIUS_DTYPE_BF16 = 4,
    /* IEEE-754 binary16: 1 sign, 5 exponent, 10 mantissa bits. Storage only
     * (2 bytes per element); compute widens to FP64 like BF16. */
    LANCIUS_DTYPE_FP16 = 5
} lancius_dtype;

/* A3: dtype utilities */
static inline size_t lancius_dtype_size(lancius_dtype dtype) {
    switch (dtype) {
        case LANCIUS_DTYPE_FP32:  return sizeof(float);
        case LANCIUS_DTYPE_FP64:  return sizeof(double);
        case LANCIUS_DTYPE_INT8:  return sizeof(int8_t);
        case LANCIUS_DTYPE_INT32: return sizeof(int32_t);
        case LANCIUS_DTYPE_BF16:  return sizeof(uint16_t);
        case LANCIUS_DTYPE_FP16:  return sizeof(uint16_t);
        default:                  return 0;
    }
}

static inline const char* lancius_dtype_name(lancius_dtype dtype) {
    switch (dtype) {
        case LANCIUS_DTYPE_FP32:  return "fp32";
        case LANCIUS_DTYPE_FP64:  return "fp64";
        case LANCIUS_DTYPE_INT8:  return "int8";
        case LANCIUS_DTYPE_INT32: return "int32";
        case LANCIUS_DTYPE_BF16:  return "bf16";
        case LANCIUS_DTYPE_FP16:  return "fp16";
        default:                  return "unknown";
    }
}

/* BF16 <-> FP32: bf16 is the top 16 bits of an IEEE-754 float (round to
 * nearest even on the way down). */
static inline float lancius_bf16_to_f32(uint16_t v) {
    uint32_t bits = (uint32_t)v << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t lancius_f32_to_bf16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    /* round to nearest even */
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}

/* FP16 (IEEE-754 binary16) <-> FP32. Software conversion: no F16C/NEON-fp16
 * instruction required. Handles normal, subnormal, zero, Inf, NaN. */
static inline float lancius_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            /* subnormal: normalize mantissa */
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13); /* Inf/NaN */
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t lancius_f32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t abs  = bits & 0x7FFFFFFFu;
    if (abs >= 0x7F800000u) {
        /* Inf or NaN */
        uint16_t mant = (abs > 0x7F800000u) ? 0x0200u : 0u;
        return (uint16_t)(sign | 0x7C00u | mant);
    }
    if (abs > 0x477FEFFFu) {
        /* overflow to Inf (max finite half is 65504) */
        return (uint16_t)(sign | 0x7C00u);
    }
    if (abs < 0x38800000u) {
        /* subnormal or zero (below 2^-14) */
        if (abs < 0x33000000u) return (uint16_t)sign; /* too small: rounds to zero */
        uint32_t shift = 113 - (abs >> 23);
        if (shift >= 32) return (uint16_t)sign;
        uint32_t mant = (0x00800000u | (abs & 0x007FFFFFu)) >> shift;
        /* round to nearest even */
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t round_mask = round_bit - 1u;
        if ((abs & round_mask) > round_bit || ((abs & round_mask) == round_bit && (mant & 1u))) mant++;
        return (uint16_t)(sign | (uint16_t)mant);
    }
    /* normal */
    uint32_t half_exp = ((abs >> 23) - 127 + 15) << 10;
    uint32_t mant = (abs >> 13) & 0x3FFu;
    /* round to nearest even */
    if ((abs & 0x1FFFu) > 0x1000u || ((abs & 0x1FFFu) == 0x1000u && (mant & 1u))) {
        mant++;
        if (mant == 0x400u) { mant = 0; half_exp += 0x0400u; }
    }
    if (half_exp >= 0x7C00u) return (uint16_t)(sign | 0x7C00u); /* overflow after rounding */
    return (uint16_t)(sign | (uint16_t)half_exp | (uint16_t)mant);
}

static inline int lancius_dtype_is_valid(uint8_t code) {
    return code <= LANCIUS_DTYPE_FP16;
}

typedef enum {
    LANCIUS_MEMORY_EXTERNAL = 0,
    LANCIUS_MEMORY_ARENA = 1,
    LANCIUS_MEMORY_POOL = 2,
    LANCIUS_MEMORY_OWNED_HEAP = 3
} lancius_memory_owner;

typedef struct lancius_runtime_state {
    double* buffer;
    int8_t* buffer_int8;
    float* buffer_f32;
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
    uint16_t* buffer_bf16;
    lancius_memory_owner bf16_owner;
    uint16_t* buffer_fp16;
    lancius_memory_owner fp16_owner;
    size_t offset;
    uint32_t flags;
    void* transformer_state;
} lancius_runtime_state;

/* A2: ownership flag bits */
#define LANCIUS_RT_FLAG_AUTOFREE_BUFFER (1u << 0)
#define LANCIUS_RT_FLAG_AUTOFREE_INT8   (1u << 1)

#endif /* LANCIUS_TYPES_H */
