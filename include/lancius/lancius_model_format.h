#ifndef LANCIUS_MODEL_FORMAT_H
#define LANCIUS_MODEL_FORMAT_H

#include <stdint.h>

/*
 * v11A3 model format status (v12R1 integrity policy):
 * Active serializer/loader: v2, with v1 load fallback (deprecated).
 * v2 fixed-width format is FROZEN as of v11A3.
 * CRC32 integrity check: computed over the body (bytes 48..EOF).
 *   - checksum_crc32 == 0: legacy unverified file. REJECTED by default;
 *     load only with explicit opt-in LANCIUS_ALLOW_LEGACY_UNVERIFIED=1.
 *     The saver never emits 0 (maps 0->1) so 0 always means legacy.
 *   - checksum_crc32 != 0: verified on load; mismatch rejects the model.
 * EXTERNAL_WEIGHTS flag: reserved, must not be set in v11S+ models.
 * Binary compatibility is guaranteed for v2 models written by v11S+.
 */


/* B1: Lancius model format definition */

#define LANCIUS_MODEL_MAGIC_V1 0x21434E41u
#define LANCIUS_MODEL_MAGIC_V2 0x32434E41u

#define LANCIUS_MODEL_VERSION_V1 1u
#define LANCIUS_MODEL_VERSION_V2 2u

/* v11A1 Task 6a: active model format decision. */
#define LANCIUS_MODEL_ACTIVE_FORMAT_VERSION LANCIUS_MODEL_VERSION_V2

#define LANCIUS_MODEL_HEADER_SIZE_V2 48u
#define LANCIUS_MODEL_MAX_RANK 4u

#define LANCIUS_MODEL_FLAG_LITTLE_ENDIAN   (1u << 0)
#define LANCIUS_MODEL_FLAG_STATIC_GRAPH    (1u << 1)
/* RESERVED: not implemented. Models setting this flag are rejected by the loader.
 * Reserved for a future external-weights extension (post-v11S). */
#define LANCIUS_MODEL_FLAG_EXTERNAL_WEIGHTS (1u << 2)

typedef enum {
    LANCIUS_MODEL_DTYPE_FP64 = 0,
    LANCIUS_MODEL_DTYPE_INT8 = 1,
    LANCIUS_MODEL_DTYPE_FP32 = 2,
    LANCIUS_MODEL_DTYPE_INT32 = 3
} lancius_model_dtype;

typedef enum {
    LANCIUS_MODEL_OP_NOP = 0,
    LANCIUS_MODEL_OP_INPUT = 1,
    LANCIUS_MODEL_OP_CONST = 2,
    LANCIUS_MODEL_OP_ADD = 3,
    LANCIUS_MODEL_OP_SUB = 4,
    LANCIUS_MODEL_OP_MUL = 5,
    LANCIUS_MODEL_OP_MATMUL = 6,
    LANCIUS_MODEL_OP_RELU = 7,
    LANCIUS_MODEL_OP_SOFTMAX = 8,
    LANCIUS_MODEL_OP_SUM = 9,
    LANCIUS_MODEL_OP_BROADCAST = 10,
    LANCIUS_MODEL_OP_TRANSPOSE = 11,
    LANCIUS_MODEL_OP_RELU_BWD = 12,
    LANCIUS_MODEL_OP_SOFTMAX_BWD = 13,
    LANCIUS_MODEL_OP_SUM_AXIS0 = 14,
    LANCIUS_MODEL_OP_SUM_AXIS1 = 15,
    LANCIUS_MODEL_OP_CONV2D = 16,
    LANCIUS_MODEL_OP_MAXPOOL2D = 17,
    LANCIUS_MODEL_OP_FLATTEN = 18,
    LANCIUS_MODEL_OP_CONV2D_RELU_FUSED = 19,
    LANCIUS_MODEL_OP_CROSS_ENTROPY = 20,
    LANCIUS_MODEL_OP_CROSS_ENTROPY_BWD = 21,
    LANCIUS_MODEL_OP_PERMUTE = 22,
    LANCIUS_MODEL_OP_MATMUL_BATCHED = 23,
    LANCIUS_MODEL_OP_CONV2D_BWD = 24,
    LANCIUS_MODEL_OP_CONV2D_BWD_W = 25,
    LANCIUS_MODEL_OP_MAXPOOL2D_BWD = 26,
    LANCIUS_MODEL_OP_RESHAPE = 27,
    LANCIUS_MODEL_OP_EMBEDDING = 28,
    LANCIUS_MODEL_OP_LAYERNORM = 29,
    LANCIUS_MODEL_OP_GELU = 30,
    LANCIUS_MODEL_OP_ROPE = 31,
    LANCIUS_MODEL_OP_ATTENTION = 32,
    LANCIUS_MODEL_OP_KV_CACHE_READ = 33,
    LANCIUS_MODEL_OP_KV_CACHE_WRITE = 34,
    LANCIUS_MODEL_OP_RMSNORM = 35,
    LANCIUS_MODEL_OP_SWIGLU = 36,
    LANCIUS_MODEL_OP_GQA = 37,
    /* v12R2: appended at the end; all previously assigned ids unchanged,
     * so v11S+ files load identically. */
    LANCIUS_MODEL_OP_TANH = 38,
    LANCIUS_MODEL_OP_TANH_BWD = 39,
    LANCIUS_MODEL_OP_MSE = 40,
    LANCIUS_MODEL_OP_MSE_BWD = 41,
    /* R3-1: appended; prior ids unchanged. Axis persists in node axes[0]. */
    LANCIUS_MODEL_OP_SUM_AXIS_ND = 42,
    /* R3-2: forward batched transpose appended + persistable. _BWD ids are
     * training artifacts: the saver may emit them, the loader rejects them
     * (like all _BWD, by design); ids reserved so ranges stay meaningful. */
    LANCIUS_MODEL_OP_TRANSPOSE_BATCHED = 43,
    LANCIUS_MODEL_OP_LAYERNORM_BWD = 44,
    LANCIUS_MODEL_OP_LAYERNORM_BWD_GAMMA = 45,
    LANCIUS_MODEL_OP_LAYERNORM_BWD_BETA = 46,
    LANCIUS_MODEL_OP_RMSNORM_BWD = 47,
    LANCIUS_MODEL_OP_RMSNORM_BWD_GAMMA = 48,
    LANCIUS_MODEL_OP_GELU_BWD = 49,
    LANCIUS_MODEL_OP_EMBEDDING_BWD = 50,
    LANCIUS_MODEL_OP_DIV = 51,
    LANCIUS_MODEL_OP_EXP = 52,
    LANCIUS_MODEL_OP_LOG = 53,
    LANCIUS_MODEL_OP_SIGMOID = 54,
    LANCIUS_MODEL_OP_CONCAT = 55,
    LANCIUS_MODEL_OP_SLICE = 56,
    LANCIUS_MODEL_OP_DROPOUT = 57,
    LANCIUS_MODEL_OP_EXP_BWD = 58,
    LANCIUS_MODEL_OP_LOG_BWD = 59,
    LANCIUS_MODEL_OP_SIGMOID_BWD = 60,
    LANCIUS_MODEL_OP_SLICE_BWD = 61,
    LANCIUS_MODEL_OP_DROPOUT_BWD = 62,
    LANCIUS_MODEL_OP_SWIGLU_BWD_GATE = 63,
    LANCIUS_MODEL_OP_SWIGLU_BWD_UP = 64,
    LANCIUS_MODEL_OP_ROPE_BWD = 65,
    LANCIUS_MODEL_OP_ATTENTION_BWD_Q = 66,
    LANCIUS_MODEL_OP_ATTENTION_BWD_K = 67,
    LANCIUS_MODEL_OP_ATTENTION_BWD_V = 68,
    LANCIUS_MODEL_OP_GQA_BWD_Q = 69,
    LANCIUS_MODEL_OP_GQA_BWD_K = 70,
    LANCIUS_MODEL_OP_GQA_BWD_V = 71,
    LANCIUS_MODEL_OP_LINEAR_TANH = 72,
    LANCIUS_MODEL_OP_LINEAR_GELU = 73,
    /* Generation/creation line appended; ids match lancius_opcode. */
    LANCIUS_MODEL_OP_CE_TOKENS = 74,
    LANCIUS_MODEL_OP_CE_TOKENS_BWD = 75,
    LANCIUS_MODEL_OP_WHERE = 76,
    LANCIUS_MODEL_OP_CE_TOKENS_ROWS = 77,
    LANCIUS_MODEL_OP_CE_TOKENS_ROWS_BWD = 78,
    LANCIUS_MODEL_OP_LOG_SOFTMAX = 79,
    LANCIUS_MODEL_OP_LOG_SOFTMAX_BWD = 80
} lancius_model_op;

/*
 * Logical v2 header layout.
 *
 * This struct describes the intended binary header.
 * Serialization should still use explicit fixed-width little-endian writes.
 */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t node_count;
    uint32_t tensor_count;
    uint32_t attribute_count;
    uint32_t header_size;
    uint32_t reserved0;
    uint64_t weight_block_offset;
    uint32_t checksum_crc32;
    uint32_t reserved1;
} lancius_model_header_v2;

_Static_assert(
    sizeof(lancius_model_header_v2) == LANCIUS_MODEL_HEADER_SIZE_V2,
    "lancius_model_header_v2 must be exactly 48 bytes"
);

#endif /* LANCIUS_MODEL_FORMAT_H */
