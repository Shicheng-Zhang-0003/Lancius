#include "lancius/lancius_op_registry.h"
#include "lancius/lancius_model_format.h"

#include <stddef.h>

/*
 * The table is keyed by designated initializer so a missing row leaves a
 * NULL name that the registry audit catches. The array length is the
 * contiguous opcode id count (enum values are assigned in order from 0).
 */
static const lancius_op_info lancius_ops[] = {
#define LANCIUS_OP_ENTRY(ENUM, NAME, ARITY, MINR, MAXR, FLAGS) \
    [LANCIUS_OP_##ENUM] = { NAME, ARITY, MINR, MAXR, FLAGS },
#include "lancius/lancius_op_table.def"
#undef LANCIUS_OP_ENTRY
};

/* The IR opcode and the model-format opcode are the same numeric space.
 * These asserts make a divergence a build failure, not a loader surprise. */
_Static_assert((int)LANCIUS_OP_CE_TOKENS == (int)LANCIUS_MODEL_OP_CE_TOKENS,
               "CE_TOKENS id drift between IR and model format");
_Static_assert((int)LANCIUS_OP_CE_TOKENS_BWD == (int)LANCIUS_MODEL_OP_CE_TOKENS_BWD,
               "CE_TOKENS_BWD id drift between IR and model format");
_Static_assert((int)LANCIUS_OP_WHERE == (int)LANCIUS_MODEL_OP_WHERE,
               "WHERE id drift between IR and model format");
_Static_assert((int)LANCIUS_OP_CE_TOKENS_ROWS == (int)LANCIUS_MODEL_OP_CE_TOKENS_ROWS,
               "CE_TOKENS_ROWS id drift between IR and model format");
_Static_assert((int)LANCIUS_OP_CE_TOKENS_ROWS_BWD == (int)LANCIUS_MODEL_OP_CE_TOKENS_ROWS_BWD,
               "CE_TOKENS_ROWS_BWD id drift between IR and model format");
_Static_assert((int)LANCIUS_OP_LOG_SOFTMAX == (int)LANCIUS_MODEL_OP_LOG_SOFTMAX,
               "LOG_SOFTMAX id drift between IR and model format");
_Static_assert((int)LANCIUS_OP_LOG_SOFTMAX_BWD == (int)LANCIUS_MODEL_OP_LOG_SOFTMAX_BWD,
               "LOG_SOFTMAX_BWD id drift between IR and model format");
_Static_assert((int)LANCIUS_OP_LINEAR_GELU == (int)LANCIUS_MODEL_OP_LINEAR_GELU,
               "last pre-generation op id drift between IR and model format");

size_t lancius_op_registry_count(void) {
    return sizeof(lancius_ops) / sizeof(lancius_ops[0]);
}

const lancius_op_info* lancius_op_info_get(lancius_opcode op) {
    if ((int)op < 0 || (size_t)op >= lancius_op_registry_count()) return NULL;
    return &lancius_ops[op];
}

const char* lancius_op_name(lancius_opcode op) {
    const lancius_op_info* info = lancius_op_info_get(op);
    return info ? info->name : "unknown";
}

int lancius_op_is_differentiable(lancius_opcode op) {
    const lancius_op_info* info = lancius_op_info_get(op);
    return info && (info->flags & LANCIUS_OPF_DIFFERENTIABLE);
}
