/**
 * @file lancius_op_registry.h
 * @brief Single source of truth for per-opcode metadata.
 *
 * Why this exists
 * ---------------
 * An opcode is currently known to five different layers: the IR builders,
 * the scheduler executor, the autodiff clone/VJP switch, the v2 serializer,
 * and the bytecode compiler. Each layer used to carry its own list, so an
 * op could be added to one and silently missing from another (the
 * SUM_AXIS_ND vision-router bug was exactly this class of defect).
 *
 * This registry is the one table every layer can consult. It does not
 * replace execution or VJP code; it records what exists so an audit can
 * prove that the enum, the metadata, and the persistable/backward
 * classification agree.
 *
 * Contract:
 *   - `lancius_op_info_get` never returns NULL for a value in
 *     [0, lancius_op_registry_count()).
 *   - lancius_op_is_backward / lancius_op_is_persistable are defined in
 *     terms of this table (lancius_ir.c delegates here).
 *   - Adding an op means adding one row to lancius_op_table.def and one
 *     case wherever the op is actually executed/differentiated.
 */
#ifndef LANCIUS_OP_REGISTRY_H
#define LANCIUS_OP_REGISTRY_H

#include <stddef.h>
#include <stdint.h>

#include "lancius/lancius_ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Metadata flags. */
#define LANCIUS_OPF_BACKWARD       (1u << 0) /* training artifact, never loaded */
#define LANCIUS_OPF_PERSISTABLE    (1u << 1) /* forward op the v2 loader accepts */
#define LANCIUS_OPF_DIFFERENTIABLE (1u << 2) /* autodiff must have a VJP for it */

typedef struct {
    const char* name;
    uint8_t arity;      /* minimum input count; 0 = no inputs/variable */
    uint8_t min_rank;   /* minimum output rank (0 = scalar/any) */
    uint8_t max_rank;   /* maximum output rank */
    uint32_t flags;
} lancius_op_info;

/* Number of contiguous opcode ids (opcode values are 0..count-1). */
size_t lancius_op_registry_count(void);

/* NULL only for an out-of-range opcode. */
const lancius_op_info* lancius_op_info_get(lancius_opcode op);

/* Convenience predicates backed by the table. */
const char* lancius_op_name(lancius_opcode op);
int lancius_op_is_differentiable(lancius_opcode op);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_OP_REGISTRY_H */
