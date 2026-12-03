/**
 * @file lancius_serialize_v2.h
 * @brief Lancius v2 model serialization: save/load for the v2 binary format.
 * Declared here so both lancius_serialize.c (v1 fallback wrapper) and
 * lancius_serialize_v2.c (implementation) see the same prototypes.
 */
#ifndef LANCIUS_SERIALIZE_V2_H
#define LANCIUS_SERIALIZE_V2_H

#include "lancius/lancius_ir.h"

#ifdef __cplusplus
extern "C" {
#endif

int lancius_graph_save_v2(lancius_graph* g, const char* path);
lancius_graph* lancius_graph_load_v2(const char* path);

#ifdef __cplusplus
}
#endif

#endif // LANCIUS_SERIALIZE_V2_H
