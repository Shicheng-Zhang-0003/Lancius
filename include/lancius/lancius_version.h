#ifndef LANCIUS_VERSION_H
#define LANCIUS_VERSION_H

/* Numeric version: the 1.2 line. Kept in lockstep with CMakeLists.txt and
 * lancius.pc.in. */
#define LANCIUS_VERSION_MAJOR 1
#define LANCIUS_VERSION_MINOR 2
#define LANCIUS_VERSION_PATCH 0
#define LANCIUS_VERSION_MILESTONE 12

/* Human-readable identity. PHASE is the release channel; STRING is what the
 * CLI and the ABI audit print; PUBLIC is the GitHub tag. */
#define LANCIUS_VERSION_PHASE "Stable"
#define LANCIUS_VERSION_STRING "v1.2.0"
#define LANCIUS_VERSION_PUBLIC "V1.2-Stable"

#endif
