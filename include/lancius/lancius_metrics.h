/**
 * @file lancius_metrics.h
 * @brief Scalar metrics recording and two writers: JSONL and TensorBoard.
 *
 * A recorder keeps one value per named tag (last write wins) plus a step
 * counter. `lancius_metrics_write_tb` appends a TensorBoard-compatible
 * event: a TFRecord (length, masked CRC32C of the length, protobuf Event,
 * masked CRC32C of the payload) where the Event carries wall time, step and
 * one Summary with a simple_value per tag. Nothing is linked from TensorFlow:
 * the protobuf encoding, TFRecord framing and CRC32C (Castagnoli) are
 * implemented here.
 *
 * Tags are bounded (see the limits in the .c file) and rejected loudly.
 */
#ifndef LANCIUS_METRICS_H
#define LANCIUS_METRICS_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lancius_metrics lancius_metrics;

lancius_metrics* lancius_metrics_create(void);
void lancius_metrics_destroy(lancius_metrics* m);

/* Record a scalar for `tag` at the recorder's current step. Tags are
 * copied; a repeated tag replaces its value. */
int lancius_metrics_scalar(lancius_metrics* m, const char* tag, double value);
/* Advance (or set) the step written with the next events. */
void lancius_metrics_set_step(lancius_metrics* m, long step);
long lancius_metrics_step(const lancius_metrics* m);
size_t lancius_metrics_count(const lancius_metrics* m);
double lancius_metrics_value(const lancius_metrics* m, const char* tag, int* found);

/* One JSON line: {"step":N,"tag":value,...}. Returns 0 or -1. */
int lancius_metrics_write_jsonl(const lancius_metrics* m, FILE* out);

/* Append one TensorBoard event (all current scalars). The file is created
 * with a "brain.Event:2" file_version record when it does not exist yet.
 * Returns 0 or -1 with a thread-local error. */
int lancius_metrics_write_tb(const lancius_metrics* m, const char* path);

/* Human-readable dump of the current scalars. */
void lancius_metrics_print(const lancius_metrics* m, FILE* out);

/* Exposed for the audit: Castagnoli CRC-32 and the TFRecord mask. */
uint32_t lancius_crc32c(const void* data, size_t len);
uint32_t lancius_tfrecord_mask(uint32_t crc);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_METRICS_H */
