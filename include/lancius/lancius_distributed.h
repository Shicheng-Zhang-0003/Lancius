/**
 * @file lancius_distributed.h
 * @brief Hand-written data-parallel transport: a TCP ring communicator.
 *
 * No MPI, no external network library: every rank opens one listening socket
 * and connects to its successor, forming a ring. Collectives walk the ring:
 * all-reduce is a ring reduction to the root followed by a ring broadcast,
 * so any world size works with O(world) hops and no shared memory.
 *
 * Synchronization: all ranks must call the same collective with the same
 * count and operation. Sends and receives are blocking with a timeout; a
 * dead peer surfaces as an error instead of a hang.
 *
 * Not thread-safe: use one communicator per process/thread.
 */
#ifndef LANCIUS_DISTRIBUTED_H
#define LANCIUS_DISTRIBUTED_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lancius_dist lancius_dist;

typedef enum {
    LANCIUS_DIST_SUM = 0,
    LANCIUS_DIST_MAX,
    LANCIUS_DIST_MIN
} lancius_dist_op;

typedef struct {
    const char* host; /* hostname or address of this rank's listener */
    int port;         /* this rank's TCP port */
} lancius_dist_endpoint;

/*
 * Create the ring. `endpoints` has `world_size` entries (rank r listens on
 * endpoints[r]). Rank r connects to rank (r+1)%world_size. All ranks must
 * agree on the endpoint table. `timeout_ms` bounds connection retries and
 * every send/receive. Returns NULL with a thread-local error on a bad
 * argument or an unreachable peer. world_size 1 is a valid no-op ring.
 */
lancius_dist* lancius_dist_create(int rank, int world_size,
                                  const lancius_dist_endpoint* endpoints,
                                  int timeout_ms);
void lancius_dist_destroy(lancius_dist* d);

/*
 * Build a communicator from the environment, for multi-process launches:
 *   LANCIUS_RANK        this process's rank (default 0)
 *   LANCIUS_WORLD       world size (default 1)
 *   LANCIUS_HOSTS       comma-separated host per rank (required when > 1)
 *   LANCIUS_PORTS       comma-separated port per rank, or LANCIUS_PORT_BASE
 *   LANCIUS_TIMEOUT_MS  connect/IO timeout (default 60000)
 * Returns NULL with a thread-local error on a malformed environment.
 */
lancius_dist* lancius_dist_from_env(void);

int lancius_dist_rank(const lancius_dist* d);
int lancius_dist_world_size(const lancius_dist* d);

/* In-place collectives. Return 0, or -1 with a thread-local error. */
int lancius_allreduce(lancius_dist* d, double* buffer, size_t count, lancius_dist_op op);
int lancius_dist_broadcast(lancius_dist* d, double* buffer, size_t count, int root);
int lancius_barrier(lancius_dist* d);

/*
 * Column-parallel linear: out [M,N] = a [M,K] @ w [K,N], with the N columns
 * split across the ring. Each rank computes its contiguous slice, then every
 * slice is broadcast so all ranks hold the full result. This is the tensor-
 * parallel building block for a linear layer (the weight is replicated; only
 * the output columns are partitioned).
 */
int lancius_parallel_matmul(lancius_dist* d, double* out, const double* a,
                            const double* w, size_t M, size_t K, size_t N);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_DISTRIBUTED_H */
