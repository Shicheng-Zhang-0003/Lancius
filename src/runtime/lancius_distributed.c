#define _POSIX_C_SOURCE 200809L
#include "lancius/lancius_distributed.h"
#include "lancius/lancius_error.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>
#include <errno.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct lancius_dist {
    int rank;
    int world;
    int timeout_ms;
    int listen_fd;
    int send_fd; /* to the successor */
    int recv_fd; /* from the predecessor */
};

static void set_timeouts(int fd, int timeout_ms) {
    struct timeval tv;
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

static int64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static int send_all(int fd, const void* buf, size_t n) {
    const char* p = (const char*)buf;
    while (n > 0) {
        ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        p += (size_t)w;
        n -= (size_t)w;
    }
    return 0;
}

static int recv_all(int fd, void* buf, size_t n) {
    char* p = (char*)buf;
    while (n > 0) {
        ssize_t r = recv(fd, p, n, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1; /* peer closed */
        p += (size_t)r;
        n -= (size_t)r;
    }
    return 0;
}

/* Connect to host:port, retrying until the deadline (peers start at
 * different times). */
static int connect_retry(const char* host, int port, int timeout_ms) {
    int64_t deadline = now_ms() + timeout_ms;
    char portstr[16];
    snprintf(portstr, sizeof(portstr), "%d", port);
    for (;;) {
        struct addrinfo hints;
        memset(&hints, 0, sizeof(hints));
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        struct addrinfo* res = NULL;
        int fd = -1;
        if (getaddrinfo(host, portstr, &hints, &res) == 0) {
            for (struct addrinfo* ai = res; ai; ai = ai->ai_next) {
                fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
                if (fd < 0) continue;
                if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
                close(fd);
                fd = -1;
            }
            freeaddrinfo(res);
        }
        if (fd >= 0) return fd;
        if (now_ms() >= deadline) return -1;
        struct timespec ts = {0, 50 * 1000 * 1000};
        nanosleep(&ts, NULL);
    }
}

static int listen_on(const char* host, int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        if (strcmp(host, "localhost") == 0) addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        else { close(fd); return -1; }
    }
    if (bind(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0 || listen(fd, 8) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int accept_with_deadline(int listen_fd, int timeout_ms) {
    fd_set rf;
    FD_ZERO(&rf);
    FD_SET(listen_fd, &rf);
    struct timeval tv;
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    int rc = select(listen_fd + 1, &rf, NULL, NULL, &tv);
    if (rc <= 0) return -1;
    int fd = accept(listen_fd, NULL, NULL);
    return fd;
}

lancius_dist* lancius_dist_create(int rank, int world_size,
                                  const lancius_dist_endpoint* endpoints,
                                  int timeout_ms) {
    if (!endpoints || world_size < 1 || rank < 0 || rank >= world_size || timeout_ms <= 0) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
        return NULL;
    }
    for (int i = 0; i < world_size; i++) {
        if (!endpoints[i].host || endpoints[i].port <= 0 || endpoints[i].port > 65535) {
            lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
            return NULL;
        }
    }

    lancius_dist* d = (lancius_dist*)calloc(1, sizeof(*d));
    if (!d) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    d->rank = rank;
    d->world = world_size;
    d->timeout_ms = timeout_ms;
    d->listen_fd = d->send_fd = d->recv_fd = -1;
    if (world_size == 1) return d;

    d->listen_fd = listen_on(endpoints[rank].host, endpoints[rank].port);
    if (d->listen_fd < 0) {
        lancius_dist_destroy(d);
        lancius_set_error(LANCIUS_ERROR_IO);
        return NULL;
    }
    int succ = (rank + 1) % world_size;
    int pred = (rank - 1 + world_size) % world_size;
    d->send_fd = connect_retry(endpoints[succ].host, endpoints[succ].port, timeout_ms);
    if (d->send_fd < 0) {
        lancius_dist_destroy(d);
        lancius_set_error(LANCIUS_ERROR_IO);
        return NULL;
    }
    d->recv_fd = accept_with_deadline(d->listen_fd, timeout_ms);
    if (d->recv_fd < 0) {
        lancius_dist_destroy(d);
        lancius_set_error(LANCIUS_ERROR_IO);
        return NULL;
    }
    (void)pred; /* the accept side is implicitly the predecessor */
    set_timeouts(d->send_fd, timeout_ms);
    set_timeouts(d->recv_fd, timeout_ms);
    return d;
}

void lancius_dist_destroy(lancius_dist* d) {
    if (!d) return;
    if (d->send_fd >= 0) close(d->send_fd);
    if (d->recv_fd >= 0) close(d->recv_fd);
    if (d->listen_fd >= 0) close(d->listen_fd);
    free(d);
}

lancius_dist* lancius_dist_from_env(void) {
    const char* e_rank = getenv("LANCIUS_RANK");
    const char* e_world = getenv("LANCIUS_WORLD");
    const char* e_hosts = getenv("LANCIUS_HOSTS");
    const char* e_ports = getenv("LANCIUS_PORTS");
    const char* e_base = getenv("LANCIUS_PORT_BASE");
    const char* e_to = getenv("LANCIUS_TIMEOUT_MS");
    int rank = e_rank ? atoi(e_rank) : 0;
    int world = e_world ? atoi(e_world) : 1;
    int timeout = e_to ? atoi(e_to) : 60000;
    if (world < 1 || rank < 0 || rank >= world || timeout <= 0) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
        return NULL;
    }
    lancius_dist_endpoint* eps = (lancius_dist_endpoint*)calloc((size_t)world, sizeof(*eps));
    char* hosts = e_hosts ? strdup(e_hosts) : NULL;
    char* ports = e_ports ? strdup(e_ports) : NULL;
    int ok = 1;
    int base = e_base ? atoi(e_base) : 0;
    char* hsave = NULL;
    char* h = hosts ? strtok_r(hosts, ",", &hsave) : NULL;
    char* psave = NULL;
    char* pt = ports ? strtok_r(ports, ",", &psave) : NULL;
    for (int i = 0; i < world; i++) {
        if (!eps) { ok = 0; break; }
        if (h) { eps[i].host = h; h = strtok_r(NULL, ",", &hsave); }
        else if (world > 1) ok = 0;
        else eps[i].host = "127.0.0.1";
        if (pt) { eps[i].port = atoi(pt); pt = strtok_r(NULL, ",", &psave); }
        else if (base > 0) eps[i].port = base + i;
        else ok = 0;
    }
    lancius_dist* d = NULL;
    if (ok) d = lancius_dist_create(rank, world, eps, timeout);
    else lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
    free(eps);
    free(hosts);
    free(ports);
    return d;
}

int lancius_dist_rank(const lancius_dist* d) {
    return d ? d->rank : -1;
}

int lancius_dist_world_size(const lancius_dist* d) {
    return d ? d->world : 0;
}

static void combine(double* dst, const double* src, size_t n, lancius_dist_op op) {
    switch (op) {
        case LANCIUS_DIST_SUM: for (size_t i = 0; i < n; i++) dst[i] += src[i]; break;
        case LANCIUS_DIST_MAX: for (size_t i = 0; i < n; i++) if (src[i] > dst[i]) dst[i] = src[i]; break;
        case LANCIUS_DIST_MIN: for (size_t i = 0; i < n; i++) if (src[i] < dst[i]) dst[i] = src[i]; break;
    }
}

int lancius_allreduce(lancius_dist* d, double* buffer, size_t count, lancius_dist_op op) {
    if (!d || (!buffer && count > 0)) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (op != LANCIUS_DIST_SUM && op != LANCIUS_DIST_MAX && op != LANCIUS_DIST_MIN) {
        lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP);
        return -1;
    }
    if (count == 0) return 0;
    if (count > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
    if (d->world == 1) return 0;

    size_t bytes = count * sizeof(double);
    double* tmp = (double*)malloc(bytes);
    if (!tmp) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }

    /* Reduce around the ring into rank 0. At phase p the holder is
     * (p % world) and sends to its successor, which adds and becomes the
     * next holder. The value travels a full lap (world sends), so rank 0
     * receives the total from its predecessor at the last phase. */
    for (int phase = 0; phase < d->world; phase++) {
        int holder = phase % d->world;
        int succ = (holder + 1) % d->world;
        if (d->rank == holder) {
            if (send_all(d->send_fd, buffer, bytes) != 0) goto fail;
        } else if (d->rank == succ) {
            if (recv_all(d->recv_fd, tmp, bytes) != 0) goto fail;
            /* The final lap returns to rank 0, whose own contribution is
             * already in the total: replace, do not add again. */
            if (d->rank == 0 && phase == d->world - 1) memcpy(buffer, tmp, bytes);
            else combine(buffer, tmp, count, op);
        }
    }
    /* Broadcast the total from rank 0 around the ring. */
    for (int phase = 0; phase < d->world - 1; phase++) {
        int holder = phase % d->world;
        int succ = (holder + 1) % d->world;
        if (d->rank == holder) {
            if (send_all(d->send_fd, buffer, bytes) != 0) goto fail;
        } else if (d->rank == succ) {
            if (recv_all(d->recv_fd, buffer, bytes) != 0) goto fail;
        }
    }
    free(tmp);
    return 0;

fail:
    free(tmp);
    lancius_set_error(LANCIUS_ERROR_IO);
    return -1;
}

int lancius_dist_broadcast(lancius_dist* d, double* buffer, size_t count, int root) {
    if (!d || (!buffer && count > 0)) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (root < 0 || root >= d->world) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (count == 0) return 0;
    if (count > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
    if (d->world == 1) return 0;
    size_t bytes = count * sizeof(double);
    for (int phase = 0; phase < d->world - 1; phase++) {
        int holder = (root + phase) % d->world;
        int succ = (holder + 1) % d->world;
        if (d->rank == holder) {
            if (send_all(d->send_fd, buffer, bytes) != 0) { lancius_set_error(LANCIUS_ERROR_IO); return -1; }
        } else if (d->rank == succ) {
            if (recv_all(d->recv_fd, buffer, bytes) != 0) { lancius_set_error(LANCIUS_ERROR_IO); return -1; }
        }
    }
    return 0;
}

int lancius_barrier(lancius_dist* d) {
    if (!d) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (d->world == 1) return 0;
    uint8_t token = 1;
    /* One round trip: each rank forwards exactly once, so the round can only
     * complete when every rank has entered the barrier. */
    for (int phase = 0; phase < d->world; phase++) {
        int holder = phase % d->world;
        int succ = (holder + 1) % d->world;
        if (d->rank == holder) {
            if (send_all(d->send_fd, &token, 1) != 0) { lancius_set_error(LANCIUS_ERROR_IO); return -1; }
        } else if (d->rank == succ) {
            if (recv_all(d->recv_fd, &token, 1) != 0) { lancius_set_error(LANCIUS_ERROR_IO); return -1; }
        }
    }
    return 0;
}

int lancius_parallel_matmul(lancius_dist* d, double* out, const double* a,
                            const double* w, size_t M, size_t K, size_t N) {
    if (!d || !out || !a || !w) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (M == 0 || K == 0 || N == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (M > SIZE_MAX / K || M > SIZE_MAX / N || M * N > SIZE_MAX / sizeof(double)) {
        lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1;
    }
    size_t world = (size_t)lancius_dist_world_size(d);
    size_t rank = (size_t)lancius_dist_rank(d);
    if (world == 0 || rank >= world || world > N) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }

    /* Contiguous partition of N columns: rank r owns [start, end). */
    size_t base = N / world, rem = N % world;
    size_t start = 0;
    for (size_t r = 0; r < rank; r++) start += base + (r < rem ? 1 : 0);
    size_t count = base + (rank < rem ? 1 : 0);
    size_t max_count = base + (rem ? 1 : 0);

    double* local = (double*)malloc((M * max_count > 0 ? M * max_count : 1) * sizeof(double));
    if (!local) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    for (size_t r = 0; r < M; r++)
        for (size_t c = 0; c < count; c++) {
            double acc = 0.0;
            for (size_t k = 0; k < K; k++) acc += a[r * K + k] * w[k * N + start + c];
            local[r * max_count + c] = acc;
        }

    /* All-gather: rank r broadcasts its slice, everyone copies it in place. */
    int rc = 0;
    size_t off = 0;
    for (size_t r = 0; r < world && rc == 0; r++) {
        size_t rcount = base + (r < rem ? 1 : 0);
        double* flat = (double*)malloc((M * rcount > 0 ? M * rcount : 1) * sizeof(double));
        if (!flat) { rc = -1; break; }
        if (rank == r)
            for (size_t row = 0; row < M; row++)
                memcpy(flat + row * rcount, local + row * max_count, rcount * sizeof(double));
        if (lancius_dist_broadcast(d, flat, M * rcount, (int)r) != 0) rc = -1;
        else
            for (size_t row = 0; row < M; row++)
                memcpy(out + row * N + off, flat + row * rcount, rcount * sizeof(double));
        free(flat);
        off += rcount;
    }
    free(local);
    if (rc != 0) lancius_set_error(LANCIUS_ERROR_IO);
    return rc;
}
