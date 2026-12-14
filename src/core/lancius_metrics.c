#include "lancius/lancius_metrics.h"
#include "lancius/lancius_error.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define METRICS_MAX_TAGS 4096
#define METRICS_MAX_TAG_LEN 256

typedef struct {
    char* tag;
    double value;
} metric_entry;

struct lancius_metrics {
    metric_entry* entries;
    size_t count;
    size_t cap;
    long step;
};

lancius_metrics* lancius_metrics_create(void) {
    lancius_metrics* m = (lancius_metrics*)calloc(1, sizeof(*m));
    if (!m) lancius_set_error(LANCIUS_ERROR_OOM);
    return m;
}

void lancius_metrics_destroy(lancius_metrics* m) {
    if (!m) return;
    for (size_t i = 0; i < m->count; i++) free(m->entries[i].tag);
    free(m->entries);
    free(m);
}

int lancius_metrics_scalar(lancius_metrics* m, const char* tag, double value) {
    if (!m || !tag) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    size_t len = strlen(tag);
    if (len == 0 || len >= METRICS_MAX_TAG_LEN) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (!isfinite(value)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    for (size_t i = 0; i < m->count; i++)
        if (strcmp(m->entries[i].tag, tag) == 0) { m->entries[i].value = value; return 0; }
    if (m->count >= METRICS_MAX_TAGS) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (m->count == m->cap) {
        size_t nc = m->cap ? m->cap * 2 : 8;
        metric_entry* ne = (metric_entry*)realloc(m->entries, nc * sizeof(*ne));
        if (!ne) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
        m->entries = ne;
        m->cap = nc;
    }
    char* copy = (char*)malloc(len + 1);
    if (!copy) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    memcpy(copy, tag, len + 1);
    m->entries[m->count].tag = copy;
    m->entries[m->count].value = value;
    m->count++;
    return 0;
}

void lancius_metrics_set_step(lancius_metrics* m, long step) { if (m) m->step = step; }
long lancius_metrics_step(const lancius_metrics* m) { return m ? m->step : 0; }
size_t lancius_metrics_count(const lancius_metrics* m) { return m ? m->count : 0; }

double lancius_metrics_value(const lancius_metrics* m, const char* tag, int* found) {
    if (found) *found = 0;
    if (!m || !tag) return 0.0;
    for (size_t i = 0; i < m->count; i++)
        if (strcmp(m->entries[i].tag, tag) == 0) {
            if (found) *found = 1;
            return m->entries[i].value;
        }
    return 0.0;
}

void lancius_metrics_print(const lancius_metrics* m, FILE* out) {
    if (!m || !out) return;
    fprintf(out, "step %ld\n", m->step);
    for (size_t i = 0; i < m->count; i++)
        fprintf(out, "  %-32s %.17g\n", m->entries[i].tag, m->entries[i].value);
}

int lancius_metrics_write_jsonl(const lancius_metrics* m, FILE* out) {
    if (!m || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (fprintf(out, "{\"step\":%ld", m->step) < 0) { lancius_set_error(LANCIUS_ERROR_IO); return -1; }
    for (size_t i = 0; i < m->count; i++) {
        if (fprintf(out, ",\"%s\":%.17g", m->entries[i].tag, m->entries[i].value) < 0) {
            lancius_set_error(LANCIUS_ERROR_IO); return -1;
        }
    }
    if (fprintf(out, "}\n") < 0) { lancius_set_error(LANCIUS_ERROR_IO); return -1; }
    return 0;
}

/* ---------------- CRC32C (Castagnoli, reflected 0x82F63B78) ---------------- */

uint32_t lancius_crc32c(const void* data, size_t len) {
    static uint32_t table[256];
    static int init = 0;
    if (!init) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = (c & 1) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        init = 1;
    }
    uint32_t crc = 0xFFFFFFFFu;
    const unsigned char* p = (const unsigned char*)data;
    if (!p && len > 0) return 0;
    for (size_t i = 0; i < len; i++) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

uint32_t lancius_tfrecord_mask(uint32_t crc) {
    return (uint32_t)(((crc >> 15) | (crc << 17)) + 0xa282ead8u);
}

/* ---------------- minimal protobuf writer ---------------- */

typedef struct {
    unsigned char* buf;
    size_t len, cap;
    int oom;
} pb_t;

static void pb_bytes(pb_t* b, const void* src, size_t n) {
    if (b->oom) return;
    if (b->len + n > b->cap) {
        size_t cap = b->cap ? b->cap : 64;
        while (cap < b->len + n) cap *= 2;
        unsigned char* nb = (unsigned char*)realloc(b->buf, cap);
        if (!nb) { b->oom = 1; return; }
        b->buf = nb;
        b->cap = cap;
    }
    memcpy(b->buf + b->len, src, n);
    b->len += n;
}

static void pb_varint(pb_t* b, uint64_t v) {
    unsigned char tmp[10];
    size_t n = 0;
    do { tmp[n++] = (unsigned char)((v & 0x7F) | (v > 0x7F ? 0x80 : 0)); v >>= 7; } while (v);
    pb_bytes(b, tmp, n);
}

static void pb_tag(pb_t* b, uint32_t field, uint32_t wire) { pb_varint(b, ((uint64_t)field << 3) | wire); }
static void pb_fixed64(pb_t* b, uint32_t field, uint64_t v) { pb_tag(b, field, 1); pb_bytes(b, &v, 8); }
static void pb_fixed32(pb_t* b, uint32_t field, uint32_t v) { pb_tag(b, field, 5); pb_bytes(b, &v, 4); }
static void pb_string(pb_t* b, uint32_t field, const void* s, size_t n) { pb_tag(b, field, 2); pb_varint(b, n); pb_bytes(b, s, n); }
static void pb_int64(pb_t* b, uint32_t field, int64_t v) { pb_tag(b, field, 0); pb_varint(b, (uint64_t)v); }

static double wall_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Append one TFRecord (length + masked CRC32C of length + payload + masked
 * CRC32C of payload) to `path`. When the file is created and `preamble` is
 * set, the standard "brain.Event:2" file_version record is written first. */
static int tfrecord_append(const char* path, const pb_t* payload, int preamble) {
    FILE* f = fopen(path, "r+b");
    int created = 0;
    if (!f) { f = fopen(path, "w+b"); created = 1; }
    if (!f) { lancius_set_error(LANCIUS_ERROR_IO); return -1; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); lancius_set_error(LANCIUS_ERROR_IO); return -1; }

    int rc = 0;
    if (created && preamble) {
        pb_t ev = {0};
        pb_string(&ev, 3, "brain.Event:2", 13);
        uint64_t n = (uint64_t)ev.len;
        uint32_t lcrc = lancius_tfrecord_mask(lancius_crc32c(&n, 8));
        uint32_t pcrc = lancius_tfrecord_mask(lancius_crc32c(ev.buf, ev.len));
        if (ev.oom || fwrite(&n, 8, 1, f) != 1 || fwrite(&lcrc, 4, 1, f) != 1 ||
            fwrite(ev.buf, 1, ev.len, f) != ev.len || fwrite(&pcrc, 4, 1, f) != 1) rc = -1;
        free(ev.buf);
    }
    if (rc == 0) {
        uint64_t n = (uint64_t)payload->len;
        uint32_t lcrc = lancius_tfrecord_mask(lancius_crc32c(&n, 8));
        uint32_t pcrc = lancius_tfrecord_mask(lancius_crc32c(payload->buf, payload->len));
        if (fwrite(&n, 8, 1, f) != 1 || fwrite(&lcrc, 4, 1, f) != 1 ||
            fwrite(payload->buf, 1, payload->len, f) != payload->len ||
            fwrite(&pcrc, 4, 1, f) != 1) rc = -1;
    }
    if (fclose(f) != 0) rc = -1;
    if (rc != 0) lancius_set_error(LANCIUS_ERROR_IO);
    return rc;
}

int lancius_metrics_write_tb(const lancius_metrics* m, const char* path) {
    if (!m || !path) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    pb_t ev = {0};
    double wt = wall_time();
    uint64_t wbits;
    memcpy(&wbits, &wt, 8);
    pb_fixed64(&ev, 1, wbits);
    pb_int64(&ev, 2, (int64_t)m->step);

    pb_t summary = {0};
    for (size_t i = 0; i < m->count; i++) {
        pb_t val = {0};
        pb_string(&val, 1, m->entries[i].tag, strlen(m->entries[i].tag));
        float fv = (float)m->entries[i].value;
        uint32_t fbits;
        memcpy(&fbits, &fv, 4);
        pb_fixed32(&val, 2, fbits);
        if (val.oom) { summary.oom = 1; free(val.buf); break; }
        pb_string(&summary, 1, val.buf, val.len);
        free(val.buf);
    }
    if (!summary.oom) pb_string(&ev, 5, summary.buf, summary.len);
    free(summary.buf);

    int rc = ev.oom ? -1 : tfrecord_append(path, &ev, 1);
    free(ev.buf);
    if (rc != 0) lancius_set_error(LANCIUS_ERROR_IO);
    return rc;
}
