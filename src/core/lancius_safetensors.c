#define _POSIX_C_SOURCE 200809L
#include "lancius/lancius_safetensors.h"
#include "lancius/lancius_error.h"
#include "lancius/lancius_ir.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define ST_MAX_HEADER (100u * 1024u * 1024u)
#define ST_MAX_TENSORS 1000000u
#define ST_MAX_RANK 8
#define ST_MAX_NAME 1024

typedef struct {
    char* name;              /* owned */
    lancius_st_dtype dtype;
    uint32_t rank;
    uint64_t shape[ST_MAX_RANK];
    size_t elems;
    uint64_t begin;          /* byte offsets into the data section */
    uint64_t end;
} st_entry;

struct lancius_safetensors {
    FILE* f;
    uint64_t data_start;
    uint64_t data_size;
    st_entry* entries;
    size_t count;
};

const char* lancius_st_dtype_name(lancius_st_dtype dtype) {
    switch (dtype) {
        case LANCIUS_ST_F64: return "F64";
        case LANCIUS_ST_F32: return "F32";
        case LANCIUS_ST_F16: return "F16";
        case LANCIUS_ST_BF16: return "BF16";
        case LANCIUS_ST_I64: return "I64";
        case LANCIUS_ST_I32: return "I32";
        case LANCIUS_ST_I16: return "I16";
        case LANCIUS_ST_I8: return "I8";
        case LANCIUS_ST_U8: return "U8";
        case LANCIUS_ST_BOOL: return "BOOL";
    }
    return NULL;
}

size_t lancius_st_dtype_size(lancius_st_dtype dtype) {
    switch (dtype) {
        case LANCIUS_ST_F64: return 8;
        case LANCIUS_ST_F32: return 4;
        case LANCIUS_ST_F16: return 2;
        case LANCIUS_ST_BF16: return 2;
        case LANCIUS_ST_I64: return 8;
        case LANCIUS_ST_I32: return 4;
        case LANCIUS_ST_I16: return 2;
        case LANCIUS_ST_I8: return 1;
        case LANCIUS_ST_U8: return 1;
        case LANCIUS_ST_BOOL: return 1;
    }
    return 0;
}

static int parse_dtype(const char* s, size_t len, lancius_st_dtype* out) {
    static const char* names[] = {"F64", "F32", "F16", "BF16", "I64", "I32", "I16", "I8", "U8", "BOOL"};
    for (int i = 0; i < 10; i++) {
        if (strlen(names[i]) == len && memcmp(names[i], s, len) == 0) {
            *out = (lancius_st_dtype)i;
            return 0;
        }
    }
    return -1;
}

static int host_is_little_endian(void) {
    uint16_t x = 1;
    unsigned char b;
    memcpy(&b, &x, 1);
    return b == 1;
}

/* ---------------- JSON subset ---------------- */

static const char* jws(const char* p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static int hex4(const char* p, const char* end, unsigned* out) {
    if (end - p < 4) return -1;
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        int d = (c >= '0' && c <= '9') ? c - '0'
              : (c >= 'a' && c <= 'f') ? c - 'a' + 10
              : (c >= 'A' && c <= 'F') ? c - 'A' + 10
              : -1;
        if (d < 0) return -1;
        v = (v << 4) | (unsigned)d;
    }
    *out = v;
    return 0;
}

/* Parses a JSON string into a freshly allocated, NUL-terminated buffer.
 * \\uXXXX is decoded to UTF-8 (surrogates rejected). */
static int jstring(const char** pp, const char* end, char** out) {
    const char* p = jws(*pp, end);
    if (p >= end || *p != '"') return -1;
    p++;
    /* Worst case: every byte is an escape -> output <= input. */
    char* buf = (char*)malloc((size_t)(end - p) + 1);
    if (!buf) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    size_t n = 0;
    while (p < end && *p != '"') {
        unsigned char c = (unsigned char)*p++;
        if (c < 0x20) { free(buf); return -1; }
        if (c != '\\') { buf[n++] = (char)c; continue; }
        if (p >= end) { free(buf); return -1; }
        char e = *p++;
        switch (e) {
            case '"': buf[n++] = '"'; break;
            case '\\': buf[n++] = '\\'; break;
            case '/': buf[n++] = '/'; break;
            case 'b': buf[n++] = '\b'; break;
            case 'f': buf[n++] = '\f'; break;
            case 'n': buf[n++] = '\n'; break;
            case 'r': buf[n++] = '\r'; break;
            case 't': buf[n++] = '\t'; break;
            case 'u': {
                unsigned cp;
                if (hex4(p, end, &cp) != 0) { free(buf); return -1; }
                p += 4;
                if (cp >= 0xD800 && cp <= 0xDFFF) { free(buf); return -1; }
                if (cp < 0x80) buf[n++] = (char)cp;
                else if (cp < 0x800) {
                    buf[n++] = (char)(0xC0 | (cp >> 6));
                    buf[n++] = (char)(0x80 | (cp & 0x3F));
                } else {
                    buf[n++] = (char)(0xE0 | (cp >> 12));
                    buf[n++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                    buf[n++] = (char)(0x80 | (cp & 0x3F));
                }
                break;
            }
            default: free(buf); return -1;
        }
    }
    if (p >= end || *p != '"') { free(buf); return -1; }
    p++;
    buf[n] = 0;
    *out = buf;
    *pp = p;
    return 0;
}

static int juint(const char** pp, const char* end, uint64_t* out) {
    const char* p = jws(*pp, end);
    if (p >= end || *p < '0' || *p > '9') return -1;
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        unsigned d = (unsigned)(*p - '0');
        if (v > (UINT64_MAX - d) / 10) return -1;
        v = v * 10 + d;
        p++;
    }
    *out = v;
    *pp = p;
    return 0;
}

static int jskip_value(const char** pp, const char* end, int depth);

static int jskip_container(const char** pp, const char* end, char open, char close, int depth) {
    const char* p = jws(*pp, end);
    if (p >= end || *p != open) return -1;
    p++;
    p = jws(p, end);
    if (p < end && *p == close) { *pp = p + 1; return 0; }
    for (;;) {
        if (open == '{') {
            char* key = NULL;
            if (jstring(&p, end, &key) != 0) return -1;
            free(key);
            p = jws(p, end);
            if (p >= end || *p != ':') return -1;
            p++;
        }
        if (jskip_value(&p, end, depth + 1) != 0) return -1;
        p = jws(p, end);
        if (p >= end) return -1;
        if (*p == ',') { p++; continue; }
        if (*p == close) { *pp = p + 1; return 0; }
        return -1;
    }
}

static int jskip_value(const char** pp, const char* end, int depth) {
    if (depth > 32) return -1;
    const char* p = jws(*pp, end);
    if (p >= end) return -1;
    if (*p == '"') {
        char* s = NULL;
        int rc = jstring(&p, end, &s);
        free(s);
        if (rc != 0) return -1;
        *pp = p;
        return 0;
    }
    if (*p == '{') return jskip_container(pp, end, '{', '}', depth);
    if (*p == '[') return jskip_container(pp, end, '[', ']', depth);
    if (*p == '-' || (*p >= '0' && *p <= '9')) {
        /* number: -?digits(.digits)?([eE][+-]?digits)? -- skipped, not interpreted */
        p++;
        while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' || *p == '+' || *p == '-')) p++;
        *pp = p;
        return 0;
    }
    if ((end - p) >= 4 && memcmp(p, "true", 4) == 0) { *pp = p + 4; return 0; }
    if ((end - p) >= 5 && memcmp(p, "false", 5) == 0) { *pp = p + 5; return 0; }
    if ((end - p) >= 4 && memcmp(p, "null", 4) == 0) { *pp = p + 4; return 0; }
    return -1;
}

/* ---------------- open ---------------- */

static void st_free(lancius_safetensors* st) {
    if (!st) return;
    if (st->entries) {
        for (size_t i = 0; i < st->count; i++) free(st->entries[i].name);
        free(st->entries);
    }
    free(st);
}

void lancius_safetensors_close(lancius_safetensors* st) {
    if (!st) return;
    if (st->f) fclose(st->f);
    st_free(st);
}

static int entry_name_cmp(const void* a, const void* b) {
    const st_entry* const* ea = (const st_entry* const*)a;
    const st_entry* const* eb = (const st_entry* const*)b;
    return strcmp((*ea)->name, (*eb)->name);
}

static int range_cmp(const void* a, const void* b) {
    const st_entry* const* ea = (const st_entry* const*)a;
    const st_entry* const* eb = (const st_entry* const*)b;
    if ((*ea)->begin < (*eb)->begin) return -1;
    if ((*ea)->begin > (*eb)->begin) return 1;
    return 0;
}

/* Parse one tensor object; keys may appear in any order. */
static int parse_tensor(const char** pp, const char* end, st_entry* e) {
    int seen_dtype = 0, seen_shape = 0, seen_off = 0;
    const char* p = jws(*pp, end);
    if (p >= end || *p != '{') return -1;
    p++;
    p = jws(p, end);
    if (p < end && *p == '}') { *pp = p + 1; return -1; } /* no keys: invalid tensor */
    for (;;) {
        char* key = NULL;
        if (jstring(&p, end, &key) != 0) return -1;
        p = jws(p, end);
        if (p >= end || *p != ':') { free(key); return -1; }
        p++;
        if (strcmp(key, "dtype") == 0) {
            char* val = NULL;
            if (seen_dtype || jstring(&p, end, &val) != 0) { free(key); return -1; }
            seen_dtype = 1;
            int rc = parse_dtype(val, strlen(val), &e->dtype);
            free(val);
            if (rc != 0) { free(key); return -1; }
        } else if (strcmp(key, "shape") == 0) {
            if (seen_shape) { free(key); return -1; }
            seen_shape = 1;
            p = jws(p, end);
            if (p >= end || *p != '[') { free(key); return -1; }
            p++;
            p = jws(p, end);
            e->rank = 0;
            if (p < end && *p == ']') p++;
            else for (;;) {
                uint64_t v;
                if (e->rank >= ST_MAX_RANK || juint(&p, end, &v) != 0) { free(key); return -1; }
                e->shape[e->rank++] = v;
                p = jws(p, end);
                if (p < end && *p == ',') { p++; continue; }
                if (p < end && *p == ']') { p++; break; }
                free(key);
                return -1;
            }
        } else if (strcmp(key, "data_offsets") == 0) {
            if (seen_off) { free(key); return -1; }
            seen_off = 1;
            p = jws(p, end);
            if (p >= end || *p != '[') { free(key); return -1; }
            p++;
            if (juint(&p, end, &e->begin) != 0) { free(key); return -1; }
            p = jws(p, end);
            if (p >= end || *p != ',') { free(key); return -1; }
            p++;
            if (juint(&p, end, &e->end) != 0) { free(key); return -1; }
            p = jws(p, end);
            if (p >= end || *p != ']') { free(key); return -1; }
            p++;
        } else {
            free(key);
            return -1; /* unknown tensor key: strict */
        }
        free(key);
        p = jws(p, end);
        if (p >= end) return -1;
        if (*p == ',') { p++; continue; }
        if (*p == '}') { p++; break; }
        return -1;
    }
    *pp = p;
    return (seen_dtype && seen_shape && seen_off) ? 0 : -1;
}

static int compute_elems(st_entry* e) {
    size_t n = 1;
    for (uint32_t i = 0; i < e->rank; i++) {
        uint64_t d = e->shape[i];
        if (d == 0) { n = 0; continue; }
        if (d > SIZE_MAX || n > SIZE_MAX / (size_t)d) return -1;
        n *= (size_t)d;
    }
    e->elems = n;
    return 0;
}

lancius_safetensors* lancius_safetensors_open(const char* path) {
    if (!path) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (!host_is_little_endian()) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP); return NULL; }

    FILE* f = fopen(path, "rb");
    if (!f) { lancius_set_error(LANCIUS_ERROR_IO); return NULL; }

    uint8_t lenbuf[8];
    if (fread(lenbuf, 1, 8, f) != 8) { fclose(f); lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return NULL; }
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; i--) hlen = (hlen << 8) | lenbuf[i];
    if (hlen == 0 || hlen > ST_MAX_HEADER) { fclose(f); lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return NULL; }
    if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); lancius_set_error(LANCIUS_ERROR_IO); return NULL; }
    off_t fsize = ftello(f);
    if (fsize < 0 || (uint64_t)fsize < 8 + hlen) { fclose(f); lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return NULL; }
    if (fseeko(f, 8, SEEK_SET) != 0) { fclose(f); lancius_set_error(LANCIUS_ERROR_IO); return NULL; }

    char* hdr = (char*)malloc((size_t)hlen);
    if (!hdr) { fclose(f); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    if (fread(hdr, 1, (size_t)hlen, f) != (size_t)hlen) {
        free(hdr); fclose(f); lancius_set_error(LANCIUS_ERROR_IO); return NULL;
    }

    lancius_safetensors* st = (lancius_safetensors*)calloc(1, sizeof(*st));
    if (!st) { free(hdr); fclose(f); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    st->f = f;
    st->data_start = 8 + hlen;
    st->data_size = (uint64_t)fsize - st->data_start;

    /* First pass: count entries so the array can be exact. */
    const char* p = hdr;
    const char* end = hdr + hlen;
    p = jws(p, end);
    if (p >= end || *p != '{') goto bad;
    p++;
    p = jws(p, end);
    size_t count = 0;
    if (p < end && *p == '}') { p++; }
    else for (;;) {
        char* key = NULL;
        if (jstring(&p, end, &key) != 0) goto bad;
        int is_meta = strcmp(key, "__metadata__") == 0;
        free(key);
        p = jws(p, end);
        if (p >= end || *p != ':') goto bad;
        p++;
        if (is_meta) {
            if (jskip_value(&p, end, 0) != 0) goto bad;
        } else {
            st_entry tmp;
            memset(&tmp, 0, sizeof(tmp));
            if (parse_tensor(&p, end, &tmp) != 0) goto bad;
            count++;
            if (count > ST_MAX_TENSORS) goto bad;
        }
        p = jws(p, end);
        if (p >= end) goto bad;
        if (*p == ',') { p++; continue; }
        if (*p == '}') { p++; break; }
        goto bad;
    }
    if (jws(p, end) != end) goto bad; /* trailing garbage after the object */

    st->entries = (st_entry*)calloc(count ? count : 1, sizeof(st_entry));
    if (!st->entries) { lancius_set_error(LANCIUS_ERROR_OOM); goto bad_oom; }

    /* Second pass: parse for real (the first pass only counted). */
    p = hdr;
    p = jws(p, end);
    p++; /* '{' */
    p = jws(p, end);
    size_t idx = 0;
    if (p < end && *p == '}') p++;
    else for (;;) {
        char* key = NULL;
        if (jstring(&p, end, &key) != 0) goto bad;
        int is_meta = strcmp(key, "__metadata__") == 0;
        p = jws(p, end);
        p++; /* ':' */
        if (is_meta) {
            free(key);
            if (jskip_value(&p, end, 0) != 0) goto bad;
        } else {
            st_entry* e = &st->entries[idx];
            e->name = key; /* owned by the entry from here on */
            st->count = idx + 1; /* so a parse failure still frees the name */
            if (parse_tensor(&p, end, e) != 0) goto bad;
            idx++;
        }
        p = jws(p, end);
        if (p < end && *p == ',') { p++; continue; }
        if (p < end && *p == '}') { p++; break; }
        goto bad;
    }
    st->count = idx;

    /* Validate sizes/ranges. */
    for (size_t i = 0; i < st->count; i++) {
        st_entry* e = &st->entries[i];
        size_t es = lancius_st_dtype_size(e->dtype);
        if (es == 0) goto bad;
        if (compute_elems(e) != 0) goto bad;
        if (e->end < e->begin) goto bad;
        uint64_t bytes = e->end - e->begin;
        if (e->elems != 0 && (uint64_t)e->elems > UINT64_MAX / es) goto bad;
        if (bytes != (uint64_t)e->elems * es) goto bad;
        if (e->end > st->data_size) goto bad;
    }
    {
        st_entry** by_name = (st_entry**)malloc((st->count ? st->count : 1) * sizeof(*by_name));
        st_entry** by_range = (st_entry**)malloc((st->count ? st->count : 1) * sizeof(*by_range));
        if (!by_name || !by_range) { free(by_name); free(by_range); lancius_set_error(LANCIUS_ERROR_OOM); goto bad_oom; }
        for (size_t i = 0; i < st->count; i++) { by_name[i] = &st->entries[i]; by_range[i] = &st->entries[i]; }
        qsort(by_name, st->count, sizeof(*by_name), entry_name_cmp);
        for (size_t i = 0; i < st->count; i++) {
            if (by_name[i]->name[0] == 0 || strlen(by_name[i]->name) > ST_MAX_NAME) { free(by_name); free(by_range); goto bad; }
            if (i + 1 < st->count && strcmp(by_name[i]->name, by_name[i + 1]->name) == 0) {
                free(by_name); free(by_range); goto bad;
            }
        }
        qsort(by_range, st->count, sizeof(*by_range), range_cmp);
        for (size_t i = 0; i + 1 < st->count; i++) {
            if (by_range[i]->end > by_range[i + 1]->begin) { free(by_name); free(by_range); goto bad; }
        }
        free(by_name);
        free(by_range);
    }

    free(hdr);
    return st;

bad:
    lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
bad_oom:
    free(hdr);
    lancius_safetensors_close(st);
    return NULL;
}

size_t lancius_safetensors_count(const lancius_safetensors* st) {
    return st ? st->count : 0;
}

int lancius_safetensors_info(const lancius_safetensors* st, size_t index,
                             const char** name, lancius_st_dtype* dtype,
                             uint32_t* rank, const uint64_t** shape) {
    if (!st) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (index >= st->count) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    const st_entry* e = &st->entries[index];
    if (name) *name = e->name;
    if (dtype) *dtype = e->dtype;
    if (rank) *rank = e->rank;
    if (shape) *shape = e->shape;
    return 0;
}

size_t lancius_safetensors_elements(const lancius_safetensors* st, size_t index) {
    if (!st || index >= st->count) return 0;
    return st->entries[index].elems;
}

static const st_entry* find_entry(const lancius_safetensors* st, const char* name) {
    for (size_t i = 0; i < st->count; i++)
        if (strcmp(st->entries[i].name, name) == 0) return &st->entries[i];
    return NULL;
}

static double half_to_double(uint16_t h) {
    unsigned sign = (h >> 15) & 1u;
    unsigned exp = (h >> 10) & 0x1Fu;
    unsigned man = h & 0x3FFu;
    double v;
    if (exp == 0) v = ldexp((double)man, -24);            /* subnormal or zero */
    else if (exp == 31) v = man ? NAN : INFINITY;         /* inf / NaN */
    else v = ldexp((double)(man | 0x400u), (int)exp - 25); /* normal */
    return sign ? -v : v;
}

static double bf16_to_double(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return (double)f;
}

int lancius_safetensors_read_f64(const lancius_safetensors* st, const char* name,
                                 double* out, size_t out_n) {
    if (!st || !name || (!out && out_n > 0)) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    const st_entry* e = find_entry(st, name);
    if (!e) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
    if (out_n < e->elems) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }

    size_t es = lancius_st_dtype_size(e->dtype);
    uint64_t bytes = e->end - e->begin;
    if (es == 0 || bytes != (uint64_t)e->elems * es) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }

    unsigned char* raw = NULL;
    if (bytes > 0) {
        if (bytes > SIZE_MAX) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
        raw = (unsigned char*)malloc((size_t)bytes);
        if (!raw) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
        if (fseeko(st->f, (off_t)(st->data_start + e->begin), SEEK_SET) != 0 ||
            fread(raw, 1, (size_t)bytes, st->f) != (size_t)bytes) {
            free(raw);
            lancius_set_error(LANCIUS_ERROR_IO);
            return -1;
        }
    }

    for (size_t i = 0; i < e->elems; i++) {
        switch (e->dtype) {
            case LANCIUS_ST_F64: {
                double v;
                memcpy(&v, raw + i * 8, sizeof(v));
                out[i] = v;
                break;
            }
            case LANCIUS_ST_F32: {
                float v;
                memcpy(&v, raw + i * 4, sizeof(v));
                out[i] = (double)v;
                break;
            }
            case LANCIUS_ST_F16: {
                uint16_t v;
                memcpy(&v, raw + i * 2, sizeof(v));
                out[i] = half_to_double(v);
                break;
            }
            case LANCIUS_ST_BF16: {
                uint16_t v;
                memcpy(&v, raw + i * 2, sizeof(v));
                out[i] = bf16_to_double(v);
                break;
            }
            case LANCIUS_ST_I64: {
                int64_t v;
                memcpy(&v, raw + i * 8, sizeof(v));
                out[i] = (double)v;
                break;
            }
            case LANCIUS_ST_I32: {
                int32_t v;
                memcpy(&v, raw + i * 4, sizeof(v));
                out[i] = (double)v;
                break;
            }
            case LANCIUS_ST_I16: {
                int16_t v;
                memcpy(&v, raw + i * 2, sizeof(v));
                out[i] = (double)v;
                break;
            }
            case LANCIUS_ST_I8: out[i] = (double)(int8_t)raw[i]; break;
            case LANCIUS_ST_U8: out[i] = (double)raw[i]; break;
            case LANCIUS_ST_BOOL: out[i] = raw[i] ? 1.0 : 0.0; break;
        }
    }
    free(raw);
    return 0;
}

int lancius_safetensors_bind_node(const lancius_safetensors* st, const char* name,
                                  struct lancius_node* node) {
    if (!st || !name || !node) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    const st_entry* e = find_entry(st, name);
    if (!e) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
    if (node->dtype != LANCIUS_DTYPE_FP64) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_DTYPE); return -1; }
    size_t ne = 1;
    for (uint8_t i = 0; i < node->ndim; i++) {
        if (node->shape[i] == 0 || ne > SIZE_MAX / node->shape[i]) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
        ne *= node->shape[i];
    }
    if (ne != e->elems || ne == 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
    if (ne > SIZE_MAX / sizeof(double)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }

    double* buf = (double*)malloc(ne * sizeof(double));
    if (!buf) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    if (lancius_safetensors_read_f64(st, name, buf, ne) != 0) { free(buf); return -1; }
    lancius_node_bind_owned_heap(node, buf);
    return 0;
}

/* ---------------- writer ---------------- */

typedef struct {
    char* buf;
    size_t len;
    size_t cap;
} sbuf;

static int sb_reserve(sbuf* b, size_t extra) {
    if (extra > SIZE_MAX - b->len) return -1;
    size_t need = b->len + extra + 1;
    if (need <= b->cap) return 0;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < need) {
        if (cap > SIZE_MAX / 2) { cap = need; break; }
        cap *= 2;
    }
    char* nb = (char*)realloc(b->buf, cap);
    if (!nb) return -1;
    b->buf = nb;
    b->cap = cap;
    return 0;
}

static int sb_put(sbuf* b, const char* s, size_t n) {
    if (sb_reserve(b, n) != 0) return -1;
    memcpy(b->buf + b->len, s, n);
    b->len += n;
    b->buf[b->len] = 0;
    return 0;
}

static int sb_str(sbuf* b, const char* s) { return sb_put(b, s, strlen(s)); }

static int sb_u64(sbuf* b, uint64_t v) {
    char tmp[24];
    snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)v);
    return sb_str(b, tmp);
}

static int sb_json_string(sbuf* b, const char* s) {
    if (sb_str(b, "\"") != 0) return -1;
    for (const unsigned char* p = (const unsigned char*)s; *p; p++) {
        unsigned char c = *p;
        if (c == '"' || c == '\\') {
            char esc[2] = {'\\', (char)c};
            if (sb_put(b, esc, 2) != 0) return -1;
        } else if (c < 0x20) {
            char esc[8];
            snprintf(esc, sizeof(esc), "\\u%04x", c);
            if (sb_str(b, esc) != 0) return -1;
        } else if (sb_put(b, (const char*)p, 1) != 0) return -1;
    }
    return sb_str(b, "\"");
}

static int tensor_name_cmp(const void* a, const void* b) {
    const lancius_st_tensor* ta = (const lancius_st_tensor*)a;
    const lancius_st_tensor* tb = (const lancius_st_tensor*)b;
    return strcmp(ta->name, tb->name);
}

int lancius_safetensors_save(const char* path, const lancius_st_tensor* tensors, size_t count) {
    if (!path || (!tensors && count > 0)) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!host_is_little_endian()) { lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP); return -1; }
    if (count > ST_MAX_TENSORS) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }

    /* Validate names/shapes and compute the total data size. */
    uint64_t data_size = 0;
    for (size_t i = 0; i < count; i++) {
        const lancius_st_tensor* t = &tensors[i];
        if (!t->name || !t->name[0] || strlen(t->name) > ST_MAX_NAME) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
        if (lancius_st_dtype_size(t->dtype) == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_DTYPE); return -1; }
        if (t->rank > ST_MAX_RANK) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
        if (!t->shape && t->rank > 0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
        uint64_t elems = 1;
        for (uint32_t d = 0; d < t->rank; d++) {
            if (t->shape[d] == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
            if (elems > UINT64_MAX / t->shape[d]) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
            elems *= t->shape[d];
        }
        uint64_t bytes = elems * lancius_st_dtype_size(t->dtype);
        if (elems != 0 && bytes / elems != lancius_st_dtype_size(t->dtype)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
        if (!t->data && bytes > 0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
        if (data_size > UINT64_MAX - bytes) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
        data_size += bytes;
    }
    {
        lancius_st_tensor* sorted = (lancius_st_tensor*)malloc((count ? count : 1) * sizeof(*sorted));
        if (!sorted) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
        memcpy(sorted, tensors, count * sizeof(*sorted));
        qsort(sorted, count, sizeof(*sorted), tensor_name_cmp);
        for (size_t i = 0; i + 1 < count; i++) {
            if (strcmp(sorted[i].name, sorted[i + 1].name) == 0) {
                free(sorted);
                lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
                return -1;
            }
        }
        free(sorted);
    }

    sbuf js = {0};
    if (sb_str(&js, "{") != 0) goto oom;
    uint64_t off = 0;
    for (size_t i = 0; i < count; i++) {
        const lancius_st_tensor* t = &tensors[i];
        uint64_t elems = 1;
        for (uint32_t d = 0; d < t->rank; d++) elems *= t->shape[d];
        uint64_t bytes = elems * lancius_st_dtype_size(t->dtype);
        if (i > 0 && sb_str(&js, ",") != 0) goto oom;
        if (sb_json_string(&js, t->name) != 0) goto oom;
        if (sb_str(&js, ":{\"dtype\":\"") != 0) goto oom;
        if (sb_str(&js, lancius_st_dtype_name(t->dtype)) != 0) goto oom;
        if (sb_str(&js, "\",\"shape\":[") != 0) goto oom;
        for (uint32_t d = 0; d < t->rank; d++) {
            if (d > 0 && sb_str(&js, ",") != 0) goto oom;
            if (sb_u64(&js, t->shape[d]) != 0) goto oom;
        }
        if (sb_str(&js, "],\"data_offsets\":[") != 0) goto oom;
        if (sb_u64(&js, off) != 0) goto oom;
        if (sb_str(&js, ",") != 0) goto oom;
        if (sb_u64(&js, off + bytes) != 0) goto oom;
        if (sb_str(&js, "]}") != 0) goto oom;
        off += bytes;
    }
    if (sb_str(&js, "}") != 0) goto oom;
    /* Pad the header with spaces so the data section stays 8-byte aligned. */
    while ((js.len % 8) != 0) {
        if (sb_str(&js, " ") != 0) goto oom;
    }
    if (js.len > ST_MAX_HEADER) { free(js.buf); lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }

    /* mkstemp + rename: a crash never leaves a half-written checkpoint. */
    {
        size_t plen = strlen(path);
        if (plen > SIZE_MAX - 16) { free(js.buf); lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
        char* tmp = (char*)malloc(plen + 16);
        if (!tmp) goto oom;
        memcpy(tmp, path, plen);
        memcpy(tmp + plen, ".tmp.XXXXXX", 12);
        int fd = mkstemp(tmp);
        if (fd < 0) { free(tmp); free(js.buf); lancius_set_error(LANCIUS_ERROR_IO); return -1; }
        FILE* f = fdopen(fd, "wb");
        if (!f) { close(fd); unlink(tmp); free(tmp); free(js.buf); lancius_set_error(LANCIUS_ERROR_IO); return -1; }

        int ok = 1;
        uint8_t lenbuf[8];
        uint64_t hlen = js.len;
        for (int i = 0; i < 8; i++) lenbuf[i] = (uint8_t)(hlen >> (8 * i));
        if (fwrite(lenbuf, 1, 8, f) != 8) ok = 0;
        if (ok && fwrite(js.buf, 1, js.len, f) != js.len) ok = 0;
        for (size_t i = 0; ok && i < count; i++) {
            const lancius_st_tensor* t = &tensors[i];
            uint64_t elems = 1;
            for (uint32_t d = 0; d < t->rank; d++) elems *= t->shape[d];
            uint64_t bytes = elems * lancius_st_dtype_size(t->dtype);
            if (bytes > 0 && fwrite(t->data, 1, (size_t)bytes, f) != (size_t)bytes) ok = 0;
        }
        if (ok && fflush(f) != 0) ok = 0;
        if (ok) {
            int fd2 = fileno(f);
            if (fd2 >= 0 && fsync(fd2) != 0) ok = 0;
        }
        if (fclose(f) != 0) ok = 0;
        free(js.buf);
        if (!ok || rename(tmp, path) != 0) {
            unlink(tmp);
            free(tmp);
            lancius_set_error(LANCIUS_ERROR_IO);
            return -1;
        }
        free(tmp);
    }
    return 0;

oom:
    free(js.buf);
    lancius_set_error(LANCIUS_ERROR_OOM);
    return -1;
}
