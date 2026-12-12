#include "lancius/lancius_tokenizer.h"
#include "lancius/lancius_error.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Representation: token bytes live in one blob; each id stores an offset
 * and length. Vocab-file tokenizers also own an open-addressing hash table
 * (token bytes -> id) for O(text_len * max_token_len) greedy encoding.
 */
struct lancius_tokenizer {
    int byte_level;
    size_t count;
    char* blob;
    size_t blob_len;
    size_t* off;
    uint32_t* len;
    uint32_t* table; /* id+1, 0 = empty; NULL for byte level */
    size_t table_cap;
    size_t max_token_len;
};

#define TOKENIZER_MAX_VOCAB 1048576u
#define TOKENIZER_MAX_TOKEN_LEN 1024u
#define TOKENIZER_MAX_FILE_BYTES (64u * 1024u * 1024u)

lancius_tokenizer* lancius_tokenizer_byte_level(void) {
    lancius_tokenizer* t = (lancius_tokenizer*)calloc(1, sizeof(*t));
    if (!t) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    t->byte_level = 1;
    t->count = 256;
    return t;
}

void lancius_tokenizer_destroy(lancius_tokenizer* t) {
    if (!t) return;
    free(t->blob);
    free(t->off);
    free(t->len);
    free(t->table);
    free(t);
}

size_t lancius_tokenizer_vocab(const lancius_tokenizer* t) {
    return t ? t->count : 0;
}

int lancius_tokenizer_is_byte_level(const lancius_tokenizer* t) {
    return t ? t->byte_level : 0;
}

int lancius_tokenizer_token(const lancius_tokenizer* t, uint32_t id,
                            char* buf, size_t cap, size_t* out_len) {
    if (!t || !buf || !out_len) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (t->byte_level) {
        if (id > 255) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
        if (cap < 1) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
        buf[0] = (char)(unsigned char)id;
        *out_len = 1;
        return 0;
    }
    if ((size_t)id >= t->count) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
    size_t len = t->len[id];
    if (len > cap) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    memcpy(buf, t->blob + t->off[id], len);
    *out_len = len;
    return 0;
}

/* FNV-1a over the token bytes. */
static uint64_t hash_bytes(const char* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        h ^= (unsigned char)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static int table_insert(lancius_tokenizer* t, uint32_t id) {
    const char* tok = t->blob + t->off[id];
    size_t len = t->len[id];
    size_t mask = t->table_cap - 1;
    size_t slot = (size_t)(hash_bytes(tok, len) & mask);
    for (size_t probe = 0; probe < t->table_cap; probe++) {
        uint32_t cur = t->table[slot];
        if (cur == 0) {
            t->table[slot] = id + 1;
            return 0;
        }
        uint32_t other = cur - 1;
        if (t->len[other] == len && memcmp(t->blob + t->off[other], tok, len) == 0) {
            lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); /* duplicate token */
            return -1;
        }
        slot = (slot + 1) & mask;
    }
    lancius_set_error(LANCIUS_ERROR_INTERNAL);
    return -1;
}

static int table_find(const lancius_tokenizer* t, const char* p, size_t len, uint32_t* out_id) {
    size_t mask = t->table_cap - 1;
    size_t slot = (size_t)(hash_bytes(p, len) & mask);
    for (size_t probe = 0; probe < t->table_cap; probe++) {
        uint32_t cur = t->table[slot];
        if (cur == 0) return -1;
        uint32_t id = cur - 1;
        if (t->len[id] == len && memcmp(t->blob + t->off[id], p, len) == 0) {
            *out_id = id;
            return 0;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

/* Decode one line of the vocabulary file into `out` (capacity `cap`).
 * Returns the decoded length, or (size_t)-1 on a malformed escape. */
static size_t unescape_line(const char* line, size_t len, char* out, size_t cap) {
    size_t n = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)line[i];
        if (c == '\\') {
            if (i + 1 >= len) return (size_t)-1;
            char e = line[++i];
            unsigned char v;
            if (e == '\\') v = '\\';
            else if (e == 'n') v = '\n';
            else if (e == 'r') v = '\r';
            else if (e == 't') v = '\t';
            else if (e == 'x') {
                if (i + 2 >= len) return (size_t)-1;
                int hi = line[i + 1], lo = line[i + 2];
                int h = (hi >= '0' && hi <= '9') ? hi - '0' : (hi >= 'a' && hi <= 'f') ? hi - 'a' + 10 : (hi >= 'A' && hi <= 'F') ? hi - 'A' + 10 : -1;
                int l = (lo >= '0' && lo <= '9') ? lo - '0' : (lo >= 'a' && lo <= 'f') ? lo - 'a' + 10 : (lo >= 'A' && lo <= 'F') ? lo - 'A' + 10 : -1;
                if (h < 0 || l < 0) return (size_t)-1;
                v = (unsigned char)((h << 4) | l);
                i += 2;
            } else return (size_t)-1;
            if (n >= cap) return (size_t)-1;
            out[n++] = (char)v;
        } else {
            if (n >= cap) return (size_t)-1;
            out[n++] = (char)c;
        }
    }
    return n;
}

lancius_tokenizer* lancius_tokenizer_load(const char* path) {
    if (!path) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }

    FILE* f = fopen(path, "rb");
    if (!f) { lancius_set_error(LANCIUS_ERROR_IO); return NULL; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); lancius_set_error(LANCIUS_ERROR_IO); return NULL; }
    long sz = ftell(f);
    if (sz < 0 || (unsigned long)sz > TOKENIZER_MAX_FILE_BYTES) { fclose(f); lancius_set_error(LANCIUS_ERROR_LIMIT); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); lancius_set_error(LANCIUS_ERROR_IO); return NULL; }
    char* data = (char*)malloc((size_t)sz + 1);
    if (!data) { fclose(f); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    size_t got = sz > 0 ? fread(data, 1, (size_t)sz, f) : 0;
    int read_err = ferror(f);
    fclose(f);
    if (read_err || got != (size_t)sz) { free(data); lancius_set_error(LANCIUS_ERROR_IO); return NULL; }
    data[got] = 0;

    lancius_tokenizer* t = (lancius_tokenizer*)calloc(1, sizeof(*t));
    if (!t) { free(data); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }

    /* Count non-empty lines first (a trailing newline is not an entry). */
    size_t count = 0;
    {
        size_t start = 0;
        for (size_t i = 0; i <= got; i++) {
            if (i == got || data[i] == '\n') {
                size_t len = i - start;
                if (len > 0 && data[start + len - 1] == '\r') len--;
                if (len > 0) count++;
                start = i + 1;
            }
        }
    }
    if (count == 0 || count > TOKENIZER_MAX_VOCAB) {
        free(data);
        lancius_tokenizer_destroy(t);
        lancius_set_error(count == 0 ? LANCIUS_ERROR_INVALID_MODEL : LANCIUS_ERROR_LIMIT);
        return NULL;
    }

    t->count = count;
    t->off = (size_t*)malloc(count * sizeof(size_t));
    t->len = (uint32_t*)malloc(count * sizeof(uint32_t));
    t->blob = (char*)malloc((size_t)sz + count); /* upper bound: unescaped <= input */
    if (!t->off || !t->len || !t->blob) {
        free(data);
        lancius_tokenizer_destroy(t);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return NULL;
    }

    size_t id = 0, blob_at = 0, start = 0;
    for (size_t i = 0; i <= got; i++) {
        if (i != got && data[i] != '\n') continue;
        size_t len = i - start;
        if (len > 0 && data[start + len - 1] == '\r') len--;
        if (len > 0) {
            size_t n = unescape_line(data + start, len, t->blob + blob_at, TOKENIZER_MAX_TOKEN_LEN);
            if (n == (size_t)-1 || n == 0) {
                free(data);
                lancius_tokenizer_destroy(t);
                lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
                return NULL;
            }
            t->off[id] = blob_at;
            t->len[id] = (uint32_t)n;
            blob_at += n;
            id++;
        } else if (!(i == got && start == got)) {
            /* Only the empty tail after a trailing newline is allowed. */
            free(data);
            lancius_tokenizer_destroy(t);
            lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
            return NULL;
        }
        start = i + 1;
    }
    free(data);
    if (id != count) {
        lancius_tokenizer_destroy(t);
        lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return NULL;
    }
    t->blob_len = blob_at;

    for (size_t k = 0; k < count; k++) {
        if (t->len[k] > t->max_token_len) t->max_token_len = t->len[k];
    }

    size_t cap = 16;
    while (cap < count * 2) {
        if (cap > SIZE_MAX / 2) { lancius_tokenizer_destroy(t); lancius_set_error(LANCIUS_ERROR_OVERFLOW); return NULL; }
        cap *= 2;
    }
    t->table_cap = cap;
    t->table = (uint32_t*)calloc(cap, sizeof(uint32_t));
    if (!t->table) { lancius_tokenizer_destroy(t); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    for (size_t k = 0; k < count; k++) {
        if (table_insert(t, (uint32_t)k) != 0) {
            lancius_tokenizer_destroy(t);
            return NULL;
        }
    }
    return t;
}

int lancius_tokenizer_encode(const lancius_tokenizer* t,
                             const char* text, size_t len,
                             uint32_t* out_ids, size_t out_cap, size_t* out_n) {
    if (!t || (!text && len > 0) || (!out_ids && out_cap > 0) || !out_n) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return -1;
    }
    if (t->byte_level) {
        if (len > out_cap) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
        for (size_t i = 0; i < len; i++) out_ids[i] = (uint32_t)(unsigned char)text[i];
        *out_n = len;
        return 0;
    }

    size_t n = 0, pos = 0;
    while (pos < len) {
        size_t avail = len - pos;
        size_t try_len = avail < t->max_token_len ? avail : t->max_token_len;
        uint32_t id = 0;
        size_t matched = 0;
        for (size_t l = try_len; l >= 1; l--) {
            if (table_find(t, text + pos, l, &id) == 0) {
                matched = l;
                break;
            }
        }
        if (matched == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
        if (n >= out_cap) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
        out_ids[n++] = id;
        pos += matched;
    }
    *out_n = n;
    return 0;
}

int lancius_tokenizer_decode(const lancius_tokenizer* t,
                             const uint32_t* ids, size_t n,
                             char* out_text, size_t out_cap, size_t* out_len) {
    if (!t || (!ids && n > 0) || (!out_text && out_cap > 0) || !out_len) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return -1;
    }
    size_t at = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t id = ids[i];
        if (t->byte_level) {
            if (id > 255) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
            if (at >= out_cap) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
            out_text[at++] = (char)(unsigned char)id;
        } else {
            if ((size_t)id >= t->count) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
            size_t len = t->len[id];
            if (len > out_cap - at) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
            memcpy(out_text + at, t->blob + t->off[id], len);
            at += len;
        }
    }
    *out_len = at;
    return 0;
}
