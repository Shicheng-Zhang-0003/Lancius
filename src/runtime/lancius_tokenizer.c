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
    /* BPE merges (optional): merge i produces token 256+i from (ml[i], mr[i]). */
    uint32_t* ml;
    uint32_t* mr;
    size_t n_merges;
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
    free(t->ml);
    free(t->mr);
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
    if (t->n_merges > 0) {
        /* Standard BPE: start from bytes, repeatedly merge the lowest-rank
         * adjacent pair until no pair has a rank. */
        if (len > SIZE_MAX / sizeof(uint32_t)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
        uint32_t* sym = (uint32_t*)malloc((len ? len : 1) * sizeof(uint32_t));
        if (!sym) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
        size_t n = len;
        for (size_t i = 0; i < len; i++) sym[i] = (uint32_t)(unsigned char)text[i];
        for (;;) {
            size_t best_rank = SIZE_MAX;
            size_t best_at = SIZE_MAX;
            for (size_t i = 0; i + 1 < n; i++) {
                for (size_t r = 0; r < t->n_merges; r++) {
                    if (t->ml[r] == sym[i] && t->mr[r] == sym[i + 1]) {
                        if (r < best_rank) { best_rank = r; best_at = i; }
                        break;
                    }
                }
            }
            if (best_at == SIZE_MAX) break;
            uint32_t merged = (uint32_t)(256 + best_rank);
            sym[best_at] = merged;
            memmove(sym + best_at + 1, sym + best_at + 2, (n - best_at - 2) * sizeof(uint32_t));
            n--;
        }
        if (n > out_cap) { free(sym); lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
        memcpy(out_ids, sym, n * sizeof(uint32_t));
        *out_n = n;
        free(sym);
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

size_t lancius_tokenizer_merge_count(const lancius_tokenizer* t) {
    return t ? t->n_merges : 0;
}

lancius_tokenizer* lancius_tokenizer_load_bpe(const char* vocab_path, const char* merges_path) {
    lancius_tokenizer* t = lancius_tokenizer_load(vocab_path);
    if (!t) return NULL;
    if (!merges_path) return t;

    FILE* f = fopen(merges_path, "rb");
    if (!f) { lancius_tokenizer_destroy(t); lancius_set_error(LANCIUS_ERROR_IO); return NULL; }
    size_t cap = 64, n = 0;
    uint32_t* ml = (uint32_t*)malloc(cap * sizeof(uint32_t));
    uint32_t* mr = (uint32_t*)malloc(cap * sizeof(uint32_t));
    if (!ml || !mr) { free(ml); free(mr); fclose(f); lancius_tokenizer_destroy(t); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    unsigned long long l = 0, r = 0;
    while (fscanf(f, "%llu %llu", &l, &r) == 2) {
        /* Each merge must reference existing ids and produce the next one. */
        if (l >= 256 + n || r >= 256 + n || 256 + n >= t->count) {
            free(ml); free(mr); fclose(f);
            lancius_tokenizer_destroy(t);
            lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
            return NULL;
        }
        if (n == cap) {
            size_t nc = cap * 2;
            uint32_t* nml = (uint32_t*)realloc(ml, nc * sizeof(uint32_t));
            if (!nml) { free(ml); free(mr); fclose(f); lancius_tokenizer_destroy(t); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
            ml = nml;
            uint32_t* nmr = (uint32_t*)realloc(mr, nc * sizeof(uint32_t));
            if (!nmr) { free(ml); free(mr); fclose(f); lancius_tokenizer_destroy(t); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
            mr = nmr;
            cap = nc;
        }
        ml[n] = (uint32_t)l;
        mr[n] = (uint32_t)r;
        n++;
    }
    fclose(f);
    t->ml = ml;
    t->mr = mr;
    t->n_merges = n;
    return t;
}

static int write_escaped(FILE* f, const char* p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)p[i];
        const char* esc = NULL;
        char hex[8];
        if (c == '\\') esc = "\\\\";
        else if (c == '\n') esc = "\\n";
        else if (c == '\r') esc = "\\r";
        else if (c == '\t') esc = "\\t";
        else if (c < 0x20 || c >= 0x7F) { snprintf(hex, sizeof(hex), "\\x%02x", c); esc = hex; }
        if (esc) { if (fputs(esc, f) < 0) return -1; }
        else if (fputc(c, f) < 0) return -1;
    }
    return 0;
}

int lancius_bpe_train(const char* text, size_t len, size_t vocab_size,
                      const char* out_vocab_path, const char* out_merges_path) {
    if ((!text && len > 0) || !out_vocab_path || !out_merges_path) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (vocab_size <= 256 || vocab_size > 65536 || len == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (len > SIZE_MAX / sizeof(uint32_t)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }

    uint32_t* sym = (uint32_t*)malloc(len * sizeof(uint32_t));
    if (!sym) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    size_t n = len;
    for (size_t i = 0; i < len; i++) sym[i] = (uint32_t)(unsigned char)text[i];

    size_t want_merges = vocab_size - 256;
    uint32_t* ml = (uint32_t*)malloc(want_merges * sizeof(uint32_t));
    uint32_t* mr = (uint32_t*)malloc(want_merges * sizeof(uint32_t));
    /* Full token bytes for every id (bytes concatenate on each merge). */
    char** tok = (char**)calloc(vocab_size, sizeof(char*));
    uint32_t* tlen = (uint32_t*)calloc(vocab_size, sizeof(uint32_t));
    if (!ml || !mr || !tok || !tlen) { free(ml); free(mr); free(tok); free(tlen); free(sym); lancius_set_error(LANCIUS_ERROR_OOM); return -1; }

    int rc = -1;
    for (size_t i = 0; i < 256; i++) {
        tok[i] = (char*)malloc(1);
        if (!tok[i]) goto done;
        tok[i][0] = (char)(unsigned char)i;
        tlen[i] = 1;
    }

    size_t learned = 0;
    while (learned < want_merges) {
        /* Most frequent adjacent pair (ties: first seen). */
        size_t best_count = 0;
        uint32_t best_l = 0, best_r = 0;
        for (size_t i = 0; i + 1 < n; i++) {
            uint32_t l = sym[i], r = sym[i + 1];
            size_t cnt = 0;
            for (size_t j = i; j + 1 < n; j++) if (sym[j] == l && sym[j + 1] == r) cnt++;
            if (cnt > best_count) { best_count = cnt; best_l = l; best_r = r; }
        }
        if (best_count < 2) break; /* nothing left to merge */
        uint32_t id = (uint32_t)(256 + learned);
        uint32_t nl = tlen[best_l] + tlen[best_r];
        tok[id] = (char*)malloc(nl);
        if (!tok[id]) goto done;
        memcpy(tok[id], tok[best_l], tlen[best_l]);
        memcpy(tok[id] + tlen[best_l], tok[best_r], tlen[best_r]);
        tlen[id] = nl;
        ml[learned] = best_l;
        mr[learned] = best_r;
        learned++;
        size_t w = 0;
        for (size_t i = 0; i < n;) {
            if (i + 1 < n && sym[i] == best_l && sym[i + 1] == best_r) { sym[w++] = id; i += 2; }
            else sym[w++] = sym[i++];
        }
        n = w;
    }

    {
        FILE* fv = fopen(out_vocab_path, "wb");
        if (!fv) { lancius_set_error(LANCIUS_ERROR_IO); goto done; }
        int ok = 1;
        for (size_t id = 0; id < 256 + learned && ok; id++)
            if (write_escaped(fv, tok[id], tlen[id]) != 0 || fputc('\n', fv) < 0) ok = 0;
        if (fclose(fv) != 0) ok = 0;
        if (!ok) { lancius_set_error(LANCIUS_ERROR_IO); goto done; }
        FILE* fm = fopen(out_merges_path, "wb");
        if (!fm) { lancius_set_error(LANCIUS_ERROR_IO); goto done; }
        for (size_t i = 0; i < learned && ok; i++)
            if (fprintf(fm, "%u %u\n", ml[i], mr[i]) < 0) ok = 0;
        if (fclose(fm) != 0) ok = 0;
        if (!ok) { lancius_set_error(LANCIUS_ERROR_IO); goto done; }
    }
    rc = 0;

done:
    if (tok) for (size_t i = 0; i < vocab_size; i++) free(tok[i]);
    free(tok);
    free(tlen);
    free(ml);
    free(mr);
    free(sym);
    return rc;
}
