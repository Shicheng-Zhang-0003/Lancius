#include "lancius/lancius_grammar.h"
#include "lancius/lancius_error.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Dense tables larger than this are rejected (64M entries = 256 MB). */
#define DFA_MAX_ENTRIES ((size_t)64 * 1024 * 1024)

struct lancius_token_dfa {
    size_t n_states;
    size_t vocab;
    uint32_t start;
    uint32_t* table;   /* [n_states * vocab], UINT32_MAX = no transition */
    uint8_t* accept;   /* [n_states] */
};

lancius_token_dfa* lancius_token_dfa_create(size_t n_states, size_t vocab,
                                           uint32_t start_state,
                                           const uint32_t* accept_states,
                                           size_t n_accept) {
    if (n_states == 0 || vocab == 0 || start_state >= n_states) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
        return NULL;
    }
    if (n_states > DFA_MAX_ENTRIES / vocab) { lancius_set_error(LANCIUS_ERROR_LIMIT); return NULL; }
    if (!accept_states && n_accept > 0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }

    lancius_token_dfa* dfa = (lancius_token_dfa*)calloc(1, sizeof(*dfa));
    if (!dfa) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    dfa->n_states = n_states;
    dfa->vocab = vocab;
    dfa->start = start_state;
    dfa->table = (uint32_t*)malloc(n_states * vocab * sizeof(uint32_t));
    dfa->accept = (uint8_t*)calloc(n_states, 1);
    if (!dfa->table || !dfa->accept) {
        lancius_token_dfa_destroy(dfa);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return NULL;
    }
    for (size_t i = 0; i < n_states * vocab; i++) dfa->table[i] = UINT32_MAX;
    for (size_t i = 0; i < n_accept; i++) {
        if (accept_states[i] >= n_states) {
            lancius_token_dfa_destroy(dfa);
            lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
            return NULL;
        }
        dfa->accept[accept_states[i]] = 1;
    }
    return dfa;
}

void lancius_token_dfa_destroy(lancius_token_dfa* dfa) {
    if (!dfa) return;
    free(dfa->table);
    free(dfa->accept);
    free(dfa);
}

size_t lancius_token_dfa_n_states(const lancius_token_dfa* dfa) { return dfa ? dfa->n_states : 0; }
size_t lancius_token_dfa_vocab(const lancius_token_dfa* dfa) { return dfa ? dfa->vocab : 0; }

int lancius_token_dfa_set_transition(lancius_token_dfa* dfa, uint32_t from,
                                     uint32_t token, uint32_t to) {
    if (!dfa) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if ((size_t)from >= dfa->n_states || (size_t)token >= dfa->vocab || (size_t)to >= dfa->n_states) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
        return -1;
    }
    dfa->table[(size_t)from * dfa->vocab + token] = to;
    return 0;
}

int lancius_token_dfa_set_range(lancius_token_dfa* dfa, uint32_t from,
                                uint32_t begin, uint32_t end, uint32_t to) {
    if (!dfa) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if ((size_t)from >= dfa->n_states || (size_t)to >= dfa->n_states || begin > end || (size_t)end > dfa->vocab) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
        return -1;
    }
    for (uint32_t t = begin; t < end; t++) dfa->table[(size_t)from * dfa->vocab + t] = to;
    return 0;
}

int lancius_token_dfa_state(const lancius_token_dfa* dfa, const uint32_t* tokens,
                            size_t n, uint32_t* out_state) {
    if (!dfa || (!tokens && n > 0) || !out_state) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    uint32_t st = dfa->start;
    for (size_t i = 0; i < n; i++) {
        if ((size_t)tokens[i] >= dfa->vocab) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        uint32_t nx = dfa->table[(size_t)st * dfa->vocab + tokens[i]];
        if (nx == UINT32_MAX) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
        st = nx;
    }
    *out_state = st;
    return 0;
}

int lancius_token_dfa_is_accept(const lancius_token_dfa* dfa, uint32_t state) {
    if (!dfa || (size_t)state >= dfa->n_states) return 0;
    return dfa->accept[state] ? 1 : 0;
}

size_t lancius_token_dfa_allowed(const lancius_token_dfa* dfa, uint32_t state) {
    if (!dfa || (size_t)state >= dfa->n_states) return 0;
    size_t count = 0;
    const uint32_t* row = dfa->table + (size_t)state * dfa->vocab;
    for (size_t v = 0; v < dfa->vocab; v++) if (row[v] != UINT32_MAX) count++;
    return count;
}

int lancius_token_dfa_filter(void* ctx, const uint32_t* tokens, size_t n_tokens,
                             double* logits, size_t vocab) {
    lancius_token_dfa* dfa = (lancius_token_dfa*)ctx;
    if (!dfa || !logits) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (vocab != dfa->vocab) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
    uint32_t st = 0;
    if (lancius_token_dfa_state(dfa, tokens, n_tokens, &st) != 0) return -1;
    const uint32_t* row = dfa->table + (size_t)st * dfa->vocab;
    size_t allowed = 0;
    for (size_t v = 0; v < vocab; v++) {
        if (row[v] == UINT32_MAX) {
            logits[v] = -INFINITY;
        } else {
            allowed++;
        }
    }
    if (allowed == 0) {
        /* Dead end: no token can continue, so generation must stop loudly
         * rather than sample from an all-masked row. */
        lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
        return -1;
    }
    return 0;
}

/* ---------------- character DFA + token-DFA compiler ---------------- */

struct lancius_char_dfa {
    size_t n_states;
    uint32_t start;
    uint32_t* table; /* [n_states * 256], UINT32_MAX = none */
    uint8_t* accept;
};

lancius_char_dfa* lancius_char_dfa_create(size_t n_states, uint32_t start_state) {
    if (n_states == 0 || start_state >= n_states) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }
    if (n_states > DFA_MAX_ENTRIES / 256) { lancius_set_error(LANCIUS_ERROR_LIMIT); return NULL; }
    lancius_char_dfa* d = (lancius_char_dfa*)calloc(1, sizeof(*d));
    if (!d) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    d->n_states = n_states;
    d->start = start_state;
    d->table = (uint32_t*)malloc(n_states * 256 * sizeof(uint32_t));
    d->accept = (uint8_t*)calloc(n_states, 1);
    if (!d->table || !d->accept) {
        lancius_char_dfa_destroy(d);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return NULL;
    }
    for (size_t i = 0; i < n_states * 256; i++) d->table[i] = UINT32_MAX;
    return d;
}

void lancius_char_dfa_destroy(lancius_char_dfa* dfa) {
    if (!dfa) return;
    free(dfa->table);
    free(dfa->accept);
    free(dfa);
}

size_t lancius_char_dfa_states(const lancius_char_dfa* dfa) { return dfa ? dfa->n_states : 0; }
uint32_t lancius_char_dfa_start(const lancius_char_dfa* dfa) { return dfa ? dfa->start : UINT32_MAX; }

int lancius_char_dfa_set_transition(lancius_char_dfa* dfa, uint32_t from, uint8_t byte, uint32_t to) {
    if (!dfa) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if ((size_t)from >= dfa->n_states || (size_t)to >= dfa->n_states) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    dfa->table[(size_t)from * 256 + byte] = to;
    return 0;
}

int lancius_char_dfa_set_range(lancius_char_dfa* dfa, uint32_t from, uint8_t begin, uint8_t end, uint32_t to) {
    if (!dfa) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if ((size_t)from >= dfa->n_states || (size_t)to >= dfa->n_states || begin > end) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1;
    }
    for (unsigned b = begin; b < end; b++) dfa->table[(size_t)from * 256 + b] = to;
    return 0;
}

int lancius_char_dfa_set_accept(lancius_char_dfa* dfa, uint32_t state, int accept) {
    if (!dfa) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if ((size_t)state >= dfa->n_states) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    dfa->accept[state] = accept ? 1 : 0;
    return 0;
}

int lancius_char_dfa_accepts(const lancius_char_dfa* dfa, uint32_t state) {
    if (!dfa || (size_t)state >= dfa->n_states) return 0;
    return dfa->accept[state] ? 1 : 0;
}

static uint64_t set_hash(const uint64_t* bits, size_t words) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < words; i++) {
        h ^= bits[i];
        h *= 1099511628211ull;
    }
    return h;
}

lancius_token_dfa* lancius_token_dfa_compile(const lancius_char_dfa* cd,
                                             const lancius_tokenizer* tk,
                                             size_t max_states) {
    if (!cd || !tk || max_states == 0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    const size_t nchar = cd->n_states;
    const size_t vocab = lancius_tokenizer_vocab(tk);
    if (vocab == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return NULL; }
    if (nchar > DFA_MAX_ENTRIES / 64) { lancius_set_error(LANCIUS_ERROR_LIMIT); return NULL; }
    const size_t words = (nchar + 63) / 64;

    size_t cap = 16;
    while (cap < max_states * 2) {
        if (cap > SIZE_MAX / 2) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return NULL; }
        cap *= 2;
    }

    uint64_t* sets = (uint64_t*)calloc(max_states * words, sizeof(uint64_t));
    uint32_t* hash = (uint32_t*)malloc(cap * sizeof(uint32_t));
    uint32_t* trans = (uint32_t*)malloc(max_states * vocab * sizeof(uint32_t));
    uint64_t* result = (uint64_t*)calloc(words, sizeof(uint64_t));
    char* tokbuf = (char*)malloc(1024);
    lancius_token_dfa* out = NULL;
    if (!sets || !hash || !trans || !result || !tokbuf) { lancius_set_error(LANCIUS_ERROR_OOM); goto done; }
    for (size_t i = 0; i < cap; i++) hash[i] = UINT32_MAX;
    for (size_t i = 0; i < max_states * vocab; i++) trans[i] = UINT32_MAX;

    /* Start set: {start}. */
    size_t n_sets = 1;
    sets[cd->start / 64] |= 1ull << (cd->start % 64);
    {
        uint64_t h = set_hash(sets, words);
        size_t slot = (size_t)(h & (cap - 1));
        while (hash[slot] != UINT32_MAX) slot = (slot + 1) & (cap - 1);
        hash[slot] = 0;
    }

    for (size_t cur = 0; cur < n_sets; cur++) {
        for (size_t tok = 0; tok < vocab; tok++) {
            size_t tlen = 0;
            if (lancius_tokenizer_token(tk, (uint32_t)tok, tokbuf, 1024, &tlen) != 0) goto done;
            memset(result, 0, words * sizeof(uint64_t));
            int any = 0;
            for (size_t cs = 0; cs < nchar; cs++) {
                if (!((sets[cur * words + cs / 64] >> (cs % 64)) & 1ull)) continue;
                uint32_t st = (uint32_t)cs;
                for (size_t bi = 0; bi < tlen && st != UINT32_MAX; bi++)
                    st = cd->table[(size_t)st * 256 + (uint8_t)tokbuf[bi]];
                if (st != UINT32_MAX) {
                    result[st / 64] |= 1ull << (st % 64);
                    any = 1;
                }
            }
            if (!any) continue;
            uint64_t h = set_hash(result, words);
            size_t slot = (size_t)(h & (cap - 1));
            uint32_t id = UINT32_MAX;
            while (hash[slot] != UINT32_MAX) {
                uint32_t cand = hash[slot];
                if (memcmp(sets + (size_t)cand * words, result, words * sizeof(uint64_t)) == 0) { id = cand; break; }
                slot = (slot + 1) & (cap - 1);
            }
            if (id == UINT32_MAX) {
                if (n_sets >= max_states) {
                    lancius_set_error(LANCIUS_ERROR_LIMIT);
                    goto done;
                }
                id = (uint32_t)n_sets;
                memcpy(sets + n_sets * words, result, words * sizeof(uint64_t));
                n_sets++;
                hash[slot] = id;
            }
            trans[cur * vocab + tok] = id;
        }
    }

    /* Materialize the token DFA: a state is accepting when any member is. */
    {
        uint32_t* accepts = (uint32_t*)malloc(n_sets * sizeof(uint32_t));
        if (!accepts) { lancius_set_error(LANCIUS_ERROR_OOM); goto done; }
        size_t n_accept = 0;
        for (size_t st = 0; st < n_sets; st++) {
            int acc = 0;
            for (size_t cs = 0; cs < nchar && !acc; cs++)
                if (((sets[st * words + cs / 64] >> (cs % 64)) & 1ull) && cd->accept[cs]) acc = 1;
            if (acc) accepts[n_accept++] = (uint32_t)st;
        }
        lancius_token_dfa* td = lancius_token_dfa_create(n_sets, vocab, 0, accepts, n_accept);
        free(accepts);
        if (!td) goto done;
        for (size_t st = 0; st < n_sets; st++)
            for (size_t tok = 0; tok < vocab; tok++) {
                uint32_t to = trans[st * vocab + tok];
                if (to != UINT32_MAX && lancius_token_dfa_set_transition(td, (uint32_t)st, (uint32_t)tok, to) != 0) {
                    lancius_token_dfa_destroy(td);
                    goto done;
                }
            }
        out = td;
    }

done:
    free(sets); free(hash); free(trans); free(result); free(tokbuf);
    return out;
}
