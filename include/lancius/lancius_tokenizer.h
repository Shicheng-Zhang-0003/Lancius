/**
 * @file lancius_tokenizer.h
 * @brief Minimal, strict token <-> id conversion for text I/O.
 *
 * Two tokenizers are provided:
 *
 *   - byte level: id == byte value, vocabulary 256. Encode copies UTF-8
 *     bytes; decode refuses ids >= 256. This is enough to train and sample
 *     a byte-level language model with no vocabulary file.
 *
 *   - vocabulary file: one token per line, id == line number (0-based).
 *     Lines support the escapes \\\\ \\n \\r \\t \\xHH so whitespace and
 *     arbitrary bytes can be tokens. Encoding is greedy longest match.
 *
 * Both are strict: invalid ids, unencodable text, duplicate or empty
 * vocabulary entries, and too-small output buffers fail loud with a
 * thread-local error instead of silently dropping data.
 */
#ifndef LANCIUS_TOKENIZER_H
#define LANCIUS_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lancius_tokenizer lancius_tokenizer;

/* Identity mapping over bytes; vocabulary 256. */
lancius_tokenizer* lancius_tokenizer_byte_level(void);

/*
 * Load a vocabulary file (one token per line, escapes as above).
 * Returns NULL with a thread-local error on a missing file, an empty
 * vocabulary, an empty or duplicate token, an over-long token, or too
 * many entries.
 */
lancius_tokenizer* lancius_tokenizer_load(const char* path);

void lancius_tokenizer_destroy(lancius_tokenizer* t);
size_t lancius_tokenizer_vocab(const lancius_tokenizer* t);

/* 1 if this tokenizer maps ids to raw bytes (byte level), else 0. */
int lancius_tokenizer_is_byte_level(const lancius_tokenizer* t);

/*
 * Copy token `id`'s bytes into buf (no terminator is written) and set
 * *out_len. Returns 0, or -1 with a thread-local error for an unknown id or
 * a buffer that is too small.
 */
int lancius_tokenizer_token(const lancius_tokenizer* t, uint32_t id,
                            char* buf, size_t cap, size_t* out_len);

/*
 * Encode `len` bytes of `text` into `out_ids` (capacity `out_cap`).
 * Returns 0 and writes `*out_n` ids on success; -1 with a thread-local
 * error if the buffer is too small or a byte has no matching token.
 */
int lancius_tokenizer_encode(const lancius_tokenizer* t,
                             const char* text, size_t len,
                             uint32_t* out_ids, size_t out_cap, size_t* out_n);

/*
 * Decode `n` ids into `out_text` as bytes (no terminator is written).
 * Returns 0 and writes `*out_len` bytes on success; -1 with a
 * thread-local error for an unknown id or a too-small buffer.
 */
int lancius_tokenizer_decode(const lancius_tokenizer* t,
                             const uint32_t* ids, size_t n,
                             char* out_text, size_t out_cap, size_t* out_len);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_TOKENIZER_H */
