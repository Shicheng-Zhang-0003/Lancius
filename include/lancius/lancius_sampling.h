/**
 * @file lancius_sampling.h
 * @brief Host-side token sampling and a model-agnostic generation loop.
 *
 * Sampling is deliberately not a graph op. The runtime produces a logits
 * vector; decoding policy (greedy / temperature / top-k / top-p) is a
 * property of the session, not of the trained weights. Keeping it here
 * means no model has to be re-exported to change a sampling parameter.
 *
 * The sampler owns an xorshift64* state and is deterministic for a seed.
 * It is not thread-safe; use one sampler per generation thread.
 */
#ifndef LANCIUS_SAMPLING_H
#define LANCIUS_SAMPLING_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t state;
} lancius_sampler_t;

void lancius_sampler_seed(lancius_sampler_t* s, uint64_t seed);
uint64_t lancius_sampler_u64(lancius_sampler_t* s);
double lancius_sampler_uniform(lancius_sampler_t* s); /* [0,1) */

typedef struct {
    /* <= 0 means greedy (argmax); top_k/top_p/min_p are ignored. */
    double temperature;
    /* 0 means no top-k truncation. */
    size_t top_k;
    /* (0,1]; 1.0 means no nucleus truncation. */
    double top_p;
    /* <= 1.0 disables. > 1 divides positive logits and multiplies negative
     * ones for every token already in the history (HF semantics). */
    double repetition_penalty;
    /* 0 disables. Subtracted once per distinct history token. */
    double presence_penalty;
    /* 0 disables. Subtracted once per history occurrence. */
    double frequency_penalty;
    /* <= 0 disables. Keeps tokens with probability >= min_p * max prob. */
    double min_p;
} lancius_sample_config_t;

/* All-off defaults: greedy, top_p 1, repetition penalty 1 (others 0). */
static inline lancius_sample_config_t lancius_sample_config_default(void) {
    lancius_sample_config_t c = {0};
    c.top_p = 1.0;
    c.repetition_penalty = 1.0;
    return c;
}

/* Greedy, no RNG, ties resolve to the lowest index. */
int lancius_sample_argmax(const double* logits, size_t vocab, uint32_t* out_token);

/* Temperature -> top-k -> top-p -> min-p sampling. Returns 0 on success, -1
 * with a thread-local error for non-finite logits or an invalid config. */
int lancius_sample_token(lancius_sampler_t* s, const double* logits, size_t vocab,
                         const lancius_sample_config_t* cfg, uint32_t* out_token);

/* Same, but applies repetition/presence/frequency penalties against
 * `history` (may be NULL when history_len is 0) before truncation. */
int lancius_sample_token_with_history(lancius_sampler_t* s, const double* logits, size_t vocab,
                                      const lancius_sample_config_t* cfg,
                                      const uint32_t* history, size_t history_len,
                                      uint32_t* out_token);

/*
 * Model-agnostic autoregressive loop.
 *
 * `logits_fn(ctx, tokens, n_tokens, logits_out)` must fill `vocab` logits
 * for the next token given the whole sequence so far. The caller owns the
 * model, KV cache, and batching policy; this loop only owns the decode
 * policy. `prompt` may be NULL when prompt_len is 0.
 *
 * Sampling applies the cfg penalties against the tokens already in
 * out_tokens (prompt + generated), so repetition penalties work without
 * the caller tracking history.
 *
 * `out_tokens` must hold prompt_len + max_new tokens. Generation stops
 * early when eos_token is produced (set has_eos to enable). On success
 * *out_len is the total number of tokens in out_tokens (prompt + new).
 */
typedef int (*lancius_logits_fn)(void* ctx, const uint32_t* tokens, size_t n_tokens,
                                 double* logits_out);

/* Per-token notification for lancius_generate_stream: `index` is the
 * position in out_tokens. Return 0 to continue, nonzero to stop early. */
typedef int (*lancius_token_fn)(void* ctx, uint32_t token, size_t index);

int lancius_generate(lancius_sampler_t* s,
                     lancius_logits_fn logits_fn, void* ctx, size_t vocab,
                     const uint32_t* prompt, size_t prompt_len,
                     size_t max_new,
                     const lancius_sample_config_t* cfg,
                     uint32_t eos_token, int has_eos,
                     uint32_t* out_tokens, size_t out_cap, size_t* out_len);

/* Same loop, calling on_token (when non-NULL) as each token is produced.
 * A nonzero callback return stops generation early and is still success. */
int lancius_generate_stream(lancius_sampler_t* s,
                            lancius_logits_fn logits_fn, void* ctx, size_t vocab,
                            const uint32_t* prompt, size_t prompt_len,
                            size_t max_new,
                            const lancius_sample_config_t* cfg,
                            uint32_t eos_token, int has_eos,
                            lancius_token_fn on_token, void* on_ctx,
                            uint32_t* out_tokens, size_t out_cap, size_t* out_len);

/*
 * Constrained generation: `filter` (when non-NULL) is called with the tokens
 * produced so far and may rewrite `logits` in place before sampling, e.g. to
 * set -INFINITY on tokens a grammar forbids. Returning nonzero aborts
 * generation with a thread-local error. This is how a creation model is kept
 * inside a valid expression/step language without baking the grammar into
 * the weights.
 */
typedef int (*lancius_logits_filter_fn)(void* ctx, const uint32_t* tokens, size_t n_tokens,
                                        double* logits, size_t vocab);

int lancius_generate_constrained(lancius_sampler_t* s,
                                 lancius_logits_fn logits_fn, void* ctx,
                                 lancius_logits_filter_fn filter, void* filter_ctx,
                                 size_t vocab,
                                 const uint32_t* prompt, size_t prompt_len,
                                 size_t max_new,
                                 const lancius_sample_config_t* cfg,
                                 uint32_t eos_token, int has_eos,
                                 lancius_token_fn on_token, void* on_ctx,
                                 uint32_t* out_tokens, size_t out_cap, size_t* out_len);

/*
 * Judge-and-select: draw `n_candidates` samples with the same policy, score
 * each complete sequence with `score`, and keep the best one.
 *
 * `logits_fn` must tolerate being restarted for each candidate (the decode
 * session does: it resets when the sequence rewinds). The score callback
 * owns its own model and returns a higher-is-better scalar. Ties keep the
 * earliest candidate. *best_score receives the winning score.
 */
typedef int (*lancius_score_fn)(void* ctx, const uint32_t* tokens, size_t n_tokens,
                                double* score_out);

int lancius_generate_best_of(lancius_sampler_t* s,
                             lancius_logits_fn logits_fn, void* ctx, size_t vocab,
                             const uint32_t* prompt, size_t prompt_len,
                             size_t max_new,
                             const lancius_sample_config_t* cfg,
                             uint32_t eos_token, int has_eos,
                             lancius_score_fn score, void* score_ctx,
                             size_t n_candidates,
                             uint32_t* out_tokens, size_t out_cap, size_t* out_len,
                             double* best_score);

/*
 * Batched autoregressive loop: `batch` sequences advance together.
 *
 * `tokens` is a [batch, stride] matrix; row b holds sequence b's history of
 * `n_tokens` tokens (all rows have the same length). `logits_fn` must fill
 * `logits_out` as [batch, vocab]. `active[b]` (in/out) marks running rows:
 * inactive rows are not advanced and their out_lens stay frozen; a row is
 * deactivated when it emits eos_token (has_eos).
 *
 * The prompt is replicated into every row; out_lens receive each row's final
 * length. `stride` must fit prompt_len + max_new.
 */
typedef int (*lancius_batched_logits_fn)(void* ctx, const uint32_t* tokens,
                                         size_t stride, size_t n_tokens,
                                         size_t batch, double* logits_out);

int lancius_generate_batched(lancius_sampler_t* s,
                             lancius_batched_logits_fn logits_fn, void* ctx,
                             size_t vocab, size_t batch,
                             const uint32_t* prompt, size_t prompt_len, size_t stride,
                             size_t max_new,
                             const lancius_sample_config_t* cfg,
                             uint32_t eos_token, int has_eos,
                             int* active,
                             uint32_t* out_tokens, size_t* out_lens);

/*
 * Rejection sampling (STaR-style self-training): draw `n_candidates`
 * completions with the same policy, score each with `score`
 * (higher-is-better), and keep those with score >= min_score, up to
 * `max_accept`. Accepted sequences are packed into out_tokens
 * [max_accept, stride] with their lengths in out_lens; *out_accepted is the
 * number kept. stride must fit prompt_len + max_new.
 */
int lancius_rejection_sample(lancius_sampler_t* s,
                             lancius_logits_fn logits_fn, void* ctx, size_t vocab,
                             const uint32_t* prompt, size_t prompt_len,
                             size_t max_new, const lancius_sample_config_t* cfg,
                             uint32_t eos_token, int has_eos,
                             lancius_score_fn score, void* score_ctx,
                             size_t n_candidates, double min_score,
                             uint32_t* out_tokens, size_t stride, size_t max_accept,
                             size_t* out_lens, size_t* out_accepted);

/*
 * Self-consistency (majority vote): draw `n_samples` completions, extract a
 * discrete answer from each with `answer_of` (e.g. the token after '='), and
 * return the first completion whose answer is the most frequent one. Ties go
 * to the answer that appeared first. *out_votes gets the winning count.
 * n_samples is capped at 1024.
 */
typedef int (*lancius_answer_fn)(void* ctx, const uint32_t* tokens, size_t n_tokens,
                                 uint32_t* answer);

int lancius_generate_majority(lancius_sampler_t* s,
                              lancius_logits_fn logits_fn, void* ctx, size_t vocab,
                              const uint32_t* prompt, size_t prompt_len,
                              size_t max_new, const lancius_sample_config_t* cfg,
                              uint32_t eos_token, int has_eos,
                              lancius_answer_fn answer_of, void* answer_ctx,
                              size_t n_samples,
                              uint32_t* out_tokens, size_t out_cap, size_t* out_len,
                              uint32_t* out_answer, size_t* out_votes);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_SAMPLING_H */
