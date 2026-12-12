#include "lancius/lancius_sampling.h"
#include "lancius/lancius_error.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---- deterministic RNG: xorshift64* (same generator family as the trainer) ---- */
void lancius_sampler_seed(lancius_sampler_t* s, uint64_t seed) {
    if (!s) return;
    /* xorshift64* cannot be seeded with zero. */
    s->state = seed ? seed : 0x9E3779B97F4A7C15ull;
}

uint64_t lancius_sampler_u64(lancius_sampler_t* s) {
    if (!s) return 0;
    uint64_t x = s->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    s->state = x;
    return x * 0x2545F4914F6CDD1Dull;
}

double lancius_sampler_uniform(lancius_sampler_t* s) {
    /* 53 significant bits, exact in [0,1). */
    return (double)(lancius_sampler_u64(s) >> 11) * (1.0 / 9007199254740992.0);
}

/* ---- greedy ---- */
int lancius_sample_argmax(const double* logits, size_t vocab, uint32_t* out_token) {
    if (!logits || !out_token) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (vocab == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    size_t best = 0;
    double best_v = logits[0];
    /* -INFINITY is a masked-out entry (standard for grammar/logit filters);
     * NaN and +INFINITY are corrupt. An all-masked row has no choice. */
    if (isnan(best_v) || best_v == INFINITY) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    for (size_t i = 1; i < vocab; i++) {
        double v = logits[i];
        if (isnan(v) || v == INFINITY) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (v > best_v) { best_v = v; best = i; }
    }
    if (best_v == -INFINITY) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    *out_token = (uint32_t)best;
    return 0;
}

typedef struct {
    double value;
    uint32_t index;
} sample_candidate;

static int candidate_desc_cmp(const void* pa, const void* pb) {
    const sample_candidate* a = (const sample_candidate*)pa;
    const sample_candidate* b = (const sample_candidate*)pb;
    if (a->value > b->value) return -1;
    if (a->value < b->value) return 1;
    return (a->index < b->index) ? -1 : (a->index > b->index);
}

static int config_valid(const lancius_sample_config_t* cfg) {
    if (!isfinite(cfg->temperature)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return 0; }
    if (!(cfg->top_p > 0.0) || cfg->top_p > 1.0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return 0; }
    if (!isfinite(cfg->repetition_penalty) || !(cfg->repetition_penalty >= 0.0)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL); return 0;
    }
    if (!isfinite(cfg->presence_penalty) || !isfinite(cfg->frequency_penalty)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL); return 0;
    }
    if (!isfinite(cfg->min_p) || cfg->min_p < 0.0 || cfg->min_p > 1.0) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return 0;
    }
    return 1;
}

/* Logits after HF-style history penalties (NULL history = unchanged). */
static int penalty_adjust(const double* logits, size_t vocab,
                          const lancius_sample_config_t* cfg,
                          const uint32_t* history, size_t history_len,
                          double** out_adj) {
    *out_adj = NULL;
    int active = history && history_len > 0 &&
                 ((cfg->repetition_penalty > 1.0) || cfg->presence_penalty != 0.0 ||
                  cfg->frequency_penalty != 0.0);
    if (!active) return 0;

    double* adj = (double*)malloc(vocab * sizeof(double));
    uint32_t* counts = (uint32_t*)calloc(vocab, sizeof(uint32_t));
    if (!adj || !counts) { free(adj); free(counts); lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    for (size_t i = 0; i < history_len; i++) {
        if (history[i] >= vocab) {
            free(adj); free(counts);
            lancius_set_error(LANCIUS_ERROR_NUMERICAL);
            return -1;
        }
        counts[history[i]]++;
    }
    const double rep = cfg->repetition_penalty > 1.0 ? cfg->repetition_penalty : 1.0;
    for (size_t i = 0; i < vocab; i++) {
        double v = logits[i];
        if (counts[i] > 0) {
            /* HF applies the repetition penalty once per unique token. */
            v = (v > 0.0) ? v / rep : v * rep;
            v -= cfg->presence_penalty;
            v -= cfg->frequency_penalty * (double)counts[i];
        }
        adj[i] = v;
    }
    free(counts);
    *out_adj = adj;
    return 0;
}

static int sample_impl(lancius_sampler_t* s, const double* logits, size_t vocab,
                       const lancius_sample_config_t* cfg,
                       const uint32_t* history, size_t history_len,
                       uint32_t* out_token) {
    if (!s || !logits || !out_token) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (vocab == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (cfg && !config_valid(cfg)) return -1;

    double* adjusted = NULL;
    if (cfg && penalty_adjust(logits, vocab, cfg, history, history_len, &adjusted) != 0) return -1;
    const double* src = adjusted ? adjusted : logits;

    if (!cfg || cfg->temperature <= 0.0) {
        int rc = lancius_sample_argmax(src, vocab, out_token);
        free(adjusted);
        return rc;
    }

    sample_candidate* cand = (sample_candidate*)malloc(vocab * sizeof(sample_candidate));
    if (!cand) { free(adjusted); lancius_set_error(LANCIUS_ERROR_OOM); return -1; }

    const double inv_t = 1.0 / cfg->temperature;
    for (size_t i = 0; i < vocab; i++) {
        double v = src[i];
        /* -INFINITY is a legitimate masked-out logit; NaN/+inf are corrupt. */
        if (isnan(v) || v == INFINITY) { free(adjusted); free(cand); lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        double scaled = v * inv_t;
        if (isnan(scaled) || scaled == INFINITY) { free(adjusted); free(cand); lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        cand[i].value = scaled;
        cand[i].index = (uint32_t)i;
    }
    free(adjusted);
    qsort(cand, vocab, sizeof(sample_candidate), candidate_desc_cmp);

    size_t k = vocab;
    if (cfg->top_k > 0 && cfg->top_k < k) k = cfg->top_k;

    /* Softmax over the surviving candidates. */
    double max_v = cand[0].value;
    if (max_v == -INFINITY) { free(cand); lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    double sum = 0.0;
    for (size_t i = 0; i < k; i++) {
        cand[i].value = exp(cand[i].value - max_v);
        sum += cand[i].value;
    }
    if (!(sum > 0.0) || !isfinite(sum)) { free(cand); lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }

    if (cfg->top_p < 1.0) {
        double cumulative = 0.0;
        size_t cut = k;
        for (size_t i = 0; i < k; i++) {
            cumulative += cand[i].value / sum;
            if (cumulative >= cfg->top_p) { cut = i + 1; break; }
        }
        k = cut;
        /* Renormalize over the nucleus. Without this, the mass outside the
         * nucleus is not removed: r above the kept mass falls through to the
         * last kept token, silently inflating its probability (e.g. a 0.8
         * nucleus gives the tail token 0.5 instead of 0.3). */
        double kept = 0.0;
        for (size_t i = 0; i < k; i++) kept += cand[i].value;
        if (!(kept > 0.0) || !isfinite(kept)) { free(cand); lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        sum = kept;
    }

    if (cfg->min_p > 0.0) {
        /* Candidates are sorted, so probabilities are non-increasing: stop at
         * the first token below min_p * max_prob, then renormalize the rest. */
        double thresh = cfg->min_p * (cand[0].value / sum);
        size_t cut = 1;
        while (cut < k && (cand[cut].value / sum) >= thresh) cut++;
        k = cut;
        double kept = 0.0;
        for (size_t i = 0; i < k; i++) kept += cand[i].value;
        if (!(kept > 0.0) || !isfinite(kept)) { free(cand); lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        sum = kept;
    }

    double r = lancius_sampler_uniform(s);
    double acc = 0.0;
    size_t pick = k - 1;
    for (size_t i = 0; i < k; i++) {
        acc += cand[i].value / sum;
        if (r < acc) { pick = i; break; }
    }
    *out_token = cand[pick].index;
    free(cand);
    return 0;
}

int lancius_sample_token(lancius_sampler_t* s, const double* logits, size_t vocab,
                         const lancius_sample_config_t* cfg, uint32_t* out_token) {
    return sample_impl(s, logits, vocab, cfg, NULL, 0, out_token);
}

int lancius_sample_token_with_history(lancius_sampler_t* s, const double* logits, size_t vocab,
                                      const lancius_sample_config_t* cfg,
                                      const uint32_t* history, size_t history_len,
                                      uint32_t* out_token) {
    if (history_len > 0 && !history) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    return sample_impl(s, logits, vocab, cfg, history, history_len, out_token);
}

/* ---- generation loop ---- */
int lancius_generate_constrained(lancius_sampler_t* s,
                                 lancius_logits_fn logits_fn, void* ctx,
                                 lancius_logits_filter_fn filter, void* filter_ctx,
                                 size_t vocab,
                                 const uint32_t* prompt, size_t prompt_len,
                                 size_t max_new,
                                 const lancius_sample_config_t* cfg,
                                 uint32_t eos_token, int has_eos,
                                 lancius_token_fn on_token, void* on_ctx,
                                 uint32_t* out_tokens, size_t out_cap, size_t* out_len) {
    if (!s || !logits_fn || !out_tokens || !out_len) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1;
    }
    if (vocab == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (prompt_len > 0 && !prompt) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (prompt_len > out_cap || max_new > out_cap - prompt_len) {
        lancius_set_error(LANCIUS_ERROR_LIMIT); return -1;
    }

    double* logits = (double*)malloc(vocab * sizeof(double));
    if (!logits) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }

    if (prompt_len > 0) memcpy(out_tokens, prompt, prompt_len * sizeof(uint32_t));
    size_t n = prompt_len;

    for (size_t step = 0; step < max_new; step++) {
        if (logits_fn(ctx, out_tokens, n, logits) != 0) { free(logits); return -1; }
        if (filter && filter(filter_ctx, out_tokens, n, logits, vocab) != 0) {
            free(logits);
            if (lancius_get_error() == LANCIUS_ERROR_OK) lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
            return -1;
        }
        uint32_t token = 0;
        /* History is the whole prefix, so cfg penalties apply to the prompt
         * and to every token generated so far. */
        if (lancius_sample_token_with_history(s, logits, vocab, cfg,
                                              out_tokens, n, &token) != 0) {
            free(logits); return -1;
        }
        out_tokens[n] = token;
        size_t index = n;
        n++;
        if (on_token && on_token(on_ctx, token, index) != 0) break;
        if (has_eos && token == eos_token) break;
    }

    free(logits);
    *out_len = n;
    return 0;
}

int lancius_generate_stream(lancius_sampler_t* s,
                            lancius_logits_fn logits_fn, void* ctx, size_t vocab,
                            const uint32_t* prompt, size_t prompt_len,
                            size_t max_new,
                            const lancius_sample_config_t* cfg,
                            uint32_t eos_token, int has_eos,
                            lancius_token_fn on_token, void* on_ctx,
                            uint32_t* out_tokens, size_t out_cap, size_t* out_len) {
    return lancius_generate_constrained(s, logits_fn, ctx, NULL, NULL, vocab,
                                        prompt, prompt_len, max_new, cfg,
                                        eos_token, has_eos, on_token, on_ctx,
                                        out_tokens, out_cap, out_len);
}

int lancius_generate(lancius_sampler_t* s,
                     lancius_logits_fn logits_fn, void* ctx, size_t vocab,
                     const uint32_t* prompt, size_t prompt_len,
                     size_t max_new,
                     const lancius_sample_config_t* cfg,
                     uint32_t eos_token, int has_eos,
                     uint32_t* out_tokens, size_t out_cap, size_t* out_len) {
    return lancius_generate_stream(s, logits_fn, ctx, vocab, prompt, prompt_len,
                                   max_new, cfg, eos_token, has_eos,
                                   NULL, NULL, out_tokens, out_cap, out_len);
}

int lancius_generate_best_of(lancius_sampler_t* s,
                             lancius_logits_fn logits_fn, void* ctx, size_t vocab,
                             const uint32_t* prompt, size_t prompt_len,
                             size_t max_new,
                             const lancius_sample_config_t* cfg,
                             uint32_t eos_token, int has_eos,
                             lancius_score_fn score, void* score_ctx,
                             size_t n_candidates,
                             uint32_t* out_tokens, size_t out_cap, size_t* out_len,
                             double* best_score) {
    if (!s || !logits_fn || !score || !out_tokens || !out_len || !best_score) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1;
    }
    if (n_candidates == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (prompt_len > out_cap || max_new > out_cap - prompt_len) {
        lancius_set_error(LANCIUS_ERROR_LIMIT); return -1;
    }

    uint32_t* cand = (uint32_t*)malloc(out_cap * sizeof(uint32_t));
    if (!cand) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }

    double best = 0.0;
    size_t best_len = 0;
    int have = 0;
    for (size_t i = 0; i < n_candidates; i++) {
        size_t len = 0;
        if (lancius_generate(s, logits_fn, ctx, vocab, prompt, prompt_len, max_new,
                             cfg, eos_token, has_eos, cand, out_cap, &len) != 0) {
            free(cand);
            return -1;
        }
        double sc = 0.0;
        if (score(score_ctx, cand, len, &sc) != 0) { free(cand); return -1; }
        if (!isfinite(sc)) { free(cand); lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (!have || sc > best) {
            best = sc;
            best_len = len;
            memcpy(out_tokens, cand, len * sizeof(uint32_t));
            have = 1;
        }
    }

    free(cand);
    *out_len = best_len;
    *best_score = best;
    return 0;
}

int lancius_generate_batched(lancius_sampler_t* s,
                             lancius_batched_logits_fn logits_fn, void* ctx,
                             size_t vocab, size_t batch,
                             const uint32_t* prompt, size_t prompt_len, size_t stride,
                             size_t max_new,
                             const lancius_sample_config_t* cfg,
                             uint32_t eos_token, int has_eos,
                             int* active,
                             uint32_t* out_tokens, size_t* out_lens) {
    if (!s || !logits_fn || !active || !out_tokens || !out_lens) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1;
    }
    if (vocab == 0 || batch == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (prompt_len > 0 && !prompt) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (prompt_len > stride || max_new > stride - prompt_len) {
        lancius_set_error(LANCIUS_ERROR_LIMIT); return -1;
    }
    if (batch > SIZE_MAX / vocab || batch * vocab > SIZE_MAX / sizeof(double)) {
        lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1;
    }

    double* logits = (double*)malloc(batch * vocab * sizeof(double));
    if (!logits) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }

    for (size_t b = 0; b < batch; b++) {
        if (prompt_len > 0) memcpy(out_tokens + b * stride, prompt, prompt_len * sizeof(uint32_t));
        out_lens[b] = prompt_len;
    }

    size_t n = prompt_len;
    for (size_t step = 0; step < max_new; step++) {
        int any = 0;
        for (size_t b = 0; b < batch; b++) if (active[b]) { any = 1; break; }
        if (!any) break;

        if (logits_fn(ctx, out_tokens, stride, n, batch, logits) != 0) { free(logits); return -1; }
        for (size_t b = 0; b < batch; b++) {
            if (!active[b]) continue;
            uint32_t token = 0;
            if (lancius_sample_token_with_history(s, logits + b * vocab, vocab, cfg,
                                                  out_tokens + b * stride, out_lens[b],
                                                  &token) != 0) {
                free(logits);
                return -1;
            }
            out_tokens[b * stride + out_lens[b]] = token;
            out_lens[b]++;
            if (has_eos && token == eos_token) active[b] = 0;
        }
        n++;
    }

    free(logits);
    return 0;
}

int lancius_rejection_sample(lancius_sampler_t* s,
                             lancius_logits_fn logits_fn, void* ctx, size_t vocab,
                             const uint32_t* prompt, size_t prompt_len,
                             size_t max_new, const lancius_sample_config_t* cfg,
                             uint32_t eos_token, int has_eos,
                             lancius_score_fn score, void* score_ctx,
                             size_t n_candidates, double min_score,
                             uint32_t* out_tokens, size_t stride, size_t max_accept,
                             size_t* out_lens, size_t* out_accepted) {
    if (!s || !logits_fn || !score || !out_tokens || !out_lens || !out_accepted) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1;
    }
    if (prompt_len > 0 && !prompt) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (vocab == 0 || max_accept == 0 || prompt_len > stride || max_new > stride - prompt_len) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1;
    }
    if (stride > SIZE_MAX / sizeof(uint32_t)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }

    uint32_t* cand = (uint32_t*)malloc(stride * sizeof(uint32_t));
    if (!cand) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }

    *out_accepted = 0;
    for (size_t i = 0; i < n_candidates && *out_accepted < max_accept; i++) {
        size_t len = 0;
        if (lancius_generate(s, logits_fn, ctx, vocab, prompt, prompt_len, max_new,
                             cfg, eos_token, has_eos, cand, stride, &len) != 0) {
            free(cand);
            return -1;
        }
        double sc = 0.0;
        if (score(score_ctx, cand, len, &sc) != 0) { free(cand); return -1; }
        if (!isfinite(sc)) { free(cand); lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (sc >= min_score) {
            memcpy(out_tokens + (*out_accepted) * stride, cand, len * sizeof(uint32_t));
            out_lens[*out_accepted] = len;
            (*out_accepted)++;
        }
    }
    free(cand);
    return 0;
}

int lancius_generate_majority(lancius_sampler_t* s,
                              lancius_logits_fn logits_fn, void* ctx, size_t vocab,
                              const uint32_t* prompt, size_t prompt_len,
                              size_t max_new, const lancius_sample_config_t* cfg,
                              uint32_t eos_token, int has_eos,
                              lancius_answer_fn answer_of, void* answer_ctx,
                              size_t n_samples,
                              uint32_t* out_tokens, size_t out_cap, size_t* out_len,
                              uint32_t* out_answer, size_t* out_votes) {
    if (!s || !logits_fn || !answer_of || !out_tokens || !out_len || !out_answer || !out_votes) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1;
    }
    if (n_samples == 0 || n_samples > 1024 || vocab == 0 || out_cap < prompt_len) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1;
    }
    uint32_t answers[1024];
    size_t counts[1024];
    size_t n_answers = 0;
    uint32_t* cand = (uint32_t*)malloc(out_cap * sizeof(uint32_t));
    if (!cand) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }

    size_t best = 0;
    for (size_t i = 0; i < n_samples; i++) {
        size_t len = 0;
        if (lancius_generate(s, logits_fn, ctx, vocab, prompt, prompt_len, max_new,
                             cfg, eos_token, has_eos, cand, out_cap, &len) != 0) {
            free(cand);
            return -1;
        }
        uint32_t ans = 0;
        if (answer_of(answer_ctx, cand, len, &ans) != 0) { free(cand); return -1; }
        size_t slot = n_answers;
        for (size_t a = 0; a < n_answers; a++) if (answers[a] == ans) { slot = a; break; }
        if (slot == n_answers) { answers[n_answers] = ans; counts[n_answers] = 0; n_answers++; }
        counts[slot]++;
        if (counts[slot] > counts[best]) best = slot;
        if (i == 0 || counts[slot] == counts[best]) {
            /* Keep the first completion for the winning answer: on a tie the
             * earliest answer wins, which `best` already encodes. */
            if (answers[best] == ans) {
                memcpy(out_tokens, cand, len * sizeof(uint32_t));
                *out_len = len;
            }
        }
    }
    *out_answer = answers[best];
    *out_votes = counts[best];
    free(cand);
    return 0;
}
