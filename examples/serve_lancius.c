/*
 * serve_lancius: HTTP inference server for a saved 1-token decode graph.
 *
 * Endpoints:
 *   GET  /health                 model introspection
 *   POST /generate               {"prompt":[ids], ...sampling options}
 *   POST /score                  {"tokens":[ids]} -> sequence log-probability
 *
 * Design notes:
 *   - POSIX sockets + pthreads only; no server library, no JSON library.
 *   - One decode session guarded by a mutex: generation is serialized, which
 *     is the honest contract for a single-sequence CPU model.
 *   - HTTP/1.1, Content-Length only, Connection: close after each response.
 *   - Every malformed request gets a 4xx JSON error, never a crash.
 *
 * Usage:
 *   serve_lancius <decode.lancius> [--host H] [--port N] [--max-seq N]
 *                 [--vocab FILE | --bytes]
 * Port 0 asks the kernel for a free port; the chosen port is printed.
 */
#define _POSIX_C_SOURCE 200809L
#include <lancius.h>
#include <lancius/lancius_decode.h>
#include <lancius/lancius_sampling.h>
#include <lancius/lancius_tokenizer.h>
#include <lancius/lancius_serialize_v2.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <strings.h>
#include <unistd.h>
#include <pthread.h>
#include <signal.h>
#include <errno.h>
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define REQ_MAX (1024u * 1024u)
#define TOKENS_MAX 4096

typedef struct {
    uint32_t prompt[TOKENS_MAX];
    size_t prompt_len;
    size_t max_new;
    size_t top_k;
    size_t best_of;
    double temperature;
    double top_p;
    double min_p;
    double repetition_penalty;
    double presence_penalty;
    double frequency_penalty;
    uint64_t seed;
    int has_seed;
    uint32_t eos;
    int has_eos;
} gen_req_t;

typedef struct engine_request {
    gen_req_t params;
    uint32_t out[TOKENS_MAX];
    size_t out_len;
    uint64_t used_seed;
    int rc;
    int finished;
    pthread_cond_t done;
    struct engine_request* next;
} engine_request;

typedef struct {
    engine_request* req; /* NULL when free */
    uint32_t tokens[TOKENS_MAX];
    size_t tokens_len;
    size_t fed;
    lancius_sampler_t samp;
} engine_slot;

typedef struct {
    lancius_graph* g;
    lancius_decode_session* sess;
    lancius_tokenizer* tk;
    pthread_mutex_t mu;
    pthread_cond_t work;
    pthread_cond_t slot_free;
    size_t vocab;
    size_t max_seq;
    size_t layers;
    size_t batch;
    int engine;              /* batch > 1: requests are queued to a worker */
    engine_request* q_head;
    engine_request* q_tail;
    engine_slot* slots;
    size_t active;
    pthread_t worker;
    int worker_started;
    size_t conn_count;
    pthread_cond_t conn_done;
    volatile sig_atomic_t stop;
    int listen_fd;
    uint64_t req_counter;
} server_t;

typedef struct {
    int fd;
    server_t* srv;
} conn_t;

static server_t g_srv;

static void on_signal(int sig) {
    (void)sig;
    g_srv.stop = 1;
    if (g_srv.listen_fd >= 0) close(g_srv.listen_fd);
    g_srv.listen_fd = -1;
}

/* ---------------- minimal JSON reader ---------------- */

typedef struct {
    const char* p;
    const char* end;
} jp;

static void jws(jp* j) {
    while (j->p < j->end && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r')) j->p++;
}

static int jchar(jp* j, char c) {
    jws(j);
    if (j->p >= j->end || *j->p != c) return -1;
    j->p++;
    return 0;
}

static int jstring(jp* j, char* out, size_t cap) {
    jws(j);
    if (j->p >= j->end || *j->p != '"') return -1;
    j->p++;
    size_t n = 0;
    while (j->p < j->end && *j->p != '"') {
        unsigned char c = (unsigned char)*j->p++;
        if (c < 0x20) return -1;
        if (c == '\\') {
            if (j->p >= j->end) return -1;
            char e = *j->p++;
            switch (e) {
                case '"': c = '"'; break;
                case '\\': c = '\\'; break;
                case '/': c = '/'; break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                default: return -1; /* \u is not needed by this API */
            }
        }
        if (n + 1 >= cap) return -1;
        out[n++] = (char)c;
    }
    if (j->p >= j->end || *j->p != '"') return -1;
    j->p++;
    out[n] = 0;
    return 0;
}

static int jnumber(jp* j, double* out) {
    jws(j);
    const char* start = j->p;
    if (j->p < j->end && *j->p == '-') j->p++;
    int digits = 0;
    while (j->p < j->end && isdigit((unsigned char)*j->p)) { j->p++; digits++; }
    if (j->p < j->end && *j->p == '.') {
        j->p++;
        while (j->p < j->end && isdigit((unsigned char)*j->p)) { j->p++; digits++; }
    }
    if (digits == 0) return -1;
    if (j->p < j->end && (*j->p == 'e' || *j->p == 'E')) {
        j->p++;
        if (j->p < j->end && (*j->p == '+' || *j->p == '-')) j->p++;
        int ed = 0;
        while (j->p < j->end && isdigit((unsigned char)*j->p)) { j->p++; ed++; }
        if (ed == 0) return -1;
    }
    char buf[64];
    size_t len = (size_t)(j->p - start);
    if (len >= sizeof(buf)) return -1;
    memcpy(buf, start, len);
    buf[len] = 0;
    char* ep = NULL;
    double v = strtod(buf, &ep);
    if (!ep || *ep || !isfinite(v)) return -1;
    *out = v;
    return 0;
}

static int jbool(jp* j, int* out) {
    jws(j);
    if (j->end - j->p >= 4 && memcmp(j->p, "true", 4) == 0) { j->p += 4; *out = 1; return 0; }
    if (j->end - j->p >= 5 && memcmp(j->p, "false", 5) == 0) { j->p += 5; *out = 0; return 0; }
    return -1;
}

static int jskip_value(jp* j, int depth);

static int jskip_string(jp* j) {
    jws(j);
    if (j->p >= j->end || *j->p != '"') return -1;
    j->p++;
    while (j->p < j->end && *j->p != '"') {
        if ((unsigned char)*j->p < 0x20) return -1;
        if (*j->p == '\\') j->p++;
        j->p++;
    }
    if (j->p >= j->end) return -1;
    j->p++;
    return 0;
}

static int jskip_container(jp* j, char open, char close, int depth) {
    if (jchar(j, open) != 0) return -1;
    jws(j);
    if (j->p < j->end && *j->p == close) { j->p++; return 0; }
    for (;;) {
        if (open == '{') {
            if (jskip_string(j) != 0 || jchar(j, ':') != 0) return -1;
        }
        if (jskip_value(j, depth + 1) != 0) return -1;
        jws(j);
        if (j->p < j->end && *j->p == ',') { j->p++; continue; }
        if (j->p < j->end && *j->p == close) { j->p++; return 0; }
        return -1;
    }
}

static int jskip_value(jp* j, int depth) {
    if (depth > 16) return -1;
    jws(j);
    if (j->p >= j->end) return -1;
    if (*j->p == '"') return jskip_string(j);
    if (*j->p == '{') return jskip_container(j, '{', '}', depth);
    if (*j->p == '[') return jskip_container(j, '[', ']', depth);
    {
        double d;
        jp save = *j;
        if (jnumber(j, &d) == 0) return 0;
        *j = save;
    }
    {
        int b;
        if (jbool(j, &b) == 0) return 0;
    }
    if (j->end - j->p >= 4 && memcmp(j->p, "null", 4) == 0) { j->p += 4; return 0; }
    return -1;
}

/* ---------------- JSON writer ---------------- */

typedef struct {
    char* buf;
    size_t len, cap;
    int oom;
} sb_t;

static void sb_put(sb_t* b, const char* s, size_t n) {
    if (b->oom) return;
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (cap < b->len + n + 1) cap *= 2;
        char* nb = (char*)realloc(b->buf, cap);
        if (!nb) { b->oom = 1; return; }
        b->buf = nb;
        b->cap = cap;
    }
    memcpy(b->buf + b->len, s, n);
    b->len += n;
    b->buf[b->len] = 0;
}

static void sb_str(sb_t* b, const char* s) { sb_put(b, s, strlen(s)); }

static void sb_u64(sb_t* b, uint64_t v) {
    char tmp[24];
    int n = snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)v);
    sb_put(b, tmp, (size_t)n);
}

static void sb_json_string(sb_t* b, const char* s, size_t n) {
    sb_str(b, "\"");
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') {
            char esc[2] = {'\\', (char)c};
            sb_put(b, esc, 2);
        } else if (c < 0x20) {
            char esc[8];
            int k = snprintf(esc, sizeof(esc), "\\u%04x", c);
            sb_put(b, esc, (size_t)k);
        } else {
            sb_put(b, (const char*)&c, 1);
        }
    }
    sb_str(b, "\"");
}

static void sb_token_array(sb_t* b, const uint32_t* t, size_t n) {
    sb_str(b, "[");
    for (size_t i = 0; i < n; i++) {
        if (i) sb_str(b, ",");
        sb_u64(b, t[i]);
    }
    sb_str(b, "]");
}

/* ---------------- HTTP ---------------- */

static int send_all(int fd, const char* buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = send(fd, buf + off, len - off, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

static int respond(int fd, int code, const char* reason, const char* body) {
    char head[256];
    size_t blen = strlen(body);
    int n = snprintf(head, sizeof(head),
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: application/json\r\n"
                     "Content-Length: %zu\r\n"
                     "Connection: close\r\n"
                     "\r\n",
                     code, reason, blen);
    if (n < 0 || (size_t)n >= sizeof(head)) return -1;
    if (send_all(fd, head, (size_t)n) != 0) return -1;
    return send_all(fd, body, blen);
}

static void respond_error(int fd, int code, const char* reason, const char* msg) {
    sb_t b = {0};
    sb_str(&b, "{\"error\":");
    sb_json_string(&b, msg, strlen(msg));
    sb_str(&b, "}");
    respond(fd, code, reason, b.buf ? b.buf : "{\"error\":\"internal\"}");
    free(b.buf);
}

/* Read a full request (headers + Content-Length body). Returns the length of
 * the raw request or -1. */
static ssize_t read_request(int fd, char* buf, size_t cap) {
    size_t have = 0;
    size_t header_end = 0;
    size_t content_len = 0;
    int have_len = 0;
    for (;;) {
        if (have + 1 >= cap) return -1;
        ssize_t r = recv(fd, buf + have, cap - have - 1, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break; /* peer closed: process what we have */
        have += (size_t)r;
        buf[have] = 0;
        if (!header_end) {
            char* he = strstr(buf, "\r\n\r\n");
            if (he) {
                header_end = (size_t)(he - buf) + 4;
                /* Content-Length header (case-insensitive). */
                const char* h = buf;
                while (h < buf + header_end) {
                    const char* line_end = strstr(h, "\r\n");
                    if (!line_end) break;
                    if ((size_t)(line_end - h) > 15 &&
                        strncasecmp(h, "content-length:", 15) == 0) {
                        char tmp[32];
                        const char* val = h + 15;
                        size_t n = (size_t)(line_end - val);
                        while (n > 0 && *val == ' ') { val++; n--; }
                        if (n == 0 || n >= sizeof(tmp)) return -1;
                        memcpy(tmp, val, n);
                        tmp[n] = 0;
                        char* ep = NULL;
                        unsigned long long v = strtoull(tmp, &ep, 10);
                        if (!ep || *ep) return -1;
                        content_len = (size_t)v;
                        have_len = 1;
                    }
                    h = line_end + 2;
                }
                if (!have_len) content_len = 0;
                if (content_len > cap - header_end - 1) return -1;
            }
        }
        if (header_end && have >= header_end + content_len) return (ssize_t)have;
    }
    return header_end ? (ssize_t)have : -1;
}

/* ---------------- request handling ---------------- */

static int parse_uint_token(double v, uint32_t* out, size_t vocab) {
    if (!(v >= 0.0) || v != floor(v) || v >= (double)vocab) return -1;
    *out = (uint32_t)v;
    return 0;
}

static int parse_generate_json(const char* body, size_t len, server_t* srv, gen_req_t* r) {
    memset(r, 0, sizeof(*r));
    r->max_new = 8;
    r->temperature = 1.0;
    r->top_p = 1.0;
    r->repetition_penalty = 1.0;
    r->best_of = 1;
    jp j = {body, body + len};
    if (jchar(&j, '{') != 0) return -1;
    jws(&j);
    if (j.p < j.end && *j.p == '}') return -1; /* empty object: no prompt */
    for (;;) {
        char key[64];
        if (jstring(&j, key, sizeof(key)) != 0) return -1;
        if (jchar(&j, ':') != 0) return -1;
        if (strcmp(key, "prompt") == 0) {
            if (jchar(&j, '[') != 0) return -1;
            jws(&j);
            if (j.p < j.end && *j.p == ']') { j.p++; continue; }
            for (;;) {
                double v;
                if (jnumber(&j, &v) != 0) return -1;
                if (r->prompt_len >= TOKENS_MAX) return -1;
                if (parse_uint_token(v, &r->prompt[r->prompt_len], srv->vocab) != 0) return -1;
                r->prompt_len++;
                jws(&j);
                if (j.p < j.end && *j.p == ',') { j.p++; continue; }
                if (j.p < j.end && *j.p == ']') { j.p++; break; }
                return -1;
            }
        } else if (strcmp(key, "max_new") == 0) {
            double v;
            if (jnumber(&j, &v) != 0 || v < 0 || v != floor(v) || v > 100000) return -1;
            r->max_new = (size_t)v;
        } else if (strcmp(key, "temperature") == 0) {
            if (jnumber(&j, &r->temperature) != 0 || r->temperature < 0) return -1;
        } else if (strcmp(key, "top_k") == 0) {
            double v;
            if (jnumber(&j, &v) != 0 || v < 0 || v != floor(v) || v > 1000000) return -1;
            r->top_k = (size_t)v;
        } else if (strcmp(key, "top_p") == 0) {
            if (jnumber(&j, &r->top_p) != 0 || r->top_p <= 0 || r->top_p > 1) return -1;
        } else if (strcmp(key, "min_p") == 0) {
            if (jnumber(&j, &r->min_p) != 0 || r->min_p < 0 || r->min_p > 1) return -1;
        } else if (strcmp(key, "repetition_penalty") == 0) {
            if (jnumber(&j, &r->repetition_penalty) != 0 || r->repetition_penalty < 1) return -1;
        } else if (strcmp(key, "presence_penalty") == 0) {
            if (jnumber(&j, &r->presence_penalty) != 0) return -1;
        } else if (strcmp(key, "frequency_penalty") == 0) {
            if (jnumber(&j, &r->frequency_penalty) != 0) return -1;
        } else if (strcmp(key, "seed") == 0) {
            double v;
            if (jnumber(&j, &v) != 0 || v < 0 || v != floor(v)) return -1;
            r->seed = (uint64_t)v;
            r->has_seed = 1;
        } else if (strcmp(key, "eos") == 0) {
            double v;
            if (jnumber(&j, &v) != 0 || parse_uint_token(v, &r->eos, srv->vocab) != 0) return -1;
            r->has_eos = 1;
        } else if (strcmp(key, "best_of") == 0) {
            double v;
            if (jnumber(&j, &v) != 0 || v < 1 || v != floor(v) || v > 64) return -1;
            r->best_of = (size_t)v;
        } else {
            if (jskip_value(&j, 0) != 0) return -1; /* unknown keys are ignored */
        }
        jws(&j);
        if (j.p < j.end && *j.p == ',') { j.p++; continue; }
        if (j.p < j.end && *j.p == '}') { j.p++; break; }
        return -1;
    }
    jws(&j);
    if (j.p != j.end) return -1;
    return r->prompt_len > 0 ? 0 : -1;
}

static int decode_score_cb(void* ctx, const uint32_t* tokens, size_t n_tokens, double* score_out) {
    return lancius_decode_score_sequence((lancius_decode_session*)ctx, tokens, n_tokens, score_out);
}

/* ---------------- continuous-batching engine (--batch > 1) ----------------
 *
 * Up to `batch` requests share one batched decode session. Every step feeds
 * one token per slot (prompt prefill or the last sampled token) and samples
 * for slots whose prompt is fully fed. Finished slots are reset (their paged
 * blocks return to the pool) and immediately reused by queued requests.
 * Each request has its own sampler, so its output does not depend on what
 * else was batched with it.
 */

static lancius_sample_config_t req_cfg(const gen_req_t* r) {
    lancius_sample_config_t cfg = {r->temperature, r->top_k, r->top_p,
                                   r->repetition_penalty, r->presence_penalty,
                                   r->frequency_penalty, r->min_p};
    return cfg;
}

static void req_complete(engine_request* r, int rc) {
    r->rc = rc;
    r->finished = 1;
    pthread_cond_signal(&r->done);
}

/* srv->mu held. */
static void engine_admit(server_t* s) {
    for (size_t b = 0; b < s->batch && s->q_head; b++) {
        engine_slot* sl = &s->slots[b];
        if (sl->req) continue;
        engine_request* r = s->q_head;
        s->q_head = r->next;
        if (!s->q_head) s->q_tail = NULL;
        r->next = NULL;
        if (lancius_decode_session_reset_at(s->sess, b) != 0) {
            req_complete(r, -1);
            continue;
        }
        sl->req = r;
        sl->tokens_len = r->params.prompt_len;
        memcpy(sl->tokens, r->params.prompt, r->params.prompt_len * sizeof(uint32_t));
        sl->fed = 0;
        lancius_sampler_seed(&sl->samp, r->used_seed);
        s->active++;
    }
}

/* srv->mu held. */
static void engine_finish(server_t* s, size_t b, int rc) {
    engine_slot* sl = &s->slots[b];
    engine_request* r = sl->req;
    if (!r) return;
    if (rc == 0) {
        r->out_len = sl->tokens_len;
        memcpy(r->out, sl->tokens, sl->tokens_len * sizeof(uint32_t));
    }
    req_complete(r, rc);
    (void)lancius_decode_session_reset_at(s->sess, b);
    sl->req = NULL;
    s->active--;
}

static void* engine_thread(void* arg) {
    server_t* s = (server_t*)arg;
    size_t B = s->batch, V = s->vocab;
    uint32_t* tok = (uint32_t*)malloc(B * sizeof(uint32_t));
    size_t* pos = (size_t*)malloc(B * sizeof(size_t));
    double* logits = (double*)malloc(B * V * sizeof(double));
    if (!tok || !pos || !logits) { free(tok); free(pos); free(logits); return NULL; }

    for (;;) {
        pthread_mutex_lock(&s->mu);
        engine_admit(s);
        while (!s->stop && s->active == 0 && !s->q_head)
            pthread_cond_wait(&s->work, &s->mu);
        if (s->stop) {
            while (s->q_head) {
                engine_request* r = s->q_head;
                s->q_head = r->next;
                req_complete(r, -1);
            }
            for (size_t b = 0; b < B; b++) if (s->slots[b].req) engine_finish(s, b, -1);
            pthread_mutex_unlock(&s->mu);
            break;
        }
        for (size_t b = 0; b < B; b++) {
            engine_slot* sl = &s->slots[b];
            if (sl->req) {
                tok[b] = sl->tokens[sl->fed];
                pos[b] = sl->fed;
            } else {
                (void)lancius_decode_session_reset_at(s->sess, b);
                tok[b] = 0;
                pos[b] = 0;
            }
        }
        pthread_mutex_unlock(&s->mu);

        if (lancius_decode_session_step_batched(s->sess, tok, pos, logits) != 0) {
            pthread_mutex_lock(&s->mu);
            for (size_t b = 0; b < B; b++) if (s->slots[b].req) engine_finish(s, b, -1);
            pthread_mutex_unlock(&s->mu);
            continue;
        }

        for (size_t b = 0; b < B; b++) {
            engine_slot* sl = &s->slots[b];
            if (!sl->req) continue;
            sl->fed++;
            if (sl->fed < sl->req->params.prompt_len) continue; /* still prefilling */
            uint32_t next = 0;
            lancius_sample_config_t cfg = req_cfg(&sl->req->params);
            if (lancius_sample_token_with_history(&sl->samp, logits + b * V, V, &cfg,
                                                  sl->tokens, sl->fed, &next) != 0) {
                pthread_mutex_lock(&s->mu);
                engine_finish(s, b, -1);
                pthread_mutex_unlock(&s->mu);
                continue;
            }
            sl->tokens[sl->tokens_len++] = next;
            size_t generated = sl->tokens_len - sl->req->params.prompt_len;
            int eos = sl->req->params.has_eos && next == sl->req->params.eos;
            if (eos || generated >= sl->req->params.max_new) {
                pthread_mutex_lock(&s->mu);
                engine_finish(s, b, 0);
                pthread_mutex_unlock(&s->mu);
            }
        }
    }
    free(tok);
    free(pos);
    free(logits);
    return NULL;
}

static void respond_generation(int fd, server_t* srv, const uint32_t* out, size_t out_len,
                               size_t prompt_len, uint64_t seed, int has_best, double best) {
    sb_t b = {0};
    sb_str(&b, "{\"tokens\":");
    sb_token_array(&b, out, out_len);
    sb_str(&b, ",\"generated\":");
    sb_token_array(&b, out + prompt_len, out_len - prompt_len);
    sb_str(&b, ",\"seed\":");
    sb_u64(&b, seed);
    if (has_best) {
        sb_str(&b, ",\"best_score\":");
        char tmp[40];
        int n = snprintf(tmp, sizeof(tmp), "%.17g", best);
        sb_put(&b, tmp, (size_t)n);
    }
    if (srv->tk) {
        size_t tcap = (out_len - prompt_len) * 8 + 16;
        char* text = NULL;
        size_t text_len = 0;
        for (int tries = 0; tries < 16; tries++) {
            text = (char*)malloc(tcap);
            if (!text) break;
            if (lancius_tokenizer_decode(srv->tk, out + prompt_len, out_len - prompt_len,
                                         text, tcap, &text_len) == 0) break;
            free(text);
            text = NULL;
            if (lancius_get_error() != LANCIUS_ERROR_LIMIT) break;
            lancius_clear_error();
            tcap *= 2;
        }
        if (text) {
            sb_str(&b, ",\"text\":");
            sb_json_string(&b, text, text_len);
            free(text);
        }
    }
    sb_str(&b, "}");
    respond(fd, 200, "OK", b.buf ? b.buf : "{\"error\":\"internal\"}");
    free(b.buf);
}

static void handle_generate(int fd, server_t* srv, const char* body, size_t len) {
    gen_req_t r;
    if (parse_generate_json(body, len, srv, &r) != 0) {
        respond_error(fd, 400, "Bad Request", "invalid generate request");
        return;
    }
    if (r.prompt_len >= srv->max_seq) {
        respond_error(fd, 400, "Bad Request", "prompt longer than the position bound");
        return;
    }
    size_t room = srv->max_seq - r.prompt_len;
    if (r.max_new > room) r.max_new = room;
    if (r.max_new > TOKENS_MAX - r.prompt_len) r.max_new = TOKENS_MAX - r.prompt_len;
    if (r.max_new == 0) {
        respond_error(fd, 400, "Bad Request", "no room left to generate");
        return;
    }

    if (srv->engine) {
        if (r.best_of > 1) {
            respond_error(fd, 400, "Bad Request", "best_of is not available with --batch > 1");
            return;
        }
        engine_request* req = (engine_request*)calloc(1, sizeof(*req));
        if (!req) { respond_error(fd, 500, "Internal Server Error", "out of memory"); return; }
        if (pthread_cond_init(&req->done, NULL) != 0) { free(req); respond_error(fd, 500, "Internal Server Error", "cond init failed"); return; }
        req->params = r;
        pthread_mutex_lock(&srv->mu);
        if (srv->stop) {
            pthread_mutex_unlock(&srv->mu);
            pthread_cond_destroy(&req->done);
            free(req);
            respond_error(fd, 503, "Service Unavailable", "shutting down");
            return;
        }
        req->used_seed = r.has_seed ? r.seed : ((uint64_t)time(NULL) ^ (++srv->req_counter * 0x9E3779B97F4A7C15ull));
        if (srv->q_tail) srv->q_tail->next = req; else srv->q_head = req;
        srv->q_tail = req;
        pthread_cond_signal(&srv->work);
        while (!req->finished) pthread_cond_wait(&req->done, &srv->mu);
        pthread_mutex_unlock(&srv->mu);
        if (req->rc != 0) respond_error(fd, 500, "Internal Server Error", "generation failed");
        else respond_generation(fd, srv, req->out, req->out_len, r.prompt_len, req->used_seed, 0, 0.0);
        pthread_cond_destroy(&req->done);
        free(req);
        return;
    }

    size_t cap = r.prompt_len + r.max_new;
    uint32_t* out = (uint32_t*)malloc((cap ? cap : 1) * sizeof(uint32_t));
    if (!out) { respond_error(fd, 500, "Internal Server Error", "out of memory"); return; }

    lancius_sampler_t samp;
    uint64_t seed = r.has_seed ? r.seed : ((uint64_t)time(NULL) ^ (++srv->req_counter * 0x9E3779B97F4A7C15ull));
    lancius_sampler_seed(&samp, seed);
    lancius_sample_config_t cfg = {r.temperature, r.top_k, r.top_p,
                                   r.repetition_penalty, r.presence_penalty,
                                   r.frequency_penalty, r.min_p};
    size_t out_len = 0;
    double best = 0.0;
    int rc;
    pthread_mutex_lock(&srv->mu);
    /* Each request must start from an empty cache: the adapter's rewind
     * heuristic could otherwise continue a previous request's sequence. */
    if (lancius_decode_session_reset(srv->sess) != 0) {
        pthread_mutex_unlock(&srv->mu);
        free(out);
        respond_error(fd, 500, "Internal Server Error", "session reset failed");
        return;
    }
    if (r.best_of > 1) {
        rc = lancius_generate_best_of(&samp, lancius_decode_logits_fn, srv->sess, srv->vocab,
                                      r.prompt, r.prompt_len, r.max_new, &cfg,
                                      r.eos, r.has_eos, decode_score_cb, srv->sess,
                                      r.best_of, out, cap, &out_len, &best);
    } else {
        rc = lancius_generate(&samp, lancius_decode_logits_fn, srv->sess, srv->vocab,
                              r.prompt, r.prompt_len, r.max_new, &cfg,
                              r.eos, r.has_eos, out, cap, &out_len);
    }
    pthread_mutex_unlock(&srv->mu);
    if (rc != 0) {
        free(out);
        respond_error(fd, 500, "Internal Server Error", "generation failed");
        return;
    }

    respond_generation(fd, srv, out, out_len, r.prompt_len, seed, r.best_of > 1, best);
    free(out);
}

static void handle_score(int fd, server_t* srv, const char* body, size_t len) {
    if (srv->engine) {
        respond_error(fd, 501, "Not Implemented", "/score is not available with --batch > 1");
        return;
    }
    uint32_t tokens[TOKENS_MAX];
    size_t n = 0;
    jp j = {body, body + len};
    int seen = 0;
    if (jchar(&j, '{') != 0) { respond_error(fd, 400, "Bad Request", "invalid score request"); return; }
    jws(&j);
    if (j.p < j.end && *j.p == '}') { respond_error(fd, 400, "Bad Request", "missing tokens"); return; }
    for (;;) {
        char key[64];
        if (jstring(&j, key, sizeof(key)) != 0 || jchar(&j, ':') != 0) {
            respond_error(fd, 400, "Bad Request", "invalid score request");
            return;
        }
        if (strcmp(key, "tokens") == 0) {
            if (jchar(&j, '[') != 0) { respond_error(fd, 400, "Bad Request", "tokens must be an array"); return; }
            jws(&j);
            if (j.p < j.end && *j.p == ']') { j.p++; }
            else for (;;) {
                double v;
                if (jnumber(&j, &v) != 0 || n >= TOKENS_MAX ||
                    parse_uint_token(v, &tokens[n], srv->vocab) != 0) {
                    respond_error(fd, 400, "Bad Request", "invalid token id");
                    return;
                }
                n++;
                jws(&j);
                if (j.p < j.end && *j.p == ',') { j.p++; continue; }
                if (j.p < j.end && *j.p == ']') { j.p++; break; }
                respond_error(fd, 400, "Bad Request", "invalid tokens array");
                return;
            }
            seen = 1;
        } else if (jskip_value(&j, 0) != 0) {
            respond_error(fd, 400, "Bad Request", "invalid score request");
            return;
        }
        jws(&j);
        if (j.p < j.end && *j.p == ',') { j.p++; continue; }
        if (j.p < j.end && *j.p == '}') { j.p++; break; }
        respond_error(fd, 400, "Bad Request", "invalid score request");
        return;
    }
    if (!seen || n == 0 || n > srv->max_seq) {
        respond_error(fd, 400, "Bad Request", "tokens must be 1..position-bound long");
        return;
    }
    double lp = 0.0;
    pthread_mutex_lock(&srv->mu);
    int rc = lancius_decode_session_reset(srv->sess) == 0
           ? lancius_decode_score_sequence(srv->sess, tokens, n, &lp) : -1;
    pthread_mutex_unlock(&srv->mu);
    if (rc != 0) { respond_error(fd, 500, "Internal Server Error", "scoring failed"); return; }
    char buf[96];
    snprintf(buf, sizeof(buf), "{\"logprob\":%.17g,\"tokens\":%zu}", lp, n);
    respond(fd, 200, "OK", buf);
}

static void handle_health(int fd, server_t* srv) {
    sb_t b = {0};
    sb_str(&b, "{\"ok\":true,\"vocab\":");
    sb_u64(&b, srv->vocab);
    sb_str(&b, ",\"max_seq\":");
    sb_u64(&b, srv->max_seq);
    sb_str(&b, ",\"layers\":");
    sb_u64(&b, srv->layers);
    sb_str(&b, ",\"batch\":");
    sb_u64(&b, srv->batch);
    sb_str(&b, ",\"tokenizer\":");
    sb_str(&b, srv->tk ? (lancius_tokenizer_is_byte_level(srv->tk) ? "\"bytes\"" : "\"vocab\"") : "null");
    sb_str(&b, "}");
    respond(fd, 200, "OK", b.buf ? b.buf : "{}");
    free(b.buf);
}

static void handle_conn(int fd, server_t* srv) {
    char* buf = (char*)malloc(REQ_MAX);
    if (!buf) { respond_error(fd, 500, "Internal Server Error", "out of memory"); return; }
    ssize_t len = read_request(fd, buf, REQ_MAX);
    if (len < 0) {
        respond_error(fd, 400, "Bad Request", "malformed or oversized request");
        free(buf);
        return;
    }
    /* Request line: METHOD SP PATH SP VERSION */
    char method[16], path[256];
    const char* p = buf;
    const char* sp1 = strchr(p, ' ');
    const char* sp2 = sp1 ? strchr(sp1 + 1, ' ') : NULL;
    if (!sp1 || !sp2 || (size_t)(sp1 - p) >= sizeof(method) || (size_t)(sp2 - sp1 - 1) >= sizeof(path)) {
        respond_error(fd, 400, "Bad Request", "malformed request line");
        free(buf);
        return;
    }
    memcpy(method, p, (size_t)(sp1 - p));
    method[sp1 - p] = 0;
    memcpy(path, sp1 + 1, (size_t)(sp2 - sp1 - 1));
    path[sp2 - sp1 - 1] = 0;

    const char* body = strstr(buf, "\r\n\r\n");
    body = body ? body + 4 : buf + len;
    size_t body_len = (size_t)(buf + len - body);

    if (strcmp(path, "/health") == 0) {
        if (strcmp(method, "GET") != 0) respond_error(fd, 405, "Method Not Allowed", "use GET");
        else handle_health(fd, srv);
    } else if (strcmp(path, "/generate") == 0) {
        if (strcmp(method, "POST") != 0) respond_error(fd, 405, "Method Not Allowed", "use POST");
        else handle_generate(fd, srv, body, body_len);
    } else if (strcmp(path, "/score") == 0) {
        if (strcmp(method, "POST") != 0) respond_error(fd, 405, "Method Not Allowed", "use POST");
        else handle_score(fd, srv, body, body_len);
    } else {
        respond_error(fd, 404, "Not Found", "unknown path");
    }
    free(buf);
}

static void* conn_thread(void* arg) {
    conn_t* c = (conn_t*)arg;
    server_t* srv = c->srv;
    int fd = c->fd;
    free(c);
    struct timeval tv = {30, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    handle_conn(fd, srv);
    close(fd);
    /* The server outlives every connection: main waits for this count. */
    pthread_mutex_lock(&srv->mu);
    if (srv->conn_count > 0) srv->conn_count--;
    if (srv->conn_count == 0) pthread_cond_signal(&srv->conn_done);
    pthread_mutex_unlock(&srv->mu);
    return NULL;
}

/* ---------------- main ---------------- */

int main(int argc, char** argv) {
    const char* model = NULL;
    const char* host = "127.0.0.1";
    const char* vocab_path = NULL;
    int bytes_mode = 0;
    int port = 8080;
    size_t batch = 1;
    size_t paged_block = 0;
    size_t max_seq = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = (int)strtol(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--max-seq") && i + 1 < argc) max_seq = (size_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = (size_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--paged") && i + 1 < argc) paged_block = (size_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--vocab") && i + 1 < argc) vocab_path = argv[++i];
        else if (!strcmp(argv[i], "--bytes")) bytes_mode = 1;
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            printf("usage: serve_lancius <decode.lancius> [--host H] [--port N] [--batch B] [--paged BLOCK] [--max-seq N] [--vocab FILE | --bytes]\n");
            return 0;
        }
        else if (!model) model = argv[i];
        else { fprintf(stderr, "unexpected argument: %s\n", argv[i]); return 2; }
    }
    if (!model) { fprintf(stderr, "usage: serve_lancius <decode.lancius> [options]\n"); return 2; }
    if (port < 0 || port > 65535) { fprintf(stderr, "bad port\n"); return 2; }
    if (batch == 0) { fprintf(stderr, "bad batch\n"); return 2; }

    server_t* srv = &g_srv;
    memset(srv, 0, sizeof(*srv));
    srv->listen_fd = -1;
    if (pthread_mutex_init(&srv->mu, NULL) != 0) { fprintf(stderr, "mutex init failed\n"); return 1; }
    if (pthread_cond_init(&srv->work, NULL) != 0 || pthread_cond_init(&srv->conn_done, NULL) != 0) {
        fprintf(stderr, "cond init failed\n"); return 1;
    }

    srv->g = lancius_graph_load_v2(model);
    if (!srv->g) { fprintf(stderr, "load %s: %s\n", model, lancius_error_string(lancius_get_error())); return 1; }
    srv->sess = (batch > 1 || paged_block)
        ? lancius_decode_session_create_batched_paged(srv->g, max_seq, batch, paged_block)
        : lancius_decode_session_create(srv->g, max_seq);
    if (!srv->sess) { fprintf(stderr, "not a decode graph (batch %zu): %s\n", batch, lancius_error_string(lancius_get_error())); return 1; }
    srv->batch = batch;
    srv->engine = batch > 1;
    if (vocab_path && bytes_mode) { fprintf(stderr, "--vocab and --bytes are mutually exclusive\n"); return 2; }
    if (vocab_path) srv->tk = lancius_tokenizer_load(vocab_path);
    else if (bytes_mode) srv->tk = lancius_tokenizer_byte_level();
    if ((vocab_path || bytes_mode) && !srv->tk) { fprintf(stderr, "tokenizer: %s\n", lancius_error_string(lancius_get_error())); return 1; }
    srv->vocab = lancius_decode_session_vocab(srv->sess);
    srv->max_seq = lancius_decode_session_max_seq(srv->sess);
    srv->layers = lancius_decode_session_layer_count(srv->sess);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) { fprintf(stderr, "bad host %s\n", host); return 2; }
    if (bind(lfd, (struct sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); return 1; }
    if (listen(lfd, 64) != 0) { perror("listen"); return 1; }
    socklen_t alen = sizeof(addr);
    if (getsockname(lfd, (struct sockaddr*)&addr, &alen) != 0) { perror("getsockname"); return 1; }
    srv->listen_fd = lfd;

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);

    if (srv->engine) {
        srv->slots = (engine_slot*)calloc(batch, sizeof(engine_slot));
        if (!srv->slots) { fprintf(stderr, "slots alloc failed\n"); return 1; }
        if (pthread_create(&srv->worker, NULL, engine_thread, srv) != 0) {
            fprintf(stderr, "worker start failed\n");
            return 1;
        }
        srv->worker_started = 1;
    }

    printf("serving %s on http://%s:%d (vocab=%zu max_seq=%zu layers=%zu batch=%zu paged=%zu tokenizer=%s)\n",
           model, host, (int)ntohs(addr.sin_port), srv->vocab, srv->max_seq, srv->layers,
           srv->batch, paged_block,
           srv->tk ? (lancius_tokenizer_is_byte_level(srv->tk) ? "bytes" : "vocab") : "none");
    fflush(stdout);

    while (!srv->stop) {
        struct sockaddr_in peer;
        socklen_t plen = sizeof(peer);
        int cfd = accept(lfd, (struct sockaddr*)&peer, &plen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            if (srv->stop) break;
            continue;
        }
        conn_t* c = (conn_t*)malloc(sizeof(*c));
        if (!c) { close(cfd); continue; }
        c->fd = cfd;
        c->srv = srv;
        pthread_mutex_lock(&srv->mu);
        srv->conn_count++;
        pthread_mutex_unlock(&srv->mu);
        pthread_t th;
        if (pthread_create(&th, NULL, conn_thread, c) != 0) {
            pthread_mutex_lock(&srv->mu);
            srv->conn_count--;
            pthread_mutex_unlock(&srv->mu);
            close(cfd);
            free(c);
            continue;
        }
        pthread_detach(th);
    }

    if (lfd >= 0) close(lfd);
    pthread_mutex_lock(&srv->mu);
    srv->stop = 1;
    pthread_cond_broadcast(&srv->work);
    while (srv->conn_count > 0) pthread_cond_wait(&srv->conn_done, &srv->mu);
    pthread_mutex_unlock(&srv->mu);
    if (srv->worker_started) pthread_join(srv->worker, NULL);
    free(srv->slots);
    lancius_decode_session_destroy(srv->sess);
    lancius_graph_destroy(srv->g);
    if (srv->tk) lancius_tokenizer_destroy(srv->tk);
    pthread_mutex_destroy(&srv->mu);
    return 0;
}
