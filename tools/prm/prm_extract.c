#define _POSIX_C_SOURCE 200809L
/*
 * prm_extract.c -- PRM800K -> Lancius verifier corpus (C replacement for
 * prm_extract.py).  The JSON parser and featurizer are taken verbatim
 * from c_featurize.c (the shipped distill_prm800k.c semantics); this
 * tool adds the extraction loop (every completion, rating-validated),
 * binary corpus writing (X/T/G), and meta JSON identical in format to
 * the Python tool's outputs.  Equivalence vs prm_extract.py is pinned
 * by tools/audit/test_prm_extract_equiv.py (byte-identical bins).
 *
 * Usage: prm_extract_c [--train F] [--test F] [--out DIR] [--chosen-only]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <sys/stat.h>
#include <sys/types.h>

#define FEAT_DIM 16
#define MAX_JSON_DEPTH 256

/* ---- minimal JSON: enough for PRM800K rows, hostile-input bounded ---- */
typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype_t;
typedef struct jval {
    jtype_t type; double num; int num_is_int; int boolean;
    char* str; size_t slen;
    struct jval** items; size_t nitems;
    char** keys; struct jval** vals; size_t nfields;
} jval_t;

typedef struct { const char* p, *end; int err, depth; } pstate_t;

static void skip_ws(pstate_t* s) {
    while (s->p < s->end) {
        char c = *s->p;
        if (c==' '||c=='\t'||c=='\n'||c=='\r') s->p++; else break;
    }
}
static jval_t* parse_value(pstate_t* s);

static size_t utf8_emit_len(unsigned cp, char* tmp, size_t cap) {
    if (cp < 0x80)          { if (cap < 1) return 0; tmp[0]=(char)cp; return 1; }
    if (cp < 0x800)         { if (cap < 2) return 0; tmp[0]=(char)(0xC0|(cp>>6)); tmp[1]=(char)(0x80|(cp&0x3F)); return 2; }
    if (cp < 0x10000)       { if (cap < 3) return 0; tmp[0]=(char)(0xE0|(cp>>12)); tmp[1]=(char)(0x80|((cp>>6)&0x3F)); tmp[2]=(char)(0x80|(cp&0x3F)); return 3; }
    if (cp <= 0x10FFFF)     { if (cap < 4) return 0; tmp[0]=(char)(0xF0|(cp>>18)); tmp[1]=(char)(0x80|((cp>>12)&0x3F)); tmp[2]=(char)(0x80|((cp>>6)&0x3F)); tmp[3]=(char)(0x80|(cp&0x3F)); return 4; }
    return 0;
}

/* Mirrors parse_string() in examples/distill_prm800k.c, including the detail
 * that matters: buf[len] = 0 is the terminator and v->slen = len EXCLUDES it.
 * Folding the NUL into slen shifts every downstream length by one. */
static char* parse_string_raw(pstate_t* s, size_t* outlen) {
    s->p++; /* opening quote */
    size_t cap = 64, len = 0;
    char* buf = (char*)malloc(cap);
    if (!buf) { s->err = 1; return NULL; }
    for (;;) {
        if (s->p >= s->end) { free(buf); s->err = 1; return NULL; }
        char c = *s->p++;
        if (c == '"') break;
        if (c == '\\') {
            if (s->p >= s->end) { free(buf); s->err = 1; return NULL; }
            char e = *s->p++;
            if (e=='"'||e=='\\'||e=='/') c = e;
            else if (e=='b') c = '\b';
            else if (e=='f') c = '\f';
            else if (e=='n') c = '\n';
            else if (e=='r') c = '\r';
            else if (e=='t') c = '\t';
            else if (e=='u') {
                unsigned cp = 0; int ok = 0;
                for (int i = 0; i < 4; i++) {
                    if (s->p >= s->end) { free(buf); s->err = 1; return NULL; }
                    char h = *s->p++;
                    cp <<= 4;
                    if (h>='0'&&h<='9') cp |= (unsigned)(h-'0');
                    else if (h>='a'&&h<='f') cp |= (unsigned)(h-'a'+10);
                    else if (h>='A'&&h<='F') cp |= (unsigned)(h-'A'+10);
                    else { free(buf); s->err = 1; return NULL; }
                    ok = 1;
                }
                (void)ok;
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    if (s->end - s->p >= 6 && s->p[0]=='\\' && s->p[1]=='u') {
                        const char* q = s->p + 2;
                        unsigned lo = 0; int ok2 = 0;
                        for (int i = 0; i < 4; i++) {
                            if (q >= s->end) { ok2 = 0; break; }
                            char h = *q++; lo <<= 4;
                            if (h>='0'&&h<='9') lo |= (unsigned)(h-'0');
                            else if (h>='a'&&h<='f') lo |= (unsigned)(h-'a'+10);
                            else if (h>='A'&&h<='F') lo |= (unsigned)(h-'A'+10);
                            else { ok2 = 0; break; }
                            ok2 = 1;
                        }
                        if (ok2 && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                            s->p = q;
                        } else { free(buf); s->err = 1; return NULL; }
                    } else { free(buf); s->err = 1; return NULL; }
                }
                char tmp[4]; size_t nb = utf8_emit_len(cp, tmp, sizeof tmp);
                if (nb == 0) { free(buf); s->err = 1; return NULL; }
                while (len + nb + 1 > cap) {
                    size_t ncap = cap * 2;
                    char* nbuf = (char*)realloc(buf, ncap);
                    if (!nbuf) { free(buf); s->err = 1; return NULL; }
                    buf = nbuf; cap = ncap;
                }
                memcpy(buf + len, tmp, nb);
                len += nb;
                continue;
            } else { free(buf); s->err = 1; return NULL; }
        }
        if (len + 2 > cap) {
            size_t ncap = cap * 2;
            char* nbuf = (char*)realloc(buf, ncap);
            if (!nbuf) { free(buf); s->err = 1; return NULL; }
            buf = nbuf; cap = ncap;
        }
        buf[len++] = c;
    }
    buf[len] = '\0';
    if (outlen) *outlen = len;      /* EXCLUDES the terminator */
    return buf;
}
static jval_t* jnew(jtype_t t){ jval_t* v=(jval_t*)calloc(1,sizeof(jval_t)); if(v) v->type=t; return v; }
static void jfree(jval_t* v){
    if(!v) return;
    free(v->str);
    for(size_t i=0;i<v->nitems;i++) jfree(v->items[i]);
    free(v->items);
    for(size_t i=0;i<v->nfields;i++){ free(v->keys[i]); jfree(v->vals[i]); }
    free(v->keys); free(v->vals);
    free(v);
}
static void obj_add(jval_t* o, char* k, jval_t* v){
    o->keys=(char**)realloc(o->keys,(o->nfields+1)*sizeof(char*));
    o->vals=(jval_t**)realloc(o->vals,(o->nfields+1)*sizeof(jval_t*));
    o->keys[o->nfields]=k; o->vals[o->nfields]=v; o->nfields++;
}
static jval_t* parse_value(pstate_t* s){
    if (++s->depth > MAX_JSON_DEPTH) { s->err=1; s->depth--; return NULL; }
    skip_ws(s);
    if (s->p >= s->end) { s->err=1; s->depth--; return NULL; }
    jval_t* v = NULL;
    char c = *s->p;
    if (c=='"'){ size_t l; char* str=parse_string_raw(s,&l); v=jnew(J_STR); if(v){v->str=str;v->slen=l;} }
    else if (c=='{'){
        v=jnew(J_OBJ); s->p++;
        skip_ws(s);
        if (s->p<s->end && *s->p=='}') s->p++;
        else for(;;){
            skip_ws(s);
            if (s->p>=s->end || *s->p!='"'){ s->err=1; break; }
            size_t kl; char* key=parse_string_raw(s,&kl);
            skip_ws(s);
            if (s->p>=s->end || *s->p!=':'){ s->err=1; free(key); break; }
            s->p++;
            jval_t* val=parse_value(s);
            if (s->err){ free(key); jfree(val); break; }
            obj_add(v,key,val);
            skip_ws(s);
            if (s->p<s->end && *s->p==','){ s->p++; continue; }
            if (s->p<s->end && *s->p=='}'){ s->p++; break; }
            s->err=1; break;
        }
    }
    else if (c=='['){
        v=jnew(J_ARR); s->p++;
        skip_ws(s);
        if (s->p<s->end && *s->p==']') s->p++;
        else for(;;){
            jval_t* it=parse_value(s);
            if (s->err){ jfree(it); break; }
            v->items=(jval_t**)realloc(v->items,(v->nitems+1)*sizeof(jval_t*));
            v->items[v->nitems++]=it;
            skip_ws(s);
            if (s->p<s->end && *s->p==','){ s->p++; continue; }
            if (s->p<s->end && *s->p==']'){ s->p++; break; }
            s->err=1; break;
        }
    }
    else if (c=='t' && (size_t)(s->end-s->p)>=4 && !memcmp(s->p,"true",4)){ v=jnew(J_BOOL); v->boolean=1; s->p+=4; }
    else if (c=='f' && (size_t)(s->end-s->p)>=5 && !memcmp(s->p,"false",5)){ v=jnew(J_BOOL); v->boolean=0; s->p+=5; }
    else if (c=='n' && (size_t)(s->end-s->p)>=4 && !memcmp(s->p,"null",4)){ v=jnew(J_NULL); s->p+=4; }
    else {
        const char* start=s->p; int isint=1, seen=0;
        if (s->p<s->end && (*s->p=='-'||*s->p=='+')) s->p++;
        while (s->p<s->end && ((*s->p>='0'&&*s->p<='9')||*s->p=='.'||*s->p=='e'||*s->p=='E'||*s->p=='-'||*s->p=='+')){
            if (*s->p=='.'||*s->p=='e'||*s->p=='E') isint=0;
            if (*s->p>='0'&&*s->p<='9') seen=1;
            s->p++;
        }
        if (!seen) { s->err=1; s->depth--; return NULL; }
        char tmp[64]; size_t n=(size_t)(s->p-start); if(n>=sizeof tmp)n=sizeof tmp-1;
        memcpy(tmp,start,n); tmp[n]=0;
        v=jnew(J_NUM); v->num=strtod(tmp,NULL); v->num_is_int=isint;
    }
    s->depth--;
    if (s->err){ jfree(v); return NULL; }
    return v;
}
static jval_t* obj_get(jval_t* o, const char* k){
    if(!o||o->type!=J_OBJ) return NULL;
    for(size_t i=0;i<o->nfields;i++) if(!strcmp(o->keys[i],k)) return o->vals[i];
    return NULL;
}

/* ---- the SHIPPED featurizer, copied verbatim from distill_prm800k.c ---- */
static int is_opc(unsigned long cp) {
    return cp == '+' || cp == '-' || cp == '*' || cp == '/' || cp == '^' || cp == '=';
}
static int is_wsc(unsigned long cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v';
}
static int utf8_next(const char** pp, const char* end, unsigned long* out) {
    const char* p = *pp;
    if (p >= end) return 0;
    unsigned char c0 = (unsigned char)*p++;
    if (c0 < 0x80) { *out = c0; *pp = p; return 1; }
    int need; unsigned long cp;
    if (c0 < 0xC0) return 0;
    else if (c0 < 0xE0) { need = 1; cp = c0 & 0x1F; }
    else if (c0 < 0xF0) { need = 2; cp = c0 & 0x0F; }
    else if (c0 < 0xF8) { need = 3; cp = c0 & 0x07; }
    else return 0;
    if ((size_t)(end - p) < (size_t)need) return 0;
    for (int i = 0; i < need; i++) {
        unsigned char ci = (unsigned char)p[i];
        if ((ci & 0xC0) != 0x80) return 0;
        cp = (cp << 6) | (ci & 0x3F);
    }
    *pp = p + need; *out = cp; return 1;
}
static void featurize(const char* s, size_t nbytes, long step_idx, long n_steps, double* f) {
    const char* p = s;
    const char* end = s + nbytes;
    unsigned long cp;
    long ncp = 0, nwords = 0, ndigits = 0, nops = 0, nlatex = 0, nnums = 0;
    long max_depth = 0, depth = 0, nupper = 0, nspace = 0;
    long wlen = 0, wsum = 0;
    int in_word = 0, in_num = 0, has_q = 0;
    while (p < end) {
        if (!utf8_next(&p, end, &cp)) break;
        ncp++;
        if (is_wsc(cp)) {
            if (in_word) { nwords++; wsum += wlen; wlen = 0; in_word = 0; }
            nspace++;
            in_num = 0;
            continue;
        }
        if (!in_word) { in_word = 1; wlen = 0; }
        wlen++;
        if (cp >= '0' && cp <= '9') ndigits++;
        if (is_opc(cp)) nops++;
        if (cp == '(') { depth++; if (depth > max_depth) max_depth = depth; }
        else if (cp == ')') { if (depth > 0) depth--; }
        if (cp == '\\') nlatex++;
        if (cp == '?') has_q = 1;
        if (cp >= 'A' && cp <= 'Z') nupper++;
        if ((cp >= '0' && cp <= '9') || cp == '.') {
            if (!in_num) { nnums++; in_num = 1; }
        } else in_num = 0;
    }
    if (in_word) { nwords++; wsum += wlen; }
    {
        const char* t = end;
        while (t > s && (t[-1]==' '||t[-1]=='\t'||t[-1]=='\n'||t[-1]=='\r'||t[-1]=='\f'||t[-1]=='\v')) t--;
        {
            double avg = nwords ? (double)wsum / (double)nwords : 0.0;
            double frac = (double)(step_idx + 1) / (double)(n_steps > 0 ? n_steps : 1);
            char last = (t > s) ? t[-1] : '\0';
            f[0] = log1p((double)ncp);
            f[1] = log1p((double)nwords);
            f[2] = log1p((double)ndigits);
            f[3] = log1p((double)nops);
            f[4] = (double)max_depth;
            f[5] = (double)step_idx;
            f[6] = (double)n_steps;
            f[7] = frac;
            f[8] = log1p((double)nlatex);
            f[9] = log1p((double)nnums);
            f[10] = avg;
            f[11] = (last == '.' || last == '?' || last == '!') ? 1.0 : 0.0;
            f[12] = has_q ? 1.0 : 0.0;
            f[13] = log1p((double)nupper);
            f[14] = log1p((double)nspace);
            f[15] = (n_steps > 0 && step_idx == n_steps - 1) ? 1.0 : 0.0;
        }
    }
}

/* ---------------- extraction driver (mirrors prm_extract.py) ----------- */
static void mkdir_p(const char* path) {
    if (!path || !*path) return;
    char tmp[4096];
    size_t len = strlen(path);
    if (len >= sizeof tmp) len = sizeof tmp - 1;
    memcpy(tmp, path, len); tmp[len] = '\0';
    /* strip trailing slashes (but keep "/" itself) */
    while (len > 1 && tmp[len-1] == '/') tmp[--len] = '\0';
    for (size_t i = 1; i <= len; i++) {
        if (tmp[i] == '/' || tmp[i] == '\0') {
            char save = tmp[i]; tmp[i] = '\0';
            mkdir(tmp, 0777);
            tmp[i] = save;
        }
    }
}

static void json_escape_write(FILE* f, const char* s) {
    fputc('"', f);
    for (const unsigned char* p = (const unsigned char*)s; *p; p++) {
        unsigned char c = *p;
        switch (c) {
            case '"':  fputs("\\\"", f); break;
            case '\\': fputs("\\\\", f); break;
            case '\n': fputs("\\n", f); break;
            case '\r': fputs("\\r", f); break;
            case '\t': fputs("\\t", f); break;
            case '\b': fputs("\\b", f); break;
            case '\f': fputs("\\f", f); break;
            default:
                if (c < 0x20) fprintf(f, "\\u%04x", c);
                else fputc(c, f);
        }
    }
    fputc('"', f);
}

/* One split's meta object at the given indent (Python json.dump(indent=2)
 * layout).  Lines after the first carry `pad` leading spaces. */
static void write_meta_obj(FILE* f, const char* pad, long long rows,
                           long long n_groups, long long h_m1,
                           long long h_0, long long h_1,
                           const char* source, const char* mode) {
    fprintf(f, "{\n");
    fprintf(f, "%s  \"rows\": %lld,\n", pad, rows);
    fprintf(f, "%s  \"feat_dim\": %d,\n", pad, FEAT_DIM);
    fprintf(f, "%s  \"n_groups\": %lld,\n", pad, n_groups);
    fprintf(f, "%s  \"rating_histogram\": {\n", pad);
    fprintf(f, "%s    \"-1\": %lld,\n", pad, h_m1);
    fprintf(f, "%s    \"0\": %lld,\n", pad, h_0);
    fprintf(f, "%s    \"1\": %lld\n", pad, h_1);
    fprintf(f, "%s  },\n", pad);
    fprintf(f, "%s  \"source\": ", pad);
    json_escape_write(f, source);
    fprintf(f, ",\n%s  \"mode\": ", pad);
    json_escape_write(f, mode);
    fprintf(f, "\n%s}", pad);
}

static int valid_rating(const jval_t* v) {
    if (!v || v->type != J_NUM) return 2; /* sentinel: invalid */
    if (v->num == -1.0) return -1;
    if (v->num == 0.0) return 0;
    if (v->num == 1.0) return 1;
    return 2;
}

typedef struct {
    long long rows;          /* emitted rows (meta "rows") */
    long long hist[3];       /* -1, 0, +1 */
    long long skipped;
} split_stats_t;

/* Returns 0 on success, 2 if the input file cannot be opened. */
static int process_split(const char* path, const char* outdir,
                         const char* split, int emit_all,
                         split_stats_t* st) {
    memset(st, 0, sizeof *st);
    FILE* in = fopen(path, "rb");
    if (!in) return 2;

    char xpath[4096], tpath[4096], gpath[4096];
    snprintf(xpath, sizeof xpath, "%s/%s.X.bin", outdir, split);
    snprintf(tpath, sizeof tpath, "%s/%s.T.bin", outdir, split);
    snprintf(gpath, sizeof gpath, "%s/%s.G.bin", outdir, split);
    FILE* fx = fopen(xpath, "wb");
    FILE* ft = fopen(tpath, "wb");
    FILE* fg = fopen(gpath, "wb");
    if (!fx || !ft || !fg) {
        fprintf(stderr, "cannot write corpus bins under %s\n", outdir);
        if (fx) fclose(fx);
        if (ft) fclose(ft);
        if (fg) fclose(fg);
        fclose(in);
        return 2;
    }

    char* line = NULL; size_t cap = 0; ssize_t n;
    double f[FEAT_DIM];
    long long gi = 0; /* enumeration over emitted rows == group id */
    while ((n = getline(&line, &cap, in)) > 0) {
        /* Python: line.strip() then skip if empty */
        ssize_t lo = 0, hi = n;
        while (lo < hi && (line[lo]==' '||line[lo]=='\t'||line[lo]=='\n'||
                            line[lo]=='\r'||line[lo]=='\f'||line[lo]=='\v')) lo++;
        while (hi > lo && (line[hi-1]==' '||line[hi-1]=='\t'||line[hi-1]=='\n'||
                            line[hi-1]=='\r'||line[hi-1]=='\f'||line[hi-1]=='\v')) hi--;
        if (hi == lo) continue;
        pstate_t ps; ps.p = line + lo; ps.end = line + hi; ps.err = 0; ps.depth = 0;
        jval_t* root = parse_value(&ps);
        if (ps.err || !root) { st->skipped++; jfree(root); continue; }
        jval_t* label = obj_get(root, "label");
        jval_t* steps = label ? obj_get(label, "steps") : NULL;
        if (!steps || steps->type != J_ARR) { st->skipped++; jfree(root); continue; }
        for (size_t i = 0; i < steps->nitems; i++) {
            jval_t* step = steps->items[i];
            jval_t* comps = obj_get(step, "completions");
            if (!comps || comps->type != J_ARR) { st->skipped++; continue; }
            long picked = 0;
            if (emit_all) {
                for (size_t j = 0; j < comps->nitems; j++) {
                    jval_t* c = comps->items[j];
                    if (!c || c->type != J_OBJ) continue;
                    int rating = valid_rating(obj_get(c, "rating"));
                    jval_t* text = obj_get(c, "text");
                    if (rating == 2 || !text || text->type != J_STR) continue;
                    double t = (double)rating;
                    int64_t g = (int64_t)gi;
                    featurize(text->str, text->slen, (long)i,
                              (long)steps->nitems, f);
                    fwrite(f, sizeof(double), FEAT_DIM, fx);
                    fwrite(&t, sizeof(double), 1, ft);
                    fwrite(&g, sizeof(int64_t), 1, fg);
                    st->hist[rating + 1]++;
                    st->rows++; gi++; picked++;
                }
            } else {
                jval_t* chc = obj_get(step, "chosen_completion");
                long idx = -1;
                if (chc && chc->type == J_NUM && chc->num_is_int &&
                    chc->num >= 0.0 && chc->num < (double)comps->nitems &&
                    chc->num == (double)(long long)chc->num)
                    idx = (long)chc->num;
                if (idx >= 0) {
                    jval_t* c = comps->items[idx];
                    if (c && c->type == J_OBJ) {
                        int rating = valid_rating(obj_get(c, "rating"));
                        jval_t* text = obj_get(c, "text");
                        if (rating != 2 && text && text->type == J_STR) {
                            double t = (double)rating;
                            int64_t g = (int64_t)gi;
                            featurize(text->str, text->slen, (long)i,
                                      (long)steps->nitems, f);
                            fwrite(f, sizeof(double), FEAT_DIM, fx);
                            fwrite(&t, sizeof(double), 1, ft);
                            fwrite(&g, sizeof(int64_t), 1, fg);
                            st->hist[rating + 1]++;
                            st->rows++; gi++; picked++;
                        }
                    }
                }
            }
            if (picked == 0) st->skipped++;
        }
        jfree(root);
    }
    free(line);
    fclose(in); fclose(fx); fclose(ft); fclose(fg);
    return 0;
}

int main(int argc, char** argv) {
    const char* train = "data_text/prm800k_phase1_train.jsonl";
    const char* test  = "data_text/prm800k_phase1_test.jsonl";
    const char* out   = "data_vec";
    int chosen_only = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--train") && i + 1 < argc) train = argv[++i];
        else if (!strcmp(argv[i], "--test") && i + 1 < argc) test = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--chosen-only")) chosen_only = 1;
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            fprintf(stderr,
                "usage: %s [--train F] [--test F] [--out DIR] [--chosen-only]\n",
                argv[0]);
            return 0;
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }
    mkdir_p(out);
    int emit_all = !chosen_only;
    const char* mode = emit_all ? "all_completions" : "chosen_completion_only";
    const char* paths[2] = { train, test };
    const char* splits[2] = { "train", "test" };
    split_stats_t stats[2];

    for (int s = 0; s < 2; s++) {
        struct stat sb;
        if (stat(paths[s], &sb) != 0) {
            fprintf(stderr, "missing %s\n", paths[s]);
            return 2;
        }
        if (process_split(paths[s], out, splits[s], emit_all, &stats[s]) != 0)
            return 2;
        char mpath[4096];
        snprintf(mpath, sizeof mpath, "%s/%s.meta.json", out, splits[s]);
        FILE* fm = fopen(mpath, "w");
        if (!fm) { fprintf(stderr, "cannot write %s\n", mpath); return 2; }
        write_meta_obj(fm, "", stats[s].rows, stats[s].rows,
                       stats[s].hist[0], stats[s].hist[1], stats[s].hist[2],
                       paths[s], mode);
        fclose(fm);
        printf("[%s] rows=%lld groups=%lld ratings(-1/0/+1)=%lld/%lld/%lld\n",
               splits[s], stats[s].rows, stats[s].rows,
               stats[s].hist[0], stats[s].hist[1], stats[s].hist[2]);
    }

    char cpath[4096];
    snprintf(cpath, sizeof cpath, "%s/corpus.meta.json", out);
    FILE* fc = fopen(cpath, "w");
    if (!fc) { fprintf(stderr, "cannot write %s\n", cpath); return 2; }
    fprintf(fc, "{\n  \"train\": ");
    write_meta_obj(fc, "  ", stats[0].rows, stats[0].rows,
                   stats[0].hist[0], stats[0].hist[1], stats[0].hist[2],
                   paths[0], mode);
    fprintf(fc, ",\n  \"test\": ");
    write_meta_obj(fc, "  ", stats[1].rows, stats[1].rows,
                   stats[1].hist[0], stats[1].hist[1], stats[1].hist[2],
                   paths[1], mode);
    fprintf(fc, "\n}");
    fclose(fc);
    return 0;
}

