/*
 * Lancius training framework: modules/parameters, state dicts,
 * stateful optimizers with parameter groups, LR schedulers, EMA,
 * a row-dataset engine (mmap + shuffled batch iteration), a
 * callback-driven trainer loop, and universal checkpoints.
 * See include/lancius/lancius_framework.h for the contract.
 *
 * Binary formats (native little-endian, matching the rest of the
 * framework): state dict magic "LSD1", checkpoint magic "LTF1".
 * Both carry version 1. Loads validate every count/shape before
 * copying a single value.
 */
#include "lancius/lancius_framework.h"
#include "lancius/lancius_train.h"
#include "lancius/lancius_distributed.h"
#include "lancius/lancius_error.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

static void prefetch_stop(lancius_data_iter_t* it);
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

static const double LANC_PI = 3.14159265358979323846;
#define LSD_MAGIC 0x3144534Cu /* "LSD1" */
#define LTR_MAGIC 0x3146544Cu /* "LTF1" */
#define LANC_FW_VERSION 1u

static char* dupstr(const char* s) {
    size_t n = strlen(s) + 1;
    char* p = (char*)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

/* ---------------- RNG ---------------- */
void lancius_rng_seed(lancius_rng_t* rng, uint64_t seed) {
    if (!rng) return;
    rng->state = seed ? seed : 0x9E3779B97F4A7C15ULL;
    rng->spare = 0.0;
    rng->has_spare = 0;
}

uint64_t lancius_rng_u64(lancius_rng_t* rng) {
    uint64_t x = rng->state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng->state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

double lancius_rng_uniform(lancius_rng_t* rng) {
    return (double)(lancius_rng_u64(rng) >> 11) * (1.0 / 9007199254740992.0);
}

double lancius_rng_gauss(lancius_rng_t* rng) {
    if (rng->has_spare) { rng->has_spare = 0; return rng->spare; }
    double u, v, s;
    do {
        u = 2.0 * lancius_rng_uniform(rng) - 1.0;
        v = 2.0 * lancius_rng_uniform(rng) - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);
    double scale = sqrt(-2.0 * log(s) / s);
    rng->spare = v * scale;
    rng->has_spare = 1;
    return u * scale;
}

void lancius_rng_fill_gauss(lancius_rng_t* rng, double* out, size_t n, double scale) {
    if (!rng || !out) return;
    for (size_t i = 0; i < n; i++) out[i] = lancius_rng_gauss(rng) * scale;
}

/* ---------------- modules ---------------- */
lancius_module_t* lancius_module_create(const char* name) {
    if (!name) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    lancius_module_t* m = (lancius_module_t*)calloc(1, sizeof(*m));
    if (!m) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    m->name = dupstr(name);
    if (!m->name) { free(m); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    return m;
}

void lancius_module_destroy(lancius_module_t* mod) {
    if (!mod) return;
    for (size_t i = 0; i < mod->nparams; i++) {
        free(mod->params[i].name);
        if (!mod->params[i].tied) { free(mod->params[i].data); free(mod->params[i].grad); }
    }
    free(mod->params);
    for (size_t i = 0; i < mod->nbuffers; i++) { free(mod->buffers[i].name); free(mod->buffers[i].data); }
    free(mod->buffers);
    for (size_t i = 0; i < mod->nchildren; i++) lancius_module_destroy(mod->children[i]);
    free(mod->children);
    free(mod->name);
    free(mod);
}

lancius_param_t* lancius_module_add_tied_param(lancius_module_t* mod, const char* name, lancius_param_t* shared) {
    if (!mod || !name || !shared) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (mod->nparams == mod->params_cap) {
        size_t nc = mod->params_cap ? mod->params_cap * 2 : 4;
        lancius_param_t* np = (lancius_param_t*)realloc(mod->params, nc * sizeof(*np));
        if (!np) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
        mod->params = np;
        mod->params_cap = nc;
    }
    lancius_param_t* p = &mod->params[mod->nparams];
    memset(p, 0, sizeof(*p));
    size_t nl = strlen(name);
    p->name = (char*)malloc(nl + 1);
    if (!p->name) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    memcpy(p->name, name, nl + 1);
    p->data = shared->data;
    p->grad = shared->grad;
    p->n = shared->n;
    p->trainable = 0;
    p->group = shared->group;
    p->tied = 1;
    mod->nparams++;
    return p;
}

void lancius_param_accumulate_grad(lancius_param_t* p, const double* src, size_t n) {
    if (!p || !src || !p->grad) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    if (n != p->n) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return; }
    for (size_t i = 0; i < n; i++) p->grad[i] += src[i];
}

lancius_module_t* lancius_module_add_child(lancius_module_t* parent, lancius_module_t* child) {
    if (!parent || !child) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (parent->nchildren == parent->children_cap) {
        size_t nc = parent->children_cap ? parent->children_cap * 2 : 4;
        lancius_module_t** nn = (lancius_module_t**)realloc(parent->children, nc * sizeof(*nn));
        if (!nn) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
        parent->children = nn; parent->children_cap = nc;
    }
    parent->children[parent->nchildren++] = child;
    return child;
}

lancius_param_t* lancius_module_add_param(lancius_module_t* mod, const char* name, size_t n, int trainable) {
    if (!mod || !name || n == 0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (mod->nparams == mod->params_cap) {
        size_t nc = mod->params_cap ? mod->params_cap * 2 : 8;
        lancius_param_t* nn = (lancius_param_t*)realloc(mod->params, nc * sizeof(*nn));
        if (!nn) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
        mod->params = nn; mod->params_cap = nc;
    }
    lancius_param_t* p = &mod->params[mod->nparams];
    memset(p, 0, sizeof(*p));
    p->name = dupstr(name);
    p->data = (double*)calloc(n, sizeof(double));
    p->grad = (double*)calloc(n, sizeof(double));
    if (!p->name || !p->data || !p->grad) {
        free(p->name); free(p->data); free(p->grad);
        lancius_set_error(LANCIUS_ERROR_OOM); return NULL;
    }
    p->n = n; p->trainable = trainable ? 1 : 0; p->group = 0;
    mod->nparams++;
    return p;
}

double* lancius_module_add_buffer(lancius_module_t* mod, const char* name, size_t n) {
    if (!mod || !name || n == 0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    if (mod->nbuffers == mod->buffers_cap) {
        size_t nc = mod->buffers_cap ? mod->buffers_cap * 2 : 8;
        lancius_buffer_t* nn = (lancius_buffer_t*)realloc(mod->buffers, nc * sizeof(*nn));
        if (!nn) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
        mod->buffers = nn; mod->buffers_cap = nc;
    }
    lancius_buffer_t* b = &mod->buffers[mod->nbuffers];
    memset(b, 0, sizeof(*b));
    b->name = dupstr(name);
    b->data = (double*)calloc(n, sizeof(double));
    if (!b->name || !b->data) { free(b->name); free(b->data); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    b->n = n;
    mod->nbuffers++;
    return b->data;
}

static lancius_param_t* find_param_rec(lancius_module_t* mod, const char* name) {
    for (size_t i = 0; i < mod->nparams; i++)
        if (strcmp(mod->params[i].name, name) == 0) return &mod->params[i];
    /* child segment */
    const char* slash = strchr(name, '/');
    if (slash) {
        size_t seg = (size_t)(slash - name);
        for (size_t c = 0; c < mod->nchildren; c++) {
            lancius_module_t* ch = mod->children[c];
            if (strlen(ch->name) == seg && strncmp(ch->name, name, seg) == 0)
                return find_param_rec(ch, slash + 1);
        }
    }
    return NULL;
}

lancius_param_t* lancius_module_find_param(lancius_module_t* mod, const char* qualified_name) {
    if (!mod || !qualified_name) return NULL;
    return find_param_rec(mod, qualified_name);
}

static double* find_buffer_rec(lancius_module_t* mod, const char* name) {
    for (size_t i = 0; i < mod->nbuffers; i++)
        if (strcmp(mod->buffers[i].name, name) == 0) return mod->buffers[i].data;
    const char* slash = strchr(name, '/');
    if (slash) {
        size_t seg = (size_t)(slash - name);
        for (size_t c = 0; c < mod->nchildren; c++) {
            lancius_module_t* ch = mod->children[c];
            if (strlen(ch->name) == seg && strncmp(ch->name, name, seg) == 0)
                return find_buffer_rec(ch, slash + 1);
        }
    }
    return NULL;
}

double* lancius_module_find_buffer(lancius_module_t* mod, const char* qualified_name) {
    if (!mod || !qualified_name) return NULL;
    return find_buffer_rec(mod, qualified_name);
}

void lancius_module_zero_grad(lancius_module_t* mod) {
    if (!mod) return;
    for (size_t i = 0; i < mod->nparams; i++)
        if (!mod->params[i].tied) memset(mod->params[i].grad, 0, mod->params[i].n * sizeof(double));
    for (size_t c = 0; c < mod->nchildren; c++) lancius_module_zero_grad(mod->children[c]);
}

size_t lancius_module_num_params(const lancius_module_t* mod) {
    if (!mod) return 0;
    size_t total = 0;
    for (size_t i = 0; i < mod->nparams; i++) if (mod->params[i].trainable) total += mod->params[i].n;
    for (size_t c = 0; c < mod->nchildren; c++) total += lancius_module_num_params(mod->children[c]);
    return total;
}

size_t lancius_module_num_tensors(const lancius_module_t* mod) {
    if (!mod) return 0;
    size_t total = 0;
    for (size_t i = 0; i < mod->nparams; i++) if (mod->params[i].trainable) total++;
    for (size_t c = 0; c < mod->nchildren; c++) total += lancius_module_num_tensors(mod->children[c]);
    return total;
}

void lancius_param_fill_xavier(lancius_rng_t* rng, lancius_param_t* p, size_t fan_in, size_t fan_out, double gain) {
    if (!rng || !p || !p->data) return;
    double bound = gain * sqrt(6.0 / (double)(fan_in + fan_out ? fan_in + fan_out : 1));
    for (size_t i = 0; i < p->n; i++)
        p->data[i] = (2.0 * lancius_rng_uniform(rng) - 1.0) * bound;
}

static void init_gauss_rec(lancius_module_t* mod, lancius_rng_t* rng, double scale) {
    for (size_t i = 0; i < mod->nparams; i++)
        if (mod->params[i].trainable)
            lancius_rng_fill_gauss(rng, mod->params[i].data, mod->params[i].n, scale);
    for (size_t c = 0; c < mod->nchildren; c++) init_gauss_rec(mod->children[c], rng, scale);
}

void lancius_module_init_gauss(lancius_module_t* mod, lancius_rng_t* rng, double scale) {
    if (!mod || !rng) return;
    init_gauss_rec(mod, rng, scale);
}

/* ---- flattened entry list (state dict / checkpoint / EMA) ---- */
typedef struct {
    char* qualified;        /* owned */
    double* data;
    double* grad;           /* params only, else NULL */
    size_t n;
    int kind;               /* 0 param, 1 buffer */
    int trainable;
    lancius_param_t* param; /* params only */
} flat_entry_t;

typedef struct { flat_entry_t* v; size_t n, cap; } flat_list_t;

static int flat_push(flat_list_t* L, const char* qualified, double* data, double* grad,
                     size_t n, int kind, int trainable, lancius_param_t* param) {
    if (L->n == L->cap) {
        size_t nc = L->cap ? L->cap * 2 : 16;
        flat_entry_t* nn = (flat_entry_t*)realloc(L->v, nc * sizeof(*nn));
        if (!nn) return 0;
        L->v = nn; L->cap = nc;
    }
    flat_entry_t* e = &L->v[L->n];
    e->qualified = dupstr(qualified);
    if (!e->qualified) return 0;
    e->data = data; e->grad = grad; e->n = n; e->kind = kind; e->trainable = trainable; e->param = param;
    L->n++;
    return 1;
}

static void flatten_rec(lancius_module_t* mod, const char* prefix, flat_list_t* L) {
    char buf[1024];
    for (size_t i = 0; i < mod->nparams; i++) {
        if (mod->params[i].tied) continue;
        if (prefix[0]) snprintf(buf, sizeof(buf), "%s/%s", prefix, mod->params[i].name);
        else snprintf(buf, sizeof(buf), "%s", mod->params[i].name);
        flat_push(L, buf, mod->params[i].data, mod->params[i].grad, mod->params[i].n, 0,
                  mod->params[i].trainable, &mod->params[i]);
    }
    for (size_t i = 0; i < mod->nbuffers; i++) {
        if (prefix[0]) snprintf(buf, sizeof(buf), "%s/%s", prefix, mod->buffers[i].name);
        else snprintf(buf, sizeof(buf), "%s", mod->buffers[i].name);
        flat_push(L, buf, mod->buffers[i].data, NULL, mod->buffers[i].n, 1, 0, NULL);
    }
    for (size_t c = 0; c < mod->nchildren; c++) {
        if (prefix[0]) snprintf(buf, sizeof(buf), "%s/%s", prefix, mod->children[c]->name);
        else snprintf(buf, sizeof(buf), "%s", mod->children[c]->name);
        flatten_rec(mod->children[c], buf, L);
    }
}

static flat_list_t flatten_module(lancius_module_t* mod) {
    flat_list_t L; memset(&L, 0, sizeof(L));
    if (mod) flatten_rec(mod, "", &L);
    return L;
}

static void flat_free(flat_list_t* L) {
    for (size_t i = 0; i < L->n; i++) free(L->v[i].qualified);
    free(L->v);
    memset(L, 0, sizeof(*L));
}

/* ---- binary IO helpers (fail-loud, exact counts) ---- */
static int w_u32(FILE* f, uint32_t v) { return fwrite(&v, 4, 1, f) == 1 ? 0 : -1; }
static int w_u64(FILE* f, uint64_t v) { return fwrite(&v, 8, 1, f) == 1 ? 0 : -1; }
static int w_f64(FILE* f, double v) { return fwrite(&v, 8, 1, f) == 1 ? 0 : -1; }
static int w_i64(FILE* f, int64_t v) { return fwrite(&v, 8, 1, f) == 1 ? 0 : -1; }
static int r_u32(FILE* f, uint32_t* v) { return fread(v, 4, 1, f) == 1 ? 0 : -1; }
static int r_u64(FILE* f, uint64_t* v) { return fread(v, 8, 1, f) == 1 ? 0 : -1; }
static int r_f64(FILE* f, double* v) { return fread(v, 8, 1, f) == 1 ? 0 : -1; }
static int r_i64(FILE* f, int64_t* v) { return fread(v, 8, 1, f) == 1 ? 0 : -1; }

static int write_entries(FILE* f, const flat_list_t* L) {
    if (w_u64(f, (uint64_t)L->n) != 0) return -1;
    for (size_t i = 0; i < L->n; i++) {
        const flat_entry_t* e = &L->v[i];
        size_t nl = strlen(e->qualified);
        if (nl > 65535) return -1;
        uint16_t n16 = (uint16_t)nl;
        if (fwrite(&n16, 2, 1, f) != 1) return -1;
        if (fwrite(e->qualified, 1, nl, f) != nl) return -1;
        uint8_t kind = (uint8_t)e->kind;
        if (fwrite(&kind, 1, 1, f) != 1) return -1;
        if (w_u64(f, (uint64_t)e->n) != 0) return -1;
        if (fwrite(e->data, 8, e->n, f) != e->n) return -1;
    }
    return 0;
}

/* Read entries into dst pointers resolved by qualified name.
 * strict: file must contain exactly the module's entries. */
static int read_entries(FILE* f, lancius_module_t* mod, int strict) {
    uint64_t count = 0;
    if (r_u64(f, &count) != 0 || count > 1000000) return -1;
    flat_list_t L = flatten_module(mod);
    int rc = -1;
    char* name = NULL;
    double* tmp = NULL;
    size_t seen = 0;
    for (uint64_t i = 0; i < count; i++) {
        uint16_t n16 = 0;
        if (fread(&n16, 2, 1, f) != 1) goto done;
        free(name); name = (char*)malloc((size_t)n16 + 1);
        if (!name) goto done;
        if (fread(name, 1, n16, f) != n16) goto done;
        name[n16] = '\0';
        uint8_t kind = 0;
        if (fread(&kind, 1, 1, f) != 1) goto done;
        uint64_t n = 0;
        if (r_u64(f, &n) != 0 || n > 100000000ull) goto done;
        flat_entry_t* hit = NULL;
        for (size_t j = 0; j < L.n; j++)
            if (strcmp(L.v[j].qualified, name) == 0) { hit = &L.v[j]; break; }
        if (!hit) {
            if (strict) goto done;
            /* skip payload */
            if (fseek(f, (long)(n * 8), SEEK_CUR) != 0) goto done;
            continue;
        }
        if ((int)kind != hit->kind || n != hit->n) goto done;
        if (fread(hit->data, 8, (size_t)n, f) != (size_t)n) goto done;
        seen++;
    }
    if (strict && seen != L.n) goto done;
    rc = 0;
done:
    free(name); free(tmp);
    flat_free(&L);
    if (rc != 0) lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
    return rc;
}

int lancius_state_dict_save(const lancius_module_t* mod, const char* path) {
    if (!mod || !path) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    FILE* f = fopen(path, "wb");
    if (!f) { lancius_set_error(LANCIUS_ERROR_IO); return -1; }
    flat_list_t L = flatten_module((lancius_module_t*)mod);
    int rc = 0;
    if (w_u32(f, LSD_MAGIC) != 0 || w_u32(f, LANC_FW_VERSION) != 0 ||
        write_entries(f, &L) != 0) rc = -1;
    flat_free(&L);
    if (fclose(f) != 0) rc = -1;
    if (rc != 0) lancius_set_error(LANCIUS_ERROR_IO);
    return rc;
}

int lancius_state_dict_load(lancius_module_t* mod, const char* path, int strict) {
    if (!mod || !path) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    FILE* f = fopen(path, "rb");
    if (!f) { lancius_set_error(LANCIUS_ERROR_IO); return -1; }
    uint32_t magic = 0, ver = 0;
    int rc = -1;
    if (r_u32(f, &magic) != 0 || magic != LSD_MAGIC) goto out;
    if (r_u32(f, &ver) != 0 || ver != LANC_FW_VERSION) goto out;
    rc = read_entries(f, mod, strict);
out:
    fclose(f);
    if (rc != 0) lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
    return rc;
}

/* ---------------- optimizers ---------------- */
lancius_optimizer_t* lancius_optimizer_create(lancius_opt_kind_t kind) {
    lancius_optimizer_t* o = (lancius_optimizer_t*)calloc(1, sizeof(*o));
    if (!o) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    o->kind = kind;
    return o;
}

void lancius_optimizer_destroy(lancius_optimizer_t* opt) {
    if (!opt) return;
    for (size_t i = 0; i < opt->ngroups; i++) {
        free(opt->groups[i].params); free(opt->groups[i].m); free(opt->groups[i].v);
        free(opt->groups[i].shard_all); free(opt->groups[i].shard_owner);
    }
    free(opt->groups);
    free(opt);
}

int lancius_optimizer_shard_group(lancius_optimizer_t* opt, size_t group, lancius_dist* dist) {
    if (!opt || !dist || group >= opt->ngroups) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
    lancius_param_group_t* g = &opt->groups[group];
    if (g->sharded) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
    size_t world = (size_t)lancius_dist_world_size(dist);
    size_t rank = (size_t)lancius_dist_rank(dist);
    if (world == 0 || rank >= world) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }

    /* The full list is kept for the gather; only state (and the stepped
     * subset) is sharded. */
    g->shard_all = (lancius_param_t**)malloc(g->nparams * sizeof(*g->shard_all));
    g->shard_owner = (size_t*)malloc(g->nparams * sizeof(*g->shard_owner));
    if (!g->shard_all || !g->shard_owner) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    g->shard_all_n = g->nparams;
    g->shard_world = world;
    for (size_t i = 0; i < g->nparams; i++) {
        g->shard_all[i] = g->params[i];
        g->shard_owner[i] = i % world;
    }

    size_t kept = 0, total = 0;
    for (size_t i = 0; i < g->nparams; i++)
        if (g->shard_owner[i] == rank) { kept++; total += g->params[i]->n; }

    lancius_param_t** np = kept ? (lancius_param_t**)malloc(kept * sizeof(*np)) : NULL;
    double* nm = (g->m && kept) ? (double*)malloc(total * sizeof(double)) : NULL;
    double* nv = (g->v && kept) ? (double*)malloc(total * sizeof(double)) : NULL;
    if (kept && (!np || (g->m && !nm) || (g->v && !nv))) { free(np); free(nm); free(nv); lancius_set_error(LANCIUS_ERROR_OOM); return -1; }

    /* Copy this rank's state slice (offsets are cumulative over the group). */
    size_t src_off = 0, at = 0, dst = 0;
    for (size_t i = 0; i < g->nparams; i++) {
        size_t n = g->params[i]->n;
        if (g->shard_owner[i] == rank) {
            np[at++] = g->params[i];
            if (nm) memcpy(nm + dst, g->m + src_off, n * sizeof(double));
            if (nv) memcpy(nv + dst, g->v + src_off, n * sizeof(double));
            dst += n;
        }
        src_off += n;
    }
    free(g->params);
    free(g->m);
    free(g->v);
    g->params = np;
    g->m = nm;
    g->v = nv;
    g->nparams = kept;
    g->total_n = total;
    g->sharded = 1;
    return 0;
}

int lancius_optimizer_gather_params(lancius_optimizer_t* opt, lancius_dist* dist) {
    if (!opt || !dist) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (lancius_dist_world_size(dist) == 1) return 0;
    size_t world = (size_t)lancius_dist_world_size(dist);
    for (size_t gi = 0; gi < opt->ngroups; gi++) {
        lancius_param_group_t* g = &opt->groups[gi];
        if (!g->sharded) continue;
        if (g->shard_world != world) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
        for (size_t r = 0; r < world; r++) {
            size_t count = 0;
            for (size_t i = 0; i < g->shard_all_n; i++)
                if (g->shard_owner[i] == r) count += g->shard_all[i]->n;
            if (count == 0) continue;
            double* flat = (double*)malloc(count * sizeof(double));
            if (!flat) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
            if ((size_t)lancius_dist_rank(dist) == r) {
                size_t at = 0;
                for (size_t i = 0; i < g->shard_all_n; i++)
                    if (g->shard_owner[i] == r) {
                        memcpy(flat + at, g->shard_all[i]->data, g->shard_all[i]->n * sizeof(double));
                        at += g->shard_all[i]->n;
                    }
            }
            if (lancius_dist_broadcast(dist, flat, count, (int)r) != 0) { free(flat); return -1; }
            if ((size_t)lancius_dist_rank(dist) != r) {
                size_t at = 0;
                for (size_t i = 0; i < g->shard_all_n; i++)
                    if (g->shard_owner[i] == r) {
                        memcpy(g->shard_all[i]->data, flat + at, g->shard_all[i]->n * sizeof(double));
                        at += g->shard_all[i]->n;
                    }
            }
            free(flat);
        }
    }
    return 0;
}

int lancius_optimizer_set_distributed(lancius_optimizer_t* opt, lancius_dist* dist) {
    if (!opt) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    opt->dist = dist;
    return 0;
}

int lancius_optimizer_add_group(lancius_optimizer_t* opt, lancius_param_t* const* params,
                                size_t nparams, double lr_ratio, double wd) {
    if (!opt || !params || nparams == 0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (opt->ngroups == opt->groups_cap) {
        size_t nc = opt->groups_cap ? opt->groups_cap * 2 : 4;
        lancius_param_group_t* nn = (lancius_param_group_t*)realloc(opt->groups, nc * sizeof(*nn));
        if (!nn) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
        opt->groups = nn; opt->groups_cap = nc;
    }
    /* Tied aliases share their owner's storage: including one would apply
     * the update twice (and double its optimizer state), so they are dropped. */
    size_t real = 0;
    for (size_t i = 0; i < nparams; i++) if (params[i] && !params[i]->tied) real++;
    if (real == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
    lancius_param_group_t* g = &opt->groups[opt->ngroups];
    memset(g, 0, sizeof(*g));
    g->params = (lancius_param_t**)malloc(real * sizeof(*g->params));
    if (!g->params) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    size_t total = 0, at = 0;
    for (size_t i = 0; i < nparams; i++) {
        if (!params[i] || !params[i]->data) { free(g->params); lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
        if (params[i]->tied) continue;
        g->params[at++] = params[i];
        total += params[i]->n;
    }
    g->nparams = real; g->total_n = total;
    g->lr_ratio = lr_ratio; g->wd = wd;
    g->momentum = 0.9; g->b1 = 0.9; g->b2 = 0.999; g->eps = 1e-8;
    if (opt->kind == LANC_OPT_SGDM || opt->kind == LANC_OPT_ADAM || opt->kind == LANC_OPT_ADAMW) {
        g->m = (double*)calloc(total, sizeof(double));
        if (!g->m) { free(g->params); lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    }
    if (opt->kind == LANC_OPT_ADAM || opt->kind == LANC_OPT_ADAMW) {
        g->v = (double*)calloc(total, sizeof(double));
        if (!g->v) { free(g->params); free(g->m); lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    }
    opt->ngroups++;
    return 0;
}

void lancius_optimizer_zero_state(lancius_optimizer_t* opt) {
    if (!opt) return;
    for (size_t i = 0; i < opt->ngroups; i++) {
        lancius_param_group_t* g = &opt->groups[i];
        if (g->m) memset(g->m, 0, g->total_n * sizeof(double));
        if (g->v) memset(g->v, 0, g->total_n * sizeof(double));
        g->step = 0;
    }
    opt->step = 0;
}

void lancius_optimizer_step(lancius_optimizer_t* opt, double base_lr) {
    if (!opt || !isfinite(base_lr)) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    opt->step++;
    for (size_t gi = 0; gi < opt->ngroups; gi++) {
        lancius_param_group_t* g = &opt->groups[gi];
        double lr = base_lr * g->lr_ratio;
        g->step++;
        size_t off = 0;
        int decoupled_pre = (opt->kind == LANC_OPT_SGD || opt->kind == LANC_OPT_SGDM || opt->kind == LANC_OPT_ADAM);
        for (size_t pi = 0; pi < g->nparams; pi++) {
            lancius_param_t* p = g->params[pi];
            if (!p->trainable) { off += p->n; continue; }
            if (decoupled_pre && g->wd != 0.0) {
                double s = 1.0 - lr * g->wd;
                for (size_t i = 0; i < p->n; i++) p->data[i] *= s;
            }
            switch (opt->kind) {
                case LANC_OPT_SGD:
                    lancius_sgd_step(p->data, p->grad, p->n, lr);
                    break;
                case LANC_OPT_SGDM:
                    lancius_sgdm_step(p->data, g->m + off, p->grad, p->n, lr, g->momentum);
                    break;
                case LANC_OPT_ADAM:
                    lancius_adamw_step(p->data, g->m + off, g->v + off, p->grad, p->n,
                                       lr, g->b1, g->b2, g->eps, 0.0, g->step);
                    break;
                case LANC_OPT_ADAMW:
                    lancius_adamw_step(p->data, g->m + off, g->v + off, p->grad, p->n,
                                       lr, g->b1, g->b2, g->eps, g->wd, g->step);
                    break;
            }
            off += p->n;
        }
    }
}

/* ---------------- schedulers ---------------- */
lancius_scheduler_t* lancius_scheduler_create(lancius_sched_kind_t kind, double base_lr, double min_lr, long total_steps) {
    lancius_scheduler_t* s = (lancius_scheduler_t*)calloc(1, sizeof(*s));
    if (!s) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    s->kind = kind; s->base_lr = base_lr; s->min_lr = min_lr; s->total = total_steps;
    s->gamma = 0.95; s->div_factor = 25.0; s->final_div_factor = 1e4;
    return s;
}

void lancius_scheduler_destroy(lancius_scheduler_t* s) { free(s); }
void lancius_scheduler_set_warmup(lancius_scheduler_t* s, long warmup_steps) { if (s) s->warmup = warmup_steps; }
void lancius_scheduler_set_gamma(lancius_scheduler_t* s, double gamma) { if (s) s->gamma = gamma; }
void lancius_scheduler_set_onecycle(lancius_scheduler_t* s, double div_factor, double final_div_factor) {
    if (s) { s->div_factor = div_factor; s->final_div_factor = final_div_factor; }
}
int lancius_scheduler_add_milestone(lancius_scheduler_t* s, long step) {
    if (!s || s->nmilestones >= 16) return -1;
    s->milestones[s->nmilestones++] = step;
    return 0;
}

static double cosine_between(double hi, double lo, double progress) {
    if (progress < 0.0) progress = 0.0;
    if (progress > 1.0) progress = 1.0;
    return lo + 0.5 * (hi - lo) * (1.0 + cos(LANC_PI * progress));
}

double lancius_scheduler_lr(const lancius_scheduler_t* s) {
    if (!s) return 0.0;
    double step = (double)(s->step < 0 ? 0 : s->step);
    double total = (double)s->total;
    switch (s->kind) {
        case LANC_SCHED_CONST:
            return s->base_lr;
        case LANC_SCHED_LINEAR: {
            if (s->warmup > 0 && step < (double)s->warmup)
                return s->min_lr + (s->base_lr - s->min_lr) * (step / (double)s->warmup);
            if (total <= (double)s->warmup) return s->base_lr;
            double p = (step - (double)s->warmup) / (total - (double)s->warmup);
            if (p < 0.0) p = 0.0;
            if (p > 1.0) p = 1.0;
            return s->base_lr + (s->min_lr - s->base_lr) * p;
        }
        case LANC_SCHED_COSINE: {
            if (total <= 0) return s->base_lr;
            return cosine_between(s->base_lr, s->min_lr, step / total);
        }
        case LANC_SCHED_WARMUP_COSINE: {
            if (s->warmup > 0 && step < (double)s->warmup)
                return s->min_lr + (s->base_lr - s->min_lr) * (step / (double)s->warmup);
            if (total <= (double)s->warmup)
                return total > 0 ? cosine_between(s->base_lr, s->min_lr, step / total) : s->base_lr;
            return cosine_between(s->base_lr, s->min_lr,
                                  (step - (double)s->warmup) / (total - (double)s->warmup));
        }
        case LANC_SCHED_EXPONENTIAL: {
            double lr = s->base_lr * pow(s->gamma, step);
            return lr < s->min_lr ? s->min_lr : lr;
        }
        case LANC_SCHED_MULTISTEP: {
            int hits = 0;
            for (int i = 0; i < s->nmilestones; i++)
                if (step >= (double)s->milestones[i]) hits++;
            double lr = s->base_lr * pow(s->gamma, (double)hits);
            return lr < s->min_lr ? s->min_lr : lr;
        }
        case LANC_SCHED_ONE_CYCLE: {
            double init = s->base_lr / s->div_factor;
            double fin = init / s->final_div_factor;
            double warm = s->warmup > 0 ? (double)s->warmup : (total > 0 ? total / 3.0 : 0.0);
            if (step < warm)
                return cosine_between(s->base_lr, init, 1.0 - step / (warm > 0 ? warm : 1.0));
            if (total <= warm) return s->base_lr;
            return cosine_between(s->base_lr, fin, (step - warm) / (total - warm));
        }
    }
    return s->base_lr;
}

void lancius_scheduler_step(lancius_scheduler_t* s) { if (s) s->step++; }
void lancius_scheduler_reset(lancius_scheduler_t* s) { if (s) s->step = 0; }

/* ---------------- EMA ---------------- */
lancius_ema_t* lancius_ema_create(const lancius_module_t* mod, double decay) {
    if (!mod || !(decay >= 0.0 && decay < 1.0)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return NULL; }
    flat_list_t L = flatten_module((lancius_module_t*)mod);
    lancius_ema_t* e = (lancius_ema_t*)calloc(1, sizeof(*e));
    if (!e) { flat_free(&L); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    e->decay = decay;
    size_t cnt = 0;
    for (size_t i = 0; i < L.n; i++) if (L.v[i].trainable) cnt++;
    e->nparams = cnt;
    e->shadows = (double**)calloc(cnt ? cnt : 1, sizeof(double*));
    e->backups = (double**)calloc(cnt ? cnt : 1, sizeof(double*));
    if (!e->shadows || !e->backups) { flat_free(&L); lancius_ema_destroy(e); return NULL; }
    size_t k = 0;
    for (size_t i = 0; i < L.n; i++) {
        if (!L.v[i].trainable) continue;
        e->shadows[k] = (double*)malloc(L.v[i].n * sizeof(double));
        e->backups[k] = (double*)malloc(L.v[i].n * sizeof(double));
        if (!e->shadows[k] || !e->backups[k]) { flat_free(&L); lancius_ema_destroy(e); return NULL; }
        memcpy(e->shadows[k], L.v[i].data, L.v[i].n * sizeof(double));
        k++;
    }
    flat_free(&L);
    return e;
}

void lancius_ema_destroy(lancius_ema_t* ema) {
    if (!ema) return;
    for (size_t i = 0; i < ema->nparams; i++) { free(ema->shadows[i]); free(ema->backups[i]); }
    free(ema->shadows); free(ema->backups); free(ema);
}

void lancius_ema_update(lancius_ema_t* ema, const lancius_module_t* mod) {
    if (!ema || !mod) return;
    flat_list_t L = flatten_module((lancius_module_t*)mod);
    size_t k = 0;
    for (size_t i = 0; i < L.n && k < ema->nparams; i++) {
        if (!L.v[i].trainable) continue;
        for (size_t j = 0; j < L.v[i].n; j++)
            ema->shadows[k][j] = ema->decay * ema->shadows[k][j] + (1.0 - ema->decay) * L.v[i].data[j];
        k++;
    }
    flat_free(&L);
}

int lancius_ema_apply(lancius_ema_t* ema, lancius_module_t* mod) {
    if (!ema || !mod || ema->applied) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
    flat_list_t L = flatten_module(mod);
    size_t k = 0;
    for (size_t i = 0; i < L.n && k < ema->nparams; i++) {
        if (!L.v[i].trainable) continue;
        memcpy(ema->backups[k], L.v[i].data, L.v[i].n * sizeof(double));
        memcpy(L.v[i].data, ema->shadows[k], L.v[i].n * sizeof(double));
        k++;
    }
    flat_free(&L);
    ema->applied = 1;
    return 0;
}

void lancius_ema_restore(lancius_ema_t* ema, lancius_module_t* mod) {
    if (!ema || !mod || !ema->applied) return;
    flat_list_t L = flatten_module(mod);
    size_t k = 0;
    for (size_t i = 0; i < L.n && k < ema->nparams; i++) {
        if (!L.v[i].trainable) continue;
        memcpy(L.v[i].data, ema->backups[k], L.v[i].n * sizeof(double));
        k++;
    }
    flat_free(&L);
    ema->applied = 0;
}

/* ---------------- dataset engine ---------------- */
lancius_dataset_t* lancius_dataset_open(const char* path, size_t row_bytes) {
    if (!path || row_bytes == 0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    int fd = open(path, O_RDONLY);
    if (fd < 0) { lancius_set_error(LANCIUS_ERROR_IO); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0 || (size_t)st.st_size % row_bytes != 0) {
        close(fd); lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return NULL;
    }
    lancius_dataset_t* ds = (lancius_dataset_t*)calloc(1, sizeof(*ds));
    if (!ds) { close(fd); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    ds->fd = fd; ds->row_bytes = row_bytes; ds->nrows = (size_t)st.st_size / row_bytes;
    ds->map_len = (size_t)st.st_size;
    if (ds->map_len > 0) {
        void* base = mmap(NULL, ds->map_len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base != MAP_FAILED) { ds->base = base; ds->is_mmap = 1; }
        else {
            ds->owned = malloc(ds->map_len);
            if (!ds->owned) { free(ds); close(fd); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
            FILE* f = fdopen(fd, "rb");
            if (!f || fread(ds->owned, 1, ds->map_len, f) != ds->map_len) {
                if (f) fclose(f);
                free(ds->owned); free(ds);
                lancius_set_error(LANCIUS_ERROR_IO); return NULL;
            }
            fclose(f);
            ds->fd = -1;
            ds->base = ds->owned;
        }
    } else {
        ds->base = NULL;
    }
    return ds;
}

lancius_dataset_t* lancius_dataset_wrap(const void* rows, size_t nrows, size_t row_bytes) {
    if (!rows || row_bytes == 0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    lancius_dataset_t* ds = (lancius_dataset_t*)calloc(1, sizeof(*ds));
    if (!ds) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    ds->fd = -1; ds->base = rows; ds->row_bytes = row_bytes; ds->nrows = nrows;
    ds->map_len = nrows * row_bytes;
    return ds;
}

void lancius_dataset_close(lancius_dataset_t* ds) {
    if (!ds) return;
    if (ds->is_mmap && ds->base) munmap((void*)ds->base, ds->map_len);
    free(ds->owned);
    if (ds->fd >= 0) close(ds->fd);
    free(ds);
}

lancius_data_iter_t* lancius_data_iter_create(const lancius_dataset_t* ds, size_t batch,
                                              int shuffle, uint64_t seed, int drop_last) {
    if (!ds || batch == 0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    lancius_data_iter_t* it = (lancius_data_iter_t*)calloc(1, sizeof(*it));
    if (!it) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    it->ds = ds; it->batch = batch; it->shuffle = shuffle; it->seed = seed;
    it->drop_last = drop_last; it->epoch = -1;
    it->buffer = malloc(batch * ds->row_bytes);
    if (!it->buffer) { free(it); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    if (shuffle && ds->nrows > 0) {
        it->order = (size_t*)malloc(ds->nrows * sizeof(size_t));
        if (!it->order) { free(it->buffer); free(it); lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    }
    lancius_data_iter_reset_epoch(it);
    return it;
}

void lancius_data_iter_destroy(lancius_data_iter_t* it) {
    if (!it) return;
    prefetch_stop(it);
    if (it->mu) { pthread_mutex_destroy((pthread_mutex_t*)it->mu); free(it->mu); }
    if (it->cond) { pthread_cond_destroy((pthread_cond_t*)it->cond); free(it->cond); }
    free(it->worker);
    free(it->buffer_alt);
    free(it->order); free(it->buffer); free(it);
}

void lancius_data_iter_reset_epoch(lancius_data_iter_t* it) {
    if (!it) return;
    prefetch_stop(it);
    it->epoch++;
    it->pos = 0;
    it->batch_n = 0;
    it->batch_ptr = NULL;
    if (it->shuffle && it->order) {
        size_t n = it->ds->nrows;
        for (size_t i = 0; i < n; i++) it->order[i] = i;
        lancius_rng_t rng;
        lancius_rng_seed(&rng, it->seed ^ ((uint64_t)(it->epoch + 1) * 0x9E3779B97F4A7C15ULL));
        for (size_t i = n; i > 1; i--) {
            size_t j = (size_t)(lancius_rng_u64(&rng) % i);
            size_t tmp = it->order[i - 1]; it->order[i - 1] = it->order[j]; it->order[j] = tmp;
        }
    }
}

/* Gather the next batch into dst (advancing pos). Returns the row count or
 * -1 on a transform failure. */
static int gather_batch(lancius_data_iter_t* it, void* dst) {
    size_t n = it->ds->nrows;
    if (it->pos >= n) return 0;
    size_t take = it->batch;
    if (take > n - it->pos) {
        if (it->drop_last) return 0;
        take = n - it->pos;
    }
    const unsigned char* base = (const unsigned char*)it->ds->base;
    size_t rb = it->ds->row_bytes;
    for (size_t i = 0; i < take; i++) {
        size_t row = it->shuffle && it->order ? it->order[it->pos + i] : it->pos + i;
        unsigned char* out = (unsigned char*)dst + i * rb;
        memcpy(out, base + row * rb, rb);
        if (it->transform && it->transform(it->transform_ctx, out, rb) != 0) {
            lancius_set_error(LANCIUS_ERROR_INTERNAL);
            return -1;
        }
    }
    it->pos += take;
    return (int)take;
}

void lancius_data_iter_set_transform(lancius_data_iter_t* it,
                                     lancius_row_transform_fn fn, void* ctx) {
    if (!it) return;
    it->transform = fn;
    it->transform_ctx = ctx;
}

static void* prefetch_worker(void* arg) {
    lancius_data_iter_t* it = (lancius_data_iter_t*)arg;
    pthread_mutex_t* mu = (pthread_mutex_t*)it->mu;
    pthread_cond_t* cv = (pthread_cond_t*)it->cond;
    pthread_mutex_lock(mu);
    for (;;) {
        while (!it->stop && !it->fetch_request) pthread_cond_wait(cv, mu);
        if (it->stop) break;
        it->fetch_request = 0;
        pthread_mutex_unlock(mu);
        int n = gather_batch(it, it->buffer_alt);
        pthread_mutex_lock(mu);
        it->pending_n = n;
        if (n < 0) it->worker_error = 1;
        it->epoch_done = (n == 0);
        it->pending_ready = 1;
        pthread_cond_broadcast(cv);
    }
    pthread_mutex_unlock(mu);
    return NULL;
}

int lancius_data_iter_enable_prefetch(lancius_data_iter_t* it) {
    if (!it || !it->ds || it->buffer_alt) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
    if (it->ds->row_bytes && it->batch > SIZE_MAX / it->ds->row_bytes) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
    it->buffer_alt = malloc(it->batch * it->ds->row_bytes);
    if (!it->buffer_alt) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    pthread_mutex_t* mu = (pthread_mutex_t*)calloc(1, sizeof(*mu));
    pthread_cond_t* cv = (pthread_cond_t*)calloc(1, sizeof(*cv));
    void* th = calloc(1, sizeof(pthread_t));
    if (!mu || !cv || !th || pthread_mutex_init(mu, NULL) != 0 || pthread_cond_init(cv, NULL) != 0) {
        free(mu); free(cv); free(th);
        free(it->buffer_alt);
        it->buffer_alt = NULL;
        lancius_set_error(LANCIUS_ERROR_OOM);
        return -1;
    }
    it->mu = mu;
    it->cond = cv;
    it->worker = th;
    it->prefetch = 1;
    return 0;
}

static void prefetch_stop(lancius_data_iter_t* it) {
    if (!it->prefetch || !it->worker_started) return;
    pthread_mutex_t* mu = (pthread_mutex_t*)it->mu;
    pthread_cond_t* cv = (pthread_cond_t*)it->cond;
    pthread_mutex_lock(mu);
    it->stop = 1;
    pthread_cond_broadcast(cv);
    pthread_mutex_unlock(mu);
    pthread_join(*(pthread_t*)it->worker, NULL);
    it->worker_started = 0;
    it->stop = 0;
    it->fetch_request = 0;
    it->pending_ready = 0;
    it->epoch_done = 0;
    it->worker_error = 0;
}

int lancius_data_iter_next(lancius_data_iter_t* it) {
    if (!it || !it->ds || !it->ds->base) return 0;
    if (!it->prefetch) {
        int n = gather_batch(it, it->buffer);
        if (n <= 0) return 0;
        it->batch_n = (size_t)n;
        it->batch_ptr = it->buffer;
        return 1;
    }
    pthread_mutex_t* mu = (pthread_mutex_t*)it->mu;
    pthread_cond_t* cv = (pthread_cond_t*)it->cond;
    pthread_mutex_lock(mu);
    if (!it->worker_started) {
        if (pthread_create((pthread_t*)it->worker, NULL, prefetch_worker, it) != 0) {
            pthread_mutex_unlock(mu);
            lancius_set_error(LANCIUS_ERROR_INTERNAL);
            return 0;
        }
        it->worker_started = 1;
    }
    if (!it->pending_ready) {
        it->fetch_request = 1;
        pthread_cond_broadcast(cv);
        while (!it->pending_ready) pthread_cond_wait(cv, mu);
    }
    if (it->worker_error) {
        it->pending_ready = 0;
        pthread_mutex_unlock(mu);
        lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return 0;
    }
    int n = it->pending_n;
    if (n > 0) {
        /* Swap: the consumer gets the ready batch; the worker gets the old one. */
        void* tmp = it->buffer;
        it->buffer = it->buffer_alt;
        it->buffer_alt = tmp;
        it->batch_n = (size_t)n;
        it->batch_ptr = it->buffer;
    }
    it->pending_ready = 0;
    pthread_mutex_unlock(mu);
    return n > 0 ? 1 : 0;
}

/* ---------------- trainer ---------------- */
lancius_trainer_t* lancius_trainer_create(lancius_module_t* module) {
    if (!module) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }
    lancius_trainer_t* tr = (lancius_trainer_t*)calloc(1, sizeof(*tr));
    if (!tr) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    tr->module = module;
    tr->clip = 1.0;
    tr->accum_steps = 1;
    lancius_rng_seed(&tr->rng, 0xC0FFEEULL);
    return tr;
}

void lancius_trainer_destroy(lancius_trainer_t* tr) { free(tr); }

void lancius_module_scale_grads(lancius_module_t* mod, double f) {
    if (!mod) return;
    for (size_t i = 0; i < mod->nparams; i++) {
        if (mod->params[i].tied) continue;
        for (size_t j = 0; j < mod->params[i].n; j++) mod->params[i].grad[j] *= f;
    }
    for (size_t c = 0; c < mod->nchildren; c++) lancius_module_scale_grads(mod->children[c], f);
}

static int collect_trainable_grads(lancius_module_t* mod, double*** ptrs, size_t** ns, size_t* count) {
    flat_list_t L = flatten_module(mod);
    size_t cnt = 0;
    for (size_t i = 0; i < L.n; i++) if (L.v[i].trainable) cnt++;
    *ptrs = (double**)malloc((cnt ? cnt : 1) * sizeof(double*));
    *ns = (size_t*)malloc((cnt ? cnt : 1) * sizeof(size_t));
    if (!*ptrs || !*ns) { free(*ptrs); free(*ns); flat_free(&L); return -1; }
    size_t k = 0;
    for (size_t i = 0; i < L.n; i++) {
        if (!L.v[i].trainable) continue;
        (*ptrs)[k] = L.v[i].grad; (*ns)[k] = L.v[i].n; k++;
    }
    *count = cnt;
    flat_free(&L);
    return 0;
}

void lancius_trainer_set_distributed(lancius_trainer_t* tr, lancius_dist* dist) {
    if (tr) tr->dist = dist;
}

/* Average every trainable gradient across the ring (in place). */
static int trainer_allreduce_grads(lancius_trainer_t* tr) {
    if (!tr->dist || lancius_dist_world_size(tr->dist) <= 1) return 0;
    double** ptrs = NULL; size_t* ns = NULL; size_t cnt = 0;
    if (collect_trainable_grads(tr->module, &ptrs, &ns, &cnt) != 0) return -1;
    size_t total = 0;
    for (size_t i = 0; i < cnt; i++) {
        if (ns[i] > SIZE_MAX - total) { free(ptrs); free(ns); lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
        total += ns[i];
    }
    if (total == 0) { free(ptrs); free(ns); return 0; }
    if (total > SIZE_MAX / sizeof(double)) { free(ptrs); free(ns); lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
    double* flat = (double*)malloc(total * sizeof(double));
    if (!flat) { free(ptrs); free(ns); lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    size_t off = 0;
    for (size_t i = 0; i < cnt; i++) { memcpy(flat + off, ptrs[i], ns[i] * sizeof(double)); off += ns[i]; }
    /* One collective for the whole model keeps the ring traffic bounded. */
    if (lancius_allreduce(tr->dist, flat, total, LANCIUS_DIST_SUM) != 0) {
        free(flat); free(ptrs); free(ns);
        return -1;
    }
    double inv = 1.0 / (double)lancius_dist_world_size(tr->dist);
    off = 0;
    for (size_t i = 0; i < cnt; i++) {
        for (size_t k = 0; k < ns[i]; k++) ptrs[i][k] = flat[off + k] * inv;
        off += ns[i];
    }
    free(flat);
    free(ptrs);
    free(ns);
    return 0;
}

int lancius_pack_sequences(const uint32_t* seqs, const size_t* lens, size_t n,
                           uint32_t pad, size_t row_len,
                           uint32_t* out_rows, size_t* out_lens,
                           uint32_t* out_seg, size_t max_rows) {
    if ((!seqs && n > 0) || (!lens && n > 0) || !out_rows || !out_lens || !out_seg) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1;
    }
    if (row_len == 0 || max_rows == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }

    size_t at = 0, rows = 0, src = 0; /* `seqs` is the concatenation of all sequences */
    uint32_t next_seg = 1;            /* one segment per source sequence */
    while (at < n) {
        if (rows == max_rows) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
        size_t filled = 0;
        uint32_t* dst = out_rows + rows * row_len;
        uint32_t* dseg = out_seg + rows * row_len;
        while (at < n && filled + lens[at] <= row_len) {
            uint32_t seg = next_seg++;
            if (lens[at] > 0) {
                memcpy(dst + filled, seqs + src, lens[at] * sizeof(uint32_t));
                for (size_t i = 0; i < lens[at]; i++) dseg[filled + i] = seg;
                filled += lens[at];
                src += lens[at];
            }
            at++;
        }
        if (filled == 0) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; } /* never fits */
        for (size_t i = filled; i < row_len; i++) { dst[i] = pad; dseg[i] = 0; }
        out_lens[rows] = filled;
        rows++;
    }
    return (int)rows;
}

int lancius_pack_mask(const uint32_t* seg, size_t row_len, double* mask, double neg_inf) {
    if (!seg || !mask) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (row_len == 0 || row_len > SIZE_MAX / row_len) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    for (size_t t = 0; t < row_len; t++)
        for (size_t u = 0; u < row_len; u++)
            mask[t * row_len + u] = (u <= t && seg[t] != 0 && seg[u] == seg[t]) ? 0.0 : neg_inf;
    return 0;
}

int lancius_trainer_step_on_batch(lancius_trainer_t* tr, const void* batch_rows, size_t nrows, double* loss_out) {
    if (!tr || !tr->module || !tr->step_fn || tr->accum_steps < 1) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1;
    }
    if (tr->accum_count == 0) lancius_module_zero_grad(tr->module);
    double loss = 0.0;
    if (tr->step_fn(tr->step_ctx, batch_rows, nrows, tr, &loss) != 0 || !isfinite(loss)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    tr->accum_count++;
    tr->accum_loss += loss;
    if (loss_out) *loss_out = loss;
    if (tr->accum_count < tr->accum_steps) return 0;
    lancius_module_scale_grads(tr->module, 1.0 / (double)tr->accum_steps);
    if (trainer_allreduce_grads(tr) != 0) return -1;
    if (tr->clip > 0.0) {
        double** ptrs = NULL; size_t* ns = NULL; size_t cnt = 0;
        if (collect_trainable_grads(tr->module, &ptrs, &ns, &cnt) != 0) return -1;
        lancius_clip_global_norm(ptrs, ns, cnt, tr->clip);
        free(ptrs); free(ns);
    }
    double lr = tr->sched ? lancius_scheduler_lr(tr->sched) : 0.01;
    if (tr->opt) {
        lancius_optimizer_step(tr->opt, lr);
        /* ZeRO-1: the stepped slice is broadcast so every rank has the full
         * updated model before the next forward pass. */
        if (tr->opt->dist) {
            lancius_dist* dd = tr->opt->dist;
            lancius_optimizer_gather_params(tr->opt, dd);
            if (lancius_get_error() != LANCIUS_ERROR_OK) return -1;
        }
    }
    if (tr->sched) lancius_scheduler_step(tr->sched);
    if (tr->ema) lancius_ema_update(tr->ema, tr->module);
    tr->step++;
    double mean_loss = tr->accum_loss / (double)tr->accum_steps;
    tr->accum_count = 0;
    tr->accum_loss = 0.0;
    if (loss_out) *loss_out = mean_loss;
    if (tr->log_fn && tr->log_every > 0 && tr->step % tr->log_every == 0)
        tr->log_fn(tr->log_ctx, tr->step, mean_loss, lr);
    return 0;
}

long lancius_trainer_run(lancius_trainer_t* tr, lancius_data_iter_t* it, long epochs) {
    if (!tr || !it) return -1;
    long start = tr->step;
    for (long e = 0; e < epochs; e++) {
        lancius_data_iter_reset_epoch(it);
        while (lancius_data_iter_next(it)) {
            double loss = 0.0;
            if (lancius_trainer_step_on_batch(tr, it->batch_ptr, it->batch_n, &loss) != 0)
                return -1;
        }
    }
    return tr->step - start;
}

/* ---------------- universal checkpoint ---------------- */
int lancius_trainer_checkpoint_save(const lancius_trainer_t* tr, const char* path) {
    if (!tr || !tr->module || !path) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    FILE* f = fopen(path, "wb");
    if (!f) { lancius_set_error(LANCIUS_ERROR_IO); return -1; }
    int rc = 0;
    flat_list_t L = flatten_module(tr->module);
    if (w_u32(f, LTR_MAGIC) != 0 || w_u32(f, LANC_FW_VERSION) != 0 ||
        w_i64(f, (int64_t)tr->step) != 0 ||
        w_u64(f, tr->rng.state) != 0 || w_f64(f, tr->rng.spare) != 0 ||
        w_u32(f, (uint32_t)tr->rng.has_spare) != 0 ||
        write_entries(f, &L) != 0) rc = -1;
    flat_free(&L);
    if (rc == 0) {
        if (w_u32(f, tr->opt ? 1u : 0u) != 0) rc = -1;
        if (rc == 0 && tr->opt) {
            if (w_u32(f, (uint32_t)tr->opt->kind) != 0 || w_i64(f, (int64_t)tr->opt->step) != 0 ||
                w_u32(f, (uint32_t)tr->opt->ngroups) != 0) rc = -1;
            for (size_t gi = 0; rc == 0 && gi < tr->opt->ngroups; gi++) {
                lancius_param_group_t* g = &tr->opt->groups[gi];
                if (w_f64(f, g->lr_ratio) != 0 || w_f64(f, g->wd) != 0 ||
                    w_f64(f, g->momentum) != 0 || w_f64(f, g->b1) != 0 ||
                    w_f64(f, g->b2) != 0 || w_f64(f, g->eps) != 0 ||
                    w_i64(f, (int64_t)g->step) != 0 || w_u64(f, (uint64_t)g->total_n) != 0) rc = -1;
                if (rc == 0 && g->m && fwrite(g->m, 8, g->total_n, f) != g->total_n) rc = -1;
                if (rc == 0 && g->v && fwrite(g->v, 8, g->total_n, f) != g->total_n) rc = -1;
            }
        }
    }
    if (rc == 0) {
        if (w_u32(f, tr->sched ? 1u : 0u) != 0) rc = -1;
        if (rc == 0 && tr->sched) {
            lancius_scheduler_t* s = tr->sched;
            if (w_u32(f, (uint32_t)s->kind) != 0 || w_f64(f, s->base_lr) != 0 ||
                w_f64(f, s->min_lr) != 0 || w_f64(f, s->gamma) != 0 ||
                w_f64(f, s->div_factor) != 0 || w_f64(f, s->final_div_factor) != 0 ||
                w_i64(f, (int64_t)s->step) != 0 || w_i64(f, (int64_t)s->total) != 0 ||
                w_i64(f, (int64_t)s->warmup) != 0 || w_u32(f, (uint32_t)s->nmilestones) != 0) rc = -1;
            for (int i = 0; rc == 0 && i < 16; i++)
                if (w_i64(f, (int64_t)s->milestones[i]) != 0) rc = -1;
        }
    }
    if (rc == 0) {
        if (w_u32(f, tr->ema ? 1u : 0u) != 0) rc = -1;
        if (rc == 0 && tr->ema) {
            flat_list_t L2 = flatten_module(tr->module);
            size_t k = 0;
            if (w_f64(f, tr->ema->decay) != 0 || w_u64(f, (uint64_t)tr->ema->nparams) != 0) rc = -1;
            for (size_t i = 0; rc == 0 && i < L2.n; i++) {
                if (!L2.v[i].trainable) continue;
                if (fwrite(tr->ema->shadows[k], 8, L2.v[i].n, f) != L2.v[i].n) rc = -1;
                k++;
            }
            flat_free(&L2);
        }
    }
    if (fclose(f) != 0) rc = -1;
    if (rc != 0) lancius_set_error(LANCIUS_ERROR_IO);
    return rc;
}

int lancius_trainer_checkpoint_load(lancius_trainer_t* tr, const char* path) {
    if (!tr || !tr->module || !path) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    FILE* f = fopen(path, "rb");
    if (!f) { lancius_set_error(LANCIUS_ERROR_IO); return -1; }
    int rc = -1;
    uint32_t magic = 0, ver = 0, has = 0;
    int64_t step = 0;
    uint64_t rng_state = 0;
    double rng_spare = 0.0;
    uint32_t rng_has = 0;
    if (r_u32(f, &magic) != 0 || magic != LTR_MAGIC) goto out;
    if (r_u32(f, &ver) != 0 || ver != LANC_FW_VERSION) goto out;
    if (r_i64(f, &step) != 0 || r_u64(f, &rng_state) != 0 ||
        r_f64(f, &rng_spare) != 0 || r_u32(f, &rng_has) != 0) goto out;
    if (read_entries(f, tr->module, 1) != 0) goto out;
    if (r_u32(f, &has) != 0) goto out;
    if (has) {
        if (!tr->opt) goto out;
        uint32_t kind = 0, ngroups = 0;
        int64_t ostep = 0;
        if (r_u32(f, &kind) != 0 || (int)kind != (int)tr->opt->kind ||
            r_i64(f, &ostep) != 0 || r_u32(f, &ngroups) != 0 ||
            ngroups != tr->opt->ngroups) goto out;
        /* validate+load per group; state arrays reallocated if needed */
        for (uint32_t gi = 0; gi < ngroups; gi++) {
            lancius_param_group_t* g = &tr->opt->groups[gi];
            double lr_ratio, wd, mom, b1, b2, eps;
            int64_t gstep = 0; uint64_t total_n = 0;
            if (r_f64(f, &lr_ratio) != 0 || r_f64(f, &wd) != 0 || r_f64(f, &mom) != 0 ||
                r_f64(f, &b1) != 0 || r_f64(f, &b2) != 0 || r_f64(f, &eps) != 0 ||
                r_i64(f, &gstep) != 0 || r_u64(f, &total_n) != 0) goto out;
            if (total_n != g->total_n) goto out;
            g->lr_ratio = lr_ratio; g->wd = wd; g->momentum = mom;
            g->b1 = b1; g->b2 = b2; g->eps = eps; g->step = (long)gstep;
            if (g->m && fread(g->m, 8, (size_t)total_n, f) != (size_t)total_n) goto out;
            if (g->v && fread(g->v, 8, (size_t)total_n, f) != (size_t)total_n) goto out;
        }
        tr->opt->step = (long)ostep;
    }
    if (r_u32(f, &has) != 0) goto out;
    if (has) {
        if (!tr->sched) goto out;
        lancius_scheduler_t* s = tr->sched;
        uint32_t kind = 0, nms = 0;
        int64_t sstep, stotal, swarm;
        double base_lr, min_lr, gamma, divf, fdiv;
        if (r_u32(f, &kind) != 0 || (int)kind != (int)s->kind ||
            r_f64(f, &base_lr) != 0 || r_f64(f, &min_lr) != 0 ||
            r_f64(f, &gamma) != 0 || r_f64(f, &divf) != 0 || r_f64(f, &fdiv) != 0 ||
            r_i64(f, &sstep) != 0 || r_i64(f, &stotal) != 0 ||
            r_i64(f, &swarm) != 0 || r_u32(f, &nms) != 0 || nms > 16) goto out;
        for (int i = 0; i < 16; i++) {
            int64_t mv = 0;
            if (r_i64(f, &mv) != 0) goto out;
            if (i < (int)nms) s->milestones[i] = (long)mv;
        }
        s->base_lr = base_lr; s->min_lr = min_lr; s->gamma = gamma;
        s->div_factor = divf; s->final_div_factor = fdiv;
        s->step = (long)sstep; s->total = (long)stotal; s->warmup = (long)swarm;
        s->nmilestones = (int)nms;
    }
    if (r_u32(f, &has) != 0) goto out;
    if (has) {
        if (!tr->ema) goto out;
        double decay = 0.0; uint64_t np = 0;
        if (r_f64(f, &decay) != 0 || r_u64(f, &np) != 0 || np != tr->ema->nparams) goto out;
        tr->ema->decay = decay;
        flat_list_t L = flatten_module(tr->module);
        size_t k = 0;
        int bad = 0;
        for (size_t i = 0; i < L.n; i++) {
            if (!L.v[i].trainable) continue;
            if (fread(tr->ema->shadows[k], 8, L.v[i].n, f) != L.v[i].n) { bad = 1; break; }
            k++;
        }
        flat_free(&L);
        if (bad) goto out;
    }
    tr->step = (long)step;
    tr->rng.state = rng_state;
    tr->rng.spare = rng_spare;
    tr->rng.has_spare = (int)rng_has;
    tr->accum_count = 0;
    tr->accum_loss = 0.0;
    rc = 0;
out:
    fclose(f);
    if (rc != 0) lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
    return rc;
}
