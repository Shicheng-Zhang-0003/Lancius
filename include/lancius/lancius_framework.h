#ifndef LANCIUS_FRAMEWORK_H
#define LANCIUS_FRAMEWORK_H

#include "lancius/lancius_distributed.h"

/*
 * Lancius training framework: modules with named parameters and
 * buffers, state-dict serialization, stateful optimizers with
 * parameter groups, LR schedulers, EMA, a streaming/shuffled
 * dataset engine over row corpora, a callback-driven trainer loop,
 * and one universal checkpoint format (weights + optimizer +
 * scheduler + RNG + EMA).
 *
 * Ownership contract:
 *  - A module owns its parameter/buffer arrays and children.
 *    lancius_module_destroy frees the whole tree.
 *  - An optimizer borrows parameter pointers from a module; destroy
 *    the optimizer before the module.
 *  - A trainer borrows module/optimizer/scheduler/ema; destroying
 *    the trainer does NOT destroy the module (caller owns it).
 *  - All data is FP64 (the framework's training precision, matching
 *    lancius_train.h). Errors set the thread-local lancius error and
 *    return NULL/-1 — never abort, never silent partial state.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------- deterministic RNG (xorshift64*) ---------------- */
typedef struct {
    uint64_t state;
    double spare;
    int has_spare;
} lancius_rng_t;

void lancius_rng_seed(lancius_rng_t* rng, uint64_t seed);
uint64_t lancius_rng_u64(lancius_rng_t* rng);
double lancius_rng_uniform(lancius_rng_t* rng);          /* [0,1) */
double lancius_rng_gauss(lancius_rng_t* rng);            /* N(0,1) */
void lancius_rng_fill_gauss(lancius_rng_t* rng, double* out, size_t n, double scale);

/* ---------------- modules / parameters ---------------- */
typedef struct lancius_param {
    char* name;          /* owned, unqualified within its module */
    double* data;        /* owned (borrowed when tied) */
    double* grad;        /* owned (borrowed when tied) */
    size_t n;
    int trainable;
    int group;           /* optimizer group hint (advisory, default 0) */
    int tied;            /* shares another param's data/grad: never updated twice */
} lancius_param_t;

typedef struct lancius_buffer {
    char* name;          /* owned */
    double* data;        /* owned */
    size_t n;
} lancius_buffer_t;

typedef struct lancius_module {
    char* name;          /* owned */
    lancius_param_t* params;
    size_t nparams, params_cap;
    lancius_buffer_t* buffers;
    size_t nbuffers, buffers_cap;
    struct lancius_module** children;
    size_t nchildren, children_cap;
} lancius_module_t;

lancius_module_t* lancius_module_create(const char* name);
void lancius_module_destroy(lancius_module_t* mod);
/* Takes ownership of child. Returns child or NULL on error. */
lancius_module_t* lancius_module_add_child(lancius_module_t* parent, lancius_module_t* child);
/* Allocates zeroed data+grad (n elements). Returns the param or NULL. */
lancius_param_t* lancius_module_add_param(lancius_module_t* mod, const char* name, size_t n, int trainable);
/*
 * Weight tying: registers `name` as a non-trainable alias of `shared`'s
 * data/grad. The alias is skipped by zeroing/scaling/optimizer/state-dict
 * passes (the owner is the single source of truth); when a graph uses both
 * names, accumulate their grads with lancius_param_accumulate_grad instead
 * of overwriting.
 */
lancius_param_t* lancius_module_add_tied_param(lancius_module_t* mod, const char* name, lancius_param_t* shared);
/* p->grad[i] += src[i] (the tied-parameter gradient path). */
void lancius_param_accumulate_grad(lancius_param_t* p, const double* src, size_t n);
/* Allocates a zeroed non-trainable buffer. Returns its data or NULL. */
double* lancius_module_add_buffer(lancius_module_t* mod, const char* name, size_t n);
/* Find by qualified name "child/sub/param" (root module name excluded). */
lancius_param_t* lancius_module_find_param(lancius_module_t* mod, const char* qualified_name);
double* lancius_module_find_buffer(lancius_module_t* mod, const char* qualified_name);
void lancius_module_zero_grad(lancius_module_t* mod);
size_t lancius_module_num_params(const lancius_module_t* mod);        /* trainable element count */
size_t lancius_module_num_tensors(const lancius_module_t* mod);       /* trainable tensor count */
/* Xavier/Glorot uniform fill for one param: bound = gain*sqrt(6/(fan_in+fan_out)). */
void lancius_param_fill_xavier(lancius_rng_t* rng, lancius_param_t* p, size_t fan_in, size_t fan_out, double gain);
/* Fill every trainable param with gauss*scale (deterministic given rng). */
void lancius_module_init_gauss(lancius_module_t* mod, lancius_rng_t* rng, double scale);

/* State dict: all params (trainable or not) + buffers, qualified names.
 * Returns 0 on success, -1 on error (see lancius_get_error). */
int lancius_state_dict_save(const lancius_module_t* mod, const char* path);
int lancius_state_dict_load(lancius_module_t* mod, const char* path, int strict);

/* ---------------- optimizers ---------------- */
typedef enum {
    LANC_OPT_SGD = 0,
    LANC_OPT_SGDM = 1,
    LANC_OPT_ADAM = 2,
    LANC_OPT_ADAMW = 3
} lancius_opt_kind_t;

typedef struct {
    lancius_param_t** params;   /* borrowed pointers (copied array) */
    size_t nparams;
    double lr_ratio;            /* group lr = base_lr * lr_ratio */
    double wd;                  /* decoupled decay (pre-shrink) */
    double momentum;            /* SGDM */
    double b1, b2, eps;         /* Adam/AdamW */
    long step;
    size_t total_n;
    double* m;                  /* owned state (SGDM/Adam/AdamW) */
    double* v;                  /* owned state (Adam/AdamW), NULL for SGD/SGDM */
    /* ZeRO-1 sharding (see lancius_optimizer_shard_group). */
    int sharded;
    size_t shard_world;
    lancius_param_t** shard_all; /* every param of the original group */
    size_t shard_all_n;
    size_t* shard_owner;         /* [shard_all_n]: rank owning each param */
} lancius_param_group_t;

typedef struct lancius_optimizer {
    lancius_opt_kind_t kind;
    lancius_param_group_t* groups;
    size_t ngroups, groups_cap;
    long step;                  /* global step count (info) */
    lancius_dist* dist;         /* set by lancius_optimizer_set_distributed */
} lancius_optimizer_t;

lancius_optimizer_t* lancius_optimizer_create(lancius_opt_kind_t kind);
void lancius_optimizer_destroy(lancius_optimizer_t* opt);
/* lr_ratio/wd are group settings; momentum/betas/eps default to
 * 0.9 / 0.9 / 0.999 / 1e-8 unless set afterwards via the group struct. */
/*
 * ZeRO-1 optimizer-state sharding: after the gradients are averaged, each rank
 * keeps only its slice of the group (params are partitioned by index modulo
 * world size), so the m/v state is 1/world of the full size. lancius_optimizer_step
 * updates the slice and lancius_optimizer_gather_params broadcasts the updated
 * values, so every rank ends with the full model again. The group's pointer
 * list of all params is kept for the gather; only optimizer state is sharded.
 * With tr->dist set the trainer performs the gather after the step.
 */
int lancius_optimizer_shard_group(lancius_optimizer_t* opt, size_t group, lancius_dist* dist);
int lancius_optimizer_gather_params(lancius_optimizer_t* opt, lancius_dist* dist);
/* Make the trainer gather after each optimizer step (needs tr->dist). */
int lancius_optimizer_set_distributed(lancius_optimizer_t* opt, lancius_dist* dist);

int lancius_optimizer_add_group(lancius_optimizer_t* opt, lancius_param_t* const* params,
                                size_t nparams, double lr_ratio, double wd);
/* One step over all groups at base_lr (per-group lr = base_lr*lr_ratio).
 * Gradients are read from each param's .grad array. */
void lancius_optimizer_step(lancius_optimizer_t* opt, double base_lr);
void lancius_optimizer_zero_state(lancius_optimizer_t* opt);

/* ---------------- LR schedulers ---------------- */
typedef enum {
    LANC_SCHED_CONST = 0,
    LANC_SCHED_LINEAR = 1,
    LANC_SCHED_COSINE = 2,
    LANC_SCHED_WARMUP_COSINE = 3,
    LANC_SCHED_EXPONENTIAL = 4,
    LANC_SCHED_MULTISTEP = 5,
    LANC_SCHED_ONE_CYCLE = 6
} lancius_sched_kind_t;

typedef struct lancius_scheduler {
    lancius_sched_kind_t kind;
    double base_lr;
    double min_lr;
    double gamma;               /* exponential / multistep decay */
    double div_factor;          /* one-cycle: initial = base/div_factor */
    double final_div_factor;    /* one-cycle: final = initial/final_div_factor */
    long step;
    long total;                 /* total steps (0 = unbounded for const/exp) */
    long warmup;                /* warmup steps */
    long milestones[16];
    int nmilestones;
} lancius_scheduler_t;

lancius_scheduler_t* lancius_scheduler_create(lancius_sched_kind_t kind, double base_lr,
                                              double min_lr, long total_steps);
void lancius_scheduler_destroy(lancius_scheduler_t* s);
void lancius_scheduler_set_warmup(lancius_scheduler_t* s, long warmup_steps);
void lancius_scheduler_set_gamma(lancius_scheduler_t* s, double gamma);
int lancius_scheduler_add_milestone(lancius_scheduler_t* s, long step);
void lancius_scheduler_set_onecycle(lancius_scheduler_t* s, double div_factor, double final_div_factor);
double lancius_scheduler_lr(const lancius_scheduler_t* s);
void lancius_scheduler_step(lancius_scheduler_t* s);
void lancius_scheduler_reset(lancius_scheduler_t* s);

/* ---------------- EMA ---------------- */
typedef struct lancius_ema {
    double decay;
    double** shadows;           /* parallel to flattened trainable params */
    double** backups;           /* filled by lancius_ema_apply */
    size_t nparams;
    int applied;
} lancius_ema_t;

/* Module structure must be final before creating the EMA. */
lancius_ema_t* lancius_ema_create(const lancius_module_t* mod, double decay);
void lancius_ema_destroy(lancius_ema_t* ema);
void lancius_ema_update(lancius_ema_t* ema, const lancius_module_t* mod);
int lancius_ema_apply(lancius_ema_t* ema, lancius_module_t* mod);   /* params <- shadows */
void lancius_ema_restore(lancius_ema_t* ema, lancius_module_t* mod); /* params <- backups */

/* ---------------- dataset engine ---------------- */
typedef struct lancius_dataset {
    int fd;
    const void* base;           /* mmap base or owned malloc copy */
    size_t map_len;
    size_t row_bytes;
    size_t nrows;
    int is_mmap;
    void* owned;                /* malloc copy when not mmap */
} lancius_dataset_t;

/* Memory-map a raw row file (row_bytes per row) read-only; falls back
 * to a heap copy when mmap is unavailable. */
/*
 * Sequence packing for variable-length corpora: concatenate sequences into
 * fixed `row_len` windows. Each source sequence gets its own segment id
 * (starting at 1); unused tail positions are filled with `pad` and segment 0.
 * out_rows is [max_rows, row_len], out_lens [max_rows], out_seg
 * [max_rows, row_len]. Returns the number of rows written, or -1 (a sequence
 * longer than row_len, or more sequences than max_rows can hold).
 */
int lancius_pack_sequences(const uint32_t* seqs, const size_t* lens, size_t n,
                           uint32_t pad, size_t row_len,
                           uint32_t* out_rows, size_t* out_lens,
                           uint32_t* out_seg, size_t max_rows);

/*
 * Block-diagonal causal mask for a packed row: mask[t,u] = 0 iff u <= t and
 * seg[u] == seg[t] != 0, else neg_inf. Padding rows (seg 0) are fully masked,
 * which the attention op maps to zeros.
 */
int lancius_pack_mask(const uint32_t* seg, size_t row_len, double* mask, double neg_inf);

lancius_dataset_t* lancius_dataset_open(const char* path, size_t row_bytes);
/* Wrap existing memory (not owned, not copied). */
lancius_dataset_t* lancius_dataset_wrap(const void* rows, size_t nrows, size_t row_bytes);
void lancius_dataset_close(lancius_dataset_t* ds);

/* Per-row transform applied while gathering (e.g. decoding, augmentation).
 * Return 0 to keep the row, nonzero to fail the epoch with an error. */
typedef int (*lancius_row_transform_fn)(void* ctx, void* row, size_t row_bytes);

typedef struct lancius_data_iter {
    const lancius_dataset_t* ds;
    size_t* order;              /* permutation when shuffling, else NULL */
    size_t pos;
    size_t batch;
    int shuffle;
    int drop_last;
    uint64_t seed;
    long epoch;
    void* buffer;               /* gathered batch rows (owned) */
    const void* batch_ptr;      /* == buffer when nrows>0 */
    size_t batch_n;
    lancius_row_transform_fn transform;
    void* transform_ctx;
    /* Optional one-batch lookahead on a worker thread. */
    int prefetch;
    void* buffer_alt;
    void* worker;               /* pthread_t storage, opaque to callers */
    void* mu;
    void* cond;
    int worker_started;
    int stop;
    int fetch_request;
    int pending_ready;
    int pending_n;
    int epoch_done;
    int worker_error;
} lancius_data_iter_t;

lancius_data_iter_t* lancius_data_iter_create(const lancius_dataset_t* ds, size_t batch,
                                              int shuffle, uint64_t seed, int drop_last);
void lancius_data_iter_destroy(lancius_data_iter_t* it);
/* Start a fresh epoch (reshuffles deterministically from seed+epoch). */
void lancius_data_iter_reset_epoch(lancius_data_iter_t* it);
/* Returns 1 when a batch is ready in it->batch_ptr/it->batch_n, 0 at epoch end. */
int lancius_data_iter_next(lancius_data_iter_t* it);
/* Apply fn to every gathered row (before the batch is returned). */
void lancius_data_iter_set_transform(lancius_data_iter_t* it,
                                     lancius_row_transform_fn fn, void* ctx);
/*
 * Enable a one-batch lookahead: a worker thread gathers (and transforms) the
 * next batch while the trainer consumes the current one. next() keeps its
 * contract; errors from the worker surface as a 0 return with a
 * thread-local error. Call before the epoch loop; reset_epoch and destroy
 * stop the worker safely.
 */
int lancius_data_iter_enable_prefetch(lancius_data_iter_t* it);

/* ---------------- trainer ---------------- */
typedef struct lancius_trainer lancius_trainer_t;
struct lancius_trainer {
    lancius_module_t* module;         /* borrowed */
    lancius_optimizer_t* opt;         /* borrowed (may be NULL) */
    lancius_scheduler_t* sched;       /* borrowed (may be NULL) */
    lancius_ema_t* ema;               /* borrowed (may be NULL) */
    lancius_rng_t rng;
    long step;
    double clip;                      /* global-norm clip, <=0 disables */
    int accum_steps;                  /* gradient accumulation window (>=1) */
    int accum_count;
    double accum_loss;
    /* User step: run forward+backward for one batch, fill each used
     * param's .grad, return 0 and *loss_out, or nonzero on error. */
    int (*step_fn)(void* ctx, const void* batch_rows, size_t nrows,
                   lancius_trainer_t* tr, double* loss_out);
    void* step_ctx;
    void (*log_fn)(void* ctx, long step, double loss, double lr);
    void* log_ctx;
    long log_every;
    lancius_dist* dist;               /* borrowed (may be NULL): average grads */
};

lancius_trainer_t* lancius_trainer_create(lancius_module_t* module);
void lancius_trainer_destroy(lancius_trainer_t* tr);  /* does not free module/opt/sched/ema */
/* Data parallel: gradients are all-reduced (mean) across the ring after the
   accumulation window and before clipping/optimizer step. */
void lancius_trainer_set_distributed(lancius_trainer_t* tr, lancius_dist* dist);
/* Scale every param grad by f (used internally for accumulation). */
void lancius_module_scale_grads(lancius_module_t* mod, double f);
/* One micro-batch: zero-on-window-start, step_fn, accumulate; when the
 * window completes: scale, clip, schedule, optimize, EMA, log.
 * Returns 0 ok, -1 on error. *loss_out gets the window-mean loss when
 * a step was taken, else the micro-batch loss. */
int lancius_trainer_step_on_batch(lancius_trainer_t* tr, const void* batch_rows, size_t nrows, double* loss_out);
/* Run epochs over an iterator. Returns total optimizer steps taken or -1. */
long lancius_trainer_run(lancius_trainer_t* tr, lancius_data_iter_t* it, long epochs);
/* Universal checkpoint: module state + optimizer state + scheduler
 * state + EMA shadows + RNG + step. Load requires the same module
 * structure (and same optimizer group shapes) as at save time.
 * Returns 0 on success, -1 on error. */
int lancius_trainer_checkpoint_save(const lancius_trainer_t* tr, const char* path);
int lancius_trainer_checkpoint_load(lancius_trainer_t* tr, const char* path);

#ifdef __cplusplus
}
#endif
#endif /* LANCIUS_FRAMEWORK_H */
