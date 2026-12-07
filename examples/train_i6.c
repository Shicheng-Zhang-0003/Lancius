/* Lancius I6 trainer -- flagship verifier lineage (I1 -> I2 -> I3 -> I6).
 *
 * Target: MAE(level) < 1e-3 and MSE(level) < 1e-3 on algorithm-held-out
 * overall and per-step rows from the 150-algorithm verifier corpus.
 *
 * Architecture: 65 -> H1 -> H2 -> 5 (tanh/tanh), default H1=128 H2=64.
 * A compact trunk makes algorithm-held-out experiments fast and repeatable.
 *
 * Loss: framework's fused softmax cross-entropy (lancius_cross_entropy),
 * exact VJP ((sum(y)*softmax)-y)/R, on ORDINAL-SMEARED targets
 * (--label-smear eps, default 0.2): mass eps is shared with the adjacent
 * level(s), reflecting that the 5 veracity levels are ordinal and the
 * served fluid verdict is E[level].  Smearing also gives soft targets a
 * finite optimum, bounding logit growth on this separable corpus.
 * Batch targets are scaled by BATCH/rows for real rows and exactly 0 for
 * padded rows, so the graph objective is the plain mean CE over real
 * rows -- LR and clip units are therefore BATCH-INVARIANT (scripts
 * written for the old 1/rows convention need lr/256 at batch 256).
 *
 * Initialization: fresh Glorot weights. --init-from is rejected because I6's
 * sparse semantic input schema and train-only normalizer are incompatible
 * with the legacy I3 feature contract.
 *
 * Hard negative mining (OPT-IN, default off): after each epoch the model
 * is run over the full train corpus; rows it gets wrong (argmax wrong OR
 * fluid error > 0.5 vs the true level) are oversampled into the next
 * epoch's index pool at --hard-negative-frac, cycling through a shuffled
 * wrong-list (bounded duplication).  Mining shifts the training prior
 * with no importance correction -- enable deliberately, not by default.
 *
 * LR schedule: warmup + cosine via lancius_lr_warmup_cosine
 *   (--warmup-frac 0 --lr-min 1 for constant LR).
 *
 * Checkpoint/resume: best.bin (selection lexicographic: worst-split
 * normalized validation MAE, then MSE), last.bin each epoch.  --resume
 * restores weights, momentum, mu/sd, rng, step and calibration metadata
 * BEFORE normalization is applied, so resumed data is transformed with
 * the checkpoint's own stats.  --reset-step restarts step/best counters
 * (fine-tune); --ignore-momentum zeroes momentum after load.
 * Checkpoint files append a trailer (calibration scale, secondary
 * selection score, schedule total); legacy trailer-less files load with
 * scale=1 (their weights were already folded).
 *
 * Calibration: a single logit scale (grid search incl. <1 on validation)
 * is stored in checkpoint metadata and applied at EXPORT time only;
 * checkpoints always hold the uncalibrated trained weights.
 *
 * Export contract: the .lancius graph expects PINNED-NORMALIZED inputs
 * ((x-mu)/sd clamped to +-8 with the corpus mu_sd.txt stats, the same
 * stats passed via --mu-sd in production).  The graph does not embed
 * normalization; coord 58 family id is a numeric scalar input.
 * --verify-lancius round-trip (relative diff must be ~1e-15).
 *
 * USAGE
 *   train_i6 <dir> [H1 H2 EPOCHS BATCH]
 *        [--seed N] [--lr L] [--lr-min frac] [--wd f] [--mom f] [--clip f]
 *        [--warmup-frac f] [--eval-frac f] [--pos-repeat n]
 *        [--init-from PATH] [--mu-sd PATH]
 *        [--export-lancius PATH] [--lancius-rows N] [--verify-lancius]
 *        [--resume PATH] [--save-dir D]
 *        [--hard-negative-frac f] [--hard-negative-start EPOCH]
 *
 * Data layout: corpus.hdr + {train,val,test}.{X,L,S,A}.bin (I3 format,
 * FEAT=65 NCLASS=5). Produced by generation_1/I6/gen_data_i6.py or reused
 * from generation_1/I3/corpus.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include <limits.h>
#include <sys/stat.h>
#include <omp.h>

#include <lancius.h>
#include <lancius/lancius_autodiff.h>
#include <lancius/lancius_train.h>
#include "avx_dot.h"

#define CKPT_MAGIC 0x49364334u /* "I6C4": sparse semantic input schema */
#define PI_2 3.14159265358979323846
#define NCMAX 8

static void die(const char* m){ fprintf(stderr, "FATAL: %s\n", m); exit(2); }
static void die2(const char* m, const char* w){
    fprintf(stderr, "FATAL: %s (%s)\n", m, w); exit(2);
}
static void* xcalloc(size_t n, size_t sz, const char* what){
    void* p = calloc(n ? n : 1, sz);
    if (!p) { fprintf(stderr, "FATAL: oom %s\n", what); exit(2); }
    return p;
}

/* ---- deterministic RNG (xorshift64*), state is checkpointed ---- */
static uint64_t rng_state;
static double u01(void){
    rng_state = rng_state*6364136223846793007ULL + 1442695040888963407ULL;
    uint64_t z = rng_state;
    z ^= z>>12; z ^= z<<25; z ^= z>>27; z *= 0x2545F4914F6CDD1DULL;
    rng_state = z;
    return (double)(z>>11)/9007199254740992.0;
}
static double gauss_(void){
    double u1 = u01(); if (u1 < 1e-300) u1 = 1e-300;
    double u2 = u01();
    return sqrt(-2.0*log(u1))*cos(2.0*PI_2*u2);
}
/* Seed the RNG.  AUDIT FIX: train_i6 previously never applied --seed
 * (rng_state stayed at its zero-initialized static value), so every fresh
 * run produced identical initialization/shuffles regardless of --seed.
 * Sibling trainers (i3/i4/i5/verifier) all seed via rseed(). */
static void rseed(uint64_t s){ rng_state = s*6364136223846793005ULL + 1442695040888963407ULL; }

/* ---- configuration (compact trunk, algorithm-held-out CE training) ---- */
static size_t FEAT = 65, NCLASS = 5, H1 = 128, H2 = 64, BATCH = 256;
/* I6 coordinate 57 is the binary any_wrong predicate. */
static double LR = 3.125e-6, LR_MIN_FRAC = 0.01, MOM = 0.9, WD = 1e-4;
/* LR is in mean-CE units (batch-invariant): 3.125e-6 == the historical
 * 0.0008 at the old 1/rows scaling with the default batch 256. */
static double CLIP = 5.0, WARMUP_FRAC = 0.03, VALFRAC = 0.15;
static double LABEL_SMEAR = 0.2;   /* ordinal neighbor mass (see header) */
static double EVAL_FRAC = 0.5;     /* mid-epoch validation cadence */
static int RESET_STEP = 0;         /* --reset-step: fresh counters on resume */
static int IGNORE_MOMENTUM = 0;    /* --ignore-momentum: zero momentum on resume */
static int    EPOCHS = 20;
static unsigned SEED = 20261026u;
static size_t g_step = 0;

/* Hard negative mining */
static double HARD_NEG_FRAC = 0.0;   /* opt-in mining (prior shift: see header) */
static int    HARD_NEG_START = 2;    /* begin mining after this epoch (1-based) */

/* Sampling repeats.  The corpus is about 18% overall verdict rows and 82%
 * step rows; the verdict is the target, so the overall rows are repeated.
 * Class 1 no longer needs the old 20x repeat: that compensated for the
 * 1-step label ambiguity, which the cleaned corpus removes. */
static size_t POS_REPEAT = 1;
static size_t OVERALL_REPEAT = 4;

/* Early stopping */
static int    EARLY_STOP_PATIENCE = 0;   /* 0 = disabled */
static double EARLY_STOP_MIN_DELTA = 1e-7;

static const double LEVEL[NCMAX] = {-1.0, -0.5, 0.0, 0.5, 1.0, 0, 0, 0};

/* ---- corpus ---- */
typedef struct { size_t n; double* X; int* L; int* S; int* A; } corpus;

static long fsize(const char* p){
    struct stat st; return stat(p, &st) == 0 ? (long)st.st_size : -1;
}

/* corpus.hdr: "KEY value" lines (FEAT, NCLASS, NTRAIN, NVAL, NTEST). */
static void read_hdr(const char* dir, size_t *feat, size_t *nclass,
                     size_t *ntrain, size_t *nval, size_t *ntest){
    char p[512]; snprintf(p, sizeof p, "%s/corpus.hdr", dir);
    FILE* f = fopen(p, "r");
    if (!f) die2("corpus.hdr missing (run gen_data_i6.py or point at I3 corpus)", p);
    char line[128]; int seen = 0;
    while (fgets(line, sizeof line, f)) {
        char k[64]; long v;
        if (sscanf(line, "%63s %ld", k, &v) != 2) continue;
        if (v < 0) die2("corpus.hdr has a negative count", line);
        if      (!strcmp(k, "FEAT"))   { *feat = (size_t)v;   seen |= 1; }
        else if (!strcmp(k, "NCLASS")) { *nclass = (size_t)v; seen |= 2; }
        else if (!strcmp(k, "NTRAIN")) { *ntrain = (size_t)v; seen |= 4; }
        else if (!strcmp(k, "NVAL"))   { *nval = (size_t)v;   seen |= 8; }
        else if (!strcmp(k, "NTEST"))  { *ntest = (size_t)v;  seen |= 16; }
    }
    fclose(f);
    /* Required: FEAT|NCLASS|NTRAIN|NTEST = 23; optional NVAL adds 8 -> 31. */
    if ((seen & 23) != 23) die2("corpus.hdr incomplete (need FEAT NCLASS NTRAIN [NVAL] NTEST)", p);
    if (!(seen & 8)) { /* no NVAL: split from train using VALFRAC */
        *nval = (size_t)((double)*ntrain * VALFRAC);
        if (*nval < 1) *nval = 1;
    }
}

static void* read_bin(const char* p, size_t expect_bytes, const char* what){
    long by = fsize(p);
    if (by < 0) die2("cannot stat", p);
    if ((size_t)by != expect_bytes) {
        fprintf(stderr, "FATAL: %s is %ld bytes, header says %zu\n", p, by, expect_bytes);
        exit(2);
    }
    void* buf = xcalloc(expect_bytes ? expect_bytes : 1, 1, what);
    FILE* f = fopen(p, "rb");
    if (!f || fread(buf, 1, expect_bytes, f) != expect_bytes) die2("short read", p);
    fclose(f);
    return buf;
}

static corpus load(const char* dir, const char* split, size_t feat,
                   size_t n_expect, const char* tag){
    corpus c; memset(&c, 0, sizeof c);
    char p[512];
    snprintf(p, sizeof p, "%s/%s.X.bin", dir, split);
    c.n = n_expect;
    size_t xb = c.n*feat*sizeof(double);
    c.X = (double *)(void *)read_bin(p, xb, "X");
    /* Poison-row guard: NaN/Inf features kill training silently otherwise. */
    for (size_t i = 0; i < c.n*feat; i++)
        if (!isfinite(c.X[i])) {
            fprintf(stderr, "FATAL: non-finite feature in %s row %zu (idx %zu)\n",
                    p, i/feat, i); exit(2);
        }
    snprintf(p, sizeof p, "%s/%s.L.bin", dir, split);
    c.L = (int*)read_bin(p, c.n*sizeof(int), "L");
    snprintf(p, sizeof p, "%s/%s.S.bin", dir, split);
    c.S = (int*)read_bin(p, c.n*sizeof(int), "S");
    snprintf(p, sizeof p, "%s/%s.A.bin", dir, split);
    c.A = (int*)read_bin(p, c.n*sizeof(int), "A");
    for (size_t i = 0; i < c.n; i++) {
        if (c.L[i] < 0 || (size_t)c.L[i] >= NCLASS)
            { fprintf(stderr, "FATAL: label OOB in %s row %zu\n", tag, i); exit(2); }
        if (c.S[i] < 0)
            { fprintf(stderr, "FATAL: negative step index in %s row %zu\n", tag, i); exit(2); }
    }
    return c;
}

/* ---- model ---- */
typedef struct {
    double *W1,*b1,*W2,*b2,*W3,*b3;
    double *mW1,*mb1,*mW2,*mb2,*mW3,*mb3;   /* momentum (incl. biases) */
    double *gW1,*gb1,*gW2,*gb2,*gW3,*gb3;
    double *Xb,*Tb;                          /* bound batch buffers */
    double *W1T,*W2T,*W3T; int T_valid;      /* cached transposes (fwd_logits) */
} model;

static size_t nparams(void){
    return (size_t)FEAT*H1 + H1 + (size_t)H1*H2 + H2 + (size_t)H2*NCLASS + NCLASS;
}

static void minit(model* m){
    m->W1T=m->W2T=m->W3T=NULL; m->T_valid=0;  /* transpose cache */
    m->W1=(double *)(void *)xcalloc((size_t)FEAT*H1,8,"W1");  m->b1=(double *)(void *)xcalloc(H1,8,"b1");
    m->W2=(double *)(void *)xcalloc((size_t)H1*H2,8,"W2");    m->b2=(double *)(void *)xcalloc(H2,8,"b2");
    m->W3=(double *)(void *)xcalloc((size_t)H2*NCLASS,8,"W3");m->b3=(double *)(void *)xcalloc(NCLASS,8,"b3");
    m->mW1=(double *)(void *)xcalloc((size_t)FEAT*H1,8,"mW1");m->mb1=(double *)(void *)xcalloc(H1,8,"mb1");
    m->mW2=(double *)(void *)xcalloc((size_t)H1*H2,8,"mW2");  m->mb2=(double *)(void *)xcalloc(H2,8,"mb2");
    m->mW3=(double *)(void *)xcalloc((size_t)H2*NCLASS,8,"mW3");m->mb3=(double *)(void *)xcalloc(NCLASS,8,"mb3");
    m->gW1=(double *)(void *)xcalloc((size_t)FEAT*H1,8,"gW1");m->gb1=(double *)(void *)xcalloc(H1,8,"gb1");
    m->gW2=(double *)(void *)xcalloc((size_t)H1*H2,8,"gW2");  m->gb2=(double *)(void *)xcalloc(H2,8,"gb2");
    m->gW3=(double *)(void *)xcalloc((size_t)H2*NCLASS,8,"gW3");m->gb3=(double *)(void *)xcalloc(NCLASS,8,"gb3");
    m->Xb=(double *)(void *)xcalloc(BATCH*FEAT,8,"Xb");
    m->Tb=(double *)(void *)xcalloc(BATCH*NCLASS,8,"Tb");
    double s1=sqrt(2.0/((double)FEAT+(double)H1));
    double s2=sqrt(2.0/((double)H1+(double)H2));
    double s3=sqrt(2.0/((double)H2+(double)NCLASS));
    for(size_t i=0;i<(size_t)FEAT*H1;i++)     m->W1[i]=gauss_()*s1;
    for(size_t i=0;i<(size_t)H1*H2;i++)       m->W2[i]=gauss_()*s2;
    for(size_t i=0;i<(size_t)H2*NCLASS;i++)   m->W3[i]=gauss_()*s3;
}

static void mfree(model* m){
    free(m->W1);free(m->b1);free(m->W2);free(m->b2);free(m->W3);free(m->b3);
    free(m->mW1);free(m->mb1);free(m->mW2);free(m->mb2);free(m->mW3);free(m->mb3);
    free(m->gW1);free(m->gb1);free(m->gW2);free(m->gb2);free(m->gW3);free(m->gb3);
    free(m->Xb);free(m->Tb);
}

/* ---- persistent training graph (built once, buffers bound by pointer) ---- */
static lancius_arena* ARENA = NULL;
static lancius_graph* TG_FWD = NULL;
static lancius_training_graph* TG = NULL;
static lancius_schedule* BS = NULL;
static lancius_node *NX,*NW1,*NB1,*NW2,*NB2,*NW3,*NB3,*NT,*NLOSS;

static void tgraph_build(model* m){
    TG_FWD = lancius_graph_create(); if(!TG_FWD) die("graph");
    NX  = lancius_input(TG_FWD, BATCH, FEAT);
    NW1 = lancius_input(TG_FWD, FEAT, H1);
    NB1 = lancius_input(TG_FWD, 1, H1);
    NW2 = lancius_input(TG_FWD, H1, H2);
    NB2 = lancius_input(TG_FWD, 1, H2);
    NW3 = lancius_input(TG_FWD, H2, NCLASS);
    NB3 = lancius_input(TG_FWD, 1, NCLASS);
    NT  = lancius_input(TG_FWD, BATCH, NCLASS);
    if(!NX||!NW1||!NB1||!NW2||!NB2||!NW3||!NB3||!NT) die("builders");
    lancius_node_bind_external(NX, m->Xb);
    lancius_node_bind_external(NW1, m->W1);
    lancius_node_bind_external(NB1, m->b1);
    lancius_node_bind_external(NW2, m->W2);
    lancius_node_bind_external(NB2, m->b2);
    lancius_node_bind_external(NW3, m->W3);
    lancius_node_bind_external(NB3, m->b3);
    lancius_node_bind_external(NT, m->Tb);
    lancius_node* h1=lancius_tanh(TG_FWD,lancius_add(TG_FWD,
        lancius_matmul(TG_FWD,NX,NW1),NB1));
    lancius_node* h2=lancius_tanh(TG_FWD,lancius_add(TG_FWD,
        lancius_matmul(TG_FWD,h1,NW2),NB2));
    lancius_node* z3=lancius_add(TG_FWD,lancius_matmul(TG_FWD,h2,NW3),NB3);
    /* Fused softmax cross-entropy (mean over rows), with exact target-sum VJP. */
    NLOSS=lancius_cross_entropy(TG_FWD,z3,NT);
    if(!h1||!h2||!z3||!NLOSS) die("loss");
    lancius_optimize_fusion(TG_FWD); /* fuse linear+act (clone decomposes) */
    TG = lancius_ir_autodiff(TG_FWD, NLOSS); if(!TG) die("autodiff");
    BS = lancius_ir_schedule(TG->graph);     if(!BS) die("bwd sched");
}

static void tgraph_free(void){
    if (BS) lancius_schedule_destroy(BS);
    if (TG) lancius_training_graph_destroy(TG);
    if (TG_FWD) lancius_graph_destroy(TG_FWD);
    BS = NULL; TG = NULL; TG_FWD = NULL;
}

/* grad tensor registry for global-norm clip + guards */
static double* GPTR[6]; static size_t GN[6];
static void grad_registry(model* m){
    GPTR[0]=m->gW1; GN[0]=(size_t)FEAT*H1;   GPTR[1]=m->gb1; GN[1]=H1;
    GPTR[2]=m->gW2; GN[2]=(size_t)H1*H2;     GPTR[3]=m->gb2; GN[3]=H2;
    GPTR[4]=m->gW3; GN[4]=(size_t)H2*NCLASS; GPTR[5]=m->gb3; GN[5]=NCLASS;
}

static double step_model(model* m){
    /* The fixed-size graph uses replayed tail rows with weighted targets, so
     * its mean loss and gradient equal the mean over the real tail rows. */
    lancius_arena_reset(ARENA);
    lancius_schedule_execute(BS, ARENA);
    if (lancius_get_error() != LANCIUS_ERROR_OK) {
        fprintf(stderr, "train step err=%s\n",
                lancius_error_string(lancius_get_error())); exit(2);
    }
    lancius_clear_error();
    /* Loss value is READ every step. */
    double loss = TG->loss_node->runtime_data[0];
    if (!isfinite(loss)) {
        fprintf(stderr, "FATAL: non-finite loss at step %zu\n", g_step);
        exit(2);
    }
#define HG(dst,node,cnt) do{ lancius_node* g_=TG->grad_nodes[(node)->id]; \
    if(!g_||!g_->runtime_data){ fprintf(stderr,"FATAL: missing grad\n"); exit(2);} \
    memcpy((dst),g_->runtime_data,(cnt)*sizeof(double)); }while(0)
    HG(m->gW1,NW1,(size_t)FEAT*H1); HG(m->gb1,NB1,H1);
    HG(m->gW2,NW2,(size_t)H1*H2);   HG(m->gb2,NB2,H2);
    HG(m->gW3,NW3,(size_t)H2*NCLASS); HG(m->gb3,NB3,NCLASS);
#undef HG
    for (int t = 0; t < 6; t++)
        for (size_t i = 0; i < GN[t]; i++)
            if (!isfinite(GPTR[t][i])) {
                fprintf(stderr, "FATAL: non-finite grad tensor %d at step %zu\n",
                        t, g_step); exit(2);
            }
    lancius_clip_global_norm(GPTR, GN, 6, CLIP);
    return loss;
}

/* SGDM via the oracle-verified library step (m = MOM*m + g; w -= lr*m),
 * with decoupled weight decay applied as a pre-shrink on weights only:
 * w = (1-lr*WD)*w - lr*m_new is exactly shrink-then-lib-step.  (AUDIT:
 * the trainer previously hand-rolled a duplicate optimizer; it now uses
 * lancius_sgdm_step so there is one tested implementation.) */
static void apply_step(model* m, double lr){
    m->T_valid = 0; /* weights are about to change */
#define UPD(W,M,G,N,WDV) do{ \
    if (WDV) { double s_ = 1.0 - lr*(WDV); \
      for(size_t i=0;i<(size_t)(N);i++) (W)[i]*=s_; } \
    lancius_sgdm_step((W),(M),(G),(size_t)(N),lr,MOM); }while(0)
    UPD(m->W1,m->mW1,m->gW1,(size_t)FEAT*H1,WD);
    UPD(m->b1,m->mb1,m->gb1,H1,0.0);
    UPD(m->W2,m->mW2,m->gW2,(size_t)H1*H2,WD);
    UPD(m->b2,m->mb2,m->gb2,H2,0.0);
    UPD(m->W3,m->mW3,m->gW3,(size_t)H2*NCLASS,WD);
    UPD(m->b3,m->mb3,m->gb3,NCLASS,0.0);
#undef UPD
    for (size_t i = 0; i < (size_t)FEAT*H1; i++)
        if (!isfinite(m->W1[i])) { fprintf(stderr,"FATAL: W1[%zu] diverged at step %zu\n",i,g_step); exit(2); }
    for (size_t i = 0; i < (size_t)H1*H2; i++)
        if (!isfinite(m->W2[i])) { fprintf(stderr,"FATAL: W2[%zu] diverged at step %zu\n",i,g_step); exit(2); }
    for (size_t i = 0; i < (size_t)H2*NCLASS; i++)
        if (!isfinite(m->W3[i])) { fprintf(stderr,"FATAL: W3[%zu] diverged at step %zu\n",i,g_step); exit(2); }
    /* Biases were previously unchecked (a NaN bias surfaced later as a
     * confusing non-finite-loss death). */
    for (size_t i = 0; i < H1; i++)
        if (!isfinite(m->b1[i])) { fprintf(stderr,"FATAL: b1[%zu] diverged at step %zu\n",i,g_step); exit(2); }
    for (size_t i = 0; i < H2; i++)
        if (!isfinite(m->b2[i])) { fprintf(stderr,"FATAL: b2[%zu] diverged at step %zu\n",i,g_step); exit(2); }
    for (size_t i = 0; i < NCLASS; i++)
        if (!isfinite(m->b3[i])) { fprintf(stderr,"FATAL: b3[%zu] diverged at step %zu\n",i,g_step); exit(2); }
}

/* ---- inference forward (OpenMP, deterministic per-row order) ----
 * Weights are transposed once per call (n>=4) so inner loops are
 * contiguous lancius_dot reductions instead of stride-H1 gathers. */
static void ensure_transposed(model* m){
    if (m->T_valid) return;
    free(m->W1T); free(m->W2T); free(m->W3T);
    m->W1T = lancius_transpose_T(m->W1, FEAT, H1);
    m->W2T = lancius_transpose_T(m->W2, H1, H2);
    m->W3T = lancius_transpose_T(m->W3, H2, NCLASS);
    m->T_valid = (m->W1T && m->W2T && m->W3T) ? 1 : 0;
    if (!m->T_valid) { free(m->W1T); free(m->W2T); free(m->W3T); m->W1T=m->W2T=m->W3T=NULL; }
}

static void fwd_logits(const model* m,const double* X,size_t n,double* z){
    double *W1T=NULL,*W2T=NULL,*W3T=NULL;
    if (n >= 4) {
        ensure_transposed((model*)m);
        W1T = m->W1T; W2T = m->W2T; W3T = m->W3T;
    }
    #pragma omp parallel
    {
        double* hid1=(double *)(void *)malloc(H1*sizeof(double));
        double* hid2=(double *)(void *)malloc(H2*sizeof(double));
        if(!hid1||!hid2) die("fwd tmp");
        #pragma omp for schedule(static)
        for(size_t i=0;i<n;i++){
            if (W1T) {
                for(size_t j=0;j<H1;j++)
                    hid1[j]=tanh(m->b1[j] + lancius_dot(X+i*FEAT, W1T+j*FEAT, FEAT));
                for(size_t j=0;j<H2;j++)
                    hid2[j]=tanh(m->b2[j] + lancius_dot(hid1, W2T+j*H1, H1));
                for(size_t c=0;c<NCLASS;c++)
                    z[i*NCLASS+c]=m->b3[c] + lancius_dot(hid2, W3T+c*H2, H2);
            } else {
                for(size_t j=0;j<H1;j++){
                    double s=m->b1[j];
                    for(size_t k=0;k<FEAT;k++) s+=X[i*FEAT+k]*m->W1[k*H1+j];
                    hid1[j]=tanh(s);
                }
                for(size_t j=0;j<H2;j++){
                    double s=m->b2[j];
                    for(size_t k=0;k<H1;k++) s+=hid1[k]*m->W2[k*H2+j];
                    hid2[j]=tanh(s);
                }
                for(size_t c=0;c<NCLASS;c++){
                    double s=m->b3[c];
                    for(size_t j=0;j<H2;j++) s+=hid2[j]*m->W3[j*NCLASS+c];
                    z[i*NCLASS+c]=s;
                }
            }
        }
        free(hid1); free(hid2);
    }
}

/* ---- metrics (overall rows vs per-step rows split by S>0) ---- */
typedef struct {
    size_t n, exact, within1;
    double mae, mse, macro_f1, kappa;
    long cm[NCMAX][NCMAX];
} met;

static void eval_split(met* mo, met* ms, const model* md,
                       const double* X, const int* L, const int* S, size_t n,
                       double logit_scale){
    if (!(logit_scale > 0.0) || !isfinite(logit_scale))
        die("logit scale must be finite and positive");
    double* z=(double *)(void *)malloc(n*NCLASS*sizeof(double));
    if(!z) die("eval z");
    fwd_logits(md,X,n,z);
    memset(mo,0,sizeof *mo); memset(ms,0,sizeof *ms);
    for(size_t i=0;i<n;i++){
        met* m = S[i]>0 ? ms : mo;
        int p=0;
        for(size_t c=1;c<NCLASS;c++) if(z[i*NCLASS+c]>z[i*NCLASS+p]) p=(int)c;
        int t=L[i];
        m->cm[t][p]++;
        if(p==t) m->exact++;
        if((int)p==t || (p>t? p-t : t-p)<=1) m->within1++;
        /* Match serving: continuous verdict is E[level | logits], not the
         * argmax class level. Use max-subtracted softmax for stability. */
        double mx = z[i*NCLASS] * logit_scale;
        for(size_t c=1;c<NCLASS;c++) {
            double scaled = z[i*NCLASS+c] * logit_scale;
            if (!isfinite(scaled)) { free(z); die("non-finite scaled logit"); }
            if(scaled>mx) mx=scaled;
        }
        double denom = 0.0, expected = 0.0;
        for(size_t c=0;c<NCLASS;c++) {
            double scaled = z[i*NCLASS+c] * logit_scale;
            if (!isfinite(scaled)) { free(z); die("non-finite scaled logit"); }
            double e = exp(scaled - mx);
            denom += e;
            expected += e * LEVEL[c];
        }
        if (!(denom > 0.0) || !isfinite(denom) || !isfinite(expected)) {
            free(z);
            die("non-finite softmax during continuous metric evaluation");
        }
        expected /= denom;
        if (expected < -1.0 + 1e-6) expected = -1.0 + 1e-6;
        if (expected >  1.0 - 1e-6) expected =  1.0 - 1e-6;
        double err = expected - LEVEL[t];
        m->mae += fabs(err);
        m->mse += err * err;
        m->n++;
    }
    for (int which = 0; which < 2; which++){
        met* m = which ? ms : mo;
        if (!m->n) continue;
        m->mae /= (double)m->n;
        m->mse /= (double)m->n;
        double f1=0;
        for(size_t c=0;c<NCLASS;c++){
            double tp=m->cm[c][c], fp=0, fn=0;
            for(size_t r=0;r<NCLASS;r++){ if((int)r!=(int)c){ fp+=m->cm[r][c]; fn+=m->cm[c][r]; } }
            double pr=(tp+fp>0)?tp/(tp+fp):0.0, rc=(tp+fn>0)?tp/(tp+fn):0.0;
            f1 += (pr+rc>0)? 2*pr*rc/(pr+rc):0.0;
        }
        m->macro_f1=f1/(double)NCLASS;
        double po=(double)m->exact/(double)m->n, pe=0;
        for(size_t c=0;c<NCLASS;c++){
            double true_count=0, pred_count=0;
            for(size_t r=0;r<NCLASS;r++) {
                true_count += m->cm[c][r];
                pred_count += m->cm[r][c];
            }
            pe += (true_count/(double)m->n)*(pred_count/(double)m->n);
        }
        m->kappa = (pe<1.0)? (po-pe)/(1.0-pe) : 0.0;
    }
    free(z);
}

/* Lexicographic validation score: primary = worst-split normalized MAE,
 * secondary = worst-split normalized MSE (both /1e-3 target).  Replaces
 * the previous max(MAE,MSE) which mixed units. */
static void val_scores(const model* md, const corpus* va_corpus,
                       double* prim, double* sec, met* mo_out, met* ms_out){
    met mo, ms;
    eval_split(&mo, &ms, md, va_corpus->X, va_corpus->L, va_corpus->S,
               va_corpus->n, 1.0);
    double p = 0.0, s = 0.0; int terms = 0;
    if (mo.n) { if (mo.mae > p) p = mo.mae; if (mo.mse > s) s = mo.mse; terms++; }
    if (ms.n) { if (ms.mae > p) p = ms.mae; if (ms.mse > s) s = ms.mse; terms++; }
    if (!terms) die("validation split has no rows");
    *prim = p / 1e-3;
    *sec = s / 1e-3;
    if (mo_out) *mo_out = mo;
    if (ms_out) *ms_out = ms;
}

static int score_improved(double prim, double sec,
                          double best_prim, double best_sec){
    if (prim < best_prim - EARLY_STOP_MIN_DELTA) return 1;
    if (prim <= best_prim + EARLY_STOP_MIN_DELTA &&
        sec < best_sec - EARLY_STOP_MIN_DELTA) return 1;
    return 0;
}

/* ---- checkpoint / resume ----
 * Layout: magic, dims[5], step, best_score, rng, mu, sd, weights,
 * momentum, then TRAILER {calib_scale f64, best_secondary f64,
 * schedule_total i64}.  Trailer-less legacy files load with
 * scale=1/secondary=INF/total=0 (legacy weights were pre-folded). */
static int save_state(const char* path, const model* m, const double* mu,
                      const double* sd, long step, double best_score,
                      double calib_scale, double best_secondary,
                      long schedule_total){
    FILE* f=fopen(path,"wb"); if(!f) return -1;
    uint32_t magic=CKPT_MAGIC;
    size_t dims[5]={FEAT,NCLASS,H1,H2,BATCH};
    fwrite(&magic,sizeof magic,1,f);
    fwrite(dims,sizeof dims,1,f);
    fwrite(&step,sizeof step,1,f);
    fwrite(&best_score,sizeof best_score,1,f);
    fwrite(&rng_state,sizeof rng_state,1,f);
    fwrite(mu,sizeof(double),FEAT,f);
    fwrite(sd,sizeof(double),FEAT,f);
    fwrite(m->W1,8,(size_t)FEAT*H1,f);   fwrite(m->b1,8,H1,f);
    fwrite(m->W2,8,(size_t)H1*H2,f);     fwrite(m->b2,8,H2,f);
    fwrite(m->W3,8,(size_t)H2*NCLASS,f); fwrite(m->b3,8,NCLASS,f);
    fwrite(m->mW1,8,(size_t)FEAT*H1,f);  fwrite(m->mb1,8,H1,f);
    fwrite(m->mW2,8,(size_t)H1*H2,f);    fwrite(m->mb2,8,H2,f);
    fwrite(m->mW3,8,(size_t)H2*NCLASS,f);fwrite(m->mb3,8,NCLASS,f);
    fwrite(&calib_scale,sizeof calib_scale,1,f);
    fwrite(&best_secondary,sizeof best_secondary,1,f);
    fwrite(&schedule_total,sizeof schedule_total,1,f);
    int ok = ferror(f)==0;
    fclose(f);
    return ok ? 0 : -1;
}

static int load_state(const char* path, model* m, double* mu, double* sd,
                      long* step, double* best_score,
                      double* calib_scale, double* best_secondary,
                      long* schedule_total){
    FILE* f=fopen(path,"rb"); if(!f) return -1;
    uint32_t magic=0; size_t dims[5];
    if (fread(&magic,sizeof magic,1,f)!=1 || magic!=CKPT_MAGIC) { fclose(f); return -1; }
    if (fread(dims,sizeof dims,1,f)!=1) { fclose(f); return -1; }
    if (dims[0]!=FEAT||dims[1]!=NCLASS||dims[2]!=H1||dims[3]!=H2)
        { fprintf(stderr,"FATAL: checkpoint dims mismatch: ckpt FEAT=%zu NCLASS=%zu "
                          "H1=%zu H2=%zu BATCH=%zu vs requested FEAT=%zu NCLASS=%zu "
                          "H1=%zu H2=%zu BATCH=%zu\n",
                          dims[0],dims[1],dims[2],dims[3],dims[4],
                          FEAT,NCLASS,H1,H2,BATCH); exit(2); }
    /* BATCH is NOT part of weight identity (weights are batch-independent);
     * resuming at a different batch was previously rejected outright. */
    if (dims[4]!=BATCH)
        fprintf(stderr, "note: checkpoint BATCH=%zu, resuming with BATCH=%zu\n",
                dims[4], BATCH);
    long st; double bs; uint64_t rs;
    if (fread(&st,sizeof st,1,f)!=1 || fread(&bs,sizeof bs,1,f)!=1 ||
        fread(&rs,sizeof rs,1,f)!=1) { fclose(f); return -1; }
    if (fread(mu,8,FEAT,f)!=FEAT) { fclose(f); return -1; }
    if (fread(sd,8,FEAT,f)!=FEAT) { fclose(f); return -1; }
    if (fread(m->W1,8,(size_t)FEAT*H1,f)!=(size_t)FEAT*H1) { fclose(f); return -1; }
    if (fread(m->b1,8,H1,f)!=H1) { fclose(f); return -1; }
    if (fread(m->W2,8,(size_t)H1*H2,f)!=(size_t)H1*H2) { fclose(f); return -1; }
    if (fread(m->b2,8,H2,f)!=H2) { fclose(f); return -1; }
    if (fread(m->W3,8,(size_t)H2*NCLASS,f)!=(size_t)H2*NCLASS) { fclose(f); return -1; }
    if (fread(m->b3,8,NCLASS,f)!=NCLASS) { fclose(f); return -1; }
    if (fread(m->mW1,8,(size_t)FEAT*H1,f)!=(size_t)FEAT*H1) { fclose(f); return -1; }
    if (fread(m->mb1,8,H1,f)!=H1) { fclose(f); return -1; }
    if (fread(m->mW2,8,(size_t)H1*H2,f)!=(size_t)H1*H2) { fclose(f); return -1; }
    if (fread(m->mb2,8,H2,f)!=H2) { fclose(f); return -1; }
    if (fread(m->mW3,8,(size_t)H2*NCLASS,f)!=(size_t)H2*NCLASS) { fclose(f); return -1; }
    if (fread(m->mb3,8,NCLASS,f)!=NCLASS) { fclose(f); return -1; }
    /* Trailer (absent in legacy files -> defaults). */
    double cs = 1.0, b2 = INFINITY; long stot = 0;
    if (fread(&cs,sizeof cs,1,f)==1 && fread(&b2,sizeof b2,1,f)==1 &&
        fread(&stot,sizeof stot,1,f)==1) {
        /* present */
    } else { cs = 1.0; b2 = INFINITY; stot = 0; }
    fclose(f);
    g_step=(size_t)st; *step=st; *best_score=bs; rng_state=rs;
    m->T_valid=0;   /* weights replaced: cached transposes are stale */
    if (calib_scale) *calib_scale = cs;
    if (best_secondary) *best_secondary = b2;
    if (schedule_total) *schedule_total = stot;
    return 0;
}

/* ---- .lancius export (default rows=1) ----
 * Calibration scale is applied to COPIES of W3/b3 at export time only;
 * the checkpointed/trained weights stay uncalibrated. */
static int export_lancius(const model* m, const char* path, size_t rows,
                          double calib_scale) {
    if (rows < 1) rows = 1;
    lancius_graph* g = lancius_graph_create();
    if (!g) return -1;
    lancius_node* Xn  = lancius_input(g, rows, FEAT);
    lancius_node* W1n = lancius_input(g, FEAT, H1);
    lancius_node* b1n = lancius_input(g, 1, H1);
    lancius_node* W2n = lancius_input(g, H1, H2);
    lancius_node* b2n = lancius_input(g, 1, H2);
    lancius_node* W3n = lancius_input(g, H2, NCLASS);
    lancius_node* b3n = lancius_input(g, 1, NCLASS);
    if (!Xn||!W1n||!b1n||!W2n||!b2n||!W3n||!b3n) {
        fprintf(stderr, "export: node builder failed: %s\n",
                lancius_error_string(lancius_get_error()));
        lancius_graph_destroy(g); return -1;
    }
    lancius_node_bind_external(W1n, m->W1);
    lancius_node_bind_external(b1n, m->b1);
    lancius_node_bind_external(W2n, m->W2);
    lancius_node_bind_external(b2n, m->b2);
    double* W3s = NULL; double* b3s = NULL;
    const double* W3bind = m->W3; const double* b3bind = m->b3;
    if (calib_scale != 1.0) {
        W3s = (double *)(void *)malloc((size_t)H2*NCLASS*sizeof(double));
        b3s = (double *)(void *)malloc(NCLASS*sizeof(double));
        if (!W3s || !b3s) { fprintf(stderr, "export: oom scale copies\n");
            free(W3s); free(b3s); lancius_graph_destroy(g); return -1; }
        for (size_t i = 0; i < (size_t)H2*NCLASS; i++) W3s[i] = m->W3[i] * calib_scale;
        for (size_t i = 0; i < NCLASS; i++) b3s[i] = m->b3[i] * calib_scale;
        W3bind = W3s; b3bind = b3s;
    }
    lancius_node_bind_external(W3n, (double *)(void *)W3bind);
    lancius_node_bind_external(b3n, (double *)(void *)b3bind);
    lancius_node* h1 = lancius_tanh(g, lancius_add(g, lancius_matmul(g, Xn, W1n), b1n));
    lancius_node* h2 = lancius_tanh(g, lancius_add(g, lancius_matmul(g, h1, W2n), b2n));
    lancius_node* z3 = lancius_add(g, lancius_matmul(g, h2, W3n), b3n);
    if (!h1 || !h2 || !z3) {
        fprintf(stderr, "export: op builder failed: %s\n",
                lancius_error_string(lancius_get_error()));
        lancius_graph_destroy(g); return -1;
    }
    lancius_optimize_fusion(g);
    int rc = lancius_graph_save(g, path);
    if (rc != 0) fprintf(stderr, "lancius_graph_save failed: %s\n",
                         lancius_error_string(lancius_get_error()));
    free(W3s); free(b3s);
    lancius_graph_destroy(g);
    return rc;
}

static int verify_lancius(const char* path, const model* m,
                          const double* X, size_t n, double calib_scale) {
    lancius_graph* g = lancius_graph_load(path);
    if (!g) { fprintf(stderr, "load %s failed: %s\n", path,
                      lancius_error_string(lancius_get_error())); return -1; }
    lancius_node* Xn = NULL;
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* nd = g->nodes[i];
        if (nd && nd->op == LANCIUS_OP_INPUT && nd->ndim == 2 &&
            nd->shape[0] == n && nd->shape[1] == FEAT) {
            Xn = nd; break;
        }
    }
    if (!Xn) { fprintf(stderr, "no [%zu,%zu] INPUT in %s\n", n, FEAT, path);
               lancius_graph_destroy(g); return -1; }
    lancius_arena* ar = lancius_arena_create(256u*1024u*1024u);
    if (!ar) { lancius_graph_destroy(g); return -1; }
    lancius_node_bind_external(Xn, X);
    lancius_schedule* sch = lancius_ir_schedule(g);
    if (!sch) { lancius_arena_destroy(ar); lancius_graph_destroy(g); return -1; }
    lancius_schedule_execute(sch, ar);
    int err = (int)lancius_get_error();
    if (err != 0) {
        fprintf(stderr, "reloaded execute err=%s\n",
                lancius_error_string(lancius_get_error()));
        lancius_schedule_destroy(sch); lancius_arena_destroy(ar);
        lancius_graph_destroy(g); return -1;
    }
    lancius_node* out = NULL;
    for (uint32_t i = 0; i < g->node_count && !out; i++) {
        lancius_node* nd = g->nodes[i];
        if (!nd || !nd->runtime_data || nd->ndim != 2) continue;
        if (nd->op == LANCIUS_OP_INPUT || nd->op == LANCIUS_OP_CONST) continue;
        if (nd->shape[0] != n || nd->shape[1] != NCLASS) continue;
        int consumed = 0;
        for (uint32_t j = 0; j < g->node_count && !consumed; j++) {
            lancius_node* mm = g->nodes[j];
            if (!mm || !mm->inputs) continue;
            for (uint32_t c = 0; c < mm->input_count; c++)
                if (mm->inputs[c] == nd) { consumed = 1; break; }
        }
        if (!consumed) out = nd;
    }
    if (!out) { fprintf(stderr, "no unconsumed [n,%zu] node\n", NCLASS);
                lancius_schedule_destroy(sch); lancius_arena_destroy(ar);
                lancius_graph_destroy(g); return -1; }
    double worst = 0.0, worst_rel = 0.0;
    double* ref = (double *)(void *)malloc(n*NCLASS*sizeof(double));
    if (!ref) { lancius_schedule_destroy(sch); lancius_arena_destroy(ar);
                lancius_graph_destroy(g); return -1; }
    fwd_logits(m, X, n, ref);
    for (size_t i = 0; i < n*NCLASS; i++) {
        /* Exported last layer is scaled: ref logit scales by the same factor. */
        double r = ref[i] * calib_scale;
        double d = fabs(r - out->runtime_data[i]);
        double rel = d / (1.0 + fabs(r));
        if (d > worst) worst = d;
        if (rel > worst_rel) worst_rel = rel;
    }
    free(ref);
    lancius_schedule_destroy(sch);
    lancius_arena_destroy(ar);
    lancius_graph_destroy(g);
    /* Relative tolerance: with large (calibrated) logits an absolute
     * 1e-12 bound false-fails on summation-order noise alone. */
    printf("verify-lancius: max|diff| = %.3e maxrel = %.3e\n", worst, worst_rel);
    return (worst_rel > 1e-12) ? -1 : 0;
}

/* ---- affine feature normalization (train-fit or pinned stats) ---- */
static void zscore_fit(const corpus* tr, double* mu, double* sd){
    for(size_t k=0;k<FEAT;k++) mu[k]=0.0;
    for(size_t i=0;i<tr->n;i++)
        for(size_t k=0;k<FEAT;k++) mu[k]+=tr->X[i*FEAT+k];
    for(size_t k=0;k<FEAT;k++) mu[k]/=(double)tr->n;
    for(size_t k=0;k<FEAT;k++) sd[k]=0.0;
    for(size_t i=0;i<tr->n;i++)
        for(size_t k=0;k<FEAT;k++){ double d=tr->X[i*FEAT+k]-mu[k]; sd[k]+=d*d; }
    for(size_t k=0;k<FEAT;k++){ sd[k]=sqrt(sd[k]/(double)tr->n);
        if(!(sd[k]>1e-12)) sd[k]=1.0; }
}
static void zscore_apply(corpus* c, const double* mu, const double* sd){
    for(size_t i=0;i<c->n;i++)
        for(size_t k=0;k<FEAT;k++){
            double v=(c->X[i*FEAT+k]-mu[k])/sd[k];
            if(v>8.0) v=8.0;
            if(v<-8.0) v=-8.0;
            c->X[i*FEAT+k]=v;
        }
}

/* ---- Fisher-Yates shuffle ---- */
static void shuffle_idx(size_t* idx, size_t n){
    for(size_t i=n;i>1;i--){
        size_t j=(size_t)u01()*(double)i;
        size_t t=idx[i-1]; idx[i-1]=idx[j]; idx[j]=t;
    }
}

/* ---- hard negative mining: build next-epoch index pool with oversampled
 * misclassified rows ---- */
static void build_epoch_index(const model* m, const corpus* tr,
                              size_t* idx, size_t* nidx, int epoch){
    /* Start with all train rows, then repeat the verdict rows (and class 1
     * if a caller asks for it). */
    size_t q=0;
    for(size_t i=0;i<tr->n;i++) idx[q++]=i;
    for(size_t r=1;r<POS_REPEAT;r++)
        for(size_t i=0;i<tr->n;i++) if(tr->L[i]==1) idx[q++]=i;
    for(size_t r=1;r<OVERALL_REPEAT;r++)
        for(size_t i=0;i<tr->n;i++) if(tr->S[i]==0) idx[q++]=i;
    *nidx = q;

    if (epoch < HARD_NEG_START || HARD_NEG_FRAC <= 0.0) return;

    /* Evaluate on train to find misclassified rows. */
    size_t eval_n = tr->n;
    double* z=(double *)(void *)malloc(eval_n*NCLASS*sizeof(double));
    if(!z) die("hardneg z");
    fwd_logits(m, tr->X, eval_n, z);
    size_t nwrong=0;
    size_t* wrong=(size_t*)xcalloc(eval_n,sizeof(size_t),"wrong");
    for(size_t i=0;i<eval_n;i++){
        int p=0;
        double mx=z[i*NCLASS];
        for(size_t c=1;c<NCLASS;c++){ if(z[i*NCLASS+c]>z[i*NCLASS+p]) p=(int)c;
                                     if(z[i*NCLASS+c]>mx) mx=z[i*NCLASS+c]; }
        /* "Hard" under the DEPLOYED metric, not just argmax: fluid error
         * of the softmax expectation vs the true level. */
        double denom=0.0, expected=0.0;
        for(size_t c=0;c<NCLASS;c++){ double e=exp(z[i*NCLASS+c]-mx);
                                      denom+=e; expected+=e*LEVEL[c]; }
        double fluid = denom>0 ? expected/denom : 0.0;
        if (fluid < -1.0+1e-6) fluid = -1.0+1e-6;
        if (fluid >  1.0-1e-6) fluid =  1.0-1e-6;
        if (p != tr->L[i] || fabs(fluid - LEVEL[tr->L[i]]) > 0.5)
            wrong[nwrong++]=i;
    }
    free(z);

    if (nwrong == 0) { free(wrong); return; }

    /* The repeated verdict rows sit at the end of the base pool; shuffle so
     * the kept half is a random sample instead of the un-repeated prefix. */
    shuffle_idx(idx, q);
    shuffle_idx(wrong, nwrong);

    /* Replace HARD_NEG_FRAC of the pool with misclassified rows, cycling
     * through the shuffled wrong-list (bounded duplication per row)
     * instead of iid sampling with replacement (AUDIT). */
    size_t nreplace = (size_t)((double)q * HARD_NEG_FRAC);
    if (nreplace > q) nreplace = q;
    size_t keep = q - nreplace;
    /* The first `keep` shuffled entries stay; the tail becomes hard rows. */
    for(size_t i=0;i<nreplace;i++){
        idx[keep+i]=wrong[i % nwrong];
    }
    free(wrong);
}

/* ---- main ---- */
int main(int argc, char** argv){
    setvbuf(stdout, NULL, _IOLBF, 0);   /* line-buffer stdout so log file shows progress */
    const char* dir = NULL;
    const char* export_path = NULL;
    const char* resume_path = NULL;
    const char* init_from = NULL;
    const char* mu_sd_path = NULL;
    const char* save_dir = ".";
    int do_verify_rt = 0;
    int strict_targets = 0;
    size_t lancius_rows = 1;
    size_t hdr_feat=0, hdr_nclass=0;
    size_t ntrain=0, nval=0, ntest=0;
    int feat_cli=0, nclass_cli=0;

    int nposarg = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--seed") && i+1 < argc) SEED=(unsigned)strtoul(argv[++i],NULL,10);
        else if (!strcmp(argv[i], "--lr") && i+1 < argc) LR=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--lr-min") && i+1 < argc) LR_MIN_FRAC=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--wd") && i+1 < argc) WD=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--mom") && i+1 < argc) MOM=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--clip") && i+1 < argc) CLIP=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--warmup-frac") && i+1 < argc) WARMUP_FRAC=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--eval-frac") && i+1 < argc) EVAL_FRAC=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--label-smear") && i+1 < argc) LABEL_SMEAR=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--reset-step")) RESET_STEP=1;
        else if (!strcmp(argv[i], "--ignore-momentum")) IGNORE_MOMENTUM=1;
        else if (!strcmp(argv[i], "--pos-repeat") && i+1 < argc) POS_REPEAT=(size_t)strtoul(argv[++i],NULL,10);
        else if (!strcmp(argv[i], "--overall-repeat") && i+1 < argc) OVERALL_REPEAT=(size_t)strtoul(argv[++i],NULL,10);
        else if (!strcmp(argv[i], "--hard-negative-frac") && i+1 < argc) HARD_NEG_FRAC=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--hard-negative-start") && i+1 < argc) HARD_NEG_START=(int)strtol(argv[++i],NULL,10);
        else if (!strcmp(argv[i], "--early-stop-patience") && i+1 < argc) EARLY_STOP_PATIENCE=(int)strtol(argv[++i],NULL,10);
        else if (!strcmp(argv[i], "--early-stop-min-delta") && i+1 < argc) EARLY_STOP_MIN_DELTA=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--cores") && i+1 < argc) {
            int ncores = atoi(argv[++i]);
            if (ncores > 0) omp_set_num_threads(ncores);
        }
        else if (!strcmp(argv[i], "--export-lancius") && i+1 < argc) export_path=argv[++i];
        else if (!strcmp(argv[i], "--lancius-rows") && i+1 < argc) lancius_rows=(size_t)strtoul(argv[++i],NULL,10);
        else if (!strcmp(argv[i], "--verify-lancius")) do_verify_rt=1;
        else if (!strcmp(argv[i], "--strict-targets")) strict_targets=1;
        else if (!strcmp(argv[i], "--resume") && i+1 < argc) resume_path=argv[++i];
        else if (!strcmp(argv[i], "--init-from") && i+1 < argc) init_from=argv[++i];
        else if (!strcmp(argv[i], "--mu-sd") && i+1 < argc) mu_sd_path=argv[++i];
        else if (!strcmp(argv[i], "--save-dir") && i+1 < argc) save_dir=argv[++i];
        else if (!strcmp(argv[i], "--feat") && i+1 < argc) { FEAT=(size_t)strtoul(argv[++i],NULL,10); feat_cli=1; }
        else if (!strcmp(argv[i], "--nclass") && i+1 < argc) { NCLASS=(size_t)strtoul(argv[++i],NULL,10); nclass_cli=1; }
        else if (argv[i][0] != '-') {
            switch (nposarg++) {
                case 0: dir = argv[i]; break;
                case 1: H1=strtoul(argv[i],NULL,10); break;
                case 2: H2=strtoul(argv[i],NULL,10); break;
                case 3: EPOCHS=atoi(argv[i]); break;
                case 4: BATCH=strtoul(argv[i],NULL,10); break;
                default: fprintf(stderr,"too many positional args\n"); return 2;
            }
        }
    }
    if (POS_REPEAT < 1) POS_REPEAT = 1;
    if (OVERALL_REPEAT < 1) OVERALL_REPEAT = 1;
    if (!dir) {
        fprintf(stderr,
        "usage: train_i6 <dir> [H1 H2 EPOCHS BATCH]\n"
        "  [--seed N] [--lr L] [--lr-min frac] [--wd f] [--mom f] [--clip f]\n"
        "  [--warmup-frac f] [--eval-frac f]\n"
        "  [--mu-sd PATH] [--init-from PATH rejected for I6 schema safety]\n"
        "  [--export-lancius PATH] [--lancius-rows N] [--verify-lancius]\n"
        "  [--resume PATH] [--save-dir D] [--strict-targets]\n"
        "  [--hard-negative-frac f] [--hard-negative-start EPOCH]\n"
        "  [--label-smear f] [--reset-step] [--ignore-momentum]\n"
  "  [--early-stop-patience N] [--early-stop-min-delta D]\n"
        "\n"
        "I6 trainer: 65 -> H1 -> H2 -> 5 verifier, CE loss, persistent graph,\n"
        "algorithm-held-out validation. Overall and per-step MAE/MSE target < 1e-3.\n");
        return 2;
    }
    if (init_from) {
        fprintf(stderr, "ERROR: --init-from is incompatible with I6's sparse "
                "feature schema and train-only normalizer; train from fresh "
                "initialization.\n");
        return 2;
    }
    if (NCLASS < 2 || NCLASS > NCMAX) die("train_i6 expects 2 <= NCLASS <= 8");
    if (FEAT == 0) die("FEAT must be > 0");
    if (BATCH == 0 || EPOCHS <= 0) die("BATCH and EPOCHS must be positive");
    /* Hyperparameter validation (previously --lr nan / --mom 2 / --clip 0
     * were accepted and failed obscurely mid-training or not at all). */
    if (!isfinite(LR) || LR <= 0.0) die("--lr must be finite and > 0");
    if (!isfinite(LR_MIN_FRAC) || LR_MIN_FRAC < 0.0 || LR_MIN_FRAC > 1.0)
        die("--lr-min must be a fraction in [0,1] (1 = constant LR)");
    if (!isfinite(MOM) || MOM < 0.0 || MOM >= 1.0) die("--mom must be in [0,1)");
    if (!isfinite(WD) || WD < 0.0) die("--wd must be finite and >= 0");
    if (!isfinite(CLIP) || CLIP <= 0.0) die("--clip must be finite and > 0");
    if (!isfinite(WARMUP_FRAC) || WARMUP_FRAC < 0.0 || WARMUP_FRAC >= 1.0)
        die("--warmup-frac must be in [0,1) (1 degenerates to plain cosine in the schedule lib)");
    if (!isfinite(LABEL_SMEAR) || LABEL_SMEAR < 0.0 || LABEL_SMEAR >= 1.0)
        die("--label-smear must be in [0,1)");
    if (!isfinite(EVAL_FRAC) || EVAL_FRAC < 0.0 || EVAL_FRAC > 1.0)
        die("--eval-frac must be in [0,1] (0 or 1 = epoch-end eval only)");
    if (!isfinite(HARD_NEG_FRAC) || HARD_NEG_FRAC < 0.0 || HARD_NEG_FRAC > 1.0)
        die("--hard-negative-frac must be in [0,1]");
    if (!isfinite(EARLY_STOP_MIN_DELTA) || EARLY_STOP_MIN_DELTA < 0.0)
        die("--early-stop-min-delta must be finite and >= 0");

    read_hdr(dir, &hdr_feat, &hdr_nclass, &ntrain, &nval, &ntest);
    if (!feat_cli)  FEAT = hdr_feat;
    if (!nclass_cli) NCLASS = hdr_nclass;
    /* Re-validate AFTER the header override (the pre-header checks only
     * covered CLI values; a hostile/corrupt corpus.hdr could otherwise set
     * NCLASS > NCMAX and walk LEVEL[] out of bounds in the class-histogram
     * warning loop below). */
    if (FEAT == 0) die("corpus FEAT must be > 0");
    if (NCLASS < 2 || NCLASS > NCMAX) die("corpus NCLASS out of supported range [2,8]");
    if (ntrain == 0) die("corpus NTRAIN is 0");
    /* --feat/--nclass overrides that disagree with the header are fatal
     * (previously WARN + certain byte-count death inside load()). */
    if (feat_cli && hdr_feat != 0 && hdr_feat != FEAT)
        die2("--feat disagrees with corpus.hdr FEAT", dir);
    if (nclass_cli && hdr_nclass != 0 && hdr_nclass != NCLASS)
        die2("--nclass disagrees with corpus.hdr NCLASS", dir);
    /* Selection/calibration/metrics assume the 5 ordinal veracity levels;
     * advertising generic NCLASS while LEVEL[] hardcodes 5 was a trap. */
    if (NCLASS != 5) die("train_i6 metrics assume the 5-level veracity scale (NCLASS==5)");

    corpus tr = load(dir, "train", FEAT, ntrain, "train");
    corpus va; memset(&va,0,sizeof va);
    corpus te = load(dir, "test",  FEAT, ntest,  "test");
    if (te.n == 0) die("empty test split");

    /* If the header had no NVAL, split VALFRAC off the train rows for
     * validation. Otherwise load the separate val split. */
    int had_nval = 0;
    {
        char p[512]; snprintf(p, sizeof p, "%s/corpus.hdr", dir);
        FILE* f=fopen(p,"r");
        if (f) { char line[128]; char k[64]; long v;
            while (fgets(line,sizeof line,f)) {
                if (sscanf(line,"%63s %ld",k,&v)==2 && !strcmp(k,"NVAL")) { had_nval=1; break; }
            }
            fclose(f);
        }
    }
    if (had_nval) {
        va = load(dir, "val", FEAT, nval, "val");
        if (va.n == 0) die("empty val split");
    } else {
        /* Carve VALFRAC as validation GROUP-WISE by algorithm id (A):
         * a derivation's rows never straddle train/val.  (Previously a
         * contiguous tail carve assumed the corpus was shuffled at
         * derivation granularity -- unchecked.)  Deterministic splitmix
         * hash of the group id selects ~VALFRAC of groups; falls back to
         * the tail carve with a warning if A is degenerate (one group). */
        size_t target = (size_t)((double)tr.n * VALFRAC);
        if (target < 1) target = 1;
        if (target >= tr.n) target = tr.n / 2;
        char* is_val = (char *)(void *)xcalloc(tr.n,1,"is_val");
        size_t nv = 0;
        /* first pass: distinct-group count via hash selection */
        for (size_t i = 0; i < tr.n; i++) {
            uint64_t h = (uint64_t)(tr.A[i] + 1) * 6364136223846793005ULL
                       + 1442695040888963407ULL;
            h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
            if ((double)(h % 10000) / 10000.0 < VALFRAC) { is_val[i] = 1; nv++; }
        }
        if (nv == 0 || nv >= tr.n) {
            fprintf(stderr, "WARN: group-wise val carve degenerate (nv=%zu of "
                            "%zu); falling back to tail carve\n", nv, tr.n);
            memset(is_val, 0, tr.n);
            nv = target;
            for (size_t i = 0; i < nv; i++) is_val[tr.n - nv + i] = 1;
        }
        va.n = nv;
        va.X = (double *)(void *)xcalloc(nv*FEAT,8,"va.X");
        va.L = (int*)xcalloc(nv,8,"va.L");
        va.S = (int*)xcalloc(nv,8,"va.S");
        va.A = (int*)xcalloc(nv,8,"va.A");
        size_t vi = 0, ti = 0;
        for (size_t i = 0; i < tr.n; i++) {
            if (is_val[i]) {
                memcpy(va.X+vi*FEAT, tr.X+i*FEAT, FEAT*sizeof(double));
                va.L[vi]=tr.L[i]; va.S[vi]=tr.S[i]; va.A[vi]=tr.A[i]; vi++;
            } else {
                if (ti != i) {
                    memcpy(tr.X+ti*FEAT, tr.X+i*FEAT, FEAT*sizeof(double));
                    tr.L[ti]=tr.L[i]; tr.S[ti]=tr.S[i]; tr.A[ti]=tr.A[i];
                }
                ti++;
            }
        }
        free(is_val);
        tr.n = ti;
        printf("validation carve: %zu val rows (group-wise by algorithm id), %zu train rows\n",
               va.n, tr.n);
    }

    /* z-score normalization: pinned --mu-sd if provided (so training and
     * evaluation share the same feature space), otherwise fit from train.
     * On resume the CHECKPOINT's mu/sd win: the checkpoint is loaded here,
     * BEFORE any normalization is applied (AUDIT: previously data was
     * normalized first and load_state merely overwrote the mu/sd variables,
     * so a stats mismatch silently desynchronized data from metadata). */
    double* mu=(double *)(void *)xcalloc(FEAT,8,"mu");
    double* sd=(double *)(void *)xcalloc(FEAT,8,"sd");
    if (mkdir(save_dir, 0777) != 0) {
        struct stat st;
        if (stat(save_dir, &st) != 0 || !S_ISDIR(st.st_mode))
            die2("cannot create --save-dir", save_dir);
    }
    rseed((uint64_t)SEED ^ 0x5EEDu);
    model m; minit(&m);
    long ckpt_step=0; double ckpt_best=INFINITY, ckpt_best2=INFINITY;
    double ckpt_scale=1.0; long ckpt_sched_total=0;
    int has_ckpt = 0;
    {
        char ckpt_last[1024]; snprintf(ckpt_last,sizeof ckpt_last,"%s/last.bin",save_dir);
        if (resume_path) {
            if (load_state(resume_path, &m, mu, sd, &ckpt_step, &ckpt_best,
                           &ckpt_scale, &ckpt_best2, &ckpt_sched_total) != 0)
                die("resume: cannot load checkpoint");
            has_ckpt = 1;
            printf("resuming from %s (step=%ld best=%.6g scale=%.6g)\n",
                   resume_path, ckpt_step, ckpt_best, ckpt_scale);
        } else if (fsize(ckpt_last) >= 0) {
            if (load_state(ckpt_last, &m, mu, sd, &ckpt_step, &ckpt_best,
                           &ckpt_scale, &ckpt_best2, &ckpt_sched_total) == 0) {
                has_ckpt = 1;
                printf("auto-resuming from %s (step=%ld best=%.6g scale=%.6g); "
                       "use a fresh --save-dir to train from scratch\n",
                       ckpt_last, ckpt_step, ckpt_best, ckpt_scale);
            } else {
                fprintf(stderr, "WARN: ignoring incompatible or unreadable %s\n", ckpt_last);
            }
        }
    }
    if (has_ckpt && mu_sd_path)
        printf("note: --mu-sd ignored on resume (checkpoint stats win)\n");
    int mu_sd_loaded = 0;
    if (!has_ckpt && mu_sd_path) {
        FILE* f=fopen(mu_sd_path,"r");
        if (f) {
            int nm=0, ns=0;
            char line[256];
            while (fgets(line,sizeof line,f)) {
                if (line[0]=='M'&&line[1]=='U'&&line[2]==' ' && (size_t)nm<FEAT)
                    mu[nm++]=strtod(line+3,NULL);
                else if (line[0]=='S'&&line[1]=='D'&&line[2]==' ' && (size_t)ns<FEAT)
                    sd[ns++]=strtod(line+3,NULL);
            }
            fclose(f);
            /* Was hard-coded to 65: with FEAT != 65 the pinned stats were
             * silently rejected (or, FEAT>65, partially applied leaving
             * sd[k]==0 -> division by zero in zscore_apply). */
            if ((size_t)nm==FEAT && (size_t)ns==FEAT) {
                for(size_t k=0;k<FEAT;k++) if(!(sd[k]>1e-12)) sd[k]=1.0;
                mu_sd_loaded = 1;
                printf("using pinned MU/SD from %s\n  mu[0]=%.6g sd[0]=%.6g\n",
                       mu_sd_path, mu[0], sd[0]);
            } else {
                fprintf(stderr, "WARN: --mu-sd %s has %d MU / %d SD lines, "
                        "falling back to train fit\n", mu_sd_path, nm, ns);
            }
        } else {
            fprintf(stderr, "WARN: --mu-sd %s not found, falling back to train fit\n", mu_sd_path);
        }
    }
    if (!has_ckpt && !mu_sd_loaded) {
        zscore_fit(&tr, mu, sd);
        printf("fitted MU/SD from train rows\n  mu[0]=%.6g sd[0]=%.6g\n", mu[0], sd[0]);
        fprintf(stderr, "WARN: fitted MU/SD differ from corpus mu_sd.txt serving stats; "
                        "checkpoint stores them, but exported models must be served with "
                        "THESE stats (pass --mu-sd for production runs)\n");
    }
    zscore_apply(&tr, mu, sd);
    zscore_apply(&va, mu, sd);
    zscore_apply(&te, mu, sd);

    /* Class balance validation: warn if any class has zero training examples. */
    size_t class_hist[NCLASS];
    for(size_t c=0;c<NCLASS;c++) class_hist[c]=0;
    for(size_t i=0;i<tr.n;i++) if(tr.L[i] >= 0 && (size_t)tr.L[i] < NCLASS) class_hist[tr.L[i]]++;
    fprintf(stderr, "class histogram (train):");
    for(size_t c=0;c<NCLASS;c++) fprintf(stderr, " c%zu=%zu", c, class_hist[c]);
    fprintf(stderr, "\n");
    for(size_t c=0;c<NCLASS;c++) {
        if (class_hist[c] == 0)
            fprintf(stderr, "WARN: class %zu (level %+.1f) has zero training rows\n",
                    c, LEVEL[c]);
    }

    size_t npos=0, nover=0;
    for(size_t i=0;i<tr.n;i++) {
        if(tr.L[i]==1) npos++;
        if(tr.S[i]==0) nover++;
    }
    if(!npos) die("train split has no positive rows");
    size_t nfit = tr.n;
    if (npos && POS_REPEAT - 1 > (SIZE_MAX - nfit) / npos)
        die("positive-repeat index count overflows size_t");
    nfit += npos * (POS_REPEAT - 1);
    if (nover && OVERALL_REPEAT - 1 > (SIZE_MAX - nfit) / nover)
        die("overall-repeat index count overflows size_t");
    nfit += nover * (OVERALL_REPEAT - 1);
    size_t* idx=(size_t*)xcalloc(nfit,sizeof(size_t),"idx");
    size_t nidx=0;

    /* (model init + checkpoint load happened before normalization above) */
    ARENA = lancius_arena_create(256u*1024u*1024u);
    if (!ARENA) die("arena");
    tgraph_build(&m);
    grad_registry(&m);

    if (has_ckpt && (ckpt_step < 0 || !isfinite(ckpt_best)))
        die("resume checkpoint has invalid step or best score");
    if (IGNORE_MOMENTUM && has_ckpt) {
        double* moms[6] = {m.mW1,m.mb1,m.mW2,m.mb2,m.mW3,m.mb3};
        size_t mns[6] = {(size_t)FEAT*H1,H1,(size_t)H1*H2,H2,(size_t)H2*NCLASS,NCLASS};
        for (int t = 0; t < 6; t++) memset(moms[t], 0, mns[t]*sizeof(double));
        printf("--ignore-momentum: momentum buffers zeroed after load\n");
    }
    double best_score = (has_ckpt && !RESET_STEP) ? ckpt_best : INFINITY;
    double best_secondary = (has_ckpt && !RESET_STEP && isfinite(ckpt_best2))
        ? ckpt_best2 : INFINITY;
    double calib_scale = (has_ckpt && ckpt_scale > 0.0 && isfinite(ckpt_scale))
        ? ckpt_scale : 1.0;
    int saved_best_this_run = 0;  /* best.bin was written by THIS run */
    int epochs_since_improvement = 0;
    if (nfit == 0) die("training split is empty");
    size_t steps_per_epoch = nfit / BATCH + (nfit % BATCH != 0);
    if (steps_per_epoch == 0 || steps_per_epoch > (size_t)INT_MAX / (size_t)EPOCHS)
        die("training schedule exceeds integer step range");
    int total_steps = EPOCHS * (int)steps_per_epoch;
    /* Resume at epoch granularity: roll the step counter back to the epoch
     * boundary so the LR schedule matches the epoch being (re)run. */
    size_t start_epoch = 0;
    if (has_ckpt && !RESET_STEP) {
        start_epoch = (size_t)ckpt_step / steps_per_epoch;
        if (start_epoch > (size_t)EPOCHS) start_epoch = (size_t)EPOCHS;
        size_t rolled = start_epoch * steps_per_epoch;
        if (rolled < (size_t)ckpt_step)
            printf("resume: rolling step %ld back to epoch boundary %zu "
                   "(partial epoch re-run)\n", ckpt_step, rolled);
        g_step = rolled;
        if (ckpt_sched_total > 0 && ckpt_sched_total != (long)total_steps)
            fprintf(stderr, "WARN: schedule total changed since checkpoint "
                            "(was %ld, now %d); LR trajectory will differ from "
                            "an uninterrupted run\n",
                    ckpt_sched_total, total_steps);
    } else if (has_ckpt && RESET_STEP) {
        g_step = 0;
        printf("--reset-step: step/best counters restarted (weights kept)\n");
    }
    printf("schedule: steps/epoch=%zu total=%d warmup=%d eval_frac=%.3g "
           "smear=%.3g (LR is batch-invariant mean-CE units)\n",
           steps_per_epoch, total_steps,
           (int)(WARMUP_FRAC * (double)total_steps), EVAL_FRAC, LABEL_SMEAR);

    if (EARLY_STOP_PATIENCE > 0)
        printf("early stopping: patience=%d min_delta=%.3g\n",
               EARLY_STOP_PATIENCE, EARLY_STOP_MIN_DELTA);

    printf("================================================================\n");
    printf("  Lancius I6 decision-surface trainer  %zu -> %zu -> %zu -> %zu\n"
           "  (%.3fM params)  CE objective, persistent graph\n"
           "  initialization: fresh Glorot weights\n"
           "  hard negative: frac=%.2f start_epoch=%d\n"
           "================================================================\n",
           FEAT, H1, H2, NCLASS, (double)nparams()/1e6,
           HARD_NEG_FRAC, HARD_NEG_START);
    if (H1 <= 128 && H2 <= 64)
        printf("  NOTE: compact experimental trunk defaults (production overrides H1/H2)\n");

    for (int ep = (int)start_epoch; ep < EPOCHS; ep++) {
        /* Build this epoch's index pool (with hard negatives if enabled). */
        build_epoch_index(&m, &tr, idx, &nidx, ep+1);
        shuffle_idx(idx, nidx);

        double epoch_loss_sum = 0.0; size_t epoch_rows = 0, epoch_steps = 0;
        int improved_this_epoch = 0;
        size_t eval_at = (EVAL_FRAC > 0.0 && EVAL_FRAC < 1.0)
            ? (size_t)((double)steps_per_epoch * EVAL_FRAC) : 0;
        if (eval_at == 0 && EVAL_FRAC > 0.0 && EVAL_FRAC < 1.0) eval_at = 1;
        char path_best[1024], path_last[1024];
        snprintf(path_best,sizeof path_best,"%s/best.bin",save_dir);
        snprintf(path_last,sizeof path_last,"%s/last.bin",save_dir);
        for (size_t s = 0; s < nidx; s += BATCH) {
            size_t rows = nidx - s;
            if (rows > BATCH) rows = BATCH;
            /* Fill batch buffers.  Real rows get target onehot/rows;
             * padded rows get ZERO targets (their X copy is irrelevant:
             * zero targets contribute exactly 0 to the CE forward and to
             * its VJP (sum(y)*p - y == 0)).
             *
             * AUDIT FIX: previously padded rows duplicated the last row's
             * X AND its 1/rows target (BATCH-rows+1 copies), so the final
             * batch of each epoch trained mostly on one random row with
             * up to BATCH/rows-times its intended gradient weight.  The
             * old comment claimed the mean over the batch equalled the
             * mean over real rows; it did not. */
            size_t ri_last = idx[s + rows - 1];
            for (size_t i = 0; i < BATCH; i++) {
                int padded = (i >= rows);
                size_t ri = padded ? ri_last : idx[s + i];
                memcpy(m.Xb + i*FEAT, tr.X + ri*FEAT, FEAT*sizeof(double));
                for(size_t c=0;c<NCLASS;c++) m.Tb[i*NCLASS+c] = 0.0;
                if (!padded) {
                    /* Ordinal-smeared target scaled BATCH/rows: with the
                     * kernel's /R (=BATCH) this yields the plain mean CE
                     * over real rows (batch-invariant LR/clip units). */
                    int lab = tr.L[ri];
                    double w = (double)BATCH / (double)rows;
                    int nb = (lab > 0) + (lab + 1 < (int)NCLASS);
                    double share = nb ? LABEL_SMEAR / (double)nb : 0.0;
                    m.Tb[i*NCLASS+lab] += (1.0 - LABEL_SMEAR) * w;
                    if (lab > 0) m.Tb[i*NCLASS+lab-1] += share * w;
                    if (lab + 1 < (int)NCLASS) m.Tb[i*NCLASS+lab+1] += share * w;
                }
            }
            double loss = step_model(&m);
            epoch_loss_sum += loss * (double)rows;
            epoch_rows += rows;
            epoch_steps++;

            /* LR schedule: warmup + cosine (step-based, not frac-based). */
            int warmup_steps = (int)(WARMUP_FRAC * (double)total_steps);
            if (g_step > (size_t)INT_MAX) die("global step exceeds scheduler range");
            double lr = lancius_lr_warmup_cosine((int)g_step, warmup_steps,
                                                 total_steps, LR, LR * LR_MIN_FRAC);
            apply_step(&m, lr);
            g_step++;

            /* Mid-epoch validation + best-b saving (--eval-frac cadence). */
            if (eval_at > 0 && epoch_steps % eval_at == 0 &&
                s + BATCH < nidx) {
                double mp, msec;
                val_scores(&m, &va, &mp, &msec, NULL, NULL);
                if (score_improved(mp, msec, best_score, best_secondary)) {
                    best_score = mp; best_secondary = msec;
                    improved_this_epoch = 1;
                    if (save_state(path_best, &m, mu, sd, (long)g_step,
                                   best_score, calib_scale, best_secondary,
                                   (long)total_steps) == 0)
                        saved_best_this_run = 1;
                    else
                        fprintf(stderr, "WARN: failed to save best.bin\n");
                    printf("  -> mid-epoch new best (prim=%.6g sec=%.6g)\n",
                           mp, msec);
                }
            }

            if (epoch_steps % 100 == 0) {
                printf("  epoch %d step %zu loss=%.6f lr=%.6g\n",
                       ep+1, epoch_steps, loss, lr);
            }
        }
        double epoch_loss = epoch_rows ? epoch_loss_sum / (double)epoch_rows : 0.0;

        /* Checkpoint selection uses validation only. The test split is read
         * once after training, so it cannot steer epoch-by-epoch decisions. */
        met mo, ms;
        double prim, sec;
        val_scores(&m, &va, &prim, &sec, &mo, &ms);
        printf("epoch %2d/%d train_loss=%.6f  "
               "val overall exact=%.4f MAE=%.6g MSE=%.6g  "
               "per-step exact=%.4f MAE=%.6g MSE=%.6g\n",
               ep+1, EPOCHS, epoch_loss,
               mo.n?(double)mo.exact/(double)mo.n:0.0, mo.mae, mo.mse,
               ms.n?(double)ms.exact/(double)ms.n:0.0, ms.mae, ms.mse);

        /* Lexicographic selection: worst-split normalized MAE primary,
         * worst-split normalized MSE secondary (see val_scores). */
        int improved = improved_this_epoch;
        if (score_improved(prim, sec, best_score, best_secondary)) {
            improved = 1;
            best_score = prim; best_secondary = sec;
            if (save_state(path_best, &m, mu, sd, (long)g_step, best_score,
                           calib_scale, best_secondary,
                           (long)total_steps) != 0)
                fprintf(stderr, "WARN: failed to save best.bin\n");
            else
                saved_best_this_run = 1;
            printf("  -> new best (prim=%.6g sec=%.6g)\n", prim, sec);
        }
        if (save_state(path_last, &m, mu, sd, (long)g_step, best_score,
                       calib_scale, best_secondary, (long)total_steps) != 0)
            fprintf(stderr, "WARN: failed to save last.bin\n");

        /* Warn if continuous validation MAE remains high after hard negatives
         * have had time to affect the fit. */
        if (HARD_NEG_FRAC > 0.0 && ep+1 >= HARD_NEG_START &&
            mo.mae > 0.1 && ep+1 >= HARD_NEG_START+3) {
            fprintf(stderr, "WARN: val MAE still %.6f after hard-negative mining; "
                    "consider more data or a wider trunk\n", mo.mae);
        }

        /* Early stopping: stop if no improvement for EARLY_STOP_PATIENCE epochs. */
        if (EARLY_STOP_PATIENCE > 0) {
            if (improved) {
                epochs_since_improvement = 0;
            } else {
                epochs_since_improvement++;
                if (epochs_since_improvement >= EARLY_STOP_PATIENCE) {
                    printf("early stopping at epoch %d/%d: no improvement for %d epochs\n",
                           ep+1, EPOCHS, EARLY_STOP_PATIENCE);
                    break;
                }
            }
        }
    }

    /* Final test evaluation with the best state loaded (if we saved one).
     * AUDIT FIX: only load best.bin if THIS run wrote it.  Previously a
     * stale best.bin from an unrelated earlier run in save_dir was loaded
     * unconditionally -- e.g. a zero-epoch resumed fine-tune would silently
     * export the stale model instead of the resumed one. */
    char path_best[1024]; snprintf(path_best,sizeof path_best,"%s/best.bin",save_dir);
    if (!saved_best_this_run) {
        printf("no best.bin saved this run; evaluating current state\n");
    } else if (fsize(path_best) >= 0) {
        long st; double bs, bs2, bscale; long btot;
        if (load_state(path_best, &m, mu, sd, &st, &bs, &bscale, &bs2, &btot) == 0) {
            printf("loaded best.bin (step=%ld score=%.6g) for final eval\n", st, bs);
        } else fprintf(stderr, "WARN: best.bin is incompatible or unreadable; evaluating current state\n");
    }
    /* Fit a single positive logit scale on validation only (grid includes
     * SOFTENING scales <1).  The scale is METADATA: it is stored in the
     * checkpoint trailer and applied to W3/b3 copies at export time; the
     * checkpointed weights themselves stay uncalibrated (AUDIT redesign:
     * previously weights+momentum were mutated in place, corrupting the
     * checkpoint as a training state).  Selection is lexicographic
     * (worst-split MAE, then MSE), matching the epoch-loop score. */
    static const double calibration_scales[] = {
        1.0/16.0, 1.0/8.0, 1.0/4.0, 1.0/2.0, 1.0,
        2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0
    };
    double calibration_scale = 1.0;
    double cal_prim = INFINITY, cal_sec = INFINITY;
    met cmo, cms;
    for(size_t i=0;i<sizeof calibration_scales/sizeof calibration_scales[0];i++) {
        double scale = calibration_scales[i];
        eval_split(&cmo, &cms, &m, va.X, va.L, va.S, va.n, scale);
        double p = 0.0, s = 0.0;
        if (cmo.n) { if (cmo.mae > p) p = cmo.mae; if (cmo.mse > s) s = cmo.mse; }
        if (cms.n) { if (cms.mae > p) p = cms.mae; if (cms.mse > s) s = cms.mse; }
        if (p < cal_prim - 1e-12 ||
            (p <= cal_prim + 1e-12 && s < cal_sec)) {
            cal_prim = p; cal_sec = s;
            calibration_scale = scale;
        }
    }
    best_score = cal_prim / 1e-3;
    best_secondary = cal_sec / 1e-3;
    calib_scale = calibration_scale;
    {
        if (save_state(path_best, &m, mu, sd, (long)g_step, best_score,
                       calib_scale, best_secondary, (long)total_steps) != 0)
            fprintf(stderr, "WARN: failed to save best.bin with calibration metadata\n");
        else
            saved_best_this_run = 1;
    }
    eval_split(&cmo, &cms, &m, va.X, va.L, va.S, va.n, calibration_scale);
    printf("VALIDATION calibration: logit_scale=%.6g overall MAE=%.9g MSE=%.9g "
           "per-step MAE=%.9g MSE=%.9g\n",
           calibration_scale, cmo.mae, cmo.mse, cms.mae, cms.mse);
    met to, ts; eval_split(&to, &ts, &m, te.X, te.L, te.S, te.n, calibration_scale);
    printf("================================================================\n");
    printf("FINAL test overall exact=%.4f within1=%.4f macroF1=%.4f "
           "MAE=%.9g MSE=%.9g kappa=%.4f\n",
           to.n?(double)to.exact/(double)to.n:0.0,
           to.n?(double)to.within1/(double)to.n:0.0,
           to.macro_f1, to.mae, to.mse, to.kappa);
    printf("FINAL test per-step exact=%.4f within1=%.4f macroF1=%.4f "
           "MAE=%.9g MSE=%.9g kappa=%.4f\n",
           ts.n?(double)ts.exact/(double)ts.n:0.0,
           ts.n?(double)ts.within1/(double)ts.n:0.0,
           ts.macro_f1, ts.mae, ts.mse, ts.kappa);
    int targets_pass = to.mae < 1e-3 && to.mse < 1e-3 &&
                       ts.mae < 1e-3 && ts.mse < 1e-3;
    printf("Targets overall MAE/MSE < 1e-3: %s/%s; "
           "per-step MAE/MSE < 1e-3: %s/%s\n",
           to.mae < 1e-3 ? "PASS" : "FAIL",
           to.mse < 1e-3 ? "PASS" : "FAIL",
           ts.mae < 1e-3 ? "PASS" : "FAIL",
           ts.mse < 1e-3 ? "PASS" : "FAIL");
    if (!targets_pass && !strict_targets)
        fprintf(stderr, "WARNING: targets missed (exit 0 only because "
                        "--strict-targets was not passed)\n");
    printf("================================================================\n");

    if (export_path) {
        if (export_lancius(&m, export_path, lancius_rows, calibration_scale) != 0)
            die("export failed");
        printf("exported %s (%zu rows, calibration scale %.6g applied at export)\n",
               export_path, lancius_rows, calibration_scale);
        if (do_verify_rt) {
            /* Verify on the first `lancius_rows` test rows. */
            size_t vn = lancius_rows < te.n ? lancius_rows : te.n;
            if (verify_lancius(export_path, &m, te.X, vn, calibration_scale) != 0)
                die("verify-lancius failed");
        }
    }

    tgraph_free();
    mfree(&m);
    free(idx);
    free(mu); free(sd);
    lancius_arena_destroy(ARENA);
    return strict_targets && !targets_pass ? 3 : 0;
}
