/* Lancius CREATION trainer -- train models that CREATE outputs.
 *
 * Every other trainer in this tree trains JUDGEMENT models: a fixed
 * classifier head, cross-entropy over veracity/image classes, argmax
 * metrics.  Nothing could train a model whose output is a creation --
 * a continuous artifact (an answer vector, a reconstruction) produced
 * from a context.  This trainer closes that gap:
 *
 *   conditional mode (default):  context X  ->  created Y     (MSE loss)
 *   autoencode mode (--autoencode): X -> latent -> recreated X (MSE loss)
 *   inpaint mode (--inpaint): X with answer-bearing predicate coords
 *     (default 53,57,61) masked out -> created full X.  The creation
 *     head must hallucinate the missing derivation predicates from the
 *     remaining context.  Exported graph folds the mask in (those input
 *     rows are zeroed), so it is invariant to the masked raw inputs.
 *   masked-input conditional mode (--mask-inputs "53,57,61"): X with
 *     the listed coords zeroed in NORMALIZED space -> created Y (MSE
 *     on Y only).  Use when the creation target is not a full-row
 *     reconstruction, e.g. predicate-only creation FEAT 65 -> OUT 3.
 *     The mask is folded into the exported graph exactly as in inpaint
 *     mode, so the artifact ignores the raw masked coords too.
 *
 * Architecture: IN -> H1(tanh) -> H2(tanh) -> OUT (LINEAR head: created
 * values are continuous, there is no softmax and no argmax anywhere).
 * Loss: lancius_mse over the full output vector, exact autodiff VJP.
 *       With --bce, lancius_bce_with_logits over the three (or OUT)
 *       predicate targets; the exported graph applies sigmoid so its
 *       output is a probability and the checkpoint stays raw logits.
 *       --bce is for conditional predicate targets (OUT=3), not full-row
 *       autoencode/inpaint reconstruction.
 *       With --init-from PATH, load weights and X/Y normalization stats
 *       from a same-shape checkpoint but start a fresh optimizer, step 0,
 *       and best=inf (weight-only warm start / shared-trunk fine-tune).
 * Optimizer: lancius_sgdm_step (oracle-verified lib) + decoupled WD
 * shrink on weights, global-norm clip, warmup+cosine LR -- all in
 * batch-invariant mean-loss units.  Partial batches are DROPPED (the
 * fixed-size training graph cannot contribute a partial batch to a
 * mean-over-elements MSE without biasing it; shuffling each epoch
 * rotates which rows are dropped).
 *
 * Normalization: X and Y stats are fit on train (or identity with
 * --no-normalize), applied in memory, and stored in the checkpoint.
 * The EXPORTED .lancius folds both normalizations into its weights
 * (exact linear folding), so the artifact is raw-in/raw-out and
 * self-contained -- unlike the judgement export, which expects
 * externally normalized inputs.  Resume loads checkpoint stats BEFORE
 * normalizing, so data and metadata cannot desynchronize.
 *
 * Evaluation is generation-shaped: val/test MSE + MAE in RAW units,
 * fraction of created elements within --tol of target, and the first
 * few test creations printed target-vs-created.  Selection is by
 * validation MSE (best.bin), test read once at the end.
 *
 * USAGE
 *   train_create <dir> [H1 H2 EPOCHS BATCH]
 *        [--seed N] [--lr L] [--lr-min frac] [--wd f] [--mom f] [--clip f]
 *        [--warmup-frac f] [--tol f] [--autoencode] [--no-normalize]
 *        [--resume PATH] [--save-dir D] [--init-from PATH] [--bce]
 *        [--export-lancius PATH] [--lancius-rows N] [--verify-lancius]
 *
 * Data layout: corpus.hdr (FEAT=IN, OUT, NTRAIN, NVAL, NTEST) +
 * {train,val,test}.X.bin float64 (+ .Y.bin unless --autoencode).
 *
 * NOT covered here: autoregressive TOKEN creation needs a shifted-
 * sequence training loop (teacher forcing over token batches) on top
 * of the EMBEDDING op -- whose forward kernel, scatter-add backward,
 * autodiff wiring, and serialization now exist and are gradient-
 * checked (examples/audit_embedding_bwd.c).  Continuous creation
 * (this trainer) is fully supported today; the sequence trainer is
 * the remaining piece.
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

#define CKPT_MAGIC 0x43385243u /* "CR8C": creation checkpoint v1 */
#define CKPT_MAGIC_V2 0x43385244u /* "CR8D": v1 + linear skip weights */
#define PI_2 3.14159265358979323846

static void die(const char* m){ fprintf(stderr, "FATAL: %s\n", m); exit(2); }
static void die2(const char* m, const char* w){
    fprintf(stderr, "FATAL: %s (%s)\n", m, w); exit(2);
}
static void* xcalloc(size_t n, size_t sz, const char* what){
    void* p = calloc(n ? n : 1, sz);
    if (!p) { fprintf(stderr, "FATAL: oom %s\n", what); exit(2); }
    return p;
}

/* ---- deterministic RNG (seeded, checkpointed) ---- */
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
static void rseed(uint64_t s){ rng_state = s*6364136223846793005ULL + 1442695040888963407ULL; }

/* ---- config ---- */
static size_t IN = 0, OUT = 0, H1 = 128, H2 = 64, BATCH = 32;
static double LR = 0.01, LR_MIN_FRAC = 0.01, MOM = 0.9, WD = 1e-4;
static double CLIP = 5.0, WARMUP_FRAC = 0.03, TOL = 0.01;
static int EARLY_STOP_PATIENCE = 0;      /* epochs without relative improvement */
static double EARLY_STOP_MIN_DELTA = 1e-3; /* relative val-MSE improvement floor */
static int EPOCHS = 20;
static unsigned SEED = 20261026u;
static size_t g_step = 0;
static int AUTOENCODE = 0;
static int NORMALIZE = 1;
static int INPAINT = 0;
static int MASK_INPUT = 0;   /* conditional mode, hidden input coords folded */
static int EXPORT_ONLY = 0;  /* load best.bin, export, do not train */
static int OBJECTIVE_BCE = 0;/* BCE-with-logits over raw 0/1 targets */
static int USE_SKIP = 0;    /* linear skip from input to output */
static int ACT_KIND = 0;   /* 0 tanh, 1 relu, 2 gelu (tanh-approx) */
static double act_f(double x);
static lancius_node* act_node(lancius_graph* g, lancius_node* x);
static int MASKC[64];
static int NMASK = 0;
static int is_masked(size_t k){ for(int i=0;i<NMASK;i++) if(MASKC[i]==(int)k) return 1; return 0; }

static void parse_mask_coords(const char* spec, const char* what){
    NMASK = 0;
    const char* p = spec;
    while (*p) {
        char* end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p || v < 0 || v >= 4096) die2(what, "bad coord");
        if (NMASK >= 64) die2(what, "too many coords");
        MASKC[NMASK++] = (int)v;
        p = end;
        if (*p == ',') p++;
        else if (*p) die2(what, "expected comma");
    }
    if (NMASK == 0) die2(what, "empty list");
}

/* ---- data ---- */
typedef struct { size_t n; double* X; double* Y; } corpus;

static long fsize(const char* p){
    struct stat st; return stat(p, &st) == 0 ? (long)st.st_size : -1;
}

static void read_hdr(const char* dir, size_t* in, size_t* out,
                     size_t* ntrain, size_t* nval, size_t* ntest){
    char p[512]; snprintf(p, sizeof p, "%s/corpus.hdr", dir);
    FILE* f = fopen(p, "r");
    if (!f) die2("corpus.hdr missing", p);
    char line[128]; int seen = 0;
    while (fgets(line, sizeof line, f)) {
        char k[64]; long v;
        if (sscanf(line, "%63s %ld", k, &v) != 2) continue;
        if (v < 0) die2("corpus.hdr has a negative count", line);
        if      (!strcmp(k, "FEAT"))   { *in = (size_t)v;    seen |= 1; }
        else if (!strcmp(k, "OUT"))    { *out = (size_t)v;   seen |= 2; }
        else if (!strcmp(k, "NTRAIN")) { *ntrain = (size_t)v; seen |= 4; }
        else if (!strcmp(k, "NVAL"))   { *nval = (size_t)v;   seen |= 8; }
        else if (!strcmp(k, "NTEST"))  { *ntest = (size_t)v;  seen |= 16; }
    }
    fclose(f);
    if (seen != 31) die2("corpus.hdr incomplete (need FEAT OUT NTRAIN NVAL NTEST)", p);
    if (*in == 0 || *out == 0) die("corpus FEAT/OUT must be > 0");
    if ((AUTOENCODE || INPAINT) && *out != *in) die("--autoencode/--inpaint require OUT == FEAT");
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

static void finite_guard(const double* v, size_t n, const char* what){
    for (size_t i = 0; i < n; i++)
        if (!isfinite(v[i])) { fprintf(stderr, "FATAL: non-finite %s at %zu\n", what, i); exit(2); }
}

static corpus load_split(const char* dir, const char* split, size_t n){
    corpus c; memset(&c, 0, sizeof c);
    c.n = n;
    char p[512];
    snprintf(p, sizeof p, "%s/%s.X.bin", dir, split);
    c.X = (double *)(void *)read_bin(p, n*IN*sizeof(double), "X");
    finite_guard(c.X, n*IN, "X");
    if (!AUTOENCODE && !INPAINT) {
        snprintf(p, sizeof p, "%s/%s.Y.bin", dir, split);
        c.Y = (double *)(void *)read_bin(p, n*OUT*sizeof(double), "Y");
        finite_guard(c.Y, n*OUT, "Y");
    }
    return c;
}

/* ---- model ---- */
typedef struct {
    double *W1,*b1,*W2,*b2,*W3,*b3;
    double *Ws,*bs;                         /* linear skip (optional) */
    double *mW1,*mb1,*mW2,*mb2,*mW3,*mb3;
    double *mWs,*mbs;
    double *gW1,*gb1,*gW2,*gb2,*gW3,*gb3;
    double *gWs,*gbs;
    double *Xb,*Tb;
    double *W1T,*W2T,*W3T; int T_valid;      /* cached transposes (fwd_norm) */
} model;

static size_t nparams(void){
    return IN*H1 + H1 + H1*H2 + H2 + H2*OUT + OUT
         + (USE_SKIP ? IN*OUT + OUT : 0);
}

static void minit(model* m){
    m->W1T=m->W2T=m->W3T=NULL; m->T_valid=0;  /* transpose cache */
    m->W1=xcalloc(IN*H1,8,"W1");   m->b1=xcalloc(H1,8,"b1");
    m->W2=xcalloc(H1*H2,8,"W2");   m->b2=xcalloc(H2,8,"b2");
    m->W3=xcalloc(H2*OUT,8,"W3");  m->b3=xcalloc(OUT,8,"b3");
    m->mW1=xcalloc(IN*H1,8,"mW1"); m->mb1=xcalloc(H1,8,"mb1");
    m->mW2=xcalloc(H1*H2,8,"mW2"); m->mb2=xcalloc(H2,8,"mb2");
    m->mW3=xcalloc(H2*OUT,8,"mW3");m->mb3=xcalloc(OUT,8,"mb3");
    m->gW1=xcalloc(IN*H1,8,"gW1"); m->gb1=xcalloc(H1,8,"gb1");
    m->gW2=xcalloc(H1*H2,8,"gW2"); m->gb2=xcalloc(H2,8,"gb2");
    m->gW3=xcalloc(H2*OUT,8,"gW3");m->gb3=xcalloc(OUT,8,"gb3");
    m->Ws=xcalloc(IN*OUT,8,"Ws");  m->bs=xcalloc(OUT,8,"bs");
    m->mWs=xcalloc(IN*OUT,8,"mWs");m->mbs=xcalloc(OUT,8,"mbs");
    m->gWs=xcalloc(IN*OUT,8,"gWs");m->gbs=xcalloc(OUT,8,"gbs");
    m->Xb=xcalloc(BATCH*IN,8,"Xb"); m->Tb=xcalloc(BATCH*OUT,8,"Tb");
    double s1=sqrt(2.0/((double)IN+(double)H1));
    double s2=sqrt(2.0/((double)H1+(double)H2));
    double s3=sqrt(2.0/((double)H2+(double)OUT));
    for(size_t i=0;i<IN*H1;i++)  m->W1[i]=gauss_()*s1;
    for(size_t i=0;i<H1*H2;i++)  m->W2[i]=gauss_()*s2;
    for(size_t i=0;i<H2*OUT;i++) m->W3[i]=gauss_()*s3;
}

static void mfree(model* m){
    free(m->W1);free(m->b1);free(m->W2);free(m->b2);free(m->W3);free(m->b3);
    free(m->mW1);free(m->mb1);free(m->mW2);free(m->mb2);free(m->mW3);free(m->mb3);
    free(m->gW1);free(m->gb1);free(m->gW2);free(m->gb2);free(m->gW3);free(m->gb3);
    free(m->Ws);free(m->bs);free(m->mWs);free(m->mbs);free(m->gWs);free(m->gbs);
    free(m->Xb);free(m->Tb);
}

/* ---- training graph: MLP + MSE (creation objective, no softmax) ---- */
static lancius_arena* ARENA = NULL;
static lancius_graph* TG_FWD = NULL;
static lancius_training_graph* TG = NULL;
static lancius_schedule* BS = NULL;
static lancius_node *NX,*NW1,*NB1,*NW2,*NB2,*NW3,*NB3,*NT,*NLOSS;
static lancius_node *NWs=NULL,*NBs=NULL;

static void tgraph_build(model* m){
    TG_FWD = lancius_graph_create(); if(!TG_FWD) die("graph");
    NX  = lancius_input(TG_FWD, BATCH, IN);
    NW1 = lancius_input(TG_FWD, IN, H1);
    NB1 = lancius_input(TG_FWD, 1, H1);
    NW2 = lancius_input(TG_FWD, H1, H2);
    NB2 = lancius_input(TG_FWD, 1, H2);
    NW3 = lancius_input(TG_FWD, H2, OUT);
    NB3 = lancius_input(TG_FWD, 1, OUT);
    if (USE_SKIP) { NWs = lancius_input(TG_FWD, IN, OUT);
                    NBs = lancius_input(TG_FWD, 1, OUT); }
    NT  = lancius_input(TG_FWD, BATCH, OUT);
    if(!NX||!NW1||!NB1||!NW2||!NB2||!NW3||!NB3||!NT) die("builders");
    lancius_node_bind_external(NX, m->Xb);
    lancius_node_bind_external(NW1, m->W1);
    lancius_node_bind_external(NB1, m->b1);
    lancius_node_bind_external(NW2, m->W2);
    lancius_node_bind_external(NB2, m->b2);
    lancius_node_bind_external(NW3, m->W3);
    lancius_node_bind_external(NB3, m->b3);
    if (USE_SKIP) { lancius_node_bind_external(NWs, m->Ws);
                    lancius_node_bind_external(NBs, m->bs); }
    lancius_node_bind_external(NT, m->Tb);
    lancius_node* h1=act_node(TG_FWD,lancius_add(TG_FWD,
        lancius_matmul(TG_FWD,NX,NW1),NB1));
    lancius_node* h2=act_node(TG_FWD,lancius_add(TG_FWD,
        lancius_matmul(TG_FWD,h1,NW2),NB2));
    lancius_node* z3=lancius_add(TG_FWD,lancius_matmul(TG_FWD,h2,NW3),NB3);
    if (USE_SKIP && z3)
        z3=lancius_add(TG_FWD, z3,
                       lancius_add(TG_FWD, lancius_matmul(TG_FWD,NX,NWs), NBs));
    NLOSS=OBJECTIVE_BCE ? lancius_bce_with_logits(TG_FWD,z3,NT)
                        : lancius_mse(TG_FWD,z3,NT);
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

static double* GPTR[8]; static size_t GN[8];
static void grad_registry(model* m){
    GPTR[0]=m->gW1; GN[0]=IN*H1;   GPTR[1]=m->gb1; GN[1]=H1;
    GPTR[2]=m->gW2; GN[2]=H1*H2;   GPTR[3]=m->gb2; GN[3]=H2;
    GPTR[4]=m->gW3; GN[4]=H2*OUT;  GPTR[5]=m->gb3; GN[5]=OUT;
    GPTR[6]=m->gWs; GN[6]=IN*OUT;  GPTR[7]=m->gbs; GN[7]=OUT;
}

static double step_model(model* m){
    lancius_arena_reset(ARENA);
    lancius_schedule_execute(BS, ARENA);
    if (lancius_get_error() != LANCIUS_ERROR_OK) {
        fprintf(stderr, "train step err=%s\n",
                lancius_error_string(lancius_get_error())); exit(2);
    }
    lancius_clear_error();
    double loss = TG->loss_node->runtime_data[0];
    if (!isfinite(loss)) { fprintf(stderr, "FATAL: non-finite loss at step %zu\n", g_step); exit(2); }
#define HG(dst,node,cnt) do{ lancius_node* g_=TG->grad_nodes[(node)->id]; \
    if(!g_||!g_->runtime_data){ fprintf(stderr,"FATAL: missing grad\n"); exit(2);} \
    memcpy((dst),g_->runtime_data,(cnt)*sizeof(double)); }while(0)
    HG(m->gW1,NW1,IN*H1); HG(m->gb1,NB1,H1);
    HG(m->gW2,NW2,H1*H2); HG(m->gb2,NB2,H2);
    HG(m->gW3,NW3,H2*OUT); HG(m->gb3,NB3,OUT);
    if (USE_SKIP) { HG(m->gWs,NWs,IN*OUT); HG(m->gbs,NBs,OUT); }
#undef HG
    for (int t = 0; t < 8; t++)
        for (size_t i = 0; i < GN[t]; i++)
            if (!isfinite(GPTR[t][i])) {
                fprintf(stderr, "FATAL: non-finite grad tensor %d at step %zu\n", t, g_step); exit(2);
            }
    lancius_clip_global_norm(GPTR, GN, 8, CLIP);
    return loss;
}

static void apply_step(model* m, double lr){
    m->T_valid = 0; /* weights are about to change */
#define UPD(W,M,G,N,WDV) do{ \
    if (WDV) { double s_ = 1.0 - lr*(WDV); \
      for(size_t i=0;i<(size_t)(N);i++) (W)[i]*=s_; } \
    lancius_sgdm_step((W),(M),(G),(size_t)(N),lr,MOM); }while(0)
    UPD(m->W1,m->mW1,m->gW1,IN*H1,WD);
    UPD(m->b1,m->mb1,m->gb1,H1,0.0);
    UPD(m->W2,m->mW2,m->gW2,H1*H2,WD);
    UPD(m->b2,m->mb2,m->gb2,H2,0.0);
    UPD(m->W3,m->mW3,m->gW3,H2*OUT,WD);
    UPD(m->b3,m->mb3,m->gb3,OUT,0.0);
    if (USE_SKIP) { UPD(m->Ws,m->mWs,m->gWs,IN*OUT,WD);
                   UPD(m->bs,m->mbs,m->gbs,OUT,0.0); }
#undef UPD
    const double* allw[8] = {m->W1,m->b1,m->W2,m->b2,m->W3,m->b3,m->Ws,m->bs};
    size_t alln[8] = {IN*H1,H1,H1*H2,H2,H2*OUT,OUT,IN*OUT,OUT};
    for (int t = 0; t < 8; t++)
        for (size_t i = 0; i < alln[t]; i++)
            if (!isfinite(allw[t][i])) {
                fprintf(stderr, "FATAL: param tensor %d diverged at step %zu\n", t, g_step); exit(2);
            }
}

/* ---- forward (normalized space) + creation evaluation ---- */
static void ensure_transposed(model* m){
    if (m->T_valid) return;
    free(m->W1T); free(m->W2T); free(m->W3T);
    m->W1T = lancius_transpose_T(m->W1, IN, H1);
    m->W2T = lancius_transpose_T(m->W2, H1, H2);
    m->W3T = lancius_transpose_T(m->W3, H2, OUT);
    m->T_valid = (m->W1T && m->W2T && m->W3T) ? 1 : 0;
    if (!m->T_valid) { free(m->W1T); free(m->W2T); free(m->W3T); m->W1T=m->W2T=m->W3T=NULL; }
}

static void fwd_norm(const model* m, const double* X, size_t n, double* Y){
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
                    hid1[j]=act_f(m->b1[j] + lancius_dot(X+i*IN, W1T+j*IN, IN));
                for(size_t j=0;j<H2;j++)
                    hid2[j]=act_f(m->b2[j] + lancius_dot(hid1, W2T+j*H1, H1));
                for(size_t c=0;c<OUT;c++)
                    Y[i*OUT+c]=m->b3[c] + lancius_dot(hid2, W3T+c*H2, H2);
            } else {
                for(size_t j=0;j<H1;j++){
                    double s=m->b1[j];
                    for(size_t k=0;k<IN;k++) s+=X[i*IN+k]*m->W1[k*H1+j];
                    hid1[j]=act_f(s);
                }
                for(size_t j=0;j<H2;j++){
                    double s=m->b2[j];
                    for(size_t k=0;k<H1;k++) s+=hid1[k]*m->W2[k*H2+j];
                    hid2[j]=act_f(s);
                }
                for(size_t c=0;c<OUT;c++){
                    double s=m->b3[c];
                    for(size_t j=0;j<H2;j++) s+=hid2[j]*m->W3[j*OUT+c];
                    Y[i*OUT+c]=s;
                }
            }
            if (USE_SKIP) {
                for(size_t c=0;c<OUT;c++){
                    double s=m->bs[c];
                    for(size_t k=0;k<IN;k++) s+=X[i*IN+k]*m->Ws[k*OUT+c];
                    Y[i*OUT+c]+=s;
                }
            }
        }
        free(hid1); free(hid2);
    }
}

typedef struct { double mse, mae, within_tol; size_t n, elems; } cmet;

static double act_f(double x){
    if (ACT_KIND == 1) return x > 0.0 ? x : 0.0;
    if (ACT_KIND == 3) {
        if (x >= 0.0) { double e = exp(-x); return x / (1.0 + e); }
        double e = exp(x); return x * e / (1.0 + e);
    }
    if (ACT_KIND == 2) {
        double c = 0.7978845608028654;
        return 0.5 * x * (1.0 + tanh(c * (x + 0.044715 * x * x * x)));
    }
    return tanh(x);
}

static lancius_node* act_node(lancius_graph* g, lancius_node* x){
    if (!x) return NULL;
    if (ACT_KIND == 1) return lancius_relu(g, x);
    if (ACT_KIND == 2) return lancius_gelu(g, x);
    if (ACT_KIND == 3)
        return lancius_mul(g, x, lancius_sigmoid(g, x));
    return lancius_tanh(g, x);
}

static double sigmoid_out(double x){
    if (x >= 0.0) { double e = exp(-x); return 1.0 / (1.0 + e); }
    double e = exp(x); return e / (1.0 + e);
}
static double activate_out(double v){
    return OBJECTIVE_BCE ? sigmoid_out(v) : v;
}

/* Evaluate creations on an already-normalized corpus split, in RAW
 * units (prediction and target both denormalized before comparing). */
static void eval_create_norm(const model* m, const corpus* c,
                             const double* muY, const double* sdY, cmet* out){
    memset(out, 0, sizeof *out);
    out->n = c->n; out->elems = c->n * OUT;
    if (!c->n) return;
    double* Yp=(double *)(void *)malloc(c->n*OUT*sizeof(double));
    if (!Yp) die("eval buffers");
    const double* Xin = c->X;
    double* Xmask = NULL;
    if (INPAINT || MASK_INPUT) {
        Xmask=(double *)(void *)malloc(c->n*IN*sizeof(double));
        if (!Xmask) die("eval buffers");
        memcpy(Xmask, c->X, c->n*IN*sizeof(double));
        for (size_t i = 0; i < c->n; i++)
            for (int q = 0; q < NMASK; q++) Xmask[i*IN+MASKC[q]] = 0.0;
        Xin = Xmask;
    }
    fwd_norm(m, Xin, c->n, Yp);
    free(Xmask);
    const double* T = (AUTOENCODE || INPAINT) ? c->X : c->Y;
    for (size_t i = 0; i < c->n*OUT; i++) {
        double pred_raw = activate_out(Yp[i])*sdY[i%OUT] + muY[i%OUT];
        double tgt_raw = T[i]*sdY[i%OUT] + muY[i%OUT];
        double err = pred_raw - tgt_raw;
        out->mse += err*err;
        out->mae += fabs(err);
        if (fabs(err) <= TOL) out->within_tol += 1.0;
    }
    free(Yp);
    out->mse /= (double)out->elems;
    out->mae /= (double)out->elems;
    out->within_tol /= (double)out->elems;
}

/* ---- checkpoint ---- */
static int save_state(const char* path, const model* m,
                      const double* muX, const double* sdX,
                      const double* muY, const double* sdY,
                      long step, double best_mse){
    FILE* f=fopen(path,"wb"); if(!f) return -1;
    uint32_t magic=USE_SKIP ? CKPT_MAGIC_V2 : CKPT_MAGIC;
    size_t dims[5]={IN,OUT,H1,H2,BATCH};
    fwrite(&magic,sizeof magic,1,f);
    fwrite(dims,sizeof dims,1,f);
    fwrite(&step,sizeof step,1,f);
    fwrite(&best_mse,sizeof best_mse,1,f);
    fwrite(&rng_state,sizeof rng_state,1,f);
    fwrite(muX,sizeof(double),IN,f); fwrite(sdX,sizeof(double),IN,f);
    fwrite(muY,sizeof(double),OUT,f); fwrite(sdY,sizeof(double),OUT,f);
    fwrite(m->W1,8,IN*H1,f);   fwrite(m->b1,8,H1,f);
    fwrite(m->W2,8,H1*H2,f);   fwrite(m->b2,8,H2,f);
    fwrite(m->W3,8,H2*OUT,f);  fwrite(m->b3,8,OUT,f);
    if (USE_SKIP) { fwrite(m->Ws,8,IN*OUT,f); fwrite(m->bs,8,OUT,f); }
    fwrite(m->mW1,8,IN*H1,f);  fwrite(m->mb1,8,H1,f);
    fwrite(m->mW2,8,H1*H2,f);  fwrite(m->mb2,8,H2,f);
    fwrite(m->mW3,8,H2*OUT,f); fwrite(m->mb3,8,OUT,f);
    if (USE_SKIP) { fwrite(m->mWs,8,IN*OUT,f); fwrite(m->mbs,8,OUT,f); }
    int ok = ferror(f)==0;
    fclose(f);
    return ok ? 0 : -1;
}

static int load_state(const char* path, model* m,
                      double* muX, double* sdX, double* muY, double* sdY,
                      long* step, double* best_mse){
    FILE* f=fopen(path,"rb"); if(!f) return -1;
    uint32_t magic=0; size_t dims[5];
    if (fread(&magic,sizeof magic,1,f)!=1 ||
        (magic!=CKPT_MAGIC && magic!=CKPT_MAGIC_V2)) { fclose(f); return -1; }
    int has_skip = (magic==CKPT_MAGIC_V2);
    if (fread(dims,sizeof dims,1,f)!=1) { fclose(f); return -1; }
    if (dims[0]!=IN||dims[1]!=OUT||dims[2]!=H1||dims[3]!=H2)
        { fprintf(stderr,"FATAL: checkpoint dims mismatch: ckpt IN=%zu OUT=%zu "
                          "H1=%zu H2=%zu vs requested IN=%zu OUT=%zu H1=%zu H2=%zu\n",
                          dims[0],dims[1],dims[2],dims[3],
                          IN,OUT,H1,H2); exit(2); }
    if (dims[4]!=BATCH)
        fprintf(stderr, "note: checkpoint BATCH=%zu, resuming with BATCH=%zu\n", dims[4], BATCH);
    long st; double bm; uint64_t rs;
    if (fread(&st,sizeof st,1,f)!=1 || fread(&bm,sizeof bm,1,f)!=1 ||
        fread(&rs,sizeof rs,1,f)!=1) { fclose(f); return -1; }
    if (fread(muX,8,IN,f)!=IN) { fclose(f); return -1; }
    if (fread(sdX,8,IN,f)!=IN) { fclose(f); return -1; }
    if (fread(muY,8,OUT,f)!=OUT) { fclose(f); return -1; }
    if (fread(sdY,8,OUT,f)!=OUT) { fclose(f); return -1; }
    if (fread(m->W1,8,IN*H1,f)!=IN*H1) { fclose(f); return -1; }
    if (fread(m->b1,8,H1,f)!=H1) { fclose(f); return -1; }
    if (fread(m->W2,8,H1*H2,f)!=H1*H2) { fclose(f); return -1; }
    if (fread(m->b2,8,H2,f)!=H2) { fclose(f); return -1; }
    if (fread(m->W3,8,H2*OUT,f)!=H2*OUT) { fclose(f); return -1; }
    if (fread(m->b3,8,OUT,f)!=OUT) { fclose(f); return -1; }
    if (has_skip) {
        if (fread(m->Ws,8,IN*OUT,f)!=IN*OUT || fread(m->bs,8,OUT,f)!=OUT)
            { fclose(f); return -1; }
    }
    if (fread(m->mW1,8,IN*H1,f)!=IN*H1) { fclose(f); return -1; }
    if (fread(m->mb1,8,H1,f)!=H1) { fclose(f); return -1; }
    if (fread(m->mW2,8,H1*H2,f)!=H1*H2) { fclose(f); return -1; }
    if (fread(m->mb2,8,H2,f)!=H2) { fclose(f); return -1; }
    if (fread(m->mW3,8,H2*OUT,f)!=H2*OUT) { fclose(f); return -1; }
    if (fread(m->mb3,8,OUT,f)!=OUT) { fclose(f); return -1; }
    if (has_skip) {
        if (fread(m->mWs,8,IN*OUT,f)!=IN*OUT || fread(m->mbs,8,OUT,f)!=OUT)
            { fclose(f); return -1; }
    }
    fclose(f);
    g_step=(size_t)st; *step=st; *best_mse=bm; rng_state=rs;
    m->T_valid=0;   /* weights replaced: cached transposes are stale */
    return 0;
}

/* Weight-only warm start: load params + normalization from a same-shape
 * checkpoint, but leave optimizer moments, RNG, step and best_mse fresh. */
static int load_init(const char* path, model* m,
                     double* muX, double* sdX, double* muY, double* sdY){
    FILE* f=fopen(path,"rb"); if(!f) return -1;
    uint32_t magic=0; size_t dims[5];
    if (fread(&magic,sizeof magic,1,f)!=1 ||
        (magic!=CKPT_MAGIC && magic!=CKPT_MAGIC_V2)) { fclose(f); return -1; }
    int has_skip = (magic==CKPT_MAGIC_V2);
    if (fread(dims,sizeof dims,1,f)!=1) { fclose(f); return -1; }
    if (dims[1]!=OUT||dims[2]!=H1||dims[3]!=H2)
        { fprintf(stderr,"FATAL: init-from dims mismatch: ckpt OUT=%zu H1=%zu H2=%zu "
                          "vs requested OUT=%zu H1=%zu H2=%zu (IN=%zu ckpt IN=%zu)\n",
                          dims[1],dims[2],dims[3],OUT,H1,H2,IN,dims[0]); exit(2); }
    if (dims[0]!=IN)
        { fprintf(stderr,"FATAL: init-from dims mismatch: ckpt IN=%zu vs requested IN=%zu\n",
                          dims[0],IN); exit(2); }
    long st; double bm; uint64_t rs;
    if (fread(&st,sizeof st,1,f)!=1 || fread(&bm,sizeof bm,1,f)!=1 ||
        fread(&rs,sizeof rs,1,f)!=1) { fclose(f); return -1; }
    if (fread(muX,8,IN,f)!=IN || fread(sdX,8,IN,f)!=IN ||
        fread(muY,8,OUT,f)!=OUT || fread(sdY,8,OUT,f)!=OUT) { fclose(f); return -1; }
    if (fread(m->W1,8,IN*H1,f)!=IN*H1 || fread(m->b1,8,H1,f)!=H1 ||
        fread(m->W2,8,H1*H2,f)!=H1*H2 || fread(m->b2,8,H2,f)!=H2 ||
        fread(m->W3,8,H2*OUT,f)!=H2*OUT || fread(m->b3,8,OUT,f)!=OUT)
        { fclose(f); return -1; }
    if (has_skip) {
        if (fread(m->Ws,8,IN*OUT,f)!=IN*OUT || fread(m->bs,8,OUT,f)!=OUT)
            { fclose(f); return -1; }
    }
    fclose(f);
    m->T_valid=0;   /* weights replaced: cached transposes are stale */
    return 0;
}

/* ---- export with normalization folded into weights (raw in/out) ---- */
static int export_lancius(const model* m, const char* path, size_t rows,
                          const double* muX, const double* sdX,
                          const double* muY, const double* sdY){
    if (rows < 1) rows = 1;
    /* Folded modes physically slice the masked columns out of the
       exported first layer instead of relying on zero weight rows:
       NaN/Inf at a masked raw coordinate must not leak (NaN*0 is NaN). */
    int folded = (INPAINT || MASK_INPUT) && NMASK > 0;
    size_t ncol = IN;
    if (folded) {
        ncol = 0;
        for (size_t k = 0; k < IN; k++) if (!is_masked(k)) ncol++;
        if (ncol == 0) {
            fprintf(stderr, "export: all %zu inputs are masked\n", IN);
            return -1;
        }
    }
    double* W1f=xcalloc(ncol*H1,8,"W1f"); double* b1f=xcalloc(H1,8,"b1f");
    double* W3f=xcalloc(H2*OUT,8,"W3f"); double* b3f=xcalloc(OUT,8,"b3f");
    double* Wsf=USE_SKIP?xcalloc(ncol*OUT,8,"Wsf"):NULL;
    double* bsf=USE_SKIP?xcalloc(OUT,8,"bsf"):NULL;
    size_t cc = 0;
    for (size_t k = 0; k < IN; k++) {
        if (folded && is_masked(k)) continue;
        for (size_t j = 0; j < H1; j++)
            W1f[cc*H1+j] = m->W1[k*H1+j] / sdX[k];
        cc++;
    }
    for (size_t j = 0; j < H1; j++) {
        double s = m->b1[j];
        for (size_t k = 0; k < IN; k++)
            if (!((INPAINT || MASK_INPUT) && is_masked(k)))
                s -= (muX[k]/sdX[k]) * m->W1[k*H1+j];
        b1f[j] = s;
    }
    if (USE_SKIP) {
        size_t cs = 0;
        for (size_t k = 0; k < IN; k++) {
            if (folded && is_masked(k)) continue;
            for (size_t c = 0; c < OUT; c++)
                Wsf[cs*OUT+c] = m->Ws[k*OUT+c] / sdX[k] * sdY[c];
            cs++;
        }
        for (size_t c = 0; c < OUT; c++) {
            double s = m->bs[c];
            for (size_t k = 0; k < IN; k++)
                if (!((INPAINT || MASK_INPUT) && is_masked(k)))
                    s -= (muX[k]/sdX[k]) * m->Ws[k*OUT+c];
            bsf[c] = s * sdY[c];
        }
    }
    for (size_t j = 0; j < H2; j++)
        for (size_t c = 0; c < OUT; c++)
            W3f[j*OUT+c] = m->W3[j*OUT+c] * sdY[c];
    for (size_t c = 0; c < OUT; c++) b3f[c] = m->b3[c]*sdY[c] + muY[c];

    lancius_graph* g = lancius_graph_create();
    if (!g) { free(W1f);free(b1f);free(W3f);free(b3f);free(Wsf);free(bsf);
              return -1; }
    lancius_node* Xn  = lancius_input(g, rows, IN);
    lancius_node* W1n = lancius_input(g, ncol, H1);
    lancius_node* b1n = lancius_input(g, 1, H1);
    lancius_node* W2n = lancius_input(g, H1, H2);
    lancius_node* b2n = lancius_input(g, 1, H2);
    lancius_node* W3n = lancius_input(g, H2, OUT);
    lancius_node* b3n = lancius_input(g, 1, OUT);
    lancius_node* Wsn = USE_SKIP ? lancius_input(g, ncol, OUT) : NULL;
    lancius_node* bsn = USE_SKIP ? lancius_input(g, 1, OUT) : NULL;
    lancius_node* Xuse = Xn;
    if (Xn && folded) {
        lancius_node* parts[128];
        uint32_t nparts = 0;
        size_t k = 0, covered = 0;
        while (k < IN && nparts < 128) {
            if (is_masked(k)) { k++; continue; }
            size_t s = k;
            while (k < IN && !is_masked(k)) k++;
            parts[nparts] = lancius_slice(g, Xn, 1, (uint32_t)s,
                                          (uint32_t)(k - s));
            if (!parts[nparts]) break;
            covered += k - s;
            nparts++;
        }
        Xuse = (nparts > 0 && covered == ncol)
             ? lancius_concat(g, (const lancius_node* const*)parts,
                              nparts, 1) : NULL;
    }
    if (!Xn||!W1n||!b1n||!W2n||!b2n||!W3n||!b3n||!Xuse
        || (USE_SKIP && (!Wsn || !bsn))) {
        lancius_graph_destroy(g); free(W1f);free(b1f);free(W3f);free(b3f);
        free(Wsf);free(bsf); return -1;
    }
    lancius_node_bind_external(W1n, W1f);
    lancius_node_bind_external(b1n, b1f);
    lancius_node_bind_external(W2n, m->W2);
    lancius_node_bind_external(b2n, m->b2);
    lancius_node_bind_external(W3n, W3f);
    lancius_node_bind_external(b3n, b3f);
    if (USE_SKIP) { lancius_node_bind_external(Wsn, Wsf);
                    lancius_node_bind_external(bsn, bsf); }
    lancius_node* h1 = act_node(g, lancius_add(g, lancius_matmul(g, Xuse, W1n), b1n));
    lancius_node* h2 = act_node(g, lancius_add(g, lancius_matmul(g, h1, W2n), b2n));
    lancius_node* z3 = lancius_add(g, lancius_matmul(g, h2, W3n), b3n);
    if (USE_SKIP && z3)
        z3 = lancius_add(g, z3,
                         lancius_add(g, lancius_matmul(g, Xuse, Wsn), bsn));
    if (z3 && OBJECTIVE_BCE) z3 = lancius_sigmoid(g, z3);
    if (!h1 || !h2 || !z3) {
        lancius_graph_destroy(g); free(W1f);free(b1f);free(W3f);free(b3f);
        free(Wsf);free(bsf); return -1;
    }
    lancius_optimize_fusion(g);
    int rc = lancius_graph_save(g, path);
    if (rc != 0) fprintf(stderr, "lancius_graph_save failed: %s\n",
                         lancius_error_string(lancius_get_error()));
    lancius_graph_destroy(g);
    free(W1f);free(b1f);free(W3f);free(b3f);free(Wsf);free(bsf);
    return rc;
}

static int verify_lancius(const char* path, const model* m,
                          const double* Xraw, size_t n,
                          const double* muX, const double* sdX,
                          const double* muY, const double* sdY){
    lancius_graph* g = lancius_graph_load(path);
    if (!g) { fprintf(stderr, "load %s failed: %s\n", path,
                      lancius_error_string(lancius_get_error())); return -1; }
    lancius_node* Xn = NULL;
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* nd = g->nodes[i];
        if (nd && nd->op == LANCIUS_OP_INPUT && nd->ndim == 2 &&
            nd->shape[0] == n && nd->shape[1] == IN) { Xn = nd; break; }
    }
    if (!Xn) { fprintf(stderr, "no [%zu,%zu] INPUT in %s\n", n, IN, path);
               lancius_graph_destroy(g); return -1; }
    lancius_arena* ar = lancius_arena_create(256u*1024u*1024u);
    if (!ar) { lancius_graph_destroy(g); return -1; }
    lancius_node_bind_external(Xn, (double *)(void *)Xraw);
    lancius_schedule* sch = lancius_ir_schedule(g);
    if (!sch) { lancius_arena_destroy(ar); lancius_graph_destroy(g); return -1; }
    lancius_schedule_execute(sch, ar);
    if ((int)lancius_get_error() != 0) {
        lancius_schedule_destroy(sch); lancius_arena_destroy(ar);
        lancius_graph_destroy(g); return -1;
    }
    lancius_node* out = NULL;
    for (uint32_t i = 0; i < g->node_count && !out; i++) {
        lancius_node* nd = g->nodes[i];
        if (!nd || !nd->runtime_data || nd->ndim != 2) continue;
        if (nd->op == LANCIUS_OP_INPUT || nd->op == LANCIUS_OP_CONST) continue;
        if (nd->shape[0] != n || nd->shape[1] != OUT) continue;
        int consumed = 0;
        for (uint32_t j = 0; j < g->node_count && !consumed; j++) {
            lancius_node* mm = g->nodes[j];
            if (!mm || !mm->inputs) continue;
            for (uint32_t c = 0; c < mm->input_count; c++)
                if (mm->inputs[c] == nd) { consumed = 1; break; }
        }
        if (!consumed) out = nd;
    }
    if (!out) { fprintf(stderr, "no unconsumed [n,%zu] node\n", OUT);
                lancius_schedule_destroy(sch); lancius_arena_destroy(ar);
                lancius_graph_destroy(g); return -1; }
    /* Reference: normalize -> net -> denormalize, in raw space. */
    double* Xn2=(double *)(void *)malloc(n*IN*sizeof(double));
    double* ref=(double *)(void *)malloc(n*OUT*sizeof(double));
    if (!Xn2 || !ref) { free(Xn2); free(ref);
        lancius_schedule_destroy(sch); lancius_arena_destroy(ar);
        lancius_graph_destroy(g); return -1; }
    for (size_t i = 0; i < n*IN; i++) Xn2[i] = (Xraw[i]-muX[i%IN])/sdX[i%IN];
    if (INPAINT || MASK_INPUT)
        for (size_t i = 0; i < n; i++)
            for (int q = 0; q < NMASK; q++) Xn2[i*IN+MASKC[q]] = 0.0;
    fwd_norm(m, Xn2, n, ref);
    free(Xn2);
    double worst = 0.0, worst_rel = 0.0;
    for (size_t i = 0; i < n*OUT; i++) {
        double r = activate_out(ref[i])*sdY[i%OUT] + muY[i%OUT];
        double d = fabs(r - out->runtime_data[i]);
        double rel = d / (1.0 + fabs(r));
        if (d > worst) worst = d;
        if (rel > worst_rel) worst_rel = rel;
    }
    free(ref);
    lancius_schedule_destroy(sch);
    lancius_arena_destroy(ar);
    lancius_graph_destroy(g);
    printf("verify-lancius: max|diff| = %.3e maxrel = %.3e\n", worst, worst_rel);
    return (worst_rel > 1e-12) ? -1 : 0;
}

/* ---- stats / shuffle ---- */
static void fit_stats(const double* v, size_t n, size_t dim, double* mu, double* sd){
    for (size_t k = 0; k < dim; k++) mu[k] = 0.0;
    for (size_t i = 0; i < n*dim; i++) mu[i%dim] += v[i];
    for (size_t k = 0; k < dim; k++) mu[k] /= (double)n;
    for (size_t k = 0; k < dim; k++) sd[k] = 0.0;
    for (size_t i = 0; i < n*dim; i++) { double d = v[i]-mu[i%dim]; sd[i%dim] += d*d; }
    for (size_t k = 0; k < dim; k++) {
        sd[k] = sqrt(sd[k]/(double)n);
        if (!(sd[k] > 1e-12)) sd[k] = 1.0;
    }
}

static void apply_stats(double* v, size_t n, size_t dim, const double* mu, const double* sd){
    for (size_t i = 0; i < n*dim; i++) v[i] = (v[i]-mu[i%dim])/sd[i%dim];
}

static void shuffle_idx(size_t* idx, size_t n){
    for(size_t i=n;i>1;i--){
        size_t j=(size_t)(u01()*(double)i);
        size_t t=idx[i-1]; idx[i-1]=idx[j]; idx[j]=t;
    }
}

/* ---- main ---- */
int main(int argc, char** argv){
    setvbuf(stdout, NULL, _IOLBF, 0);
    const char* dir = NULL;
    const char* export_path = NULL;
    const char* resume_path = NULL;
    const char* init_from = NULL;
    const char* save_dir = ".";
    int do_verify_rt = 0;
    size_t lancius_rows = 1;
    size_t ntrain=0, nval=0, ntest=0;

    int nposarg = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--seed") && i+1 < argc) SEED=(unsigned)strtoul(argv[++i],NULL,10);
        else if (!strcmp(argv[i], "--lr") && i+1 < argc) LR=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--lr-min") && i+1 < argc) LR_MIN_FRAC=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--wd") && i+1 < argc) WD=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--mom") && i+1 < argc) MOM=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--clip") && i+1 < argc) CLIP=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--warmup-frac") && i+1 < argc) WARMUP_FRAC=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--tol") && i+1 < argc) TOL=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--early-stop-patience") && i+1 < argc) EARLY_STOP_PATIENCE=atoi(argv[++i]);
        else if (!strcmp(argv[i], "--early-stop-min-delta") && i+1 < argc) EARLY_STOP_MIN_DELTA=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--autoencode")) AUTOENCODE=1;
        else if (!strcmp(argv[i], "--inpaint")) INPAINT=1;
        else if (!strcmp(argv[i], "--inpaint-coords") && i+1 < argc) {
            INPAINT=1;
            parse_mask_coords(argv[++i], "--inpaint-coords");
        }
        else if (!strcmp(argv[i], "--mask-inputs") && i+1 < argc) {
            MASK_INPUT=1;
            parse_mask_coords(argv[++i], "--mask-inputs");
        }
        else if (!strcmp(argv[i], "--no-normalize")) NORMALIZE=0;
        else if (!strcmp(argv[i], "--cores") && i+1 < argc) {
            int ncores = atoi(argv[++i]);
            if (ncores > 0) omp_set_num_threads(ncores);
        }
        else if (!strcmp(argv[i], "--export-lancius") && i+1 < argc) export_path=argv[++i];
        else if (!strcmp(argv[i], "--export-only")) EXPORT_ONLY=1;
        else if (!strcmp(argv[i], "--lancius-rows") && i+1 < argc) lancius_rows=(size_t)strtoul(argv[++i],NULL,10);
        else if (!strcmp(argv[i], "--verify-lancius")) do_verify_rt=1;
        else if (!strcmp(argv[i], "--resume") && i+1 < argc) resume_path=argv[++i];
        else if (!strcmp(argv[i], "--init-from") && i+1 < argc) init_from=argv[++i];
        else if (!strcmp(argv[i], "--bce")) OBJECTIVE_BCE=1;
        else if (!strcmp(argv[i], "--skip")) USE_SKIP=1;
        else if (!strcmp(argv[i], "--act") && i+1 < argc) {
            const char* a=argv[++i];
            if (!strcmp(a,"tanh")) ACT_KIND=0;
            else if (!strcmp(a,"relu")) ACT_KIND=1;
            else if (!strcmp(a,"gelu")) ACT_KIND=2;
            else if (!strcmp(a,"swish")) ACT_KIND=3;
            else die("--act must be tanh, relu, gelu or swish");
        }
        else if (!strcmp(argv[i], "--save-dir") && i+1 < argc) save_dir=argv[++i];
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
    if (!dir) {
        fprintf(stderr,
        "usage: train_create <dir> [H1 H2 EPOCHS BATCH]\n"
        "  [--seed N] [--lr L] [--lr-min frac] [--wd f] [--mom f] [--clip f]\n"
        "  [--warmup-frac f] [--tol f] [--autoencode] [--inpaint] [--inpaint-coords \"53,57,61\"]\n"
        "  [--mask-inputs \"53,57,61\"] [--no-normalize]\n"
        "  [--early-stop-patience N] [--early-stop-min-delta f]\n"
        "  [--resume PATH] [--save-dir D] [--init-from PATH] [--bce] [--skip]\n"
        "  [--export-lancius PATH] [--export-only] [--lancius-rows N] [--verify-lancius]\n"
        "\n"
        "Creation trainer: IN -> H1 -> H2 -> OUT (linear), MSE loss by default.\n"
        "--bce switches to BCE-with-logits on raw 0/1 predicate targets.\n"
        "--skip adds a linear input->output path (exact-arithmetic aid).\n"
        "--act tanh|relu|gelu|swish selects the hidden activation (default tanh).\n"
        "Trains models that CREATE outputs (conditional generation or\n"
        "autoencoding), unlike the judgement (classifier) trainers.\n");
        return 2;
    }
    if (resume_path && init_from) die("--resume and --init-from are mutually exclusive");
    if (OBJECTIVE_BCE && (AUTOENCODE || INPAINT))
        die("--bce is for conditional predicate targets only (not autoencode/inpaint)");
    if (BATCH == 0 || EPOCHS <= 0 || H1 == 0 || H2 == 0) die("H1/H2/BATCH/EPOCHS must be positive");
    if (!isfinite(LR) || LR <= 0.0) die("--lr must be finite and > 0");
    if (!isfinite(LR_MIN_FRAC) || LR_MIN_FRAC < 0.0 || LR_MIN_FRAC > 1.0)
        die("--lr-min must be a fraction in [0,1]");
    if (!isfinite(MOM) || MOM < 0.0 || MOM >= 1.0) die("--mom must be in [0,1)");
    if (!isfinite(WD) || WD < 0.0) die("--wd must be finite and >= 0");
    if (!isfinite(CLIP) || CLIP <= 0.0) die("--clip must be finite and > 0");
    if (!isfinite(WARMUP_FRAC) || WARMUP_FRAC < 0.0 || WARMUP_FRAC >= 1.0)
        die("--warmup-frac must be in [0,1)");
    if (!isfinite(TOL) || TOL < 0.0) die("--tol must be finite and >= 0");
    if (EARLY_STOP_PATIENCE < 0) die("--early-stop-patience must be >= 0");
    if (!isfinite(EARLY_STOP_MIN_DELTA) || EARLY_STOP_MIN_DELTA < 0.0)
        die("--early-stop-min-delta must be finite and >= 0");

    if ((INPAINT || MASK_INPUT) && NMASK == 0) {
        MASKC[0]=53; MASKC[1]=57; MASKC[2]=61; NMASK=3;
    }
    read_hdr(dir, &IN, &OUT, &ntrain, &nval, &ntest);
    if (INPAINT || MASK_INPUT) for (int q = 0; q < NMASK; q++)
        if (MASKC[q] < 0 || MASKC[q] >= (int)IN)
            die("--inpaint-coords/--mask-inputs: coord out of range for FEAT");
    if (ntrain == 0 || nval == 0 || ntest == 0) die("empty split in corpus.hdr");

    corpus tr = load_split(dir, "train", ntrain);
    corpus va = load_split(dir, "val", nval);
    corpus te = load_split(dir, "test", ntest);

    if (mkdir(save_dir, 0777) != 0) {
        struct stat st;
        if (stat(save_dir, &st) != 0 || !S_ISDIR(st.st_mode))
            die2("cannot create --save-dir", save_dir);
    }
    rseed((uint64_t)SEED ^ 0x5EEDu);
    model m; minit(&m);
    double* muX=xcalloc(IN,8,"muX"); double* sdX=xcalloc(IN,8,"sdX");
    double* muY=xcalloc(OUT,8,"muY"); double* sdY=xcalloc(OUT,8,"sdY");
    long ckpt_step=0; double ckpt_best=INFINITY;
    int has_ckpt = 0;
    int has_stats = 0;
    char ckpt_last[1024]; snprintf(ckpt_last,sizeof ckpt_last,"%s/last.bin",save_dir);
    if (resume_path) {
        if (load_state(resume_path, &m, muX, sdX, muY, sdY, &ckpt_step, &ckpt_best) != 0)
            die("resume: cannot load checkpoint");
        has_ckpt = 1; has_stats = 1;
        printf("resuming from %s (step=%ld best_mse=%.6g)\n", resume_path, ckpt_step, ckpt_best);
    } else if (init_from) {
        if (load_init(init_from, &m, muX, sdX, muY, sdY) != 0)
            die("init-from: cannot load checkpoint");
        has_stats = 1;
        printf("initializing weights from %s (fresh optimizer/step)\n", init_from);
    } else if (fsize(ckpt_last) >= 0) {
        if (load_state(ckpt_last, &m, muX, sdX, muY, sdY, &ckpt_step, &ckpt_best) == 0) {
            has_ckpt = 1; has_stats = 1;
            printf("auto-resuming from %s (step=%ld best_mse=%.6g); "
                   "use a fresh --save-dir to train from scratch\n",
                   ckpt_last, ckpt_step, ckpt_best);
        } else {
            fprintf(stderr, "WARN: ignoring incompatible or unreadable %s\n", ckpt_last);
        }
    }
    if (OBJECTIVE_BCE) {
        for (size_t k = 0; k < OUT; k++) { muY[k]=0.0; sdY[k]=1.0; }
    }
    if (!has_stats) {
        if (NORMALIZE) {
            fit_stats(tr.X, tr.n, IN, muX, sdX);
            if (AUTOENCODE || INPAINT) { memcpy(muY, muX, OUT*sizeof(double)); memcpy(sdY, sdX, OUT*sizeof(double)); }
            else if (OBJECTIVE_BCE) { for (size_t k = 0; k < OUT; k++) { muY[k]=0.0; sdY[k]=1.0; } }
            else fit_stats(tr.Y, tr.n, OUT, muY, sdY);
        } else {
            for (size_t k = 0; k < IN; k++) { muX[k]=0.0; sdX[k]=1.0; }
            for (size_t k = 0; k < OUT; k++) { muY[k]=0.0; sdY[k]=1.0; }
        }
    }
    if (EXPORT_ONLY) {
        if (!export_path) die("--export-only requires --export-lancius");
        if (!has_ckpt) die("--export-only: no checkpoint in --save-dir");
        char bestp[1024];
        snprintf(bestp, sizeof bestp, "%s/best.bin", save_dir);
        if (fsize(bestp) < 0) die2("--export-only: best.bin missing", bestp);
        if (load_state(bestp, &m, muX, sdX, muY, sdY,
                       &ckpt_step, &ckpt_best) != 0)
            die2("--export-only: cannot load", bestp);
        printf("export-only: %s (step=%ld best_mse=%.6g)\n",
               bestp, ckpt_step, ckpt_best);
        size_t erows = lancius_rows < te.n ? lancius_rows : te.n;
        if (erows < 1) erows = 1;
        if (export_lancius(&m, export_path, erows, muX, sdX, muY, sdY) != 0)
            die("export-lancius failed");
        printf("exported %s (%zu rows, normalization folded: raw-in/raw-out)\n",
               export_path, erows);
        if (do_verify_rt) {
            size_t vn = erows;
            int vrc = verify_lancius(export_path, &m, te.X, vn,
                                     muX, sdX, muY, sdY);
            if (vrc != 0) die("verify-lancius failed");
        }
        mfree(&m);
        free(muX); free(sdX); free(muY); free(sdY);
        free(tr.X); free(tr.Y); free(va.X); free(va.Y);
        free(te.X); free(te.Y);
        return 0;
    }
    /* Apply (checkpoint stats win on resume, before any transform). */
    apply_stats(tr.X, tr.n, IN, muX, sdX);
    apply_stats(va.X, va.n, IN, muX, sdX);
    apply_stats(te.X, te.n, IN, muX, sdX);
    if (!AUTOENCODE && !INPAINT) {
        apply_stats(tr.Y, tr.n, OUT, muY, sdY);
        apply_stats(va.Y, va.n, OUT, muY, sdY);
        apply_stats(te.Y, te.n, OUT, muY, sdY);
    }

    ARENA = lancius_arena_create(256u*1024u*1024u);
    if (!ARENA) die("arena");
    tgraph_build(&m);
    grad_registry(&m);

    if (has_ckpt && (ckpt_step < 0 || !isfinite(ckpt_best)))
        die("resume checkpoint has invalid step or best");
    double best_mse = has_ckpt ? ckpt_best : INFINITY;
    int saved_best_this_run = 0;
    int epochs_since_improvement = 0;
    size_t* idx=(size_t*)xcalloc(tr.n,sizeof(size_t),"idx");
    for (size_t i = 0; i < tr.n; i++) idx[i]=i;
    size_t steps_per_epoch = tr.n / BATCH;
    if (steps_per_epoch == 0) die("train split smaller than one batch (partial batches are dropped)");
    int total_steps = EPOCHS * (int)steps_per_epoch;
    size_t start_epoch = 0;
    if (has_ckpt) {
        start_epoch = (size_t)ckpt_step / steps_per_epoch;
        if (start_epoch > (size_t)EPOCHS) start_epoch = (size_t)EPOCHS;
        size_t rolled = start_epoch * steps_per_epoch;
        if (rolled < (size_t)ckpt_step)
            printf("resume: rolling step %ld back to epoch boundary %zu\n", ckpt_step, rolled);
        g_step = rolled;
    }
    printf("================================================================\n");
    printf("  Lancius CREATION trainer  %zu -> %zu -> %zu -> %zu (%s)\n"
           "  (%.3fM params)  %s objective, %s act, linear creation head\n"
           "  schedule: steps/epoch=%zu total=%d (partial tail batch dropped)\n"
           "================================================================\n",
           IN, H1, H2, OUT,
           INPAINT ? "inpaint"
                   : (MASK_INPUT ? "conditional, masked inputs"
                                 : (AUTOENCODE ? "autoencode" : "conditional")),
           (double)nparams()/1e6,
           OBJECTIVE_BCE ? "BCE-with-logits" : "MSE",
           ACT_KIND == 1 ? "relu" : (ACT_KIND == 2 ? "gelu"
               : (ACT_KIND == 3 ? "swish" : "tanh")),
           steps_per_epoch, total_steps);

    char path_best[1024], path_last[1024];
    snprintf(path_best,sizeof path_best,"%s/best.bin",save_dir);
    snprintf(path_last,sizeof path_last,"%s/last.bin",save_dir);

    for (int ep = (int)start_epoch; ep < EPOCHS; ep++) {
        shuffle_idx(idx, tr.n);
        double epoch_loss_sum = 0.0; size_t epoch_steps = 0;
        for (size_t s = 0; s + BATCH <= tr.n; s += BATCH) {
            for (size_t i = 0; i < BATCH; i++) {
                size_t ri = idx[s+i];
                memcpy(m.Xb + i*IN, tr.X + ri*IN, IN*sizeof(double));
                if (AUTOENCODE || INPAINT) memcpy(m.Tb + i*OUT, m.Xb + i*IN, OUT*sizeof(double));
                else memcpy(m.Tb + i*OUT, tr.Y + ri*OUT, OUT*sizeof(double));
                if (INPAINT || MASK_INPUT)
                    for (int q = 0; q < NMASK; q++) m.Xb[i*IN+MASKC[q]] = 0.0;
            }
            double loss = step_model(&m);
            epoch_loss_sum += loss;
            epoch_steps++;
            int warmup_steps = (int)(WARMUP_FRAC * (double)total_steps);
            if (g_step > (size_t)INT_MAX) die("global step exceeds scheduler range");
            double lr = lancius_lr_warmup_cosine((int)g_step, warmup_steps,
                                                 total_steps, LR, LR * LR_MIN_FRAC);
            apply_step(&m, lr);
            g_step++;
            if (epoch_steps % 100 == 0)
                printf("  epoch %d step %zu mse=%.6f lr=%.6g\n", ep+1, epoch_steps, loss, lr);
        }
        double epoch_mse = epoch_steps ? epoch_loss_sum/(double)epoch_steps : 0.0;

        cmet vm;
        eval_create_norm(&m, &va, muY, sdY, &vm);
        printf("epoch %2d/%d train_mse=%.6f  val MSE=%.6g MAE=%.6g within_tol=%.4f\n",
               ep+1, EPOCHS, epoch_mse, vm.mse, vm.mae, vm.within_tol);

        int improved = 0;
        if (vm.mse < best_mse * (1.0 - EARLY_STOP_MIN_DELTA)) {
            improved = 1;
            best_mse = vm.mse;
            if (save_state(path_best, &m, muX, sdX, muY, sdY, (long)g_step, best_mse) == 0)
                saved_best_this_run = 1;
            else
                fprintf(stderr, "WARN: failed to save best.bin\n");
            printf("  -> new best (val MSE=%.6g)\n", best_mse);
        }
        if (save_state(path_last, &m, muX, sdX, muY, sdY, (long)g_step, best_mse) != 0)
            fprintf(stderr, "WARN: failed to save last.bin\n");
        /* Plateau early stopping: train until val MSE stops improving
         * by at least the relative floor for --early-stop-patience
         * consecutive epochs (the accuracy limit of this run). */
        if (EARLY_STOP_PATIENCE > 0) {
            if (improved) epochs_since_improvement = 0;
            else epochs_since_improvement++;
            if (epochs_since_improvement >= EARLY_STOP_PATIENCE) {
                printf("early stopping at epoch %d/%d: val MSE plateau "
                       "(no >%.3g relative improvement for %d epochs)\n",
                       ep+1, EPOCHS, EARLY_STOP_MIN_DELTA, EARLY_STOP_PATIENCE);
                break;
            }
        }
    }

    if (saved_best_this_run && fsize(path_best) >= 0) {
        long st; double bm;
        if (load_state(path_best, &m, muX, sdX, muY, sdY, &st, &bm) == 0)
            printf("loaded best.bin (step=%ld val_mse=%.6g) for final eval\n", st, bm);
        else
            fprintf(stderr, "WARN: best.bin incompatible; evaluating current state\n");
    }
    /* Final creations on test (raw): normalize, create, denormalize. */
    cmet tm;
    {
        double* Yp=(double *)(void *)malloc(te.n*OUT*sizeof(double));
        if (!Yp) die("eval buffers");
        if (INPAINT || MASK_INPUT) {
            double* Xm=(double *)(void *)malloc(te.n*IN*sizeof(double));
            if (!Xm) die("eval buffers");
            memcpy(Xm, te.X, te.n*IN*sizeof(double));
            for (size_t r = 0; r < te.n; r++)
                for (int q = 0; q < NMASK; q++) Xm[r*IN+MASKC[q]] = 0.0;
            fwd_norm(&m, Xm, te.n, Yp);
            free(Xm);
        } else {
            fwd_norm(&m, te.X, te.n, Yp);
        }
        memset(&tm, 0, sizeof tm); tm.n = te.n; tm.elems = te.n*OUT;
        const double* T = (AUTOENCODE || INPAINT) ? te.X : te.Y;
        for (size_t i = 0; i < te.n*OUT; i++) {
            double pred_raw = activate_out(Yp[i])*sdY[i%OUT] + muY[i%OUT];
            double tgt_raw = T[i]*sdY[i%OUT] + muY[i%OUT];
            double err = pred_raw - tgt_raw;
            tm.mse += err*err; tm.mae += fabs(err);
            if (fabs(err) <= TOL) tm.within_tol += 1.0;
        }
        /* Show the first few creations target-vs-created (raw units). */
        size_t show = te.n < 3 ? te.n : 3;
        for (size_t r = 0; r < show; r++) {
            printf("created[%zu] target:", r);
            for (size_t c = 0; c < OUT; c++)
                printf(" %.4f", T[r*OUT+c]*sdY[c] + muY[c]);
            printf("  created:");
            for (size_t c = 0; c < OUT; c++)
                printf(" %.4f", activate_out(Yp[r*OUT+c])*sdY[c] + muY[c]);
            printf("\n");
        }
        free(Yp);
        tm.mse /= (double)tm.elems; tm.mae /= (double)tm.elems;
        tm.within_tol /= (double)tm.elems;
    }
    printf("================================================================\n");
    printf("FINAL test creations: MSE=%.9g MAE=%.9g within_tol(%.3g)=%.4f\n",
           tm.mse, tm.mae, TOL, tm.within_tol);
    printf("================================================================\n");

    if (export_path) {
        size_t erows = lancius_rows < te.n ? lancius_rows : te.n;
        if (erows < 1) erows = 1;
        if (export_lancius(&m, export_path, erows, muX, sdX, muY, sdY) != 0)
            die("export failed");
        printf("exported %s (%zu rows, normalization folded: raw-in/raw-out)\n",
               export_path, erows);
        if (do_verify_rt) {
            /* verify on RAW test inputs (first erows rows) */
            size_t vn = erows;
            /* te.X is normalized in memory; rebuild raw for the first vn rows */
            double* Xraw=(double *)(void *)malloc(vn*IN*sizeof(double));
            if (!Xraw) die("verify buffers");
            for (size_t i = 0; i < vn*IN; i++)
                Xraw[i] = te.X[i]*sdX[i%IN] + muX[i%IN];
            int vrc = verify_lancius(export_path, &m, Xraw, vn, muX, sdX, muY, sdY);
            free(Xraw);
            if (vrc != 0) die("verify-lancius failed");
        }
    }

    tgraph_free();
    mfree(&m);
    free(idx);
    free(muX); free(sdX); free(muY); free(sdY);
    free(tr.X); free(tr.Y); free(va.X); free(va.Y); free(te.X); free(te.Y);
    lancius_arena_destroy(ARENA);
    return 0;
}
