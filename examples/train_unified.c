/* Lancius UNIFIED trainer -- judgement and creation in ONE model.
 *
 * The judgement trainers (train_i6) learn to SCORE: features -> verdict
 * class.  The creation trainer (train_create) learns to PRODUCE:
 * context -> artifact.  This trainer trains both heads on a SHARED
 * trunk simultaneously, under one joint loss:
 *
 *   trunk:  X -> H1(tanh) -> H2(tanh)
 *   JUDGE head:  H2 -> 5 (linear) + smeared ordinal cross-entropy
 *   CREATE head: H2 -> IN (linear) + MSE reconstruction of X
 *   loss = CE_judge + lambda * MSE_create        (--lambda-create)
 *
 * The creation head is a decoder: the shared trunk must form a
 * representation that both judges correctly and can regenerate the
 * input artifact from.  (Conditional derivation creation needs
 * derivation targets the I6 corpus format does not carry; the
 * EMBEDDING op + autodiff now exist for a future sequence trainer.)
 *
 * ON-POLICY LOOP (--onpolicy-frac, default 0.25): at each epoch end the
 * creation head generates a feature vector for every train row; each
 * created vector is relabeled by the EXACT sparse-label oracle
 * (verifier5.i6_label_from_features semantics, reimplemented below);
 * rows where the JUDGE head's argmax disagrees with the oracle are
 * added to the next epoch's judge pool as hard negatives.  The judge
 * therefore trains on the generator's own current output distribution,
 * labeled by ground truth -- not by itself.  This is the principled
 * form of hard-negative mining: on-policy, oracle-labeled.
 *
 * Data: I6 corpus format (corpus.hdr + {train,val,test}.{X,L,S,A}.bin,
 * FEAT x 5 classes).  X is z-scored in memory with pinned --mu-sd or
 * train-fitted stats; a resumed checkpoint's stats win and are loaded
 * BEFORE normalization.  Partial tail batches are dropped (both losses
 * are means; padding would bias them).
 *
 * Export: --export-judge writes trunk+judge graph (normalized-input
 * contract, like train_i6); --export-create writes trunk+create graph
 * with normalization folded into weights (raw-in/raw-out, like
 * train_create).  --verify-lancius round-trips both.
 *
 * USAGE
 *   train_unified <dir> [H1 H2 EPOCHS BATCH]
 *        [--seed N] [--lr L] [--lr-min frac] [--wd f] [--mom f] [--clip f]
 *        [--warmup-frac f] [--label-smear f] [--lambda-create f]
 *        [--select judge|create] [--onpolicy-frac f]
 *        [--overall-repeat n] [--pos-repeat n] [--mu-sd PATH]
 *        [--resume PATH] [--save-dir D] [--cores N]
 *        [--export-judge PATH] [--export-create PATH]
 *        [--lancius-rows N] [--verify-lancius]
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

#define CKPT_MAGIC 0x31494E55u /* "UNI1" */
#define PI_2 3.14159265358979323846
#define NCLASS5 5

static void die(const char* m){ fprintf(stderr, "FATAL: %s\n", m); exit(2); }
static void die2(const char* m, const char* w){
    fprintf(stderr, "FATAL: %s (%s)\n", m, w); exit(2);
}
static void* xcalloc(size_t n, size_t sz, const char* what){
    void* p = calloc(n ? n : 1, sz);
    if (!p) { fprintf(stderr, "FATAL: oom %s\n", what); exit(2); }
    return p;
}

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
static size_t FEAT = 0, H1 = 128, H2 = 64, BATCH = 256;
static double LR = 7.8125e-6, LR_MIN_FRAC = 0.01, MOM = 0.9, WD = 1e-4;
static double CLIP = 5.0, WARMUP_FRAC = 0.03, LABEL_SMEAR = 0.2;
static double LAMBDA_CREATE = 1.0, ONPOLICY_FRAC = 0.25;
static int SELECT_CREATE = 0;
static size_t POS_REPEAT = 1, OVERALL_REPEAT = 2;
static int EPOCHS = 20;
static unsigned SEED = 20261026u;
static size_t g_step = 0;
static const double LEVEL[5] = {-1.0, -0.5, 0.0, 0.5, 1.0};
#define OUTC (FEAT) /* creation head reconstructs the input vector */

/* ---- corpus (I6 format) ---- */
typedef struct { size_t n; double* X; int* L; int* S; int* A; } corpus;

static long fsize(const char* p){
    struct stat st; return stat(p, &st) == 0 ? (long)st.st_size : -1;
}

static void read_hdr(const char* dir, size_t* feat, size_t* nclass,
                     size_t* ntrain, size_t* nval, size_t* ntest){
    char p[512]; snprintf(p, sizeof p, "%s/corpus.hdr", dir);
    FILE* f = fopen(p, "r");
    if (!f) die2("corpus.hdr missing", p);
    char line[128]; int seen = 0;
    while (fgets(line, sizeof line, f)) {
        char k[64]; long v;
        if (sscanf(line, "%63s %ld", k, &v) != 2) continue;
        if (v < 0) die2("corpus.hdr has a negative count", line);
        if      (!strcmp(k, "FEAT"))   { *feat = (size_t)v;    seen |= 1; }
        else if (!strcmp(k, "NCLASS")) { *nclass = (size_t)v;  seen |= 2; }
        else if (!strcmp(k, "NTRAIN")) { *ntrain = (size_t)v;  seen |= 4; }
        else if (!strcmp(k, "NVAL"))   { *nval = (size_t)v;    seen |= 8; }
        else if (!strcmp(k, "NTEST"))  { *ntest = (size_t)v;   seen |= 16; }
    }
    fclose(f);
    if (seen != 31) die2("corpus.hdr incomplete (need FEAT NCLASS NTRAIN NVAL NTEST)", p);
    if (*feat == 0) die("corpus FEAT must be > 0");
    if (*nclass != NCLASS5) die("train_unified expects the 5-level scale (NCLASS==5)");
    if (*ntrain == 0 || *nval == 0 || *ntest == 0) die("empty split in corpus.hdr");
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

static corpus load_split(const char* dir, const char* split, size_t n){
    corpus c; memset(&c, 0, sizeof c);
    c.n = n;
    char p[512];
    snprintf(p, sizeof p, "%s/%s.X.bin", dir, split);
    c.X = (double *)(void *)read_bin(p, n*FEAT*sizeof(double), "X");
    snprintf(p, sizeof p, "%s/%s.L.bin", dir, split);
    c.L = (int*)read_bin(p, n*sizeof(int), "L");
    snprintf(p, sizeof p, "%s/%s.S.bin", dir, split);
    c.S = (int*)read_bin(p, n*sizeof(int), "S");
    snprintf(p, sizeof p, "%s/%s.A.bin", dir, split);
    c.A = (int*)read_bin(p, n*sizeof(int), "A");
    for (size_t i = 0; i < n*FEAT; i++)
        if (!isfinite(c.X[i])) { fprintf(stderr, "FATAL: non-finite X in %s\n", split); exit(2); }
    for (size_t i = 0; i < n; i++) {
        if (c.L[i] < 0 || c.L[i] >= NCLASS5) { fprintf(stderr, "FATAL: label OOB in %s row %zu\n", split, i); exit(2); }
        if (c.S[i] < 0) { fprintf(stderr, "FATAL: negative S in %s row %zu\n", split, i); exit(2); }
    }
    return c;
}

/* ---- exact sparse-label oracle (verifier5.i6_label_from_features) ----
 * Operates on a RAW 65-dim row (FEAT may be < 65 in tests: missing
 * coords read as 0, matching the sparse schema's zero padding). */
static double raw_at(const double* raw, int i){ return (i >= 0 && i < (int)FEAT) ? raw[i] : 0.0; }
static int oracle_label(const double* raw){
    int struct_ok = raw_at(raw,50) >= 0.5;
    int final_exact = raw_at(raw,53) >= 0.5;
    int undecidable = raw_at(raw,55) >= 0.5;
    int n_wrong = raw_at(raw,57) > 0.5;
    int overall = raw_at(raw,59) >= 0.5;
    if (undecidable) return 2;
    if (!struct_ok) return 0;
    if (overall) {
        if (!final_exact) return 1;
        return n_wrong ? 3 : 4;
    }
    int local_exact = raw_at(raw,61) >= 0.5;
    int is_final = raw_at(raw,60) >= 0.5;
    if (!final_exact) return (is_final && !local_exact) ? 1 : 4;
    if (n_wrong && !local_exact) return 3;
    return 4;
}

/* ---- model ---- */
typedef struct {
    double *W1,*b1,*W2,*b2,*W3J,*b3J,*W3C,*b3C;
    double *mW1,*mb1,*mW2,*mb2,*mW3J,*mb3J,*mW3C,*mb3C;
    double *gW1,*gb1,*gW2,*gb2,*gW3J,*gb3J,*gW3C,*gb3C;
    double *Xb,*TbJ,*TbC;
    double *W1T,*W2T,*W3JT,*W3CT; int T_valid; /* cached transposes */
    double lam; /* bound into the joint-loss graph */
} model;

static size_t nparams(void){
    return FEAT*H1 + H1 + H1*H2 + H2 + H2*NCLASS5 + NCLASS5 + H2*FEAT + FEAT;
}

static void minit(model* m){
    m->W1T=m->W2T=m->W3JT=m->W3CT=NULL; m->T_valid=0;  /* transpose cache */
    m->W1=xcalloc(FEAT*H1,8,"W1");   m->b1=xcalloc(H1,8,"b1");
    m->W2=xcalloc(H1*H2,8,"W2");    m->b2=xcalloc(H2,8,"b2");
    m->W3J=xcalloc(H2*NCLASS5,8,"W3J"); m->b3J=xcalloc(NCLASS5,8,"b3J");
    m->W3C=xcalloc(H2*FEAT,8,"W3C");    m->b3C=xcalloc(FEAT,8,"b3C");
    m->mW1=xcalloc(FEAT*H1,8,"mW1"); m->mb1=xcalloc(H1,8,"mb1");
    m->mW2=xcalloc(H1*H2,8,"mW2");  m->mb2=xcalloc(H2,8,"mb2");
    m->mW3J=xcalloc(H2*NCLASS5,8,"mW3J"); m->mb3J=xcalloc(NCLASS5,8,"mb3J");
    m->mW3C=xcalloc(H2*FEAT,8,"mW3C");    m->mb3C=xcalloc(FEAT,8,"mb3C");
    m->gW1=xcalloc(FEAT*H1,8,"gW1"); m->gb1=xcalloc(H1,8,"gb1");
    m->gW2=xcalloc(H1*H2,8,"gW2");  m->gb2=xcalloc(H2,8,"gb2");
    m->gW3J=xcalloc(H2*NCLASS5,8,"gW3J"); m->gb3J=xcalloc(NCLASS5,8,"gb3J");
    m->gW3C=xcalloc(H2*FEAT,8,"gW3C");    m->gb3C=xcalloc(FEAT,8,"gb3C");
    m->Xb=xcalloc(BATCH*FEAT,8,"Xb");
    m->TbJ=xcalloc(BATCH*NCLASS5,8,"TbJ");
    m->TbC=xcalloc(BATCH*FEAT,8,"TbC");
    m->lam = LAMBDA_CREATE;
    double s1=sqrt(2.0/((double)FEAT+(double)H1));
    double s2=sqrt(2.0/((double)H1+(double)H2));
    double s3=sqrt(2.0/((double)H2+(double)NCLASS5));
    double s4=sqrt(2.0/((double)H2+(double)FEAT));
    for(size_t i=0;i<FEAT*H1;i++)  m->W1[i]=gauss_()*s1;
    for(size_t i=0;i<H1*H2;i++)    m->W2[i]=gauss_()*s2;
    for(size_t i=0;i<H2*NCLASS5;i++) m->W3J[i]=gauss_()*s3;
    for(size_t i=0;i<H2*FEAT;i++)  m->W3C[i]=gauss_()*s4;
}

static void mfree(model* m){
    free(m->W1);free(m->b1);free(m->W2);free(m->b2);
    free(m->W3J);free(m->b3J);free(m->W3C);free(m->b3C);
    free(m->mW1);free(m->mb1);free(m->mW2);free(m->mb2);
    free(m->mW3J);free(m->mb3J);free(m->mW3C);free(m->mb3C);
    free(m->gW1);free(m->gb1);free(m->gW2);free(m->gb2);
    free(m->gW3J);free(m->gb3J);free(m->gW3C);free(m->gb3C);
    free(m->Xb);free(m->TbJ);free(m->TbC);
}

/* ---- joint training graph: trunk + judge CE + lambda * create MSE ---- */
static lancius_arena* ARENA = NULL;
static lancius_graph* TG_FWD = NULL;
static lancius_training_graph* TG = NULL;
static lancius_schedule* BS = NULL;
static lancius_node *NX,*NW1,*NB1,*NW2,*NB2,*NW3J,*NB3J,*NW3C,*NB3C,*NTJ,*NTC,*NLAM,*NLOSS;

static void tgraph_build(model* m){
    TG_FWD = lancius_graph_create(); if(!TG_FWD) die("graph");
    NX   = lancius_input(TG_FWD, BATCH, FEAT);
    NW1  = lancius_input(TG_FWD, FEAT, H1);
    NB1  = lancius_input(TG_FWD, 1, H1);
    NW2  = lancius_input(TG_FWD, H1, H2);
    NB2  = lancius_input(TG_FWD, 1, H2);
    NW3J = lancius_input(TG_FWD, H2, NCLASS5);
    NB3J = lancius_input(TG_FWD, 1, NCLASS5);
    NW3C = lancius_input(TG_FWD, H2, FEAT);
    NB3C = lancius_input(TG_FWD, 1, FEAT);
    NTJ  = lancius_input(TG_FWD, BATCH, NCLASS5);
    NTC  = lancius_input(TG_FWD, BATCH, FEAT);
    NLAM = lancius_input(TG_FWD, 1, 1);
    if(!NX||!NW1||!NB1||!NW2||!NB2||!NW3J||!NB3J||!NW3C||!NB3C||!NTJ||!NTC||!NLAM) die("builders");
    lancius_node_bind_external(NX, m->Xb);
    lancius_node_bind_external(NW1, m->W1);
    lancius_node_bind_external(NB1, m->b1);
    lancius_node_bind_external(NW2, m->W2);
    lancius_node_bind_external(NB2, m->b2);
    lancius_node_bind_external(NW3J, m->W3J);
    lancius_node_bind_external(NB3J, m->b3J);
    lancius_node_bind_external(NW3C, m->W3C);
    lancius_node_bind_external(NB3C, m->b3C);
    lancius_node_bind_external(NTJ, m->TbJ);
    lancius_node_bind_external(NTC, m->TbC);
    lancius_node_bind_external(NLAM, &m->lam);
    lancius_node* h1=lancius_tanh(TG_FWD,lancius_add(TG_FWD,
        lancius_matmul(TG_FWD,NX,NW1),NB1));
    lancius_node* h2=lancius_tanh(TG_FWD,lancius_add(TG_FWD,
        lancius_matmul(TG_FWD,h1,NW2),NB2));
    lancius_node* zj=lancius_add(TG_FWD,lancius_matmul(TG_FWD,h2,NW3J),NB3J);
    lancius_node* zc=lancius_add(TG_FWD,lancius_matmul(TG_FWD,h2,NW3C),NB3C);
    lancius_node* ce=lancius_cross_entropy(TG_FWD,zj,NTJ);
    lancius_node* mse=lancius_mse(TG_FWD,zc,NTC);
    lancius_node* prod=lancius_mul(TG_FWD,mse,NLAM);
    NLOSS=lancius_add(TG_FWD,ce,prod);
    if(!h1||!h2||!zj||!zc||!ce||!mse||!prod||!NLOSS) die("loss");
    lancius_optimize_fusion(TG_FWD); /* fuse linear+act (clone decomposes) */
    TG = lancius_ir_autodiff(TG_FWD, NLOSS); if(!TG) die("autodiff");
    BS = lancius_ir_schedule(TG->graph);     if(!BS) die("bwd sched");
    if ((int)lancius_get_error() != LANCIUS_ERROR_OK) die("training graph build");
}

static void tgraph_free(void){
    if (BS) lancius_schedule_destroy(BS);
    if (TG) lancius_training_graph_destroy(TG);
    if (TG_FWD) lancius_graph_destroy(TG_FWD);
    BS = NULL; TG = NULL; TG_FWD = NULL;
}

static double* GPTR[8]; static size_t GN[8];
static void grad_registry(model* m){
    GPTR[0]=m->gW1; GN[0]=FEAT*H1;   GPTR[1]=m->gb1; GN[1]=H1;
    GPTR[2]=m->gW2; GN[2]=H1*H2;     GPTR[3]=m->gb2; GN[3]=H2;
    GPTR[4]=m->gW3J; GN[4]=H2*NCLASS5; GPTR[5]=m->gb3J; GN[5]=NCLASS5;
    GPTR[6]=m->gW3C; GN[6]=H2*FEAT;  GPTR[7]=m->gb3C; GN[7]=FEAT;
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
    HG(m->gW1,NW1,FEAT*H1); HG(m->gb1,NB1,H1);
    HG(m->gW2,NW2,H1*H2);   HG(m->gb2,NB2,H2);
    HG(m->gW3J,NW3J,H2*NCLASS5); HG(m->gb3J,NB3J,NCLASS5);
    HG(m->gW3C,NW3C,H2*FEAT);    HG(m->gb3C,NB3C,FEAT);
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
    UPD(m->W1,m->mW1,m->gW1,FEAT*H1,WD);
    UPD(m->b1,m->mb1,m->gb1,H1,0.0);
    UPD(m->W2,m->mW2,m->gW2,H1*H2,WD);
    UPD(m->b2,m->mb2,m->gb2,H2,0.0);
    UPD(m->W3J,m->mW3J,m->gW3J,H2*NCLASS5,WD);
    UPD(m->b3J,m->mb3J,m->gb3J,NCLASS5,0.0);
    UPD(m->W3C,m->mW3C,m->gW3C,H2*FEAT,WD);
    UPD(m->b3C,m->mb3C,m->gb3C,FEAT,0.0);
#undef UPD
    const double* allw[8] = {m->W1,m->b1,m->W2,m->b2,m->W3J,m->b3J,m->W3C,m->b3C};
    size_t alln[8] = {FEAT*H1,H1,H1*H2,H2,H2*NCLASS5,NCLASS5,H2*FEAT,FEAT};
    for (int t = 0; t < 8; t++)
        for (size_t i = 0; i < alln[t]; i++)
            if (!isfinite(allw[t][i])) {
                fprintf(stderr, "FATAL: param tensor %d diverged at step %zu\n", t, g_step); exit(2);
            }
}

/* ---- manual forwards (normalized space) ---- */
static void ensure_transposed(model* m){
    if (m->T_valid) return;
    free(m->W1T); free(m->W2T); free(m->W3JT); free(m->W3CT);
    m->W1T = lancius_transpose_T(m->W1, FEAT, H1);
    m->W2T = lancius_transpose_T(m->W2, H1, H2);
    m->W3JT = lancius_transpose_T(m->W3J, H2, NCLASS5);
    m->W3CT = lancius_transpose_T(m->W3C, H2, FEAT);
    m->T_valid = (m->W1T && m->W2T && m->W3JT && m->W3CT) ? 1 : 0;
    if (!m->T_valid) { free(m->W1T); free(m->W2T); free(m->W3JT); free(m->W3CT); m->W1T=m->W2T=m->W3JT=m->W3CT=NULL; }
}

static void trunk(const model* m, const double* X, size_t n, double* H2out, double* hid1){
    double *W1T=NULL,*W2T=NULL;
    if (n >= 4) {
        ensure_transposed((model*)m);
        W1T = m->W1T; W2T = m->W2T;
    }
    #pragma omp parallel
    {
        double* h1=(double *)(void *)malloc(H1*sizeof(double));
        if(!h1) die("fwd tmp");
        #pragma omp for schedule(static)
        for(size_t i=0;i<n;i++){
            if (W1T) {
                for(size_t j=0;j<H1;j++)
                    h1[j]=tanh(m->b1[j] + lancius_dot(X+i*FEAT, W1T+j*FEAT, FEAT));
                if (hid1) memcpy(hid1+i*H1, h1, H1*sizeof(double));
                for(size_t j=0;j<H2;j++)
                    H2out[i*H2+j]=tanh(m->b2[j] + lancius_dot(h1, W2T+j*H1, H1));
            } else {
                for(size_t j=0;j<H1;j++){
                    double s=m->b1[j];
                    for(size_t k=0;k<FEAT;k++) s+=X[i*FEAT+k]*m->W1[k*H1+j];
                    h1[j]=tanh(s);
                }
                if (hid1) memcpy(hid1+i*H1, h1, H1*sizeof(double));
                for(size_t j=0;j<H2;j++){
                    double s=m->b2[j];
                    for(size_t k=0;k<H1;k++) s+=h1[k]*m->W2[k*H2+j];
                    H2out[i*H2+j]=tanh(s);
                }
            }
        }
        free(h1);
    }
}

static void fwd_judge(const model* m, const double* X, size_t n, double* Z){
    double* H=(double *)(void *)malloc(n*H2*sizeof(double));
    if(!H) die("fwd H");
    trunk(m, X, n, H, NULL);
    double* W3T = NULL;
    if (n >= 4) { ensure_transposed((model*)m); W3T = m->W3JT; }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++)
        for (size_t c = 0; c < NCLASS5; c++) {
            if (W3T) {
                Z[i*NCLASS5+c]=m->b3J[c] + lancius_dot(H+i*H2, W3T+c*H2, H2);
            } else {
                double s=m->b3J[c];
                for (size_t j = 0; j < H2; j++) s += H[i*H2+j]*m->W3J[j*NCLASS5+c];
                Z[i*NCLASS5+c]=s;
            }
        }
    free(H);
}

static void fwd_create(const model* m, const double* X, size_t n, double* Y){
    double* H=(double *)(void *)malloc(n*H2*sizeof(double));
    if(!H) die("fwd H");
    trunk(m, X, n, H, NULL);
    double* W3T = NULL;
    if (n >= 4) { ensure_transposed((model*)m); W3T = m->W3CT; }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++)
        for (size_t c = 0; c < FEAT; c++) {
            if (W3T) {
                Y[i*FEAT+c]=m->b3C[c] + lancius_dot(H+i*H2, W3T+c*H2, H2);
            } else {
                double s=m->b3C[c];
                for (size_t j = 0; j < H2; j++) s += H[i*H2+j]*m->W3C[j*FEAT+c];
                Y[i*FEAT+c]=s;
            }
        }
    free(H);
}

/* ---- metrics ---- */
typedef struct { size_t n, exact; double mae, mse; } jmet;
typedef struct { double mse, mae; } cmet_t;

static void eval_judge(const model* m, const corpus* c, jmet* mo, jmet* ms){
    memset(mo,0,sizeof *mo); memset(ms,0,sizeof *ms);
    if (!c->n) return;
    double* Z=(double *)(void *)malloc(c->n*NCLASS5*sizeof(double));
    if(!Z) die("eval Z");
    fwd_judge(m, c->X, c->n, Z);
    for (size_t i = 0; i < c->n; i++) {
        jmet* mm = c->S[i] > 0 ? ms : mo;
        int p=0; double mx=Z[i*NCLASS5];
        for (size_t cc=1;cc<NCLASS5;cc++){ if(Z[i*NCLASS5+cc]>Z[i*NCLASS5+p])p=(int)cc; if(Z[i*NCLASS5+cc]>mx)mx=Z[i*NCLASS5+cc]; }
        if (p == c->L[i]) mm->exact++;
        double denom=0.0, expected=0.0;
        for (size_t cc=0;cc<NCLASS5;cc++){ double e=exp(Z[i*NCLASS5+cc]-mx); denom+=e; expected+=e*LEVEL[cc]; }
        double fluid = denom>0 ? expected/denom : 0.0;
        if (fluid < -1.0+1e-6) fluid = -1.0+1e-6;
        if (fluid >  1.0-1e-6) fluid =  1.0-1e-6;
        double err = fluid - LEVEL[c->L[i]];
        mm->mae += fabs(err); mm->mse += err*err; mm->n++;
    }
    free(Z);
    if (mo->n) { mo->mae/=(double)mo->n; mo->mse/=(double)mo->n; }
    if (ms->n) { ms->mae/=(double)ms->n; ms->mse/=(double)ms->n; }
}

static void eval_create_raw(const model* m, const corpus* c,
                            const double* mu, const double* sd, cmet_t* out){
    memset(out,0,sizeof *out);
    if (!c->n) return;
    double* Y=(double *)(void *)malloc(c->n*FEAT*sizeof(double));
    if(!Y) die("eval Y");
    fwd_create(m, c->X, c->n, Y);
    double mse=0.0, mae=0.0;
    for (size_t i = 0; i < c->n*FEAT; i++) {
        double pred = Y[i]*sd[i%FEAT] + mu[i%FEAT];
        double tgt  = c->X[i]*sd[i%FEAT] + mu[i%FEAT];
        double e = pred - tgt;
        mse += e*e; mae += fabs(e);
    }
    free(Y);
    out->mse = mse/(double)(c->n*FEAT);
    out->mae = mae/(double)(c->n*FEAT);
}

/* ---- checkpoint (with trailer) ---- */
static int save_state(const char* path, const model* m,
                      const double* mu, const double* sd,
                      long step, double best_prim, double best_sec,
                      double best_create){
    FILE* f=fopen(path,"wb"); if(!f) return -1;
    uint32_t magic=CKPT_MAGIC;
    size_t dims[6]={FEAT,NCLASS5,H1,H2,BATCH,FEAT};
    fwrite(&magic,sizeof magic,1,f);
    fwrite(dims,sizeof dims,1,f);
    fwrite(&step,sizeof step,1,f);
    fwrite(&best_prim,sizeof best_prim,1,f);
    fwrite(&rng_state,sizeof rng_state,1,f);
    fwrite(mu,sizeof(double),FEAT,f);
    fwrite(sd,sizeof(double),FEAT,f);
    fwrite(m->W1,8,FEAT*H1,f);   fwrite(m->b1,8,H1,f);
    fwrite(m->W2,8,H1*H2,f);    fwrite(m->b2,8,H2,f);
    fwrite(m->W3J,8,H2*NCLASS5,f); fwrite(m->b3J,8,NCLASS5,f);
    fwrite(m->W3C,8,H2*FEAT,f);    fwrite(m->b3C,8,FEAT,f);
    fwrite(m->mW1,8,FEAT*H1,f);  fwrite(m->mb1,8,H1,f);
    fwrite(m->mW2,8,H1*H2,f);   fwrite(m->mb2,8,H2,f);
    fwrite(m->mW3J,8,H2*NCLASS5,f); fwrite(m->mb3J,8,NCLASS5,f);
    fwrite(m->mW3C,8,H2*FEAT,f);    fwrite(m->mb3C,8,FEAT,f);
    fwrite(&best_sec,sizeof best_sec,1,f);
    fwrite(&best_create,sizeof best_create,1,f);
    fwrite(&m->lam,sizeof m->lam,1,f);
    int ok = ferror(f)==0;
    fclose(f);
    return ok ? 0 : -1;
}

static int load_state(const char* path, model* m, double* mu, double* sd,
                      long* step, double* best_prim, double* best_sec,
                      double* best_create){
    FILE* f=fopen(path,"rb"); if(!f) return -1;
    uint32_t magic=0; size_t dims[6];
    if (fread(&magic,sizeof magic,1,f)!=1 || magic!=CKPT_MAGIC) { fclose(f); return -1; }
    if (fread(dims,sizeof dims,1,f)!=1) { fclose(f); return -1; }
    if (dims[0]!=FEAT||dims[1]!=NCLASS5||dims[2]!=H1||dims[3]!=H2||dims[5]!=FEAT)
        { fprintf(stderr,"FATAL: checkpoint dims mismatch (ckpt IN=%zu H1=%zu H2=%zu)\n",
                          dims[0],dims[2],dims[3]); exit(2); }
    if (dims[4]!=BATCH)
        fprintf(stderr, "note: checkpoint BATCH=%zu, resuming with BATCH=%zu\n", dims[4], BATCH);
    long st; double bp; uint64_t rs;
    if (fread(&st,sizeof st,1,f)!=1 || fread(&bp,sizeof bp,1,f)!=1 ||
        fread(&rs,sizeof rs,1,f)!=1) { fclose(f); return -1; }
    if (fread(mu,8,FEAT,f)!=FEAT) { fclose(f); return -1; }
    if (fread(sd,8,FEAT,f)!=FEAT) { fclose(f); return -1; }
    if (fread(m->W1,8,FEAT*H1,f)!=FEAT*H1) { fclose(f); return -1; }
    if (fread(m->b1,8,H1,f)!=H1) { fclose(f); return -1; }
    if (fread(m->W2,8,H1*H2,f)!=H1*H2) { fclose(f); return -1; }
    if (fread(m->b2,8,H2,f)!=H2) { fclose(f); return -1; }
    if (fread(m->W3J,8,H2*NCLASS5,f)!=H2*NCLASS5) { fclose(f); return -1; }
    if (fread(m->b3J,8,NCLASS5,f)!=NCLASS5) { fclose(f); return -1; }
    if (fread(m->W3C,8,H2*FEAT,f)!=H2*FEAT) { fclose(f); return -1; }
    if (fread(m->b3C,8,FEAT,f)!=FEAT) { fclose(f); return -1; }
    if (fread(m->mW1,8,FEAT*H1,f)!=FEAT*H1) { fclose(f); return -1; }
    if (fread(m->mb1,8,H1,f)!=H1) { fclose(f); return -1; }
    if (fread(m->mW2,8,H1*H2,f)!=H1*H2) { fclose(f); return -1; }
    if (fread(m->mb2,8,H2,f)!=H2) { fclose(f); return -1; }
    if (fread(m->mW3J,8,H2*NCLASS5,f)!=H2*NCLASS5) { fclose(f); return -1; }
    if (fread(m->mb3J,8,NCLASS5,f)!=NCLASS5) { fclose(f); return -1; }
    if (fread(m->mW3C,8,H2*FEAT,f)!=H2*FEAT) { fclose(f); return -1; }
    if (fread(m->mb3C,8,FEAT,f)!=FEAT) { fclose(f); return -1; }
    double bs=INFINITY, bc=INFINITY, lam=LAMBDA_CREATE;
    if (fread(&bs,sizeof bs,1,f)==1 && fread(&bc,sizeof bc,1,f)==1 &&
        fread(&lam,sizeof lam,1,f)==1) {
        /* trailer present */
    } else { bs=INFINITY; bc=INFINITY; lam=LAMBDA_CREATE; }
    fclose(f);
    g_step=(size_t)st; *step=st; *best_prim=bp; rng_state=rs;
    m->T_valid=0;   /* weights replaced: cached transposes are stale */
    if (best_sec) *best_sec=bs;
    if (best_create) *best_create=bc;
    if (isfinite(lam) && lam >= 0.0) m->lam = lam;
    return 0;
}

/* ---- exports ---- */
static lancius_graph* build_export_graph(const model* m, size_t rows,
                                         int judge_head,
                                         const double* mu, const double* sd,
                                         double** W1f_out, double** b1f_out,
                                         double** W3f_out, double** b3f_out){
    lancius_graph* g = lancius_graph_create();
    if (!g) return NULL;
    size_t out_dim = judge_head ? NCLASS5 : FEAT;
    lancius_node* Xn  = lancius_input(g, rows, FEAT);
    lancius_node* W1n = lancius_input(g, FEAT, H1);
    lancius_node* b1n = lancius_input(g, 1, H1);
    lancius_node* W2n = lancius_input(g, H1, H2);
    lancius_node* b2n = lancius_input(g, 1, H2);
    lancius_node* W3n = lancius_input(g, H2, out_dim);
    lancius_node* b3n = lancius_input(g, 1, out_dim);
    if (!Xn||!W1n||!b1n||!W2n||!b2n||!W3n||!b3n) { lancius_graph_destroy(g); return NULL; }
    if (judge_head) {
        lancius_node_bind_external(W1n, m->W1);
        lancius_node_bind_external(b1n, m->b1);
        lancius_node_bind_external(W3n, m->W3J);
        lancius_node_bind_external(b3n, m->b3J);
    } else {
        /* fold input normalization into layer 1, output denorm into head */
        double* W1f=xcalloc(FEAT*H1,8,"W1f"); double* b1f=xcalloc(H1,8,"b1f");
        double* W3f=xcalloc(H2*FEAT,8,"W3f"); double* b3f=xcalloc(FEAT,8,"b3f");
        for (size_t k=0;k<FEAT;k++) for (size_t j=0;j<H1;j++) W1f[k*H1+j]=m->W1[k*H1+j]/sd[k];
        for (size_t j=0;j<H1;j++){
            double s=m->b1[j];
            for (size_t k=0;k<FEAT;k++) s -= (mu[k]/sd[k])*m->W1[k*H1+j];
            b1f[j]=s;
        }
        for (size_t j=0;j<H2;j++) for (size_t c=0;c<FEAT;c++) W3f[j*FEAT+c]=m->W3C[j*FEAT+c]*sd[c];
        for (size_t c=0;c<FEAT;c++) b3f[c]=m->b3C[c]*sd[c]+mu[c];
        *W1f_out=W1f; *b1f_out=b1f; *W3f_out=W3f; *b3f_out=b3f;
        lancius_node_bind_external(W1n, W1f);
        lancius_node_bind_external(b1n, b1f);
        lancius_node_bind_external(W3n, W3f);
        lancius_node_bind_external(b3n, b3f);
    }
    lancius_node_bind_external(W2n, m->W2);
    lancius_node_bind_external(b2n, m->b2);
    lancius_node* h1 = lancius_tanh(g, lancius_add(g, lancius_matmul(g, Xn, W1n), b1n));
    lancius_node* h2 = lancius_tanh(g, lancius_add(g, lancius_matmul(g, h1, W2n), b2n));
    lancius_node* z3 = lancius_add(g, lancius_matmul(g, h2, W3n), b3n);
    if (!h1||!h2||!z3) { lancius_graph_destroy(g); return NULL; }
    return g;
}

static int export_head(const model* m, const char* path, size_t rows, int judge_head,
                       const double* mu, const double* sd){
    double *W1f=NULL,*b1f=NULL,*W3f=NULL,*b3f=NULL;
    lancius_graph* g = build_export_graph(m, rows, judge_head, mu, sd,
                                          &W1f,&b1f,&W3f,&b3f);
    if (!g) return -1;
    lancius_optimize_fusion(g);
    int rc = lancius_graph_save(g, path);
    lancius_graph_destroy(g);
    free(W1f); free(b1f); free(W3f); free(b3f);
    return rc;
}

static int verify_head(const char* path, const model* m, const double* X, size_t n,
                       int judge_head, const double* mu, const double* sd){
    size_t out_dim = judge_head ? NCLASS5 : FEAT;
    lancius_graph* g = lancius_graph_load(path);
    if (!g) return -1;
    lancius_node* Xn=NULL; lancius_node* out=NULL;
    for (uint32_t i=0;i<g->node_count;i++){
        lancius_node* nd=g->nodes[i];
        /* break on FIRST match: with OUT==FEAT the bias input is also
         * [1,FEAT] and must not overwrite the data input */
        if (nd && nd->op==LANCIUS_OP_INPUT && nd->ndim==2 && nd->shape[0]==n && nd->shape[1]==FEAT) { Xn=nd; break; }
    }
    lancius_arena* ar = lancius_arena_create(256u*1024u*1024u);
    lancius_schedule* sch = Xn ? lancius_ir_schedule(g) : NULL;
    if (!Xn || !ar || !sch) { if(sch)lancius_schedule_destroy(sch); if(ar)lancius_arena_destroy(ar); lancius_graph_destroy(g); return -1; }
    /* judge export takes normalized X; create export takes raw X. */
    double* Xin=(double *)(void *)malloc(n*FEAT*sizeof(double));
    if(!Xin) die("verify Xin");
    if (judge_head) memcpy(Xin, X, n*FEAT*sizeof(double));
    else for (size_t i=0;i<n*FEAT;i++) Xin[i]=X[i]*sd[i%FEAT]+mu[i%FEAT];
    lancius_node_bind_external(Xn, Xin);
    lancius_schedule_execute(sch, ar);
    int err = (int)lancius_get_error(); lancius_clear_error();
    if (err==0) {
        for (uint32_t i=0;i<g->node_count && !out;i++){
            lancius_node* nd=g->nodes[i];
            if (!nd||!nd->runtime_data||nd->ndim!=2) continue;
            if (nd->op==LANCIUS_OP_INPUT||nd->op==LANCIUS_OP_CONST) continue;
            if (nd->shape[0]!=n||nd->shape[1]!=out_dim) continue;
            int consumed=0;
            for (uint32_t j=0;j<g->node_count && !consumed;j++){
                lancius_node* mm=g->nodes[j]; if(!mm||!mm->inputs) continue;
                for (uint32_t c=0;c<mm->input_count;c++) if (mm->inputs[c]==nd){consumed=1;break;}
            }
            if (!consumed) out=nd;
        }
    }
    double worst_rel=0.0;
    if (err==0 && out) {
        double* ref=(double *)(void *)malloc(n*out_dim*sizeof(double));
        if (judge_head) fwd_judge(m, X, n, ref);
        else fwd_create(m, X, n, ref);
        for (size_t i=0;i<n*out_dim;i++){
            double r = judge_head ? ref[i] : ref[i]*sd[i%FEAT]+mu[i%FEAT];
            double rel = fabs(r-out->runtime_data[i])/(1.0+fabs(r));
            if (rel>worst_rel) worst_rel=rel;
        }
        free(ref);
    }
    free(Xin);
    lancius_schedule_destroy(sch); lancius_arena_destroy(ar); lancius_graph_destroy(g);
    printf("verify-%s: maxrel = %.3e\n", judge_head?"judge":"create", worst_rel);
    return (err==0 && out && worst_rel<=1e-12) ? 0 : -1;
}

/* ---- stats ---- */
static void fit_stats(const corpus* tr, double* mu, double* sd){
    for(size_t k=0;k<FEAT;k++) mu[k]=0.0;
    for(size_t i=0;i<tr->n*FEAT;i++) mu[i%FEAT]+=tr->X[i];
    for(size_t k=0;k<FEAT;k++) mu[k]/=(double)tr->n;
    for(size_t k=0;k<FEAT;k++) sd[k]=0.0;
    for(size_t i=0;i<tr->n*FEAT;i++){ double d=tr->X[i]-mu[i%FEAT]; sd[i%FEAT]+=d*d; }
    for(size_t k=0;k<FEAT;k++){ sd[k]=sqrt(sd[k]/(double)tr->n); if(!(sd[k]>1e-12)) sd[k]=1.0; }
}
static void apply_stats(corpus* c, const double* mu, const double* sd){
    for(size_t i=0;i<c->n*FEAT;i++) c->X[i]=(c->X[i]-mu[i%FEAT])/sd[i%FEAT];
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
    const char* dir=NULL; const char* export_judge=NULL; const char* export_create=NULL;
    const char* resume_path=NULL; const char* mu_sd_path=NULL; const char* save_dir=".";
    int do_verify=0; size_t lancius_rows=1;

    int nposarg=0;
    for (int i=1;i<argc;i++){
        if (!strcmp(argv[i],"--seed") && i+1<argc) SEED=(unsigned)strtoul(argv[++i],NULL,10);
        else if (!strcmp(argv[i],"--lr") && i+1<argc) LR=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i],"--lr-min") && i+1<argc) LR_MIN_FRAC=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i],"--wd") && i+1<argc) WD=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i],"--mom") && i+1<argc) MOM=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i],"--clip") && i+1<argc) CLIP=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i],"--warmup-frac") && i+1<argc) WARMUP_FRAC=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i],"--label-smear") && i+1<argc) LABEL_SMEAR=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i],"--lambda-create") && i+1<argc) LAMBDA_CREATE=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i],"--onpolicy-frac") && i+1<argc) ONPOLICY_FRAC=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i],"--select") && i+1<argc) {
            const char* s=argv[++i];
            if (!strcmp(s,"judge")) SELECT_CREATE=0;
            else if (!strcmp(s,"create")) SELECT_CREATE=1;
            else die("--select must be judge|create");
        }
        else if (!strcmp(argv[i],"--overall-repeat") && i+1<argc) OVERALL_REPEAT=(size_t)strtoul(argv[++i],NULL,10);
        else if (!strcmp(argv[i],"--pos-repeat") && i+1<argc) POS_REPEAT=(size_t)strtoul(argv[++i],NULL,10);
        else if (!strcmp(argv[i],"--cores") && i+1<argc) { int nc=atoi(argv[++i]); if(nc>0) omp_set_num_threads(nc); }
        else if (!strcmp(argv[i],"--mu-sd") && i+1<argc) mu_sd_path=argv[++i];
        else if (!strcmp(argv[i],"--resume") && i+1<argc) resume_path=argv[++i];
        else if (!strcmp(argv[i],"--save-dir") && i+1<argc) save_dir=argv[++i];
        else if (!strcmp(argv[i],"--export-judge") && i+1<argc) export_judge=argv[++i];
        else if (!strcmp(argv[i],"--export-create") && i+1<argc) export_create=argv[++i];
        else if (!strcmp(argv[i],"--lancius-rows") && i+1<argc) lancius_rows=(size_t)strtoul(argv[++i],NULL,10);
        else if (!strcmp(argv[i],"--verify-lancius")) do_verify=1;
        else if (argv[i][0]!='-') {
            switch (nposarg++) {
                case 0: dir=argv[i]; break;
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
        "usage: train_unified <dir> [H1 H2 EPOCHS BATCH]\n"
        "  [--seed N] [--lr L] [--lr-min frac] [--wd f] [--mom f] [--clip f]\n"
        "  [--warmup-frac f] [--label-smear f] [--lambda-create f]\n"
        "  [--select judge|create] [--onpolicy-frac f]\n"
        "  [--overall-repeat n] [--pos-repeat n] [--mu-sd PATH]\n"
        "  [--resume PATH] [--save-dir D] [--cores N]\n"
        "  [--export-judge PATH] [--export-create PATH]\n"
        "  [--lancius-rows N] [--verify-lancius]\n");
        return 2;
    }
    if (BATCH==0||EPOCHS<=0||H1==0||H2==0) die("H1/H2/BATCH/EPOCHS must be positive");
    if (!isfinite(LR)||LR<=0.0) die("--lr must be finite and > 0");
    if (!isfinite(LR_MIN_FRAC)||LR_MIN_FRAC<0.0||LR_MIN_FRAC>1.0) die("--lr-min must be in [0,1]");
    if (!isfinite(MOM)||MOM<0.0||MOM>=1.0) die("--mom must be in [0,1)");
    if (!isfinite(WD)||WD<0.0) die("--wd must be finite and >= 0");
    if (!isfinite(CLIP)||CLIP<=0.0) die("--clip must be finite and > 0");
    if (!isfinite(WARMUP_FRAC)||WARMUP_FRAC<0.0||WARMUP_FRAC>=1.0) die("--warmup-frac must be in [0,1)");
    if (!isfinite(LABEL_SMEAR)||LABEL_SMEAR<0.0||LABEL_SMEAR>=1.0) die("--label-smear must be in [0,1)");
    if (!isfinite(LAMBDA_CREATE)||LAMBDA_CREATE<0.0) die("--lambda-create must be finite and >= 0");
    if (!isfinite(ONPOLICY_FRAC)||ONPOLICY_FRAC<0.0||ONPOLICY_FRAC>1.0) die("--onpolicy-frac must be in [0,1]");
    if (OVERALL_REPEAT<1) OVERALL_REPEAT=1;
    if (POS_REPEAT<1) POS_REPEAT=1;

    size_t nclass_hdr=0, ntrain=0, nval=0, ntest=0;
    read_hdr(dir, &FEAT, &nclass_hdr, &ntrain, &nval, &ntest);
    (void)nclass_hdr;
    corpus tr=load_split(dir,"train",ntrain);
    corpus va=load_split(dir,"val",nval);
    corpus te=load_split(dir,"test",ntest);

    if (mkdir(save_dir,0777)!=0){
        struct stat st;
        if (stat(save_dir,&st)!=0||!S_ISDIR(st.st_mode)) die2("cannot create --save-dir",save_dir);
    }
    rseed((uint64_t)SEED ^ 0x5EEDu);
    model m; minit(&m);
    double* mu=xcalloc(FEAT,8,"mu"); double* sd=xcalloc(FEAT,8,"sd");
    long ckpt_step=0; double ckpt_prim=INFINITY, ckpt_sec=INFINITY, ckpt_create=INFINITY;
    int has_ckpt=0;
    char ckpt_last[1024]; snprintf(ckpt_last,sizeof ckpt_last,"%s/last.bin",save_dir);
    if (resume_path){
        if (load_state(resume_path,&m,mu,sd,&ckpt_step,&ckpt_prim,&ckpt_sec,&ckpt_create)!=0)
            die("resume: cannot load checkpoint");
        has_ckpt=1;
        printf("resuming from %s (step=%ld)\n", resume_path, ckpt_step);
    } else if (fsize(ckpt_last)>=0){
        if (load_state(ckpt_last,&m,mu,sd,&ckpt_step,&ckpt_prim,&ckpt_sec,&ckpt_create)==0){
            has_ckpt=1;
            printf("auto-resuming from %s (step=%ld); fresh --save-dir trains from scratch\n", ckpt_last, ckpt_step);
        } else fprintf(stderr,"WARN: ignoring incompatible or unreadable %s\n",ckpt_last);
    }
    if (!has_ckpt){
        int loaded=0;
        if (mu_sd_path){
            FILE* f=fopen(mu_sd_path,"r");
            if (f){
                int nm=0,ns=0; char line[256];
                while (fgets(line,sizeof line,f)){
                    if (line[0]=='M'&&line[1]=='U'&&line[2]==' '&&(size_t)nm<FEAT) mu[nm++]=strtod(line+3,NULL);
                    else if (line[0]=='S'&&line[1]=='D'&&line[2]==' '&&(size_t)ns<FEAT) sd[ns++]=strtod(line+3,NULL);
                }
                fclose(f);
                if ((size_t)nm==FEAT&&(size_t)ns==FEAT){
                    for(size_t k=0;k<FEAT;k++) if(!(sd[k]>1e-12)) sd[k]=1.0;
                    loaded=1;
                    printf("using pinned MU/SD from %s\n", mu_sd_path);
                } else fprintf(stderr,"WARN: --mu-sd %s incomplete, fitting from train\n",mu_sd_path);
            } else fprintf(stderr,"WARN: --mu-sd %s not found, fitting from train\n",mu_sd_path);
        }
        if (!loaded){
            fit_stats(&tr,mu,sd);
            fprintf(stderr,"WARN: fitted MU/SD (serving must use checkpoint stats)\n");
        }
    } else if (mu_sd_path) printf("note: --mu-sd ignored on resume (checkpoint stats win)\n");
    apply_stats(&tr,mu,sd); apply_stats(&va,mu,sd); apply_stats(&te,mu,sd);

    /* on-policy storage (created rows, normalized space) */
    double* extraX=(double *)(void *)xcalloc(tr.n*FEAT,8,"extraX");
    int* extraL=(int*)xcalloc(tr.n,4,"extraL");
    size_t n_extra=0;

    ARENA=lancius_arena_create(256u*1024u*1024u);
    if(!ARENA) die("arena");
    tgraph_build(&m);
    grad_registry(&m);
    m.lam = LAMBDA_CREATE;

    if (has_ckpt && (ckpt_step<0)) die("resume checkpoint invalid step");
    double best_prim = has_ckpt?ckpt_prim:INFINITY;
    double best_sec = has_ckpt?ckpt_sec:INFINITY;
    double best_create = has_ckpt?ckpt_create:INFINITY;
    int saved_best_this_run=0;
    size_t base_pool = tr.n;
    {
        size_t nover=0,npos=0;
        for(size_t i=0;i<tr.n;i++){ if(tr.S[i]==0)nover++; if(tr.L[i]==1)npos++; }
        base_pool += nover*(OVERALL_REPEAT-1) + npos*(POS_REPEAT-1);
    }
    size_t pool_cap = base_pool + tr.n;
    size_t* idx=(size_t*)xcalloc(pool_cap,sizeof(size_t),"idx");
    size_t steps_per_epoch = base_pool / BATCH;
    if (steps_per_epoch==0) die("pool smaller than one batch (partial batches dropped)");
    int total_steps = EPOCHS*(int)steps_per_epoch;
    size_t start_epoch=0;
    if (has_ckpt){
        start_epoch=(size_t)ckpt_step/steps_per_epoch;
        if (start_epoch>(size_t)EPOCHS) start_epoch=(size_t)EPOCHS;
        size_t rolled=start_epoch*steps_per_epoch;
        if (rolled<(size_t)ckpt_step)
            printf("resume: rolling step %ld back to epoch boundary %zu\n", ckpt_step, rolled);
        g_step=rolled;
    }
    printf("================================================================\n");
    printf("  Lancius UNIFIED trainer  %zu -> %zu -> %zu -> judge[5] + create[%zu]\n"
           "  (%.3fM params)  loss = CE + %.3g*MSE  select=%s onpolicy=%.2f\n"
           "  schedule: base pool=%zu steps/epoch=%zu total=%d (tail batch dropped)\n"
           "================================================================\n",
           FEAT,H1,H2,FEAT,(double)nparams()/1e6,LAMBDA_CREATE,
           SELECT_CREATE?"create":"judge",ONPOLICY_FRAC,
           base_pool,steps_per_epoch,total_steps);

    char path_best[1024], path_last[1024];
    snprintf(path_best,sizeof path_best,"%s/best.bin",save_dir);
    snprintf(path_last,sizeof path_last,"%s/last.bin",save_dir);

    for (int ep=(int)start_epoch; ep<EPOCHS; ep++){
        /* build pool: base repeats + on-policy extras from last epoch */
        size_t q=0;
        for(size_t i=0;i<tr.n;i++) idx[q++]=i;
        for(size_t r=1;r<POS_REPEAT;r++) for(size_t i=0;i<tr.n;i++) if(tr.L[i]==1) idx[q++]=i;
        for(size_t r=1;r<OVERALL_REPEAT;r++) for(size_t i=0;i<tr.n;i++) if(tr.S[i]==0) idx[q++]=i;
        size_t base_q=q;
        for(size_t i=0;i<n_extra;i++) idx[q++]=tr.n+i;
        size_t nidx=q;
        (void)base_q;
        shuffle_idx(idx, nidx);

        double epoch_loss_sum=0.0; size_t epoch_steps=0;
        for (size_t s=0; s+BATCH<=nidx; s+=BATCH){
            for (size_t i=0;i<BATCH;i++){
                size_t ri=idx[s+i];
                const double* xr; int lab;
                if (ri < tr.n){ xr=tr.X+ri*FEAT; lab=tr.L[ri]; }
                else { xr=extraX+(ri-tr.n)*FEAT; lab=extraL[ri-tr.n]; }
                memcpy(m.Xb+i*FEAT, xr, FEAT*sizeof(double));
                memcpy(m.TbC+i*FEAT, xr, FEAT*sizeof(double)); /* creation target = input */
                for(size_t c=0;c<NCLASS5;c++) m.TbJ[i*NCLASS5+c]=0.0;
                int nb=(lab>0)+(lab+1<NCLASS5);
                double share=nb?LABEL_SMEAR/(double)nb:0.0;
                m.TbJ[i*NCLASS5+lab]=(1.0-LABEL_SMEAR);
                if(lab>0) m.TbJ[i*NCLASS5+lab-1]+=share;
                if(lab+1<NCLASS5) m.TbJ[i*NCLASS5+lab+1]+=share;
            }
            double loss=step_model(&m);
            epoch_loss_sum+=loss; epoch_steps++;
            int warmup_steps=(int)(WARMUP_FRAC*(double)total_steps);
            if (g_step>(size_t)INT_MAX) die("global step exceeds scheduler range");
            /* schedule horizon is the BASE pool's step count: on-policy
             * pool growth does not retune it (steps past the horizon
             * clamp to lr_min inside the schedule lib) */
            double lr = lancius_lr_warmup_cosine((int)g_step, warmup_steps,
                                                 total_steps, LR, LR*LR_MIN_FRAC);
            apply_step(&m,lr);
            g_step++;
            if (epoch_steps%100==0)
                printf("  epoch %d step %zu loss=%.6f lr=%.6g\n", ep+1, epoch_steps, loss, lr);
        }
        double epoch_loss = epoch_steps?epoch_loss_sum/(double)epoch_steps:0.0;

        jmet vmo,vms; eval_judge(&m,&va,&vmo,&vms);
        cmet_t vc; eval_create_raw(&m,&va,mu,sd,&vc);
        double prim=0.0, sec=0.0;
        if(vmo.n){ if(vmo.mae>prim)prim=vmo.mae; if(vmo.mse>sec)sec=vmo.mse; }
        if(vms.n){ if(vms.mae>prim)prim=vms.mae; if(vms.mse>sec)sec=vms.mse; }
        /* prim/sec here are raw; selection compares raw consistently */
        printf("epoch %2d/%d loss=%.6f  val judge overall MAE=%.6g MSE=%.6g exact=%.4f | "
               "step MAE=%.6g MSE=%.6g exact=%.4f | create MSE=%.6g MAE=%.6g\n",
               ep+1,EPOCHS,epoch_loss,
               vmo.mae,vmo.mse, vmo.n?(double)vmo.exact/(double)vmo.n:0.0,
               vms.mae,vms.mse, vms.n?(double)vms.exact/(double)vms.n:0.0,
               vc.mse, vc.mae);

        int improved=0;
        if (!SELECT_CREATE){
            if (prim < best_prim - 1e-12 ||
                (prim <= best_prim + 1e-12 && sec < best_sec)) {
                improved=1; best_prim=prim; best_sec=sec;
            }
            if (vc.mse < best_create) best_create=vc.mse;
        } else {
            if (vc.mse < best_create) { improved=1; best_create=vc.mse; }
            if (prim < best_prim) best_prim=prim;
            if (sec < best_sec) best_sec=sec;
        }
        if (improved){
            if (save_state(path_best,&m,mu,sd,(long)g_step,best_prim,best_sec,best_create)==0)
                saved_best_this_run=1;
            else fprintf(stderr,"WARN: failed to save best.bin\n");
            printf("  -> new best (%s)\n", SELECT_CREATE?"create":"judge");
        }
        if (save_state(path_last,&m,mu,sd,(long)g_step,best_prim,best_sec,best_create)!=0)
            fprintf(stderr,"WARN: failed to save last.bin\n");

        /* ---- on-policy generation + oracle relabeling ---- */
        n_extra=0;
        if (ONPOLICY_FRAC>0.0){
            double* created=(double *)(void *)malloc(tr.n*FEAT*sizeof(double));
            double* zj=(double *)(void *)malloc(tr.n*NCLASS5*sizeof(double));
            if(!created||!zj) die("onpolicy buffers");
            fwd_create(&m, tr.X, tr.n, created);
            fwd_judge(&m, created, tr.n, zj);
            size_t* order=(size_t*)xcalloc(tr.n,sizeof(size_t),"op_order");
            for(size_t i=0;i<tr.n;i++) order[i]=i;
            shuffle_idx(order, tr.n);
            size_t cap=(size_t)((double)base_pool*ONPOLICY_FRAC);
            size_t disag=0;
            double* rawrow=(double *)(void *)malloc(FEAT*sizeof(double));
            if(!rawrow) die("rawrow");
            for(size_t oi=0; oi<tr.n && n_extra<cap; oi++){
                size_t i=order[oi];
                for(size_t k=0;k<FEAT;k++) rawrow[k]=created[i*FEAT+k]*sd[k]+mu[k];
                int ora=oracle_label(rawrow);
                int p=0;
                for(size_t c=1;c<NCLASS5;c++) if(zj[i*NCLASS5+c]>zj[i*NCLASS5+p]) p=(int)c;
                if (p!=ora){
                    disag++;
                    memcpy(extraX+n_extra*FEAT, created+i*FEAT, FEAT*sizeof(double));
                    extraL[n_extra]=ora;
                    n_extra++;
                }
            }
            free(created); free(zj); free(order); free(rawrow);
            printf("  on-policy: %zu judge/oracle disagreements -> %zu hard rows next epoch\n",
                   disag, n_extra);
        }
    }

    if (saved_best_this_run && fsize(path_best)>=0){
        long st; double bp,bsx,bcx;
        if (load_state(path_best,&m,mu,sd,&st,&bp,&bsx,&bcx)==0)
            printf("loaded best.bin (step=%ld) for final eval\n", st);
        else fprintf(stderr,"WARN: best.bin incompatible; evaluating current state\n");
    } else {
        printf("no best.bin saved this run; evaluating current state\n");
    }
    jmet tmo,tms; eval_judge(&m,&te,&tmo,&tms);
    cmet_t tc; eval_create_raw(&m,&te,mu,sd,&tc);
    printf("================================================================\n");
    printf("FINAL test judge overall MAE=%.9g MSE=%.9g exact=%.4f | step MAE=%.9g MSE=%.9g exact=%.4f\n",
           tmo.mae,tmo.mse, tmo.n?(double)tmo.exact/(double)tmo.n:0.0,
           tms.mae,tms.mse, tms.n?(double)tms.exact/(double)tms.n:0.0);
    printf("FINAL test creations: MSE=%.9g MAE=%.9g\n", tc.mse, tc.mae);
    /* first creations, raw units */
    {
        double* Y=(double *)(void *)malloc(te.n*FEAT*sizeof(double));
        if(Y){
            fwd_create(&m, te.X, te.n, Y);
            size_t show=te.n<2?te.n:2;
            for(size_t r=0;r<show;r++){
                printf("created[%zu] target:", r);
                for(size_t c=0;c<FEAT && c<8;c++) printf(" %.4f", te.X[r*FEAT+c]*sd[c]+mu[c]);
                printf("  created:");
                for(size_t c=0;c<FEAT && c<8;c++) printf(" %.4f", Y[r*FEAT+c]*sd[c]+mu[c]);
                printf("\n");
            }
            free(Y);
        }
    }
    printf("================================================================\n");

    if (export_judge){
        if (export_head(&m, export_judge, lancius_rows, 1, mu, sd)!=0) die("export judge failed");
        printf("exported judge %s (%zu rows, normalized-input contract)\n", export_judge, lancius_rows);
        if (do_verify && verify_head(export_judge,&m,te.X, lancius_rows<te.n?lancius_rows:te.n, 1, mu, sd)!=0)
            die("verify judge failed");
    }
    if (export_create){
        if (export_head(&m, export_create, lancius_rows, 0, mu, sd)!=0) die("export create failed");
        printf("exported create %s (%zu rows, raw-in/raw-out)\n", export_create, lancius_rows);
        if (do_verify && verify_head(export_create,&m,te.X, lancius_rows<te.n?lancius_rows:te.n, 0, mu, sd)!=0)
            die("verify create failed");
    }

    tgraph_free();
    mfree(&m);
    free(idx); free(extraX); free(extraL);
    free(mu); free(sd);
    free(tr.X);free(tr.L);free(tr.S);free(tr.A);
    free(va.X);free(va.L);free(va.S);free(va.A);
    free(te.X);free(te.L);free(te.S);free(te.A);
    lancius_arena_destroy(ARENA);
    return 0;
}
