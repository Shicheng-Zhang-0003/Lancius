/* Lancius unified verifier trainer -- supersedes train_verifier5.c and
 * train_gen1.c (one parameterized trainer for any FEAT/NCLASS/H1/H2).
 *
 * Fixes vs the old drivers, each mapped to the framework debt it removes:
 *  1. CE objective: the framework's own fused softmax cross-entropy
 *     (lancius_cross_entropy, exact VJP ((sum(y)*softmax)-y)/R; normalized
 *     targets reduce this to (softmax-y)/R). No MSE-on-logits,
 *     no lr_eff = LR*NCLASS/2 fudge. Loss value is READ every step.
 *  2. Fisher-Yates epoch shuffle (swap idx[i] <-> idx[j], j in [0,i]).
 *  3. Persistent training graph: built ONCE for a fixed BATCH; buffers are
 *     bound by pointer (autodiff mirror shares runtime_data), so each step
 *     memcpys fresh data into the same buffers and re-executes one fused
 *     fwd+bwd schedule. No per-batch graph construction, no double forward.
 *  4. Instrumented + guarded: per-step mean-CE (EMA), grad global-norm with
 *     lancius_clip_global_norm, fail-loud NaN checks on batch data, grads
 *     and weights.
 *  5. Warmup+cosine LR per step via the framework's lancius_lr_warmup_cosine
 *     (constant-LR runs: --warmup-frac 0 --lr-min 1).
 *  6. Model selection on the deployed metric: mean of val overall-exact and
 *     val per-step-exact, MAE tiebreak, snapshots every --eval-frac of an
 *     epoch (default: twice per epoch).
 *  7. Checkpoint/resume: best.bin written on every selection improvement,
 *     last.bin each epoch; --resume restores weights, momentum, mu/sd,
 *     rng state and step count.
 *  8. Row-agnostic export: --lancius-rows defaults to 1 (deploy-friendly);
 *     round-trip verify works for any saved batch size.
 *  9. Dims come from corpus.hdr (fail-loud), not hardcoded statics; loader
 *     validates file sizes and isfinite-scans features (poison rows die at
 *     load with the row index, not mid-training).
 *
 * Data layout identical to the old drivers (X/L/S/A bins + algos.txt), so
 * existing corpora run unchanged once corpus.hdr exists.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include <sys/stat.h>

#include <lancius.h>
#include <lancius/lancius_autodiff.h>
#include <lancius/lancius_train.h>

#define CKPT_MAGIC 0x56524332u /* "VRC2": decoupled-SGDM state */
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
static void rseed(uint64_t s){
    rng_state = s*6364136223846793005ULL + 1442695040888963407ULL;
}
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

/* ---- configuration (defaults follow the gen-1 verifier lineage) ---- */
static size_t FEAT = 65, NCLASS = 5, H1 = 4096, H2 = 2560, BATCH = 256;
static double LR = 0.05, LR_MIN_FRAC = 0.01, MOM = 0.9, WD = 1e-4;
static double CLIP = 5.0, VALFRAC = 0.15, EVAL_FRAC = 0.5, WARMUP_FRAC = 0.03;
static int    EPOCHS = 5;
static unsigned SEED = 20261007u;
static size_t g_step = 0;

static const double LEVEL[NCMAX] = {-1.0, -0.5, 0.0, 0.5, 1.0, 0, 0, 0};

/* ---- corpus ---- */
typedef struct { size_t n; double* X; int* L; int* S; int* A; } corpus;

static long fsize(const char* p){
    struct stat st; return stat(p, &st) == 0 ? (long)st.st_size : -1;
}

/* corpus.hdr: "KEY value" lines (FEAT, NCLASS, NTRAIN, NTEST). */
static void read_hdr(const char* dir, size_t *feat, size_t *nclass,
                     size_t *ntrain, size_t *ntest){
    char p[512]; snprintf(p, sizeof p, "%s/corpus.hdr", dir);
    FILE* f = fopen(p, "r");
    if (!f) die2("corpus.hdr missing (run gen_data_gen1.py or write it)", p);
    char line[128]; int seen = 0;
    while (fgets(line, sizeof line, f)) {
        char k[64]; long v;
        if (sscanf(line, "%63s %ld", k, &v) != 2) continue;
        if      (!strcmp(k, "FEAT"))   { *feat = (size_t)v;   seen |= 1; }
        else if (!strcmp(k, "NCLASS")) { *nclass = (size_t)v; seen |= 2; }
        else if (!strcmp(k, "NTRAIN")) { *ntrain = (size_t)v; seen |= 4; }
        else if (!strcmp(k, "NTEST"))  { *ntest = (size_t)v;  seen |= 8; }
    }
    fclose(f);
    if (seen != 15) die2("corpus.hdr incomplete (need FEAT NCLASS NTRAIN NTEST)", p);
}

static void* read_bin(const char* p, size_t expect_bytes, const char* what){
    long by = fsize(p);
    if (by < 0) die2("cannot stat", p);
    if ((size_t)by != expect_bytes) {
        fprintf(stderr, "FATAL: %s is %ld bytes, header says %zu\n",
                p, by, expect_bytes);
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
    for (size_t i = 0; i < c.n; i++)
        if (c.L[i] < 0 || (size_t)c.L[i] >= NCLASS)
            { fprintf(stderr, "FATAL: label OOB in %s row %zu\n", tag, i); exit(2); }
    return c;
}

/* ---- model ---- */
typedef struct {
    double *W1,*b1,*W2,*b2,*W3,*b3;
    double *mW1,*mb1,*mW2,*mb2,*mW3,*mb3;   /* momentum (incl. biases) */
    double *gW1,*gb1,*gW2,*gb2,*gW3,*gb3;
    double *Xb,*Tb;                          /* bound batch buffers */
} model;

static size_t nparams(void){
    return FEAT*H1 + H1 + H1*H2 + H2 + H2*NCLASS + NCLASS;
}

static void minit(model* m){
    m->W1=(double *)(void *)xcalloc(FEAT*H1,8,"W1");  m->b1=(double *)(void *)xcalloc(H1,8,"b1");
    m->W2=(double *)(void *)xcalloc(H1*H2,8,"W2");    m->b2=(double *)(void *)xcalloc(H2,8,"b2");
    m->W3=(double *)(void *)xcalloc(H2*NCLASS,8,"W3");m->b3=(double *)(void *)xcalloc(NCLASS,8,"b3");
    m->mW1=(double *)(void *)xcalloc(FEAT*H1,8,"mW1");m->mb1=(double *)(void *)xcalloc(H1,8,"mb1");
    m->mW2=(double *)(void *)xcalloc(H1*H2,8,"mW2");  m->mb2=(double *)(void *)xcalloc(H2,8,"mb2");
    m->mW3=(double *)(void *)xcalloc(H2*NCLASS,8,"mW3");m->mb3=(double *)(void *)xcalloc(NCLASS,8,"mb3");
    m->gW1=(double *)(void *)xcalloc(FEAT*H1,8,"gW1");m->gb1=(double *)(void *)xcalloc(H1,8,"gb1");
    m->gW2=(double *)(void *)xcalloc(H1*H2,8,"gW2");  m->gb2=(double *)(void *)xcalloc(H2,8,"gb2");
    m->gW3=(double *)(void *)xcalloc(H2*NCLASS,8,"gW3");m->gb3=(double *)(void *)xcalloc(NCLASS,8,"gb3");
    m->Xb=(double *)(void *)xcalloc(BATCH*FEAT,8,"Xb");
    m->Tb=(double *)(void *)xcalloc(BATCH*NCLASS,8,"Tb");
    double s1=sqrt(2.0/((double)FEAT+(double)H1));
    double s2=sqrt(2.0/((double)H1+(double)H2));
    double s3=sqrt(2.0/((double)H2+(double)NCLASS));
    for(size_t i=0;i<FEAT*H1;i++)     m->W1[i]=gauss_()*s1;
    for(size_t i=0;i<H1*H2;i++)       m->W2[i]=gauss_()*s2;
    for(size_t i=0;i<H2*NCLASS;i++)   m->W3[i]=gauss_()*s3;
}

static void mfree(model* m){
    free(m->W1);free(m->b1);free(m->W2);free(m->b2);free(m->W3);free(m->b3);
    free(m->mW1);free(m->mb1);free(m->mW2);free(m->mb2);free(m->mW3);free(m->mb3);
    free(m->gW1);free(m->gb1);free(m->gW2);free(m->gb2);free(m->gW3);free(m->gb3);
    free(m->Xb);free(m->Tb);
}

/* ---- persistent training graph ---- */
static lancius_arena* ARENA = NULL;
static lancius_graph* TG_FWD = NULL;     /* definition graph (export shape) */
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
    /* FIX 1: framework's own fused softmax cross-entropy (mean over rows).
     * Exact VJP ((sum(y)*softmax)-y)/R -- no lr_eff fudge, no MSE-on-logits. */
    NLOSS=lancius_cross_entropy(TG_FWD,z3,NT);
    if(!h1||!h2||!z3||!NLOSS) die("loss");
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
    GPTR[0]=m->gW1; GN[0]=FEAT*H1;   GPTR[1]=m->gb1; GN[1]=H1;
    GPTR[2]=m->gW2; GN[2]=H1*H2;     GPTR[3]=m->gb2; GN[3]=H2;
    GPTR[4]=m->gW3; GN[4]=H2*NCLASS; GPTR[5]=m->gb3; GN[5]=NCLASS;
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
    /* FIX 4: read the loss every step (old drivers printed "-"). */
    double loss = TG->loss_node->runtime_data[0];
    if (!isfinite(loss)) {
        fprintf(stderr, "FATAL: non-finite loss at step %zu\n", g_step);
        exit(2);
    }
    #define HG(dst,node,cnt) do{ lancius_node* g_=TG->grad_nodes[(node)->id]; \
        if(!g_||!g_->runtime_data){ fprintf(stderr,"FATAL: missing grad\n"); exit(2);} \
        memcpy((dst),g_->runtime_data,(cnt)*sizeof(double)); }while(0)
    HG(m->gW1,NW1,FEAT*H1); HG(m->gb1,NB1,H1);
    HG(m->gW2,NW2,H1*H2);   HG(m->gb2,NB2,H2);
    HG(m->gW3,NW3,H2*NCLASS); HG(m->gb3,NB3,NCLASS);
    #undef HG
    /* FIX 4b: fail loud on non-finite grads, then clip global norm. */
    for (int t = 0; t < 6; t++)
        for (size_t i = 0; i < GN[t]; i++)
            if (!isfinite(GPTR[t][i])) {
                fprintf(stderr, "FATAL: non-finite grad tensor %d at step %zu\n",
                        t, g_step); exit(2);
            }
    lancius_clip_global_norm(GPTR, GN, 6, CLIP);
    return loss;
}

/* SGDM with decoupled weight decay applied directly to parameters. */
static void apply_step(model* m, double lr){
    #define UPD(W,M,G,N,WDV) do{ for(size_t i=0;i<(size_t)(N);i++){ \
        (M)[i]=MOM*(M)[i]+(G)[i]; \
        (W)[i]=(1.0-lr*(WDV))*(W)[i]-lr*(M)[i]; } }while(0)
    UPD(m->W1,m->mW1,m->gW1,FEAT*H1,WD);
    UPD(m->b1,m->mb1,m->gb1,H1,0.0);
    UPD(m->W2,m->mW2,m->gW2,H1*H2,WD);
    UPD(m->b2,m->mb2,m->gb2,H2,0.0);
    UPD(m->W3,m->mW3,m->gW3,H2*NCLASS,WD);
    UPD(m->b3,m->mb3,m->gb3,NCLASS,0.0);
    #undef UPD
    /* FIX 4c: full weight sanity after the step (cheap vs the matmul). */
    for (size_t i = 0; i < FEAT*H1; i++)
        if (!isfinite(m->W1[i])) { fprintf(stderr,"FATAL: W1[%zu] diverged at step %zu\n",i,g_step); exit(2); }
    for (size_t i = 0; i < H1*H2; i++)
        if (!isfinite(m->W2[i])) { fprintf(stderr,"FATAL: W2[%zu] diverged at step %zu\n",i,g_step); exit(2); }
    for (size_t i = 0; i < H2*NCLASS; i++)
        if (!isfinite(m->W3[i])) { fprintf(stderr,"FATAL: W3[%zu] diverged at step %zu\n",i,g_step); exit(2); }
}

/* ---- inference forward (OpenMP, deterministic per-row order) ---- */
static void fwd_logits(const model* m,const double* X,size_t n,double* z){
    #pragma omp parallel
    {
        double* hid1=(double *)(void *)malloc(H1*sizeof(double));
        double* hid2=(double *)(void *)malloc(H2*sizeof(double));
        if(!hid1||!hid2) die("fwd tmp");
        #pragma omp for schedule(static)
        for(size_t i=0;i<n;i++){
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
        free(hid1); free(hid2);
    }
}

/* ---- metrics ---- */
typedef struct {
    size_t n, exact, within1;
    double mae, macro_f1, kappa;
    long cm[NCMAX][NCMAX];
} met;

static void eval_split(met* mo, met* ms, const model* md,
                       const double* X, const int* L, const int* S, size_t n){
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
        if(p==t || (p>t? p-t : t-p)<=1) m->within1++;
        m->mae += fabs(LEVEL[p]-LEVEL[t]);
        m->n++;
    }
    for (int which = 0; which < 2; which++){
        met* m = which ? ms : mo;
        if (!m->n) continue;
        m->mae /= (double)m->n;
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

static void mprint(const char* tag,const met* m){
    printf("%-10s n=%-6zu exact=%.4f within1=%.4f macroF1=%.4f MAE=%.4f kappa=%.4f\n",
           tag,m->n, m->n?(double)m->exact/(double)m->n:0.0,
           m->n?(double)m->within1/(double)m->n:0.0, m->macro_f1, m->mae, m->kappa);
}

/* ---- checkpoint / resume (FIX 7) ---- */
static int save_state(const char* path, const model* m, const double* mu,
                      const double* sd, long step, double best_score){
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
    fwrite(m->W1,8,FEAT*H1,f);   fwrite(m->b1,8,H1,f);
    fwrite(m->W2,8,H1*H2,f);     fwrite(m->b2,8,H2,f);
    fwrite(m->W3,8,H2*NCLASS,f); fwrite(m->b3,8,NCLASS,f);
    fwrite(m->mW1,8,FEAT*H1,f);  fwrite(m->mb1,8,H1,f);
    fwrite(m->mW2,8,H1*H2,f);    fwrite(m->mb2,8,H2,f);
    fwrite(m->mW3,8,H2*NCLASS,f);fwrite(m->mb3,8,NCLASS,f);
    int ok = ferror(f)==0;
    fclose(f);
    return ok ? 0 : -1;
}

static int load_state(const char* path, model* m, double* mu, double* sd,
                      long* step, double* best_score){
    FILE* f=fopen(path,"rb"); if(!f) return -1;
    uint32_t magic=0; size_t dims[5];
    if (fread(&magic,sizeof magic,1,f)!=1 || magic!=CKPT_MAGIC) { fclose(f); return -1; }
    if (fread(dims,sizeof dims,1,f)!=1) { fclose(f); return -1; }
    if (dims[0]!=FEAT||dims[1]!=NCLASS||dims[2]!=H1||dims[3]!=H2||dims[4]!=BATCH)
        { fprintf(stderr,"FATAL: checkpoint dims mismatch\n"); exit(2); }
    long st; double bs; uint64_t rs;
    if (fread(&st,sizeof st,1,f)!=1 || fread(&bs,sizeof bs,1,f)!=1 ||
        fread(&rs,sizeof rs,1,f)!=1) { fclose(f); return -1; }
    if (fread(mu,8,FEAT,f)!=FEAT) { fclose(f); return -1; }
    if (fread(sd,8,FEAT,f)!=FEAT) { fclose(f); return -1; }
    if (fread(m->W1,8,FEAT*H1,f)!=FEAT*H1) { fclose(f); return -1; }
    if (fread(m->b1,8,H1,f)!=H1) { fclose(f); return -1; }
    if (fread(m->W2,8,H1*H2,f)!=H1*H2) { fclose(f); return -1; }
    if (fread(m->b2,8,H2,f)!=H2) { fclose(f); return -1; }
    if (fread(m->W3,8,H2*NCLASS,f)!=H2*NCLASS) { fclose(f); return -1; }
    if (fread(m->b3,8,NCLASS,f)!=NCLASS) { fclose(f); return -1; }
    if (fread(m->mW1,8,FEAT*H1,f)!=FEAT*H1) { fclose(f); return -1; }
    if (fread(m->mb1,8,H1,f)!=H1) { fclose(f); return -1; }
    if (fread(m->mW2,8,H1*H2,f)!=H1*H2) { fclose(f); return -1; }
    if (fread(m->mb2,8,H2,f)!=H2) { fclose(f); return -1; }
    if (fread(m->mW3,8,H2*NCLASS,f)!=H2*NCLASS) { fclose(f); return -1; }
    if (fread(m->mb3,8,NCLASS,f)!=NCLASS) { fclose(f); return -1; }
    fclose(f);
    g_step=(size_t)st; *step=st; *best_score=bs; rng_state=rs;
    return 0;
}

/* ---- .lancius export (FIX 8: default rows=1) ---- */
static int export_lancius(const model* m, const char* path, size_t rows) {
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
    lancius_node_bind_external(W3n, m->W3);
    lancius_node_bind_external(b3n, m->b3);
    lancius_node* h1 = lancius_tanh(g, lancius_add(g, lancius_matmul(g, Xn, W1n), b1n));
    lancius_node* h2 = lancius_tanh(g, lancius_add(g, lancius_matmul(g, h1, W2n), b2n));
    lancius_node* z3 = lancius_add(g, lancius_matmul(g, h2, W3n), b3n);
    if (!h1 || !h2 || !z3) {
        fprintf(stderr, "export: op builder failed: %s\n",
                lancius_error_string(lancius_get_error()));
        lancius_graph_destroy(g); return -1;
    }
    int rc = lancius_graph_save(g, path);
    if (rc != 0) fprintf(stderr, "lancius_graph_save failed: %s\n",
                         lancius_error_string(lancius_get_error()));
    lancius_graph_destroy(g);
    return rc;
}

static int verify_lancius(const char* path, const model* m,
                          const double* X, size_t n) {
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
    double worst = 0.0;
    double* ref = (double *)(void *)malloc(n*NCLASS*sizeof(double));
    if (!ref) { fprintf(stderr, "oom verify\n"); return -1; }
    fwd_logits(m, X, n, ref);
    for (size_t i = 0; i < n*NCLASS; i++) {
        double d = fabs(ref[i] - out->runtime_data[i]);
        if (d > worst) worst = d;
    }
    free(ref);
    lancius_schedule_destroy(sch); lancius_arena_destroy(ar);
    lancius_graph_destroy(g);
    printf("\n.lancius round-trip: max |diff| = %.3e  %s\n",
           worst, worst < 1e-12 ? "OK" : "MISMATCH");
    return worst < 1e-12 ? 0 : -1;
}

/* ---- self-contained gradient check for the CE objective ---- */
static void gradcheck(void){
    size_t n = BATCH > 8 ? 8 : BATCH;
    size_t save_batch = BATCH;
    BATCH = n;
    model m; memset(&m,0,sizeof m);
    m.W1=(double *)(void *)xcalloc(FEAT*H1,8,"gW1"); m.b1=(double *)(void *)xcalloc(H1,8,"gb1");
    m.W2=(double *)(void *)xcalloc(H1*H2,8,"gW2");   m.b2=(double *)(void *)xcalloc(H2,8,"gb2");
    m.W3=(double *)(void *)xcalloc(H2*NCLASS,8,"gW3");m.b3=(double *)(void *)xcalloc(NCLASS,8,"gb3");
    m.Xb=(double *)(void *)xcalloc(BATCH*FEAT,8,"gXb");
    m.Tb=(double *)(void *)xcalloc(BATCH*NCLASS,8,"gTb");
    double* X = m.Xb;                 /* bindings read these in place */
    int*    L =(int*)xcalloc(n,8,"gL");
    rseed(SEED^0x5EEDu);
    for(size_t i=0;i<FEAT*H1;i++)   m.W1[i]=gauss_()*sqrt(2.0/((double)FEAT+(double)H1));
    for(size_t i=0;i<H1*H2;i++)     m.W2[i]=gauss_()*sqrt(2.0/((double)H1+(double)H2));
    for(size_t i=0;i<H2*NCLASS;i++) m.W3[i]=gauss_()*sqrt(2.0/((double)H2+(double)NCLASS));
    for(size_t i=0;i<n*FEAT;i++) X[i]=gauss_();
    for(size_t i=0;i<n;i++){
        L[i]=(int)((u01()*(double)NCLASS));
        if (L[i]>= (int)NCLASS) L[i]=(int)NCLASS-1;
        m.Tb[i*NCLASS+L[i]]=1.0;
    }

    tgraph_build(&m);   /* binds m's buffers by pointer */
    ARENA = lancius_arena_create(256u*1024u*1024u); if(!ARENA) die("gc arena");
    lancius_arena_reset(ARENA);
    lancius_schedule_execute(BS, ARENA);
    if (lancius_get_error()!=LANCIUS_ERROR_OK) die("gc execute");
    lancius_clear_error();
    double* GW=(double *)(void *)xcalloc(H1*H2,8,"gcGW");
    lancius_node* gn = TG->grad_nodes[NW2->id];
    if(!gn||!gn->runtime_data) die("gc grad");
    memcpy(GW, gn->runtime_data, H1*H2*8);
    double loss_gc = TG->loss_node->runtime_data[0];
    tgraph_free();
    lancius_arena_destroy(ARENA); ARENA=NULL;

    /* central differences of mean-CE in plain fp64 */
    double* h1=(double *)(void *)xcalloc(H1,8,"gc h1");
    double* h2=(double *)(void *)xcalloc(H2,8,"gc h2");
    double ce=0;
    #define FORWARD_CE(M) do{ \
        ce=0; \
        for(size_t i=0;i<n;i++){ \
            for(size_t j=0;j<H1;j++){ double s=(M).b1[j]; \
                for(size_t k=0;k<FEAT;k++) s+=X[i*FEAT+k]*(M).W1[k*H1+j]; \
                h1[j]=tanh(s);} \
            for(size_t j=0;j<H2;j++){ double s=(M).b2[j]; \
                for(size_t k=0;k<H1;k++) s+=h1[k]*(M).W2[k*H2+j]; \
                h2[j]=tanh(s);} \
            double mx=-INFINITY; double zz[NCMAX]; \
            for(size_t c=0;c<NCLASS;c++){ double s=(M).b3[c]; \
                for(size_t j=0;j<H2;j++) s+=h2[j]*(M).W3[j*NCLASS+c]; \
                zz[c]=s; if(s>mx) mx=s; } \
            double lse=0; for(size_t c=0;c<NCLASS;c++) lse+=exp(zz[c]-mx); \
            ce += -((zz[L[i]]-mx)-log(lse)); \
        } \
        ce /= (double)n; \
    }while(0)
    FORWARD_CE(m);
    double rms=0;
    for(size_t i=0;i<H1*H2;i++) rms+=GW[i]*GW[i];
    rms=sqrt(rms/(double)(H1*H2)); if(!(rms>0)) rms=1.0;
    double worst=0; int probes=0; double hh=1e-6;
    for(int t=0;t<40 && probes<20;t++){
        size_t idx=(size_t)((t*7919u)%(H1*H2));
        double o=m.W2[idx];
        m.W2[idx]=o+hh; FORWARD_CE(m); double lp=ce;
        m.W2[idx]=o-hh; FORWARD_CE(m); double lm=ce;
        m.W2[idx]=o;
        double fd=(lp-lm)/(2.0*hh);
        double den=fmax(fmax(fabs(fd),fabs(GW[idx])),rms);
        double e=fabs(fd-GW[idx])/den;
        if(e>worst) worst=e;
        probes++;
    }
    printf("\ngradient check (CE): autodiff vs central differences\n"
           "  %d probes on W2, gc-loss=%.6f, worst scale-relative err = %.3e  %s\n",
           probes, loss_gc, worst, worst<1e-5?"OK":"MISMATCH");
    free(h1); free(h2); free(GW); free(L);
    mfree(&m);
    BATCH = save_batch;
}

int main(int argc, char** argv){
    const char* dir = NULL;
    const char* export_path = NULL;
    const char* resume_path = NULL;
    const char* save_dir = ".";
    int do_verify_rt = 0, feat_cli = 0, nclass_cli = 0;
    int pos = 0;
    size_t lancius_rows = 1;   /* FIX 8: row-agnostic default */
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--seed") && i+1 < argc) SEED=(unsigned)strtoul(argv[++i],NULL,10);
        else if (!strcmp(argv[i], "--lr") && i+1 < argc) LR=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--lr-min") && i+1 < argc) LR_MIN_FRAC=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--wd") && i+1 < argc) WD=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--mom") && i+1 < argc) MOM=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--clip") && i+1 < argc) CLIP=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--warmup-frac") && i+1 < argc) WARMUP_FRAC=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--eval-frac") && i+1 < argc) EVAL_FRAC=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--valfrac") && i+1 < argc) VALFRAC=strtod(argv[++i],NULL);
        else if (!strcmp(argv[i], "--export-lancius") && i+1 < argc) export_path=argv[++i];
        else if (!strcmp(argv[i], "--lancius-rows") && i+1 < argc) lancius_rows=(size_t)strtoul(argv[++i],NULL,10);
        else if (!strcmp(argv[i], "--verify-lancius")) do_verify_rt=1;
        else if (!strcmp(argv[i], "--resume") && i+1 < argc) resume_path=argv[++i];
        else if (!strcmp(argv[i], "--save-dir") && i+1 < argc) save_dir=argv[++i];
        else if (!strcmp(argv[i], "--feat") && i+1 < argc) { FEAT=(size_t)strtoul(argv[++i],NULL,10); feat_cli=1; }
        else if (!strcmp(argv[i], "--nclass") && i+1 < argc) { NCLASS=(size_t)strtoul(argv[++i],NULL,10); nclass_cli=1; }
        else if (!dir) dir = argv[i];
        else switch (pos++) {
            case 0: H1=strtoul(argv[i],NULL,10); break;
            case 1: H2=strtoul(argv[i],NULL,10); break;
            case 2: EPOCHS=atoi(argv[i]); break;
            case 3: BATCH=strtoul(argv[i],NULL,10); break;
            default: fprintf(stderr,"too many positional args\n"); return 2;
        }
    }
    if (!dir) { fprintf(stderr,
        "usage: train_verifier <corpus_dir> [H1] [H2] [epochs] [batch]\n"
        "  [--lr f] [--lr-min frac] [--wd f] [--mom f] [--clip f]\n"
        "  [--warmup-frac f] [--eval-frac f] [--valfrac f] [--seed s]\n"
        "  [--export-lancius p] [--lancius-rows r] [--verify-lancius]\n"
        "  [--resume last.bin] [--save-dir d]\n"); return 2; }

    size_t ntrain=0, ntest=0;
    size_t hdr_feat=0, hdr_nclass=0;
    read_hdr(dir, &hdr_feat, &hdr_nclass, &ntrain, &ntest);
    if (!feat_cli)  FEAT = hdr_feat;    /* dims come from the corpus (FIX 9) */
    if (!nclass_cli) NCLASS = hdr_nclass;
    if (NCLASS < 2 || NCLASS > NCMAX) die("NCLASS out of range");

    corpus tr = load(dir, "train", FEAT, ntrain, "train");
    corpus te = load(dir, "test",  FEAT, ntest,  "test");

    printf("================================================================\n");
    printf("  Lancius unified verifier trainer  %zu -> %zu -> %zu -> %zu\n"
           "  (%.2fM params)  CE objective, persistent graph\n",
           FEAT, H1, H2, NCLASS, (double)nparams()/1e6);
    printf("================================================================\n");

    /* split + normalize (mu/sd from fit rows only) */
    size_t* idx=(size_t*)xcalloc(tr.n,sizeof(size_t),"idx");
    for(size_t i=0;i<tr.n;i++) idx[i]=i;
    rseed(SEED);
    for(size_t i=tr.n-1;i>0;i--){                    /* Fisher-Yates */
        size_t j=(size_t)(u01()*(double)(i+1));
        size_t t=idx[i]; idx[i]=idx[j]; idx[j]=t;
    }
    size_t nval=(size_t)(VALFRAC*(double)tr.n), nfit=tr.n-nval;

    double* mu=(double *)(void *)xcalloc(FEAT,8,"mu");
    double* sd=(double *)(void *)xcalloc(FEAT,8,"sd");
    for(size_t q=0;q<nfit;q++){ size_t i=idx[q];
        for(size_t k=0;k<FEAT;k++) mu[k]+=tr.X[i*FEAT+k]; }
    for(size_t k=0;k<FEAT;k++) mu[k]/=(double)nfit;
    for(size_t q=0;q<nfit;q++){ size_t i=idx[q];
        for(size_t k=0;k<FEAT;k++){ double d=tr.X[i*FEAT+k]-mu[k]; sd[k]+=d*d; } }
    for(size_t k=0;k<FEAT;k++){ sd[k]=sqrt(sd[k]/(double)nfit);
        if(!(sd[k]>1e-12)) sd[k]=1.0; }
    for(size_t q=0;q<nfit;q++){ size_t i=idx[q];
        for(size_t k=0;k<FEAT;k++) tr.X[i*FEAT+k]=(tr.X[i*FEAT+k]-mu[k])/sd[k]; }
    for(size_t q=0;q<nval;q++){ size_t i=idx[nfit+q];
        for(size_t k=0;k<FEAT;k++) tr.X[i*FEAT+k]=(tr.X[i*FEAT+k]-mu[k])/sd[k]; }
    for(size_t i=0;i<te.n;i++)
        for(size_t k=0;k<FEAT;k++) te.X[i*FEAT+k]=(te.X[i*FEAT+k]-mu[k])/sd[k];

    model m; minit(&m);
    double best_score=-1.0, best_mae=1e30;
    long step = 0;

    char pbest[1024], plast[1024];
    snprintf(pbest,sizeof pbest,"%s/best.bin",save_dir);
    snprintf(plast,sizeof plast,"%s/last.bin",save_dir);

    if (resume_path) {
        double bs;
        if (load_state(resume_path,&m,mu,sd,&step,&bs)!=0) die2("resume failed",resume_path);
        best_score = bs;
        printf("resumed from %s (step %ld, best %.4f)\n",resume_path,step,bs);
    }

    gradcheck();   /* CE objective sanity before any training */

    grad_registry(&m);
    ARENA=lancius_arena_create(1024u*1024u*1024u); if(!ARENA) die("arena");
    tgraph_build(&m);

    /* val split kept contiguous for eval */
    double* valX=(double *)(void *)xcalloc(nval*FEAT,8,"valX");
    int* valL=(int*)xcalloc(nval,8,"valL");
    int* valS=(int*)xcalloc(nval,8,"valS");
    for(size_t q=0;q<nval;q++){
        size_t i=idx[nfit+q];
        memcpy(valX+q*FEAT, tr.X+i*FEAT, FEAT*8);
        valL[q]=tr.L[i]; valS[q]=tr.S[i];
    }

    size_t steps_per_epoch=(nfit+BATCH-1)/BATCH;
    size_t eval_every=(size_t)(EVAL_FRAC*(double)steps_per_epoch);
    if (eval_every==0) eval_every=steps_per_epoch;
    /* schedule spans the whole planned run, including already-done steps */
    size_t total_steps=steps_per_epoch*(size_t)EPOCHS + (size_t)step;
    size_t warmup=(size_t)(WARMUP_FRAC*(double)total_steps);
    double lr_min=LR*LR_MIN_FRAC;

    printf("\nfit=%zu val=%zu test=%zu steps/epoch=%zu total=%zu warmup=%zu\n",
           nfit,nval,te.n,steps_per_epoch,total_steps,warmup);
    printf("lr=%.3g lr_min=%.3g mom=%.2f wd=%.1g clip=%.1g\n",
           LR,lr_min,MOM,WD,CLIP);
    printf("\n   step   lr        CE(ema)   val-exact  step-exact  MAE\n");
    printf("-----------------------------------------------------------\n");

    double ema_ce=0; int have_ema=0;
    for(int ep=0; ep<EPOCHS; ep++){
        /* FIX 2: proper Fisher-Yates reshuffle of the fit portion */
        for(size_t i=nfit-1;i>0;i--){
            size_t j=(size_t)(u01()*(double)(i+1));
            size_t t=idx[i]; idx[i]=idx[j]; idx[j]=t;
        }
        for(size_t s=0; s<nfit; s+=BATCH){
            size_t rows=nfit-s; if(rows>BATCH) rows=BATCH;
            for(size_t r=0;r<BATCH;r++){        /* replay with equal tail weights */
                size_t copy=r%rows;
                size_t repeats=BATCH/rows+(copy<BATCH%rows);
                double row_weight=(double)BATCH/((double)rows*(double)repeats);
                size_t src=idx[s+copy];
                memcpy(m.Xb+r*FEAT,tr.X+src*FEAT,FEAT*8);
                for(size_t c=0;c<NCLASS;c++) m.Tb[r*NCLASS+c]=0.0;
                m.Tb[r*NCLASS+tr.L[src]]=row_weight;
            }
            double lr = lancius_lr_warmup_cosine((int)g_step,(int)warmup,
                                                 (int)total_steps,LR,lr_min);
            double ce = step_model(&m);
            ema_ce = have_ema ? 0.98*ema_ce+0.02*ce : ce;
            have_ema = 1;
            apply_step(&m,lr);
            g_step++; step=(long)g_step;
            if (g_step % eval_every == 0 || g_step == total_steps){
                met mo, ms;
                eval_split(&mo,&ms,&m,valX,valL,valS,nval);
                double oe=(double)mo.exact/(double)mo.n;
                double se=ms.n? (double)ms.exact/(double)ms.n : 0.0;
                double score=0.5*(oe+se);
                printf("%7zu  %.3g  %8.4f  %8.4f   %8.4f  %.4f%s\n",
                       g_step,lr,ema_ce,oe,se,mo.mae,
                       score>best_score||(score==best_score&&mo.mae<best_mae)
                       ? "  <- best" : "");
                fflush(stdout);
                if (score>best_score || (score==best_score && mo.mae<best_mae)){
                    best_score=score; best_mae=mo.mae;
                    if (save_state(pbest,&m,mu,sd,step,best_score)!=0)
                        fprintf(stderr,"WARN: cannot write %s\n",pbest);
                }
            }
        }
        if (save_state(plast,&m,mu,sd,step,best_score)!=0)
            fprintf(stderr,"WARN: cannot write %s\n",plast);
    }

    /* restore best snapshot for final eval + export */
    {
        double bs; long st;
        if (load_state(pbest,&m,mu,sd,&st,&bs)!=0) die("best snapshot unreadable");
    }
    printf("\nselected best score %.4f (mean of val overall+per-step exact)\n",
           best_score);

    printf("\n================ HELD-OUT TEST ================\n");
    met mo, ms;
    eval_split(&mo,&ms,&m,te.X,te.L,te.S,te.n);
    mprint("overall",&mo);
    mprint("per-step",&ms);
    for (int which=0; which<2; which++){
        met* mm = which? &ms : &mo;
        printf("\nconfusion (%s) rows=true {-1,-.5,0,+.5,+1} cols=pred\n",
               which? "per-step":"overall");
        printf("        ");
        for(size_t c=0;c<NCLASS;c++) printf("%9.1f",LEVEL[c]);
        printf("\n");
        for(size_t r=0;r<NCLASS;r++){
            printf("%+5.1f  ",LEVEL[r]);
            for(size_t c=0;c<NCLASS;c++) printf("%9ld",mm->cm[r][c]);
            printf("\n");
        }
    }

    if (export_path) {
        if (export_lancius(&m, export_path, lancius_rows) == 0) {
            struct stat st_;
            size_t fsz = stat(export_path,&st_)==0 ? (size_t)st_.st_size : 0;
            printf("\nwrote %s (%zu bytes, batch=%zu rows, %.2fM params)\n",
                   export_path,fsz,lancius_rows,(double)nparams()/1e6);
        } else { fprintf(stderr,"export FAILED\n"); return 2; }
        if (do_verify_rt) {
            if (verify_lancius(export_path,&m,valX,lancius_rows)!=0) {
                fprintf(stderr,"round-trip FAILED\n"); return 2;
            }
        }
    }

    /* per-algorithm held-out report */
    {
        char mp[600]; snprintf(mp,sizeof mp,"%s/algos.txt",dir);
        FILE* mf=fopen(mp,"r");
        if (mf) {
            char names[256][64]; int nalgo=0;
            while (nalgo<256 && fgets(names[nalgo],sizeof names[nalgo],mf)) {
                char* nl=strchr(names[nalgo],'\n'); if(nl) *nl=0;
                if(names[nalgo][0]) nalgo++;
            }
            fclose(mf);
            int* nrows=(int*)xcalloc((size_t)nalgo,sizeof(int),"nrows");
            int* nok  =(int*)xcalloc((size_t)nalgo,sizeof(int),"nok");
            double* z=(double *)(void *)malloc(te.n*NCLASS*8);
            if (z) {
                fwd_logits(&m,te.X,te.n,z);
                for(size_t i=0;i<te.n;i++){
                    if (te.S[i]!=0) continue;
                    int ai=te.A[i];
                    if (ai<0||ai>=nalgo) continue;
                    int p=0;
                    for(size_t c=1;c<NCLASS;c++) if(z[i*NCLASS+c]>z[i*NCLASS+p]) p=(int)c;
                    nrows[ai]++; if(p==te.L[i]) nok[ai]++;
                }
            }
            free(z);
            printf("\nper-algorithm held-out accuracy (overall rows)\n");
            for(int a2=0;a2<nalgo;a2++)
                printf("  %-3d %-40s %8.4f  (%d/%d)\n",a2,names[a2],
                       nrows[a2]? (double)nok[a2]/nrows[a2] : 0.0,
                       nok[a2],nrows[a2]);
            free(nrows); free(nok);
        } else fprintf(stderr,"WARN: no algos.txt, skipping per-algorithm report\n");
    }

    /* ASCII model dump (bit-verified text format) */
    {
        char p[600]; snprintf(p,sizeof p,"%s/model_dump.txt",save_dir);
        FILE* f=fopen(p,"w");
        if(!f) fprintf(stderr,"WARN: cannot write %s\n",p);
        else{
            fprintf(f,"H1 %zu\nH2 %zu\nFEAT %zu\nNCLASS %zu\n",H1,H2,FEAT,NCLASS);
            for(size_t k=0;k<FEAT;k++) fprintf(f,"MU %.17g\n",mu[k]);
            for(size_t k=0;k<FEAT;k++) fprintf(f,"SD %.17g\n",sd[k]);
            for(size_t i=0;i<FEAT*H1;i++) fprintf(f,"W1 %.17g\n",m.W1[i]);
            for(size_t i=0;i<H1;i++) fprintf(f,"B1 %.17g\n",m.b1[i]);
            for(size_t i=0;i<H1*H2;i++) fprintf(f,"W2 %.17g\n",m.W2[i]);
            for(size_t i=0;i<H2;i++) fprintf(f,"B2 %.17g\n",m.b2[i]);
            for(size_t i=0;i<H2*NCLASS;i++) fprintf(f,"W3 %.17g\n",m.W3[i]);
            for(size_t i=0;i<NCLASS;i++) fprintf(f,"B3 %.17g\n",m.b3[i]);
            fclose(f);
            printf("\nwrote %s\n",p);
        }
    }

    tgraph_free();
    lancius_arena_destroy(ARENA);
    free(valX); free(valL); free(valS);
    free(idx); free(mu); free(sd);
    mfree(&m);
    free(tr.X);free(tr.L);free(tr.S);free(tr.A);
    free(te.X);free(te.L);free(te.S);free(te.A);
    return 0;
}
