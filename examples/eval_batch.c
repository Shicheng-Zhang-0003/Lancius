/* eval_batch -- fast corpus evaluator (C replacement for the Python
 * eval_2m4_all.py loop).  Loads the ALU bridge once, streams corpus
 * rows, and reports per-family accuracy/MAE/MSE (overall + per-step).
 *
 * Clone-1 mode (default) is exact for aliased trees (all clones are
 * the same graph) and ~8x faster than the Python ensemble loop;
 * --clones 8 uses the bridge median ensemble.
 *
 * Usage:
 *   eval_batch --plugin P.so --models DIR --corpus DIR
 *              [--split test] [--rows N] [--clones 1|8] [--families a,b,..]
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>
#include <stdint.h>

typedef int (*init_fn)(const char*);
typedef int (*one_fn)(int,int,const double*,int,double*,float*);
typedef int (*ens_fn)(int,const double*,int,double*,double*,float*);
typedef void (*clean_fn)(void);

static const char* FAMS[8] = {"algebra","calculus","linear_algebra",
    "number_theory","probability","combinatorics","geometry","logic"};
static const double LEVELS[5] = {-1.0,-0.5,0.0,0.5,1.0};
#define FEAT 65

static double MU[FEAT], SDv[FEAT];

static void die(const char* m){ fprintf(stderr,"FATAL: %s\n",m); exit(2); }

static void load_musd(const char* corpus){
    char p[1024]; snprintf(p,sizeof p,"%s/mu_sd.txt",corpus);
    FILE* f=fopen(p,"r"); if(!f) die("mu_sd.txt");
    int nm=0, ns=0; char line[256];
    while (fgets(line,sizeof line,f)){
        if (line[0]=='M'&&line[1]=='U'&&line[2]==' ') MU[nm++]=strtod(line+3,NULL);
        else if (line[0]=='S'&&line[1]=='D'&&line[2]==' ') SDv[ns++]=strtod(line+3,NULL);
    }
    fclose(f);
    if (nm<FEAT||ns<FEAT) die("mu_sd.txt incomplete");
    for(int k=0;k<FEAT;k++) if(!(SDv[k]>1e-12)) SDv[k]=1.0;
}

typedef struct { double n, exact, mae, mse; } met;
static void met_add(met* m, double pred, int label){
    double t = LEVELS[label];
    long cls = lround((pred+1.0)*2.0);
    if (cls<0) cls=0;
    if (cls>4) cls=4;
    if (cls==label) m->exact++;
    double e = pred-t;
    m->mae += fabs(e); m->mse += e*e; m->n++;
}
static void met_finish(met* m){ if(m->n){ m->mae/=m->n; m->mse/=m->n; } }

int main(int argc, char** argv){
    const char* plugin="generation_2/2M/2M5/plugin/alu_verify_inprocess.so";
    const char* models="generation_2/2M/2M5/models";
    const char* corpus="generation_1/I7/corpus";
    const char* split="test";
    long rows_cap=200;
    int clones=1;
    int fam_mask=0xFF; /* bitmask over FAMS */
    for(int i=1;i<argc;i++){
        if(!strcmp(argv[i],"--plugin")&&i+1<argc) plugin=argv[++i];
        else if(!strcmp(argv[i],"--models")&&i+1<argc) models=argv[++i];
        else if(!strcmp(argv[i],"--corpus")&&i+1<argc) corpus=argv[++i];
        else if(!strcmp(argv[i],"--split")&&i+1<argc) split=argv[++i];
        else if(!strcmp(argv[i],"--rows")&&i+1<argc) rows_cap=strtol(argv[++i],NULL,10);
        else if(!strcmp(argv[i],"--clones")&&i+1<argc) clones=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--families")&&i+1<argc){
            fam_mask=0; char* spec=argv[++i];
            for(int f=0;f<8;f++){
                size_t L=strlen(FAMS[f]);
                for(char* p=spec;;p++){
                    if(!strncmp(p,FAMS[f],L) && (p[L]==','||p[L]=='\0')) fam_mask|=(1<<f);
                    if(!*p) break;
                }
            }
        }
        else { fprintf(stderr,"unknown arg %s\n",argv[i]); return 2; }
    }
    if (clones!=1 && clones!=8) die("--clones must be 1 or 8");
    void* lib = dlopen(plugin, RTLD_NOW);
    if(!lib) die(dlerror());
    init_fn init_shared=(init_fn)dlsym(lib,"lancius_verify_init_shared");
    init_fn init_full=(init_fn)dlsym(lib,"lancius_verify_init");
    one_fn vone=(one_fn)dlsym(lib,"lancius_verify_one");
    ens_fn vens=(ens_fn)dlsym(lib,"lancius_verify_ensemble");
    clean_fn cleanup=(clean_fn)dlsym(lib,"lancius_verify_cleanup");
    if(!vone||!vens||!cleanup) die("bridge symbols");
    int rc = (clones==8 && init_full) ? init_full(models) : (init_shared?init_shared(models):init_full(models));
    if(rc!=0) die("bridge init");
    load_musd(corpus);
    printf("[eval_batch] models=%s split=%s clones=%d rows=%ld\n", models, split, clones, rows_cap);
    double tot_n=0, tot_acc=0;
    for(int f=0;f<8;f++){
        if(!(fam_mask&(1<<f))) continue;
        char px[1024],pl[1024],ps[1024];
        snprintf(px,sizeof px,"%s/%s/%s.X.bin",corpus,FAMS[f],split);
        snprintf(pl,sizeof pl,"%s/%s/%s.L.bin",corpus,FAMS[f],split);
        snprintf(ps,sizeof ps,"%s/%s/%s.S.bin",corpus,FAMS[f],split);
        FILE* fx=fopen(px,"rb"); FILE* fl=fopen(pl,"rb");
        if(!fx||!fl){ printf("  %s MISSING\n",FAMS[f]); continue; }
        fseek(fx,0,SEEK_END); long xb=ftell(fx); fseek(fx,0,SEEK_SET);
        long nrows = xb/(FEAT*sizeof(double));
        if(rows_cap>0 && nrows>rows_cap) nrows=rows_cap;
        FILE* fs=fopen(ps,"rb");
        met mo={0,0,0,0}, ms={0,0,0,0};
        double* row=(double*)malloc(FEAT*sizeof(double));
        double* xn=(double*)malloc(FEAT*sizeof(double));
        for(long i=0;i<nrows;i++){
            if(fread(row,sizeof(double),FEAT,fx)!=(size_t)FEAT) break;
            int32_t lab; if(fread(&lab,sizeof lab,1,fl)!=1) break;
            int32_t s=1; if(fs){ if(fread(&s,sizeof s,1,fs)!=1) s=1; }
            for(int k=0;k<FEAT;k++){
                double v=(row[k]-MU[k])/SDv[k];
                if(v>8.0)v=8.0;
                if(v<-8.0)v=-8.0;
                xn[k]=v;
            }
            double pred=0.0;
            if(clones==1){
                float conf=0; double vv=0;
                if(vone(f,(int)1,xn,FEAT,&vv,&conf)!=0){ fprintf(stderr,"verify_one failed\n"); return 1; }
                pred=vv;
            } else {
                double vs[8]; double med=0; float conf=0;
                if(vens(f,xn,FEAT,&med,vs,&conf)!=0){ fprintf(stderr,"verify_ensemble failed\n"); return 1; }
                pred=med;
            }
            met_add(s>0?&ms:&mo, pred, lab);
        }
        free(row); free(xn);
        fclose(fx); fclose(fl); if(fs)fclose(fs);
        met_finish(&mo); met_finish(&ms);
        double nall=mo.n+ms.n;
        double accall = nall? ((mo.exact+ms.exact)/nall):0;
        printf("  %-16s id=%d n=%5.0f acc=%.3f MAE=%.6g MSE=%.6g | overall n=%.0f acc=%.3f MAE=%.6g | step n=%.0f acc=%.3f MAE=%.6g\n",
               FAMS[f], f, nall, accall,
               nall? (mo.mae*mo.n+ms.mae*ms.n)/nall:0, nall? (mo.mse*mo.n+ms.mse*ms.n)/nall:0,
               mo.n, mo.n?mo.exact/mo.n:0, mo.mae,
               ms.n, ms.n?ms.exact/ms.n:0, ms.mae);
        tot_n+=nall; tot_acc+=mo.exact+ms.exact;
    }
    printf("[eval_batch] macro n=%.0f acc=%.4f\n", tot_n, tot_n?tot_acc/tot_n:0);
    cleanup();
    return 0;
}
