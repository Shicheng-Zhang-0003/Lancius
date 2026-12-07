/* batch_verdicts -- C replacement for graph3d_train.py's per-row
 * Python ALU-verdict loop.  Reads float64 feature rows (already
 * normalized), writes float64 clone-1 verdicts, same bridge calls
 * the Python loop made (lancius_verify_one, clone 1).
 *
 * Usage:
 *   batch_verdicts --plugin P.so --models DIR --family IDX
 *                  --in X.bin --out V.bin [--rows N] [--dim 65]
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <stdint.h>

typedef int (*init_fn)(const char*);
typedef int (*one_fn)(int,int,const double*,int,double*,float*);
typedef void (*clean_fn)(void);

static void die(const char* m){ fprintf(stderr,"FATAL: %s\n",m); exit(2); }

int main(int argc, char** argv){
    const char* plugin="generation_2/2M/2M5/plugin/alu_verify_inprocess.so";
    const char* models="generation_2/2M/2M5/models";
    const char* inpath=NULL; const char* outpath=NULL;
    int fam=0; long dim=65; long rows_cap=0;
    for(int i=1;i<argc;i++){
        if(!strcmp(argv[i],"--plugin")&&i+1<argc) plugin=argv[++i];
        else if(!strcmp(argv[i],"--models")&&i+1<argc) models=argv[++i];
        else if(!strcmp(argv[i],"--family")&&i+1<argc) fam=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--in")&&i+1<argc) inpath=argv[++i];
        else if(!strcmp(argv[i],"--out")&&i+1<argc) outpath=argv[++i];
        else if(!strcmp(argv[i],"--dim")&&i+1<argc) dim=strtol(argv[++i],NULL,10);
        else if(!strcmp(argv[i],"--rows")&&i+1<argc) rows_cap=strtol(argv[++i],NULL,10);
        else { fprintf(stderr,"unknown arg %s\n",argv[i]); return 2; }
    }
    if(!inpath||!outpath||dim<=0) die("need --in/--out and dim>0");
    void* lib=dlopen(plugin,RTLD_NOW); if(!lib) die(dlerror());
    init_fn init_shared=(init_fn)dlsym(lib,"lancius_verify_init_shared");
    init_fn init_full=(init_fn)dlsym(lib,"lancius_verify_init");
    one_fn vone=(one_fn)dlsym(lib,"lancius_verify_one");
    clean_fn cleanup=(clean_fn)dlsym(lib,"lancius_verify_cleanup");
    if(!vone||!cleanup) die("bridge symbols");
    int rc = init_shared ? init_shared(models) : init_full(models);
    if(rc!=0) die("bridge init");
    FILE* fin=fopen(inpath,"rb"); if(!fin) die("cannot open input");
    FILE* fout=fopen(outpath,"wb"); if(!fout) die("cannot open output");
    double* row=(double*)malloc(dim*sizeof(double));
    long n=0;
    while (1){
        if (rows_cap>0 && n>=rows_cap) break;
        if (fread(row,sizeof(double),dim,fin)!=(size_t)dim) break;
        double vv=0.0; float conf=0.0f;
        if (vone(fam,1,row,(int)dim,&vv,&conf)!=0){
            fprintf(stderr,"FATAL: verify_one failed row %ld\n",n); return 1;
        }
        fwrite(&vv,sizeof vv,1,fout);
        n++;
    }
    free(row); fclose(fin); fclose(fout);
    cleanup();
    printf("%ld\n", n);
    return 0;
}
