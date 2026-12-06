/* audit_avx_dot -- correctness + speed check for lancius_dot (avx_dot.h).
 * Random vectors across size boundary cases; asm result must match the
 * scalar reference to relative 1e-12.  Prints a bench ratio. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include "avx_dot.h"

static double ref_dot(const double* a, const double* b, size_t n){
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += a[i]*b[i];
    return s;
}

static uint64_t rs = 0x4D595DF4D0F33173ULL;
static double rnd(void){
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return (double)(rs >> 11) / 9007199254740992.0 * 2.0 - 1.0;
}

int main(void){
    int fails = 0;
    size_t sizes[] = {0,1,2,3,4,7,8,15,16,17,31,32,33,63,64,65,100,127,128,129,1000,4096};
    printf("fma_ok=%d\n", lancius_dot_fma_ok());
    for (size_t si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
        size_t n = sizes[si];
        double* a = malloc((n?n:1)*sizeof(double));
        double* b = malloc((n?n:1)*sizeof(double));
        for (size_t i = 0; i < n; i++) { a[i]=rnd()*3.0; b[i]=rnd()*3.0; }
        double got = lancius_dot(a, b, n);
        double want = ref_dot(a, b, n);
        double rel = fabs(got-want) / (1.0 + fabs(want));
        if (rel > 1e-12) { printf("  FAIL n=%zu got=%.17g want=%.17g rel=%.3e\n", n, got, want, rel); fails++; }
        free(a); free(b);
    }
    printf("%s: size sweep\n", fails ? "FAIL" : "PASS");
    /* bench: n=4096 dot, 2000 iters */
    {
        size_t n = 4096;
        double* a = malloc(n*sizeof(double)); double* b = malloc(n*sizeof(double));
        for (size_t i = 0; i < n; i++) { a[i]=rnd(); b[i]=rnd(); }
        struct timespec t0, t1;
        int iters = 2000;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        double acc=0.0;
        for (int i = 0; i < iters; i++) acc += lancius_dot(a,b,n);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double asm_s = (t1.tv_sec-t0.tv_sec) + (t1.tv_nsec-t0.tv_nsec)/1e9;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        double acc2=0.0;
        for (int i = 0; i < iters; i++) acc2 += ref_dot(a,b,n);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ref_s = (t1.tv_sec-t0.tv_sec) + (t1.tv_nsec-t0.tv_nsec)/1e9;
        printf("bench n=4096: asm %.4fs scalar %.4fs speedup %.2fx (acc diff %.3e)\n",
               asm_s, ref_s, ref_s/asm_s, fabs(acc-acc2));
        free(a); free(b);
    }
    printf("AVX DOT AUDIT: %s (%d failures)\n", fails?"FAIL":"ALL PROOFS HOLD", fails);
    return fails != 0;
}
