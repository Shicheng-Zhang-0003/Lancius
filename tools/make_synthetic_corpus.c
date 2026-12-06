/*
 * make_synthetic_corpus.c -- C replacement for make_synthetic_corpus.py.
 *
 * Byte-identical output is the contract: the PRNG below reproduces
 * CPython's random.Random seeded with 20261026 exactly (MT19937 seeded
 * via init_by_array, random() = (a*67108864.0 + b) * 2^-53 over two
 * tempered draws, gauss() = the Lambert-Meertens cos/sin polar form
 * with its cached second value).  cos/sin/log/sqrt go through the same
 * libm CPython calls, in the same operation order, so the emitted
 * float64 rows match the Python tool bit for bit (pinned by
 * tools/audit/test_prm_extract_equiv.py).
 *
 * Output layout (unchanged): corpus.hdr text lines + {train,val,test}
 * .X.bin float64, .L/.S/.A.bin int32, under data_synthetic/.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <sys/stat.h>
#include <sys/types.h>

/* ---- CPython-compatible MT19937 ---- */
#define MT_N 624
#define MT_M 397
static uint32_t mt_state[MT_N];
static int mt_idx = MT_N;

static void mt_init_genrand(uint32_t s) {
    mt_state[0] = s;
    for (int i = 1; i < MT_N; i++)
        mt_state[i] = 1812433253u * (mt_state[i-1] ^ (mt_state[i-1] >> 30))
                    + (uint32_t)i;
}

static void mt_init_by_array(const uint32_t* key, size_t keylen) {
    mt_init_genrand(19650218u);
    int i = 1, j = 0;
    int k = MT_N > (int)keylen ? MT_N : (int)keylen;
    for (; k > 0; k--) {
        mt_state[i] = (mt_state[i] ^ ((mt_state[i-1] ^ (mt_state[i-1] >> 30))
                                      * 1664525u))
                    + key[j] + (uint32_t)j;
        i++; j++;
        if (i >= MT_N) { mt_state[0] = mt_state[MT_N - 1]; i = 1; }
        if (j >= (int)keylen) j = 0;
    }
    for (k = MT_N - 1; k > 0; k--) {
        mt_state[i] = (mt_state[i] ^ ((mt_state[i-1] ^ (mt_state[i-1] >> 30))
                                      * 1566083941u))
                    - (uint32_t)i;
        i++;
        if (i >= MT_N) { mt_state[0] = mt_state[MT_N - 1]; i = 1; }
    }
    mt_state[0] = 0x80000000u;
    mt_idx = MT_N; /* forces a twist on the first draw, as in CPython */
}

static void mt_twist(void) {
    static const uint32_t mag01[2] = { 0u, 0x9908b0dfu };
    for (int i = 0; i < MT_N; i++) {
        uint32_t y = (mt_state[i] & 0x80000000u)
                   | (mt_state[(i + 1) % MT_N] & 0x7fffffffu);
        mt_state[i] = mt_state[(i + MT_M) % MT_N] ^ (y >> 1) ^ mag01[y & 1u];
    }
}

static uint32_t mt_genrand(void) {
    if (mt_idx >= MT_N) { mt_twist(); mt_idx = 0; }
    uint32_t y = mt_state[mt_idx++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

static double py_random(void) {
    uint32_t a = mt_genrand() >> 5;
    uint32_t b = mt_genrand() >> 6;
    return ((double)a * 67108864.0 + (double)b) * (1.0 / 9007199254740992.0);
}

static int gauss_has_next = 0;
static double gauss_next = 0.0;

static double py_gauss(void) {
    if (gauss_has_next) {
        gauss_has_next = 0;
        return gauss_next;
    }
    double x2pi = py_random() * (2.0 * 3.141592653589793);
    double g2rad = sqrt(-2.0 * log(1.0 - py_random()));
    double z = cos(x2pi) * g2rad;
    gauss_next = sin(x2pi) * g2rad;
    gauss_has_next = 1;
    return z;
}

/* ---- corpus generation (mirrors gen()/write_split()) ---- */
#define OUTDIR "data_synthetic"
#define FEAT 10
#define NCLASS 2
#define NTRAIN 300
#define NVAL 80
#define NTEST 80
#define POS_FRAC 0.15

static int gen_split(const char* split, int n) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s.X.bin", OUTDIR, split);
    FILE* fx = fopen(path, "wb");
    snprintf(path, sizeof path, "%s/%s.L.bin", OUTDIR, split);
    FILE* fl = fopen(path, "wb");
    snprintf(path, sizeof path, "%s/%s.S.bin", OUTDIR, split);
    FILE* fs = fopen(path, "wb");
    snprintf(path, sizeof path, "%s/%s.A.bin", OUTDIR, split);
    FILE* fa = fopen(path, "wb");
    if (!fx || !fl || !fs || !fa) {
        fprintf(stderr, "cannot write split %s under %s\n", split, OUTDIR);
        return -1;
    }
    int npos = 0;
    for (int i = 0; i < n; i++) {
        int is_pos = py_random() < POS_FRAC;
        double row[FEAT];
        for (int j = 0; j < FEAT; j++) row[j] = py_gauss();
        if (is_pos) { row[0] += 1.5; row[1] += 1.5; row[2] += 1.0; npos++; }
        int32_t label = is_pos ? 1 : 0;
        int32_t sid = i % 5;
        int32_t aid = i;
        fwrite(row, sizeof(double), FEAT, fx);
        fwrite(&label, sizeof(int32_t), 1, fl);
        fwrite(&sid, sizeof(int32_t), 1, fs);
        fwrite(&aid, sizeof(int32_t), 1, fa);
    }
    fclose(fx); fclose(fl); fclose(fs); fclose(fa);
    return npos;
}

int main(void) {
    uint32_t key[1] = { 20261026u };
    mt_init_by_array(key, 1);

    mkdir(OUTDIR, 0777);

    int pos_tr = gen_split("train", NTRAIN);
    int pos_va = gen_split("val", NVAL);
    int pos_te = gen_split("test", NTEST);
    if (pos_tr < 0 || pos_va < 0 || pos_te < 0) return 2;

    char hpath[4096];
    snprintf(hpath, sizeof hpath, "%s/corpus.hdr", OUTDIR);
    FILE* fh = fopen(hpath, "w");
    if (!fh) { fprintf(stderr, "cannot write %s\n", hpath); return 2; }
    fprintf(fh, "FEAT %d\n", FEAT);
    fprintf(fh, "NCLASS %d\n", NCLASS);
    fprintf(fh, "NTRAIN %d\n", NTRAIN);
    fprintf(fh, "NVAL %d\n", NVAL);
    fprintf(fh, "NTEST %d\n", NTEST);
    fclose(fh);

    printf("Wrote synthetic corpus to %s/\n", OUTDIR);
    printf("  FEAT=%d NCLASS=%d\n", FEAT, NCLASS);
    printf("  train=%d (pos=%d)  val=%d (pos=%d)  test=%d (pos=%d)\n",
           NTRAIN, pos_tr, NVAL, pos_va, NTEST, pos_te);
    printf("\n");
    printf("Next:\n");
    printf("  ./build/bin/train_i5 %s 64 32 20 64\n", OUTDIR);
    printf("  ./build/bin/train_i5 %s 64 32 20 64 --export-lancius %s/i5.lancius --verify-lancius\n",
           OUTDIR, OUTDIR);
    return 0;
}
