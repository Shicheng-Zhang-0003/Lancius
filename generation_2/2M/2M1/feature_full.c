/*
 * feature_full.c -- complete C port of the live feature-extraction path
 * (generation_2/2M/2M1/feature_extractor.py extract_features, step_idx=-1).
 *
 * Covers: claimed-final-answer parsing, algorithm keyword matching,
 * deterministic problem parsing (gcd/mod/determinant/linear/quadratic/
 * integral/dot/slope/arithmetic), KNOWN_PROBLEMS table, exact rational
 * canonical-step computation for the 21 base algorithms, acceptable-
 * final logic (answer-only contract), sparse predicates, and pinned
 * normalization.  Semantics mirror the Python implementation exactly;
 * the Python path remains as fallback (feature_extractor.py) for
 * explicit custom params and step_idx != -1.
 *
 * Return: 0 = row written (including fail-closed patterns),
 *        -2 = caller must use the Python path, -1 = bad args.
 *
 * Build:
 *   gcc -O3 -fPIC -shared -o generation_2/2M/2M1/feature_full.so \
 *       generation_2/2M/2M1/feature_full.c -lm
 */

#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <ctype.h>

/* ---------------- rationals (exact, __int128) ---------------- */
typedef struct { __int128 n; __int128 d; } rat; /* d > 0 after norm */

static __int128 i128_abs(__int128 x){ return x < 0 ? -x : x; }
static __int128 i128_gcd(__int128 a, __int128 b){
    a = i128_abs(a); b = i128_abs(b);
    while (b != 0) { __int128 t = a % b; a = b; b = t; }
    return a == 0 ? 1 : a;
}
static int rat_norm_(rat* r){
    if (r->d == 0) return -1;
    if (r->d < 0) { r->d = -r->d; r->n = -r->n; }
    __int128 g = i128_gcd(r->n, r->d);
    r->n /= g; r->d /= g;
    return 0;
}
static rat rat_make(long long n, long long d){ rat r; r.n = n; r.d = d; rat_norm_(&r); return r; }
static rat rat_int(long long v){ rat r; r.n = v; r.d = 1; return r; }
static int rat_add(rat* out, rat a, rat b){ out->n = a.n*b.d + b.n*a.d; out->d = a.d*b.d; return rat_norm_(out); }
static int rat_sub(rat* out, rat a, rat b){ out->n = a.n*b.d - b.n*a.d; out->d = a.d*b.d; return rat_norm_(out); }
static int rat_mul(rat* out, rat a, rat b){ out->n = a.n*b.n; out->d = a.d*b.d; return rat_norm_(out); }
static int rat_div(rat* out, rat a, rat b){
    if (b.n == 0) return -1;
    out->n = a.n*b.d; out->d = a.d*b.n; return rat_norm_(out);
}
static int rat_pow(rat* out, rat a, long long e){
    if (e < 0) return -2;
    rat r = rat_int(1);
    while (e > 0) {
        if (e & 1LL) { if (rat_mul(&r, r, a) != 0) return -1; }
        e >>= 1;
        if (e) { if (rat_mul(&a, a, a) != 0) return -1; }
    }
    *out = r;
    return 0;
}
static int rat_eq(rat a, rat b){ return a.n == b.n && a.d == b.d; }
static int rat_is_int(rat a, long long* out){
    if (a.d != 1) return -1;
    if (a.n > 9223372036854775807LL || a.n < -9223372036854775807LL - 1) return -2;
    *out = (long long)a.n;
    return 0;
}
/* integer floor sqrt for __int128 (values here are small) */
static int isqrt128(__int128 x, __int128* out){
    if (x < 0) return -1;
    __int128 r = 0;
    __int128 bit = (__int128)1 << 62;
    while (bit > x) bit >>= 2;
    while (bit) {
        if (x >= r + bit) { x -= r + bit; r = (r >> 1) + bit; }
        else r >>= 1;
        bit >>= 2;
    }
    *out = r;
    return 0;
}

/* ---------------- algorithms ----------------
 * Slot layouts (params[] indices) per algorithm:
 *  arithmetic:        a b           (c derived)
 *  arithmetic_series: a d n
 *  binomial_expand:   a b n
 *  chain_rule:        a n b
 *  definite_integral: a n lo hi
 *  difference_of_squares: a b
 *  dot_product_3d:    a1 a2 a3 b1 b2 b3
 *  euclid_gcd:        x y
 *  gauss_2x2:         a b c d e f   (x1 x2 unused by steps)
 *  geometric_series:  a r n
 *  linear_solve:      a b c x
 *  matrix_det_2x2:    a b c d
 *  mod_pow_fast:      base exp mod
 *  perfect_square_trinomial: a b
 *  power_rule:        a n
 *  product_rule:      a m b n
 *  quadratic_formula: a b c
 *  quotient_rule:     a b c d
 *  slope_from_points: x1 y1 x2 y2
 *  substitution_system: S D
 *  sum_of_cubes:      a b
 */
enum {
    A_ARITHMETIC=0, A_ARITH_SERIES, A_BINOMIAL, A_CHAIN, A_DEFINT,
    A_DIFFSQ, A_DOT, A_GCD, A_GAUSS, A_GEOM, A_LINEAR, A_DET2,
    A_MODPOW, A_PST, A_POWER, A_PRODUCT, A_QUAD, A_QUOTIENT,
    A_SLOPE, A_SUBS, A_CUBES, A_POLYVEC, A_POLYCREATE, A_COUNT
};
static const char* ALGO_NAMES[A_COUNT] = {
    "arithmetic","arithmetic_series","binomial_expand","chain_rule",
    "definite_integral","difference_of_squares","dot_product_3d",
    "euclid_gcd","gauss_2x2","geometric_series","linear_solve",
    "matrix_det_2x2","mod_pow_fast","perfect_square_trinomial",
    "power_rule","product_rule","quadratic_formula","quotient_rule",
    "slope_from_points","substitution_system","sum_of_cubes","poly_vector_zero","poly_vector_create"
};
/* I7 family id per algorithm (algebra0 calculus1 linear2 number3 prob4 comb5 geom6 logic7) */
static const int ALGO_FAM[A_COUNT] = {
    0,0,0,1,1,0,2,3,2,0,0,2,3,0,1,1,0,1,0,0,0,0,0
};
/* numeric-final (acceptable) step index sets are handled per-algo in
 * acceptable computation below; A_COUNT entries, -1 = unverifiable */

#define MAX_STEPS_C 128

static int algo_steps(int algo, const rat* P, rat* S, int* nsteps){
    int n = 0;
    rat t, u, v, w;
    switch (algo) {
    case A_ARITHMETIC:
        if (rat_add(&S[n++], P[0], P[1]) != 0) return 1;
        break;
    case A_ARITH_SERIES: {
        long long nn; if (rat_is_int(P[2], &nn) != 0 || nn < 0) return 1;
        if (nn > 100000) return -2;
        S[n++] = P[0]; S[n++] = P[1];
        if (rat_mul(&t, rat_int(nn - 1), P[1]) != 0 || rat_add(&S[n++], P[0], t) != 0) return 1;
        S[n++] = rat_int(nn);
        rat tot = rat_int(0);
        for (long long k = 0; k < nn; k++) {
            if (rat_mul(&t, rat_int(k), P[1]) != 0 || rat_add(&t, P[0], t) != 0 ||
                rat_add(&tot, tot, t) != 0) return 1;
        }
        S[n++] = tot;
        break; }
    case A_BINOMIAL: {
        long long nn; if (rat_is_int(P[2], &nn) != 0 || nn < 0 || nn > 60) return -2;
        for (long long k = nn; k >= 0; k--) {
            /* C(nn,k) via multiplicative formula */
            long long kk = k < nn - k ? k : nn - k;
            __int128 comb = 1;
            for (long long i = 1; i <= kk; i++) { comb = comb * (nn - kk + i) / i; }
            rat coeff; coeff.n = comb; coeff.d = 1;
            if (rat_pow(&t, P[0], nn - k) != 0) return 1;
            if (rat_mul(&coeff, coeff, t) != 0) return 1;
            if (rat_pow(&t, P[1], k) != 0) return 1;
            if (rat_mul(&coeff, coeff, t) != 0) return 1;
            S[n++] = coeff;
            if (n >= MAX_STEPS_C) return -2;
        }
        break; }
    case A_CHAIN:
        if (rat_mul(&S[n++], P[0], P[1]) != 0) return 1;
        if (rat_sub(&S[n++], P[1], rat_int(1)) != 0) return 1;
        if (rat_mul(&S[n++], P[0], P[1]) != 0) return 1;
        break;
    case A_DEFINT: {
        long long nn; if (rat_is_int(P[1], &nn) != 0) return 1;
        if (nn > 1000 || nn < -1000) return -2;
        rat np1 = rat_int(nn + 1);
        if (rat_div(&t, P[0], np1) != 0) return 1; /* k */
        S[n++] = t;
        S[n++] = np1;
        if (rat_pow(&u, P[3], nn + 1) != 0) return 1;
        S[n++] = u;
        if (rat_pow(&v, P[2], nn + 1) != 0) return 1;
        S[n++] = v;
        if (rat_sub(&w, u, v) != 0 || rat_mul(&S[n++], t, w) != 0) return 1;
        break; }
    case A_DIFFSQ:
        if (rat_sub(&S[n++], P[0], P[1]) != 0) return 1;
        if (rat_add(&S[n++], P[0], P[1]) != 0) return 1;
        if (rat_mul(&t, P[0], P[0]) != 0 || rat_mul(&u, P[1], P[1]) != 0 ||
            rat_sub(&S[n++], t, u) != 0) return 1;
        break;
    case A_DOT: {
        rat tot = rat_int(0);
        for (int i = 0; i < 3; i++) {
            if (rat_mul(&t, P[i], P[3+i]) != 0) return 1;
            S[n++] = t;
            if (rat_add(&tot, tot, t) != 0) return 1;
        }
        S[n++] = tot;
        break; }
    case A_GCD: {
        long long a, b;
        if (rat_is_int(P[0], &a) != 0 || rat_is_int(P[1], &b) != 0) return -2;
        int steps = 0;
        while (b != 0 && steps < 10) {
            long long q = a / b;
            long long r = a - q * b;
            if (r != 0 && ((r < 0) != (b < 0))) r += b; /* floored mod */
            S[n++] = rat_int(r);
            a = b; b = r; steps++;
            if (n >= MAX_STEPS_C) return -2;
        }
        S[n++] = rat_int(a);
        break; }
    case A_GAUSS: {
        rat det, n1, n2;
        if (rat_mul(&t, P[0], P[3]) != 0 || rat_mul(&u, P[1], P[2]) != 0 ||
            rat_sub(&det, t, u) != 0) return 1;
        if (det.n == 0) return 1;
        S[n++] = det;
        if (rat_mul(&t, P[3], P[4]) != 0 || rat_mul(&u, P[1], P[5]) != 0 ||
            rat_sub(&n1, t, u) != 0) return 1;
        S[n++] = n1;
        if (rat_mul(&t, P[0], P[5]) != 0 || rat_mul(&u, P[2], P[4]) != 0 ||
            rat_sub(&n2, t, u) != 0) return 1;
        S[n++] = n2;
        if (rat_div(&S[n++], n1, det) != 0 || rat_div(&S[n++], n2, det) != 0) return 1;
        break; }
    case A_GEOM: {
        long long nn; if (rat_is_int(P[2], &nn) != 0 || nn < 0) return 1;
        if (nn > 1000) return -2;
        S[n++] = P[0]; S[n++] = P[1]; S[n++] = rat_int(nn);
        if (rat_pow(&t, P[1], nn - 1) != 0) return 1;
        S[n++] = t;
        rat tot = rat_int(0);
        for (long long k = 0; k < nn; k++) {
            if (rat_pow(&u, P[1], k) != 0 || rat_mul(&u, P[0], u) != 0 ||
                rat_add(&tot, tot, u) != 0) return 1;
        }
        S[n++] = tot;
        break; }
    case A_LINEAR: {
        if (rat_sub(&t, P[2], P[1]) != 0) return 1;
        S[n++] = t;
        if (rat_div(&u, t, P[0]) != 0) return 1;
        S[n++] = u;
        S[n++] = P[3];
        break; }
    case A_DET2:
        if (rat_mul(&S[n++], P[0], P[3]) != 0) return 1;
        if (rat_mul(&S[n++], P[1], P[2]) != 0) return 1;
        if (rat_sub(&S[n++], S[n-2], S[n-1]) != 0) return 1;
        break;
    case A_MODPOW: {
        long long b, e, m;
        if (rat_is_int(P[0], &b) != 0 || rat_is_int(P[1], &e) != 0 ||
            rat_is_int(P[2], &m) != 0) return 1;
        if (m == 0 || e < 0) return 1;
        long long result = 1; /* Python parity: accumulator starts at 1 unmodded */
        long long base = ((b % m) + m) % m;
        long long ee = e;
        int i = 0;
        while (ee > 0) {
            if (ee & 1LL) {
                S[n++] = rat_int(result * base % m);
                result = result * base % m;
            }
            ee >>= 1;
            if (ee > 0) {
                base = base * base % m;
                S[n++] = rat_int(base);
            }
            i++;
            if (n >= MAX_STEPS_C) return -2;
        }
        (void)i;
        S[n++] = rat_int(result);
        break; }
    case A_PST:
        if (rat_add(&t, P[0], P[1]) != 0) return 1;
        S[n++] = t;
        if (rat_mul(&u, P[0], P[1]) != 0) return 1;
        u.n *= 2; rat_norm_(&u);
        S[n++] = u;
        if (rat_mul(&S[n++], t, t) != 0) return 1;
        break;
    case A_POWER:
        if (rat_mul(&S[n++], P[0], P[1]) != 0) return 1;
        if (rat_sub(&S[n++], P[1], rat_int(1)) != 0) return 1;
        if (rat_mul(&S[n++], P[0], P[1]) != 0) return 1;
        break;
    case A_PRODUCT: {
        rat t1, t2;
        if (rat_mul(&t1, P[0], P[1]) != 0 || rat_mul(&t2, P[2], P[3]) != 0) return 1;
        S[n++] = t1; S[n++] = t2;
        rat term1, term2;
        if (rat_mul(&term1, t1, P[2]) != 0 || rat_mul(&term1, term1, P[3]) != 0) return 1;
        /* Python: term1 = t1*(b*n) where t2=b*n -- recompute directly */
        if (rat_mul(&term2, P[0], P[1]) != 0 || rat_mul(&term2, term2, t2) != 0) return 1;
        S[n++] = term1; S[n++] = term2;
        if (rat_add(&S[n++], term1, term2) != 0) return 1;
        break; }
    case A_QUAD: {
        if (P[0].n == 0) return 1;
        rat disc, sqnum, sqden;
        if (rat_mul(&t, P[1], P[1]) != 0) return 1;
        if (rat_mul(&u, P[0], P[2]) != 0) return 1;
        u.n *= 4; rat_norm_(&u);
        if (rat_sub(&disc, t, u) != 0) return 1;
        S[n++] = disc;
        /* sqrtq: num and den (reduced) must both be perfect squares */
        __int128 rn, rd;
        if (isqrt128(disc.n, &rn) != 0 || rn*rn != disc.n) return 1;
        if (isqrt128(disc.d, &rd) != 0 || rd*rd != disc.d) return 1;
        sqnum.n = rn; sqnum.d = rd; rat_norm_(&sqnum);
        S[n++] = sqnum;
        rat twoa, negb;
        twoa = P[0]; twoa.n *= 2; rat_norm_(&twoa);
        negb = P[1]; negb.n = -negb.n;
        if (rat_add(&t, negb, sqnum) != 0 || rat_div(&S[n++], t, twoa) != 0) return 1;
        if (rat_sub(&t, negb, sqnum) != 0 || rat_div(&S[n++], t, twoa) != 0) return 1;
        (void)sqden;
        break; }
    case A_QUOTIENT: {
        /* x=1: u=a+b, v=c+d, du=2a, dv=c */
        rat u_, v_, numv, denv;
        if (rat_add(&u_, P[0], P[1]) != 0 || rat_add(&v_, P[2], P[3]) != 0) return 1;
        rat dux = P[0]; dux.n *= 2; rat_norm_(&dux);
        S[n++] = dux;
        S[n++] = P[2];
        if (rat_mul(&t, dux, v_) != 0 || rat_mul(&u, u_, P[2]) != 0 ||
            rat_sub(&numv, t, u) != 0) return 1;
        if (rat_mul(&denv, v_, v_) != 0) return 1;
        S[n++] = numv; S[n++] = denv;
        if (rat_div(&S[n++], numv, denv) != 0) return 1;
        break; }
    case A_SLOPE: {
        rat dx, dy, m, b;
        if (rat_sub(&dx, P[2], P[0]) != 0 || rat_sub(&dy, P[3], P[1]) != 0) return 1;
        if (dx.n == 0) return 1;
        S[n++] = dx; S[n++] = dy;
        if (rat_div(&m, dy, dx) != 0) return 1;
        S[n++] = m;
        if (rat_mul(&t, m, P[0]) != 0 || rat_sub(&b, P[1], t) != 0) return 1;
        S[n++] = b;
        break; }
    case A_SUBS:
        if (rat_add(&S[n++], P[0], P[1]) != 0) return 1;
        if (rat_div(&S[n++], S[n-1], rat_int(2)) != 0) return 1;
        if (rat_sub(&S[n++], P[0], P[1]) != 0) return 1;
        if (rat_div(&S[n++], S[n-1], rat_int(2)) != 0) return 1;
        break;
    case A_CUBES: {
        if (rat_add(&S[n++], P[0], P[1]) != 0) return 1;
        rat a2, ab, b2;
        if (rat_mul(&a2, P[0], P[0]) != 0 || rat_mul(&ab, P[0], P[1]) != 0 ||
            rat_mul(&b2, P[1], P[1]) != 0) return 1;
        if (rat_sub(&t, a2, ab) != 0 || rat_add(&S[n++], t, b2) != 0) return 1;
        if (rat_pow(&t, P[0], 3) != 0 || rat_pow(&u, P[1], 3) != 0 ||
            rat_add(&S[n++], t, u) != 0) return 1;
        break; }
    case A_POLYVEC: {
        /* Per component: disc, root_plus, root_minus (mirror _steps_polyvec). */
        for (int ci = 0; ci < 2; ci++) {
            const rat *a = &P[3*ci], *b = &P[3*ci+1], *c = &P[3*ci+2];
            if (a->n == 0 && b->n == 0) return 1;
            rat disc, sqnum;
            if (rat_mul(&t, *b, *b) != 0) return 1;
            if (rat_mul(&u, *a, *c) != 0) return 1;
            u.n *= 4; rat_norm_(&u);
            if (rat_sub(&disc, t, u) != 0) return 1;
            S[n++] = disc;
            __int128 rn, rd;
            if (isqrt128(disc.n, &rn) != 0 || rn*rn != disc.n) return 1;
            if (isqrt128(disc.d, &rd) != 0 || rd*rd != disc.d) return 1;
            sqnum.n = rn; sqnum.d = rd; rat_norm_(&sqnum);
            rat negb = *b; negb.n = -negb.n;
            if (a->n == 0) {
                rat r;
                if (rat_div(&r, *c, *b) != 0) return 1;
                r.n = -r.n; rat_norm_(&r);
                S[n++] = r; S[n++] = r;
            } else {
                rat twoa = *a; twoa.n *= 2; rat_norm_(&twoa);
                if (rat_add(&t, negb, sqnum) != 0 || rat_div(&S[n++], t, twoa) != 0) return 1;
                if (rat_sub(&t, negb, sqnum) != 0 || rat_div(&S[n++], t, twoa) != 0) return 1;
            }
        }
        break; }
    case A_POLYCREATE: {
        /* P[0]=t0 (unused here), P[1]=distinct flag. Steps are the
         * expected contract slots (all zero): eval0, eval1, nonzero0,
         * nonzero1, and distinct (not scalar multiples) when required. */
        S[n++] = rat_int(0); S[n++] = rat_int(0);
        S[n++] = rat_int(0); S[n++] = rat_int(0);
        if (P[1].n != 0) S[n++] = rat_int(0);
        break; }
    default:
        return -2;
    }
    *nsteps = n;
    return 0;
}

/* acceptable final values: writes into acc[], returns count or -1 (unverifiable) */
static int acceptable_values(int algo, const rat* S, int nsteps,
                             const char* problem_lower, rat* acc){
    switch (algo) {
    case A_ARITHMETIC: case A_ARITH_SERIES: case A_DEFINT: case A_DOT:
    case A_GCD: case A_GEOM: case A_LINEAR: case A_DET2: case A_MODPOW:
        if (nsteps < 1) return -1;
        acc[0] = S[nsteps-1];
        return 1;
    case A_QUAD:
        if (nsteps < 4) return -1;
        acc[0] = S[nsteps-2]; acc[1] = S[nsteps-1];
        return 2;
    case A_SLOPE:
        if (nsteps < 4) return -1;
        if (problem_lower && strstr(problem_lower, "intercept")) { acc[0] = S[nsteps-1]; }
        else { acc[0] = S[nsteps-2]; }
        return 1;
    case A_POLYVEC: {
        /* Acceptable = roots common to both components (steps layout
         * [c0_disc, c0_plus, c0_minus, c1_disc, c1_plus, c1_minus]).
         * Empty intersection returns 0; the caller maps that to the
         * Python "acceptable is None" missing row for this algo. */
        if (nsteps < 6) return -1;
        int cnt = 0;
        rat set0[2] = { S[1], S[2] }, set1[2] = { S[4], S[5] };
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) {
                if (rat_eq(set0[i], set1[j])) {
                    int dup = 0;
                    for (int k = 0; k < cnt; k++) if (rat_eq(acc[k], set0[i])) dup = 1;
                    if (!dup && cnt < 2) acc[cnt++] = set0[i];
                }
            }
        }
        return cnt;
    }
    default:
        return -1;
    }
}

/* ---------------- text helpers ---------------- */
static int ci_contains(const char* hay, const char* needle){
    size_t nl = strlen(needle);
    if (nl == 0) return 1;
    for (const char* p = hay; *p; p++) {
        size_t i = 0;
        while (i < nl && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nl) return 1;
    }
    return 0;
}
static const char* ci_find(const char* hay, const char* needle){
    size_t nl = strlen(needle);
    if (nl == 0) return hay;
    for (const char* p = hay; *p; p++) {
        size_t i = 0;
        while (i < nl && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nl) return p;
    }
    return NULL;
}
/* parse optional '-' + digits at *pp (already sign-included by caller for
 * signed parses); here: parse unsigned digits, return count consumed. */
static int parse_u64(const char** pp, long long* out){
    const char* p = *pp;
    if (!isdigit((unsigned char)*p)) return -1;
    long long v = 0;
    while (isdigit((unsigned char)*p)) {
        if (v > 900000000000000000LL) return -2;
        v = v * 10 + (*p - '0');
        p++;
    }
    *out = v; *pp = p;
    return 0;
}
static void skip_ws(const char** pp){ while (**pp==' '||**pp=='\t') (*pp)++; }
/* parse a rational token: [-]digits[/digits] */
static int parse_rat_token(const char** pp, rat* out){
    const char* p = *pp;
    skip_ws(&p);
    int neg = 0;
    if (*p == '-' || *p == '+') { neg = (*p == '-'); p++; skip_ws(&p); }
    long long ip = 0, fv = 0, scale = 1;
    int idig = 0, fdig = 0;
    while (isdigit((unsigned char)*p)) {
        if (ip > (9223372036854775807LL - 9) / 10) return -1;
        ip = ip * 10 + (*p - '0'); p++; idig++;
    }
    if (*p == '.') {
        const char* fd = p + 1;
        while (isdigit((unsigned char)*fd)) {
            if (scale > 922337203685477580LL) return -1;
            fv = fv * 10 + (*fd - '0'); scale *= 10; fd++; fdig++;
        }
        if (fdig > 0) p = fd;
    }
    if (idig == 0 && fdig == 0) return -1;
    __int128 num = (__int128)ip * scale + fv;
    long long den = scale;
    /* allow whitespace around a slash, mirroring Python _frac's
     * whitespace stripping ("5 / 2" == "5/2") */
    if (fdig > 0) {
        const char* sp = p; skip_ws(&sp);
        if (*sp == '/') return -1; /* Python int("2.5") fails */
    } else {
        const char* sp = p; skip_ws(&sp);
        if (*sp == '/') {
            p = sp + 1; skip_ws(&p);
            long long den2;
            if (parse_u64(&p, &den2) != 0 || den2 == 0) return -1;
            den = den2;
            const char* sp2 = p; skip_ws(&sp2);
            p = sp2;
        }
    }
    rat r;
    r.n = neg ? -num : num;
    r.d = den;
    if (rat_norm_(&r) != 0) return -1;
    *out = r;
    *pp = p;
    return 0;
}
/* find next rational token at/after p (skipping other chars); returns
 * position after token or NULL */
static const char* find_rat_after(const char* p, rat* out){
    while (*p) {
        const char* q = p;
        if (parse_rat_token(&q, out) == 0) return q;
        p++;
    }
    return NULL;
}

/* claimed final number: last valid number token in the final-answer
 * segment (mirrors Python claimed_final_number semantics). */
static int claimed_final(const char* text, rat* out){
    static char buf[8192];
    size_t tl = strlen(text);
    if (tl >= sizeof(buf)) return -2;
    /* segment: mirror Python re.search(r"final\s+answer\s*:\s*") exactly.
     * The colon must follow "answer" (modulo whitespace): prose like
     * "the final answer to the equation ... is:" is NOT a marker, and
     * Python falls back to the whole text.  The "confidence:" cut and
     * the first-line cut apply only inside the marker branch. */
    const char* seg = text;
    int marker = 0;
    {
        const char* scan = text;
        const char* fa;
        while ((fa = ci_find(scan, "final")) != NULL) {
            const char* q = fa + 5;
            const char* ws0 = q;
            while (*q==' '||*q=='\t'||*q=='\n'||*q=='\r'||*q=='\f'||*q=='\v') q++;
            if (q == ws0) { scan = fa + 5; continue; }
            if (ci_find(q, "answer") != q) { scan = fa + 5; continue; }
            q += 6;
            while (*q==' '||*q=='\t'||*q=='\n'||*q=='\r'||*q=='\f'||*q=='\v') q++;
            if (*q == ':') { seg = q + 1; marker = 1; break; }
            scan = fa + 5;
        }
    }
    size_t seglen = strlen(seg);
    if (marker) {
        /* cut at "confidence" (Python: confidence\s*:) */
        const char* conf = ci_find(seg, "confidence");
        if (conf) {
            const char* q = conf + 10;
            while (*q==' '||*q=='\t') q++;
            if (*q == ':') seglen = (size_t)(conf - seg);
        }
        /* first line only */
        const char* nl = strchr(seg, '\n');
        if (nl && (size_t)(nl - seg) < seglen) seglen = (size_t)(nl - seg);
    }
    if (seglen >= sizeof(buf)) seglen = sizeof(buf) - 1;
    memcpy(buf, seg, seglen);
    buf[seglen] = '\0';
    /* Grammar-first claimed parse (mirror of _grammar_claimed):
     * optionally labelled lone number consuming the whole segment.
     * On any mismatch, fall through to the last-number scan below. */
    {
        const char* gp = buf;
        const char* gend = buf + seglen;
        while (gp < gend && (*gp==' '||*gp=='\t'||*gp=='\n'||*gp=='\r')) gp++;
        while (gend > gp && (gend[-1]==' '||gend[-1]=='\t'||gend[-1]=='\n'||gend[-1]=='\r')) gend--;
        if (gend > gp && gend[-1] == '.') {
            gend--;
            while (gend > gp && (gend[-1]==' '||gend[-1]=='\t'||gend[-1]=='\n'||gend[-1]=='\r')) gend--;
        }
        const char* q = gp;
        int nlet = 0;
        while (q < gend && isalpha((unsigned char)*q) && nlet <= 12) { q++; nlet++; }
        if (nlet >= 1 && nlet <= 12) {
            const char* r = q;
            while (r < gend && (*r==' '||*r=='\t'||*r=='\n'||*r=='\r')) r++;
            if (r < gend && *r == '=') {
                gp = r + 1;
                while (gp < gend && (*gp==' '||*gp=='\t'||*gp=='\n'||*gp=='\r')) gp++;
            }
        }
        int gneg = 0;
        if (gp < gend && (*gp == '+' || *gp == '-')) { gneg = (*gp == '-'); gp++; }
        __int128 gnum = 0;
        int intd = 0;
        while (gp < gend && isdigit((unsigned char)*gp)) { gnum = gnum * 10 + (*gp - '0'); gp++; intd++; }
        __int128 gden = 1;
        int fracd = 0;
        if (gp < gend && *gp == '.') {
            gp++;
            __int128 frac = 0;
            while (gp < gend && isdigit((unsigned char)*gp)) { frac = frac * 10 + (*gp - '0'); gp++; fracd++; }
            if (intd == 0 && fracd == 0) gp = gend + 1; /* fail marker via bounds */
            else {
                __int128 scale = 1;
                for (int i = 0; i < fracd; i++) scale *= 10;
                gnum = gnum * scale + frac;
                gden = scale;
            }
        }
        if (gp <= gend && intd + fracd > 0 && intd + fracd <= 30) {
            int gfail = 0;
            if (gp < gend && *gp == '/') {
                gp++;
                long long dv = 0; int dd = 0;
                while (gp < gend && isdigit((unsigned char)*gp)) { dv = dv * 10 + (*gp - '0'); gp++; dd++; }
                if (dd == 0 || dv == 0) gfail = 1;
                else gden *= dv;
            }
            int gpercent = 0;
            while (gp < gend && (*gp==' '||*gp=='\t')) gp++;
            if (!gfail && gp < gend && *gp == '%') { gpercent = 1; gp++; }
            else if (!gfail) {
                int ul = 0;
                while (gp < gend && isalpha((unsigned char)*gp)) { gp++; ul++; }
                if (ul > 6) gfail = 1;
                else if (ul > 0 && gp < gend && *gp == '.') gp++;
            }
            while (gp < gend && (*gp==' '||*gp=='\t'||*gp=='\n'||*gp=='\r')) gp++;
            if (!gfail && gp == gend) {
                rat gr;
                gr.n = gneg ? -gnum : gnum;
                gr.d = gpercent ? gden * 100 : gden;
                if (rat_norm_(&gr) == 0) { *out = gr; return 0; }
            }
        }
    }
    /* scan number tokens: [-+]?digits[.digits][/digits] */
    int found = 0;
    rat last = rat_int(0);
    const char* p = buf;
    while (*p) {
        const char* q = p;
        int neg = 0;
        if (*q == '-' || *q == '+') { neg = (*q == '-'); q++; }
        if (!isdigit((unsigned char)*q)) { p++; continue; }
        long long ip;
        const char* r = q;
        if (parse_u64(&r, &ip) != 0) { p++; continue; }
        int has_dot = 0, has_slash = 0;
        long long fracpart = 0; int fracdigits = 0;
        long long den2 = 1;
        const char* s = r;
        if (*s == '.') {
            const char* t = s + 1;
            long long fv;
            if (isdigit((unsigned char)*t) && parse_u64(&t, &fv) == 0) {
                has_dot = 1; fracpart = fv; fracdigits = (int)(t - (s + 1)); s = t;
            }
        }
        if (*s == '/') {
            const char* t = s + 1;
            long long dv;
            if (isdigit((unsigned char)*t) && parse_u64(&t, &dv) == 0 && dv != 0) {
                has_slash = 1; den2 = dv; s = t;
            }
        }
        if (has_dot && has_slash) { p = s; continue; } /* Fraction() would reject; skip (Python parity) */
        __int128 num = ip;
        __int128 den = 1;
        if (has_dot) {
            __int128 scale = 1;
            for (int i = 0; i < fracdigits; i++) scale *= 10;
            num = num * scale + fracpart;
            den = scale;
        }
        if (has_slash) den = den2;
        if (neg) num = -num;
        rat rr; rr.n = num; rr.d = den;
        if (rat_norm_(&rr) == 0) { last = rr; found = 1; }
        p = s;
    }
    if (found) *out = last;
    return found ? 0 : 1;
}

/* ---------------- problem parsing ---------------- */
static int parse_int_after(const char* p, long long* out, const char** endp){
    skip_ws(&p);
    int neg = 0;
    if (*p == '-' || *p == '+') { neg = (*p == '-'); p++; }
    long long v;
    if (parse_u64(&p, &v) != 0) return -1;
    *out = neg ? -v : v;
    if (endp) *endp = p;
    return 0;
}

static int parse_params(int algo, const char* problem, const char* lower, rat* P){
    (void)problem;
    memset(P, 0, 8 * sizeof(rat));
    for (int i = 0; i < 8; i++) P[i] = rat_int(0);
    const char* p;
    switch (algo) {
    case A_GCD: {
        p = ci_find(lower, "gcd");
        const char* from = p ? p + 3 : NULL;
        if (!from) {
            p = ci_find(lower, "greatest common divisor");
            if (!p) return -1;
            from = p + strlen("greatest common divisor");
        }
        rat a, b;
        const char* e1 = find_rat_after(from, &a);
        if (!e1) return -1;
        /* require separator: skip ws then ',' '/' or "and" */
        const char* q = e1; skip_ws(&q);
        if (*q == ',' || *q == '/') q++;
        else if (!strncasecmp(q, "and", 3)) q += 3;
        else return -1;
        if (!find_rat_after(q, &b)) return -1;
        P[0] = a; P[1] = b;
        return 0; }
    case A_MODPOW: {
        const char* caret = strchr(lower, '^');
        const char* star = strstr(lower, "**");
        const char* op = NULL; size_t oplen = 0;
        if (caret && (!star || caret < star)) { op = caret; oplen = 1; }
        else if (star) { op = star; oplen = 2; }
        if (!op) return -1;
        /* base: last integer before op */
        long long base = 0, expv = 0, modv = 0;
        const char* s = op;
        while (s > lower && isdigit((unsigned char)s[-1])) s--;
        if (s == op) return -1;
        { const char* t = s; long long v; if (parse_u64(&t, &v) != 0) return -1; base = v; }
        if (parse_int_after(op + oplen, &expv, NULL) != 0) return -1;
        const char* mp = ci_find(op + oplen, "mod");
        if (!mp) {
            mp = strchr(op + oplen, '%');
            if (!mp) return -1;
            mp++;
        } else mp += 3;
        skip_ws(&mp);
        if (*mp == '(') mp++;
        if (parse_int_after(mp, &modv, NULL) != 0) return -1;
        P[0] = rat_int(base); P[1] = rat_int(expv); P[2] = rat_int(modv);
        return 0; }
    case A_DET2: {
        p = strstr(lower, "[[");
        if (!p) return -1;
        const char* q = p + 2;
        for (int i = 0; i < 4; i++) {
            while (*q==' '||*q=='\t'||*q=='['||*q==']'||*q==',') q++;
            if (parse_rat_token(&q, &P[i]) != 0) return -1;
        }
        return 0; }
    case A_LINEAR: {
        /* Mirror Python's re.search(r"(-?\d+)\s*x\s*([+-])\s*(-?\d+)\s*=\s*(-?[\d/]+)"):
         * scan every 'x'; the coefficient digits are REQUIRED (bare "x + .."
         * does not match in Python either), whitespace may intervene, and
         * the first full pattern match decides (a==0 there means no parse).
         * This matters for prefixed phrasings like "Solve for x: 4x - 7 = 13",
         * where the first 'x' belongs to the prefix. */
        const char* x = lower;
        while ((x = strchr(x, 'x')) != NULL) {
            const char* s = x;
            while (s > lower && (s[-1] == ' ' || s[-1] == '\t')) s--;
            const char* dstart = s;
            while (dstart > lower && isdigit((unsigned char)dstart[-1])) dstart--;
            if (dstart == s) { x++; continue; } /* no coefficient digits */
            long long av;
            { const char* t = dstart; if (parse_u64(&t, &av) != 0) { x++; continue; } }
            if (dstart > lower && dstart[-1] == '-') av = -av;
            const char* q = x + 1; skip_ws(&q);
            if (*q != '+' && *q != '-') { x++; continue; }
            int bneg = (*q == '-'); q++;
            long long bv;
            if (parse_int_after(q, &bv, &q) != 0) { x++; continue; }
            if (bneg) bv = -bv;
            skip_ws(&q);
            if (*q != '=') { x++; continue; }
            rat c;
            const char* cq = q + 1;
            if (parse_rat_token(&cq, &c) != 0) { x++; continue; }
            if (av == 0) return -1; /* first match decides, as in Python */
            rat a = rat_int(av), b = rat_int(bv), diff, xv;
            if (rat_sub(&diff, c, b) != 0 || rat_div(&xv, diff, a) != 0) return -1;
            P[0] = a; P[1] = b; P[2] = c; P[3] = xv;
            return 0;
        }
        return -1; }
    case A_QUAD: {
        const char* eq = strstr(lower, "= 0");
        if (!eq) eq = strstr(lower, "=0");
        const char* lhs_end = eq ? eq : lower + strlen(lower);
        const char* x2 = strstr(lower, "x^2");
        if (!x2) x2 = strstr(lower, "x**2");
        if (!x2 || x2 > lhs_end) return -1;
        long long acoef = 1;
        {
            const char* s = x2;
            while (s > lower && isdigit((unsigned char)s[-1])) s--;
            if (s < x2) { const char* t = s; long long v; if (parse_u64(&t, &v) != 0) return -1; acoef = v; }
            if (s > lower && s[-1] == '-') acoef = -acoef;
            else if (s == x2 && s > lower && s[-1] == '-') acoef = -1;
        }
        const char* rest = x2 + (strstr(x2, "x**2") == x2 ? 4 : 3);
        long long bcoef = 0;
        /* find 'x' not followed by ^ or * in rest */
        for (const char* q = rest; q < lhs_end; q++) {
            if (*q == 'x' && q[1] != '^' && q[1] != '*') {
                const char* s = q;
                while (s > rest && isdigit((unsigned char)s[-1])) s--;
                long long v = 1;
                if (s < q) { const char* t = s; if (parse_u64(&t, &v) != 0) return -1; }
                const char* pre = s;
                int neg = 0;
                /* sign: scan back over spaces from coeff start */
                const char* w = pre;
                while (w > rest && (w[-1] == ' ')) w--;
                if (w > rest && w[-1] == '-') neg = 1;
                /* also handle rest starting with sign */
                bcoef = neg ? -v : v;
                if (s == q) { /* bare x: coeff 1 with preceding sign */
                    const char* w2 = q;
                    while (w2 > rest && (w2[-1] == ' ')) w2--;
                    if (w2 > rest && w2[-1] == '-') bcoef = -1;
                    else if (v == 1 && s == q) bcoef = 1;
                }
                break;
            }
        }
        long long ccoef = 0;
        {
            const char* end = lhs_end;
            while (end > rest && isspace((unsigned char)end[-1])) end--;
            const char* s = end;
            while (s > rest && isdigit((unsigned char)s[-1])) s--;
            if (s < end) {
                const char* t = s; long long v;
                if (parse_u64(&t, &v) != 0) return -1;
                ccoef = v;
                const char* w = s;
                while (w > rest && w[-1] == ' ') w--;
                if (w > rest && w[-1] == '-') ccoef = -v;
                (void)t;
            }
        }
        if (acoef == 0) return -1;
        P[0] = rat_int(acoef); P[1] = rat_int(bcoef); P[2] = rat_int(ccoef);
        return 0; }
    case A_DEFINT: {
        p = ci_find(lower, "integral of");
        if (!p) return -1;
        p += strlen("integral of");
        skip_ws(&p);
        long long acoef = 1, npow = 1;
        /* optional coefficient digits */
        { const char* t = p; long long v; if (parse_u64(&t, &v) == 0) { acoef = v; p = t; } }
        skip_ws(&p);
        if (*p != 'x') return -1;
        p++;
        skip_ws(&p);
        if (p[0] == '^') { p++; skip_ws(&p); if (parse_int_after(p, &npow, &p) != 0) return -1; }
        else if (p[0] == '*' && p[1] == '*') { p += 2; skip_ws(&p); if (parse_int_after(p, &npow, &p) != 0) return -1; }
        p = ci_find(p, "from"); if (!p) return -1;
        p += 4;
        rat lo, hi;
        if (parse_rat_token(&p, &lo) != 0) return -1;
        p = ci_find(p, "to"); if (!p) return -1;
        p += 2;
        if (parse_rat_token(&p, &hi) != 0) return -1;
        P[0] = rat_int(acoef); P[1] = rat_int(npow); P[2] = lo; P[3] = hi;
        return 0; }
    case A_DOT: {
        p = ci_find(lower, "dot product of");
        if (!p) return -1;
        const char* q = strchr(p, '[');
        if (!q) return -1;
        q++;
        for (int i = 0; i < 3; i++) {
            if (parse_rat_token(&q, &P[i]) != 0) return -1;
            skip_ws(&q);
            if (*q == ',') q++;
        }
        skip_ws(&q);
        if (*q == ']') q++;
        /* expect "and" then second bracket */
        q = ci_find(q, "and");
        if (!q) return -1;
        q = strchr(q, '[');
        if (!q) return -1;
        q++;
        for (int i = 3; i < 6; i++) {
            if (parse_rat_token(&q, &P[i]) != 0) return -1;
            skip_ws(&q);
            if (*q == ',') q++;
        }
        return 0; }
    case A_SLOPE: {
        p = ci_find(lower, "slope from");
        if (!p) return -1;
        p = strchr(p, '('); if (!p) return -1;
        const char* q = p;
        rat v[4];
        for (int i = 0; i < 4; i++) {
            q = find_rat_after(q, &v[i]);
            if (!q) return -1;
        }
        if (rat_eq(v[0], v[2])) return -1;
        P[0]=v[0]; P[1]=v[1]; P[2]=v[2]; P[3]=v[3];
        return 0; }
    case A_POLYCREATE: {
        /* Prescribed root t0 (or x0/u0) + optional distinctness requirement.
         * Mirror of the Python parse_params branch. */
        int found = 0;
        for (int vi = 0; vi < 3 && !found; vi++) {
            char varc = vi == 0 ? 't' : (vi == 1 ? 'x' : 'u');
            const char* s2 = lower;
            while ((s2 = strchr(s2, varc)) != NULL) {
                /* require a word boundary before the variable so letters
                 * inside prose ("at", "construct") do not match */
                if (s2 > lower && (isalnum((unsigned char)s2[-1]) || s2[-1] == '_')) {
                    s2++;
                    continue;
                }
                const char* q = s2 + 1;
                if (isalnum((unsigned char)*q) || *q == '_') { s2++; continue; }
                while (*q==' '||*q=='\t'||*q=='\n'||*q=='\r') q++;
                if (*q == '=') {
                    q++;
                    while (*q==' '||*q=='\t'||*q=='\n'||*q=='\r') q++;
                    rat v; const char* qq = q;
                    if (parse_rat_token(&qq, &v) == 0) { P[0] = v; found = 1; break; }
                }
                s2++;
            }
        }
        if (!found) return -1;
        P[1] = rat_int(0);
        if (ci_contains(lower, "not the same") || ci_contains(lower, "different") ||
            ci_contains(lower, "distinct") || ci_contains(lower, "not identical") ||
            ci_contains(lower, "not be identical") || ci_contains(lower, "not be the same") ||
            ci_contains(lower, "unequal") || ci_contains(lower, "separate") ||
            ci_contains(lower, "not equal") || ci_contains(lower, "non-identical") ||
            ci_contains(lower, "differ") || ci_contains(lower, "scalar multiple") ||
            ci_contains(lower, "proportional"))
            P[1] = rat_int(1);
        return 0; }
    case A_POLYVEC: {
        /* '<p(t), q(t)>' exactly two expanded components, degree <= 2,
         * coeffs [+-]?digits[/digits], variable t or x (mirror
         * _parse_poly_vector). Whitespace is insignificant. */
        const char* lt = strchr(lower, '<');
        if (!lt) return -1;
        const char* gt = strchr(lt + 1, '>');
        if (!gt) return -1;
        const char* comma = NULL;
        for (const char* s = lt + 1; s < gt; s++) {
            if (*s == '<') return -1;
            if (*s == ',') { if (comma) return -1; comma = s; }
        }
        if (!comma) return -1;
        const char* bounds[2][2] = { {lt + 1, comma}, {comma + 1, gt} };
        for (int ci = 0; ci < 2; ci++) {
            const char* q = bounds[ci][0];
            const char* end = bounds[ci][1];
            rat aa = rat_int(0), bb = rat_int(0), cc = rat_int(0);
            int terms = 0;
            while (1) {
                while (q < end && (*q==' '||*q=='\t')) q++;
                if (q >= end) break;
                int neg = 0;
                if (*q == '+' || *q == '-') { neg = (*q == '-'); q++; }
                while (q < end && (*q==' '||*q=='\t')) q++;
                rat coef; int have_coef = 0;
                if (q < end && isdigit((unsigned char)*q)) {
                    long long num;
                    if (parse_u64(&q, &num) != 0) return -1;
                    long long den = 1;
                    if (q < end && *q == '/') {
                        const char* s2 = q + 1;
                        if (parse_u64(&s2, &den) != 0 || den == 0) return -1;
                        q = s2;
                    }
                    coef = rat_make(num, den); have_coef = 1;
                    while (q < end && (*q==' '||*q=='\t')) q++;
                }
                int power = 0;
                if (q < end && (*q == 't' || *q == 'x')) {
                    q++;
                    power = 1;
                    while (q < end && (*q==' '||*q=='\t')) q++;
                    if (q < end && *q == '^') {
                        q++;
                        while (q < end && (*q==' '||*q=='\t')) q++;
                        if (q >= end || *q != '2') return -1;
                        q++; power = 2;
                    }
                }
                if (!have_coef) {
                    if (power == 0) return -1;
                    coef = rat_int(1);
                }
                if (neg) coef.n = -coef.n;
                rat_norm_(&coef);
                if (power == 2) { if (rat_add(&aa, aa, coef) != 0) return -1; }
                else if (power == 1) { if (rat_add(&bb, bb, coef) != 0) return -1; }
                else { if (rat_add(&cc, cc, coef) != 0) return -1; }
                terms++;
                while (q < end && (*q==' '||*q=='\t')) q++;
                if (q >= end) break;
                if (*q != '+' && *q != '-') return -1;
                /* sign consumed at loop top */
            }
            if (terms == 0) return -1;
            P[3*ci] = aa; P[3*ci+1] = bb; P[3*ci+2] = cc;
        }
        return 0; }
    case A_ARITHMETIC: {
        const char* s = lower;
        while (*s) {
            const char* q = s;
            rat a, b;
            int neg = 0;
            if (isdigit((unsigned char)*q) || (*q=='-' && isdigit((unsigned char)q[1]))) {
                const char* save = s;
                if (parse_rat_token(&q, &a) == 0) {
                    const char* w = q; skip_ws(&w);
                    if (*w == '+' || *w == '-') {
                        neg = (*w == '-'); w++;
                        const char* w2 = w;
                        if (parse_rat_token(&w2, &b) == 0) {
                            if (neg) { b.n = -b.n; }
                            P[0] = a; P[1] = b; P[2] = rat_int(0);
                            if (rat_add(&P[2], a, b) != 0) return -1;
                            (void)save;
                            return 0;
                        }
                    }
                }
            }
            s++;
        }
        return -1; }
    default:
        return -1;
    }
}

/* ---------------- KNOWN_PROBLEMS (mirror of feature_extractor.py) -------- */
typedef struct { const char* problem; int algo; long long v[16]; int nv; } known_t;
/* params encoded as integer rationals (num,1) or (num,den) pairs in v[]:
 * layout per entry: for each param slot: num,den.  Slots follow the
 * per-algo layouts in algo_steps(). */
static const known_t KNOWN[] = {
    /* linear_solve: a b x c -> slots a b c x */
    {"2x + 3 = 7", A_LINEAR, {2,1, 3,1, 7,1, 2,1}, 8},
    {"3x - 5 = 10", A_LINEAR, {3,1, -5,1, 10,1, 5,1}, 8},
    {"5x - 2 = 13", A_LINEAR, {5,1, -2,1, 13,1, 3,1}, 8},
    {"4x + 7 = 15", A_LINEAR, {4,1, 7,1, 15,1, 2,1}, 8},
    {"7x - 3 = 18", A_LINEAR, {7,1, -3,1, 18,1, 3,1}, 8},
    /* arithmetic: a b c -> slots a b */
    {"2 + 2", A_ARITHMETIC, {2,1, 2,1}, 4},
    {"15 - 7", A_ARITHMETIC, {15,1, -7,1}, 4},
    {"7 + 5", A_ARITHMETIC, {7,1, 5,1}, 4},
    /* quadratic: a b c */
    {"x^2 - 5x + 6 = 0", A_QUAD, {1,1, -5,1, 6,1}, 6},
    {"x^2 + 4x + 4 = 0", A_QUAD, {1,1, 4,1, 4,1}, 6},
    {"x^2 - 9 = 0", A_QUAD, {1,1, 0,1, -9,1}, 6},
    {"2x^2 - 8 = 0", A_QUAD, {2,1, 0,1, -8,1}, 6},
    {"x^2 + x - 6 = 0", A_QUAD, {1,1, 1,1, -6,1}, 6},
    /* power_rule: a n */
    {"derivative of x^3", A_POWER, {1,1, 3,1}, 4},
    {"derivative of x^5", A_POWER, {1,1, 5,1}, 4},
    {"derivative of x^2", A_POWER, {1,1, 2,1}, 4},
    /* definite_integral: a n lo hi */
    {"integral of x from 0 to 2", A_DEFINT, {1,1, 1,1, 0,1, 2,1}, 8},
    {"integral of 2x from 1 to 3", A_DEFINT, {2,1, 1,1, 1,1, 3,1}, 8},
    /* euclid_gcd: x y */
    {"gcd of 48 and 18", A_GCD, {48,1, 18,1}, 4},
    {"gcd of 339 and 69", A_GCD, {339,1, 69,1}, 4},
    {"gcd of 56 and 32", A_GCD, {56,1, 32,1}, 4},
    /* matrix_det_2x2: a b c d */
    {"determinant of [[1,2],[3,4]]", A_DET2, {1,1, 2,1, 3,1, 4,1}, 8},
    {"determinant of [[2,3],[5,7]]", A_DET2, {2,1, 3,1, 5,1, 7,1}, 8},
    /* mod_pow_fast: base exp mod */
    {"2^4 mod 7", A_MODPOW, {2,1, 4,1, 7,1}, 6},
    {"3^5 mod 11", A_MODPOW, {3,1, 5,1, 11,1}, 6},
    /* difference_of_squares: a b */
    {"x^2 - 25", A_DIFFSQ, {5,1, 1,1}, 4},
    {"a^2 - b^2", A_DIFFSQ, {5,1, 1,1}, 4},
    /* slope_from_points: x1 y1 x2 y2 */
    {"slope from (1,2) to (3,6)", A_SLOPE, {1,1, 2,1, 3,1, 6,1}, 8},
    {"slope from (0,0) to (4,8)", A_SLOPE, {0,1, 0,1, 4,1, 8,1}, 8},
    /* dot_product_3d: a1..a3 b1..b3 */
    {"dot product of [1,2,3] and [4,5,6]", A_DOT, {1,1,2,1,3,1,4,1,5,1,6,1}, 12},
    /* perfect_square_trinomial: a b */
    {"x^2 + 6x + 9", A_PST, {3,1, 1,1}, 4},
    /* sum_of_cubes: a b */
    {"a^3 + b^3 with a=2,b=3", A_CUBES, {2,1, 3,1}, 4},
    /* arithmetic_series: a d n */
    {"arithmetic series a=2,d=3,n=5", A_ARITH_SERIES, {2,1, 3,1, 5,1}, 6},
    /* geometric_series: a r n */
    {"geometric series a=1,r=2,n=4", A_GEOM, {1,1, 2,1, 4,1}, 6},
    /* binomial_expand: a b n */
    {"(x+y)^3", A_BINOMIAL, {1,1, 1,1, 3,1}, 6},
};
#define N_KNOWN (sizeof(KNOWN)/sizeof(KNOWN[0]))

/* PROBLEM_TO_ALGO keyword table (insertion order matters for ties,
 * mirrors feature_extractor.py). */
typedef struct { int algo; const char* kws[7]; } kw_t;
static const kw_t KW_TABLE[] = {
    {A_CHAIN, {"chain rule","composite function","f(g(x))",NULL}},
    {A_PRODUCT, {"product rule","product of two functions",NULL}},
    {A_QUOTIENT, {"quotient rule","quotient of two functions",NULL}},
    {A_DEFINT, {"definite integral","integral from","area under","integral of",NULL}},
    {A_POWER, {"power rule","derivative of x^","d/dx x^",NULL}},
    {A_GAUSS, {"gauss","2x2 system","linear system 2x2","solve system",NULL}},
    {A_DOT, {"dot product","3d dot","vector dot",NULL}},
    {A_DET2, {"determinant","det of","det of 2x2","matrix determinant",NULL}},
    {A_GCD, {"gcd","greatest common divisor","euclid",NULL}},
    {A_MODPOW, {"modular exponent","mod pow","power mod","mod",NULL}},
    {A_LINEAR, {"linear","solve for x","2x + 3","ax + b","3x - 5",NULL}},
    {A_QUAD, {"quadratic","x^2","x^2 - 5x + 6","x^2 + 4x + 4",NULL}},
    {A_ARITHMETIC, {"2 + 2","15 - 7","7 + 5","plus","add",NULL}},
    {A_DIFFSQ, {"difference of squares","a^2 - b^2",NULL}},
    {A_BINOMIAL, {"binomial","(x + y)","expand",NULL}},
    {A_SLOPE, {"slope","points",NULL}},
    {A_PST, {"perfect square","trinomial",NULL}},
    {A_CUBES, {"sum of cubes",NULL}},
    {A_GEOM, {"geometric series",NULL}},
    {A_ARITH_SERIES, {"arithmetic series",NULL}},
    {A_SUBS, {"substitution","system of equations",NULL}},
    {A_POLYCREATE, {"create a","create","construct","new vector","your own","make a vector",NULL}},
    {A_POLYVEC, {"vector <","vector<","entire vector","zero vector","zeroes at","zero at",NULL}},
};
#define N_KW (sizeof(KW_TABLE)/sizeof(KW_TABLE[0]))

static int match_algorithm(const char* lower){
    int best = -1, best_score = 0;
    for (size_t t = 0; t < N_KW; t++) {
        int score = 0;
        for (int i = 0; i < 7 && KW_TABLE[t].kws[i]; i++)
            if (ci_contains(lower, KW_TABLE[t].kws[i])) score++;
        if (score > best_score) { best_score = score; best = KW_TABLE[t].algo; }
    }
    return best;
}


/* ---- candidate polynomial-vector parser (poly_vector_create) ----
 * Recursive descent mirroring _parse_poly_expr in feature_extractor.py:
 * expr := term (('+'|'-') term)*; term := factor (factor)* with implicit
 * multiplication; factor := number | var[^exp] | '(' expr ')' [^exp].
 * Coefficients are (a,b,c) for t^2, t, 1; degree > 2 fails. */
typedef struct { const char* p; const char* end; } pcur_t;
static void pc_skip(pcur_t* c) {
    while (c->p < c->end && (*c->p==' '||*c->p=='\t'||*c->p=='\n'||*c->p=='\r')) c->p++;
}
static int pc_peek(pcur_t* c) {
    pc_skip(c);
    return c->p < c->end ? (unsigned char)*c->p : 0;
}
static int poly_mul3(const rat* p, const rat* q, rat* r) {
    rat pd[3] = {p[2], p[1], p[0]};
    rat qd[3] = {q[2], q[1], q[0]};
    rat acc[5];
    for (int i = 0; i < 5; i++) acc[i] = rat_int(0);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            rat t;
            if (rat_mul(&t, pd[i], qd[j]) != 0) return -1;
            if (rat_add(&acc[i+j], acc[i+j], t) != 0) return -1;
        }
    if (acc[3].n != 0 || acc[4].n != 0) return -1;
    r[0] = acc[2]; r[1] = acc[1]; r[2] = acc[0];
    return 0;
}
static int pc_expr(pcur_t* c, rat out[3]);
static int pc_power(pcur_t* c, rat base[3], rat out[3]) {
    pc_skip(c);
    if (c->p < c->end && *c->p == '^') {
        c->p++;
        pc_skip(c);
        if (c->p >= c->end || *c->p < '0' || *c->p > '2') return -1;
        int e = *c->p - '0'; c->p++;
        if (e == 0) { out[0]=rat_int(0); out[1]=rat_int(0); out[2]=rat_int(1); return 0; }
        if (e == 1) { out[0]=base[0]; out[1]=base[1]; out[2]=base[2]; return 0; }
        return poly_mul3(base, base, out);
    }
    out[0]=base[0]; out[1]=base[1]; out[2]=base[2];
    return 0;
}
static int pc_factor(pcur_t* c, rat out[3]) {
    int ch = pc_peek(c);
    if (ch == '(') {
        c->p++;
        rat inner[3];
        if (pc_expr(c, inner) != 0) return -1;
        pc_skip(c);
        if (c->p >= c->end || *c->p != ')') return -1;
        c->p++;
        return pc_power(c, inner, out);
    }
    int lc = tolower(ch);
    if (lc == 't' || lc == 'x') {
        c->p++;
        rat base[3] = {rat_int(0), rat_int(1), rat_int(0)};
        return pc_power(c, base, out);
    }
    if (isdigit(ch) || ch == '.') {
        __int128 num = 0;
        int intd = 0;
        while (c->p < c->end && isdigit((unsigned char)*c->p)) { num = num * 10 + (*c->p - '0'); c->p++; intd++; }
        __int128 den = 1;
        int fracd = 0;
        if (c->p < c->end && *c->p == '.') {
            c->p++;
            __int128 frac = 0;
            while (c->p < c->end && isdigit((unsigned char)*c->p)) { frac = frac * 10 + (*c->p - '0'); c->p++; fracd++; }
            if (intd == 0 && fracd == 0) return -1;
            __int128 scale = 1;
            for (int i = 0; i < fracd; i++) scale *= 10;
            num = num * scale + frac;
            den = scale;
        }
        if (intd == 0 && fracd == 0) return -1;
        if (c->p < c->end && *c->p == '/') {
            const char* save = c->p;
            c->p++;
            long long dv = 0; int dd = 0;
            while (c->p < c->end && isdigit((unsigned char)*c->p)) { dv = dv * 10 + (*c->p - '0'); c->p++; dd++; }
            if (dd == 0) c->p = save;
            else {
                if (dv == 0) return -1;
                den *= dv;
            }
        }
        rat v; v.n = num; v.d = den;
        if (rat_norm_(&v) != 0) return -1;
        out[0] = rat_int(0); out[1] = rat_int(0); out[2] = v;
        return 0;
    }
    return -1;
}
static int pc_term(pcur_t* c, rat out[3]) {
    rat acc[3];
    if (pc_factor(c, acc) != 0) return -1;
    for (;;) {
        int ch = pc_peek(c);
        if (ch == '*') {
            c->p++;
            rat f[3]; if (pc_factor(c, f) != 0) return -1;
            rat nxt[3]; if (poly_mul3(acc, f, nxt) != 0) return -1;
            acc[0]=nxt[0]; acc[1]=nxt[1]; acc[2]=nxt[2];
        } else if (ch == '(' || ch == 't' || ch == 'x' || ch == 'T' || ch == 'X' || isdigit(ch) || ch == '.') {
            rat f[3]; if (pc_factor(c, f) != 0) return -1;
            rat nxt[3]; if (poly_mul3(acc, f, nxt) != 0) return -1;
            acc[0]=nxt[0]; acc[1]=nxt[1]; acc[2]=nxt[2];
        } else break;
    }
    out[0]=acc[0]; out[1]=acc[1]; out[2]=acc[2];
    return 0;
}
static int pc_expr(pcur_t* c, rat out[3]) {
    /* optional leading sign applies via first term's factor sign handling:
     * grammar here mirrors Python where sign is part of expr loop; a
     * leading '-' negates the whole first term. */
    int neg = 0;
    pc_skip(c);
    if (c->p < c->end && (*c->p == '+' || *c->p == '-')) { neg = (*c->p == '-'); c->p++; }
    rat acc[3];
    if (pc_term(c, acc) != 0) return -1;
    if (neg) { acc[0].n = -acc[0].n; acc[1].n = -acc[1].n; acc[2].n = -acc[2].n; }
    for (;;) {
        int ch = pc_peek(c);
        if (ch != '+' && ch != '-') break;
        c->p++;
        rat term[3];
        if (pc_term(c, term) != 0) return -1;
        if (ch == '+') {
            for (int i = 0; i < 3; i++) if (rat_add(&acc[i], acc[i], term[i]) != 0) return -1;
        } else {
            for (int i = 0; i < 3; i++) { term[i].n = -term[i].n; if (rat_add(&acc[i], acc[i], term[i]) != 0) return -1; }
        }
    }
    out[0]=acc[0]; out[1]=acc[1]; out[2]=acc[2];
    return 0;
}
static int parse_vec_segment(const char* seg, const char* seg_end, rat comps[2][3]) {
    /* split top-level commas into exactly 2 parts, parse each fully */
    const char* comma = NULL;
    int depth = 0;
    for (const char* q = seg; q < seg_end; q++) {
        if (*q == '(') depth++;
        else if (*q == ')') { depth--; if (depth < 0) return -1; }
        else if (*q == ',' && depth == 0) { if (comma) return -1; comma = q; }
    }
    if (!comma || depth != 0) return -1;
    const char* bounds[2][2] = {{seg, comma}, {comma + 1, seg_end}};
    for (int i = 0; i < 2; i++) {
        pcur_t c; c.p = bounds[i][0]; c.end = bounds[i][1];
        if (pc_expr(&c, comps[i]) != 0) return -1;
        pc_skip(&c);
        if (c.p != c.end) return -1;
    }
    return 0;
}
static int parse_candidate_vector_c(const char* cand, rat comps[2][3]) {
    /* bracketed segments, last to first */
    const char* starts[16];
    int ns = 0;
    for (const char* q = cand; *q; q++) {
        if (*q == '<' && ns < 16) starts[ns++] = q;
    }
    for (int i = ns - 1; i >= 0; i--) {
        const char* gt = strchr(starts[i] + 1, '>');
        if (!gt) continue;
        int bad = 0;
        for (const char* q = starts[i] + 1; q < gt; q++) if (*q == '<') { bad = 1; break; }
        if (bad) continue;
        if (parse_vec_segment(starts[i] + 1, gt, comps) == 0) return 0;
    }
    /* unbracketed: segment after the last 'final answer:' marker */
    const char* last = NULL;
    const char* scan = cand;
    const char* fa;
    while ((fa = ci_find(scan, "final answer")) != NULL) {
        const char* q = fa + 12;
        while (*q==' '||*q=='\t') q++;
        if (*q == ':') last = q + 1;
        scan = fa + 12;
    }
    if (last) {
        if (parse_vec_segment(last, last + strlen(last), comps) == 0) return 0;
    }
    return -1;
}

/* ---------------- main entry ---------------- */
static void put_failclosed(double* out, int fam_id, const double* mu, const double* sd){
    double raw[65];
    for (int i = 0; i < 65; i++) raw[i] = 0.0;
    raw[59] = 1.0; raw[55] = 1.0; raw[61] = 1.0;
    raw[58] = (double)fam_id;
    for (int i = 0; i < 65; i++) {
        double v = (raw[i] - mu[i]) / sd[i];
        if (v > 8.0) v = 8.0;
        if (v < -8.0) v = -8.0;
        out[i] = v;
    }
}

int lancius_extract_features(const char* problem, const char* candidate,
                             int family_id,
                             const double* mu, const double* sd,
                             double* out65){
    if (!problem || !candidate || !mu || !sd || !out65) return -1;
    if (strlen(problem) > 8192 || strlen(candidate) > 8192) return -2;

    static char lower_buf[8192];
    size_t pl = strlen(problem);
    for (size_t i = 0; i < pl; i++) lower_buf[i] = (char)tolower((unsigned char)problem[i]);
    lower_buf[pl] = '\0';

    /* resolve algorithm + params (mirror Python precedence exactly:
     * match first; KNOWN params only when the KNOWN entry's algorithm
     * equals the matched algorithm; else deterministic parser) */
    int algo = match_algorithm(lower_buf);
    if (algo < 0) {
        put_failclosed(out65, family_id, mu, sd);
        return 0;
    }
    rat P[8];
    for (int i = 0; i < 8; i++) P[i] = rat_int(0);
    int have_params = 0;
    for (size_t i = 0; i < N_KNOWN; i++) {
        if (strcmp(problem, KNOWN[i].problem) == 0 && KNOWN[i].algo == algo) {
            for (int s = 0; s < KNOWN[i].nv / 2 && s < 8; s++)
                P[s] = rat_make(KNOWN[i].v[2*s], KNOWN[i].v[2*s+1]);
            have_params = 1;
            break;
        }
    }
    if (!have_params && parse_params(algo, problem, lower_buf, P) == 0)
        have_params = 1;
    int fam_id = ALGO_FAM[algo];

    if (!have_params) {
        if (algo == A_POLYVEC || algo == A_POLYCREATE) {
            /* Python probe path: empty structure_keys -> struct_ok=1
             * even on the undecidable row (coord50=1, unlike other
             * algos' withheld-structure fail-closed row). */
            double raw[65];
            for (int i = 0; i < 65; i++) raw[i] = 0.0;
            raw[50] = 1.0; raw[55] = 1.0; raw[59] = 1.0; raw[61] = 1.0;
            raw[58] = (double)fam_id;
            for (int i = 0; i < 65; i++) {
                double v = (raw[i] - mu[i]) / sd[i];
                if (v > 8.0) v = 8.0;
                if (v < -8.0) v = -8.0;
                out65[i] = v;
            }
            return 0;
        }
        put_failclosed(out65, fam_id, mu, sd);
        return 0;
    }

    rat steps[MAX_STEPS_C];
    int nsteps = 0;
    int src = algo_steps(algo, P, steps, &nsteps);
    if (src == -2) return -2;
    if (src != 0) {
        put_failclosed(out65, fam_id, mu, sd);
        return 0;
    }

    if (algo == A_POLYCREATE) {
        rat comps[2][3];
        double raw[65];
        for (int i = 0; i < 65; i++) raw[i] = 0.0;
        raw[58] = (double)fam_id;
        raw[59] = 1.0;
        raw[61] = 1.0;
        if (parse_candidate_vector_c(candidate, comps) != 0) {
            /* unparseable construction: all-missing rep, empty structure */
            raw[50] = 1.0; raw[55] = 1.0;
        } else {
            rat t0 = P[0];
            rat t02, e0, e1, tmp;
            if (rat_mul(&t02, t0, t0) != 0) return -2;
            if (rat_mul(&tmp, comps[0][0], t02) != 0 ||
                rat_mul(&e0, comps[0][1], t0) != 0 ||
                rat_add(&e0, e0, comps[0][2]) != 0 ||
                rat_add(&e0, tmp, e0) != 0) return -2;
            if (rat_mul(&tmp, comps[1][0], t02) != 0 ||
                rat_mul(&e1, comps[1][1], t0) != 0 ||
                rat_add(&e1, e1, comps[1][2]) != 0 ||
                rat_add(&e1, tmp, e1) != 0) return -2;
            /* Contract: both components are nonzero polynomials; when
             * distinct is required they are not scalar multiples. */
            rat zero = rat_int(0);
            int nz0 = !(rat_eq(comps[0][0], zero) && rat_eq(comps[0][1], zero) &&
                        rat_eq(comps[0][2], zero));
            int nz1 = !(rat_eq(comps[1][0], zero) && rat_eq(comps[1][1], zero) &&
                        rat_eq(comps[1][2], zero));
            /* Last-slot exactness must mirror Python feature_extractor.py:
             * for d=1 the slot is "not proportional" using
             * _poly_proportional (zero is proportional only to zero, so a
             * zero-vs-nonzero pair has a nonzero component failing its own
             * step but the distinct step is exact); for d=0 the slot is
             * nonzero1.  any_wrong is any step wrong (the conjunction). */
            int distinct_bad = 0;
            int final_exact;
            if (P[1].n != 0) {
                if (!nz0 || !nz1) {
                    distinct_bad = (!nz0 && !nz1);
                } else {
                    int pivot = -1;
                    for (int j = 0; j < 3; j++)
                        if (!rat_eq(comps[0][j], zero)) { pivot = j; break; }
                    int proportional = 1;
                    for (int j = 0; j < 3; j++) {
                        rat lhs, rhs;
                        if (rat_mul(&lhs, comps[1][j], comps[0][pivot]) != 0 ||
                            rat_mul(&rhs, comps[0][j], comps[1][pivot]) != 0)
                            return -2;
                        if (!rat_eq(lhs, rhs)) { proportional = 0; break; }
                    }
                    distinct_bad = proportional;
                }
                final_exact = !distinct_bad;
            } else {
                final_exact = nz1;
            }
            int any_wrong = (e0.n != 0) || (e1.n != 0) ||
                            !nz0 || !nz1 || distinct_bad;
            raw[50] = 1.0;
            raw[53] = final_exact ? 1.0 : 0.0;
            raw[57] = any_wrong ? 1.0 : 0.0;
        }
        for (int i = 0; i < 65; i++) {
            double v = (raw[i] - mu[i]) / sd[i];
            if (v > 8.0) v = 8.0;
            if (v < -8.0) v = -8.0;
            out65[i] = v;
        }
        return 0;
    }

    rat acc[2];
    int nacc = acceptable_values(algo, steps, nsteps, lower_buf, acc);
    rat claimed;
    int has_claimed = (claimed_final(candidate, &claimed) == 0);

    double raw[65];
    for (int i = 0; i < 65; i++) raw[i] = 0.0;
    raw[58] = (double)fam_id;
    raw[59] = 1.0;
    if (nacc < 0) {
        /* unverifiable: structure withheld, all missing */
        raw[55] = 1.0;
    } else if (algo == A_POLYVEC && nacc == 0) {
        /* No common root: Python acceptable=None -> missing rep but
         * struct_ok=1 (empty structure_keys), regardless of claim. */
        raw[50] = 1.0;
        raw[55] = 1.0;
    } else if (!has_claimed) {
        raw[50] = 1.0;
        raw[55] = 1.0;
    } else {
        int ok = 0;
        for (int i = 0; i < nacc; i++) if (rat_eq(claimed, acc[i])) ok = 1;
        raw[50] = 1.0;
        if (ok) {
            raw[53] = 1.0;
        } else {
            raw[57] = nsteps > 0 ? 1.0 : 0.0;
        }
    }
    raw[61] = 1.0;
    for (int i = 0; i < 65; i++) {
        double v = (raw[i] - mu[i]) / sd[i];
        if (v > 8.0) v = 8.0;
        if (v < -8.0) v = -8.0;
        out65[i] = v;
    }
    return 0;
}
