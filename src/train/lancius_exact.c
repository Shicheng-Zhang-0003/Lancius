#include "lancius/lancius_exact.h"
#include "lancius/lancius_error.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef __int128 lancius_i128;
typedef unsigned __int128 lancius_u128;

/* ============================ small utilities ============================ */

static lancius_u128 uabs128(lancius_i128 x) {
    return x < 0 ? (lancius_u128)(-x) : (lancius_u128)x;
}

static lancius_u128 gcd128(lancius_u128 a, lancius_u128 b) {
    while (b != 0) {
        lancius_u128 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static int fits_i64(lancius_u128 x) {
    return x <= (lancius_u128)INT64_MAX;
}

static uint64_t isqrt_u64(uint64_t n) {
    uint64_t r = (uint64_t)sqrtl((long double)n);
    while ((lancius_u128)(r + 1u) * (r + 1u) <= (lancius_u128)n) r++;
    while ((lancius_u128)r * r > (lancius_u128)n) r--;
    return r;
}

static int rat_ok(const lancius_rat_t* r) {
    return r != NULL && r->den > 0;
}

static int rat_arrays_eq(const lancius_rat_t* a, const lancius_rat_t* b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        lancius_i128 lhs = (lancius_i128)a[i].num * b[i].den;
        lancius_i128 rhs = (lancius_i128)b[i].num * a[i].den;
        if (lhs != rhs) return 0;
    }
    return 1;
}

static int rat_array_valid(const lancius_rat_t* a, size_t n) {
    for (size_t i = 0; i < n; i++) if (!rat_ok(&a[i])) return 0;
    return 1;
}

static int rat_set128(lancius_i128 n, lancius_i128 d, lancius_rat_t* out) {
    if (d == 0) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        if (out) { out->num = 0; out->den = 1; }
        return -1;
    }
    if (d < 0) { n = -n; d = -d; }
    if (n == 0) { out->num = 0; out->den = 1; return 0; }
    lancius_u128 an = uabs128(n), ad = (lancius_u128)d;
    lancius_u128 g = gcd128(an, ad);
    an /= g; ad /= g;
    if (!fits_i64(an) || !fits_i64(ad)) {
        lancius_set_error(LANCIUS_ERROR_OVERFLOW);
        out->num = 0; out->den = 1;
        return -1;
    }
    out->num = (n < 0) ? -(int64_t)an : (int64_t)an;
    out->den = (int64_t)ad;
    return 0;
}

/* ======================== rational arithmetic API ======================== */

int lancius_rat_set(lancius_rat_t* r, int64_t num, int64_t den) {
    if (!r) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (den == 0) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        r->num = 0; r->den = 1;
        return -1;
    }
    return rat_set128((lancius_i128)num, (lancius_i128)den, r);
}

lancius_rat_t lancius_rat_from_i64(int64_t v) {
    lancius_rat_t r;
    r.num = v;
    r.den = 1;
    return r;
}

int lancius_rat_add(const lancius_rat_t* a, const lancius_rat_t* b, lancius_rat_t* out) {
    if (!a || !b || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(a) || !rat_ok(b)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    lancius_i128 an = a->num, ad = a->den, bn = b->num, bd = b->den;
    lancius_u128 g = gcd128((lancius_u128)ad, (lancius_u128)bd);
    lancius_i128 adg = ad / (lancius_i128)g;
    lancius_i128 bdg = bd / (lancius_i128)g;
    lancius_i128 n = an * bdg + bn * adg;
    lancius_i128 d = adg * bd;
    return rat_set128(n, d, out);
}

int lancius_rat_sub(const lancius_rat_t* a, const lancius_rat_t* b, lancius_rat_t* out) {
    if (!a || !b || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(a) || !rat_ok(b)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    lancius_i128 an = a->num, ad = a->den, bn = b->num, bd = b->den;
    lancius_u128 g = gcd128((lancius_u128)ad, (lancius_u128)bd);
    lancius_i128 adg = ad / (lancius_i128)g;
    lancius_i128 bdg = bd / (lancius_i128)g;
    lancius_i128 n = an * bdg - bn * adg;
    lancius_i128 d = adg * bd;
    return rat_set128(n, d, out);
}

int lancius_rat_mul(const lancius_rat_t* a, const lancius_rat_t* b, lancius_rat_t* out) {
    if (!a || !b || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(a) || !rat_ok(b)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    return rat_set128((lancius_i128)a->num * b->num, (lancius_i128)a->den * b->den, out);
}

int lancius_rat_div(const lancius_rat_t* a, const lancius_rat_t* b, lancius_rat_t* out) {
    if (!a || !b || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(a) || !rat_ok(b)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (b->num == 0) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    return rat_set128((lancius_i128)a->num * b->den, (lancius_i128)a->den * b->num, out);
}

int lancius_rat_neg(const lancius_rat_t* a, lancius_rat_t* out) {
    if (!a || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(a)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    return rat_set128(-(lancius_i128)a->num, (lancius_i128)a->den, out);
}

int lancius_rat_cmp(const lancius_rat_t* a, const lancius_rat_t* b) {
    if (!a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return 0; }
    if (!rat_ok(a) || !rat_ok(b)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return 0; }
    lancius_i128 lhs = (lancius_i128)a->num * b->den;
    lancius_i128 rhs = (lancius_i128)b->num * a->den;
    return lhs < rhs ? -1 : (lhs > rhs ? 1 : 0);
}

int lancius_rat_sign(const lancius_rat_t* a) {
    if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return 0; }
    if (!rat_ok(a)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return 0; }
    return a->num < 0 ? -1 : (a->num > 0 ? 1 : 0);
}

int lancius_rat_is_zero(const lancius_rat_t* a) {
    if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(a)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    return a->num == 0 ? 1 : 0;
}

int lancius_rat_eq(const lancius_rat_t* a, const lancius_rat_t* b) {
    if (!a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(a) || !rat_ok(b)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    return ((lancius_i128)a->num * b->den == (lancius_i128)b->num * a->den) ? 1 : 0;
}

int lancius_rat_is_square(const lancius_rat_t* a) {
    if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(a)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (a->num < 0) return 0;
    uint64_t n = (uint64_t)a->num, d = (uint64_t)a->den;
    uint64_t rn = isqrt_u64(n), rd = isqrt_u64(d);
    return ((lancius_u128)rn * rn == n && (lancius_u128)rd * rd == d) ? 1 : 0;
}

int lancius_rat_sqrt(const lancius_rat_t* a, lancius_rat_t* out) {
    if (!a || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    int sq = lancius_rat_is_square(a);
    if (sq < 0) return -1;
    if (sq == 0) return 1; /* benign "no": no error is set */
    uint64_t rn = isqrt_u64((uint64_t)a->num), rd = isqrt_u64((uint64_t)a->den);
    if (rat_set128((lancius_i128)rn, (lancius_i128)rd, out) != 0) return -1;
    return 0;
}

double lancius_rat_to_double(const lancius_rat_t* a) {
    if (!a) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return 0.0; }
    if (!rat_ok(a)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return 0.0; }
    return (double)a->num / (double)a->den;
}

int lancius_rat_solve(size_t n, const lancius_rat_t* A, const lancius_rat_t* b,
                      lancius_rat_t* x) {
    if (!A || !b || !x) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (n == 0 || n > 12) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    if (n == 2) {
        /* Cramer's rule for 2x2 avoids the growth of Gauss-Jordan
         * intermediates on large-height task data. */
        for (int i = 0; i < 4; i++) {
            if (!rat_ok(&A[i])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        }
        if (!rat_ok(&b[0]) || !rat_ok(&b[1])) {
            lancius_set_error(LANCIUS_ERROR_NUMERICAL);
            return -1;
        }
        lancius_rat_t ad, bc, det, p, q, num0, num1;
        if (lancius_rat_mul(&A[0], &A[3], &ad) != 0) return -1;
        if (lancius_rat_mul(&A[1], &A[2], &bc) != 0) return -1;
        if (lancius_rat_sub(&ad, &bc, &det) != 0) return -1;
        if (det.num == 0) return 0;
        if (lancius_rat_mul(&b[0], &A[3], &p) != 0) return -1;
        if (lancius_rat_mul(&A[1], &b[1], &q) != 0) return -1;
        if (lancius_rat_sub(&p, &q, &num0) != 0) return -1;
        if (lancius_rat_mul(&A[0], &b[1], &p) != 0) return -1;
        if (lancius_rat_mul(&b[0], &A[2], &q) != 0) return -1;
        if (lancius_rat_sub(&p, &q, &num1) != 0) return -1;
        if (lancius_rat_div(&num0, &det, &x[0]) != 0) return -1;
        if (lancius_rat_div(&num1, &det, &x[1]) != 0) return -1;
        return 1;
    }
    lancius_rat_t M[12][13];
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            if (!rat_ok(&A[i * n + j])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
            M[i][j] = A[i * n + j];
        }
        if (!rat_ok(&b[i])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        M[i][n] = b[i];
    }
    for (size_t col = 0; col < n; col++) {
        size_t piv = n;
        for (size_t r = col; r < n; r++) {
            if (M[r][col].num != 0) { piv = r; break; }
        }
        if (piv == n) return 0;
        if (piv != col) {
            for (size_t c = col; c <= n; c++) {
                lancius_rat_t t = M[col][c];
                M[col][c] = M[piv][c];
                M[piv][c] = t;
            }
        }
        for (size_t r = 0; r < n; r++) {
            if (r == col || M[r][col].num == 0) continue;
            lancius_rat_t factor;
            if (lancius_rat_div(&M[r][col], &M[col][col], &factor) != 0) return -1;
            for (size_t c = col; c <= n; c++) {
                lancius_rat_t prod;
                if (lancius_rat_mul(&factor, &M[col][c], &prod) != 0) return -1;
                if (lancius_rat_sub(&M[r][c], &prod, &M[r][c]) != 0) return -1;
            }
        }
    }
    for (size_t i = 0; i < n; i++) {
        if (lancius_rat_div(&M[i][n], &M[i][i], &x[i]) != 0) return -1;
    }
    return 1;
}

/* ========================== polynomial helpers =========================== */

int lancius_poly_eval(const lancius_rat_t* c, size_t ncoef, const lancius_rat_t* t,
                      lancius_rat_t* out) {
    if (!c || !t || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (ncoef == 0) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (!rat_ok(t)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    lancius_rat_t acc = lancius_rat_from_i64(0);
    for (size_t i = ncoef; i-- > 0;) {
        if (!rat_ok(&c[i])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (lancius_rat_mul(&acc, t, &acc) != 0) return -1;
        if (lancius_rat_add(&acc, &c[i], &acc) != 0) return -1;
    }
    *out = acc;
    return 0;
}

static int poly_deg3(const lancius_rat_t p[3]) {
    for (int i = 2; i >= 0; i--) if (p[i].num != 0) return i;
    return -1;
}

static int poly3_is_zero(const lancius_rat_t p[3]) {
    return p[0].num == 0 && p[1].num == 0 && p[2].num == 0;
}

/* Root-to-coefficient rule shared by generators, projections and normal
 * form: x^2 - (r1+r2)x + r1*r2 = (1, negsum, prod). */
static int quad_roots_negsum_prod(const lancius_rat_t* r1, const lancius_rat_t* r2,
                                  lancius_rat_t* negsum, lancius_rat_t* prod) {
    lancius_rat_t sum;
    if (lancius_rat_add(r1, r2, &sum) != 0) return -1;
    if (lancius_rat_neg(&sum, negsum) != 0) return -1;
    return lancius_rat_mul(r1, r2, prod);
}

/* Exact residual (number of violated conditions, 0 = accepted) for
 * x = A * (1, -sum, prod); shared by generator acceptance and projections. */
static int quad_scaled_badness(const lancius_rat_t* r1, const lancius_rat_t* r2,
                               const lancius_rat_t x[3]) {
    lancius_rat_t negsum, prod, rhs;
    if (quad_roots_negsum_prod(r1, r2, &negsum, &prod) != 0) return -1;
    int bad = 0;
    if (x[0].num == 0) bad++;
    if (lancius_rat_mul(&x[0], &negsum, &rhs) != 0) return -1;
    if (lancius_rat_eq(&x[1], &rhs) != 1) bad++;
    if (lancius_rat_mul(&x[0], &prod, &rhs) != 0) return -1;
    if (lancius_rat_eq(&x[2], &rhs) != 1) bad++;
    return bad;
}

/* ======================== 2x2 exact matrix helpers ======================= */

static void mat_copy(lancius_rat_t dst[4], const lancius_rat_t src[4]) {
    memcpy(dst, src, 4 * sizeof(lancius_rat_t));
}

static int mat2_det(const lancius_rat_t m[4], lancius_rat_t* out) {
    lancius_rat_t t0, t1;
    if (lancius_rat_mul(&m[0], &m[3], &t0) != 0) return -1;
    if (lancius_rat_mul(&m[1], &m[2], &t1) != 0) return -1;
    return lancius_rat_sub(&t0, &t1, out);
}

static int mat2_mul(const lancius_rat_t a[4], const lancius_rat_t b[4], lancius_rat_t out[4]) {
    lancius_rat_t r[4], p0, p1;
    if (lancius_rat_mul(&a[0], &b[0], &p0) != 0) return -1;
    if (lancius_rat_mul(&a[1], &b[2], &p1) != 0) return -1;
    if (lancius_rat_add(&p0, &p1, &r[0]) != 0) return -1;
    if (lancius_rat_mul(&a[0], &b[1], &p0) != 0) return -1;
    if (lancius_rat_mul(&a[1], &b[3], &p1) != 0) return -1;
    if (lancius_rat_add(&p0, &p1, &r[1]) != 0) return -1;
    if (lancius_rat_mul(&a[2], &b[0], &p0) != 0) return -1;
    if (lancius_rat_mul(&a[3], &b[2], &p1) != 0) return -1;
    if (lancius_rat_add(&p0, &p1, &r[2]) != 0) return -1;
    if (lancius_rat_mul(&a[2], &b[1], &p0) != 0) return -1;
    if (lancius_rat_mul(&a[3], &b[3], &p1) != 0) return -1;
    if (lancius_rat_add(&p0, &p1, &r[3]) != 0) return -1;
    mat_copy(out, r);
    return 0;
}

static int mat2_inverse(const lancius_rat_t m[4], lancius_rat_t inv[4], lancius_rat_t* det,
                        int* singular) {
    if (mat2_det(m, det) != 0) return -1;
    if (det->num == 0) { *singular = 1; return 0; }
    *singular = 0;
    lancius_rat_t negb, negc;
    if (lancius_rat_neg(&m[1], &negb) != 0) return -1;
    if (lancius_rat_neg(&m[2], &negc) != 0) return -1;
    lancius_rat_t adj[4] = { m[3], negb, negc, m[0] };
    for (int i = 0; i < 4; i++) {
        if (lancius_rat_div(&adj[i], det, &inv[i]) != 0) return -1;
    }
    return 0;
}

/* Exact residual (number of violated conditions, 0 = accepted) for a 2x2
 * spectrum candidate: trace T, det D, b != 0, c != 0. */
static int mat_spectrum_badness(const lancius_rat_t* T, const lancius_rat_t* D,
                                const lancius_rat_t m[4]) {
    lancius_rat_t tr, det;
    if (lancius_rat_add(&m[0], &m[3], &tr) != 0) return -1;
    if (mat2_det(m, &det) != 0) return -1;
    int bad = 0;
    if (lancius_rat_eq(&tr, T) != 1) bad++;
    if (lancius_rat_eq(&det, D) != 1) bad++;
    if (m[1].num == 0) bad++;
    if (m[2].num == 0) bad++;
    return bad;
}

/* Repair [a, b, c, d] to trace T and det D with b != 0, c != 0. Keep the
 * caller's a when K = a*(T-a)-D != 0; otherwise search small exact a values.
 * One owner for the K==0 candidate search used by projections and G4. */
static int mat2_fix_det(const lancius_rat_t* T, const lancius_rat_t* D,
                        lancius_rat_t m[4]) {
    lancius_rat_t a = m[0], b = m[1], d, K;
    if (b.num == 0) b = lancius_rat_from_i64(1);
    if (lancius_rat_sub(T, &a, &d) != 0) return -1;
    if (lancius_rat_mul(&a, &d, &K) != 0) return -1;
    if (lancius_rat_sub(&K, D, &K) != 0) return -1;
    if (K.num == 0) {
        lancius_rat_t cand[5];
        cand[0] = lancius_rat_from_i64(0);
        cand[1] = lancius_rat_from_i64(1);
        cand[2] = lancius_rat_from_i64(-1);
        cand[3] = lancius_rat_from_i64(2);
        (void)lancius_rat_set(&cand[4], 1, 2);
        int found = 0;
        for (int i = 0; i < 5 && !found; i++) {
            lancius_rat_t amT, k2;
            if (lancius_rat_sub(T, &cand[i], &amT) != 0) return -1;
            if (lancius_rat_mul(&cand[i], &amT, &k2) != 0) return -1;
            if (lancius_rat_sub(&k2, D, &k2) != 0) return -1;
            if (k2.num != 0) { a = cand[i]; d = amT; K = k2; found = 1; }
        }
        if (!found) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    }
    lancius_rat_t c;
    if (lancius_rat_div(&K, &b, &c) != 0) return -1;
    m[0] = a; m[1] = b; m[2] = c; m[3] = d;
    return 0;
}

int lancius_mat_accept(const lancius_rat_t* T, const lancius_rat_t* D,
                       const lancius_rat_t* m) {
    if (!T || !D || !m) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(T) || !rat_ok(D)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (!rat_array_valid(m, 4)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (m[1].num == 0 || m[2].num == 0) return 0;
    int bad = mat_spectrum_badness(T, D, m);
    if (bad < 0) return -1;
    return bad == 0 ? 1 : 0;
}

int lancius_mat2_companion(const lancius_rat_t* T, const lancius_rat_t* D,
                           lancius_rat_t out[4]) {
    if (!T || !D || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(T) || !rat_ok(D)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    lancius_rat_t negD;
    if (lancius_rat_neg(D, &negD) != 0) return -1;
    out[0] = lancius_rat_from_i64(0);
    out[1] = negD;
    out[2] = lancius_rat_from_i64(1);
    out[3] = *T;
    return 0;
}

/* =========================== 1. generator-first ========================== */

static int quad_gen_domain(void* vctx, const lancius_rat_t* z, size_t nz) {
    lancius_quad_gen_ctx_t* ctx = (lancius_quad_gen_ctx_t*)vctx;
    if (!ctx) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (ctx->kind != LANCIUS_QUAD_GEN_SCALE) return 1;
    if (!z || nz != 1) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (!rat_ok(&z[0])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    return z[0].num != 0 ? 1 : 0;
}

static int quad_gen_expand(void* vctx, const lancius_rat_t* z, size_t nz,
                           lancius_rat_t* out, size_t nout) {
    lancius_quad_gen_ctx_t* ctx = (lancius_quad_gen_ctx_t*)vctx;
    if (!ctx || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (nout != 3) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (!rat_ok(&ctx->r1) || !rat_ok(&ctx->r2)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    lancius_rat_t negsum, prod;
    if (quad_roots_negsum_prod(&ctx->r1, &ctx->r2, &negsum, &prod) != 0) return -1;
    if (ctx->kind == LANCIUS_QUAD_GEN_SCALE) {
        if (!z || nz != 1) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (!rat_ok(&z[0])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (z[0].num == 0) return 1;
        out[0] = z[0];
        if (lancius_rat_mul(&z[0], &negsum, &out[1]) != 0) return -1;
        if (lancius_rat_mul(&z[0], &prod, &out[2]) != 0) return -1;
        return 0;
    }
    if (ctx->kind == LANCIUS_QUAD_GEN_MONIC) {
        out[0] = lancius_rat_from_i64(1);
        out[1] = negsum;
        out[2] = prod;
        return 0;
    }
    if (ctx->kind == LANCIUS_QUAD_GEN_PRIMITIVE_INT) {
        /* Scale (1, negsum, prod) by the lcm of denominators, divide by the
         * gcd of the integer coefficients, force a positive leading term. */
        lancius_rat_t monic[3] = { lancius_rat_from_i64(1), negsum, prod };
        uint64_t L = 1;
        for (int i = 0; i < 3; i++) {
            uint64_t d = (uint64_t)monic[i].den;
            uint64_t g = (uint64_t)gcd128((lancius_u128)L, (lancius_u128)d);
            lancius_u128 nl = (lancius_u128)(L / g) * d;
            if (!fits_i64(nl)) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
            L = (uint64_t)nl;
        }
        lancius_i128 iv[3];
        for (int i = 0; i < 3; i++) {
            lancius_i128 n = (lancius_i128)monic[i].num * (lancius_i128)(L / (uint64_t)monic[i].den);
            iv[i] = n;
        }
        lancius_u128 g = 0;
        for (int i = 0; i < 3; i++) g = gcd128(g, uabs128(iv[i]));
        if (g == 0) g = 1;
        for (int i = 0; i < 3; i++) iv[i] /= (lancius_i128)g;
        if (iv[0] < 0) { iv[0] = -iv[0]; iv[1] = -iv[1]; iv[2] = -iv[2]; }
        for (int i = 0; i < 3; i++) {
            if (!fits_i64(uabs128(iv[i]))) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
            out[i] = lancius_rat_from_i64((int64_t)iv[i]);
        }
        return 0;
    }
    lancius_set_error(LANCIUS_ERROR_NUMERICAL);
    return -1;
}

static int quad_gen_accept(void* vctx, const lancius_rat_t* out, size_t nout) {
    lancius_quad_gen_ctx_t* ctx = (lancius_quad_gen_ctx_t*)vctx;
    if (!ctx || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (nout != 3) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (!rat_ok(&ctx->r1) || !rat_ok(&ctx->r2)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    if (!rat_array_valid(out, 3)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (out[0].num == 0) return 0;
    int bad = quad_scaled_badness(&ctx->r1, &ctx->r2, out);
    if (bad < 0) return -1;
    return bad == 0 ? 1 : 0;
}

int lancius_gen_init_quad_roots(lancius_generator_t* gen, lancius_quad_gen_ctx_t* ctx,
                                const lancius_rat_t* r1, const lancius_rat_t* r2, int kind) {
    if (!gen || !ctx || !r1 || !r2) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(r1) || !rat_ok(r2)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (kind != LANCIUS_QUAD_GEN_SCALE && kind != LANCIUS_QUAD_GEN_MONIC &&
        kind != LANCIUS_QUAD_GEN_PRIMITIVE_INT) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    memset(gen, 0, sizeof(*gen));
    ctx->r1 = *r1; ctx->r2 = *r2; ctx->kind = kind;
    gen->name = (kind == LANCIUS_QUAD_GEN_SCALE) ? "quad_scale_factor" :
                (kind == LANCIUS_QUAD_GEN_MONIC ? "quad_monic" : "quad_primitive_int");
    gen->nz = (kind == LANCIUS_QUAD_GEN_SCALE) ? 1u : 0u;
    gen->nout = 3;
    gen->ctx = ctx;
    gen->domain = quad_gen_domain;
    gen->expand = quad_gen_expand;
    gen->accept = quad_gen_accept;
    return 0;
}

int lancius_gen_quad_roots_symbolic_verify(const lancius_rat_t* r1, const lancius_rat_t* r2,
                                           int kind) {
    if (!r1 || !r2) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    lancius_quad_gen_ctx_t ctx;
    lancius_generator_t gen;
    if (lancius_gen_init_quad_roots(&gen, &ctx, r1, r2, kind) != 0) return -1;
    if (kind == LANCIUS_QUAD_GEN_SCALE) {
        lancius_rat_t z1 = lancius_rat_from_i64(1), z2 = lancius_rat_from_i64(2),
                      z3 = lancius_rat_from_i64(3);
        lancius_rat_t p1[3], p2[3], p3[3], scaled[3];
        if (quad_gen_expand(&ctx, &z1, 1, p1, 3) != 0) return -1;
        if (quad_gen_expand(&ctx, &z2, 1, p2, 3) != 0) return -1;
        if (quad_gen_expand(&ctx, &z3, 1, p3, 3) != 0) return -1;
        /* A degree <= 1 homogeneous coefficient map is pinned by P(1),P(2),P(3). */
        for (int j = 0; j < 3; j++) {
            /* Homogeneity p(k z) = k p(z) must hold even when a coefficient
             * vanishes (e.g. roots {1,-1} have B=0, {0,3} have C=0). */
            if (lancius_rat_mul(&p1[j], &z2, &scaled[j]) != 0) return -1;
            if (lancius_rat_eq(&p2[j], &scaled[j]) != 1) return 0;
            if (lancius_rat_mul(&p1[j], &z3, &scaled[j]) != 0) return -1;
            if (lancius_rat_eq(&p3[j], &scaled[j]) != 1) return 0;
        }
        if (quad_gen_accept(&ctx, p1, 3) != 1) return 0;
        if (quad_gen_accept(&ctx, p2, 3) != 1) return 0;
        return 1;
    }
    lancius_rat_t out[3];
    if (quad_gen_expand(&ctx, NULL, 0, out, 3) != 0) return -1;
    int acc = quad_gen_accept(&ctx, out, 3);
    if (acc != 1) return 0;
    if (kind == LANCIUS_QUAD_GEN_PRIMITIVE_INT) {
        for (int i = 0; i < 3; i++) if (out[i].den != 1) return 0;
        if (out[0].num <= 0) return 0;
        lancius_u128 g = 0;
        for (int i = 0; i < 3; i++) g = gcd128(g, uabs128((lancius_i128)out[i].num));
        if (g != 1) return 0;
    }
    return 1;
}

static int mat_gen_domain(void* vctx, const lancius_rat_t* z, size_t nz) {
    lancius_mat_gen_ctx_t* ctx = (lancius_mat_gen_ctx_t*)vctx;
    if (!ctx) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(&ctx->T) || !rat_ok(&ctx->D)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    if (ctx->form == LANCIUS_MAT_GEN_AFFINE) {
        if (!z || nz != 2) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (!rat_ok(&z[0]) || !rat_ok(&z[1])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (z[1].num == 0) return 0;
        lancius_rat_t amT, prod, K;
        if (lancius_rat_sub(&ctx->T, &z[0], &amT) != 0) return -1;
        if (lancius_rat_mul(&z[0], &amT, &prod) != 0) return -1;
        if (lancius_rat_sub(&prod, &ctx->D, &K) != 0) return -1;
        return K.num != 0 ? 1 : 0;
    }
    if (ctx->form == LANCIUS_MAT_GEN_CONJ) {
        if (!z || nz != 4) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (!rat_array_valid(z, 4)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        lancius_rat_t det;
        if (mat2_det(z, &det) != 0) return -1;
        if (det.num == 0) return 0;
        /* G4 witnesses require nonzero off-diagonal entries. */
        lancius_rat_t C[4], inv[4], PC[4], M[4];
        int singular = 0;
        if (lancius_mat2_companion(&ctx->T, &ctx->D, C) != 0) return -1;
        if (mat2_inverse(z, inv, &det, &singular) != 0) return -1;
        if (singular) return 0;
        if (mat2_mul(z, C, PC) != 0) return -1;
        if (mat2_mul(PC, inv, M) != 0) return -1;
        if (M[1].num == 0 || M[2].num == 0) return 0;
        return 1;
    }
    (void)z; (void)nz;
    return 1;
}

static int mat_gen_expand(void* vctx, const lancius_rat_t* z, size_t nz,
                          lancius_rat_t* out, size_t nout) {
    lancius_mat_gen_ctx_t* ctx = (lancius_mat_gen_ctx_t*)vctx;
    if (!ctx || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (nout != 4) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (!rat_ok(&ctx->T) || !rat_ok(&ctx->D)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    if (ctx->form == LANCIUS_MAT_GEN_AFFINE) {
        if (!z || nz != 2) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (!rat_ok(&z[0]) || !rat_ok(&z[1])) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (z[1].num == 0) return 1;
        lancius_rat_t amT, prod, K, c;
        if (lancius_rat_sub(&ctx->T, &z[0], &amT) != 0) return -1;
        if (lancius_rat_mul(&z[0], &amT, &prod) != 0) return -1;
        if (lancius_rat_sub(&prod, &ctx->D, &K) != 0) return -1;
        if (K.num == 0) return 1;
        if (lancius_rat_div(&K, &z[1], &c) != 0) return -1;
        out[0] = z[0];
        out[1] = z[1];
        out[2] = c;
        out[3] = amT;
        return 0;
    }
    if (ctx->form == LANCIUS_MAT_GEN_CONJ) {
        if (!z || nz != 4) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (!rat_array_valid(z, 4)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        lancius_rat_t C[4], inv[4], det, PC[4];
        int singular = 0;
        if (lancius_mat2_companion(&ctx->T, &ctx->D, C) != 0) return -1;
        if (mat2_inverse(z, inv, &det, &singular) != 0) return -1;
        if (singular) return 1;
        if (mat2_mul(z, C, PC) != 0) return -1;
        if (mat2_mul(PC, inv, out) != 0) return -1;
        return 0;
    }
    if (ctx->form == LANCIUS_MAT_GEN_COMPANION) {
        return lancius_mat2_companion(&ctx->T, &ctx->D, out) == 0 ? 0 : -1;
    }
    lancius_rat_t negD;
    if (lancius_rat_neg(&ctx->D, &negD) != 0) return -1;
    if (ctx->form == LANCIUS_MAT_GEN_TRANSPOSE) {
        out[0] = lancius_rat_from_i64(0);
        out[1] = lancius_rat_from_i64(1);
        out[2] = negD;
        out[3] = ctx->T;
        return 0;
    }
    if (ctx->form == LANCIUS_MAT_GEN_SCALED) {
        lancius_rat_t two = lancius_rat_from_i64(2), c;
        if (lancius_rat_div(&negD, &two, &c) != 0) return -1;
        out[0] = lancius_rat_from_i64(0);
        out[1] = two;
        out[2] = c;
        out[3] = ctx->T;
        return 0;
    }
    lancius_set_error(LANCIUS_ERROR_NUMERICAL);
    return -1;
}

static int mat_gen_accept(void* vctx, const lancius_rat_t* out, size_t nout) {
    lancius_mat_gen_ctx_t* ctx = (lancius_mat_gen_ctx_t*)vctx;
    if (!ctx || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (nout != 4) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    return lancius_mat_accept(&ctx->T, &ctx->D, out);
}

int lancius_gen_init_matrix(lancius_generator_t* gen, lancius_mat_gen_ctx_t* ctx,
                            const lancius_rat_t* T, const lancius_rat_t* D, int form) {
    if (!gen || !ctx || !T || !D) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(T) || !rat_ok(D)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (form < LANCIUS_MAT_GEN_AFFINE || form > LANCIUS_MAT_GEN_SCALED) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    /* Every fixed/scaled form must satisfy mat_accept's nonzero c slot:
     * COMPANION/TRANSPOSE have c = -D and SCALED scales d to meet D. */
    if ((form == LANCIUS_MAT_GEN_SCALED || form == LANCIUS_MAT_GEN_COMPANION ||
         form == LANCIUS_MAT_GEN_TRANSPOSE) && D->num == 0) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    memset(gen, 0, sizeof(*gen));
    ctx->T = *T; ctx->D = *D; ctx->form = form;
    gen->name = (form == LANCIUS_MAT_GEN_AFFINE) ? "mat_affine" :
                (form == LANCIUS_MAT_GEN_CONJ ? "mat_conj_companion" :
                 (form == LANCIUS_MAT_GEN_COMPANION ? "mat_companion" :
                  (form == LANCIUS_MAT_GEN_TRANSPOSE ? "mat_transpose" : "mat_scaled")));
    gen->nz = (form == LANCIUS_MAT_GEN_AFFINE) ? 2u : (form == LANCIUS_MAT_GEN_CONJ ? 4u : 0u);
    gen->nout = 4;
    gen->ctx = ctx;
    gen->domain = mat_gen_domain;
    gen->expand = mat_gen_expand;
    gen->accept = mat_gen_accept;
    return 0;
}

static void rng_rat_small(lancius_rng_t* rng, lancius_rat_t* out) {
    int64_t num = (int64_t)(lancius_rng_u64(rng) % 19u) - 9;
    int64_t den = 1 + (int64_t)(lancius_rng_u64(rng) % 4u);
    (void)lancius_rat_set(out, num, den);
}

int lancius_generator_sample(const lancius_generator_t* gen, lancius_rng_t* rng,
                             lancius_rat_t* out, int max_tries) {
    if (!gen || !rng || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!gen->domain || !gen->expand || !gen->accept || gen->nz > 16 || gen->nout == 0 ||
        max_tries <= 0) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    lancius_rat_t z[16];
    for (size_t i = 0; i < gen->nz; i++) z[i] = lancius_rat_from_i64(0);
    for (int attempt = 0; attempt < max_tries; attempt++) {
        for (size_t i = 0; i < gen->nz; i++) rng_rat_small(rng, &z[i]);
        int dom = gen->domain(gen->ctx, gen->nz ? z : NULL, gen->nz);
        if (dom < 0) return -1;
        if (dom == 0) continue;
        int ex = gen->expand(gen->ctx, gen->nz ? z : NULL, gen->nz, out, gen->nout);
        if (ex < 0) return -1;
        if (ex == 1) continue;
        if (!rat_array_valid(out, gen->nout)) {
            lancius_set_error(LANCIUS_ERROR_NUMERICAL);
            return -1;
        }
        return 1;
    }
    return 0;
}

int lancius_generator_verify(const lancius_generator_t* gen, size_t trials,
                             lancius_rng_t* rng) {
    if (!gen || !rng) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (trials == 0) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    lancius_rat_t out[16];
    if (gen->nout > 16) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    for (size_t t = 0; t < trials; t++) {
        int s = lancius_generator_sample(gen, rng, out, 64);
        if (s < 0) return -1;
        if (s == 0) return 0;
        int acc = gen->accept(gen->ctx, out, gen->nout);
        if (acc < 0) return -1;
        if (acc == 0) return 0;
    }
    return 1;
}

int lancius_generator_distinct(const lancius_generator_t* gen, size_t trials,
                               lancius_rng_t* rng, size_t* unique_out) {
    if (!gen || !rng || !unique_out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (gen->nout == 0 || gen->nout > 16) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    *unique_out = 0;
    if (trials == 0) return 0;
    lancius_rat_t* seen = (lancius_rat_t*)calloc(trials * gen->nout, sizeof(lancius_rat_t));
    if (!seen) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    lancius_rat_t out[16];
    size_t nuniq = 0;
    for (size_t t = 0; t < trials; t++) {
        int s = lancius_generator_sample(gen, rng, out, 64);
        if (s < 0) { free(seen); return -1; }
        if (s == 0) break;
        int acc = gen->accept(gen->ctx, out, gen->nout);
        if (acc < 0) { free(seen); return -1; }
        if (acc == 0) continue;
        int dup = 0;
        for (size_t u = 0; u < nuniq && !dup; u++) {
            if (rat_arrays_eq(&seen[u * gen->nout], out, gen->nout)) dup = 1;
        }
        if (!dup) {
            memcpy(&seen[nuniq * gen->nout], out, gen->nout * sizeof(lancius_rat_t));
            nuniq++;
        }
    }
    free(seen);
    *unique_out = nuniq;
    return 0;
}

/* ======================== 2. exact projection layer ====================== */

static int quad_proj_residual(void* vctx, const lancius_rat_t* x, size_t n) {
    lancius_quad_ctx_t* ctx = (lancius_quad_ctx_t*)vctx;
    if (!ctx || !x) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (n != 3) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (!rat_ok(&ctx->r1) || !rat_ok(&ctx->r2) || !rat_array_valid(x, 3)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    return quad_scaled_badness(&ctx->r1, &ctx->r2, x);
}

static int quad_proj_apply(void* vctx, const lancius_rat_t* in, lancius_rat_t* out, size_t n) {
    lancius_quad_ctx_t* ctx = (lancius_quad_ctx_t*)vctx;
    if (!ctx || !in || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (n != 3) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (!rat_ok(&ctx->r1) || !rat_ok(&ctx->r2) || !rat_array_valid(in, 3)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    lancius_rat_t A = in[0], negsum, prod, B, C;
    if (A.num == 0) A = lancius_rat_from_i64(1);
    if (quad_roots_negsum_prod(&ctx->r1, &ctx->r2, &negsum, &prod) != 0) return -1;
    if (lancius_rat_mul(&A, &negsum, &B) != 0) return -1;
    if (lancius_rat_mul(&A, &prod, &C) != 0) return -1;
    out[0] = A; out[1] = B; out[2] = C;
    return 0;
}

int lancius_projection_init_quad_roots(lancius_projection_t* p, lancius_quad_ctx_t* ctx,
                                       const lancius_rat_t* r1, const lancius_rat_t* r2) {
    if (!p || !ctx || !r1 || !r2) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(r1) || !rat_ok(r2)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    ctx->r1 = *r1; ctx->r2 = *r2;
    p->n = 3;
    p->ctx = ctx;
    p->project = quad_proj_apply;
    p->residual = quad_proj_residual;
    return 0;
}

static int mat_proj_residual(void* vctx, const lancius_rat_t* x, size_t n) {
    lancius_mat_gen_ctx_t* ctx = (lancius_mat_gen_ctx_t*)vctx;
    if (!ctx || !x) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (n != 4) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (!rat_ok(&ctx->T) || !rat_ok(&ctx->D) || !rat_array_valid(x, 4)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    return mat_spectrum_badness(&ctx->T, &ctx->D, x);
}

static int mat_proj_apply(void* vctx, const lancius_rat_t* in, lancius_rat_t* out, size_t n) {
    lancius_mat_gen_ctx_t* ctx = (lancius_mat_gen_ctx_t*)vctx;
    if (!ctx || !in || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (n != 4) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (!rat_ok(&ctx->T) || !rat_ok(&ctx->D) || !rat_array_valid(in, 4)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    /* Trace/det repair and the K == 0 candidate search live in mat2_fix_det. */
    lancius_rat_t m[4];
    mat_copy(m, in);
    if (mat2_fix_det(&ctx->T, &ctx->D, m) != 0) return -1;
    mat_copy(out, m);
    return 0;
}

int lancius_projection_init_matrix(lancius_projection_t* p, lancius_mat_gen_ctx_t* ctx,
                                   const lancius_rat_t* T, const lancius_rat_t* D) {
    if (!p || !ctx || !T || !D) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(T) || !rat_ok(D)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    ctx->T = *T; ctx->D = *D; ctx->form = LANCIUS_MAT_GEN_AFFINE;
    p->n = 4;
    p->ctx = ctx;
    p->project = mat_proj_apply;
    p->residual = mat_proj_residual;
    return 0;
}

int lancius_projection_apply(const lancius_projection_t* p, const lancius_rat_t* in,
                             lancius_rat_t* out) {
    if (!p || !in || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!p->project || !p->residual || p->n == 0 || p->n > 16) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    if (!rat_array_valid(in, p->n)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    return p->project(p->ctx, in, out, p->n);
}

int lancius_projection_residual(const lancius_projection_t* p, const lancius_rat_t* x) {
    if (!p || !x) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!p->project || !p->residual || p->n == 0 || p->n > 16) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    if (!rat_array_valid(x, p->n)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    return p->residual(p->ctx, x, p->n);
}

int lancius_projection_check_idempotent(const lancius_projection_t* p, lancius_rng_t* rng,
                                        size_t trials, size_t* checked_out) {
    if (!p || !rng) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (p->n == 0 || p->n > 16) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (checked_out) *checked_out = 0;
    lancius_rat_t x[16], y[16], z[16];
    for (size_t t = 0; t < trials; t++) {
        for (size_t i = 0; i < p->n; i++) rng_rat_small(rng, &x[i]);
        if (lancius_projection_apply(p, x, y) != 0) return -1;
        int r = lancius_projection_residual(p, y);
        if (r < 0) return -1;
        if (r != 0) return 0;
        if (lancius_projection_apply(p, y, z) != 0) return -1;
        if (!rat_arrays_eq(y, z, p->n)) return 0;
        if (checked_out) (*checked_out)++;
    }
    return 1;
}

/* =================== 3. basis / support prediction ======================= */

int lancius_hermite_predicates(const lancius_hermite_ctx_t* ctx, int pred[2]) {
    if (!ctx || !pred) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(&ctx->t0) || !rat_ok(&ctx->t1)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    lancius_rat_t sum;
    if (lancius_rat_add(&ctx->t0, &ctx->t1, &sum) != 0) return -1;
    pred[0] = (ctx->t0.num == 0 || ctx->t1.num == 0) ? 1 : 0;
    pred[1] = (sum.num == 0) ? 1 : 0;
    return 0;
}

static int hermite_support_system(const lancius_hermite_ctx_t* ctx, int support,
                                  lancius_rat_t A[4], lancius_rat_t b[2]) {
    lancius_rat_t t0sq, t1sq;
    if (lancius_rat_mul(&ctx->t0, &ctx->t0, &t0sq) != 0) return -1;
    if (lancius_rat_mul(&ctx->t1, &ctx->t1, &t1sq) != 0) return -1;
    if (support == LANCIUS_HERMITE_SUPPORT_T2T) {
        /* unknowns (c2, c1): rows [t^2, t] */
        A[0] = t0sq; A[1] = ctx->t0;
        A[2] = t1sq; A[3] = ctx->t1;
        b[0] = ctx->u; b[1] = ctx->v;
        return 0;
    }
    if (support == LANCIUS_HERMITE_SUPPORT_T2_1) {
        /* unknowns (c2, c0): rows [t^2, 1] */
        A[0] = t0sq; A[1] = lancius_rat_from_i64(1);
        A[2] = t1sq; A[3] = lancius_rat_from_i64(1);
        b[0] = ctx->u; b[1] = ctx->v;
        return 0;
    }
    lancius_set_error(LANCIUS_ERROR_NUMERICAL);
    return -1;
}

int lancius_support_hermite_mask(const lancius_hermite_ctx_t* ctx) {
    if (!ctx) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(&ctx->t0) || !rat_ok(&ctx->t1)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    /* The support mask is structural: it depends only on t0,t1 through the
     * 2x2 basis determinants, never on u,v (so it cannot overflow on u,v).
     * T2T det = t0*t1*(t1-t0); T2_1 det = t0^2-t1^2 = (t0-t1)*(t0+t1). */
    lancius_rat_t sum, diff;
    if (lancius_rat_add(&ctx->t0, &ctx->t1, &sum) != 0) return -1;
    if (lancius_rat_sub(&ctx->t1, &ctx->t0, &diff) != 0) return -1;
    int mask = 0;
    if (ctx->t0.num != 0 && ctx->t1.num != 0 && diff.num != 0)
        mask |= (1 << LANCIUS_HERMITE_SUPPORT_T2T);
    if (diff.num != 0 && sum.num != 0)
        mask |= (1 << LANCIUS_HERMITE_SUPPORT_T2_1);
    return mask;
}

int lancius_support_hermite_solve(const lancius_hermite_ctx_t* ctx, int support,
                                  lancius_rat_t out[3]) {
    if (!ctx || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (support != LANCIUS_HERMITE_SUPPORT_T2T && support != LANCIUS_HERMITE_SUPPORT_T2_1) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    if (!rat_ok(&ctx->t0) || !rat_ok(&ctx->t1) || !rat_ok(&ctx->u) || !rat_ok(&ctx->v)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    lancius_rat_t A[4], b[2], x[2];
    if (hermite_support_system(ctx, support, A, b) != 0) return -1;
    int solved = lancius_rat_solve(2, A, b, x);
    if (solved < 0) return -1;
    if (solved == 0) return 0;
    if (support == LANCIUS_HERMITE_SUPPORT_T2T) {
        out[0] = lancius_rat_from_i64(0);
        out[1] = x[1];
        out[2] = x[0];
    } else {
        out[0] = x[1];
        out[1] = lancius_rat_from_i64(0);
        out[2] = x[0];
    }
    if (poly3_is_zero(out)) return 0;
    lancius_rat_t e0, e1;
    if (lancius_poly_eval(out, 3, &ctx->t0, &e0) != 0) return -1;
    if (lancius_poly_eval(out, 3, &ctx->t1, &e1) != 0) return -1;
    if (lancius_rat_eq(&e0, &ctx->u) != 1) return 0;
    if (lancius_rat_eq(&e1, &ctx->v) != 1) return 0;
    return 1;
}

/* ====================== 4. exact gates / decision tree =================== */

void lancius_gate_tree_free(lancius_gate_tree_t* tree) {
    if (!tree) return;
    free(tree->nodes);
    memset(tree, 0, sizeof(*tree));
    tree->root = -1;
}

static int gate_reserve(lancius_gate_tree_t* t, int need) {
    if (need <= t->cap) return 0;
    int nc = t->cap ? t->cap * 2 : 16;
    while (nc < need) nc *= 2;
    lancius_gate_node_t* nn = (lancius_gate_node_t*)realloc(t->nodes, (size_t)nc * sizeof(*nn));
    if (!nn) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    t->nodes = nn;
    t->cap = nc;
    return 0;
}

static int gate_new_node(lancius_gate_tree_t* t, int pred, int left, int right, int label) {
    if (gate_reserve(t, t->nnodes + 1) != 0) return -1;
    int idx = t->nnodes++;
    t->nodes[idx].pred = pred;
    t->nodes[idx].left = left;
    t->nodes[idx].right = right;
    t->nodes[idx].label = label;
    return idx;
}

static int gate_majority(const int* counts, int nlabels) {
    int best = 0;
    for (int c = 1; c < nlabels; c++) if (counts[c] > counts[best]) best = c;
    return best;
}

static int gate_build(lancius_gate_tree_t* t, const int* X, const int* y,
                      const size_t* idx, size_t n, int nfeat, int depth, int max_depth,
                      int nlabels, int* total, int* cL) {
    memset(total, 0, (size_t)nlabels * sizeof(int));
    for (size_t k = 0; k < n; k++) {
        int lab = y[idx[k]];
        if (lab < 0 || lab >= nlabels) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        total[lab]++;
    }
    if (total[y[idx[0]]] == (int)n) {
        return gate_new_node(t, -1, -1, -1, y[idx[0]]);
    }
    if (depth >= max_depth) {
        return gate_new_node(t, -1, -1, -1, gate_majority(total, nlabels));
    }
    int best_f = -1;
    lancius_i128 best_num = 0, best_den = 1;
    for (int f = 0; f < nfeat; f++) {
        size_t nL = 0;
        memset(cL, 0, (size_t)nlabels * sizeof(int));
        for (size_t k = 0; k < n; k++) {
            if (X[idx[k] * (size_t)nfeat + (size_t)f]) {
                nL++;
                cL[y[idx[k]]]++;
            }
        }
        size_t nR = n - nL;
        if (nL == 0 || nR == 0) continue;
        lancius_i128 gL_num = (lancius_i128)nL * (lancius_i128)nL;
        lancius_i128 gR_num = (lancius_i128)nR * (lancius_i128)nR;
        for (int c = 0; c < nlabels; c++) {
            gL_num -= (lancius_i128)cL[c] * cL[c];
            lancius_i128 rc = total[c] - cL[c];
            gR_num -= rc * rc;
        }
        lancius_i128 num = gL_num * (lancius_i128)nR + gR_num * (lancius_i128)nL;
        lancius_i128 den = (lancius_i128)nL * (lancius_i128)nR;
        if (best_f < 0 || num * best_den < best_num * den) {
            best_f = f; best_num = num; best_den = den;
        }
    }
    if (best_f < 0) {
        return gate_new_node(t, -1, -1, -1, gate_majority(total, nlabels));
    }
    /* Each recursion owns its partitions; sharing scratch arrays would let
     * the left subtree clobber the parent's right partition. */
    size_t* lidx = (size_t*)malloc(n * sizeof(size_t));
    size_t* ridx = (size_t*)malloc(n * sizeof(size_t));
    if (!lidx || !ridx) {
        free(lidx); free(ridx);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return -1;
    }
    size_t kl = 0, kr = 0;
    for (size_t k = 0; k < n; k++) {
        if (X[idx[k] * (size_t)nfeat + (size_t)best_f]) ridx[kr++] = idx[k];
        else lidx[kl++] = idx[k];
    }
    int left = gate_build(t, X, y, lidx, kl, nfeat, depth + 1, max_depth, nlabels,
                          total, cL);
    int right = (left < 0) ? -1 :
                gate_build(t, X, y, ridx, kr, nfeat, depth + 1, max_depth, nlabels,
                           total, cL);
    free(lidx);
    free(ridx);
    if (left < 0 || right < 0) return -1;
    return gate_new_node(t, best_f, left, right, -1);
}

int lancius_gate_fit(lancius_gate_tree_t* tree, const int* X, const int* y,
                     size_t nsamples, int nfeat, int max_depth) {
    if (!tree) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    lancius_gate_tree_free(tree);
    if (!X || !y) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (nsamples == 0 || nfeat <= 0 || nfeat > 64 || max_depth <= 0 || max_depth > 12 ||
        nsamples > 100000u) {
        lancius_set_error(LANCIUS_ERROR_LIMIT);
        return -1;
    }
    int maxlab = 0;
    for (size_t i = 0; i < nsamples; i++) {
        if (y[i] < 0) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (y[i] > maxlab) maxlab = y[i];
    }
    if (maxlab >= 1024) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    for (size_t i = 0; i < nsamples * (size_t)nfeat; i++) {
        if (X[i] != 0 && X[i] != 1) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    }
    int nlabels = maxlab + 1;
    int* total = (int*)calloc((size_t)nlabels, sizeof(int));
    int* cL = (int*)calloc((size_t)nlabels, sizeof(int));
    size_t* idx = (size_t*)malloc(nsamples * sizeof(size_t));
    if (!total || !cL || !idx) {
        free(total); free(cL); free(idx);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return -1;
    }
    for (size_t i = 0; i < nsamples; i++) idx[i] = i;
    int root = gate_build(tree, X, y, idx, nsamples, nfeat, 0, max_depth, nlabels,
                          total, cL);
    free(total); free(cL); free(idx);
    if (root < 0) { lancius_gate_tree_free(tree); return -1; }
    tree->root = root;
    tree->max_depth = max_depth;
    tree->nfeat = nfeat;
    return 0;
}

int lancius_gate_eval(const lancius_gate_tree_t* tree, const int* pred_values) {
    if (!tree || !pred_values) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (tree->nnodes <= 0 || tree->root < 0 || tree->root >= tree->nnodes) {
        lancius_set_error(LANCIUS_ERROR_INVALID_HANDLE);
        return -1;
    }
    int cur = tree->root;
    for (int steps = 0; steps <= tree->nnodes; steps++) {
        const lancius_gate_node_t* nd = &tree->nodes[cur];
        if (nd->pred < 0) return nd->label;
        if (nd->pred >= tree->nfeat) {
            lancius_set_error(LANCIUS_ERROR_NUMERICAL);
            return -1;
        }
        int pv = pred_values[nd->pred];
        if (pv != 0 && pv != 1) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        cur = pv ? nd->right : nd->left;
        if (cur < 0 || cur >= tree->nnodes) {
            lancius_set_error(LANCIUS_ERROR_INTERNAL);
            return -1;
        }
    }
    lancius_set_error(LANCIUS_ERROR_INTERNAL);
    return -1;
}

static int gate_node_depth(const lancius_gate_tree_t* tree, int cur, int guard) {
    if (cur < 0 || cur >= tree->nnodes || guard > tree->nnodes) return -1;
    const lancius_gate_node_t* nd = &tree->nodes[cur];
    if (nd->pred < 0) return 0;
    int dl = gate_node_depth(tree, nd->left, guard + 1);
    int dr = gate_node_depth(tree, nd->right, guard + 1);
    if (dl < 0 || dr < 0) return -1;
    return 1 + (dl > dr ? dl : dr);
}

int lancius_gate_depth(const lancius_gate_tree_t* tree) {
    if (!tree) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (tree->nnodes <= 0 || tree->root < 0) { lancius_set_error(LANCIUS_ERROR_INVALID_HANDLE); return -1; }
    int d = gate_node_depth(tree, tree->root, 0);
    if (d < 0) lancius_set_error(LANCIUS_ERROR_INTERNAL);
    return d;
}

/* ---- quadratic exact gates and certificates ---- */

static int quad_disc(const lancius_rat_t* a, const lancius_rat_t* b, const lancius_rat_t* c,
                     lancius_rat_t* D) {
    lancius_rat_t b2, ac, four, ac4;
    if (lancius_rat_mul(b, b, &b2) != 0) return -1;
    if (lancius_rat_mul(a, c, &ac) != 0) return -1;
    four = lancius_rat_from_i64(4);
    if (lancius_rat_mul(&four, &ac, &ac4) != 0) return -1;
    return lancius_rat_sub(&b2, &ac4, D);
}

int lancius_quad_case(const lancius_rat_t* a, const lancius_rat_t* b, const lancius_rat_t* c) {
    if (!a || !b || !c) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(a) || !rat_ok(b) || !rat_ok(c)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    if (a->num == 0) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    lancius_rat_t D;
    if (quad_disc(a, b, c, &D) != 0) return -1;
    if (D.num < 0) return 3;
    if (D.num == 0) return 1;
    int sq = lancius_rat_is_square(&D);
    if (sq < 0) return -1;
    return sq ? 0 : 2;
}

int lancius_quad_predicates(const lancius_rat_t* a, const lancius_rat_t* b,
                            const lancius_rat_t* c, int pred[3]) {
    if (!a || !b || !c || !pred) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(a) || !rat_ok(b) || !rat_ok(c)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    if (a->num == 0) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    lancius_rat_t D;
    if (quad_disc(a, b, c, &D) != 0) return -1;
    pred[0] = D.num < 0 ? 1 : 0;
    pred[1] = D.num == 0 ? 1 : 0;
    if (D.num > 0) {
        int sq = lancius_rat_is_square(&D);
        if (sq < 0) return -1;
        pred[2] = sq ? 1 : 0;
    } else {
        pred[2] = 0;
    }
    return 0;
}

int lancius_quad_solve(const lancius_rat_t* a, const lancius_rat_t* b, const lancius_rat_t* c,
                       int* case_out, lancius_rat_t* cert1, lancius_rat_t* cert2) {
    if (!a || !b || !c || !case_out || !cert1 || !cert2) {
        lancius_set_error(LANCIUS_ERROR_NULL_PTR);
        return -1;
    }
    int cs = lancius_quad_case(a, b, c);
    if (cs < 0) return -1;
    lancius_rat_t D;
    if (quad_disc(a, b, c, &D) != 0) return -1;
    lancius_rat_t zero = lancius_rat_from_i64(0);
    *cert2 = zero;
    if (cs == 0) {
        lancius_rat_t s, negb, twoa, x1, x2;
        if (lancius_rat_sqrt(&D, &s) != 0) return -1;
        if (lancius_rat_neg(b, &negb) != 0) return -1;
        if (lancius_rat_add(a, a, &twoa) != 0) return -1;
        if (lancius_rat_sub(&negb, &s, &x1) != 0) return -1;
        if (lancius_rat_add(&negb, &s, &x2) != 0) return -1;
        if (lancius_rat_div(&x1, &twoa, &x1) != 0) return -1;
        if (lancius_rat_div(&x2, &twoa, &x2) != 0) return -1;
        if (lancius_rat_cmp(&x1, &x2) > 0) {
            lancius_rat_t tmp = x1; x1 = x2; x2 = tmp;
        }
        *cert1 = x1;
        *cert2 = x2;
    } else if (cs == 1) {
        lancius_rat_t negb, twoa;
        if (lancius_rat_neg(b, &negb) != 0) return -1;
        if (lancius_rat_add(a, a, &twoa) != 0) return -1;
        if (lancius_rat_div(&negb, &twoa, cert1) != 0) return -1;
    } else if (cs == 2) {
        /* floor(sqrt(D)) = isqrt(floor(D)) for D = num/den > 0. */
        uint64_t fl = (uint64_t)(D.num / D.den);
        uint64_t w = isqrt_u64(fl);
        *cert1 = lancius_rat_from_i64((int64_t)w);
    } else {
        *cert1 = D;
    }
    *case_out = cs;
    return 0;
}

int lancius_quad_check_cert(const lancius_rat_t* a, const lancius_rat_t* b,
                            const lancius_rat_t* c, int case_label,
                            const lancius_rat_t* cert1, const lancius_rat_t* cert2) {
    if (!a || !b || !c || !cert1) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(a) || !rat_ok(b) || !rat_ok(c) || !rat_ok(cert1)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    int cs = lancius_quad_case(a, b, c);
    if (cs < 0) return -1;
    if (cs != case_label) return 0;
    lancius_rat_t D;
    if (quad_disc(a, b, c, &D) != 0) return -1;
    if (cs == 0) {
        if (!cert2) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
        if (!rat_ok(cert2)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        if (lancius_rat_cmp(cert1, cert2) == 0) return 0;
        lancius_rat_t roots[2] = { *cert1, *cert2 };
        for (int i = 0; i < 2; i++) {
            lancius_rat_t r2, br, ar2, ar2br, val;
            if (lancius_rat_mul(&roots[i], &roots[i], &r2) != 0) return -1;
            if (lancius_rat_mul(a, &r2, &ar2) != 0) return -1;
            if (lancius_rat_mul(b, &roots[i], &br) != 0) return -1;
            if (lancius_rat_add(&ar2, &br, &ar2br) != 0) return -1;
            if (lancius_rat_add(&ar2br, c, &val) != 0) return -1;
            if (val.num != 0) return 0;
        }
        return 1;
    }
    if (cs == 1) {
        lancius_rat_t r2, br, ar2, ar2br, val;
        if (lancius_rat_mul(cert1, cert1, &r2) != 0) return -1;
        if (lancius_rat_mul(a, &r2, &ar2) != 0) return -1;
        if (lancius_rat_mul(b, cert1, &br) != 0) return -1;
        if (lancius_rat_add(&ar2, &br, &ar2br) != 0) return -1;
        if (lancius_rat_add(&ar2br, c, &val) != 0) return -1;
        return val.num == 0 ? 1 : 0;
    }
    if (cs == 2) {
        if (cert1->den != 1 || cert1->num < 0) return 0;
        lancius_u128 w = (lancius_u128)(uint64_t)cert1->num;
        lancius_u128 wp1 = w + 1u;
        lancius_i128 den = (lancius_i128)D.den;
        lancius_i128 lo = (lancius_i128)(w * w * (lancius_u128)den);
        lancius_i128 hi = (lancius_i128)(wp1 * wp1 * (lancius_u128)den);
        if (!(lo <= (lancius_i128)D.num && (lancius_i128)D.num < hi)) return 0;
        return 1;
    }
    if (cs == 3) {
        return lancius_rat_eq(cert1, &D) == 1 && D.num < 0 ? 1 : 0;
    }
    return 0;
}

/* ============================ 5. orbit space ============================= */

int lancius_quad_canonical(const lancius_rat_t p[3], lancius_rat_t canon[3]) {
    if (!p || !canon) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_array_valid(p, 3)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (p[0].num == 0) return 1;
    lancius_rat_t B, C;
    if (lancius_rat_div(&p[1], &p[0], &B) != 0) return -1;
    if (lancius_rat_div(&p[2], &p[0], &C) != 0) return -1;
    canon[0] = lancius_rat_from_i64(1);
    canon[1] = B;
    canon[2] = C;
    return 0;
}

int lancius_quad_section(const lancius_rat_t canon[3], const lancius_rat_t* z,
                         lancius_rat_t out[3]) {
    if (!canon || !z || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_array_valid(canon, 3) || !rat_ok(z)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    if (z->num == 0) return 1;
    if (canon[0].num == 0) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    for (int i = 0; i < 3; i++) {
        if (lancius_rat_mul(&canon[i], z, &out[i]) != 0) return -1;
    }
    return 0;
}

int lancius_quad_same_orbit(const lancius_rat_t p[3], const lancius_rat_t q[3]) {
    if (!p || !q) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_array_valid(p, 3) || !rat_array_valid(q, 3)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    if (p[0].num == 0 || q[0].num == 0) return 0;
    lancius_rat_t cp[3], cq[3];
    if (lancius_quad_canonical(p, cp) != 0) return -1;
    if (lancius_quad_canonical(q, cq) != 0) return -1;
    return rat_arrays_eq(cp, cq, 3) ? 1 : 0;
}

int lancius_mat2_invariants(const lancius_rat_t m[4], lancius_mat_invariants_t* inv) {
    if (!m || !inv) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_array_valid(m, 4)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    lancius_rat_t det;
    if (lancius_rat_add(&m[0], &m[3], &inv->T) != 0) return -1;
    if (mat2_det(m, &det) != 0) return -1;
    inv->D = det;
    inv->is_scalar = (m[1].num == 0 && m[2].num == 0 &&
                      lancius_rat_eq(&m[0], &m[3]) == 1) ? 1 : 0;
    return 0;
}

int lancius_mat2_canonical(const lancius_rat_t m[4], lancius_rat_t canon[4]) {
    if (!m || !canon) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    lancius_mat_invariants_t inv;
    if (lancius_mat2_invariants(m, &inv) != 0) return -1;
    if (inv.is_scalar) {
        canon[0] = m[0];
        canon[1] = lancius_rat_from_i64(0);
        canon[2] = lancius_rat_from_i64(0);
        canon[3] = m[0];
        return 0;
    }
    return lancius_mat2_companion(&inv.T, &inv.D, canon);
}

int lancius_mat2_same_orbit(const lancius_rat_t m[4], const lancius_rat_t n[4]) {
    if (!m || !n) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_array_valid(m, 4) || !rat_array_valid(n, 4)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    lancius_rat_t cm[4], cn[4];
    if (lancius_mat2_canonical(m, cm) != 0) return -1;
    if (lancius_mat2_canonical(n, cn) != 0) return -1;
    return rat_arrays_eq(cm, cn, 4) ? 1 : 0;
}

int lancius_mat2_conjugate(const lancius_rat_t P[4], const lancius_rat_t M[4],
                           lancius_rat_t out[4]) {
    if (!P || !M || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_array_valid(P, 4) || !rat_array_valid(M, 4)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    lancius_rat_t inv[4], det, PM[4];
    int singular = 0;
    if (mat2_inverse(P, inv, &det, &singular) != 0) return -1;
    if (singular) return 1;
    if (mat2_mul(P, M, PM) != 0) return -1;
    if (mat2_mul(PM, inv, out) != 0) return -1;
    return 0;
}

int lancius_mat2_orbit_section(const lancius_rat_t canon[4], const lancius_rat_t z[4],
                               lancius_rat_t out[4]) {
    if (!canon || !z || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    return lancius_mat2_conjugate(z, canon, out);
}

int lancius_mat2_conjugator(const lancius_rat_t m[4], lancius_rat_t P[4],
                            int* is_scalar_out) {
    if (!m || !P || !is_scalar_out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_array_valid(m, 4)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    lancius_mat_invariants_t inv;
    if (lancius_mat2_invariants(m, &inv) != 0) return -1;
    if (inv.is_scalar) {
        P[0] = lancius_rat_from_i64(1); P[1] = lancius_rat_from_i64(0);
        P[2] = lancius_rat_from_i64(0); P[3] = lancius_rat_from_i64(1);
        *is_scalar_out = 1;
        return 1;
    }
    *is_scalar_out = 0;
    lancius_rat_t vecs[3][2] = {
        { lancius_rat_from_i64(1), lancius_rat_from_i64(0) },
        { lancius_rat_from_i64(0), lancius_rat_from_i64(1) },
        { lancius_rat_from_i64(1), lancius_rat_from_i64(1) }
    };
    for (int k = 0; k < 3; k++) {
        lancius_rat_t v0 = vecs[k][0], v1 = vecs[k][1];
        lancius_rat_t p10, p11, tmp;
        if (lancius_rat_mul(&m[0], &v0, &p10) != 0) return -1;
        if (lancius_rat_mul(&m[1], &v1, &tmp) != 0) return -1;
        if (lancius_rat_add(&p10, &tmp, &p10) != 0) return -1;
        if (lancius_rat_mul(&m[2], &v0, &p11) != 0) return -1;
        if (lancius_rat_mul(&m[3], &v1, &tmp) != 0) return -1;
        if (lancius_rat_add(&p11, &tmp, &p11) != 0) return -1;
        /* P = [v, M v] satisfies M P = P C, so P^-1 M P = C. */
        lancius_rat_t cand[4] = { v0, p10, v1, p11 };
        lancius_rat_t det;
        if (mat2_det(cand, &det) != 0) return -1;
        if (det.num != 0) {
            mat_copy(P, cand);
            return 1;
        }
    }
    return 0;
}

/* ================== 6. exact residual dense-reward games ================= */

static int g3_penalty(void* vctx, const lancius_rat_t* s);
static int g3_apply(void* vctx, const lancius_rat_t* state, int move, lancius_rat_t* next);
static int g4_penalty(void* vctx, const lancius_rat_t* s);
static int g4_apply(void* vctx, const lancius_rat_t* state, int move, lancius_rat_t* next);

int lancius_game_init_g3(lancius_exact_game_t* game, lancius_g3_game_ctx_t* ctx,
                         const lancius_rat_t* t0, const lancius_rat_t* u,
                         const lancius_rat_t* v, int distinct) {
    if (!game || !ctx || !t0 || !u || !v) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(t0) || !rat_ok(u) || !rat_ok(v)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    memset(game, 0, sizeof(*game));
    ctx->t0 = *t0; ctx->u = *u; ctx->v = *v; ctx->distinct = distinct ? 1 : 0;
    game->name = "g3_poly_value";
    game->nstate = 6;
    game->nmoves = LANCIUS_G3_NMOVES;
    game->ctx = ctx;
    game->apply = g3_apply;
    game->penalty = g3_penalty;
    return 0;
}

int lancius_game_init_g4(lancius_exact_game_t* game, lancius_g4_game_ctx_t* ctx,
                         const lancius_rat_t* T, const lancius_rat_t* D) {
    if (!game || !ctx || !T || !D) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(T) || !rat_ok(D)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    memset(game, 0, sizeof(*game));
    ctx->T = *T; ctx->D = *D;
    game->name = "g4_matrix_spectrum";
    game->nstate = 4;
    game->nmoves = LANCIUS_G4_NMOVES;
    game->ctx = ctx;
    game->apply = g4_apply;
    game->penalty = g4_penalty;
    return 0;
}

static int g3_prop_bad(const lancius_g3_game_ctx_t* ctx, const lancius_rat_t p[3],
                       const lancius_rat_t q[3]) {
    if (!ctx->distinct) return 0;
    int dp = poly_deg3(p), dq = poly_deg3(q);
    if (dp < 0 || dq < 0 || dp != dq) return 0;
    lancius_rat_t lam;
    if (lancius_rat_div(&q[dp], &p[dp], &lam) != 0) return -1;
    for (int i = 0; i < 3; i++) {
        lancius_rat_t rhs;
        if (lancius_rat_mul(&lam, &p[i], &rhs) != 0) return -1;
        if (lancius_rat_eq(&q[i], &rhs) != 1) return 0;
    }
    return 1;
}

static int g3_penalty(void* vctx, const lancius_rat_t* s) {
    lancius_g3_game_ctx_t* ctx = (lancius_g3_game_ctx_t*)vctx;
    if (!ctx || !s) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_array_valid(s, 6) || !rat_ok(&ctx->t0) || !rat_ok(&ctx->u) || !rat_ok(&ctx->v)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    const lancius_rat_t* p = s;
    const lancius_rat_t* q = s + 3;
    lancius_rat_t e0, e1;
    if (lancius_poly_eval(p, 3, &ctx->t0, &e0) != 0) return -1;
    if (lancius_poly_eval(q, 3, &ctx->t0, &e1) != 0) return -1;
    int bad = 0;
    if (lancius_rat_eq(&e0, &ctx->u) != 1) bad++;
    if (lancius_rat_eq(&e1, &ctx->v) != 1) bad++;
    if (poly3_is_zero(p)) bad++;
    if (poly3_is_zero(q)) bad++;
    int prop = g3_prop_bad(ctx, p, q);
    if (prop < 0) return -1;
    bad += prop;
    return bad;
}

static int g3_apply(void* vctx, const lancius_rat_t* state, int move, lancius_rat_t* next) {
    lancius_g3_game_ctx_t* ctx = (lancius_g3_game_ctx_t*)vctx;
    if (!ctx || !state || !next) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_array_valid(state, 6) || !rat_ok(&ctx->t0) || !rat_ok(&ctx->u) || !rat_ok(&ctx->v)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    lancius_rat_t p[3], q[3];
    memcpy(p, state, 3 * sizeof(lancius_rat_t));
    memcpy(q, state + 3, 3 * sizeof(lancius_rat_t));
    if (move == LANCIUS_G3_MOVE_FIX_VALUES) {
        lancius_rat_t e0, e1, r0, r1;
        if (lancius_poly_eval(p, 3, &ctx->t0, &e0) != 0) return -1;
        if (lancius_poly_eval(q, 3, &ctx->t0, &e1) != 0) return -1;
        if (lancius_rat_sub(&e0, &ctx->u, &r0) != 0) return -1;
        if (lancius_rat_sub(&e1, &ctx->v, &r1) != 0) return -1;
        if (r0.num == 0 && r1.num == 0) return 0; /* already exact: no-op */
        if (lancius_rat_sub(&p[0], &r0, &p[0]) != 0) return -1;
        if (lancius_rat_sub(&q[0], &r1, &q[0]) != 0) return -1;
    } else if (move == LANCIUS_G3_MOVE_FIX_ZERO) {
        int changed = 0;
        if (poly3_is_zero(p)) {
            lancius_rat_t d;
            if (lancius_rat_sub(&ctx->u, &ctx->t0, &d) != 0) return -1;
            p[0] = d; p[1] = lancius_rat_from_i64(1); p[2] = lancius_rat_from_i64(0);
            changed = 1;
        }
        if (poly3_is_zero(q)) {
            lancius_rat_t d;
            if (lancius_rat_sub(&ctx->v, &ctx->t0, &d) != 0) return -1;
            q[0] = d; q[1] = lancius_rat_from_i64(1); q[2] = lancius_rat_from_i64(0);
            changed = 1;
        }
        if (!changed) return 0;
    } else if (move == LANCIUS_G3_MOVE_BREAK_PROP1 || move == LANCIUS_G3_MOVE_BREAK_PROP2) {
        int prop = g3_prop_bad(ctx, p, q);
        if (prop < 0) return -1;
        if (prop == 0) return 0;
        if (move == LANCIUS_G3_MOVE_BREAK_PROP1) {
            if (lancius_rat_sub(&q[0], &ctx->t0, &q[0]) != 0) return -1;
            if (lancius_rat_add(&q[1], &(lancius_rat_t){1, 1}, &q[1]) != 0) return -1;
        } else {
            lancius_rat_t t0sq, one;
            if (lancius_rat_mul(&ctx->t0, &ctx->t0, &t0sq) != 0) return -1;
            if (lancius_rat_sub(&q[0], &t0sq, &q[0]) != 0) return -1;
            one = lancius_rat_from_i64(1);
            if (lancius_rat_add(&q[2], &one, &q[2]) != 0) return -1;
        }
    } else {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    memcpy(next, p, 3 * sizeof(lancius_rat_t));
    memcpy(next + 3, q, 3 * sizeof(lancius_rat_t));
    return 1;
}

static int g4_penalty(void* vctx, const lancius_rat_t* s) {
    lancius_g4_game_ctx_t* ctx = (lancius_g4_game_ctx_t*)vctx;
    if (!ctx || !s) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_array_valid(s, 4) || !rat_ok(&ctx->T) || !rat_ok(&ctx->D)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    return mat_spectrum_badness(&ctx->T, &ctx->D, s);
}

static int g4_apply(void* vctx, const lancius_rat_t* state, int move, lancius_rat_t* next) {
    lancius_g4_game_ctx_t* ctx = (lancius_g4_game_ctx_t*)vctx;
    if (!ctx || !state || !next) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_array_valid(state, 4) || !rat_ok(&ctx->T) || !rat_ok(&ctx->D)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    lancius_rat_t s[4];
    mat_copy(s, state);
    if (move == LANCIUS_G4_MOVE_FIX_TRACE) {
        lancius_rat_t tr, rT;
        if (lancius_rat_add(&s[0], &s[3], &tr) != 0) return -1;
        if (lancius_rat_sub(&tr, &ctx->T, &rT) != 0) return -1;
        if (rT.num == 0) return 0;
        if (lancius_rat_sub(&s[3], &rT, &s[3]) != 0) return -1;
    } else if (move == LANCIUS_G4_MOVE_FIX_DET) {
        if (mat2_fix_det(&ctx->T, &ctx->D, s) != 0) return -1;
        if (rat_arrays_eq(s, state, 4)) return 0;
    } else if (move == LANCIUS_G4_MOVE_ENSURE_NONZERO) {
        int changed = 0;
        if (s[1].num == 0) { s[1] = lancius_rat_from_i64(1); changed = 1; }
        if (s[2].num == 0) { s[2] = lancius_rat_from_i64(1); changed = 1; }
        if (!changed) return 0;
    } else {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    mat_copy(next, s);
    return 1;
}

static int game_common_check(const lancius_exact_game_t* game) {
    if (!game) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!game->apply || !game->penalty || game->nstate == 0 || game->nstate > 16 ||
        game->nmoves <= 0 || game->nmoves > 16) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    return 0;
}

int lancius_game_accept(const lancius_exact_game_t* game, const lancius_rat_t* state) {
    if (game_common_check(game) != 0) return -1;
    if (!state) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_array_valid(state, game->nstate)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    int p = game->penalty(game->ctx, state);
    if (p < 0) return -1;
    return p == 0 ? 1 : 0;
}

int lancius_game_reward(const lancius_exact_game_t* game, const lancius_rat_t* state,
                        int move, lancius_rat_t* next, double* reward_out) {
    if (game_common_check(game) != 0) return -1;
    if (!state || !next || !reward_out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_array_valid(state, game->nstate)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    if (move < 0 || move >= game->nmoves) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    int p0 = game->penalty(game->ctx, state);
    if (p0 < 0) return -1;
    lancius_rat_t tmp[16];
    int applied = game->apply(game->ctx, state, move, tmp);
    if (applied < 0) return -1;
    if (applied == 0) return 0;
    if (!rat_array_valid(tmp, game->nstate)) {
        lancius_set_error(LANCIUS_ERROR_INTERNAL);
        return -1;
    }
    int p1 = game->penalty(game->ctx, tmp);
    if (p1 < 0) return -1;
    memcpy(next, tmp, game->nstate * sizeof(lancius_rat_t));
    *reward_out = (double)((long long)p0 - (long long)p1);
    return 1;
}

int lancius_game_expert_move(const lancius_exact_game_t* game, const lancius_rat_t* state,
                             int* move_out, double* reward_out) {
    if (game_common_check(game) != 0) return -1;
    if (!state || !move_out || !reward_out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_array_valid(state, game->nstate)) {
        lancius_set_error(LANCIUS_ERROR_NUMERICAL);
        return -1;
    }
    int p0 = game->penalty(game->ctx, state);
    if (p0 < 0) return -1;
    if (p0 == 0) return 0;
    int best_m = -1;
    double best_r = 0.0;
    lancius_rat_t next[16];
    for (int m = 0; m < game->nmoves; m++) {
        int applied = game->apply(game->ctx, state, m, next);
        if (applied < 0) return -1;
        if (applied == 0) continue;
        int p1 = game->penalty(game->ctx, next);
        if (p1 < 0) return -1;
        double r = (double)((long long)p0 - (long long)p1);
        if (p1 < p0 && (best_m < 0 || r > best_r)) { best_m = m; best_r = r; }
    }
    if (best_m < 0) return 0;
    *move_out = best_m;
    *reward_out = best_r;
    return 1;
}

/* ========================= 7. unique normal form ========================= */

int lancius_roots_normalize(const lancius_rat_t* r1, const lancius_rat_t* r2,
                            lancius_rat_t out[2]) {
    if (!r1 || !r2 || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(r1) || !rat_ok(r2)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (lancius_rat_cmp(r1, r2) <= 0) {
        out[0] = *r1; out[1] = *r2;
    } else {
        out[0] = *r2; out[1] = *r1;
    }
    return 0;
}

int lancius_quad_from_roots(const lancius_rat_t* r1, const lancius_rat_t* r2,
                            lancius_rat_t out[3]) {
    if (!r1 || !r2 || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(r1) || !rat_ok(r2)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    lancius_rat_t negsum, prod;
    if (quad_roots_negsum_prod(r1, r2, &negsum, &prod) != 0) return -1;
    out[0] = lancius_rat_from_i64(1);
    out[1] = negsum;
    out[2] = prod;
    return 0;
}

static uint64_t cantor_pair_u64(uint64_t a, uint64_t b, int* ok) {
    *ok = 0;
    lancius_u128 s = (lancius_u128)a + (lancius_u128)b;
    /* s*(s+1) would overflow u128 for s up to 2^65; guard before the
     * multiply. Any s above 1e10 already puts the pair code above u64. */
    if (s > (lancius_u128)10000000000ULL) return 0;
    lancius_u128 v = (s * (s + 1u)) / 2u + (lancius_u128)b;
    if (v > (lancius_u128)UINT64_MAX) return 0;
    *ok = 1;
    return (uint64_t)v;
}

static void cantor_unpair_u64(uint64_t z, uint64_t* a, uint64_t* b) {
    uint64_t lo = 0, hi = 0x1FFFFFFFFULL;
    while (lo < hi) {
        uint64_t mid = lo + (hi - lo + 1u) / 2u;
        if ((lancius_u128)mid * (mid + 1u) / 2u <= (lancius_u128)z) lo = mid;
        else hi = mid - 1u;
    }
    lancius_u128 base = (lancius_u128)lo * (lo + 1u) / 2u;
    *b = (uint64_t)((lancius_u128)z - base);
    *a = lo - *b;
}

int lancius_rat_encode(const lancius_rat_t* r, uint64_t* out) {
    if (!r || !out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (!rat_ok(r)) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    if (r->num == INT64_MIN) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
    uint64_t zz;
    if (r->num >= 0) zz = 2u * (uint64_t)r->num;
    else zz = 2u * (uint64_t)(-(r->num + 1)) + 1u;
    uint64_t den = (uint64_t)r->den - 1u;
    int ok = 0;
    uint64_t code = cantor_pair_u64(zz, den, &ok);
    if (!ok) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
    *out = code;
    return 0;
}

int lancius_rat_decode(uint64_t code, lancius_rat_t* out) {
    if (!out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    uint64_t a, b;
    cantor_unpair_u64(code, &a, &b);
    lancius_i128 num;
    if ((a & 1u) == 0u) {
        num = (lancius_i128)(a / 2u);
    } else {
        lancius_u128 k = ((lancius_u128)a + 1u) / 2u;
        if (k > (lancius_u128)INT64_MAX) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
        num = -(lancius_i128)k;
    }
    if (b > (uint64_t)INT64_MAX - 1u) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
    lancius_u128 den = (lancius_u128)b + 1u;
    if (den > (lancius_u128)INT64_MAX) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
    return rat_set128(num, (lancius_i128)den, out);
}

int lancius_roots_rank(const lancius_rat_t* r1, const lancius_rat_t* r2, int64_t* rank_out) {
    if (!r1 || !r2 || !rank_out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    lancius_rat_t nr[2];
    if (lancius_roots_normalize(r1, r2, nr) != 0) return -1;
    uint64_t e1, e2;
    if (lancius_rat_encode(&nr[0], &e1) != 0) return -1;
    if (lancius_rat_encode(&nr[1], &e2) != 0) return -1;
    int ok = 0;
    uint64_t code = cantor_pair_u64(e1, e2, &ok);
    if (!ok || code > (uint64_t)INT64_MAX) {
        lancius_set_error(LANCIUS_ERROR_OVERFLOW);
        return -1;
    }
    *rank_out = (int64_t)code;
    return 0;
}

int lancius_roots_unrank(int64_t rank, lancius_rat_t out[2]) {
    if (!out) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (rank < 0) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
    uint64_t e1, e2;
    cantor_unpair_u64((uint64_t)rank, &e1, &e2);
    lancius_rat_t r1, r2;
    if (lancius_rat_decode(e1, &r1) != 0) return -1;
    if (lancius_rat_decode(e2, &r2) != 0) return -1;
    return lancius_roots_normalize(&r1, &r2, out);
}
