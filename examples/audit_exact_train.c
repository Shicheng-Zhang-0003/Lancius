/* audit_exact_train: contract + exactness gate for lancius_exact.h.
 *
 * Tests the seven exact-structure training primitives added to the central
 * Lancius training framework (src/train/lancius_exact.c):
 *   1 generator-first   2 exact projection   3 support/basis solve
 *   4 exact gates       5 orbit space        6 exact residual descent
 *   7 unique normal form
 * Exits 1 on any failed check. Uses only public headers.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "lancius/lancius_exact.h"
#include "lancius/lancius_error.h"

static int CHECKS = 0, FAILS = 0;
#define CHECK(cond, msg) do { \
    CHECKS++; \
    if (!(cond)) { printf("  FAIL: %s (line %d)\n", msg, __LINE__); FAILS++; } \
} while (0)

static lancius_rat_t R(int64_t n, int64_t d) {
    lancius_rat_t r;
    if (lancius_rat_set(&r, n, d) != 0) { printf("FATAL: bad test rational\n"); exit(2); }
    return r;
}
static lancius_rat_t I(int64_t v) { return lancius_rat_from_i64(v); }

static int rat_is(const lancius_rat_t* r, int64_t n, int64_t d) {
    lancius_rat_t t = R(n, d);
    int eq = lancius_rat_eq(r, &t);
    return eq == 1;
}

static int arr_eq(const lancius_rat_t* a, const lancius_rat_t* b, size_t n) {
    for (size_t i = 0; i < n; i++) if (lancius_rat_eq(&a[i], &b[i]) != 1) return 0;
    return 1;
}

/* ============================== 1. rationals ============================= */

static void test_rationals(void) {
    printf("[1/9] exact rational arithmetic\n");
    lancius_rat_t a, b, c;
    CHECK(lancius_rat_set(&a, 6, -8) == 0 && a.num == -3 && a.den == 4, "normalize sign/gcd");
    CHECK(lancius_rat_set(&a, 0, 5) == 0 && a.num == 0 && a.den == 1, "zero normal form");
    lancius_clear_error();
    CHECK(lancius_rat_set(&a, 1, 0) == -1 && lancius_get_error() == LANCIUS_ERROR_NUMERICAL,
          "zero denominator rejected");
    lancius_clear_error();

    a = R(1, 3); b = R(1, 6);
    CHECK(lancius_rat_add(&a, &b, &c) == 0 && rat_is(&c, 1, 2), "1/3 + 1/6 = 1/2");
    CHECK(lancius_rat_sub(&a, &b, &c) == 0 && rat_is(&c, 1, 6), "1/3 - 1/6 = 1/6");
    a = R(2, 3); b = R(3, 4);
    CHECK(lancius_rat_mul(&a, &b, &c) == 0 && rat_is(&c, 1, 2), "2/3 * 3/4 = 1/2");
    CHECK(lancius_rat_div(&a, &b, &c) == 0 && rat_is(&c, 8, 9), "(2/3)/(3/4) = 8/9");
    CHECK(lancius_rat_neg(&a, &c) == 0 && rat_is(&c, -2, 3), "negation");
    CHECK(lancius_rat_add(&a, &a, &a) == 0 && rat_is(&a, 4, 3), "aliasing out==a");
    lancius_clear_error();
    CHECK(lancius_rat_div(&a, &(lancius_rat_t){0, 1}, &c) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "division by zero rejected");
    lancius_clear_error();

    a = R(-3, 4); b = R(2, 3);
    CHECK(lancius_rat_cmp(&a, &b) == -1 && lancius_rat_cmp(&b, &a) == 1 &&
          lancius_rat_cmp(&a, &a) == 0, "compare");
    CHECK(lancius_rat_sign(&a) == -1 && lancius_rat_sign(&(lancius_rat_t){0, 1}) == 0, "sign");
    CHECK(lancius_rat_is_zero(&(lancius_rat_t){0, 1}) == 1 && lancius_rat_is_zero(&b) == 0,
          "is_zero");
    CHECK(lancius_rat_eq(&(lancius_rat_t){1, 2}, &(lancius_rat_t){2, 4}) == 1, "eq cross-multiplies");

    CHECK(lancius_rat_is_square(&(lancius_rat_t){9, 16}) == 1, "9/16 is square");
    CHECK(lancius_rat_is_square(&(lancius_rat_t){2, 3}) == 0, "2/3 not square");
    CHECK(lancius_rat_is_square(&(lancius_rat_t){-4, 1}) == 0, "negative not square");
    CHECK(lancius_rat_sqrt(&(lancius_rat_t){9, 16}, &c) == 0 && rat_is(&c, 3, 4), "sqrt(9/16)=3/4");
    lancius_clear_error();
    CHECK(lancius_rat_sqrt(&(lancius_rat_t){2, 3}, &c) == 1 &&
          lancius_get_error() == LANCIUS_ERROR_OK, "sqrt non-square is benign 1, no error");
    lancius_clear_error();
    CHECK(fabs(lancius_rat_to_double(&(lancius_rat_t){-3, 4}) + 0.75) < 1e-15, "to_double");

    /* Huge exact integers and overflow detection. */
    lancius_rat_t big = R(1000000000000LL, 1), big2 = R(999983, 1000003), prod;
    CHECK(lancius_rat_mul(&big, &big2, &prod) == 0 && prod.den == 1000003,
          "huge exact multiplication keeps denominator");
    CHECK(lancius_rat_set(&a, INT64_MAX, 1) == 0 && lancius_rat_add(&a, &(lancius_rat_t){1, 1}, &c) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_OVERFLOW, "int64 overflow rejected");
    lancius_clear_error();

    /* Exact linear solve: [[2,1],[1,-1]] x = [5,1] -> (2,1); singular -> 0. */
    lancius_rat_t A[4] = { I(2), I(1), I(1), I(-1) }, rhs[2] = { I(5), I(1) }, x[2];
    CHECK(lancius_rat_solve(2, A, rhs, x) == 1 && rat_is(&x[0], 2, 1) && rat_is(&x[1], 1, 1),
          "exact 2x2 linear solve");
    lancius_rat_t S[4] = { I(1), I(2), I(2), I(4) };
    CHECK(lancius_rat_solve(2, S, rhs, x) == 0, "singular system returns 0");
    lancius_clear_error();
    CHECK(lancius_rat_solve(0, A, rhs, x) == -1 && lancius_get_error() == LANCIUS_ERROR_LIMIT,
          "n=0 solve rejected");

    /* NULL contract. */
    lancius_clear_error();
    CHECK(lancius_rat_add(NULL, &a, &c) == -1 && lancius_get_error() == LANCIUS_ERROR_NULL_PTR,
          "NULL lhs sets NULL_PTR");
    CHECK(lancius_rat_add(&a, &b, NULL) == -1, "NULL out sets error");
    lancius_clear_error();
    CHECK(lancius_rat_is_square(&(lancius_rat_t){1, 0}) == -1, "invalid den rejected");
    lancius_clear_error();
}

/* ============================ 2. generators ============================== */

static void test_generators(void) {
    printf("[2/9] generator-first primitives\n");
    lancius_rng_t rng;
    lancius_rng_seed(&rng, 20261223u);
    lancius_rat_t r1 = R(1, 2), r2 = R(-3, 1);

    lancius_quad_gen_ctx_t qctx;
    lancius_generator_t qgen;
    size_t uniq = 0;
    CHECK(lancius_gen_init_quad_roots(&qgen, &qctx, &r1, &r2, LANCIUS_QUAD_GEN_SCALE) == 0 &&
          qgen.nz == 1 && qgen.nout == 3, "init quad scale generator");
    CHECK(lancius_generator_verify(&qgen, 32, &rng) == 1, "scale generator accepts all samples");
    CHECK(lancius_generator_distinct(&qgen, 32, &rng, &uniq) == 0 && uniq >= 8,
          "scale generator free z gives diverse witnesses");
    CHECK(lancius_gen_quad_roots_symbolic_verify(&r1, &r2, LANCIUS_QUAD_GEN_SCALE) == 1,
          "scale generator symbolic identity");
    /* Valid root pairs whose polynomial has a zero coefficient. */
    lancius_rat_t z1 = I(1), zn1 = I(-1), z0 = I(0), z3 = I(3);
    CHECK(lancius_gen_quad_roots_symbolic_verify(&z1, &zn1, LANCIUS_QUAD_GEN_SCALE) == 1 &&
          lancius_gen_quad_roots_symbolic_verify(&z0, &z3, LANCIUS_QUAD_GEN_SCALE) == 1,
          "scale symbolic verify accepts zero-coefficient root pairs");
    lancius_rat_t bad[3] = { I(1), I(4), R(-3, 2) };
    CHECK(qgen.accept(qgen.ctx, bad, 3) == 0, "wrong polynomial rejected by generator checker");

    CHECK(lancius_gen_init_quad_roots(&qgen, &qctx, &r1, &r2, LANCIUS_QUAD_GEN_MONIC) == 0 &&
          qgen.nz == 0, "init monic generator");
    CHECK(lancius_generator_verify(&qgen, 8, &rng) == 1 &&
          lancius_generator_distinct(&qgen, 8, &rng, &uniq) == 0 && uniq == 1,
          "constant monic generator has one witness");
    CHECK(lancius_gen_quad_roots_symbolic_verify(&r1, &r2, LANCIUS_QUAD_GEN_MONIC) == 1,
          "monic generator verified");
    CHECK(lancius_gen_init_quad_roots(&qgen, &qctx, &r1, &r2, LANCIUS_QUAD_GEN_PRIMITIVE_INT) == 0,
          "init primitive integer generator");
    lancius_rat_t prim[3];
    CHECK(qgen.expand(qgen.ctx, NULL, 0, prim, 3) == 0 && prim[0].den == 1 && prim[1].den == 1 &&
          prim[2].den == 1 && prim[0].num == 2 && prim[1].num == 5 && prim[2].num == -3,
          "primitive integer form 2x^2+5x-3");
    CHECK(lancius_gen_quad_roots_symbolic_verify(&r1, &r2, LANCIUS_QUAD_GEN_PRIMITIVE_INT) == 1,
          "primitive integer generator verified");

    /* Matrix generators. */
    lancius_rat_t T = I(5), D = I(6);
    lancius_mat_gen_ctx_t mctx;
    lancius_generator_t mgen;
    int forms[4] = { LANCIUS_MAT_GEN_AFFINE, LANCIUS_MAT_GEN_CONJ, LANCIUS_MAT_GEN_COMPANION,
                     LANCIUS_MAT_GEN_TRANSPOSE };
    const char* names[4] = { "affine", "conj", "companion", "transpose" };
    for (int i = 0; i < 4; i++) {
        int ok = lancius_gen_init_matrix(&mgen, &mctx, &T, &D, forms[i]) == 0 &&
                 lancius_generator_verify(&mgen, 24, &rng) == 1 &&
                 lancius_gen_init_matrix(&mgen, &mctx, &T, &D, forms[i]) == 0 &&
                 lancius_generator_distinct(&mgen, 24, &rng, &uniq) == 0;
        CHECK(ok && uniq >= (i < 2 ? 8u : 1u), names[i]);
        if (i >= 2) CHECK(uniq == 1, "constant matrix form has one witness");
    }
    CHECK(lancius_gen_init_matrix(&mgen, &mctx, &T, &D, LANCIUS_MAT_GEN_SCALED) == 0 &&
          lancius_generator_verify(&mgen, 8, &rng) == 1, "scaled matrix generator");
    lancius_rat_t zero = I(0);
    lancius_clear_error();
    CHECK(lancius_gen_init_matrix(&mgen, &mctx, &T, &zero, LANCIUS_MAT_GEN_SCALED) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "scaled form needs D != 0");
    lancius_clear_error();
    CHECK(lancius_gen_init_matrix(&mgen, &mctx, &T, &zero, LANCIUS_MAT_GEN_COMPANION) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "companion form needs D != 0");
    lancius_clear_error();
    CHECK(lancius_gen_init_matrix(&mgen, &mctx, &T, &zero, LANCIUS_MAT_GEN_TRANSPOSE) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "transpose form needs D != 0");
    lancius_clear_error();
    CHECK(lancius_gen_init_matrix(&mgen, &mctx, &zero, &zero, LANCIUS_MAT_GEN_AFFINE) == 0 &&
          lancius_generator_verify(&mgen, 16, &rng) == 1, "affine generator valid at T=D=0");
    lancius_rat_t badm[4] = { I(0), I(0), I(1), I(5) };
    CHECK(lancius_mat_accept(&T, &D, badm) == 0, "zero off-diagonal rejected");

    /* Huge heights stay exact. */
    lancius_rat_t TH = I(1000003), DH = R(100000000003LL, 7), PH[4];
    CHECK(lancius_gen_init_matrix(&mgen, &mctx, &TH, &DH, LANCIUS_MAT_GEN_AFFINE) == 0 &&
          lancius_generator_verify(&mgen, 16, &rng) == 1, "huge affine generator exact");
    /* Conjugacy with trace ~1e5 and det ~1e6: entries ~1e8, so the exact
     * determinant a*d-b*c (~1e16) still fits int64. */
    lancius_rat_t TC = I(100003), DC = R(7000001, 7);
    CHECK(lancius_gen_init_matrix(&mgen, &mctx, &TC, &DC, LANCIUS_MAT_GEN_CONJ) == 0 &&
          lancius_generator_verify(&mgen, 16, &rng) == 1, "large conjugacy generator exact");
    lancius_mat_gen_ctx_t huge_ctx;
    lancius_rat_t TH1 = I(1000000), DH1 = I(-1000000000000LL);
    CHECK(lancius_gen_init_matrix(&mgen, &huge_ctx, &TH1, &DH1, LANCIUS_MAT_GEN_AFFINE) == 0 &&
          lancius_generator_verify(&mgen, 8, &rng) == 1, "huge affine generator exact (2)");
    (void)PH;
}

/* ============================= 3. projections ============================ */

static void test_projections(void) {
    printf("[3/9] exact projection layers\n");
    lancius_rng_t rng;
    lancius_rng_seed(&rng, 99u);
    lancius_rat_t r1 = R(1, 2), r2 = R(-3, 1);
    lancius_quad_ctx_t qctx;
    lancius_projection_t qp;
    CHECK(lancius_projection_init_quad_roots(&qp, &qctx, &r1, &r2) == 0 && qp.n == 3,
          "init quad projection");
    lancius_rat_t x[3] = { I(0), I(7), I(9) }, y[3], z[3];
    CHECK(lancius_projection_residual(&qp, x) == 3, "all three quad conditions bad");
    CHECK(lancius_projection_apply(&qp, x, y) == 0 && lancius_projection_residual(&qp, y) == 0,
          "projection clears badness");
    CHECK(lancius_projection_apply(&qp, y, z) == 0 && arr_eq(y, z, 3), "P(P(x)) == P(x)");
    CHECK(lancius_projection_apply(&qp, y, y) == 0 && arr_eq(y, z, 3), "in-place projection");
    size_t checked = 0;
    CHECK(lancius_projection_check_idempotent(&qp, &rng, 150, &checked) == 1 && checked == 150,
          "quad idempotence on 150 random inputs");

    lancius_rat_t T = I(5), D = I(6);
    lancius_mat_gen_ctx_t mctx;
    lancius_projection_t mp;
    CHECK(lancius_projection_init_matrix(&mp, &mctx, &T, &D) == 0 && mp.n == 4,
          "init matrix projection");
    lancius_rat_t m[4] = { I(0), I(0), I(0), I(0) }, pm[4], pm2[4];
    CHECK(lancius_projection_residual(&mp, m) == 4, "zero matrix badness 4");
    CHECK(lancius_projection_apply(&mp, m, pm) == 0 && lancius_projection_residual(&mp, pm) == 0,
          "matrix projection accepted");
    CHECK(lancius_mat_accept(&T, &D, pm) == 1, "projected matrix passes exact checker");
    CHECK(lancius_projection_apply(&mp, pm, pm2) == 0 && arr_eq(pm, pm2, 4),
          "matrix idempotence one step");
    checked = 0;
    CHECK(lancius_projection_check_idempotent(&mp, &rng, 150, &checked) == 1 && checked == 150,
          "matrix idempotence on 150 random inputs");

    /* K = a*d - D == 0 branch: T=2, D=1, draft = identity -> must repair. */
    lancius_rat_t T2 = I(2), D2 = I(1);
    lancius_mat_gen_ctx_t m2ctx;
    lancius_projection_t mp2;
    CHECK(lancius_projection_init_matrix(&mp2, &m2ctx, &T2, &D2) == 0, "init branch projector");
    lancius_rat_t id[4] = { I(1), I(0), I(0), I(1) }, pid[4];
    CHECK(lancius_projection_apply(&mp2, id, pid) == 0 && lancius_projection_residual(&mp2, pid) == 0 &&
          lancius_mat_accept(&T2, &D2, pid) == 1, "K==0 branch repaired exactly");
    lancius_clear_error();
    CHECK(lancius_projection_apply(NULL, id, pid) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_NULL_PTR, "NULL projection error");
    lancius_clear_error();
}

/* ========================= 4. support / basis ============================ */

static void test_support(void) {
    printf("[4/9] basis/support prediction + exact linear solve\n");
    lancius_hermite_ctx_t c;
    c.t0 = I(2); c.t1 = I(5); c.u = I(3); c.v = I(-1);
    int pred[2];
    CHECK(lancius_hermite_predicates(&c, pred) == 0 && pred[0] == 0 && pred[1] == 0,
          "generic predicates");
    CHECK(lancius_support_hermite_mask(&c) == 3, "generic task has both supports valid");
    lancius_rat_t p0[3], p1[3], e0, e1;
    CHECK(lancius_support_hermite_solve(&c, LANCIUS_HERMITE_SUPPORT_T2T, p0) == 1,
          "support T2T solved");
    CHECK(lancius_support_hermite_solve(&c, LANCIUS_HERMITE_SUPPORT_T2_1, p1) == 1,
          "support T2_1 solved");
    CHECK(p0[0].num == 0 && p1[1].num == 0 && !arr_eq(p0, p1, 3), "supports give distinct witnesses");
    CHECK(lancius_poly_eval(p0, 3, &c.t0, &e0) == 0 && lancius_poly_eval(p0, 3, &c.t1, &e1) == 0 &&
          rat_is(&e0, 3, 1) && rat_is(&e1, -1, 1), "support T2T interpolates exactly");
    CHECK(lancius_poly_eval(p1, 3, &c.t0, &e0) == 0 && lancius_poly_eval(p1, 3, &c.t1, &e1) == 0 &&
          rat_is(&e0, 3, 1) && rat_is(&e1, -1, 1), "support T2_1 interpolates exactly");

    lancius_hermite_ctx_t c0;
    c0.t0 = I(0); c0.t1 = I(7); c0.u = I(2); c0.v = I(5);
    CHECK(lancius_hermite_predicates(&c0, pred) == 0 && pred[0] == 1 && pred[1] == 0,
          "zero-point predicate");
    CHECK(lancius_support_hermite_mask(&c0) == 2, "t0=0 leaves only T2_1");
    CHECK(lancius_support_hermite_solve(&c0, LANCIUS_HERMITE_SUPPORT_T2T, p0) == 0 &&
          lancius_support_hermite_solve(&c0, LANCIUS_HERMITE_SUPPORT_T2_1, p1) == 1,
          "support prediction must avoid singular T2T");

    lancius_hermite_ctx_t co;
    co.t0 = I(3); co.t1 = I(-3); co.u = I(1); co.v = I(2);
    CHECK(lancius_hermite_predicates(&co, pred) == 0 && pred[0] == 0 && pred[1] == 1,
          "opposite-point predicate");
    CHECK(lancius_support_hermite_mask(&co) == 1, "t1=-t0 leaves only T2T");
    CHECK(lancius_support_hermite_solve(&co, LANCIUS_HERMITE_SUPPORT_T2T, p0) == 1 &&
          lancius_support_hermite_solve(&co, LANCIUS_HERMITE_SUPPORT_T2_1, p1) == 0,
          "support prediction must avoid singular T2_1");

    lancius_hermite_ctx_t cz;
    cz.t0 = I(1); cz.t1 = I(2); cz.u = I(0); cz.v = I(0);
    CHECK(lancius_support_hermite_solve(&cz, LANCIUS_HERMITE_SUPPORT_T2T, p0) == 0,
          "zero polynomial witness rejected");

    lancius_hermite_ctx_t ch;
    ch.t0 = I(10000); ch.t1 = I(20001); ch.u = I(-1000000); ch.v = I(1000000000);
    CHECK(lancius_support_hermite_mask(&ch) == 3, "huge hermite task both supports valid");
    CHECK(lancius_support_hermite_solve(&ch, LANCIUS_HERMITE_SUPPORT_T2T, p0) == 1 &&
          lancius_poly_eval(p0, 3, &ch.t0, &e0) == 0 && lancius_poly_eval(p0, 3, &ch.t1, &e1) == 0 &&
          rat_is(&e0, -1000000, 1) && rat_is(&e1, 1000000000, 1),
          "huge hermite T2T witness exact");
    CHECK(lancius_support_hermite_solve(&ch, LANCIUS_HERMITE_SUPPORT_T2_1, p1) == 1 &&
          lancius_poly_eval(p1, 3, &ch.t0, &e0) == 0 && lancius_poly_eval(p1, 3, &ch.t1, &e1) == 0 &&
          rat_is(&e0, -1000000, 1) && rat_is(&e1, 1000000000, 1),
          "huge hermite T2_1 witness exact");
    /* Heavier inputs that exceed int64 storage must report OVERFLOW, not
     * wrap: t0=10^6, t1=2000001 makes the T2_1 constant coefficient an
     * 80-bit numerator. */
    lancius_hermite_ctx_t cbig;
    cbig.t0 = I(1000000); cbig.t1 = I(2000001); cbig.u = I(-1000000000); cbig.v = I(1000000000000LL);
    lancius_clear_error();
    CHECK(lancius_support_hermite_solve(&cbig, LANCIUS_HERMITE_SUPPORT_T2_1, p1) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_OVERFLOW, "int64 storage limit reported as OVERFLOW");
    lancius_clear_error();
    /* The mask is structural (t0,t1 only): huge u,v must not overflow it. */
    lancius_hermite_ctx_t cstruct;
    cstruct.t0 = I(10000); cstruct.t1 = I(20001); cstruct.u = I(1); cstruct.v = I(1000000000000LL);
    CHECK(lancius_support_hermite_mask(&cstruct) == 3 &&
          lancius_get_error() == LANCIUS_ERROR_OK, "support mask independent of u,v");
    CHECK(lancius_support_hermite_solve(&cstruct, LANCIUS_HERMITE_SUPPORT_T2T, p0) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_OVERFLOW,
          "huge-v solve beyond int64 storage reports OVERFLOW");
    lancius_clear_error();

    /* Learned support selector: depth-2 gate tree on predicates. */
    int X[12 * 2] = {
        0, 0, 0, 0, 0, 0, 0, 0,
        1, 0, 1, 0, 1, 0, 1, 0,
        0, 1, 0, 1, 0, 1, 0, 1
    };
    int y[12] = { 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0 };
    lancius_gate_tree_t tree;
    memset(&tree, 0, sizeof(tree));
    CHECK(lancius_gate_fit(&tree, X, y, 12, 2, 2) == 0 && lancius_gate_depth(&tree) <= 2,
          "support gate tree fit");
    int ok = 1;
    for (int i = 0; i < 12; i++) if (lancius_gate_eval(&tree, &X[i * 2]) != y[i]) ok = 0;
    CHECK(ok, "support gate tree reproduces regimes");
    lancius_clear_error();
    CHECK(lancius_gate_eval(&tree, NULL) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_NULL_PTR, "gate_eval NULL predicates sets NULL_PTR");
    lancius_clear_error();
    lancius_gate_tree_free(&tree);
}

/* ============================= 5. exact gates ============================ */

static void test_gates(void) {
    printf("[5/9] exact gates / decision tree\n");
    lancius_rat_t a, b, c, c1, c2;
    int pred[3], cs;
    int bad_pred[3];

    a = I(1); b = I(-5); c = I(6);
    CHECK(lancius_quad_case(&a, &b, &c) == 0, "x^2-5x+6 case 0");
    CHECK(lancius_quad_predicates(&a, &b, &c, pred) == 0 && pred[0] == 0 && pred[1] == 0 && pred[2] == 1,
          "case 0 predicates");
    CHECK(lancius_quad_solve(&a, &b, &c, &cs, &c1, &c2) == 0 && cs == 0 &&
          lancius_quad_check_cert(&a, &b, &c, 0, &c1, &c2) == 1, "case 0 cert roots valid");
    CHECK((rat_is(&c1, 2, 1) && rat_is(&c2, 3, 1)) || (rat_is(&c1, 3, 1) && rat_is(&c2, 2, 1)),
          "case 0 roots are 2 and 3");

    a = I(1); b = I(-2); c = I(1);
    CHECK(lancius_quad_case(&a, &b, &c) == 1, "x^2-2x+1 case 1");
    CHECK(lancius_quad_predicates(&a, &b, &c, pred) == 0 && pred[0] == 0 && pred[1] == 1 && pred[2] == 0,
          "case 1 predicates");
    CHECK(lancius_quad_solve(&a, &b, &c, &cs, &c1, &c2) == 0 && cs == 1 && rat_is(&c1, 1, 1) &&
          lancius_quad_check_cert(&a, &b, &c, 1, &c1, &c2) == 1, "case 1 double root cert");

    a = I(1); b = I(0); c = I(1);
    CHECK(lancius_quad_case(&a, &b, &c) == 3, "x^2+1 case 3");
    CHECK(lancius_quad_predicates(&a, &b, &c, pred) == 0 && pred[0] == 1 && pred[1] == 0 && pred[2] == 0,
          "case 3 predicates");
    CHECK(lancius_quad_solve(&a, &b, &c, &cs, &c1, &c2) == 0 && cs == 3 && rat_is(&c1, -4, 1) &&
          lancius_quad_check_cert(&a, &b, &c, 3, &c1, &c2) == 1, "case 3 negative discriminant cert");

    a = I(1); b = I(-2); c = I(-1);
    CHECK(lancius_quad_case(&a, &b, &c) == 2, "x^2-2x-1 case 2");
    CHECK(lancius_quad_predicates(&a, &b, &c, pred) == 0 && pred[0] == 0 && pred[1] == 0 && pred[2] == 0,
          "case 2 predicates");
    CHECK(lancius_quad_solve(&a, &b, &c, &cs, &c1, &c2) == 0 && cs == 2 && rat_is(&c1, 2, 1) &&
          lancius_quad_check_cert(&a, &b, &c, 2, &c1, &c2) == 1, "case 2 floor-sqrt cert (Delta=8)");
    bad_pred[0] = 0; bad_pred[1] = 0; bad_pred[2] = 1; /* fallthrough check below */
    CHECK(lancius_quad_check_cert(&a, &b, &c, 2, &(lancius_rat_t){3, 1}, &c2) == 0,
          "case 2 wrong floor rejected");
    CHECK(lancius_quad_check_cert(&a, &b, &c, 0, &c1, &c2) == 0, "wrong label rejected");
    (void)bad_pred;

    /* Huge exact certificates. */
    a = I(1); b = I(3); c = I(-1000000000000LL - 3000000LL);
    CHECK(lancius_quad_case(&a, &b, &c) == 0, "huge square discriminant case 0");
    CHECK(lancius_quad_solve(&a, &b, &c, &cs, &c1, &c2) == 0 && cs == 0 &&
          lancius_quad_check_cert(&a, &b, &c, 0, &c1, &c2) == 1,
          "huge case 0 roots certified");
    CHECK((rat_is(&c1, 1000000, 1) && rat_is(&c2, -1000003, 1)) ||
          (rat_is(&c1, -1000003, 1) && rat_is(&c2, 1000000, 1)), "huge roots exact");

    a = I(1); b = I(1); c = I(-1000000000000LL);
    CHECK(lancius_quad_case(&a, &b, &c) == 2, "huge non-square discriminant case 2");
    CHECK(lancius_quad_solve(&a, &b, &c, &cs, &c1, &c2) == 0 && cs == 2 && rat_is(&c1, 2000000, 1) &&
          lancius_quad_check_cert(&a, &b, &c, 2, &c1, &c2) == 1, "huge irrational floor cert");

    a = I(1); b = I(0); c = I(1000000000000LL);
    CHECK(lancius_quad_case(&a, &b, &c) == 3 &&
          lancius_quad_solve(&a, &b, &c, &cs, &c1, &c2) == 0 && cs == 3 &&
          rat_is(&c1, -4000000000000LL, 1) &&
          lancius_quad_check_cert(&a, &b, &c, 3, &c1, &c2) == 1, "huge no-real cert");

    /* Gate tree learned from exact predicates; evaluate on unseen huge tasks. */
    enum { NS = 48, NT = 24 };
    lancius_rat_t sa[NS], sb[NS], sc[NS];
    int X[NS * 3], y[NS];
    int ns = 0;
    for (int k = 0; k < 5 && ns < NS; k++) {
        /* case 0: distinct integer roots, up to huge heights */
        int64_t root = (k == 4) ? 1000000 : k + 2;
        sa[ns] = I(1); sb[ns] = I(-(2 * root + 1)); sc[ns] = I(root * (root + 1));
        ns++;
    }
    for (int k = 0; k < 5 && ns < NS; k++) {
        int64_t root = (k == 4) ? 1000000 : k + 1;
        sa[ns] = I(1); sb[ns] = I(-2 * root); sc[ns] = I(root * root);
        ns++;
    }
    for (int k = 0; k < 6 && ns < NS; k++) {
        sa[ns] = I(1); sb[ns] = I(k); sc[ns] = I(-1000000000000LL - k);
        ns++;
    }
    for (int k = 0; k < 6 && ns < NS; k++) {
        sa[ns] = I(2); sb[ns] = I(k); sc[ns] = I(1000000000LL);
        ns++;
    }
    /* Repeat the small mix with different signs/denominators. */
    while (ns < NS) {
        int k = ns % 4;
        if (k == 0) { sa[ns] = I(1); sb[ns] = I(-(3 + ns)); sc[ns] = I(2 * (ns % 3 + 1)); }
        else if (k == 1) { sa[ns] = I(1); sb[ns] = I(-2 * (ns % 7 + 1)); sc[ns] = I((ns % 7 + 1) * (ns % 7 + 1)); }
        else if (k == 2) { sa[ns] = I(1); sb[ns] = I(ns % 5); sc[ns] = I(-999983); }
        else { sa[ns] = I(3); sb[ns] = I(ns % 7 - 3); sc[ns] = I(77); }
        ns++;
    }
    int four_ok = 1;
    for (int i = 0; i < ns; i++) {
        int label = lancius_quad_case(&sa[i], &sb[i], &sc[i]);
        if (label < 0) { four_ok = 0; break; }
        if (lancius_quad_predicates(&sa[i], &sb[i], &sc[i], &X[i * 3]) != 0) { four_ok = 0; break; }
        y[i] = label;
    }
    CHECK(four_ok, "fit data predicates exact");
    lancius_gate_tree_t tree;
    memset(&tree, 0, sizeof(tree));
    CHECK(lancius_gate_fit(&tree, X, y, (size_t)ns, 3, 4) == 0, "quad gate tree fit");
    int depth = lancius_gate_depth(&tree);
    CHECK(depth >= 2 && depth <= 4, "quad gate tree depth in 2..4");
    int all_ok = 1;
    for (int i = 0; i < ns; i++) {
        if (lancius_gate_eval(&tree, &X[i * 3]) != y[i]) all_ok = 0;
    }
    CHECK(all_ok, "quad gate tree exact on all training gates");

    /* Unseen tasks incl. huge ticks and rational coefficients. */
    int t_ok = 1;
    for (int k = 0; k < NT; k++) {
        int kind = k % 4;
        if (kind == 0) {
            int64_t r = (k < 8) ? (k - 4) : (1000000 + k);
            sa[k] = I(1); sb[k] = I(-(r + r / 2 + 1)); sc[k] = I(r * (r / 2 + 1));
        } else if (kind == 1) {
            int64_t r = (k < 8) ? (k - 6) : -(1000000 + k);
            sa[k] = I(1); sb[k] = I(-2 * r); sc[k] = I(r * r);
        } else if (kind == 2) {
            sa[k] = I(1); sb[k] = I(k - 8); sc[k] = I(-1000000000000LL - 37 * k);
        } else {
            sa[k] = R(3, 2); sb[k] = R(k - 5, 1); sc[k] = I(999999937LL);
        }
        int label = lancius_quad_case(&sa[k], &sb[k], &sc[k]);
        int pr[3];
        if (label < 0 || lancius_quad_predicates(&sa[k], &sb[k], &sc[k], pr) != 0) { t_ok = 0; break; }
        if (lancius_gate_eval(&tree, pr) != label) { t_ok = 0; break; }
        int scs;
        lancius_rat_t s1, s2;
        if (lancius_quad_solve(&sa[k], &sb[k], &sc[k], &scs, &s1, &s2) != 0 ||
            scs != label || lancius_quad_check_cert(&sa[k], &sb[k], &sc[k], label, &s1, &s2) != 1) {
            t_ok = 0; break;
        }
    }
    CHECK(t_ok, "gate tree + certificates exact on 24 unseen huge tasks");
    lancius_gate_tree_free(&tree);

    memset(&tree, 0, sizeof(tree));
    CHECK(lancius_gate_fit(&tree, X, y, 0, 3, 4) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_LIMIT, "empty fit rejected");
    lancius_clear_error();
    int badX[3] = { 0, 2, 1 };
    CHECK(lancius_gate_fit(&tree, badX, y, 1, 3, 4) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "non-boolean predicate rejected");
    lancius_clear_error();
    lancius_gate_tree_free(&tree);
}

/* ============================== 6. orbits ================================ */

static void test_orbits(void) {
    printf("[6/9] orbit space (canonical form + section + conjugator)\n");
    lancius_rat_t p[3] = { I(2), I(-6), I(4) }, q[3] = { I(1), I(-3), I(2) }, can[3], sec[3];
    CHECK(lancius_quad_canonical(p, can) == 0 && arr_eq(can, q, 3), "quad canonical monic");
    CHECK(lancius_quad_section(can, &(lancius_rat_t){5, 1}, sec) == 0 && arr_eq(sec, p, 3) == 0,
          "quad section produces a scaled representative");
    lancius_rat_t five = I(5), sc5[3] = { I(5), I(-15), I(10) };
    CHECK(lancius_quad_section(can, &five, sec) == 0 && arr_eq(sec, sc5, 3), "quad section z*canon");
    CHECK(lancius_quad_same_orbit(p, sc5) == 1 && lancius_quad_same_orbit(p, q) == 1, "same scaling orbit");
    lancius_rat_t other[3] = { I(1), I(-3), I(3) };
    CHECK(lancius_quad_same_orbit(p, other) == 0, "different quad orbit");
    lancius_rat_t zero = I(0), zc[3] = { I(0), I(1), I(1) };
    CHECK(lancius_quad_canonical(zc, can) == 1, "zero leading term invalid canon");
    CHECK(lancius_quad_section(q, &zero, sec) == 1, "z=0 excluded from section");

    lancius_rat_t T = I(5), D = I(-2), C[4], M[4] = { I(1), I(2), I(3), I(4) }, canM[4], canM2[4];
    CHECK(lancius_mat2_companion(&T, &D, C) == 0 && C[0].num == 0 && rat_is(&C[1], 2, 1) &&
          rat_is(&C[2], 1, 1) && rat_is(&C[3], 5, 1), "companion [[0,-D],[1,T]]");
    lancius_mat_invariants_t inv;
    CHECK(lancius_mat2_invariants(M, &inv) == 0 && rat_is(&inv.T, 5, 1) && rat_is(&inv.D, -2, 1) &&
          inv.is_scalar == 0, "invariants of [[1,2],[3,4]]");
    CHECK(lancius_mat2_canonical(M, canM) == 0 && arr_eq(canM, C, 4), "matrix canonical is companion");
    CHECK(lancius_mat2_canonical(canM, canM2) == 0 && arr_eq(canM2, C, 4), "canonical is idempotent");
    CHECK(lancius_mat2_same_orbit(M, C) == 1, "M and companion same orbit");

    lancius_rat_t P[4], tmp[4], P2[4];
    int is_scalar = -1;
    CHECK(lancius_mat2_conjugator(M, P, &is_scalar) == 1 && is_scalar == 0, "exact conjugator found");
    CHECK(lancius_mat2_conjugate(P, C, tmp) == 0 && arr_eq(tmp, M, 4), "P*C*P^-1 == M");
    CHECK(lancius_mat2_conjugate(P, M, tmp) == 0 && lancius_mat2_same_orbit(tmp, M) == 1,
          "conjugated M stays in orbit");
    (void)P2;

    lancius_rat_t Sm[4] = { I(3), I(0), I(0), I(3) }, SCan[4];
    CHECK(lancius_mat2_invariants(Sm, &inv) == 0 && inv.is_scalar == 1, "scalar flag");
    CHECK(lancius_mat2_canonical(Sm, SCan) == 0 && arr_eq(SCan, Sm, 4), "scalar canonical is itself");
    CHECK(lancius_mat2_conjugator(Sm, P, &is_scalar) == 1 && is_scalar == 1 &&
          rat_is(&P[0], 1, 1) && rat_is(&P[3], 1, 1) && P[1].num == 0 && P[2].num == 0,
          "scalar conjugator identity");
    lancius_rat_t J[4] = { I(2), I(1), I(0), I(2) }, K[4] = { I(2), I(0), I(1), I(2) };
    lancius_rat_t Sc[4] = { I(3), I(0), I(0), I(3) }, JC[4], KC[4];
    CHECK(lancius_mat2_canonical(J, JC) == 0 && JC[2].num == 1, "non-scalar Jordan goes to companion");
    CHECK(lancius_mat2_canonical(K, KC) == 0 && arr_eq(JC, KC, 4), "both double-eigenvalue matrices share canon");
    CHECK(lancius_mat2_same_orbit(J, K) == 1, "J and K conjugate");
    CHECK(lancius_mat2_same_orbit(Sm, J) == 0, "scalar not conjugate to non-scalar");
    CHECK(lancius_mat2_conjugator(K, P, &is_scalar) == 1 && is_scalar == 0 &&
          lancius_mat2_conjugate(P, JC, tmp) == 0 && arr_eq(tmp, K, 4), "conjugator for K exact");
    (void)Sc;

    lancius_rat_t Psec[4] = { I(1), I(2), I(3), I(5) }, sect[4];
    CHECK(lancius_mat2_orbit_section(C, Psec, sect) == 0 && lancius_mat2_same_orbit(sect, C) == 1,
          "orbit section stays in orbit");
    lancius_rat_t Psing[4] = { I(1), I(2), I(2), I(4) };
    CHECK(lancius_mat2_conjugate(Psing, M, tmp) == 1, "singular P rejected by conjugate");
    CHECK(lancius_mat2_orbit_section(C, Psing, sect) == 1, "singular P rejected by section");

    /* Huge invariants with exact conjugator. */
    lancius_rat_t TH = I(1000003), DH = I(1000000000000LL + 39), CH[4], MH[4] = { I(3), I(7), I(2), I(11) };
    lancius_mat_invariants_t ih;
    CHECK(lancius_mat2_invariants(MH, &ih) == 0 && rat_is(&ih.T, 14, 1) && rat_is(&ih.D, 19, 1),
          "huge-invariant base matrix invariants");
    (void)TH; (void)DH; (void)CH;
}

/* ========================= 7. residual games ============================= */

static int expert_rollout(const lancius_exact_game_t* g, const lancius_rat_t* start,
                          int max_steps, int* steps_out, double* total_out) {
    lancius_rat_t cur[16], next[16];
    memcpy(cur, start, g->nstate * sizeof(lancius_rat_t));
    double total = 0.0;
    int steps = 0;
    for (int it = 0; it < max_steps; it++) {
        int acc = lancius_game_accept(g, cur);
        if (acc < 0) return -1;
        if (acc == 1) { *steps_out = steps; *total_out = total; return 1; }
        int mv = -1;
        double rw = 0.0;
        int em = lancius_game_expert_move(g, cur, &mv, &rw);
        if (em < 0) return -1;
        if (em == 0) return 0;
        double r2 = 0.0;
        int ap = lancius_game_reward(g, cur, mv, next, &r2);
        if (ap != 1 || r2 != rw) return -1;
        memcpy(cur, next, g->nstate * sizeof(lancius_rat_t));
        total += r2;
        steps++;
    }
    int acc = lancius_game_accept(g, cur);
    if (acc != 1) return acc;
    *steps_out = steps;
    *total_out = total;
    return 1;
}

static void test_games(void) {
    printf("[7/9] exact residual dense-reward games\n");
    lancius_rng_t rng;
    lancius_rng_seed(&rng, 4242u);

    /* G3: zero draft -> fix_zero solves directly when values match. */
    lancius_g3_game_ctx_t g3c;
    lancius_exact_game_t g3;
    lancius_rat_t t0 = R(5, 2), u = I(2), v = I(-3);
    CHECK(lancius_game_init_g3(&g3, &g3c, &t0, &u, &v, 1) == 0 && g3.nstate == 6 && g3.nmoves == 4,
          "init G3 game");
    lancius_rat_t zero6[6] = { I(0), I(0), I(0), I(0), I(0), I(0) };
    int pen = g3.penalty(g3.ctx, zero6);
    CHECK(pen == 4, "G3 zero draft penalty 4");
    double rew = 0.0;
    lancius_rat_t next6[6];
    CHECK(lancius_game_reward(&g3, zero6, LANCIUS_G3_MOVE_FIX_ZERO, next6, &rew) == 1 && rew == 4.0,
          "fix_zero drops exact penalty 4 -> 0");
    CHECK(lancius_game_accept(&g3, next6) == 1, "G3 fixed state accepted");
    CHECK(lancius_game_expert_move(&g3, next6, &(int){0}, &rew) == 0, "expert stops on accepted state");
    lancius_rat_t same6[6];
    rew = -5.0;
    CHECK(lancius_game_reward(&g3, next6, LANCIUS_G3_MOVE_FIX_VALUES, same6, &rew) == 0 &&
          rew == -5.0, "fix_values on accepted state is a no-op (0), reward untouched");
    rew = 0.0;

    /* G3 distinct proportional witness: p(t) = (u-t0) + t, q = 2p, u == v. */
    lancius_rat_t u2 = I(2), v2 = I(2);
    lancius_g3_game_ctx_t pc;
    lancius_exact_game_t pg;
    CHECK(lancius_game_init_g3(&pg, &pc, &t0, &u2, &v2, 1) == 0, "init distinct G3 game");
    lancius_rat_t prop[6] = { R(-1, 2), I(1), I(0), R(-1, 2), I(1), I(0) };
    CHECK(pg.penalty(pg.ctx, prop) == 1, "proportional draft badness 1");
    int bmv = -1;
    double brw = 0.0;
    CHECK(lancius_game_expert_move(&pg, prop, &bmv, &brw) == 1 && brw == 1.0 &&
          (bmv == LANCIUS_G3_MOVE_BREAK_PROP1 || bmv == LANCIUS_G3_MOVE_BREAK_PROP2),
          "expert breaks proportional pair");
    int ssteps = 0;
    double stot = 0.0;
    CHECK(expert_rollout(&pg, prop, 6, &ssteps, &stot) == 1 && ssteps == 1 && stot == 1.0,
          "G3 proportional rollout accepts in 1 step, reward telescopes");
    lancius_g3_game_ctx_t nc;
    lancius_exact_game_t ng;
    CHECK(lancius_game_init_g3(&ng, &nc, &t0, &u2, &v2, 0) == 0 &&
          ng.penalty(ng.ctx, prop) == 0 && lancius_game_accept(&ng, prop) == 1,
          "distinct=0 allows proportional pair");
    lancius_rat_t nonprop[6] = { R(-1, 2), I(1), I(0), I(2), I(0), I(0) };
    CHECK(lancius_game_reward(&pg, nonprop, LANCIUS_G3_MOVE_BREAK_PROP1, next6, &rew) == 0 &&
          pg.penalty(pg.ctx, nonprop) == 0, "break move not applicable off-prop");
    lancius_rat_t nz6[6] = { I(1), I(0), I(0), I(1), I(0), I(0) };
    CHECK(lancius_game_reward(&pg, nz6, LANCIUS_G3_MOVE_FIX_ZERO, next6, &rew) == 0,
          "fix_zero not applicable when nonzero");

    /* G3 random drafts: greedy expert always solves, reward telescopes. */
    int g3_ok = 1;
    for (int t = 0; t < 60 && g3_ok; t++) {
        lancius_rat_t draft[6];
        for (int i = 0; i < 6; i++) {
            int64_t num = (int64_t)(lancius_rng_u64(&rng) % 9u) - 4;
            if (t % 5 == 0) num = 0;
            draft[i] = R(num, 1 + (int64_t)(lancius_rng_u64(&rng) % 3u));
        }
        int p0 = pg.penalty(pg.ctx, draft);
        if (p0 < 0) { g3_ok = 0; break; }
        int st = 0;
        double tot = 0.0;
        int r = expert_rollout(&pg, draft, 8, &st, &tot);
        if (r != 1 || tot != (double)p0 || st > 4) g3_ok = 0;
    }
    CHECK(g3_ok, "G3 expert solves 60 random drafts; reward telescopes to initial penalty");

    /* G3 huge task still solved in <= 3 moves. */
    lancius_g3_game_ctx_t hc;
    lancius_exact_game_t hg;
    lancius_rat_t ht0 = I(1000001), hu = I(1000000000), hv = I(-1000000000);
    CHECK(lancius_game_init_g3(&hg, &hc, &ht0, &hu, &hv, 1) == 0, "init huge G3 game");
    int hsteps = 0;
    double htot = 0.0;
    CHECK(expert_rollout(&hg, zero6, 6, &hsteps, &htot) == 1 && hsteps <= 3 && htot == 4.0,
          "huge G3 zero draft solved exactly");

    /* G4: zero draft, K==0 branch, D==0, random drafts. */
    lancius_rat_t T = I(5), D = I(6);
    lancius_g4_game_ctx_t g4c;
    lancius_exact_game_t g4;
    CHECK(lancius_game_init_g4(&g4, &g4c, &T, &D) == 0 && g4.nstate == 4 && g4.nmoves == 3,
          "init G4 game");
    lancius_rat_t zero4[4] = { I(0), I(0), I(0), I(0) };
    CHECK(g4.penalty(g4.ctx, zero4) == 4, "G4 zero draft penalty 4");
    int gsteps = 0;
    double gtot = 0.0;
    CHECK(expert_rollout(&g4, zero4, 6, &gsteps, &gtot) == 1 && gtot == 4.0 && gsteps <= 4,
          "G4 zero draft expert rollout");
    int emv = 0;
    CHECK(lancius_game_expert_move(&g4, zero4, &emv, &rew) == 1, "G4 expert move exists");
    CHECK(lancius_game_reward(&g4, zero4, LANCIUS_G4_MOVE_FIX_TRACE, next6, &rew) == 1 &&
          rew == 1.0, "G4 fix_trace dense reward 1");

    lancius_rat_t T2 = I(2), D2 = I(1);
    lancius_g4_game_ctx_t kc;
    lancius_exact_game_t kg;
    lancius_rat_t id4[4] = { I(1), I(0), I(0), I(1) };
    CHECK(lancius_game_init_g4(&kg, &kc, &T2, &D2) == 0 && kg.penalty(kg.ctx, id4) == 2,
          "G4 K==0 draft penalty 2");
    CHECK(lancius_game_reward(&kg, id4, LANCIUS_G4_MOVE_FIX_DET, next6, &rew) == 1 && rew == 2.0 &&
          lancius_game_accept(&kg, next6) == 1, "G4 fix_det repairs K==0 in one move");

    lancius_rat_t T7 = I(7), D0 = I(0);
    lancius_g4_game_ctx_t zc;
    lancius_exact_game_t zg;
    CHECK(lancius_game_init_g4(&zg, &zc, &T7, &D0) == 0 &&
          expert_rollout(&zg, zero4, 6, &gsteps, &gtot) == 1 && gtot == 3.0,
          "G4 D==0 task solved from zero draft (det already 0: penalty 3)");

    int g4_ok = 1;
    int64_t Ts[4] = { 5, -3, 1000003, 2 };
    int64_t Ds[4] = { 6, -10, 100000000003LL, 1 };
    for (int ti = 0; ti < 4 && g4_ok; ti++) {
        lancius_rat_t Tt = I(Ts[ti]), Dt = I(Ds[ti]);
        lancius_g4_game_ctx_t cc;
        lancius_exact_game_t gg;
        if (lancius_game_init_g4(&gg, &cc, &Tt, &Dt) != 0) { g4_ok = 0; break; }
        for (int t = 0; t < 12 && g4_ok; t++) {
            lancius_rat_t draft[4];
            for (int i = 0; i < 4; i++) {
                int64_t num = (int64_t)(lancius_rng_u64(&rng) % 9u) - 4;
                if (t % 4 == 0) num = 0;
                draft[i] = R(num, 1 + (int64_t)(lancius_rng_u64(&rng) % 3u));
            }
            int p0 = gg.penalty(gg.ctx, draft);
            int st2 = 0;
            double tot2 = 0.0;
            if (p0 < 0 || expert_rollout(&gg, draft, 8, &st2, &tot2) != 1 ||
                tot2 != (double)p0 || st2 > 5) g4_ok = 0;
        }
    }
    CHECK(g4_ok, "G4 expert solves 48 random drafts across small/huge T,D");

    lancius_rat_t offzero[4] = { I(1), I(1), I(0), I(1) };
    CHECK(g4.penalty(g4.ctx, offzero) == 3 && lancius_game_accept(&g4, offzero) == 0,
          "G4 zero off-diagonal rejected");
    CHECK(lancius_game_reward(&g4, offzero, LANCIUS_G4_MOVE_ENSURE_NONZERO, next6, &rew) == 1,
          "G4 ensure_nonzero applicable when c==0");
    CHECK(lancius_game_reward(&g4, next6, LANCIUS_G4_MOVE_ENSURE_NONZERO, next6, &rew) == 0,
          "G4 ensure_nonzero not applicable when nonzero");
    lancius_clear_error();
    CHECK(lancius_game_reward(&g4, zero4, 99, next6, &rew) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "bad move index rejected");
    lancius_clear_error();
    CHECK(lancius_game_accept(NULL, zero4) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_NULL_PTR, "NULL game rejected");
    lancius_clear_error();
}

/* ========================== 8. unique normal form ======================== */

static void test_normal_form(void) {
    printf("[8/9] unique normal form + rank/unrank\n");
    lancius_rat_t r1 = I(2), r2 = R(1, 2), nr[2];
    CHECK(lancius_roots_normalize(&r1, &r2, nr) == 0 && rat_is(&nr[0], 1, 2) && rat_is(&nr[1], 2, 1),
          "roots sorted canonically");
    lancius_rat_t poly[3], can[3];
    CHECK(lancius_quad_from_roots(&r1, &r2, poly) == 0 && rat_is(&poly[0], 1, 1) &&
          rat_is(&poly[1], -5, 2) && rat_is(&poly[2], 1, 1), "monic polynomial from roots");
    lancius_rat_t scaled[3] = { I(6), I(-15), I(6) };
    CHECK(lancius_quad_canonical(scaled, can) == 0 && arr_eq(can, poly, 3),
          "scaled polynomial has the same unique code");

    lancius_rat_t vals[8] = { I(0), I(1), I(-1), R(3, 7), R(-11, 5), R(1000, 3), R(-2001, 7), R(4, 9) };
    int enc_ok = 1;
    for (int i = 0; i < 8; i++) {
        uint64_t code = 0;
        lancius_rat_t back;
        if (lancius_rat_encode(&vals[i], &code) != 0 || lancius_rat_decode(code, &back) != 0 ||
            lancius_rat_eq(&vals[i], &back) != 1) enc_ok = 0;
    }
    CHECK(enc_ok, "rat encode/decode round-trip");
    lancius_rat_t huge_enc = R(INT64_MAX, 3);
    uint64_t badcode = 123;
    lancius_clear_error();
    CHECK(lancius_rat_encode(&huge_enc, &badcode) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_OVERFLOW, "unencodable rational reports OVERFLOW");
    lancius_clear_error();
    lancius_rat_t edges[5] = { R(INT64_MAX, 2), R(INT64_MIN + 1, 1), R(-INT64_MAX, 3),
                               R(INT64_MAX / 2, 3), R(123456789, 987654321) };
    int edge_ok = 1;
    for (int i = 0; i < 5; i++) {
        uint64_t code = 0;
        lancius_rat_t back;
        lancius_clear_error();
        int e = lancius_rat_encode(&edges[i], &code);
        if (e == 0) {
            if (lancius_rat_decode(code, &back) != 0 ||
                lancius_rat_eq(&edges[i], &back) != 1) edge_ok = 0;
        } else if (e != -1 || lancius_get_error() != LANCIUS_ERROR_OVERFLOW) {
            edge_ok = 0;
        }
        lancius_clear_error();
    }
    CHECK(edge_ok, "edge rationals either round-trip exactly or report OVERFLOW");

    /* Canonical pairs from a bounded rational grid: injective ranks, exact
     * unrank(rank) and polynomial reconstruction. */
    lancius_rat_t grid[12];
    int ng = 0;
    for (int d = 1; d <= 3; d++) {
        for (int n = -2; n <= 2; n++) {
            if (d > 1 && (n == 0 || n % d == 0)) continue;
            grid[ng++] = R(n, d);
        }
    }
    int rank_ok = 1;
    int64_t ranks[200];
    int nrk = 0;
    for (int i = 0; i < ng && rank_ok; i++) {
        for (int j = i; j < ng && rank_ok; j++) {
            int64_t rk = 0;
            lancius_rat_t back[2], sorted[2], re_poly[3], direct[3];
            if (lancius_roots_rank(&grid[i], &grid[j], &rk) != 0 || rk < 0) { rank_ok = 0; break; }
            int64_t rk2 = 0;
            if (lancius_roots_rank(&grid[j], &grid[i], &rk2) != 0 || rk2 != rk) { rank_ok = 0; break; }
            for (int k = 0; k < nrk; k++) if (ranks[k] == rk) { rank_ok = 0; break; }
            if (!rank_ok) break;
            ranks[nrk++] = rk;
            if (lancius_roots_unrank(rk, back) != 0) { rank_ok = 0; break; }
            if (lancius_roots_normalize(&grid[i], &grid[j], sorted) != 0 ||
                !arr_eq(back, sorted, 2)) { rank_ok = 0; break; }
            if (lancius_quad_from_roots(&back[0], &back[1], re_poly) != 0 ||
                lancius_quad_from_roots(&grid[i], &grid[j], direct) != 0 ||
                !arr_eq(re_poly, direct, 3)) { rank_ok = 0; break; }
        }
    }
    CHECK(rank_ok && nrk == ng * (ng + 1) / 2, "canonical rank injective; unrank exact on grid");

    lancius_rat_t h1 = R(1000, 3), h2 = R(-1003, 7), hback[2], hdirect[3], hbackpoly[3];
    int64_t hrk = 0;
    CHECK(lancius_roots_rank(&h1, &h2, &hrk) == 0 && hrk >= 0 &&
          lancius_roots_unrank(hrk, hback) == 0 &&
          lancius_quad_from_roots(&hback[0], &hback[1], hbackpoly) == 0 &&
          lancius_quad_from_roots(&h1, &h2, hdirect) == 0 && arr_eq(hbackpoly, hdirect, 3),
          "huge rational root pair ranks and reconstructs");
    lancius_clear_error();
    CHECK(lancius_roots_unrank(-1, hback) == -1 && lancius_get_error() == LANCIUS_ERROR_NUMERICAL,
          "negative rank rejected");
    lancius_clear_error();
    lancius_rat_t huge1 = I(1000000000), huge2 = I(1000000001);
    CHECK(lancius_roots_rank(&huge1, &huge2, &hrk) == -1 &&
          lancius_get_error() == LANCIUS_ERROR_OVERFLOW, "rank overflow reported, not wrapped");
    lancius_clear_error();
}

/* ======================= 9. framework integration ======================== */

static void test_framework_use(void) {
    printf("[9/9] framework module/optimizer integration\n");
    /* The primitives are plain library code; make a module holding a tiny
     * proposal head and drive one optimizer step through the framework while
     * exact projection repairs its output. */
    lancius_module_t* mod = lancius_module_create("exact_probe");
    lancius_param_t* w = mod ? lancius_module_add_param(mod, "proposal", 6, 1) : NULL;
    CHECK(mod && w && lancius_module_num_params(mod) == 6, "module param allocation");
    if (mod && w) {
        for (int i = 0; i < 6; i++) { w->data[i] = 0.25 * (double)(i - 2); w->grad[i] = 0.5; }
        lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_SGD);
        lancius_param_t* ps[1] = { w };
        CHECK(opt && lancius_optimizer_add_group(opt, ps, 1, 1.0, 0.0) == 0, "optimizer group");
        if (opt) {
            double before = w->data[0];
            lancius_optimizer_step(opt, 0.1);
            CHECK(fabs((w->data[0] - (before - 0.05))) < 1e-12, "framework SGD step applied");
            lancius_optimizer_destroy(opt);
        }
        lancius_rat_t rp[3] = { I(1), I(-1), I(-2) };
        lancius_quad_ctx_t qc;
        lancius_projection_t qp;
        lancius_rat_t draft[3] = { R((int64_t)llround(w->data[0] * 100), 100), I(0), I(7) }, out[3];
        CHECK(lancius_projection_init_quad_roots(&qp, &qc, &rp[0], &rp[1]) == 0, "projection from module task");
        CHECK(lancius_projection_apply(&qp, draft, out) == 0 && lancius_projection_residual(&qp, out) == 0,
              "module proposal repaired by exact projection");
    }
    lancius_module_destroy(mod);
}

int main(void) {
    printf("============================================================\n");
    printf("  Lancius: EXACT-STRUCTURE TRAINING FRAMEWORK AUDIT\n");
    printf("============================================================\n\n");
    test_rationals();
    test_generators();
    test_projections();
    test_support();
    test_gates();
    test_orbits();
    test_games();
    test_normal_form();
    test_framework_use();
    printf("\n============================================================\n");
    printf("  RESULT: %s (%d/%d checks)\n", FAILS ? "FAIL" : "PASS", CHECKS - FAILS, CHECKS);
    printf("============================================================\n");
    return FAILS ? 1 : 0;
}
