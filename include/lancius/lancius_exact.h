/**
 * @file lancius_exact.h
 * @brief Exact-structure training primitives for the Lancius training framework.
 *
 * Seven additive primitives that put exact symbolic structure into the
 * framework's training path (neural nets propose / rank / choose; exact
 * rational arithmetic checks, solves, projects, or repairs):
 *
 *   1. Generator-first output   lancius_generator_*  (free parameters ->
 *                               candidate, exact acceptance, diversity)
 *   2. Exact projection layer   lancius_projection_* (idempotent exact
 *                               projection P(P(x)) = P(x), residual measure)
 *   3. Basis / support solve    lancius_rat_solve + hermite support menu
 *                               (discrete support choice, exact linear solve)
 *   4. Exact gates              lancius_gate_* (decision tree over exact
 *                               predicates; quad case + hermite predicates)
 *   5. Orbit space              lancius_*_canonical / _section / _same_orbit
 *                               / conjugator (invariants + exact witnesses)
 *   6. Exact residual reward    lancius_exact_game_* (exact badness, dense
 *                               reward = badness drop, greedy expert)
 *   7. Unique normal form       canonical codes + Cantor rank/unrank
 *
 * Contract (mirrors lancius_train.h / lancius_framework.h):
 *  - Pure C11, FP64 doubles only at API edges, exact int64 rationals inside.
 *  - No abort/exit/assert. Bad pointers, invalid rationals (den <= 0),
 *    zero denominators and int64 overflow call lancius_set_error() and
 *    return an error code; results are never silently wrong.
 *  - Exactness is bounded by int64 storage. Intermediate products use
 *    128-bit integers; a result outside int64 reports LANCIUS_ERROR_OVERFLOW.
 *  - Predicate-style helpers return 1/0, or -1 on error. Action helpers
 *    return 0 on success, -1 on error, and 1 for a benign "no" where noted;
 *    a benign 1 return never sets an error.
 */
#ifndef LANCIUS_EXACT_H
#define LANCIUS_EXACT_H

#include "lancius/lancius_framework.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ======================= exact rational arithmetic ======================= */

/* Reduced fraction num/den with den > 0.  Construct through lancius_rat_set
 * (or the helpers below); den == 0 is invalid and reports NUMERICAL. */
typedef struct {
    int64_t num;
    int64_t den;
} lancius_rat_t;

/* Normalize num/den. Returns 0 ok, -1 error (den==0 -> NUMERICAL, overflow). */
int lancius_rat_set(lancius_rat_t* r, int64_t num, int64_t den);
lancius_rat_t lancius_rat_from_i64(int64_t v);

/* Exact arithmetic. out may alias a or b. 0 ok, -1 error. */
int lancius_rat_add(const lancius_rat_t* a, const lancius_rat_t* b, lancius_rat_t* out);
int lancius_rat_sub(const lancius_rat_t* a, const lancius_rat_t* b, lancius_rat_t* out);
int lancius_rat_mul(const lancius_rat_t* a, const lancius_rat_t* b, lancius_rat_t* out);
int lancius_rat_div(const lancius_rat_t* a, const lancius_rat_t* b, lancius_rat_t* out);
int lancius_rat_neg(const lancius_rat_t* a, lancius_rat_t* out);

/* cmp/sign: -1, 0, +1; on error sets the error and returns 0. */
int lancius_rat_cmp(const lancius_rat_t* a, const lancius_rat_t* b);
int lancius_rat_sign(const lancius_rat_t* a);
/* Predicates: 1/0, or -1 on error. */
int lancius_rat_is_zero(const lancius_rat_t* a);
int lancius_rat_eq(const lancius_rat_t* a, const lancius_rat_t* b);
/* 1 iff a >= 0 and num and den are perfect squares; 0 otherwise; -1 error. */
int lancius_rat_is_square(const lancius_rat_t* a);
/* Exact square root. 0 ok, 1 not a rational square (out untouched, no error
 * is set), -1 error. */
int lancius_rat_sqrt(const lancius_rat_t* a, lancius_rat_t* out);
double lancius_rat_to_double(const lancius_rat_t* a);

/* Exact linear solve A x = b for square n x n (n in 1..12).
 * Returns 1 with x filled, 0 if A is singular, -1 on error. */
int lancius_rat_solve(size_t n, const lancius_rat_t* A, const lancius_rat_t* b,
                      lancius_rat_t* x);

/* ========================= 1. generator-first ============================ */

#define LANCIUS_QUAD_GEN_SCALE 0          /* p = z*(x-r1)*(x-r2), free z != 0 */
#define LANCIUS_QUAD_GEN_MONIC 1          /* p = (x-r1)*(x-r2), no free params */
#define LANCIUS_QUAD_GEN_PRIMITIVE_INT 2  /* primitive integer form (no free) */

typedef struct {
    lancius_rat_t r1, r2;
    int kind;
} lancius_quad_gen_ctx_t;

#define LANCIUS_MAT_GEN_AFFINE 0     /* free a,b: b!=0, a*(T-a)!=D */
#define LANCIUS_MAT_GEN_CONJ 1       /* free P in GL2: P*C*P^-1, C companion */
#define LANCIUS_MAT_GEN_COMPANION 2  /* [[0,-D],[1,T]] */
#define LANCIUS_MAT_GEN_TRANSPOSE 3  /* [[0,1],[-D,T]] */
#define LANCIUS_MAT_GEN_SCALED 4     /* [[0,2],[-D/2,T]], needs D != 0 */

typedef struct {
    lancius_rat_t T, D;
    int form;
} lancius_mat_gen_ctx_t;

/* domain: 1 in domain, 0 excluded, -1 error.
 * expand: 0 ok, 1 excluded/invalid, -1 error.
 * accept: 1 accepted, 0 rejected, -1 error. */
typedef int (*lancius_gen_domain_fn)(void* ctx, const lancius_rat_t* z, size_t nz);
typedef int (*lancius_gen_expand_fn)(void* ctx, const lancius_rat_t* z, size_t nz,
                                     lancius_rat_t* out, size_t nout);
typedef int (*lancius_gen_accept_fn)(void* ctx, const lancius_rat_t* out, size_t nout);

typedef struct lancius_generator {
    const char* name;
    size_t nz;    /* number of free parameters */
    size_t nout;  /* candidate length */
    void* ctx;    /* caller-owned context */
    lancius_gen_domain_fn domain;
    lancius_gen_expand_fn expand;
    lancius_gen_accept_fn accept;
} lancius_generator_t;

/* Init fills gen and the caller-owned ctx; the context must outlive gen. */
int lancius_gen_init_quad_roots(lancius_generator_t* gen, lancius_quad_gen_ctx_t* ctx,
                                const lancius_rat_t* r1, const lancius_rat_t* r2, int kind);
/* Exact symbolic check of the built-in quad generator identity: coefficients
 * are validated as linear functions of z at independent z values plus the
 * exact acceptance relation; PRIMITIVE_INT also checks integer/primitive. */
int lancius_gen_quad_roots_symbolic_verify(const lancius_rat_t* r1, const lancius_rat_t* r2,
                                           int kind);

/* Matrix spectrum generators for trace T and determinant D. AFFINE samples
 * free (a,b) with K=a(T-a)-D != 0; CONJ samples free invertible P and rejects
 * outputs with zero b or c; COMPANION and TRANSPOSE are fixed forms and
 * SCALED samples a free draft that it scales to det D. COMPANION, TRANSPOSE
 * and SCALED require D != 0 (NUMERICAL otherwise). */
int lancius_gen_init_matrix(lancius_generator_t* gen, lancius_mat_gen_ctx_t* ctx,
                            const lancius_rat_t* T, const lancius_rat_t* D, int form);
/* Exact acceptance for a 2x2 spectrum candidate: trace T, det D, b != 0, c != 0. */
int lancius_mat_accept(const lancius_rat_t* T, const lancius_rat_t* D,
                       const lancius_rat_t* m);

/* Sample free parameters with rng, reject the excluded domain (max_tries
 * attempts), expand, and write out. Returns 1 sampled, 0 no domain hit, -1 error.
 * The caller checks acceptance with gen->accept (lancius_generator_verify does). */
int lancius_generator_sample(const lancius_generator_t* gen, lancius_rng_t* rng,
                             lancius_rat_t* out, int max_tries);
/* 1 iff every sampled candidate is accepted, 0 if any sample was rejected or
 * the domain produced no sample, -1 error. */
int lancius_generator_verify(const lancius_generator_t* gen, size_t trials, lancius_rng_t* rng);
/* Number of distinct accepted candidates over `trials` samples (exact
 * rational equality). Free parameters should yield distinct witnesses.
 * Returns 0 ok, -1 error. */
int lancius_generator_distinct(const lancius_generator_t* gen, size_t trials,
                               lancius_rng_t* rng, size_t* unique_out);

/* ======================== 2. exact projection layer ====================== */

typedef int (*lancius_project_fn)(void* ctx, const lancius_rat_t* in, lancius_rat_t* out,
                                  size_t n);
typedef int (*lancius_project_residual_fn)(void* ctx, const lancius_rat_t* x, size_t n);

typedef struct lancius_projection {
    size_t n;
    void* ctx;
    lancius_project_fn project;      /* 0 ok, -1 error; out may alias in */
    lancius_project_residual_fn residual; /* exact badness >= 0, 0 = accepted, -1 error */
} lancius_projection_t;

typedef struct {
    lancius_rat_t r1, r2;
} lancius_quad_ctx_t;

int lancius_projection_init_quad_roots(lancius_projection_t* p, lancius_quad_ctx_t* ctx,
                                       const lancius_rat_t* r1, const lancius_rat_t* r2);
int lancius_projection_init_matrix(lancius_projection_t* p, lancius_mat_gen_ctx_t* ctx,
                                   const lancius_rat_t* T, const lancius_rat_t* D);

int lancius_projection_apply(const lancius_projection_t* p, const lancius_rat_t* in,
                             lancius_rat_t* out);
int lancius_projection_residual(const lancius_projection_t* p, const lancius_rat_t* x);
/* 1 iff P(P(x)) == P(x) and residual(P(x)) == 0 on all sampled inputs,
 * including the residual-0 check; 0 otherwise; -1 error. */
int lancius_projection_check_idempotent(const lancius_projection_t* p, lancius_rng_t* rng,
                                        size_t trials, size_t* checked_out);

/* ==================== 3. basis / support prediction ====================== */

/* Two-point quadratic interpolation p(t0)=u, p(t1)=v over two candidate
 * supports.  Each support drops one coefficient and is solved exactly:
 *   T2T: p = c2 t^2 + c1 t     (c0 = 0), singular iff t0*t1*(t1-t0) == 0
 *   T2_1: p = c2 t^2 + c0      (c1 = 0), singular iff t0^2 - t1^2 == 0
 * Tasks have t0 != t1; at least one support is valid for every such task. */
#define LANCIUS_HERMITE_SUPPORT_T2T 0
#define LANCIUS_HERMITE_SUPPORT_T2_1 1
#define LANCIUS_HERMITE_NSUPPORTS 2

typedef struct {
    lancius_rat_t t0, t1, u, v;
} lancius_hermite_ctx_t;

/* Exact predicates for support selection (t0 != t1 assumed by the tasks):
 * pred[0] = (t0 == 0 || t1 == 0), pred[1] = (t0 + t1 == 0). 0 ok, -1 error. */
int lancius_hermite_predicates(const lancius_hermite_ctx_t* ctx, int pred[2]);
/* Bitmask of structurally valid supports (bit s set iff the 2x2 basis
 * determinant is nonzero). Depends only on t0,t1 (u,v are not inspected, so
 * the mask cannot overflow on task values). Returns mask >= 0, -1 error. */
int lancius_support_hermite_mask(const lancius_hermite_ctx_t* ctx);
/* Predict support -> exact 2x2 solve -> embed -> exact acceptance
 * (p(t0)=u, p(t1)=v, p nonzero). Returns 1 accepted, 0 invalid support or
 * rejected candidate, -1 error. out[3] is ascending (c0, c1, c2). */
int lancius_support_hermite_solve(const lancius_hermite_ctx_t* ctx, int support,
                                  lancius_rat_t out[3]);
/* Horner evaluation, c[0..ncoef-1] ascending. 0 ok, -1 error. */
int lancius_poly_eval(const lancius_rat_t* c, size_t ncoef, const lancius_rat_t* t,
                      lancius_rat_t* out);

/* ====================== 4. exact gates / decision tree =================== */

typedef struct {
    int pred;   /* predicate index >= 0, or -1 for a leaf */
    int left;   /* child for predicate == 0 */
    int right;  /* child for predicate == 1 */
    int label;  /* leaf label (used when pred < 0) */
} lancius_gate_node_t;

typedef struct lancius_gate_tree {
    lancius_gate_node_t* nodes; /* owned */
    int nnodes, cap;
    int root;                   /* -1 when empty */
    int max_depth;
    int nfeat;
} lancius_gate_tree_t;

/* tree must be zero-initialized or built by lancius_gate_fit. */
void lancius_gate_tree_free(lancius_gate_tree_t* tree);
/* Fit a discrete decision tree over 0/1 predicate columns X [nsamples, nfeat]
 * to nonnegative labels y [nsamples] (labels < 1024). Split selection uses
 * exact integer Gini comparison (no floating point), ties to lowest feature.
 * max_depth in 1..12. Returns 0 ok, -1 error. */
int lancius_gate_fit(lancius_gate_tree_t* tree, const int* X, const int* y,
                     size_t nsamples, int nfeat, int max_depth);
/* Evaluate the tree on precomputed exact predicate values. Returns leaf label
 * >= 0, or -1 on error (NULL tree or pred_values, empty tree, bad feature
 * value). */
int lancius_gate_eval(const lancius_gate_tree_t* tree, const int* pred_values);
int lancius_gate_depth(const lancius_gate_tree_t* tree);

/* Quadratic classification over exact rationals a*x^2 + b*x + c, a != 0:
 *   0 = two distinct rational roots (Delta > 0 and a square)
 *   1 = double rational root         (Delta == 0)
 *   2 = two irrational real roots    (Delta > 0, not a square)
 *   3 = no real roots                (Delta < 0) */
int lancius_quad_case(const lancius_rat_t* a, const lancius_rat_t* b, const lancius_rat_t* c);
/* Exact predicates: pred[0]=(Delta<0), pred[1]=(Delta==0), pred[2]=(Delta>0
 * and square). Returns 0 ok, -1 error. */
int lancius_quad_predicates(const lancius_rat_t* a, const lancius_rat_t* b,
                            const lancius_rat_t* c, int pred[3]);
/* Produce label + exact certificate: case 0 -> the two roots (ordered),
 * case 1 -> the root, case 2 -> floor(sqrt(Delta)) as integer rational,
 * case 3 -> Delta. Returns 0 ok, -1 error. */
int lancius_quad_solve(const lancius_rat_t* a, const lancius_rat_t* b, const lancius_rat_t* c,
                       int* case_out, lancius_rat_t* cert1, lancius_rat_t* cert2);
/* Exact certificate check against the label and the coefficients.
 * Returns 1 valid, 0 invalid, -1 error. */
int lancius_quad_check_cert(const lancius_rat_t* a, const lancius_rat_t* b,
                            const lancius_rat_t* c, int case_label,
                            const lancius_rat_t* cert1, const lancius_rat_t* cert2);

/* ============================ 5. orbit space ============================= */

/* Nonzero quadratic coefficient vector p=(A,B,C), A != 0, modulo scaling:
 * canonical monic code (1, B/A, C/A) (0 ok, 1 invalid A==0, -1 error),
 * section z*canon for z != 0 (0 ok, 1 z==0, -1 error), and orbit equality
 * (1 same, 0 different or invalid A==0, -1 error). */
int lancius_quad_canonical(const lancius_rat_t p[3], lancius_rat_t canon[3]);
int lancius_quad_section(const lancius_rat_t canon[3], const lancius_rat_t* z,
                         lancius_rat_t out[3]);
int lancius_quad_same_orbit(const lancius_rat_t p[3], const lancius_rat_t q[3]);

/* 2x2 matrices modulo GL2 conjugation.  Invariants: trace, determinant and
 * the scalar flag (b == c == 0 and a == d).  Canonical form is lambda*I when
 * scalar and the companion matrix [[0,-D],[1,T]] otherwise. */
typedef struct {
    lancius_rat_t T, D;
    int is_scalar;
} lancius_mat_invariants_t;

int lancius_mat2_invariants(const lancius_rat_t m[4], lancius_mat_invariants_t* inv);
int lancius_mat2_companion(const lancius_rat_t* T, const lancius_rat_t* D,
                           lancius_rat_t out[4]);
int lancius_mat2_canonical(const lancius_rat_t m[4], lancius_rat_t canon[4]);
int lancius_mat2_same_orbit(const lancius_rat_t m[4], const lancius_rat_t n[4]);
/* P * M * P^-1. Returns 0 ok, 1 singular P, -1 error. */
int lancius_mat2_conjugate(const lancius_rat_t P[4], const lancius_rat_t M[4],
                           lancius_rat_t out[4]);
/* Exact orbit section: canonical form + free P in GL2 -> P*canon*P^-1.
 * Returns 0 ok, 1 singular P, -1 error. */
int lancius_mat2_orbit_section(const lancius_rat_t canon[4], const lancius_rat_t z[4],
                               lancius_rat_t out[4]);
/* Exact conjugator P = [v, M v] for a cyclic vector v, so P^-1 * M * P =
 * companion; scalar matrices get P = I and is_scalar_out = 1.
 * Returns 1 success, 0 impossible, -1 error. */
int lancius_mat2_conjugator(const lancius_rat_t m[4], lancius_rat_t P[4],
                            int* is_scalar_out);

/* ================== 6. exact residual as dense reward descent ============ */

/* state -> move -> next; apply returns 1 applied, 0 not applicable, -1 error.
 * penalty returns exact badness >= 0 (0 = accepted), -1 error. */
typedef int (*lancius_game_apply_fn)(void* ctx, const lancius_rat_t* state, int move,
                                     lancius_rat_t* next);
typedef int (*lancius_game_penalty_fn)(void* ctx, const lancius_rat_t* state);

typedef struct lancius_exact_game {
    const char* name;
    size_t nstate;
    int nmoves;
    void* ctx;
    lancius_game_apply_fn apply;
    lancius_game_penalty_fn penalty;
} lancius_exact_game_t;

/* G3 poly-value game (matches the 2MC5 G3 checker semantics):
 * state = p(3 coeffs ascending) ++ q(3 coeffs ascending), nstate=6.
 * penalty = [p(t0)!=u] + [q(t0)!=v] + [p zero] + [q zero]
 *           + [distinct && p,q nonzero && q proportional to p]. */
#define LANCIUS_G3_MOVE_FIX_VALUES 0
#define LANCIUS_G3_MOVE_FIX_ZERO 1
#define LANCIUS_G3_MOVE_BREAK_PROP1 2  /* q += (t - t0) */
#define LANCIUS_G3_MOVE_BREAK_PROP2 3  /* q += (t^2 - t0^2) */
#define LANCIUS_G3_NMOVES 4

typedef struct {
    lancius_rat_t t0, u, v;
    int distinct;
} lancius_g3_game_ctx_t;

int lancius_game_init_g3(lancius_exact_game_t* game, lancius_g3_game_ctx_t* ctx,
                         const lancius_rat_t* t0, const lancius_rat_t* u,
                         const lancius_rat_t* v, int distinct);

/* G4 matrix-spectrum game (matches the 2MC5 G4 checker semantics):
 * state = (a,b,c,d), nstate=4.
 * penalty = [a+d!=T] + [a*d-b*c!=D] + [b==0] + [c==0]. */
#define LANCIUS_G4_MOVE_FIX_TRACE 0
#define LANCIUS_G4_MOVE_FIX_DET 1
#define LANCIUS_G4_MOVE_ENSURE_NONZERO 2
#define LANCIUS_G4_NMOVES 3

typedef struct {
    lancius_rat_t T, D;
} lancius_g4_game_ctx_t;

int lancius_game_init_g4(lancius_exact_game_t* game, lancius_g4_game_ctx_t* ctx,
                         const lancius_rat_t* T, const lancius_rat_t* D);

/* 1 accepted (penalty == 0), 0 not accepted, -1 error. */
int lancius_game_accept(const lancius_exact_game_t* game, const lancius_rat_t* state);
/* Apply move, write next state and dense reward = penalty(state) -
 * penalty(next) (positive when the move reduces exact badness).
 * Returns 1 applied, 0 not applicable (next/reward untouched), -1 error. */
int lancius_game_reward(const lancius_exact_game_t* game, const lancius_rat_t* state,
                        int move, lancius_rat_t* next, double* reward_out);
/* Greedy exact expert: best improving move (largest reward, ties to lowest
 * move index). Returns 1 with move/reward set, 0 if no move improves
 * (state accepted or stuck), -1 error. */
int lancius_game_expert_move(const lancius_exact_game_t* game, const lancius_rat_t* state,
                             int* move_out, double* reward_out);

/* ========================= 7. unique normal form ========================= */

/* Quadratic-from-roots canonical code: sorted root pair (r1 <= r2) and the
 * unique monic polynomial (1, -(r1+r2), r1*r2). */
int lancius_roots_normalize(const lancius_rat_t* r1, const lancius_rat_t* r2,
                            lancius_rat_t out[2]);
int lancius_quad_from_roots(const lancius_rat_t* r1, const lancius_rat_t* r2,
                            lancius_rat_t out[3]);
/* Injective exact encoding of a rational into uint64 and its inverse.
 * Returns 0 ok, -1 error (OVERFLOW if the code does not fit in uint64).
 * decode reports OVERFLOW if the code maps outside the int64 rational range. */
int lancius_rat_encode(const lancius_rat_t* r, uint64_t* out);
int lancius_rat_decode(uint64_t code, lancius_rat_t* out);
/* Canonical (sorted) root-pair rank: injective int64 Cantor pair of the two
 * rational encodings. unrank(rank(r1,r2)) is the sorted root pair; rank is a
 * left inverse of unrank on its image (ranks outside the image still decode,
 * to the sorted pair). 0 ok, -1 error (negative rank / overflow). */
int lancius_roots_rank(const lancius_rat_t* r1, const lancius_rat_t* r2, int64_t* rank_out);
int lancius_roots_unrank(int64_t rank, lancius_rat_t out[2]);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_EXACT_H */
