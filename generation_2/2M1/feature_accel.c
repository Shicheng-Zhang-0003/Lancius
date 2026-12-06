/*
 * feature_accel.c -- C accelerator for the I6/I7 sparse feature contract.
 *
 * The live verification path (generation_2/2M1/feature_extractor.py)
 * called verifier5.check() + row_features_i6() in pure Python per
 * candidate: Fraction equality per step, relative-error/log/sign
 * computation for ALL steps -- then kept only 7 predicate bits.
 * This routine computes exactly those bits (coords 50, 53, 55, 57,
 * 59, 60, 61 of the sparse row) with exact rational equality via
 * int64 numerator/denominator pairs cross-multiplied in __int128
 * (products of two int64 always fit: (9.2e18)^2 < 2^127).
 *
 * Contract mirrors tools/prm/verifier5.py:
 *   row_features_i6(algo, check(algo,params,steps,rep,struct), step_idx)
 * restricted to the sparse predicates.  struct_ok is computed by the
 * Python caller (few keys, Fraction equality kept in Python) and
 * passed in.  Returns 0 on success, -1 on bad arguments.
 *
 * Build:
 *   gcc -O3 -fPIC -shared -o generation_2/2M1/feature_accel.so \
 *       generation_2/2M1/feature_accel.c
 */

#include <stddef.h>
#include <string.h>

static int rat_eq(long long an, long long ad, long long bn, long long bd){
    __int128 lhs = (__int128)an * (__int128)bd;
    __int128 rhs = (__int128)bn * (__int128)ad;
    return lhs == rhs;
}

int lancius_sparse_predicates(
    const long long* step_num, const long long* step_den, size_t nsteps,
    const long long* rep_num, const long long* rep_den,
    const unsigned char* rep_present,
    int struct_ok, long step_idx, double* out65)
{
    size_t i;
    int final_exact = 0, undecidable = 0;
    long n_wrong = 0;
    double loc_exact = 1.0;

    if (!step_num || !step_den || !out65) return -1;
    if (nsteps > 0 && (!rep_num || !rep_den || !rep_present)) return -1;

    for (i = 0; i < 65; i++) out65[i] = 0.0;

    for (i = 0; i < nsteps; i++) {
        if (!rep_present[i]) { undecidable = 1; continue; }
        if (!rat_eq(rep_num[i], rep_den[i], step_num[i], step_den[i]))
            n_wrong++;
    }
    if (nsteps > 0) {
        size_t last = nsteps - 1;
        if (rep_present[last] &&
            rat_eq(rep_num[last], rep_den[last], step_num[last], step_den[last]))
            final_exact = 1;
    }
    if (step_idx >= 0 && (size_t)step_idx < nsteps) {
        size_t si = (size_t)step_idx;
        loc_exact = (rep_present[si] &&
                     rat_eq(rep_num[si], rep_den[si], step_num[si], step_den[si])) ? 1.0 : 0.0;
    }

    out65[50] = struct_ok ? 1.0 : 0.0;
    out65[53] = final_exact ? 1.0 : 0.0;
    out65[55] = undecidable ? 1.0 : 0.0;
    out65[57] = n_wrong > 0 ? 1.0 : 0.0;
    out65[59] = step_idx < 0 ? 1.0 : 0.0;
    out65[60] = (step_idx >= 0 && nsteps > 0 && (size_t)step_idx == nsteps - 1) ? 1.0 : 0.0;
    out65[61] = loc_exact;
    return 0;
}
