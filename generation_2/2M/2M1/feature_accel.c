/*
 * feature_accel.c -- C accelerator for the I6/I7 sparse feature contract.
 *
 * The live verification path (generation_2/2M/2M1/feature_extractor.py)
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
 *   gcc -O3 -fPIC -shared -o generation_2/2M/2M1/feature_accel.so \
 *       generation_2/2M/2M1/feature_accel.c
 */

#include <stddef.h>
#include <string.h>
#include <math.h>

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

/*
 * Full verifier5.check() per-step + aggregate computation.
 * Mirrors tools/prm/verifier5.py:check exactly for the per-step fields
 * and step-derived aggregates (struct/coef metrics are computed by the
 * Python caller, which owns the Fraction-valued structure dicts).
 * Missing steps: exact=0, rel=1.0, logrel=0.0, sign=0.0 (verifier5
 * constants).  rel uses long-double intermediates; Python computes
 * the exact rational then rounds to double -- differences, when any,
 * are ~1ulp (the sparse I6 row only consumes exactness predicates,
 * which are exact here).
 *
 * agg[8] = {final_exact, final_rel, frac_exact, undecidable,
 *           max_rel, mean_rel, n_wrong, n_missing}
 */
int lancius_check_full(
    const long long* step_num, const long long* step_den, size_t nsteps,
    const long long* rep_num, const long long* rep_den,
    const unsigned char* rep_present,
    double* per_rel, double* per_logrel, double* per_sign,
    unsigned char* per_exact, double* agg)
{
    size_t i;
    long n_wrong = 0, n_missing = 0;
    long present_exact = 0, present = 0;
    double max_rel = 0.0, sum_rel = 0.0;
    double final_rel = 1.0;
    int final_exact = 0;

    if (!step_num || !step_den || !per_rel || !per_logrel || !per_sign ||
        !per_exact || !agg) return -1;
    if (nsteps > 0 && (!rep_num || !rep_den || !rep_present)) return -1;

    for (i = 0; i < nsteps; i++) {
        if (!rep_present[i]) {
            per_exact[i] = 0;
            per_rel[i] = 1.0;
            per_logrel[i] = 0.0;
            per_sign[i] = 0.0;
            n_missing++;
            continue;
        }
        present++;
        int eq = rat_eq(rep_num[i], rep_den[i], step_num[i], step_den[i]);
        per_exact[i] = eq ? 1 : 0;
        if (eq) present_exact++;
        else n_wrong++;
        long double expv = (long double)step_num[i] / (long double)step_den[i];
        long double gotv = (long double)rep_num[i] / (long double)rep_den[i];
        long double denom = fabsl(expv) != 0.0L ? fabsl(expv) : 1.0L;
        long double rel = fabsl(gotv - expv) / denom;
        double reld = rel > 1e6L ? 1e6 : (double)rel;
        per_rel[i] = reld;
        per_logrel[i] = log1p(reld < 1e12 ? reld : 1e12);
        per_sign[i] = ((rep_num[i] >= 0) == (step_num[i] >= 0)) ? 1.0 : -1.0;
        sum_rel += reld;
        if (present == 1 || reld > max_rel) max_rel = reld;
        if (i == nsteps - 1) {
            final_exact = eq;
            final_rel = reld;
        }
    }
    if (nsteps == 0) {
        max_rel = 1.0;
    }
    agg[0] = final_exact ? 1.0 : 0.0;
    agg[1] = final_rel;
    agg[2] = nsteps ? (double)present_exact / (double)nsteps : 0.0;
    agg[3] = n_missing > 0 ? 1.0 : 0.0;
    agg[4] = present ? max_rel : 1.0;
    agg[5] = present ? sum_rel / (double)present : 1.0;
    agg[6] = (double)n_wrong;
    agg[7] = (double)n_missing;
    return 0;
}
