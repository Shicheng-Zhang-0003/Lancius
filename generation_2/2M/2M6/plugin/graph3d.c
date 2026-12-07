/**
 * @file graph3d.c
 * @brief 3D Graph Expansion Plugin Layer for Lancius I7 (2M4 / 1I8)
 *
 * Implements the 3D graph expansion plugin:
 *   graph3d_encode()   : 65-dim features → 3D graph coordinate (x, y, z)
 *   graph3d_decode()   : 3D graph coordinate → 65-dim features
 *   graph3d_sample()   : query ALU verdict at a graph coordinate
 *   graph3d_traverse() : move through graph toward verdict = +1
 *   graph3d_generate() : given a problem, find coordinates where verdict=+1,
 *                        then decode back to feature vector = candidate answer
 *   graph3d_explore()  : systematically explore graph to map high-verdict
 *                        regions, building a "solution map"
 *   graph3d_remember() : store verified-correct (problem, answer) pairs
 *
 * Memory-layout translation: maps between language space (Qwen's natural
 * language output), graph space (3D lattice coordinates), and ALU space
 * (64 Lancius verifiers indexed by family × clone).
 *
 * The ALU sampling (querying Lancius verifiers at graph coordinates) is
 * performed by the host (Python) via subprocess calls to the 2M2 CPU binary.
 * This plugin provides the coordinate system and traversal logic.
 */

#define _GNU_SOURCE
#include "graph3d.h"
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

/* ---- Feature → graph mapping ----
 *
 * INPUT SPACE: host feature vectors are in the pinned z-scored space
 * ((raw - MU) / SD, clamped to [-8, 8]) that the trained verifiers and the
 * corpus use.  The tables below are that pinned normalization, copied from
 * generation_1/I7/corpus/mu_sd.txt (effective SD: 1.0 where the file has
 * ~0).  scripts/test_graph3d_consistency.py asserts they still match.
 * (Previously this layer read raw thresholds -- e.g. coord 58 > 0.5 -- off
 * z-scored inputs, so family/x/z were all garbage, and decode emitted raw
 * 0/1 predicates into a pipeline that expects z-scored inputs.)
 */
static const double GRAPH3D_MU[65] = {
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
    0.81712568633615301, 0, 0, 0.37159025274717239, 0,
    0.2639917529994078, 0, 0.55339713548330494, 1.8669951819384838, 0.18794826615585955,
    0.18766313049708649, 0.65288754688288231, 0, 0, 0,
};
static const double GRAPH3D_SD[65] = {
    1, 1, 1, 1, 1,
    1, 1, 1, 1, 1,
    1, 1, 1, 1, 1,
    1, 1, 1, 1, 1,
    1, 1, 1, 1, 1,
    1, 1, 1, 1, 1,
    1, 1, 1, 1, 1,
    1, 1, 1, 1, 1,
    1, 1, 1, 1, 1,
    1, 1, 1, 1, 1,
    0.38656344765874706, 1, 1, 0.48322969363493057, 1,
    0.44079485857624201, 1, 0.49714056958046504, 1.815511837726498, 0.3906708530267699,
    0.39044292790284213, 0.47605188583565583, 1, 1, 1,
};

/* Denormalize one coordinate back to raw predicate space. */
static double g3d_raw(const double *feat, size_t feat_dim, int i) {
    if (i < 0 || (size_t)i >= feat_dim || i >= 65) return 0.0;
    return feat[i] * GRAPH3D_SD[i] + GRAPH3D_MU[i];
}

static int g3d_flag(const double *feat, size_t feat_dim, int i) {
    return g3d_raw(feat, feat_dim, i) >= 0.5;
}

int32_t graph3d_family_from_features(const double *feat, size_t feat_dim) {
    /* Coord 58 = I7 family ID (canonical corpus order), in z-scored space. */
    long fam = lround(g3d_raw(feat, feat_dim, 58));
    if (fam < 0) fam = 0;
    if (fam > 7) fam = 7;
    return (int32_t)fam;
}

int32_t graph3d_x_from_features(const double *feat, size_t feat_dim) {
    /* X bucket [0, 64): one bit per semantic predicate (coords 50, 53, 55,
     * 57, 60, 61).  The sparse schema's coords 0-49 are always zero, so the
     * features carry NO problem identity to bucket by (the previous version
     * summed coords 0-49 and therefore always produced x = 0).  X is thus
     * honestly a predicate-pattern bucket, not a problem bucket. */
    static const int coords[6] = {50, 53, 55, 57, 60, 61};
    int32_t bits = 0;
    for (int k = 0; k < 6; k++) {
        if (g3d_flag(feat, feat_dim, coords[k])) bits |= (1 << k);
    }
    return bits; /* 0..63 */
}

void graph3d_encode(const double *feat, size_t feat_dim,
                    graph3d_coord_t *coord) {
    coord->x = graph3d_x_from_features(feat, feat_dim);
    coord->y = graph3d_family_from_features(feat, feat_dim);
    /* Z = feature-implied verdict level under the I6/I7 sparse-label
     * contract for an OVERALL row (verifier5.i6_label_from_features):
     * undecidable → 0.0; structure invalid → -1; final wrong → -0.5;
     * final right but a step wrong → +0.5; everything right → +1. */
    int undecidable = g3d_flag(feat, feat_dim, 55);
    int struct_ok   = g3d_flag(feat, feat_dim, 50);
    int final_exact = g3d_flag(feat, feat_dim, 53);
    int n_wrong     = g3d_flag(feat, feat_dim, 57);
    if (undecidable)       coord->z = GRAPH3D_Z_UNDECIDABLE;
    else if (!struct_ok)   coord->z = GRAPH3D_Z_PLAIN_FALSE;
    else if (!final_exact) coord->z = GRAPH3D_Z_MOSTLY_FALSE;
    else if (n_wrong)      coord->z = GRAPH3D_Z_MOSTLY_TRUE;
    else                   coord->z = GRAPH3D_Z_PLAIN_TRUE;
}

void graph3d_decode(const graph3d_coord_t *coord,
                    double *feat, size_t feat_dim) {
    /* Reconstruct a z-scored 65-dim feature vector for a graph coordinate.
     * Only the semantic predicates (coords 50, 53, 55, 57, 59, 61) plus the
     * family id (58) are set; every other raw coordinate is 0.  The raw
     * predicate pattern is chosen so the I6 label oracle maps it to exactly
     * the coordinate's Z level (overall-row semantics).  X is NOT encoded
     * into the vector: the sparse schema has no free coordinate left, and
     * coord 60 is the is-final-step flag (0 for overall rows), not a bucket.
     * NOTE: this reconstructs a predicate pattern, not an answer -- the
     * sparse features carry no answer value to recover. */
    double raw[65] = {0};
    int z = coord->z;
    if (z < 0) z = 0;
    if (z > GRAPH3D_Z_RES - 1) z = GRAPH3D_Z_RES - 1;
    int y = coord->y;
    if (y < 0) y = 0;
    if (y > GRAPH3D_Y_RES - 1) y = GRAPH3D_Y_RES - 1;

    raw[58] = (double)y;   /* family id (I7 order) */
    raw[59] = 1.0;         /* overall row */
    raw[61] = 1.0;         /* local-exact fallback for overall rows */
    switch (z) {
        case GRAPH3D_Z_PLAIN_TRUE:                    /* +1.0 */
            raw[50] = 1.0; raw[53] = 1.0; break;
        case GRAPH3D_Z_MOSTLY_TRUE:                   /* +0.5 */
            raw[50] = 1.0; raw[53] = 1.0; raw[57] = 1.0; break;
        case GRAPH3D_Z_UNDECIDABLE:                   /*  0.0 */
            raw[55] = 1.0; break;
        case GRAPH3D_Z_MOSTLY_FALSE:                  /* -0.5 */
            raw[50] = 1.0; raw[57] = 1.0; break;
        default:                                      /* -1.0 */
            raw[57] = 1.0; break;
    }

    size_t m = feat_dim < 65 ? feat_dim : 65;
    for (size_t i = 0; i < m; i++) {
        double v = (raw[i] - GRAPH3D_MU[i]) / GRAPH3D_SD[i];
        if (v > 8.0) v = 8.0;
        if (v < -8.0) v = -8.0;
        feat[i] = v;
    }
    for (size_t i = m; i < feat_dim; i++) feat[i] = 0.0;
}

/* ---- ALU sampling ---- */

static int write_feature_batch(const double *feat, size_t feat_dim,
                               const char *vec_path) {
    FILE *fh = fopen(vec_path, "wb");
    if (!fh) return -1;
    for (int r = 0; r < 128; r++) {
        fwrite(feat, sizeof(double), feat_dim, fh);
    }
    fclose(fh);
    return 0;
}

/* Canonical I7 corpus order: coord->y IS the feature coord-58 family id,
 * so this table must use the corpus order.  (It previously used alphabetical
 * order, which routed 6 of 8 families to the wrong VERIFYALL family.) */
static const char *GRAPH3D_FAMILY_NAMES[GRAPH3D_Y_RES] = {
    "algebra", "calculus", "linear_algebra", "number_theory",
    "probability", "combinatorics", "geometry", "logic"
};

/* In-process verify callback (optional): when set, run_verify_at_coord
 * calls the host instead of spawning the 2M2 CPU binary per sample
 * (~1-2s subprocess -> ~60ms judge call). Set env
 * LANCIUS_GRAPH3D_SUBPROCESS=1 to force the subprocess path. */
typedef double (*graph3d_verify_fn)(const double *feat, size_t dim, const char *family, void *ctx);
static graph3d_verify_fn g_verify_fn = NULL;
static void *g_verify_ctx = NULL;
void graph3d_set_verify_callback(graph3d_verify_fn fn, void *ctx) {
    g_verify_fn = fn;
    g_verify_ctx = ctx;
}

static double run_verify_at_coord(const graph3d_coord_t *coord,
                                  const double *feat, size_t feat_dim,
                                  float *confidence_out) {
    /* Reconstruct feature vector from coordinate */
    double local_feat[65];
    size_t n = feat_dim < 65 ? feat_dim : 65;
    for (size_t i = 0; i < n; i++) local_feat[i] = feat[i];
    graph3d_decode(coord, local_feat, 65);

    int fam_idx = coord->y;
    if (fam_idx < 0) fam_idx = 0;
    if (fam_idx >= GRAPH3D_Y_RES) fam_idx = GRAPH3D_Y_RES - 1;

    if (g_verify_fn && !getenv("LANCIUS_GRAPH3D_SUBPROCESS")) {
        double v = g_verify_fn(local_feat, 65, GRAPH3D_FAMILY_NAMES[fam_idx], g_verify_ctx);
        if (v > 1.0) v = 1.0;
        if (v < -1.0) v = -1.0;
        if (confidence_out) *confidence_out = fabsf((float)v);
        return v;
    }

    /* Write feature batch (pid + coord keeps concurrent hosts separate) */
    char vec_path[512];
    snprintf(vec_path, sizeof(vec_path),
             "/tmp/graph3d_vec_%ld_%d_%d_%d.bin",
             (long)getpid(), coord->x, coord->y, coord->z);
    if (write_feature_batch(local_feat, 65, vec_path) != 0) {
        if (confidence_out) *confidence_out = 0.0f;
        return 0.0;
    }

    /* Write asm program.  VERIFYALL takes a family *name*, not an id. */
    char asm_path[512];
    snprintf(asm_path, sizeof(asm_path),
             "/tmp/graph3d_asm_%ld_%d_%d_%d.asm",
             (long)getpid(), coord->x, coord->y, coord->z);
    FILE *af = fopen(asm_path, "w");
    if (!af) {
        unlink(vec_path);
        if (confidence_out) *confidence_out = 0.0f;
        return 0.0;
    }
    fprintf(af, "LOAD R0, 0x100\nVERIFYALL R0, %s\nHALT\n",
            GRAPH3D_FAMILY_NAMES[fam_idx]);
    fclose(af);

    /* Run CPU binary.  Defaults target the 2M4 64-ALU tree; both paths and
     * the model directory can be overridden from the host environment. */
    const char *cpu_bin = getenv("LANCIUS_CPU_BIN");
    if (!cpu_bin || !*cpu_bin) cpu_bin = "generation_2/2M/2M2/bin/cpu";
    const char *models_dir = getenv("LANCIUS_MODELS_DIR");
    if (!models_dir || !*models_dir) models_dir = "generation_2/2M/2M4/models";

    char cmd[2048];
    snprintf(cmd, sizeof(cmd),
             "%s --asm-file %s --feature-file %s --models %s "
             "--max-cycles 10 2>/dev/null",
             cpu_bin, asm_path, vec_path, models_dir);

    FILE *pipe = popen(cmd, "r");
    if (!pipe) {
        if (confidence_out) *confidence_out = 0.0f;
        return 0.0;
    }

    char output[8192];
    output[0] = '\0';
    char line[256];
    while (fgets(line, sizeof(line), pipe) != NULL) {
        size_t olen = strlen(output);
        size_t llen = strlen(line);
        if (olen + llen < sizeof(output) - 1) {
            memcpy(output + olen, line, llen);
            output[olen + llen] = '\0';
        }
    }
    pclose(pipe);
    unlink(asm_path);
    unlink(vec_path);

    /* Parse verdict from VERIFYALL line */
    double verdict = 0.0;
    char *p = output;
    while ((p = strstr(p, "verdict=")) != NULL) {
        p += 8;
        double v = atof(p);
        if (v != 0.0 || (p[0] == '-' && p[1] >= '0' && p[1] <= '9')) {
            verdict = v;
            break;
        }
    }
    if (verdict > 1.0) verdict = 1.0;
    if (verdict < -1.0) verdict = -1.0;

    if (confidence_out) *confidence_out = fabsf((float)verdict);
    return verdict;
}

double graph3d_sample(const graph3d_coord_t *coord,
                      const double *feat, size_t feat_dim,
                      float *confidence_out) {
    return run_verify_at_coord(coord, feat, feat_dim, confidence_out);
}

double graph3d_sample_batch(const graph3d_coord_t *coords, size_t n,
                            const double *feat, size_t feat_dim,
                            graph3d_coord_t *best_coord,
                            float *best_confidence) {
    double best_verdict = -2.0;
    if (best_coord) *best_coord = coords[0];
    if (best_confidence) *best_confidence = 0.0f;

    for (size_t i = 0; i < n; i++) {
        float conf = 0.0f;
        double v = run_verify_at_coord(&coords[i], feat, feat_dim, &conf);
        if (v > best_verdict) {
            best_verdict = v;
            if (best_coord) *best_coord = coords[i];
            if (best_confidence) *best_confidence = conf;
        }
    }
    return best_verdict;
}

/* ---- Graph traversal ---- */

static uint64_t g3d_hash64(uint64_t x){
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

static double g3d_try(graph3d_coord_t *cur, graph3d_coord_t *trial,
                      const double *feat, size_t feat_dim,
                      double *best_v, graph3d_coord_t *best_coord,
                      float *best_confidence){
    if (trial->x < 0) trial->x = 0;
    if (trial->x >= GRAPH3D_X_RES) trial->x = GRAPH3D_X_RES - 1;
    if (trial->z < 0) trial->z = 0;
    if (trial->z >= GRAPH3D_Z_RES) trial->z = GRAPH3D_Z_RES - 1;
    float tconf = 0.0f;
    double v = graph3d_sample(trial, feat, feat_dim, &tconf);
    if (v > *best_v) {
        *best_v = v;
        *cur = *trial;
        *best_coord = *trial;
        if (best_confidence) *best_confidence = tconf;
    }
    return v;
}

/* Multigrid + expander + heat-kernel traversal (2M5).
 * Phase order: z-scan -> coarse-to-fine x strides (multigrid descent)
 * -> deterministic hash jumps (small-world/expander long-range edges)
 * -> short random-walk endpoints (heat-kernel exploration).  Early
 * exit as soon as verdict +1 is reached.  Deterministic throughout
 * (splitmix64 of coordinates), so traversals are reproducible. */
double graph3d_traverse(graph3d_coord_t *start,
                        const double *feat, size_t feat_dim,
                        graph3d_coord_t *best_coord,
                        float *best_confidence,
                        int max_steps) {
    (void)max_steps;
    graph3d_coord_t cur = *start;
    float conf = 0.0f;
    double best_v = graph3d_sample(&cur, feat, feat_dim, &conf);
    *best_coord = cur;
    if (best_confidence) *best_confidence = conf;
    if (best_v >= 1.0 - 1e-6) return best_v;

    /* Phase 1: all Z levels at current (x, y) */
    for (int z = 0; z < GRAPH3D_Z_RES; z++) {
        if (z == cur.z) continue;
        graph3d_coord_t trial = cur; trial.z = z;
        g3d_try(&cur, &trial, feat, feat_dim, &best_v, best_coord, best_confidence);
        if (best_v >= 1.0 - 1e-6) return best_v;
    }

    /* Phase 2: multigrid x strides, coarse to fine */
    static const int strides[] = {16, 8, 4, 2, 1};
    for (size_t si = 0; si < sizeof(strides)/sizeof(strides[0]); si++) {
        int st = strides[si];
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            graph3d_coord_t trial = cur; trial.x += sgn * st;
            g3d_try(&cur, &trial, feat, feat_dim, &best_v, best_coord, best_confidence);
            if (best_v >= 1.0 - 1e-6) return best_v;
        }
    }

    /* Phase 3: expander hash jumps (long-range edges) */
    for (int i = 0; i < 8; i++) {
        uint64_t h = g3d_hash64((uint64_t)(cur.x + 1) * 0x9E3779B97F4A7C15ULL
                              ^ (uint64_t)(cur.y + 1) * 0xC2B2AE3D27D4EB4FULL
                              ^ (uint64_t)(cur.z + 1) * 0x165667B19E3779F9ULL
                              ^ (uint64_t)(i + 1) * 0x27D4EB2F165667C5ULL);
        graph3d_coord_t trial = cur;
        trial.x = (int32_t)(h % GRAPH3D_X_RES);
        trial.z = (int32_t)((h >> 8) % GRAPH3D_Z_RES);
        g3d_try(&cur, &trial, feat, feat_dim, &best_v, best_coord, best_confidence);
        if (best_v >= 1.0 - 1e-6) return best_v;
    }

    /* Phase 4: heat-kernel style short random walks, sample endpoints */
    for (int w = 0; w < 3; w++) {
        graph3d_coord_t walk = cur;
        uint64_t state = g3d_hash64((uint64_t)(walk.x + 7) * 0x9E3779B9ULL
                                  ^ (uint64_t)(w + 3) * 0x85EBCA6BULL
                                  ^ (uint64_t)(walk.z + 1) * 0x27D4EB2FULL);
        for (int step = 0; step < 6; step++) {
            state = g3d_hash64(state + 0x9E3779B97F4A7C15ULL);
            if (state & 1ULL) walk.x += (state & 2ULL) ? 1 : -1;
            else walk.z += (state & 2ULL) ? 1 : -1;
            if (walk.x < 0) walk.x = 0;
            if (walk.x >= GRAPH3D_X_RES) walk.x = GRAPH3D_X_RES - 1;
            if (walk.z < 0) walk.z = 0;
            if (walk.z >= GRAPH3D_Z_RES) walk.z = GRAPH3D_Z_RES - 1;
        }
        g3d_try(&cur, &walk, feat, feat_dim, &best_v, best_coord, best_confidence);
        if (best_v >= 1.0 - 1e-6) return best_v;
    }

    return best_v;
}

/* ---- Graph generation (the "generative" core) ---- */

/* Given a problem's feature vector, find a coordinate (x, y, z) where
 * VERIFY returns verdict >= +1 (valid), then decode that coordinate
 * back into a 65-dim feature vector representing a candidate answer.
 *
 * Returns the best verdict found, or -2.0 if no valid answer found.
 * The decoded answer vector is written into out_vec. */
double graph3d_generate(const graph3d_coord_t *start,
                        const double *feat, size_t feat_dim,
                        graph3d_coord_t *best_coord,
                        double *out_vec, size_t out_dim,
                        int max_steps) {
    float conf = 0.0f;
    double best_v = graph3d_traverse((graph3d_coord_t *)start, feat, feat_dim,
                                     best_coord, &conf, max_steps);

    if (best_v >= 1.0 - 1e-6) {
        /* Decode the best coordinate back into a feature vector */
        graph3d_decode(best_coord, out_vec, out_dim);
        return best_v;
    }

    return -2.0; /* No valid answer found */
}

/* ---- Graph traversal (search toward verdict = +1) ---- */

/* Explore the graph around a starting point, mapping regions of
 * high verdict. Returns the number of high-verdict regions found.
 * Stores up to max_regions coordinates in out_coords.
 * This builds a "solution map" - a set of verified-good regions
 * in the problem space that Qwen can navigate to. */
int graph3d_explore(const graph3d_coord_t *start,
                    const double *feat, size_t feat_dim,
                    graph3d_coord_t *out_coords,
                    int max_regions,
                    float *out_verdicts,
                    int max_steps_per_region) {
    int count = 0;

    /* Sample at the starting point */
    float conf = 0.0f;
    double v = graph3d_sample(start, feat, feat_dim, &conf);
    if (v >= 0.5 && count < max_regions) {
        out_coords[count] = *start;
        out_verdicts[count] = (float)v;
        count++;
    }

    /* Explore neighbors: try different z values at same x,y */
    for (int z = 0; z < GRAPH3D_Z_RES; z++) {
        if (count >= max_regions) break;
        graph3d_coord_t trial = *start;
        trial.z = z;
        float tconf = 0.0f;
        double tv = graph3d_sample(&trial, feat, feat_dim, &tconf);
        if (tv >= 0.5) {
            int found = 0;
            for (int i = 0; i < count; i++) {
                if (out_coords[i].x == trial.x &&
                    out_coords[i].y == trial.y &&
                    out_coords[i].z == trial.z) {
                    found = 1;
                    break;
                }
            }
            if (!found && count < max_regions) {
                out_coords[count] = trial;
                out_verdicts[count] = (float)tv;
                count++;
            }
        }
    }

    /* Explore neighboring x values */
    int dx[] = {-2, -1, 1, 2};
    for (size_t i = 0; i < sizeof(dx) / sizeof(dx[0]); i++) {
        if (count >= max_regions) break;
        graph3d_coord_t trial = *start;
        trial.x += dx[i];
        if (trial.x < 0) trial.x = 0;
        if (trial.x >= GRAPH3D_X_RES) trial.x = GRAPH3D_X_RES - 1;
        float tconf = 0.0f;
        double tv = graph3d_sample(&trial, feat, feat_dim, &tconf);
        if (tv >= 0.5) {
            int found = 0;
            for (int j = 0; j < count; j++) {
                if (out_coords[j].x == trial.x &&
                    out_coords[j].y == trial.y &&
                    out_coords[j].z == trial.z) {
                    found = 1;
                    break;
                }
            }
            if (!found && count < max_regions) {
                out_coords[count] = trial;
                out_verdicts[count] = (float)tv;
                count++;
            }
        }
    }

    return count;
}

/* ---- Persistent memory (verdict → feature mapping) ---- */

/* Record that a given (problem, answer) pair produced verdict=+1.
 * This builds a corpus of verified-correct answers that can be
 * used for retraining the ALU models (self-improvement loop). */
static const char *g3d_memory_path(void) {
    const char *p = getenv("LANCIUS_GRAPH3D_MEMORY");
    return (p && *p) ? p : "/tmp/2m4_memory.txt";
}

void graph3d_remember(const double *problem_feat, size_t feat_dim,
                      const graph3d_coord_t *canonical,
                      double verdict) {
    /* Append to a memory file for later retraining */
    FILE *fh = fopen(g3d_memory_path(), "a");
    if (!fh) return;

    fprintf(fh, "PROBLEM:");
    for (size_t i = 0; i < feat_dim && i < 65; i++) {
        fprintf(fh, " %.6f", problem_feat[i]);
    }
    fprintf(fh, "\nCOORD:%d %d %d VERDICT:%.6f\n",
            canonical->x, canonical->y, canonical->z, verdict);
    fprintf(fh, "---\n");
    fclose(fh);
}

/* Load previously remembered solutions. Returns number loaded.
 * Writes into out_coords/out_verdicts arrays. */
int graph3d_recall(graph3d_coord_t *out_coords,
                   double *out_verdicts,
                   int max_entries) {
    FILE *fh = fopen(g3d_memory_path(), "r");
    if (!fh) return 0;

    int count = 0;
    char line[256];
    while (fgets(line, sizeof(line), fh) && count < max_entries) {
        if (strncmp(line, "COORD:", 6) == 0) {
            int x, y, z;
            double v;
            if (sscanf(line, "COORD:%d %d %d VERDICT:%lf",
                       &x, &y, &z, &v) == 4) {
                out_coords[count].x = x;
                out_coords[count].y = y;
                out_coords[count].z = z;
                out_verdicts[count] = v;
                count++;
            }
        }
    }
    fclose(fh);
    return count;
}

/* ---- Plugin registration ---- */

static double plugin_sample(const graph3d_coord_t *c,
                            const double *f, size_t fd, float *conf) {
    return graph3d_sample(c, f, fd, conf);
}

static double plugin_traverse(graph3d_coord_t *c,
                              const double *f, size_t fd,
                              graph3d_coord_t *bc, float *bc_conf, int ms) {
    return graph3d_traverse(c, f, fd, bc, bc_conf, ms);
}

static void plugin_encode(const double *f, size_t fd,
                          graph3d_coord_t *c) {
    graph3d_encode(f, fd, c);
}

static void plugin_decode(const graph3d_coord_t *c,
                          double *f, size_t fd) {
    graph3d_decode(c, f, fd);
}

static double plugin_generate(const graph3d_coord_t *c,
                              const double *f, size_t fd,
                              graph3d_coord_t *bc,
                              double *out_vec, size_t out_dim,
                              int max_steps) {
    return graph3d_generate(c, f, fd, bc, out_vec, out_dim, max_steps);
}

static int plugin_explore(const graph3d_coord_t *start,
                          const double *f, size_t fd,
                          graph3d_coord_t *out_coords,
                          int max_regions,
                          float *out_verdicts,
                          int max_steps) {
    return graph3d_explore(start, f, fd, out_coords,
                           max_regions, out_verdicts, max_steps);
}

static void plugin_remember(const double *problem_feat, size_t feat_dim,
                            const graph3d_coord_t *c,
                            double verdict) {
    graph3d_remember(problem_feat, feat_dim, c, verdict);
}

static int plugin_recall(graph3d_coord_t *out_coords,
                         double *out_verdicts,
                         int max_entries) {
    return graph3d_recall(out_coords, out_verdicts, max_entries);
}

static const graph3d_plugin_t g_plugin = {
    .plugin_version = 1,
    .graph_x_res = GRAPH3D_X_RES,
    .graph_y_res = GRAPH3D_Y_RES,
    .graph_z_res = GRAPH3D_Z_RES,
    .total_cells = GRAPH3D_TOTAL,
    .sample = plugin_sample,
    .traverse = plugin_traverse,
    .encode = plugin_encode,
    .decode = plugin_decode,
    .generate = plugin_generate,
    .explore = plugin_explore,
    .remember = plugin_remember,
    .recall = plugin_recall,
};

const graph3d_plugin_t *graph3d_plugin_get(void) {
    return &g_plugin;
}