/**
 * @file graph3d.c
 * @brief 3D Graph Expansion Plugin Layer for Lancius I7 (2M4 / 1I8)
 *
 * Provides the 3D graph expansion layer:
 *   graph3d_encode()   : 65-dim features → 3D graph coordinate (x, y, z)
 *   graph3d_decode()   : 3D graph coordinate → 65-dim features
 *   graph3d_traverse() : move through graph toward verdict = +1
 *   graph3d_sample()   : placeholder — ALU sampling done in Python via subprocess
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

/* ---- Feature → graph mapping ---- */

int32_t graph3d_family_from_features(const double *feat, size_t feat_dim) {
    if (feat_dim < 59) return 0;
    /* Coord 58 = family ID (I7 extension), value in [0,7] */
    double fam = feat[58];
    if (fam < 0) fam = 0;
    if (fam > 7) fam = 7;
    return (int32_t)fam;
}

int32_t graph3d_x_from_features(const double *feat, size_t feat_dim) {
    /* Quantize problem variables from features into X bucket [0, 64).
     * Uses coords 0-49 (semantic predicate measurements).
     * Strategy: sum of active semantic predicates scaled into bucket range.
     */
    double sum = 0.0;
    size_t n = feat_dim < 50 ? feat_dim : 50;
    for (size_t i = 0; i < n; i++) {
        double v = feat[i];
        if (v > 0.0) sum += v;
        else if (v < 0.0) sum -= v;
    }
    /* Clamp sum to [0, 64) */
    if (sum < 0.0) sum = 0.0;
    if (sum > 63.0) sum = 63.0;
    return (int32_t)sum;
}

void graph3d_encode(const double *feat, size_t feat_dim,
                    graph3d_coord_t *coord) {
    coord->x = graph3d_x_from_features(feat, feat_dim);
    coord->y = graph3d_family_from_features(feat, feat_dim);
    /* Derive Z from overall row flag (coord 59) and structural validity (50) */
    double overall = feat_dim > 59 ? feat[59] : 0.0;
    double structural = feat_dim > 50 ? feat[50] : 0.0;
    double verdict_est = (overall > 0.5) ? 1.0 :
                         (structural > 0.5) ? 0.5 : 0.0;
    /* Map to Z index: -1→0, -0.5→1, 0→2, +0.5→3, +1→4 */
    if (verdict_est >= 0.75)      coord->z = GRAPH3D_Z_PLAIN_TRUE;
    else if (verdict_est >= 0.25) coord->z = GRAPH3D_Z_MOSTLY_TRUE;
    else if (verdict_est >= -0.25) coord->z = GRAPH3D_Z_UNDECIDABLE;
    else if (verdict_est >= -0.75) coord->z = GRAPH3D_Z_MOSTLY_FALSE;
    else                          coord->z = GRAPH3D_Z_PLAIN_FALSE;
}

void graph3d_decode(const graph3d_coord_t *coord,
                    double *feat, size_t feat_dim) {
    /* Reconstruct a 65-dim feature vector from a 3D graph coordinate.
     * Zero everything first, then set the semantic predicates based on Z. */
    size_t n = feat_dim < 65 ? feat_dim : 65;
    for (size_t i = 0; i < n; i++) feat[i] = 0.0;

    /* Set family ID at coord 58 */
    if (feat_dim > 58) feat[58] = (double)coord->y;

    /* Set overall row flag at coord 59 based on Z */
    if (feat_dim > 59) {
        double zval = GRAPH3D_Z_VALUES[coord->z];
        feat[59] = (zval > 0.0) ? 1.0 : 0.0;
    }

    /* Set structural validity at coord 50 */
    if (feat_dim > 50) {
        double zval = GRAPH3D_Z_VALUES[coord->z];
        feat[50] = (zval > -1.0) ? 1.0 : 0.0;
    }

    /* Set step-index float at coord 60 from X bucket */
    if (feat_dim > 60) {
        feat[60] = (double)coord->x / (double)(GRAPH3D_X_RES - 1);
    }

    /* Set is-final-step flag at coord 61 */
    if (feat_dim > 61) {
        feat[61] = 1.0;
    }
}

/* ---- ALU sampling (stub — done in Python via subprocess) ---- */

/* Sample ALU verdict at a graph coordinate.
 * This is a stub: the actual ALU sampling is done by the host (Python)
 * via subprocess calls to the 2M2 CPU binary. The plugin provides the
 * coordinate and traversal logic; the host provides the ALU bridge. */
double graph3d_sample(const graph3d_coord_t *coord,
                      const double *feat, size_t feat_dim,
                      float *confidence_out) {
    (void)coord; (void)feat; (void)feat_dim;
    if (confidence_out) *confidence_out = 0.0f;
    return 0.0; /* stub — ALU sampling done in Python */
}

double graph3d_sample_batch(const graph3d_coord_t *coords, size_t n,
                            const double *feat, size_t feat_dim,
                            graph3d_coord_t *best_coord,
                            float *best_confidence) {
    (void)coords; (void)n; (void)feat; (void)feat_dim;
    if (best_coord) *best_coord = coords[0];
    if (best_confidence) *best_confidence = 0.0f;
    return 0.0; /* stub — ALU sampling done in Python */
}

/* ---- Graph traversal ---- */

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

    /* Try all Z levels at current (x, y) */
    for (int z = 0; z < GRAPH3D_Z_RES; z++) {
        if (z == cur.z) continue;
        graph3d_coord_t trial = cur;
        trial.z = z;
        float tconf = 0.0f;
        double v = graph3d_sample(&trial, feat, feat_dim, &tconf);
        if (v > best_v) {
            best_v = v;
            cur = trial;
            *best_coord = trial;
            if (best_confidence) *best_confidence = tconf;
            if (best_v >= 1.0 - 1e-6) return best_v;
        }
    }

    /* Try neighboring X buckets */
    int dx[] = {-1, 1, -2, 2};
    for (size_t i = 0; i < sizeof(dx) / sizeof(dx[0]); i++) {
        graph3d_coord_t trial = cur;
        trial.x += dx[i];
        if (trial.x < 0) trial.x = 0;
        if (trial.x >= GRAPH3D_X_RES) trial.x = GRAPH3D_X_RES - 1;
        float tconf = 0.0f;
        double v = graph3d_sample(&trial, feat, feat_dim, &tconf);
        if (v > best_v) {
            best_v = v;
            cur = trial;
            *best_coord = trial;
            if (best_confidence) *best_confidence = tconf;
            if (best_v >= 1.0 - 1e-6) return best_v;
        }
    }

    return best_v;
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
};

const graph3d_plugin_t *graph3d_plugin_get(void) {
    return &g_plugin;
}
