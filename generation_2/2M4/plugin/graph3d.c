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
     * Zero everything first, then set the semantic predicates based on Z.
     * This is the key generative operation: given a coordinate (x, y, z)
     * that produced verdict=+1, decode back into a feature vector that
     * represents a candidate answer. */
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

/* Alphabetical, same order as the ISA / I7 family-id at coord 58. */
static const char *GRAPH3D_FAMILY_NAMES[GRAPH3D_Y_RES] = {
    "algebra", "calculus", "combinatorics", "geometry",
    "linear_algebra", "logic", "number_theory", "probability"
};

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
    if (!cpu_bin || !*cpu_bin) cpu_bin = "generation_2/2M2/bin/cpu";
    const char *models_dir = getenv("LANCIUS_MODELS_DIR");
    if (!models_dir || !*models_dir) models_dir = "generation_2/2M4/models";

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

double graph3d_traverse(graph3d_coord_t *start,
                        const double *feat, size_t feat_dim,
                        graph3d_coord_t *best_coord,
                        float *best_confidence,
                        int max_steps) {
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
void graph3d_remember(const double *problem_feat, size_t feat_dim,
                      const graph3d_coord_t *canonical,
                      double verdict) {
    /* Append to a memory file for later retraining */
    FILE *fh = fopen("/tmp/2m4_memory.txt", "a");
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
    FILE *fh = fopen("/tmp/2m4_memory.txt", "r");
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