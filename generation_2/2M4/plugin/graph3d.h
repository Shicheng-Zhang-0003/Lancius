/**
 * @file graph3d.h
 * @brief 3D Graph Expansion Plugin Layer for Lancius I7 (2M4 / 1I8)
 *
 * The 3D graph expansion adds a structured navigation layer on top of the
 * flat 65-dim sparse semantic feature space. Instead of treating verification
 * as a direct feature→verdict classification, the model learns to navigate a
 * 3D graph lattice:
 *
 *   X axis : problem variable space (quantized coefficient/solution buckets)
 *   Y axis : verifier family (8 families: algebra, calculus, ...)
 *   Z axis : verification state / verdict level (-1, -0.5, 0, +0.5, +1)
 *
 * The plugin provides:
 *   graph3d_encode()   : 65-dim features → 3D graph coordinate (x, y, z)
 *   graph3d_sample()   : query ALU verdict at a graph coordinate
 *   graph3d_traverse() : move through graph toward verdict = +1
 *   graph3d_decode()   : 3D graph coordinate → verdict/features
 *
 * Memory-layout translation: maps between language space (Qwen's natural
 * language output), graph space (3D lattice coordinates), and ALU space
 * (64 Lancius verifiers indexed by family × clone).
 */

#ifndef GRAPH3D_H
#define GRAPH3D_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- 3D graph dimensions ---- */

#define GRAPH3D_X_RES   64   /* problem variable quantization buckets   */
#define GRAPH3D_Y_RES    8   /* verifier families                       */
#define GRAPH3D_Z_RES    5   /* verdict levels: -1, -0.5, 0, +0.5, +1   */
#define GRAPH3D_TOTAL   (GRAPH3D_X_RES * GRAPH3D_Y_RES * GRAPH3D_Z_RES)

/* ---- Z-axis verdict levels (matches lancius 5-class scale) ---- */

#define GRAPH3D_Z_PLAIN_FALSE   0   /* -1.0  */
#define GRAPH3D_Z_MOSTLY_FALSE  1   /* -0.5  */
#define GRAPH3D_Z_UNDECIDABLE   2   /*  0.0  */
#define GRAPH3D_Z_MOSTLY_TRUE   3   /* +0.5  */
#define GRAPH3D_Z_PLAIN_TRUE    4   /* +1.0  */

static const double GRAPH3D_Z_VALUES[GRAPH3D_Z_RES] = {
    -1.0, -0.5, 0.0, 0.5, 1.0
};

/* ---- 3D graph coordinate ---- */

typedef struct {
    int32_t x;   /* problem variable bucket  [0, X_RES)   */
    int32_t y;   /* verifier family        [0, Y_RES)     */
    int32_t z;   /* verdict level          [0, Z_RES)     */
} graph3d_coord_t;

/* ---- Feature → graph mapping ---- */

/* Extract family ID from 65-dim feature vector (coord 58, I7 extension). */
int32_t graph3d_family_from_features(const double *feat, size_t feat_dim);

/* Quantize problem variables from features into X bucket.
 * Uses coords 0-49 (semantic predicate measurements) to derive a bucket. */
int32_t graph3d_x_from_features(const double *feat, size_t feat_dim);

/* Encode full 65-dim feature vector → 3D graph coordinate. */
void graph3d_encode(const double *feat, size_t feat_dim,
                    graph3d_coord_t *coord);

/* Decode 3D graph coordinate → 65-dim feature vector (reconstruction). */
void graph3d_decode(const graph3d_coord_t *coord,
                    double *feat, size_t feat_dim);

/* ---- Graph sampling (query ALU at coordinate) ---- */

/* Sample ALU verdict at a graph coordinate.
 * Runs VERIFY on the specified family with the feature vector reconstructed
 * from the coordinate. Returns verdict in [-1, 1] and confidence. */
double graph3d_sample(const graph3d_coord_t *coord,
                      const double *feat, size_t feat_dim,
                      float *confidence_out);

/* Batch sample: evaluate multiple coordinates, return best verdict. */
double graph3d_sample_batch(const graph3d_coord_t *coords, size_t n,
                            const double *feat, size_t feat_dim,
                            graph3d_coord_t *best_coord,
                            float *best_confidence);

/* ---- Graph traversal (search toward verdict = +1) ---- */

/* Traverse from a starting coordinate toward verdict = +1.
 * Moves in Z direction first, then X if no Z works.
 * Returns the best coordinate found and its verdict. */
double graph3d_traverse(graph3d_coord_t *start,
                        const double *feat, size_t feat_dim,
                        graph3d_coord_t *best_coord,
                        float *best_confidence,
                        int max_steps);

/* ---- Plugin registration ---- */

/* Plugin info returned to the host. */
typedef struct {
    uint32_t plugin_version;   /* 1 */
    uint32_t graph_x_res;      /* GRAPH3D_X_RES */
    uint32_t graph_y_res;      /* GRAPH3D_Y_RES */
    uint32_t graph_z_res;      /* GRAPH3D_Z_RES */
    uint32_t total_cells;      /* GRAPH3D_TOTAL */
    double   (*sample)(const graph3d_coord_t *,
                       const double *, size_t, float *);
    double   (*traverse)(graph3d_coord_t *,
                         const double *, size_t,
                         graph3d_coord_t *, float *, int);
    void     (*encode)(const double *, size_t, graph3d_coord_t *);
    void     (*decode)(const graph3d_coord_t *,
                       double *, size_t);
} graph3d_plugin_t;

/* Get the plugin interface table. */
const graph3d_plugin_t *graph3d_plugin_get(void);

#ifdef __cplusplus
}
#endif

#endif /* GRAPH3D_H */
