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
 *   graph3d_decode()   : 3D graph coordinate → 65-dim features (reconstruction)
 *   graph3d_sample()   : query ALU verdict at a graph coordinate
 *   graph3d_traverse() : move through graph toward verdict = +1
 *   graph3d_generate() : given a problem, find coordinates where verdict=+1,
 *                        then decode back to feature vector = candidate answer
 *   graph3d_explore()  : systematically explore graph to map high-verdict
 *                        regions, building a "solution map"
 *   graph3d_remember() : store verified-correct (problem, answer) pairs
 *                        for retraining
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

/* Optional in-process verify callback (see graph3d.c). The callback
 * receives the decoded normalized feature vector and family name and
 * returns a verdict in [-1, 1]. NULL restores the subprocess path. */
typedef double (*graph3d_verify_fn)(const double *feat, size_t dim, const char *family, void *ctx);
void graph3d_set_verify_callback(graph3d_verify_fn fn, void *ctx);

/* ---- Feature → graph mapping ---- */

/* Extract family ID from 65-dim feature vector (coord 58, I7 extension). */
int32_t graph3d_family_from_features(const double *feat, size_t feat_dim);

/* X bucket [0, 64) from the semantic predicates (bit per coord in
 * {50,53,55,57,60,61}).  The sparse schema has no problem-identity
 * coordinates (0-49 are always zero), so X is a predicate-pattern bucket,
 * not a problem bucket.  Inputs are in pinned z-scored space; coords are
 * denormalized with the corpus MU/SD before thresholding. */
int32_t graph3d_x_from_features(const double *feat, size_t feat_dim);

/* Encode full 65-dim z-scored feature vector → 3D graph coordinate.
 * y = I7 family id (coord 58, denormalized); z = feature-implied verdict
 * level under the I6/I7 sparse-label contract (overall-row semantics). */
void graph3d_encode(const double *feat, size_t feat_dim,
                    graph3d_coord_t *coord);

/* Decode 3D graph coordinate → 65-dim z-scored feature vector whose raw
 * predicate pattern the label oracle maps to the coordinate's Z level.
 * This reconstructs a predicate pattern only -- the sparse features carry
 * no answer value, so no candidate answer can be recovered from a
 * coordinate. */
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

/* ---- Graph generation (the "creative" layer) ---- */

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
                        int max_steps);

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
                    int max_steps_per_region);

/* ---- Persistent memory (verdict → feature mapping) ---- */

/* Record that a given (problem, answer) pair produced verdict=+1.
 * This builds a corpus of verified-correct answers that can be
 * used for retraining the ALU models (self-improvement loop). */
void graph3d_remember(const double *problem_feat, size_t feat_dim,
                      const graph3d_coord_t *canonical,
                      double verdict);

/* Load previously remembered solutions. Returns number loaded.
 * Writes into out_coords/out_verdicts arrays. */
int graph3d_recall(graph3d_coord_t *out_coords,
                   double *out_verdicts,
                   int max_entries);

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
    double   (*generate)(const graph3d_coord_t *,
                         const double *, size_t,
                         graph3d_coord_t *,
                         double *, size_t, int);
    int      (*explore)(const graph3d_coord_t *,
                        const double *, size_t,
                        graph3d_coord_t *,
                        int max_regions,
                        float *,
                        int max_steps);
    void     (*remember)(const double *problem_feat,
                         size_t feat_dim,
                         const graph3d_coord_t *canonical,
                         double verdict);
    int      (*recall)(graph3d_coord_t *out_coords,
                       double *out_verdicts,
                       int max_entries);
} graph3d_plugin_t;

/* Get the plugin interface table. */
const graph3d_plugin_t *graph3d_plugin_get(void);

#ifdef __cplusplus
}
#endif

#endif /* GRAPH3D_H */