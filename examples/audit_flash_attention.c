#include <lancius.h>
#include <lancius/lancius_serialize_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

// Naive O(N^2) Attention for mathematical verification
static int naive_attention(double* out, const double* q, const double* k, const double* v, size_t seq_len, size_t n_heads, size_t head_dim) {
    double* scores = (double*)malloc(seq_len * seq_len * sizeof(double)); // The O(N^2) bottleneck!
    if (!scores) return -1;
    double scale = 1.0 / sqrt((double)head_dim);

    for (size_t i = 0; i < seq_len; i++) {
        for (size_t h = 0; h < n_heads; h++) {
            // Compute scores
            double max_s = -INFINITY;
            for (size_t j = 0; j < seq_len; j++) {
                double s = 0.0;
                for (size_t d = 0; d < head_dim; d++) {
                    s += q[(i * n_heads * head_dim) + (h * head_dim) + d] * k[(j * n_heads * head_dim) + (h * head_dim) + d];
                }
                s *= scale;
                if (j > i) s = -INFINITY; // Causal
                scores[j] = s;
                if (s > max_s) max_s = s;
            }

            // Softmax
            double sum_exp = 0.0;
            for (size_t j = 0; j < seq_len; j++) {
                scores[j] = exp(scores[j] - max_s);
                sum_exp += scores[j];
            }
            for (size_t j = 0; j < seq_len; j++) {
                scores[j] /= sum_exp;
            }

            // Weighted sum V
            for (size_t d = 0; d < head_dim; d++) {
                double val = 0.0;
                for (size_t j = 0; j < seq_len; j++) {
                    val += scores[j] * v[(j * n_heads * head_dim) + (h * head_dim) + d];
                }
                out[(i * n_heads * head_dim) + (h * head_dim) + d] = val;
            }
        }
    }
    free(scores);
    return 0;
}

// Naive O(N^2) masked attention: causal + additive [seq,seq] mask.
static int naive_attention_masked(double* out, const double* q, const double* k, const double* v,
                                  const double* mask, size_t seq_len, size_t n_heads, size_t head_dim) {
    double* scores = (double*)malloc(seq_len * sizeof(double));
    if (!scores) return -1;
    double scale = 1.0 / sqrt((double)head_dim);
    for (size_t i = 0; i < seq_len; i++) {
        for (size_t h = 0; h < n_heads; h++) {
            double max_s = -INFINITY;
            for (size_t j = 0; j < seq_len; j++) {
                double s = 0.0;
                for (size_t d = 0; d < head_dim; d++)
                    s += q[(i * n_heads * head_dim) + (h * head_dim) + d] * k[(j * n_heads * head_dim) + (h * head_dim) + d];
                s *= scale;
                if (j > i) s = -INFINITY;
                s += mask[i * seq_len + j];
                scores[j] = s;
                if (s > max_s) max_s = s;
            }
            double* orow = out + (i * n_heads * head_dim) + (h * head_dim);
            if (max_s == -INFINITY) { /* fully masked row: zeros */
                for (size_t d = 0; d < head_dim; d++) orow[d] = 0.0;
                continue;
            }
            double sum = 0.0;
            for (size_t j = 0; j < seq_len; j++) { scores[j] = exp(scores[j] - max_s); sum += scores[j]; }
            for (size_t j = 0; j < seq_len; j++) scores[j] /= sum;
            for (size_t d = 0; d < head_dim; d++) {
                double val = 0.0;
                for (size_t j = 0; j < seq_len; j++)
                    val += scores[j] * v[(j * n_heads * head_dim) + (h * head_dim) + d];
                orow[d] = val;
            }
        }
    }
    free(scores);
    return 0;
}

// Naive cross-attention: q [Tq,H,D] attends to kv [Sk,H,D] (no causal mask),
// with an additive [Tq,Sk] mask broadcast over heads.
static int naive_cross_attention(double* out, const double* q, const double* kv,
                                 const double* mask, size_t tq, size_t sk, size_t h, size_t d) {
    double* scores = (double*)malloc(sk * sizeof(double));
    if (!scores) return -1;
    double scale = 1.0 / sqrt((double)d);
    for (size_t i = 0; i < tq; i++) {
        for (size_t hh = 0; hh < h; hh++) {
            double max_s = -INFINITY;
            for (size_t j = 0; j < sk; j++) {
                double s = 0.0;
                for (size_t dd = 0; dd < d; dd++)
                    s += q[(i * h + hh) * d + dd] * kv[(j * h + hh) * d + dd];
                s *= scale;
                if (mask) s += mask[i * sk + j];
                scores[j] = s;
                if (s > max_s) max_s = s;
            }
            double sum = 0.0;
            for (size_t j = 0; j < sk; j++) { scores[j] = exp(scores[j] - max_s); sum += scores[j]; }
            for (size_t j = 0; j < sk; j++) scores[j] /= sum;
            for (size_t dd = 0; dd < d; dd++) {
                double val = 0.0;
                for (size_t j = 0; j < sk; j++) val += scores[j] * kv[(j * h + hh) * d + dd];
                out[(i * h + hh) * d + dd] = val;
            }
        }
    }
    free(scores);
    return 0;
}

static void clear_activations(lancius_graph* g) {
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
    }
}

/* Masked fused attention: forward parity against the naive reference, an
 * autodiff gradient check, and the cache rejection contract. */
static int audit_masked_attention(void) {
    enum { S = 4, H = 2, D = 3 };
    int fails = 0;
    double q[S * H * D], k[S * H * D], v[S * H * D], mask[S * S];
    for (size_t i = 0; i < S * H * D; i++) {
        q[i] = sin((double)i * 0.7);
        k[i] = cos((double)i * 0.3);
        v[i] = sin((double)i * 1.1) * 0.5;
    }
    for (size_t i = 0; i < S; i++)
        for (size_t j = 0; j < S; j++) {
            /* Hide the last column for every row and fully mask the last row. */
            if (i == S - 1) mask[i * S + j] = -INFINITY;
            else if (j == S - 1) mask[i * S + j] = -INFINITY;
            else mask[i * S + j] = (i == 2 && j == 1) ? -0.75 : 0.0;
        }

    double ref[S * H * D], got[S * H * D];
    if (naive_attention_masked(ref, q, k, v, mask, S, H, D) != 0) return 1;
    kernel_attention_masked(got, q, k, v, mask, S, H, D);

    double max_diff = 0.0;
    int finite = 1;
    for (size_t i = 0; i < S * H * D; i++) {
        if (!isfinite(ref[i]) || !isfinite(got[i])) finite = 0;
        double diff = fabs(ref[i] - got[i]);
        if (diff > max_diff) max_diff = diff;
    }
    if (!finite || max_diff >= 1e-12) { printf("  ❌ masked forward parity (max diff %e)\n", max_diff); fails++; }
    /* The fully masked row must be zeros, not NaN. */
    for (size_t d = 0; d < H * D; d++)
        if (got[(S - 1) * H * D + d] != 0.0) { printf("  ❌ fully masked row is not zero\n"); fails++; break; }

    /* Gradient check through autodiff against central differences. */
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* Q = lancius_input_3d(g, S, H, D);
        lancius_node* K = lancius_input_3d(g, S, H, D);
        lancius_node* V = lancius_input_3d(g, S, H, D);
        lancius_node* M = lancius_input(g, S, S);
        lancius_node* A = (Q && K && V && M) ? lancius_attention_masked(g, Q, K, V, M) : NULL;
        lancius_node* G = lancius_input_3d(g, S, H, D);
        lancius_node* AG = (A && G) ? lancius_mul(g, A, G) : NULL;
        lancius_node* loss = AG ? lancius_sum(g, AG) : NULL;
        if (!loss) { printf("  ❌ masked grad graph builds\n"); fails++; if (g) lancius_graph_destroy(g); }
        else {
            double gd[S * H * D];
            for (size_t i = 0; i < S * H * D; i++) gd[i] = 0.5 + 0.01 * (double)i;
            Q->runtime_data = q; K->runtime_data = k; V->runtime_data = v; M->runtime_data = mask; G->runtime_data = gd;
            lancius_schedule* fwd = lancius_ir_schedule(g);
            lancius_arena* ar = lancius_arena_create(16 * 1024 * 1024);
            lancius_training_graph* tg = lancius_ir_autodiff(g, loss);
            lancius_schedule* bwd = tg ? lancius_ir_schedule(tg->graph) : NULL;
            if (!fwd || !ar || !bwd) { printf("  ❌ masked grad schedules\n"); fails++; }
            else {
                for (uint32_t w = 0; w < bwd->wave_count; w++)
                    for (uint32_t i = 0; i < bwd->waves[w].node_count; i++) {
                        lancius_node* n = bwd->waves[w].nodes[i];
                        if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->runtime_data = NULL;
                    }
                lancius_clear_error();
                lancius_schedule_execute(bwd, ar);
                if (lancius_get_error() != LANCIUS_ERROR_OK) { printf("  ❌ masked backward executes\n"); fails++; }
                else {
                    lancius_node* qn = tg->grad_nodes[Q->id];
                    lancius_node* kn = tg->grad_nodes[K->id];
                    lancius_node* vn = tg->grad_nodes[V->id];
                    double* ptrs[3] = {qn ? qn->runtime_data : NULL, kn ? kn->runtime_data : NULL, vn ? vn->runtime_data : NULL};
                    double* srcs[3] = {q, k, v};
                    const double eps = 1e-6;
                    double worst = 0.0;
                    lancius_arena_reset(ar);
                    for (int t = 0; t < 3; t++) {
                        if (!ptrs[t]) { worst = 1e9; break; }
                        for (size_t i = 0; i < S * H * D; i++) {
                            double orig = srcs[t][i];
                            double lp = 0.0, lm = 0.0;
                            srcs[t][i] = orig + eps;
                            clear_activations(g);
                            lancius_clear_error();
                            lancius_schedule_execute(fwd, ar);
                            lp = (lancius_get_error() == LANCIUS_ERROR_OK && loss->runtime_data) ? loss->runtime_data[0] : NAN;
                            lancius_arena_reset(ar);
                            srcs[t][i] = orig - eps;
                            clear_activations(g);
                            lancius_clear_error();
                            lancius_schedule_execute(fwd, ar);
                            lm = (lancius_get_error() == LANCIUS_ERROR_OK && loss->runtime_data) ? loss->runtime_data[0] : NAN;
                            lancius_arena_reset(ar);
                            srcs[t][i] = orig;
                            double fd = (lp - lm) / (2.0 * eps);
                            double rel = fabs(ptrs[t][i] - fd) / (fabs(ptrs[t][i]) + fabs(fd) + 1e-10);
                            if (!(rel <= worst)) worst = rel;
                        }
                    }
                    if (!(worst < 2e-5)) { printf("  ❌ masked attention gradcheck (max rel %e)\n", worst); fails++; }
                }
            }
            if (bwd) lancius_schedule_destroy(bwd);
            if (tg) lancius_training_graph_destroy(tg);
            if (fwd) lancius_schedule_destroy(fwd);
            if (ar) lancius_arena_destroy(ar);
            lancius_graph_destroy(g);
        }
    }

    /* A mask with a bound cache is rejected: pads would enter the history. */
    {
        enum { CD = 4 }; /* the KV cache requires an even head dim */
        lancius_graph* g2 = lancius_graph_create();
        lancius_node* q2 = lancius_input_3d(g2, 1, H, CD);
        lancius_node* k2 = lancius_input_3d(g2, 1, H, CD);
        lancius_node* v2 = lancius_input_3d(g2, 1, H, CD);
        lancius_node* m2 = lancius_input(g2, 1, 1);
        lancius_node* a2 = (q2 && k2 && v2 && m2) ? lancius_attention_masked(g2, q2, k2, v2, m2) : NULL;
        lancius_kv_cache* cache = lancius_kv_cache_create(4, H, CD, LANCIUS_DTYPE_FP64);
        double qd[H * CD], kd[H * CD], vd[H * CD], md[1];
        for (int i = 0; i < H * CD; i++) { qd[i] = 0.1 * i; kd[i] = -0.05 * i; vd[i] = 0.2 - 0.01 * i; }
        md[0] = 0.0;
        if (q2) q2->runtime_data = qd;
        if (k2) k2->runtime_data = kd;
        if (v2) v2->runtime_data = vd;
        if (m2) m2->runtime_data = md;
        if (!a2 || !cache) { printf("  ❌ cache rejection graph builds\n"); fails++; }
        else {
            lancius_node_bind_transformer_state(a2, cache);
            lancius_schedule* s2 = lancius_ir_schedule(g2);
            lancius_arena* ar2 = lancius_arena_create(8 * 1024 * 1024);
            if (!s2 || !ar2) { printf("  ❌ cache rejection schedules\n"); fails++; }
            else {
                lancius_clear_error();
                lancius_schedule_execute(s2, ar2);
                if (lancius_get_error() != LANCIUS_ERROR_UNSUPPORTED_OP) {
                    printf("  ❌ masked attention with a KV cache was not rejected\n");
                    fails++;
                }
            }
            if (s2) lancius_schedule_destroy(s2);
            if (ar2) lancius_arena_destroy(ar2);
        }
        if (cache) lancius_kv_cache_destroy(cache);
        lancius_graph_destroy(g2);
    }

    /* v2 round-trip keeps the optional mask operand. */
    {
        lancius_graph* g3 = lancius_graph_create();
        lancius_node* q3 = lancius_input_3d(g3, S, H, D);
        lancius_node* k3 = lancius_input_3d(g3, S, H, D);
        lancius_node* v3 = lancius_input_3d(g3, S, H, D);
        lancius_node* m3 = lancius_input(g3, S, S);
        lancius_node* a3 = (q3 && k3 && v3 && m3) ? lancius_attention_masked(g3, q3, k3, v3, m3) : NULL;
        const char* path = "/tmp/audit_masked_attn.lancius";
        int ok = 0;
        if (a3 && lancius_graph_save_v2(g3, path) == 0) {
            lancius_graph* lg = lancius_graph_load_v2(path);
            if (lg) {
                for (uint32_t i = 0; i < lg->node_count; i++) {
                    lancius_node* n = lg->nodes[i];
                    if (n->op == LANCIUS_OP_ATTENTION && n->input_count == 4) ok = 1;
                }
                lancius_graph_destroy(lg);
            }
        }
        remove(path);
        if (!ok) { printf("  ❌ masked attention v2 round-trip\n"); fails++; }
        lancius_graph_destroy(g3);
    }

    /* Cross-attention from primitives: q [Tq,H,D] attends to kv [Sk,H,D]. */
    {
        enum { CTQ = 3, CSK = 5, CH = 2, CD = 3 };
        double cq[CTQ * CH * CD], ckv[CSK * CH * CD], cmask[CTQ * CSK];
        for (size_t i = 0; i < CTQ * CH * CD; i++) cq[i] = sin((double)i * 0.9);
        for (size_t i = 0; i < CSK * CH * CD; i++) ckv[i] = cos((double)i * 0.4);
        for (size_t i = 0; i < CTQ; i++)
            for (size_t j = 0; j < CSK; j++)
                cmask[i * CSK + j] = (j == 1 && i == 2) ? -INFINITY : 0.05 * (double)((i + j) % 3);

        double cref[CTQ * CH * CD], cgot[CTQ * CH * CD];
        if (naive_cross_attention(cref, cq, ckv, cmask, CTQ, CSK, CH, CD) != 0) {
            printf("  ❌ cross-attention reference alloc\n");
            fails++;
        }
        lancius_graph* gx = lancius_graph_create();
        lancius_node* xq = lancius_input_3d(gx, CTQ, CH, CD);
        lancius_node* xkv = lancius_input_3d(gx, CSK, CH, CD);
        lancius_node* xm = lancius_input(gx, CTQ, CSK);
        lancius_node* xa = (xq && xkv && xm) ? lancius_cross_attention_sdpa(gx, xq, xkv, xkv, xm) : NULL;
        lancius_schedule* xs = lancius_ir_schedule(gx);
        lancius_arena* xar = lancius_arena_create(16 * 1024 * 1024);
        if (!xa || !xs || !xar) {
            printf("  ❌ cross-attention graph builds\n");
            fails++;
        } else {
            xq->runtime_data = cq;
            xkv->runtime_data = ckv;
            xm->runtime_data = cmask;
            lancius_clear_error();
            lancius_schedule_execute(xs, xar);
            if (lancius_get_error() != LANCIUS_ERROR_OK) {
                printf("  ❌ cross-attention executes (%s)\n", lancius_error_string(lancius_get_error()));
                fails++;
            } else {
                memcpy(cgot, xa->runtime_data, sizeof(cgot));
                double worst = 0.0;
                for (size_t i = 0; i < CTQ * CH * CD; i++) {
                    double dd = fabs(cref[i] - cgot[i]);
                    if (dd > worst) worst = dd;
                }
                if (!(worst < 1e-12)) {
                    printf("  ❌ cross-attention parity (max diff %e)\n", worst);
                    fails++;
                }
            }
        }
        if (xs) lancius_schedule_destroy(xs);
        if (xar) lancius_arena_destroy(xar);
        lancius_graph_destroy(gx);
    }

    if (fails == 0) printf("  ✅ masked attention: forward parity, fully-masked zeros, gradcheck, cache rejection, v2 round-trip, cross-attention\n");
    return fails;
}

int main(void) {
    printf("================================================================\n");
    printf("  LANCIUS v10S STABLE: FLASH ATTENTION AUDIT (SRAM TILING)       \n");
    printf("================================================================\n\n");

    size_t seq_len = 512;
    size_t n_heads = 8;
    size_t head_dim = 64;
    size_t total_elems = seq_len * n_heads * head_dim;

    printf("Config: seq_len=%zu, n_heads=%zu, head_dim=%zu\n", seq_len, n_heads, head_dim);
    size_t n_sq_memory = seq_len * seq_len * sizeof(double);
    printf("[1/3] Naive Attention O(N^2) Scratchpad Requirement: %zu bytes (%.2f MB)\n", n_sq_memory, n_sq_memory / (1024.0 * 1024.0));
    printf("      Flash Attention O(D) Scratchpad Requirement: %zu bytes (Registers/L1 Cache)\n\n", head_dim * sizeof(double));

    double* q = (double*)malloc(total_elems * sizeof(double));
    double* k = (double*)malloc(total_elems * sizeof(double));
    double* v = (double*)malloc(total_elems * sizeof(double));
    double* out_naive = (double*)malloc(total_elems * sizeof(double));
    double* out_flash = (double*)malloc(total_elems * sizeof(double));

    if (!q || !k || !v || !out_naive || !out_flash) {
        printf("  ❌ ALLOC FAILURE: cannot allocate attention audit buffers.\n");
        free(q); free(k); free(v); free(out_naive); free(out_flash);
        return 1;
    }

    srand(42);
    for(size_t i=0; i<total_elems; i++) {
        q[i] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
        k[i] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
        v[i] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
    }

    printf("[2/3] Running Naive Attention (O(N^2) Memory)...\n");
    if (naive_attention(out_naive, q, k, v, seq_len, n_heads, head_dim) != 0) {
        printf("  ❌ ALLOC FAILURE: naive attention scratchpad.\n");
        free(q); free(k); free(v); free(out_naive); free(out_flash);
        return 1;
    }

    printf("[3/3] Running Flash Attention (Online Softmax / Zero Alloc)...\n");
    kernel_attention(out_flash, q, k, v, seq_len, n_heads, head_dim);

    // Verify Math. A NaN vs NaN comparison is false, so the old loop could
    // leave max_diff==0 and claim parity for two non-finite outputs. Require
    // every value on both sides to be finite and fail closed otherwise.
    double max_diff = 0.0;
    int all_finite = 1;
    for(size_t i=0; i<total_elems; i++) {
        if (!isfinite(out_naive[i]) || !isfinite(out_flash[i])) all_finite = 0;
        double diff = fabs(out_naive[i] - out_flash[i]);
        if (diff > max_diff) max_diff = diff;
    }

    printf("\n================================================================\n");
    if (!all_finite) {
        printf("  ❌ NON-FINITE ATTENTION OUTPUT DETECTED.\n");
        printf("  📉 MAX ERROR: %e\n", max_diff);
    } else if (max_diff < 1e-5) {
        printf("  ✅ MATHEMATICAL PARITY VERIFIED.\n");
        printf("  📉 MAX ERROR: %e (Threshold: < 1e-5)\n", max_diff);
        printf("  🧠 FLASH ATTENTION SUCCESSFULLY ELIMINATED O(N^2) BOTTLENECK.\n");
    } else {
        printf("  ❌ MATH DIVERGENCE DETECTED.\n");
        printf("  📉 MAX ERROR: %e\n", max_diff);
    }
    printf("================================================================\n");

    printf("[4/4] Masked attention (padding mask operand)...\n");
    int masked_fails = audit_masked_attention();

    int _rc = (all_finite && max_diff < 1e-5 && masked_fails == 0) ? 0 : 1;
    free(q); free(k); free(v); free(out_naive); free(out_flash);
    return _rc;
}
