#include <lancius.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int checks = 0;
static int failures = 0;

#define CHECK(cond, msg) \
    do { \
        checks++; \
        if (!(cond)) { \
            printf("  ❌ FAIL: %s\n", msg); \
            failures++; \
        } \
    } while (0)

static int close_f(float a, float b, float tol) {
    return fabsf(a - b) <= tol;
}

static void report(const char* name, int before) {
    if (failures == before) printf("  ✅ %s\n", name);
}

static void test_kernel_matmul_f32(void) {
    float a[6] = {-1.0f, 2.0f, 3.0f, 4.0f, -5.0f, 6.0f};
    float b[6] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float c[4];

    double ad[6], bd[6], cd[4];

    for (int i = 0; i < 6; i++) {
        ad[i] = (double)a[i];
        bd[i] = (double)b[i];
    }

    kernel_matmul_f32(c, a, b, 2, 3, 2);
    kernel_matmul(cd, ad, bd, 2, 3, 2);

    for (int i = 0; i < 4; i++) {
        CHECK(close_f(c[i], (float)cd[i], 1e-6f), "kernel_matmul_f32 parity");
    }
}

static void test_scheduler_fp32_matmul(void) {
    lancius_graph* g = lancius_graph_create();

    lancius_node* A = lancius_input(g, 2, 3);
    lancius_node* B = lancius_input(g, 3, 2);
    lancius_node* C = lancius_matmul(g, A, B);

    CHECK(C != NULL, "fp32 matmul graph created");

    if (!C) {
        lancius_graph_destroy(g);
        return;
    }

    C->dtype = LANCIUS_DTYPE_FP32;
    if (C->rt) C->rt->dtype = LANCIUS_DTYPE_FP32;

    float a[6] = {-1.0f, 2.0f, 3.0f, 4.0f, -5.0f, 6.0f};
    float b[6] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};

    lancius_node_bind_external_f32(A, a);
    lancius_node_bind_external_f32(B, b);

    lancius_schedule* s = lancius_ir_schedule(g);
    lancius_arena* scratch = lancius_arena_create(1024 * 1024);

    CHECK(s != NULL, "fp32 schedule created");
    CHECK(scratch != NULL, "fp32 scratch created");

    if (!s || !scratch) {
        if (s) lancius_schedule_destroy(s);
        if (scratch) lancius_arena_destroy(scratch);
        lancius_graph_destroy(g);
        return;
    }

    lancius_schedule_execute(s, scratch);

    CHECK(C->rt->buffer_f32 != NULL, "fp32 output allocated");

    if (C->rt->buffer_f32) {
        CHECK(close_f(C->rt->buffer_f32[0], 4.0f, 1e-6f), "fp32 matmul [0]");
        CHECK(close_f(C->rt->buffer_f32[1], 4.0f, 1e-6f), "fp32 matmul [1]");
        CHECK(close_f(C->rt->buffer_f32[2], 5.0f, 1e-6f), "fp32 matmul [2]");
        CHECK(close_f(C->rt->buffer_f32[3], 5.0f, 1e-6f), "fp32 matmul [3]");
    }

    lancius_schedule_destroy(s);
    lancius_arena_destroy(scratch);
    lancius_graph_destroy(g);
}

static void test_serialization_fp32(void) {
    const char* path = "fp32_roundtrip.lancius";

    lancius_graph* g = lancius_graph_create();

    lancius_node* X = lancius_input(g, 2, 2);
    lancius_node* W = lancius_input(g, 2, 2);
    lancius_node* M = lancius_matmul(g, X, W);
    (void)M;

    float* wmem = (float*)malloc(4 * sizeof(float));
    CHECK(wmem != NULL, "fp32 weight allocation");

    if (!wmem) {
        lancius_graph_destroy(g);
        return;
    }

    wmem[0] = 1.5f;
    wmem[1] = -2.5f;
    wmem[2] = 3.25f;
    wmem[3] = 4.75f;

    lancius_node_bind_owned_heap_f32(W, wmem);

    lancius_graph_save(g, path);
    lancius_graph_destroy(g);

    lancius_graph* gl = lancius_graph_load(path);
    CHECK(gl != NULL, "fp32 model loaded");

    if (gl) {
        lancius_node* Wl = NULL;

        for (uint32_t i = 0; i < gl->node_count; i++) {
            lancius_node* n = gl->nodes[i];
            if (n->op == LANCIUS_OP_INPUT &&
                n->ndim == 2 &&
                n->shape[0] == 2 &&
                n->shape[1] == 2 &&
                n->dtype == LANCIUS_DTYPE_FP32 &&
                n->rt->buffer_f32 != NULL) {
                Wl = n;
                break;
            }
        }

        CHECK(Wl != NULL, "fp32 weight tensor loaded");

        if (Wl && Wl->rt->buffer_f32) {
            CHECK(close_f(Wl->rt->buffer_f32[0], 1.5f, 0.0f), "fp32 weight [0]");
            CHECK(close_f(Wl->rt->buffer_f32[1], -2.5f, 0.0f), "fp32 weight [1]");
            CHECK(close_f(Wl->rt->buffer_f32[2], 3.25f, 0.0f), "fp32 weight [2]");
            CHECK(close_f(Wl->rt->buffer_f32[3], 4.75f, 0.0f), "fp32 weight [3]");
        }

        lancius_graph_destroy(gl);
    }

    remove(path);
}

static void fill_det(double* p, size_t n, unsigned seed) {
    unsigned x = seed;
    for (size_t i = 0; i < n; i++) {
        x = x * 1664525u + 1013904223u;
        p[i] = ((double)(x >> 8) / 16777216.0) - 0.5;
    }
}

static void test_int8_matmul(void) {
    enum { M = 4, K = 70, N = 9 };
    double a[M * K], b[K * N];
    fill_det(a, M * K, 301);
    fill_det(b, K * N, 302);
    double maxa = 0.0, maxb = 0.0;
    for (size_t i = 0; i < M * K; i++) if (fabs(a[i]) > maxa) maxa = fabs(a[i]);
    for (size_t i = 0; i < K * N; i++) if (fabs(b[i]) > maxb) maxb = fabs(b[i]);
    double sa = maxa > 0.0 ? maxa / 127.0 : 1.0;
    double sb = maxb > 0.0 ? maxb / 127.0 : 1.0;
    int8_t a8[M * K], b8[K * N];
    for (size_t i = 0; i < M * K; i++) {
        double q = round(a[i] / sa);
        if (q > 127.0) q = 127.0;
        if (q < -128.0) q = -128.0;
        a8[i] = (int8_t)q;
    }
    for (size_t i = 0; i < K * N; i++) {
        double q = round(b[i] / sb);
        if (q > 127.0) q = 127.0;
        if (q < -128.0) q = -128.0;
        b8[i] = (int8_t)q;
    }
    double out[M * N];
    kernel_matmul_int8(out, a8, b8, M, K, N, sa, sb);
    int exact = 1;
    for (size_t r = 0; r < M && exact; r++)
        for (size_t c = 0; c < N && exact; c++) {
            int64_t sum = 0;
            for (size_t k = 0; k < K; k++) sum += (int64_t)a8[r * K + k] * (int64_t)b8[k * N + c];
            double want = (double)sum * (sa * sb);
            if (fabs(out[r * N + c] - want) > 1e-12 * (1.0 + fabs(want))) exact = 0;
        }
    CHECK(exact, "kernel_matmul_int8 matches int64 accumulation");

    double ref[M * N];
    kernel_matmul(ref, a, b, M, K, N);
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < M * N; i++) { num += (out[i] - ref[i]) * (out[i] - ref[i]); den += ref[i] * ref[i]; }
    CHECK(den > 0.0 && sqrt(num / den) < 0.02, "INT8 matmul within quantization error of FP64");

    /* Scheduler path: a 2D INPUT weight is quantized in place and MATMUL
     * dispatches to the INT8 kernel with dynamically quantized activations. */
    enum { SA = 4, SK = 64, SN = 32 };
    lancius_graph* g = lancius_graph_create();
    lancius_node* A = lancius_input(g, SA, SK);
    lancius_node* W = lancius_input(g, SK, SN);
    lancius_node* C = lancius_matmul(g, A, W);
    CHECK(g && A && W && C, "INT8 scheduler graph builds");
    if (!A || !W || !C) { if (g) lancius_graph_destroy(g); return; }
    double ad[SA * SK], wd[SK * SN];
    fill_det(ad, SA * SK, 303);
    fill_det(wd, SK * SN, 304);
    A->rt->buffer = ad;
    W->rt->buffer = wd;
    lancius_quantize_graph(g);
    CHECK(W->dtype == LANCIUS_DTYPE_INT8 && W->rt->buffer_int8 != NULL && W->scale > 0.0,
          "2D matmul weight is quantized");
    CHECK(A->dtype == LANCIUS_DTYPE_FP64, "activation input stays FP64");

    lancius_schedule* s = lancius_ir_schedule(g);
    lancius_arena* ar = lancius_arena_create(16 * 1024 * 1024);
    CHECK(s && ar, "INT8 scheduler allocates");
    if (s && ar) {
        lancius_clear_error();
        lancius_schedule_execute(s, ar);
        CHECK(lancius_get_error() == LANCIUS_ERROR_OK, "INT8 matmul executes");
        double refm[SA * SN];
        kernel_matmul(refm, ad, wd, SA, SK, SN);
        double n2 = 0.0, d2 = 0.0;
        const double* got = C->rt->buffer;
        CHECK(got != NULL, "INT8 matmul produced output");
        if (got) {
            for (size_t i = 0; i < SA * SN; i++) { n2 += (got[i] - refm[i]) * (got[i] - refm[i]); d2 += refm[i] * refm[i]; }
            CHECK(d2 > 0.0 && sqrt(n2 / d2) < 0.02, "scheduler INT8 output within quantization error");
        }

        /* A corrupt (zero) weight scale must fail loud, not emit NaN. */
        double saved = W->scale;
        W->scale = 0.0;
        for (uint32_t w = 0; w < s->wave_count; w++)
            for (uint32_t k = 0; k < s->waves[w].node_count; k++) {
                lancius_node* nn = s->waves[w].nodes[k];
                if (nn->op != LANCIUS_OP_INPUT && nn->op != LANCIUS_OP_CONST) nn->rt->buffer = NULL;
            }
        lancius_arena_reset(ar);
        lancius_clear_error();
        lancius_schedule_execute(s, ar);
        CHECK(lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "zero INT8 scale fails loud");
        W->scale = saved;
    }
    if (s) lancius_schedule_destroy(s);
    if (ar) lancius_arena_destroy(ar);
    lancius_graph_destroy(g);
}

static void test_native_f32_kernels(void) {
    enum { N = 64, S = 4, H = 2, D = 3 };
    float af[N], bf[N], of[N];
    double ad[N], bd[N];
    for (int i = 0; i < N; i++) {
        af[i] = (float)(sin((double)i * 0.3) * 1.5);
        bf[i] = (float)(cos((double)i * 0.2) * 0.5);
        ad[i] = (double)af[i];
        bd[i] = (double)bf[i];
    }

    kernel_add_f32(of, af, bf, N);
    int ok = 1;
    for (int i = 0; i < N; i++) {
        double want = ad[i] + bd[i];
        if (fabs((double)of[i] - want) > 1e-6 * (1.0 + fabs(want))) ok = 0;
    }
    CHECK(ok, "kernel_add_f32 matches FP64 on widened inputs");

    kernel_mul_f32(of, af, bf, N);
    ok = 1;
    for (int i = 0; i < N; i++) {
        double want = ad[i] * bd[i];
        if (fabs((double)of[i] - want) > 1e-6 * (1.0 + fabs(want))) ok = 0;
    }
    CHECK(ok, "kernel_mul_f32 matches FP64 on widened inputs");

    {
        double gref[N];
        float ref32[N];
        kernel_gelu(gref, ad, N);
        for (int i = 0; i < N; i++) ref32[i] = (float)gref[i];
        kernel_gelu_f32(of, af, N);
        ok = 1;
        for (int i = 0; i < N; i++)
            if (fabs((double)of[i] - (double)ref32[i]) > 1e-5 * (1.0 + fabs((double)ref32[i]))) ok = 0;
        CHECK(ok, "kernel_gelu_f32 matches the FP64 GELU");
    }

    {
        enum { R = 3, C = 5 };
        float xin[R * C], xout[R * C];
        for (int i = 0; i < R * C; i++) xin[i] = (float)(sin((double)i) * 2.0);
        kernel_softmax_f32(xout, xin, R, C);
        ok = 1;
        for (int r = 0; r < R; r++) {
            double m = xin[r * C];
            for (int c = 1; c < C; c++) if (xin[r * C + c] > m) m = xin[r * C + c];
            double sum = 0.0;
            for (int c = 0; c < C; c++) sum += exp((double)xin[r * C + c] - m);
            for (int c = 0; c < C; c++) {
                double want = exp((double)xin[r * C + c] - m) / sum;
                if (fabs((double)xout[r * C + c] - want) > 1e-5) ok = 0;
            }
        }
        CHECK(ok, "kernel_softmax_f32 matches the FP64 softmax");
    }

    {
        enum { R = 4, C = 8 };
        float xin[R * C], gam[C], xout[R * C];
        double xd[R * C], gd[C], rd[R * C];
        for (int i = 0; i < R * C; i++) { xin[i] = (float)(cos((double)i * 0.4)); xd[i] = (double)xin[i]; }
        for (int i = 0; i < C; i++) { gam[i] = (float)(0.5 + 0.1 * i); gd[i] = (double)gam[i]; }
        kernel_rmsnorm_f32(xout, xin, gam, R, C, 1e-5f);
        kernel_rmsnorm(rd, xd, gd, R, C, 1e-5);
        ok = 1;
        for (int i = 0; i < R * C; i++)
            if (fabs((double)xout[i] - rd[i]) > 1e-4 * (1.0 + fabs(rd[i]))) ok = 0;
        CHECK(ok, "kernel_rmsnorm_f32 matches the FP64 RMSNorm");
    }

    {
        float q[S * H * D], k[S * H * D], v[S * H * D], o[S * H * D];
        double qd[S * H * D], kd[S * H * D], vd[S * H * D], od[S * H * D];
        for (int i = 0; i < S * H * D; i++) {
            q[i] = (float)(sin((double)i * 0.7) * 0.8); qd[i] = (double)q[i];
            k[i] = (float)(cos((double)i * 0.3)); kd[i] = (double)k[i];
            v[i] = (float)(sin((double)i * 1.1) * 0.5); vd[i] = (double)v[i];
        }
        kernel_attention_f32(o, q, k, v, S, H, D);
        kernel_attention(od, qd, kd, vd, S, H, D);
        ok = 1;
        for (int i = 0; i < S * H * D; i++)
            if (fabs((double)o[i] - od[i]) > 1e-5 * (1.0 + fabs(od[i]))) ok = 0;
        CHECK(ok, "kernel_attention_f32 matches the FP64 fused attention");
    }
}

/* The SDPA training-attention chain (matmul_batched -> mul -> add -> softmax
 * -> matmul_batched) must run entirely natively in FP32. */
static void test_native_f32_sdpa(void) {
    /* The composed sdpa path is defined for q [Tq,H,D] with Tq == H (its
     * batched matmul pairs the sequence axis of q with the head axis of K^T),
     * so the audit uses a square configuration. */
    enum { S = 2, H = 2, D = 3 };
    float qf[S * H * D], kf[S * H * D], vf[S * H * D], maskf[S * S];
    double qd[S * H * D], kd[S * H * D], vd[S * H * D], maskd[S * S];
    for (int i = 0; i < S * H * D; i++) {
        qf[i] = (float)(sin((double)i * 0.7) * 0.8); qd[i] = (double)qf[i];
        kf[i] = (float)(cos((double)i * 0.3)); kd[i] = (double)kf[i];
        vf[i] = (float)(sin((double)i * 1.1) * 0.5); vd[i] = (double)vf[i];
    }
    for (int i = 0; i < S; i++)
        for (int j = 0; j < S; j++) {
            maskf[i * S + j] = (float)((j > i) ? -1e30 : ((i == 2 && j == 1) ? -0.5 : 0.0));
            maskd[i * S + j] = (double)maskf[i * S + j];
        }

    double ref[S * H * D];
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* Q = lancius_input_3d(g, S, H, D);
        lancius_node* K = lancius_input_3d(g, S, H, D);
        lancius_node* V = lancius_input_3d(g, S, H, D);
        lancius_node* M = lancius_input(g, S, S);
        lancius_node* A = (Q && K && V && M) ? lancius_attention_sdpa(g, Q, K, V, M) : NULL;
        CHECK(A != NULL, "sdpa chain graph builds");
        if (A && Q && K && V && M) {
            Q->rt->buffer = qd; K->rt->buffer = kd; V->rt->buffer = vd; M->rt->buffer = maskd;
            lancius_schedule* sc = lancius_ir_schedule(g);
            lancius_arena* ar = lancius_arena_create(8 * 1024 * 1024);
            if (sc && ar) {
                lancius_clear_error();
                lancius_schedule_execute(sc, ar);
                CHECK(lancius_get_error() == LANCIUS_ERROR_OK, "sdpa chain executes in FP64");
                if (A->rt->buffer) memcpy(ref, A->rt->buffer, sizeof(ref));
            } else {
                CHECK(0, "sdpa chain schedules");
            }
            if (sc) lancius_schedule_destroy(sc);
            if (ar) lancius_arena_destroy(ar);
        }
        lancius_graph_destroy(g);
    }

    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* Q = lancius_input_3d(g, S, H, D);
        lancius_node* K = lancius_input_3d(g, S, H, D);
        lancius_node* V = lancius_input_3d(g, S, H, D);
        lancius_node* M = lancius_input(g, S, S);
        lancius_node* A = (Q && K && V && M) ? lancius_attention_sdpa(g, Q, K, V, M) : NULL;
        CHECK(A != NULL, "sdpa chain graph builds (fp32)");
        if (A) {
            /* Every non-INPUT node of the chain is FP32-stored. */
            for (uint32_t i = 0; i < g->node_count; i++) {
                lancius_node* n = g->nodes[i];
                if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST) continue;
                n->dtype = LANCIUS_DTYPE_FP32;
                if (n->rt) n->rt->dtype = LANCIUS_DTYPE_FP32;
            }
            lancius_node_bind_external_f32(Q, qf);
            lancius_node_bind_external_f32(K, kf);
            lancius_node_bind_external_f32(V, vf);
            lancius_node_bind_external_f32(M, maskf);
            lancius_schedule* sc = lancius_ir_schedule(g);
            lancius_arena* ar = lancius_arena_create(8 * 1024 * 1024);
            if (sc && ar) {
                lancius_clear_error();
                lancius_schedule_execute(sc, ar);
                CHECK(lancius_get_error() == LANCIUS_ERROR_OK, "sdpa chain executes in FP32");
                CHECK(A->rt->buffer_f32 != NULL, "sdpa chain output is FP32");
                int ok = 1;
                if (A->rt->buffer_f32)
                    for (int i = 0; i < S * H * D; i++)
                        if (fabs((double)A->rt->buffer_f32[i] - ref[i]) > 1e-5 * (1.0 + fabs(ref[i]))) ok = 0;
                CHECK(ok, "native FP32 sdpa chain matches the FP64 twin");
            } else {
                CHECK(0, "sdpa chain schedules (fp32)");
            }
            if (sc) lancius_schedule_destroy(sc);
            if (ar) lancius_arena_destroy(ar);
        }
        lancius_graph_destroy(g);
    }
}

/* Native FP32 backward kernels match the same formulas evaluated in FP64. */
static void test_native_f32_backward(void) {
    enum { N = 32 };
    float gf[N], xf[N], of[N];
    double gd[N], xd[N], ref[N];
    for (int i = 0; i < N; i++) {
        gf[i] = (float)(0.5 + 0.1 * sin((double)i));
        xf[i] = (float)(sin((double)i * 0.4) * 1.5);
        gd[i] = (double)gf[i];
        xd[i] = (double)xf[i];
    }
    int ok;
#define CLOSE_F32(what) do { \
        ok = 1; \
        for (int i_ = 0; i_ < N; i_++) \
            if (fabs((double)of[i_] - ref[i_]) > 1e-5 * (1.0 + fabs(ref[i_]))) ok = 0; \
        CHECK(ok, what); \
    } while (0)

    for (int i = 0; i < N; i++) ref[i] = xd[i] > 0.0 ? gd[i] : 0.0;
    kernel_relu_bwd_f32(of, gf, xf, N);
    CLOSE_F32("kernel_relu_bwd_f32 matches the definition");

    for (int i = 0; i < N; i++) {
        double v = xd[i], t = tanh(0.7978845608028654 * (v + 0.044715 * v * v * v));
        ref[i] = gd[i] * (0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * v * v));
    }
    kernel_gelu_bwd_f32(of, gf, xf, N);
    CLOSE_F32("kernel_gelu_bwd_f32 matches the analytic derivative");

    for (int i = 0; i < N; i++) ref[i] = gd[i] * (1.0 - xd[i] * xd[i]);
    kernel_tanh_bwd_f32(of, gf, xf, N);
    CLOSE_F32("kernel_tanh_bwd_f32 matches 1-y^2");

    for (int i = 0; i < N; i++) ref[i] = gd[i] * xd[i];
    kernel_exp_bwd_f32(of, gf, xf, N);
    CLOSE_F32("kernel_exp_bwd_f32 matches y");

    for (int i = 0; i < N; i++) { xf[i] = (float)(0.5 + 0.01 * i); xd[i] = (double)xf[i]; }
    for (int i = 0; i < N; i++) ref[i] = gd[i] / xd[i];
    kernel_log_bwd_f32(of, gf, xf, N);
    CLOSE_F32("kernel_log_bwd_f32 matches 1/x");

    for (int i = 0; i < N; i++) ref[i] = gd[i] * xd[i] * (1.0 - xd[i]);
    kernel_sigmoid_bwd_f32(of, gf, xf, N);
    CLOSE_F32("kernel_sigmoid_bwd_f32 matches y(1-y)");

    {
        enum { R = 3, C = 5 };
        float dyf[R * C], yf[R * C];
        double rref[R * C];
        for (int i = 0; i < R * C; i++) {
            dyf[i] = (float)(sin((double)i) * 0.7);
            yf[i] = (float)(0.1 + 0.05 * i);
        }
        for (int r = 0; r < R; r++) {
            double dot = 0.0;
            for (int c2 = 0; c2 < C; c2++) dot += (double)dyf[r * C + c2] * (double)yf[r * C + c2];
            for (int c2 = 0; c2 < C; c2++)
                rref[r * C + c2] = (double)yf[r * C + c2] * ((double)dyf[r * C + c2] - dot);
        }
        kernel_softmax_bwd_f32(of, dyf, yf, R, C);
        ok = 1;
        for (int i = 0; i < R * C; i++)
            if (fabs((double)of[i] - rref[i]) > 1e-5 * (1.0 + fabs(rref[i]))) ok = 0;
        CHECK(ok, "kernel_softmax_bwd_f32 matches y(dy - <dy,y>)");
    }
#undef CLOSE_F32
}

/* FP32 attention backward matches the FP64 kernels. */
static void test_native_f32_attention_bwd(void) {
    enum { S = 4, H = 2, D = 3 };
    float gf[S * H * D], qf[S * H * D], kf[S * H * D], vf[S * H * D];
    double gd[S * H * D], qd[S * H * D], kd[S * H * D], vd[S * H * D];
    for (int i = 0; i < S * H * D; i++) {
        gf[i] = (float)(sin((double)i * 0.5) * 0.6); gd[i] = (double)gf[i];
        qf[i] = (float)(cos((double)i * 0.7) * 0.8); qd[i] = (double)qf[i];
        kf[i] = (float)(sin((double)i * 0.3));       kd[i] = (double)kf[i];
        vf[i] = (float)(cos((double)i * 1.1) * 0.5); vd[i] = (double)vf[i];
    }
    float of[S * H * D];
    double od[S * H * D];
    double ref[S * H * D];
    int ok = 1;

    kernel_attention_bwd_q(od, gd, qd, kd, vd, S, H, D);
    for (int i = 0; i < S * H * D; i++) ref[i] = od[i];
    kernel_attention_bwd_q_f32(of, gf, qf, kf, vf, S, H, D);
    for (int i = 0; i < S * H * D; i++) if (fabs((double)of[i] - ref[i]) > 1e-5 * (1.0 + fabs(ref[i]))) ok = 0;
    CHECK(ok, "kernel_attention_bwd_q_f32 matches FP64");

    ok = 1;
    kernel_attention_bwd_k(od, gd, qd, kd, vd, S, H, D);
    for (int i = 0; i < S * H * D; i++) ref[i] = od[i];
    kernel_attention_bwd_k_f32(of, gf, qf, kf, vf, S, H, D);
    for (int i = 0; i < S * H * D; i++) if (fabs((double)of[i] - ref[i]) > 1e-5 * (1.0 + fabs(ref[i]))) ok = 0;
    CHECK(ok, "kernel_attention_bwd_k_f32 matches FP64");

    ok = 1;
    kernel_attention_bwd_v(od, gd, qd, kd, vd, S, H, D);
    for (int i = 0; i < S * H * D; i++) ref[i] = od[i];
    kernel_attention_bwd_v_f32(of, gf, qf, kf, vf, S, H, D);
    for (int i = 0; i < S * H * D; i++) if (fabs((double)of[i] - ref[i]) > 1e-5 * (1.0 + fabs(ref[i]))) ok = 0;
    CHECK(ok, "kernel_attention_bwd_v_f32 matches FP64");
}

/* FP16 is a storage dtype: 2 bytes per element, exact FP64 compute. */
static void test_fp16_storage(void) {
    /* round-trip sanity over a few key values */
    float vals[] = {0.0f, -0.0f, 1.0f, -2.0f, 0.5f, 65504.0f, 0.00006103515625f};
    int ok = 1;
    for (size_t i = 0; i < sizeof(vals)/sizeof(vals[0]); i++) {
        uint16_t h = lancius_f32_to_fp16(vals[i]);
        float back = lancius_fp16_to_f32(h);
        if (back != vals[i]) ok = 0;
    }
    CHECK(ok, "fp16 round-trip exact for representative finite values");
    CHECK(lancius_f32_to_fp16(1.0f) == 0x3C00u, "1.0 encodes as 0x3C00");
    CHECK(lancius_fp16_to_f32(0x3C00u) == 1.0f, "0x3C00 decodes to 1.0");
    CHECK(lancius_dtype_size(LANCIUS_DTYPE_FP16) == 2, "fp16 is two bytes");

    enum { R = 4, C = 8 };
    double xd[R * C], gd[C];
    for (int i = 0; i < R * C; i++) xd[i] = sin((double)i * 0.5) * 1.2;
    for (int i = 0; i < C; i++) gd[i] = 0.7 + 0.05 * i;

    double ref[R * C];
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, R, C);
        lancius_node* GM = lancius_input(g, 1, C);
        lancius_node* sm = X ? lancius_softmax(g, X) : NULL;
        lancius_node* ge = sm ? lancius_gelu(g, sm) : NULL;
        lancius_node* rn = (ge && GM) ? lancius_rmsnorm(g, ge, GM) : NULL;
        CHECK(rn != NULL, "fp16 twin graph builds");
        if (rn && X && GM) {
            X->rt->buffer = xd;
            GM->rt->buffer = gd;
            lancius_schedule* sc = lancius_ir_schedule(g);
            lancius_arena* ar = lancius_arena_create(4 * 1024 * 1024);
            if (sc && ar) {
                lancius_clear_error();
                lancius_schedule_execute(sc, ar);
                CHECK(lancius_get_error() == LANCIUS_ERROR_OK, "FP64 twin executes (fp16)");
                memcpy(ref, rn->rt->buffer, sizeof(ref));
            }
            if (sc) lancius_schedule_destroy(sc);
            if (ar) lancius_arena_destroy(ar);
        }
        lancius_graph_destroy(g);
    }

    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, R, C);
        lancius_node* GM = lancius_input(g, 1, C);
        lancius_node* sm = X ? lancius_softmax(g, X) : NULL;
        lancius_node* ge = sm ? lancius_gelu(g, sm) : NULL;
        lancius_node* rn = (ge && GM) ? lancius_rmsnorm(g, ge, GM) : NULL;
        CHECK(rn != NULL, "fp16 chain builds");
        if (rn) {
            CHECK(lancius_graph_set_activation_dtype(g, LANCIUS_DTYPE_FP16) == 3,
                  "fp16 storage policy marks the activations");
            X->rt->buffer = xd;
            GM->rt->buffer = gd;
            lancius_schedule* sc = lancius_ir_schedule(g);
            lancius_arena* ar = lancius_arena_create(4 * 1024 * 1024);
            if (sc && ar) {
                lancius_clear_error();
                lancius_schedule_execute(sc, ar);
                CHECK(lancius_get_error() == LANCIUS_ERROR_OK, "fp16 chain executes");
                CHECK(rn->rt->buffer_fp16 != NULL && rn->rt->buffer == NULL,
                      "the result lives in the fp16 buffer");
                int ok2 = 1;
                if (rn->rt->buffer_fp16)
                    for (int i = 0; i < R * C; i++) {
                        double got = (double)lancius_fp16_to_f32(rn->rt->buffer_fp16[i]);
                        if (fabs(got - ref[i]) > 0.01 * (1.0 + fabs(ref[i]))) ok2 = 0;
                    }
                CHECK(ok2, "fp16 storage matches the FP64 twin within fp16 precision");
                size_t fp_bytes = 0, f64_bytes = 0;
                (void)lancius_node_bytes_checked(rn, &fp_bytes);
                rn->dtype = LANCIUS_DTYPE_FP64;
                (void)lancius_node_bytes_checked(rn, &f64_bytes);
                rn->dtype = LANCIUS_DTYPE_FP16;
                CHECK(fp_bytes * 4 == f64_bytes, "fp16 uses a quarter of the FP64 bytes");
            } else {
                CHECK(0, "fp16 chain schedules");
            }
            if (sc) lancius_schedule_destroy(sc);
            if (ar) lancius_arena_destroy(ar);
        }
        lancius_graph_destroy(g);
    }

    /* Native half compute (small elementwise ops): compare to FP64 twin. */
    {
        double xv[4] = {0.5, 1.0, 1.5, 2.0};
        double yv[4] = {2.0, 4.0, 0.5, 1.0};
        double ref_log[4], ref_div[4];
        /* FP64 reference */
        {
            lancius_graph* g = lancius_graph_create();
            lancius_node* X = lancius_input(g, 1, 4);
            lancius_node* Y = lancius_input(g, 1, 4);
            lancius_node* L = (X && Y) ? lancius_log(g, X) : NULL;
            lancius_node* D = (X && Y) ? lancius_div(g, X, Y) : NULL;
            CHECK(L && D, "fp16 log/div ref graph builds");
            if (L && D && X && Y) {
                X->rt->buffer = xv; Y->rt->buffer = yv;
                lancius_schedule* sc = lancius_ir_schedule(g);
                lancius_arena* ar = lancius_arena_create(1024 * 1024);
                if (sc && ar) {
                    lancius_clear_error(); lancius_schedule_execute(sc, ar);
                    CHECK(lancius_get_error() == LANCIUS_ERROR_OK, "fp16 log/div ref executes");
                    memcpy(ref_log, L->rt->buffer, sizeof(ref_log));
                    memcpy(ref_div, D->rt->buffer, sizeof(ref_div));
                } else { CHECK(0, "fp16 log/div ref schedules"); }
                if (sc) lancius_schedule_destroy(sc);
                if (ar) lancius_arena_destroy(ar);
            }
            lancius_graph_destroy(g);
        }
        /* FP16 native compute */
        {
            lancius_graph* g = lancius_graph_create();
            lancius_node* X = lancius_input(g, 1, 4);
            lancius_node* Y = lancius_input(g, 1, 4);
            lancius_node* L = (X && Y) ? lancius_log(g, X) : NULL;
            lancius_node* D = (X && Y) ? lancius_div(g, X, Y) : NULL;
            CHECK(L && D, "fp16 log/div native graph builds");
            if (L && D && X && Y) {
                CHECK(lancius_graph_set_activation_dtype(g, LANCIUS_DTYPE_FP16) == 2,
                      "fp16 log/div policy marks activations");
                X->rt->buffer = xv; Y->rt->buffer = yv;
                lancius_schedule* sc = lancius_ir_schedule(g);
                lancius_arena* ar = lancius_arena_create(1024 * 1024);
                if (sc && ar) {
                    lancius_clear_error(); lancius_schedule_execute(sc, ar);
                    CHECK(lancius_get_error() == LANCIUS_ERROR_OK, "fp16 log/div executes");
                    int ok_log = 1, ok_div = 1;
                    for (int i = 0; i < 4; i++) {
                        double gl = (double)lancius_fp16_to_f32(L->rt->buffer_fp16[i]);
                        double gd = (double)lancius_fp16_to_f32(D->rt->buffer_fp16[i]);
                        if (fabs(gl - ref_log[i]) > 0.01 * (1.0 + fabs(ref_log[i]))) ok_log = 0;
                        if (fabs(gd - ref_div[i]) > 0.01 * (1.0 + fabs(ref_div[i]))) ok_div = 0;
                    }
                    CHECK(ok_log, "fp16 native log matches FP64 within fp16 precision");
                    CHECK(ok_div, "fp16 native div matches FP64 within fp16 precision");
                } else { CHECK(0, "fp16 log/div schedules"); }
                if (sc) lancius_schedule_destroy(sc);
                if (ar) lancius_arena_destroy(ar);
            }
            lancius_graph_destroy(g);
        }
    }

    /* Native half GELU: compare to FP64 twin. */
    {
        double xv[5] = {-2.0, -0.5, 0.0, 0.5, 2.0};
        double ref[5];
        {
            lancius_graph* g = lancius_graph_create();
            lancius_node* X = lancius_input(g, 1, 5);
            lancius_node* Y = X ? lancius_gelu(g, X) : NULL;
            CHECK(Y != NULL, "fp16 gelu ref graph builds");
            if (Y && X) {
                X->rt->buffer = xv;
                lancius_schedule* sc = lancius_ir_schedule(g);
                lancius_arena* ar = lancius_arena_create(1024 * 1024);
                if (sc && ar) {
                    lancius_clear_error(); lancius_schedule_execute(sc, ar);
                    CHECK(lancius_get_error() == LANCIUS_ERROR_OK, "fp16 gelu ref executes");
                    memcpy(ref, Y->rt->buffer, sizeof(ref));
                } else { CHECK(0, "fp16 gelu ref schedules"); }
                if (sc) lancius_schedule_destroy(sc);
                if (ar) lancius_arena_destroy(ar);
            }
            lancius_graph_destroy(g);
        }
        {
            lancius_graph* g = lancius_graph_create();
            lancius_node* X = lancius_input(g, 1, 5);
            lancius_node* Y = X ? lancius_gelu(g, X) : NULL;
            CHECK(Y != NULL, "fp16 gelu native graph builds");
            if (Y && X) {
                CHECK(lancius_graph_set_activation_dtype(g, LANCIUS_DTYPE_FP16) == 1,
                      "fp16 gelu policy marks activation");
                X->rt->buffer = xv;
                lancius_schedule* sc = lancius_ir_schedule(g);
                lancius_arena* ar = lancius_arena_create(1024 * 1024);
                if (sc && ar) {
                    lancius_clear_error(); lancius_schedule_execute(sc, ar);
                    CHECK(lancius_get_error() == LANCIUS_ERROR_OK, "fp16 gelu executes");
                    int ok_g = 1;
                    for (int i = 0; i < 5; i++) {
                        double gg = (double)lancius_fp16_to_f32(Y->rt->buffer_fp16[i]);
                        if (fabs(gg - ref[i]) > 0.01 * (1.0 + fabs(ref[i]))) ok_g = 0;
                    }
                    CHECK(ok_g, "fp16 native gelu matches FP64 within fp16 precision");
                } else { CHECK(0, "fp16 gelu schedules"); }
                if (sc) lancius_schedule_destroy(sc);
                if (ar) lancius_arena_destroy(ar);
            }
            lancius_graph_destroy(g);
        }
    }
}

/* BF16 is a storage dtype: 2 bytes per element, exact FP64 compute. */
static void test_bf16_storage(void) {
    int ident = 1;
    for (uint32_t v = 0; v < 65536; v++) {
        float f = lancius_bf16_to_f32((uint16_t)v);
        if (lancius_f32_to_bf16(f) != (uint16_t)v) ident = 0;
    }
    CHECK(ident, "bf16 -> f32 -> bf16 is the identity over all 65536 values");
    CHECK(lancius_f32_to_bf16(1.0f) == 0x3F80u, "1.0 encodes as 0x3F80");
    CHECK(lancius_bf16_to_f32(0x3F80u) == 1.0f, "0x3F80 decodes to 1.0");
    CHECK(lancius_dtype_size(LANCIUS_DTYPE_BF16) == 2, "bf16 is two bytes");

    enum { R = 4, C = 8 };
    double xd[R * C], gd[C];
    for (int i = 0; i < R * C; i++) xd[i] = sin((double)i * 0.5) * 1.2;
    for (int i = 0; i < C; i++) gd[i] = 0.7 + 0.05 * i;

    double ref[R * C];
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, R, C);
        lancius_node* GM = lancius_input(g, 1, C);
        lancius_node* sm = X ? lancius_softmax(g, X) : NULL;
        lancius_node* ge = sm ? lancius_gelu(g, sm) : NULL;
        lancius_node* rn = (ge && GM) ? lancius_rmsnorm(g, ge, GM) : NULL;
        CHECK(rn != NULL, "bf16 twin graph builds");
        if (rn && X && GM) {
            X->rt->buffer = xd;
            GM->rt->buffer = gd;
            lancius_schedule* sc = lancius_ir_schedule(g);
            lancius_arena* ar = lancius_arena_create(4 * 1024 * 1024);
            if (sc && ar) {
                lancius_clear_error();
                lancius_schedule_execute(sc, ar);
                CHECK(lancius_get_error() == LANCIUS_ERROR_OK, "FP64 twin executes");
                memcpy(ref, rn->rt->buffer, sizeof(ref));
            }
            if (sc) lancius_schedule_destroy(sc);
            if (ar) lancius_arena_destroy(ar);
        }
        lancius_graph_destroy(g);
    }

    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, R, C);
        lancius_node* GM = lancius_input(g, 1, C);
        lancius_node* sm = X ? lancius_softmax(g, X) : NULL;
        lancius_node* ge = sm ? lancius_gelu(g, sm) : NULL;
        lancius_node* rn = (ge && GM) ? lancius_rmsnorm(g, ge, GM) : NULL;
        CHECK(rn != NULL, "bf16 chain builds");
        if (rn) {
            CHECK(lancius_graph_set_activation_dtype(g, LANCIUS_DTYPE_BF16) == 3,
                  "bf16 storage policy marks the activations");
            X->rt->buffer = xd;
            GM->rt->buffer = gd;
            lancius_schedule* sc = lancius_ir_schedule(g);
            lancius_arena* ar = lancius_arena_create(4 * 1024 * 1024);
            if (sc && ar) {
                lancius_clear_error();
                lancius_schedule_execute(sc, ar);
                CHECK(lancius_get_error() == LANCIUS_ERROR_OK, "bf16 chain executes");
                CHECK(rn->rt->buffer_bf16 != NULL && rn->rt->buffer == NULL,
                      "the result lives in the bf16 buffer");
                int ok = 1;
                if (rn->rt->buffer_bf16)
                    for (int i = 0; i < R * C; i++) {
                        double got = (double)lancius_bf16_to_f32(rn->rt->buffer_bf16[i]);
                        if (fabs(got - ref[i]) > 0.05 * (1.0 + fabs(ref[i]))) ok = 0;
                    }
                CHECK(ok, "bf16 storage matches the FP64 twin within bf16 precision");
                size_t bf_bytes = 0, f64_bytes = 0;
                (void)lancius_node_bytes_checked(rn, &bf_bytes);
                rn->dtype = LANCIUS_DTYPE_FP64;
                (void)lancius_node_bytes_checked(rn, &f64_bytes);
                rn->dtype = LANCIUS_DTYPE_BF16;
                CHECK(bf_bytes * 4 == f64_bytes, "bf16 uses a quarter of the FP64 bytes");
            } else {
                CHECK(0, "bf16 chain schedules");
            }
            if (sc) lancius_schedule_destroy(sc);
            if (ar) lancius_arena_destroy(ar);
        }
        lancius_graph_destroy(g);
    }
}

/* A chain of native FP32 ops executes through the scheduler without widening. */
static void test_native_f32_scheduler(void) {
    enum { R = 4, C = 8 };
    float xin[R * C], gam[C];
    double xd[R * C], gd[C];
    for (int i = 0; i < R * C; i++) { xin[i] = (float)(sin((double)i * 0.5) * 1.2); xd[i] = (double)xin[i]; }
    for (int i = 0; i < C; i++) { gam[i] = (float)(0.7 + 0.05 * i); gd[i] = (double)gam[i]; }

    double ref_final[R * C];
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, R, C);
        lancius_node* GM = lancius_input(g, 1, C);
        lancius_node* sm = X ? lancius_softmax(g, X) : NULL;
        lancius_node* ge = sm ? lancius_gelu(g, sm) : NULL;
        lancius_node* rn = (ge && GM) ? lancius_rmsnorm(g, ge, GM) : NULL;
        CHECK(rn != NULL, "fp32 chain graph builds (FP64 twin)");
        CHECK(X != NULL && GM != NULL, "fp32 chain inputs exist");
        if (rn && X && GM) {
            X->rt->buffer = xd;
            GM->rt->buffer = gd;
            lancius_schedule* s = lancius_ir_schedule(g);
            lancius_arena* ar = lancius_arena_create(4 * 1024 * 1024);
            if (s && ar) {
                lancius_clear_error();
                lancius_schedule_execute(s, ar);
                CHECK(lancius_get_error() == LANCIUS_ERROR_OK, "FP64 twin executes");
                memcpy(ref_final, rn->rt->buffer, sizeof(ref_final));
            } else {
                CHECK(0, "FP64 twin schedules");
            }
            if (s) lancius_schedule_destroy(s);
            if (ar) lancius_arena_destroy(ar);
        }
        lancius_graph_destroy(g);
    }

    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* X = lancius_input(g, R, C);
        lancius_node* GM = lancius_input(g, 1, C);
        lancius_node* sm = X ? lancius_softmax(g, X) : NULL;
        lancius_node* ge = sm ? lancius_gelu(g, sm) : NULL;
        lancius_node* rn = (ge && GM) ? lancius_rmsnorm(g, ge, GM) : NULL;
        CHECK(rn != NULL, "fp32 chain graph builds");
        if (rn) {
            lancius_node* f32_nodes[4] = {sm, ge, rn, GM};
            for (int i = 0; i < 3; i++) {
                f32_nodes[i]->dtype = LANCIUS_DTYPE_FP32;
                if (f32_nodes[i]->rt) f32_nodes[i]->rt->dtype = LANCIUS_DTYPE_FP32;
            }
            lancius_node_bind_external_f32(X, xin);
            lancius_node_bind_external_f32(GM, gam);
            lancius_schedule* s = lancius_ir_schedule(g);
            lancius_arena* ar = lancius_arena_create(4 * 1024 * 1024);
            if (s && ar) {
                lancius_clear_error();
                lancius_schedule_execute(s, ar);
                CHECK(lancius_get_error() == LANCIUS_ERROR_OK, "native FP32 chain executes");
                CHECK(rn->rt->buffer_f32 != NULL, "FP32 chain output is in runtime_data_f32");
                int ok = 1;
                if (rn->rt->buffer_f32)
                    for (int i = 0; i < R * C; i++)
                        if (fabs((double)rn->rt->buffer_f32[i] - ref_final[i]) > 1e-4 * (1.0 + fabs(ref_final[i]))) ok = 0;
                CHECK(ok, "native FP32 chain matches the FP64 twin");
            } else {
                CHECK(0, "native FP32 chain schedules");
            }
            if (s) lancius_schedule_destroy(s);
            if (ar) lancius_arena_destroy(ar);
        }
        lancius_graph_destroy(g);
    }
}

int main(void) {
    printf("================================================================\n");
    printf("  LANCIUS v11A2: FP32 PATH AUDIT\n");
    printf("================================================================\n");

    int before;

    before = failures; test_kernel_matmul_f32();    report("FP32 matmul kernel", before);
    before = failures; test_scheduler_fp32_matmul(); report("FP32 scheduler execution", before);
    before = failures; test_serialization_fp32();    report("FP32 serialization roundtrip", before);
    before = failures; test_int8_matmul();           report("INT8 matmul kernel + scheduler", before);
    before = failures; test_bf16_storage();          report("bf16 storage", before);
    before = failures; test_fp16_storage();          report("fp16 storage", before);
    before = failures; test_native_f32_kernels();    report("native FP32 kernels", before);
    before = failures; test_native_f32_scheduler();  report("native FP32 scheduler chain", before);
    before = failures; test_native_f32_sdpa();       report("native FP32 sdpa chain", before);
    before = failures; test_native_f32_backward();   report("native FP32 backward kernels", before);
    before = failures; test_native_f32_attention_bwd(); report("native FP32 attention backward", before);

    printf("================================================================\n");
    printf("  FP32 AUDIT COMPLETE: %d checks, %d failures\n", checks, failures);
    printf("================================================================\n");

    return failures ? 1 : 0;
}
