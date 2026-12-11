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

    CHECK(C->runtime_data_f32 != NULL, "fp32 output allocated");

    if (C->runtime_data_f32) {
        CHECK(close_f(C->runtime_data_f32[0], 4.0f, 1e-6f), "fp32 matmul [0]");
        CHECK(close_f(C->runtime_data_f32[1], 4.0f, 1e-6f), "fp32 matmul [1]");
        CHECK(close_f(C->runtime_data_f32[2], 5.0f, 1e-6f), "fp32 matmul [2]");
        CHECK(close_f(C->runtime_data_f32[3], 5.0f, 1e-6f), "fp32 matmul [3]");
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
                n->runtime_data_f32 != NULL) {
                Wl = n;
                break;
            }
        }

        CHECK(Wl != NULL, "fp32 weight tensor loaded");

        if (Wl && Wl->runtime_data_f32) {
            CHECK(close_f(Wl->runtime_data_f32[0], 1.5f, 0.0f), "fp32 weight [0]");
            CHECK(close_f(Wl->runtime_data_f32[1], -2.5f, 0.0f), "fp32 weight [1]");
            CHECK(close_f(Wl->runtime_data_f32[2], 3.25f, 0.0f), "fp32 weight [2]");
            CHECK(close_f(Wl->runtime_data_f32[3], 4.75f, 0.0f), "fp32 weight [3]");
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
    A->runtime_data = ad;
    W->runtime_data = wd;
    lancius_quantize_graph(g);
    CHECK(W->dtype == LANCIUS_DTYPE_INT8 && W->runtime_data_int8 != NULL && W->scale > 0.0,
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
        const double* got = C->runtime_data;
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
                if (nn->op != LANCIUS_OP_INPUT && nn->op != LANCIUS_OP_CONST) nn->runtime_data = NULL;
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

int main(void) {
    printf("================================================================\n");
    printf("  LANCIUS v11A2: FP32 PATH AUDIT\n");
    printf("================================================================\n");

    int before;

    before = failures; test_kernel_matmul_f32();    report("FP32 matmul kernel", before);
    before = failures; test_scheduler_fp32_matmul(); report("FP32 scheduler execution", before);
    before = failures; test_serialization_fp32();    report("FP32 serialization roundtrip", before);
    before = failures; test_int8_matmul();           report("INT8 matmul kernel + scheduler", before);

    printf("================================================================\n");
    printf("  FP32 AUDIT COMPLETE: %d checks, %d failures\n", checks, failures);
    printf("================================================================\n");

    return failures ? 1 : 0;
}
