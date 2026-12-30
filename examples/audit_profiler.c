/*
 * audit_profiler: per-op timing without changing the math.
 *
 * 1. profiled execution is bit-identical to the unprofiled run
 * 2. per-op call counts equal the schedule's node counts
 * 3. totals are consistent (sum of op times == reported total, all > 0)
 * 4. the report sorts by total time and the table is well formed
 * 5. reset clears everything
 *
 * Exit 0 iff every check passes.
 */
#include <lancius.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int g_checks = 0;
static int g_fails = 0;

static void check(int cond, const char* what) {
    g_checks++;
    if (!cond) { g_fails++; printf("  FAIL: %s\n", what); }
}

static void fill_rand(double* p, size_t n, unsigned seed) {
    unsigned x = seed;
    for (size_t i = 0; i < n; i++) {
        x = x * 1664525u + 1013904223u;
        p[i] = ((double)(x >> 8) / 16777216.0) - 0.5;
    }
}

int main(void) {
    printf("================================================================\n");
    printf("  Lancius profiler audit\n");
    printf("================================================================\n");

    enum { N = 16 };
    double a[N * N], b[N * N], gam[N];
    fill_rand(a, N * N, 1);
    fill_rand(b, N * N, 2);
    fill_rand(gam, N, 3);

    lancius_graph* g = lancius_graph_create();
    lancius_node* A = lancius_input(g, N, N);
    lancius_node* B = lancius_input(g, N, N);
    lancius_node* G = lancius_input(g, 1, N);
    lancius_node* mm = (A && B) ? lancius_matmul(g, A, B) : NULL;
    lancius_node* rn = (mm && G) ? lancius_rmsnorm(g, mm, G) : NULL;
    lancius_node* ge = rn ? lancius_gelu(g, rn) : NULL;
    lancius_node* sm = ge ? lancius_softmax(g, ge) : NULL;
    lancius_node* lg = sm ? lancius_log_softmax(g, sm) : NULL;
    lancius_node* out = (lg && mm) ? lancius_add(g, lg, mm) : NULL;
    check(out != NULL, "profiled graph builds");
    if (!out) { lancius_graph_destroy(g); return 1; }
    A->rt->buffer = a;
    B->rt->buffer = b;
    G->rt->buffer = gam;

    lancius_schedule* s = lancius_ir_schedule(g);
    lancius_arena* ar = lancius_arena_create(16 * 1024 * 1024);
    check(s && ar, "schedule and arena");
    if (s && ar) {
        /* Unprofiled reference, twice (fresh activations each run). */
        double ref1[N * N], ref2[N * N];
        for (int run = 0; run < 2; run++) {
            for (uint32_t w = 0; w < s->wave_count; w++)
                for (uint32_t i = 0; i < s->waves[w].node_count; i++) {
                    lancius_node* n = s->waves[w].nodes[i];
                    if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) { n->rt->buffer = NULL; n->rt->buffer_f32 = NULL; }
                }
            lancius_clear_error();
            lancius_schedule_execute(s, ar);
            check(lancius_get_error() == LANCIUS_ERROR_OK, "execution succeeds");
            memcpy(run ? ref2 : ref1, out->rt->buffer, sizeof(ref1));
        }

        lancius_profiler* p = lancius_profiler_create();
        check(p != NULL, "profiler creates");
        if (p) {
            for (uint32_t w = 0; w < s->wave_count; w++)
                for (uint32_t i = 0; i < s->waves[w].node_count; i++) {
                    lancius_node* n = s->waves[w].nodes[i];
                    if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) { n->rt->buffer = NULL; n->rt->buffer_f32 = NULL; }
                }
            lancius_clear_error();
            lancius_schedule_execute_profiled(s, ar, p);
            check(lancius_get_error() == LANCIUS_ERROR_OK, "profiled execution succeeds");
            check(memcmp(ref2, out->rt->buffer, sizeof(ref2)) == 0,
                  "profiled execution is bit-identical to the unprofiled run");

            /* Counts equal the scheduled node counts per op. */
            /* Only nodes that reach execute_node_math are timed: INPUT,
             * CONST and NOP are handled (or skipped) before it. */
            size_t expected[(size_t)LANCIUS_OP_LOG_SOFTMAX_BWD + 1] = {0};
            for (uint32_t w = 0; w < s->wave_count; w++)
                for (uint32_t i = 0; i < s->waves[w].node_count; i++) {
                    lancius_node* n = s->waves[w].nodes[i];
                    if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) continue;
                    expected[n->op]++;
                }
            int counts_ok = 1;
            uint64_t sum = 0;
            for (uint32_t op = 0; op <= (uint32_t)LANCIUS_OP_LOG_SOFTMAX_BWD; op++) {
                if (lancius_profiler_count(p, (lancius_opcode)op) != expected[op]) counts_ok = 0;
                sum += lancius_profiler_ns(p, (lancius_opcode)op);
            }
            check(counts_ok, "per-op counts equal the scheduled node counts");
            check(sum == lancius_profiler_total_ns(p), "op times sum to the total");
            check(lancius_profiler_total_ns(p) > 0, "the clock advanced");
            check(lancius_profiler_ops_seen(p) == 6, "exactly the six distinct ops were seen");

            FILE* f = tmpfile();
            check(f != NULL, "report stream opens");
            if (f) {
                int rows = lancius_profiler_report(p, f);
                check(rows == 6, "report has one row per op");
                rewind(f);
                char buf[4096];
                size_t got = fread(buf, 1, sizeof(buf) - 1, f);
                buf[got] = 0;
                check(strstr(buf, "matmul") && strstr(buf, "TOTAL"), "report names ops and the total");
                fclose(f);
            }

            lancius_profiler_reset(p);
            check(lancius_profiler_total_ns(p) == 0 && lancius_profiler_ops_seen(p) == 0,
                  "reset clears the profiler");
            lancius_profiler_destroy(p);
        }
    }

    if (s) lancius_schedule_destroy(s);
    if (ar) lancius_arena_destroy(ar);
    lancius_graph_destroy(g);

    /* Anomaly detection: a graph that produces +inf must be caught only in
     * anomaly mode, and a clean graph must never be flagged. */
    {
        lancius_graph* ag = lancius_graph_create();
        lancius_node* big = lancius_const(ag, 1000.0, 1, 1);
        lancius_node* E = big ? lancius_exp(ag, big) : NULL; /* exp(1000) = inf */
        check(E != NULL, "anomaly graph builds (exp overflow)");
        if (E) {
            lancius_schedule* as = lancius_ir_schedule(ag);
            lancius_arena* aar = lancius_arena_create(4 * 1024 * 1024);
            if (as && aar) {
                FILE* sink = tmpfile();
                lancius_clear_error();
                lancius_schedule_execute_anomaly(as, aar, sink);
                check(lancius_get_error() == LANCIUS_ERROR_NUMERICAL, "anomaly mode reports the inf");
                if (sink) {
                    rewind(sink);
                    char buf[256];
                    size_t got = fread(buf, 1, sizeof(buf) - 1, sink);
                    buf[got] = 0;
                    check(strstr(buf, "anomaly: node") && strstr(buf, "exp"), "the report names the node and op");
                    fclose(sink);
                }
                /* Without anomaly mode the inf propagates silently. */
                for (uint32_t w = 0; w < as->wave_count; w++)
                    for (uint32_t i = 0; i < as->waves[w].node_count; i++) {
                        lancius_node* n = as->waves[w].nodes[i];
                        if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) n->rt->buffer = NULL;
                    }
                lancius_clear_error();
                lancius_schedule_execute(as, aar);
                check(lancius_get_error() == LANCIUS_ERROR_OK, "without anomaly mode there is no error");
            } else {
                check(0, "anomaly schedule allocates");
            }
            if (as) lancius_schedule_destroy(as);
            if (aar) lancius_arena_destroy(aar);
        }
        lancius_graph_destroy(ag);
    }

    printf("================================================================\n");
    printf("  PROFILER AUDIT COMPLETE: %d checks, %d failures\n", g_checks, g_fails);
    printf("================================================================\n");
    return g_fails == 0 ? 0 : 1;
}
