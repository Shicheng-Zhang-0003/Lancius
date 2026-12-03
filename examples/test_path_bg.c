#include <lancius.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    printf("================================================================\n");
    printf("  Lancius: Path B (Serialization) & Path G (Permute) Test   \n");
    printf("================================================================\n\n");

    lancius_arena* scratch = lancius_arena_create(16 * 1024 * 1024);
    if (!scratch) { fprintf(stderr, "FATAL: OOM scratch arena\n"); return 1; }

    // --- PATH G: Permute Test ---
    printf("[PATH G] Testing N-Dimensional Permute...\n");
    lancius_graph* g_perm = lancius_graph_create();
    if (!g_perm) { fprintf(stderr, "FATAL: graph create failed\n"); lancius_arena_destroy(scratch); return 1; }
    lancius_node* in4d = lancius_input_4d(g_perm, 2, 3, 4, 5); // N=2, C=3, H=4, W=5
    if (!in4d) { fprintf(stderr, "FATAL: input_4d failed\n"); lancius_graph_destroy(g_perm); lancius_arena_destroy(scratch); return 1; }

    // Permute to N, H, W, C (axes: 0, 2, 3, 1)
    lancius_node* perm = lancius_permute(g_perm, in4d, 0, 2, 3, 1);
    if (!perm) { fprintf(stderr, "FATAL: permute failed\n"); lancius_graph_destroy(g_perm); lancius_arena_destroy(scratch); return 1; }

    lancius_schedule* sched_perm = lancius_ir_schedule(g_perm);
    if (!sched_perm) { fprintf(stderr, "FATAL: schedule failed\n"); lancius_graph_destroy(g_perm); lancius_arena_destroy(scratch); return 1; }

    double* dummy_in = (double*)calloc(2*3*4*5, sizeof(double));
    if (!dummy_in) { fprintf(stderr, "FATAL: OOM dummy_in\n"); lancius_schedule_destroy(sched_perm); lancius_graph_destroy(g_perm); lancius_arena_destroy(scratch); return 1; }

    for (size_t pn = 0; pn < 2; pn++) {
        for (size_t pc = 0; pc < 3; pc++) {
            for (size_t ph = 0; ph < 4; ph++) {
                for (size_t pw = 0; pw < 5; pw++) {
                    dummy_in[((pn * 3 + pc) * 4 + ph) * 5 + pw] =
                        (double)(pn * 1000 + pc * 100 + ph * 10 + pw);
                }
            }
        }
    }

    in4d->runtime_data = dummy_in;

    lancius_schedule_execute(sched_perm, scratch);

    /* v11A1 Task 5: verify permute values, not just allocation */
    int perm_pass = 0;
    if (perm->runtime_data != NULL) {
        perm_pass = 1;

        for (size_t pn = 0; pn < 2 && perm_pass; pn++) {
            for (size_t ph = 0; ph < 4 && perm_pass; ph++) {
                for (size_t pw = 0; pw < 5 && perm_pass; pw++) {
                    for (size_t pc = 0; pc < 3 && perm_pass; pc++) {
                        size_t out_idx = ((pn * 4 + ph) * 5 + pw) * 3 + pc;
                        size_t in_idx = ((pn * 3 + pc) * 4 + ph) * 5 + pw;

                        if (perm->runtime_data[out_idx] != dummy_in[in_idx]) {
                            perm_pass = 0;
                        }
                    }
                }
            }
        }

        if (perm_pass) {
            printf("  ✅ Permute values verified.\n");
        } else {
            printf("  ❌ Permute values corrupted.\n");
        }
    } else {
        printf("  ❌ Permute Failed (NULL output)!\n");
    }

    if (perm->runtime_data != NULL) {
        printf("  ✅ Permute Executed! Output shape: [%zu, %zu, %zu, %zu]\n",
               perm->shape[0], perm->shape[1], perm->shape[2], perm->shape[3]);
        if (perm->shape[0] == 2 && perm->shape[1] == 4 && perm->shape[2] == 5 && perm->shape[3] == 3) {
            printf("  ✅ Shape correctly transposed from [2,3,4,5] to [2,4,5,3]!\n");
        }
    } else {
        printf("  ❌ Permute Failed!\n");
    }
    lancius_schedule_destroy(sched_perm);
    lancius_graph_destroy(g_perm);
    lancius_arena_reset(scratch);

    // --- PATH B: Serialization Test ---
    printf("\n[PATH B] Testing Graph Save & Load...\n");
    lancius_graph* g_save = lancius_graph_create();
    lancius_node* X = lancius_input(g_save, 10, 20);
    lancius_node* W = lancius_input(g_save, 20, 5);
    lancius_node* Z = lancius_matmul(g_save, X, W);
    lancius_node* Y = lancius_relu(g_save, Z);
    (void)Y;

    // Assign dummy weights to W
    W->runtime_data = (double*)calloc(20*5, sizeof(double));
    if (!W->runtime_data) { fprintf(stderr, "FATAL: OOM W weights\n"); lancius_graph_destroy(g_save); free(dummy_in); lancius_schedule_destroy(sched_perm); lancius_graph_destroy(g_perm); lancius_arena_destroy(scratch); return 1; }
    for(int i=0; i<100; i++) W->runtime_data[i] = 0.42;

    printf("  Saving graph to 'test_model.lancius'...\n");
    if (lancius_graph_save(g_save, "test_model.lancius") != 0) {
        fprintf(stderr, "FATAL: graph save failed\n");
        free(W->runtime_data);
        lancius_graph_destroy(g_save);
        free(dummy_in);
        lancius_schedule_destroy(sched_perm);
        lancius_graph_destroy(g_perm);
        lancius_arena_destroy(scratch);
        return 1;
    }

    printf("  Destroying original graph from RAM...\n");
    free(W->runtime_data); // Free the heap memory before destroying the graph
    lancius_graph_destroy(g_save);

    printf("  Loading graph from 'test_model.lancius'...\n");
    lancius_graph* g_load = lancius_graph_load("test_model.lancius");

    int serial_pass = 0;
    if (g_load && g_load->node_count == 4) {
        printf("  ✅ Serialization Success! Loaded %u nodes.\n", g_load->node_count);

        // Verify weights survived
        lancius_node* loaded_W = g_load->nodes[1]; // Should be W
        if (loaded_W && loaded_W->runtime_data && loaded_W->runtime_data[0] == 0.42) {
            printf("  ✅ Weights perfectly preserved! (W[0] = %f)\n", loaded_W->runtime_data[0]);
            serial_pass = 1;
        } else {
            printf("  ❌ Weights corrupted or missing!\n");
        }

        // Clean up loaded graph
        lancius_graph_destroy(g_load);
    } else {
        printf("  ❌ Serialization Failed!\n");
        if (g_load) lancius_graph_destroy(g_load);
    }

    /* Despot V7 truth: dummy_in is attached by bare assignment, so the graph
     * does not own it and lancius_graph_destroy(g_perm) will not free it.
     * LeakSanitizer reported 960 bytes leaked on every run of this gate member
     * until the success path released it too. */
    free(dummy_in);

    lancius_arena_destroy(scratch);
    printf("\n================================================================\n");
    printf("  PATH B & G VERIFICATION COMPLETE.\n");
    printf("================================================================\n");
    return (perm_pass && serial_pass) ? 0 : 1;
}
