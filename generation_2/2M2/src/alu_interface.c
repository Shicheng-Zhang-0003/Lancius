#define _POSIX_C_SOURCE 200809L

#include "alu_interface.h"

#include "lancius/lancius_ir.h"
#include "lancius/lancius_scheduler.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/time.h>
#include <unistd.h>
#include <math.h>

/* Canonical I7 corpus order: index == feature coord-58 family id ==
 * isa.c family id == 2M4 bridge routing index.  (Previously alphabetical,
 * which disagreed with the I7 corpus coord-58 ids for 6 of 8 families.) */
static const char *family_names[] = {
    "algebra", "calculus", "linear_algebra", "number_theory",
    "probability", "combinatorics", "geometry", "logic",
};

static const double levels[5] = {-1.0, -0.5, 0.0, 0.5, 1.0};

/* Softmax over the 5 level logits, dot with the level values. */
static double verdict_from_logits(const double logits[5]) {
    double max_logit = logits[0];
    for (int i = 1; i < 5; i++) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }

    double exp_sum = 0.0;
    double probs[5];
    for (int i = 0; i < 5; i++) {
        probs[i] = exp(logits[i] - max_logit);
        exp_sum += probs[i];
    }

    double verdict = 0.0;
    for (int i = 0; i < 5; i++) {
        verdict += (probs[i] / exp_sum) * levels[i];
    }
    if (verdict > 1.0 - 1e-6) verdict = 1.0 - 1e-6;
    if (verdict < -1.0 + 1e-6) verdict = -1.0 + 1e-6;
    return verdict;
}

static double parse_verdict_from_output(const char *output) {
    /* Parse "top5: 3:64.679 4:10.717 1:7.301 0:-18.916 2:-61.191" */
    double logits[5];
    for (int i = 0; i < 5; i++) logits[i] = -1e9;

    const char *p = output;
    while (*p) {
        if (strncmp(p, "top5:", 5) == 0) {
            p += 5;
            while (*p && (*p == ' ' || *p == '\t')) p++;
            int cls;
            double val;
            int n = 0;
            while (n < 5 && sscanf(p, "%d:%lf", &cls, &val) == 2) {
                if (cls >= 0 && cls < 5) logits[cls] = val;
                while (*p && *p != ' ') p++;
                while (*p == ' ') p++;
                n++;
            }
            break;
        }
        p++;
    }

    return verdict_from_logits(logits);
}

static void update_stats(alu_array_t *alu, int family, double verdict, long cycles_us) {
    alu->total_executions++;
    alu->total_cycles_us += cycles_us;
    alu->family_calls[family]++;
    alu->family_avg_verdict[family] =
        (alu->family_avg_verdict[family] * (alu->family_calls[family] - 1) + verdict)
        / alu->family_calls[family];
}

static void fill_result(alu_result_t *result, int family, int clone,
                        double verdict, long cycles_us) {
    uint8_t flags = 0;
    if (verdict < VERDICT_NEUTRAL && verdict > -VERDICT_NEUTRAL) flags |= FLAG_Z;
    else if (verdict < 0.0) flags |= FLAG_N;
    else flags |= FLAG_P;
    flags |= FLAG_V;

    result->verdict = verdict;
    result->family = family;
    result->clone = clone;
    result->flags = flags;
    result->cycles_us = cycles_us;
}

const char *alu_model_path(alu_array_t *alu, int family, int clone) {
    static char path[4096];
    snprintf(path, sizeof(path), "%s/alu_%s_clone%d.lancius",
             alu->models_dir, family_names[family], clone);
    return path;
}

/* Same output selection rule as `lancius run`: CE logits if present,
 * otherwise the last computed non-input node. */
static lancius_node *find_output_node(lancius_graph *g) {
    for (uint32_t k = 0; k < g->node_count; k++) {
        if (g->nodes[k]->op == LANCIUS_OP_CROSS_ENTROPY && g->nodes[k]->input_count > 0) {
            return (lancius_node *)g->nodes[k]->inputs[0];
        }
    }
    for (uint32_t k = g->node_count; k > 0; k--) {
        lancius_node *n = g->nodes[k - 1];
        if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST &&
            n->op != LANCIUS_OP_NOP && n->runtime_data) {
            return n;
        }
    }
    return NULL;
}

/* The verifier is an MLP whose 128 batch rows are identical copies of the
 * same feature vector; only row 0's logits are read. Shrinking the batch
 * dimension to 1 before scheduling cuts inference work ~128x. Weights are
 * untouched: only the feed (INPUT without data) and intermediate activation
 * shapes carry the batch dimension. */
static void shrink_batch_to_single_row(lancius_graph *g, lancius_node *feed) {
    for (uint32_t k = 0; k < g->node_count; k++) {
        lancius_node *n = g->nodes[k];
        if (n == feed) {
            if (n->ndim == 2 && n->shape[0] == BATCH_SIZE && n->shape[1] == FEAT_DIM) {
                n->shape[0] = 1;
            }
            continue;
        }
        if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST ||
            n->op == LANCIUS_OP_NOP) {
            continue;
        }
        if (n->ndim >= 2 && n->shape[0] == BATCH_SIZE) {
            n->shape[0] = 1;
        }
    }
}

static int model_load(alu_array_t *alu, alu_model_t *m, int family, int clone) {
    const char *path = alu_model_path(alu, family, clone);

    lancius_graph *g = lancius_graph_load(path);
    if (!g) {
        fprintf(stderr, "ALU: failed to load %s\n", path);
        return -1;
    }

    lancius_node *feed = NULL;
    for (uint32_t k = 0; k < g->node_count; k++) {
        lancius_node *n = g->nodes[k];
        if (n->op == LANCIUS_OP_INPUT && n->runtime_data == NULL) {
            feed = n;
            break;
        }
    }
    if (!feed) {
        fprintf(stderr, "ALU: no feed input in %s\n", path);
        lancius_graph_destroy(g);
        return -1;
    }

    size_t feed_elems = 0;
    if (!lancius_node_elements_checked(feed, &feed_elems) || feed_elems != BATCH_ELEMS) {
        fprintf(stderr, "ALU: unexpected feed shape in %s (%zu elems)\n",
                path, feed_elems);
        lancius_graph_destroy(g);
        return -1;
    }

    if (alu->single_row && feed->ndim == 2 &&
        feed->shape[0] == BATCH_SIZE && feed->shape[1] == FEAT_DIM) {
        shrink_batch_to_single_row(g, feed);
        feed_elems = FEAT_DIM;
    }

    lancius_schedule *sched = lancius_ir_schedule(g);
    if (!sched) {
        fprintf(stderr, "ALU: failed to schedule %s\n", path);
        lancius_graph_destroy(g);
        return -1;
    }

    double *feed_data = calloc(feed_elems, sizeof(double));
    if (!feed_data) {
        fprintf(stderr, "ALU: out of memory for %s\n", path);
        lancius_schedule_destroy(sched);
        lancius_graph_destroy(g);
        return -1;
    }
    lancius_node_bind_external(feed, feed_data);

    size_t need = lancius_schedule_static_memory_required(sched);
    if (need == 0) need = 1024 * 1024;
    need = (need + 31) & ~(size_t)31;

    void *static_buf = NULL;
    if (posix_memalign(&static_buf, 32, need + 32) != 0) static_buf = NULL;
    if (!static_buf) {
        fprintf(stderr, "ALU: out of memory for %s scratch (%zu bytes)\n", path, need);
        free(feed_data);
        lancius_schedule_destroy(sched);
        lancius_graph_destroy(g);
        return -1;
    }

    m->graph = g;
    m->sched = sched;
    m->static_buf = static_buf;
    m->static_size = need;
    m->feed = feed;
    m->feed_elems = feed_elems;
    m->out = find_output_node(g);
    m->feed_data = feed_data;
    m->loaded = 1;

    return 0;
}

static int execute_inprocess(alu_array_t *alu, alu_model_t *m,
                             const double *feature_vec, alu_result_t *result,
                             int family, int clone) {
    struct timeval t0, t1;
    gettimeofday(&t0, NULL);

    /* Single-row models take the vector once; full-batch models expect the
     * 65-dim vector tiled across all 128 identical rows. */
    if (m->feed_elems == BATCH_ELEMS) {
        for (int row = 0; row < BATCH_SIZE; row++) {
            memcpy(m->feed_data + (size_t)row * FEAT_DIM, feature_vec,
                   FEAT_DIM * sizeof(double));
        }
    } else {
        memcpy(m->feed_data, feature_vec, FEAT_DIM * sizeof(double));
    }
    lancius_node_bind_external((lancius_node *)m->feed, m->feed_data);

    lancius_schedule_execute_static((lancius_schedule *)m->sched, m->static_buf);

    lancius_node *out = (lancius_node *)m->out;
    if (!out || !out->runtime_data) {
        out = find_output_node((lancius_graph *)m->graph);
        m->out = out;
    }

    double logits[5];
    int have_logits = 0;
    if (out) {
        if (out->runtime_data) {
            for (int i = 0; i < 5; i++) logits[i] = out->runtime_data[i];
            have_logits = 1;
        } else if (out->runtime_data_f32) {
            for (int i = 0; i < 5; i++) logits[i] = (double)out->runtime_data_f32[i];
            have_logits = 1;
        }
    }

    gettimeofday(&t1, NULL);
    long cycles_us = (t1.tv_sec - t0.tv_sec) * 1000000L + (t1.tv_usec - t0.tv_usec);

    if (!have_logits) {
        fprintf(stderr, "ALU: no output logits for family %d clone %d\n", family, clone);
        return -1;
    }

    double verdict = verdict_from_logits(logits);
    fill_result(result, family, clone, verdict, cycles_us);
    update_stats(alu, family, verdict, cycles_us);
    return 0;
}

static int execute_cli(alu_array_t *alu, const double *feature_vec,
                       alu_result_t *result, int family, int clone) {
    struct timeval t0, t1;
    gettimeofday(&t0, NULL);

    /* Write feature vector as 128x65 static batch to temp file */
    FILE *fp = fopen(ALU_TEMP_BATCH, "wb");
    if (!fp) {
        fprintf(stderr, "ALU: cannot open temp batch file %s\n", ALU_TEMP_BATCH);
        return -1;
    }
    for (int row = 0; row < BATCH_SIZE; row++) {
        fwrite(feature_vec, sizeof(double), FEAT_DIM, fp);
    }
    fclose(fp);

    const char *model_path = alu_model_path(alu, family, clone);

    char cmd[8192];
    snprintf(cmd, sizeof(cmd),
             "%s run %s --input %s --mode static --show 5 2>&1",
             alu->lancius_cli, model_path, ALU_TEMP_BATCH);

    FILE *pipe = popen(cmd, "r");
    if (!pipe) {
        fprintf(stderr, "ALU: failed to launch lancius\n");
        return -1;
    }

    char output[16384];
    output[0] = '\0';
    char line[256];
    while (fgets(line, sizeof(line), pipe)) {
        strncat(output, line, sizeof(output) - strlen(output) - 1);
    }
    int rc = pclose(pipe);

    gettimeofday(&t1, NULL);
    long cycles_us = (t1.tv_sec - t0.tv_sec) * 1000000L + (t1.tv_usec - t0.tv_usec);

    if (rc != 0) {
        fprintf(stderr, "ALU: lancius returned %d for %s\n", rc, model_path);
        return -1;
    }

    double verdict = parse_verdict_from_output(output);
    fill_result(result, family, clone, verdict, cycles_us);
    update_stats(alu, family, verdict, cycles_us);
    return 0;
}

int alu_init(alu_array_t *alu, const char *models_dir, const char *lancius_cli) {
    if (!alu || !models_dir || !lancius_cli) return -1;

    strncpy(alu->models_dir, models_dir, sizeof(alu->models_dir) - 1);
    alu->models_dir[sizeof(alu->models_dir) - 1] = '\0';
    strncpy(alu->lancius_cli, lancius_cli, sizeof(alu->lancius_cli) - 1);
    alu->lancius_cli[sizeof(alu->lancius_cli) - 1] = '\0';

    alu->selected_family = 0;
    alu->selected_clone = 1;
    alu->force_cli = 0;
    alu->single_row = 1;
    alu->total_executions = 0;
    alu->total_cycles_us = 0;
    for (int i = 0; i < NUM_ALU_FAMILIES; i++) {
        alu->family_calls[i] = 0;
        alu->family_avg_verdict[i] = 0.0;
    }
    memset(alu->models, 0, sizeof(alu->models));

    /* Verify all 64 model files exist */
    int missing = 0;
    for (int f = 0; f < NUM_ALU_FAMILIES; f++) {
        for (int c = 1; c <= NUM_ALU_CLONES; c++) {
            char path[4096];
            snprintf(path, sizeof(path), "%s/alu_%s_clone%d.lancius",
                     alu->models_dir, family_names[f], c);
            if (access(path, F_OK) != 0) {
                missing++;
                if (missing <= 3) fprintf(stderr, "ALU: missing %s\n", path);
            }
        }
    }
    if (missing > 0) {
        fprintf(stderr, "ALU: %d model files missing out of %d\n", missing, TOTAL_ALUS);
        return -1;
    }

    printf("ALU Array: %d Lancius verifiers ready (%d families x %d clones)\n",
           TOTAL_ALUS, NUM_ALU_FAMILIES, NUM_ALU_CLONES);
    return 0;
}

void alu_free(alu_array_t *alu) {
    if (!alu) return;
    for (int f = 0; f < NUM_ALU_FAMILIES; f++) {
        for (int c = 0; c < NUM_ALU_CLONES; c++) {
            alu_model_t *m = &alu->models[f][c];
            if (m->sched) lancius_schedule_destroy((lancius_schedule *)m->sched);
            if (m->graph) lancius_graph_destroy((lancius_graph *)m->graph);
            free(m->static_buf);
            free(m->feed_data);
            memset(m, 0, sizeof(*m));
        }
    }
}

void alu_select(alu_array_t *alu, int family, int clone) {
    if (family >= 0 && family < NUM_ALU_FAMILIES) alu->selected_family = family;
    if (clone >= 1 && clone <= NUM_ALU_CLONES) alu->selected_clone = clone;
}

int alu_execute(alu_array_t *alu, const double *feature_vec, alu_result_t *result,
                int family, int clone) {
    if (!alu || !feature_vec || !result) return -1;
    if (family < 0 || family >= NUM_ALU_FAMILIES) return -1;
    if (clone < 1 || clone > NUM_ALU_CLONES) return -1;

    if (!alu->force_cli) {
        alu_model_t *m = &alu->models[family][clone - 1];
        if (!m->loaded) {
            if (model_load(alu, m, family, clone) != 0) {
                fprintf(stderr, "ALU: in-process load failed; falling back to CLI\n");
            }
        }
        if (m->loaded) {
            return execute_inprocess(alu, m, feature_vec, result, family, clone);
        }
    }

    return execute_cli(alu, feature_vec, result, family, clone);
}

int alu_execute_all(alu_array_t *alu, const double *feature_vec, alu_result_t *results) {
    if (!alu || !feature_vec || !results) return -1;
    for (int f = 0; f < NUM_ALU_FAMILIES; f++) {
        if (alu_execute(alu, feature_vec, &results[f], f, 1) != 0) {
            results[f].verdict = 0.0;
            results[f].family = f;
            results[f].clone = 1;
            results[f].flags = 0;
            results[f].cycles_us = 0;
        }
    }
    return 0;
}

int alu_execute_ensemble(alu_array_t *alu, const double *feature_vec, int family, alu_result_t *result) {
    if (!alu || !feature_vec || !result) return -1;
    if (family < 0 || family >= NUM_ALU_FAMILIES) return -1;

    double verdicts[NUM_ALU_CLONES];
    long total_us = 0;
    int best_clone = 1;

    for (int c = 1; c <= NUM_ALU_CLONES; c++) {
        alu_result_t r;
        if (alu_execute(alu, feature_vec, &r, family, c) != 0) {
            verdicts[c-1] = 0.0;
        } else {
            verdicts[c-1] = r.verdict;
            total_us += r.cycles_us;
        }
    }

    /* Median verdict */
    double sorted[NUM_ALU_CLONES];
    memcpy(sorted, verdicts, sizeof(sorted));
    for (int i = 0; i < NUM_ALU_CLONES - 1; i++) {
        for (int j = i + 1; j < NUM_ALU_CLONES; j++) {
            if (sorted[i] > sorted[j]) {
                double tmp = sorted[i]; sorted[i] = sorted[j]; sorted[j] = tmp;
            }
        }
    }
    /* True median of 8: average of the two middle values (was the upper-
     * middle element).  best_clone is then the clone closest to it, since
     * the averaged median need not equal any single clone verdict. */
    double median = 0.5 * (sorted[NUM_ALU_CLONES / 2 - 1] +
                           sorted[NUM_ALU_CLONES / 2]);

    double best_dist = fabs(verdicts[0] - median);
    for (int c = 1; c <= NUM_ALU_CLONES; c++) {
        double d = fabs(verdicts[c-1] - median);
        if (d < best_dist) { best_dist = d; best_clone = c; }
    }

    fill_result(result, family, best_clone, median, total_us);
    return 0;
}

void alu_stats(const alu_array_t *alu) {
    if (!alu) return;
    printf("ALU Stats:\n");
    printf("  Total executions: %ld\n", alu->total_executions);
    printf("  Total cycles (us): %ld\n", alu->total_cycles_us);
    printf("  Avg cycles/exec: %.1f us\n",
           alu->total_executions > 0 ? (double)alu->total_cycles_us / alu->total_executions : 0.0);
    for (int i = 0; i < NUM_ALU_FAMILIES; i++) {
        printf("  %s: calls=%ld avg_verdict=%.4f\n",
               family_names[i], alu->family_calls[i], alu->family_avg_verdict[i]);
    }
}
