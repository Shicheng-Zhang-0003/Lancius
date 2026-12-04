#ifndef LANCIUS_2M2_ALU_INTERFACE_H
#define LANCIUS_2M2_ALU_INTERFACE_H

#include "isa.h"

#define ALU_MAX_MODELS 64
#define ALU_TEMP_BATCH "/tmp/2m2_alu_batch.bin"

typedef struct {
    double verdict;       /* Continuous verdict in [-1, 1] */
    int    family;        /* ALU family index */
    int    clone;         /* Clone number (1-8) */
    uint8_t flags;        /* Status flags */
    long   cycles_us;     /* Execution time in microseconds */
} alu_result_t;

typedef struct {
    char    models_dir[4096];
    char    lancius_cli[4096];

    int     selected_family;
    int     selected_clone;

    long    total_executions;
    long    total_cycles_us;
    long    family_calls[NUM_ALU_FAMILIES];
    double  family_avg_verdict[NUM_ALU_FAMILIES];
} alu_array_t;

/* Initialize ALU array - verifies all 64 model files exist */
int  alu_init(alu_array_t *alu, const char *models_dir, const char *lancius_cli);
void alu_free(alu_array_t *alu);

/* Select active ALU */
void alu_select(alu_array_t *alu, int family, int clone);

/* Get model file path */
const char *alu_model_path(alu_array_t *alu, int family, int clone);

/* Execute verification on ALU */
int  alu_execute(alu_array_t *alu, const double *feature_vec, alu_result_t *result,
                 int family, int clone);

/* Execute on all 8 families (first clone each) - for grey-zone detection */
int  alu_execute_all(alu_array_t *alu, const double *feature_vec, alu_result_t *results);

/* Execute ensemble on all 8 clones of a family - return median verdict */
int  alu_execute_ensemble(alu_array_t *alu, const double *feature_vec, int family, alu_result_t *result);

/* Statistics */
void alu_stats(const alu_array_t *alu);

#endif /* LANCIUS_2M2_ALU_INTERFACE_H */