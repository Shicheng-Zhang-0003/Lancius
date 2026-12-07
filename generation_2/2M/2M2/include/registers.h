#ifndef LANCIUS_2M2_REGISTERS_H
#define LANCIUS_2M2_REGISTERS_H

#include "isa.h"

/* --- Register File --- */

typedef struct {
    double data[NUM_REGISTERS][BATCH_SIZE][FEAT_DIM]; /* R0-R7: feature vectors */
    uint16_t pc;                                      /* Program Counter */
    uint8_t  ir_raw[8];                               /* Instruction Register (raw bytes) */
    size_t   ir_len;
    uint8_t  flags;                                   /* Status flags */
} register_file_t;

/* Initialize register file to zero */
void rf_init(register_file_t *rf);

/* Read a data register (R0-R7) - returns pointer to first feature vector */
const double *rf_read_feature(const register_file_t *rf, uint8_t reg_idx);

/* Write a single 65-dim feature vector into row 0 of a register */
void rf_write_feature(register_file_t *rf, uint8_t reg_idx, const double *vec);

/* Read full batch from a register */
const double *rf_read_batch(const register_file_t *rf, uint8_t reg_idx);

/* Write full batch to a register */
void rf_write_batch(register_file_t *rf, uint8_t reg_idx, const double *batch);

/* Flag operations */
void rf_set_flag(register_file_t *rf, uint8_t flag);
void rf_clear_flag(register_file_t *rf, uint8_t flag);
int  rf_test_flag(const register_file_t *rf, uint8_t flag);

/* Set flags from a Lancius verdict (-1 to 1) */
void rf_set_verdict_flags(register_file_t *rf, double verdict);

/* Print register file state */
void rf_dump(const register_file_t *rf);

#endif /* LANCIUS_2M2_REGISTERS_H */