#include "registers.h"

#include <stdio.h>
#include <string.h>

void rf_init(register_file_t *rf) {
    memset(rf, 0, sizeof(*rf));
    rf->pc = 0;
    rf->ir_len = 0;
    rf->flags = 0;
}

const double *rf_read_feature(const register_file_t *rf, uint8_t reg_idx) {
    if (reg_idx > REG_R7) return NULL;
    return rf->data[reg_idx][0]; /* return first row (feature vector) */
}

void rf_write_feature(register_file_t *rf, uint8_t reg_idx, const double *vec) {
    if (reg_idx > REG_R7 || !vec) return;
    /* Zero the batch, then copy feature vector to row 0 */
    memset(rf->data[reg_idx], 0, sizeof(rf->data[reg_idx]));
    memcpy(rf->data[reg_idx][0], vec, FEAT_DIM * sizeof(double));
}

const double *rf_read_batch(const register_file_t *rf, uint8_t reg_idx) {
    if (reg_idx > REG_R7) return NULL;
    return rf->data[reg_idx][0];
}

void rf_write_batch(register_file_t *rf, uint8_t reg_idx, const double *batch) {
    if (reg_idx > REG_R7 || !batch) return;
    memcpy(rf->data[reg_idx], batch, BATCH_SIZE * FEAT_DIM * sizeof(double));
}

void rf_set_flag(register_file_t *rf, uint8_t flag) {
    rf->flags |= flag;
}

void rf_clear_flag(register_file_t *rf, uint8_t flag) {
    rf->flags &= (uint8_t)~flag;
}

int rf_test_flag(const register_file_t *rf, uint8_t flag) {
    return (rf->flags & flag) != 0;
}

void rf_set_verdict_flags(register_file_t *rf, double verdict) {
    rf->flags &= (uint8_t)~(FLAG_Z | FLAG_N | FLAG_P | FLAG_V);
    rf->flags |= FLAG_V; /* verdict is valid */

    if (verdict < VERDICT_NEUTRAL && verdict > -VERDICT_NEUTRAL) {
        rf->flags |= FLAG_Z;
    } else if (verdict < 0.0) {
        rf->flags |= FLAG_N;
    } else {
        rf->flags |= FLAG_P;
    }
}

void rf_dump(const register_file_t *rf) {
    printf("Register File:\n");
    for (int i = 0; i <= REG_R7; i++) {
        const double *v = rf->data[i][0];
        int nonzero = 0;
        for (int j = 0; j < FEAT_DIM; j++) if (v[j] != 0.0) nonzero++;
        printf("  R%d: [%+.4f ... %+.4f] nonzero=%d\n",
               i, v[0], v[FEAT_DIM-1], nonzero);
    }
    printf("  PC=%u  IR_LEN=%zu  FLAGS=0x%02x (Z=%d N=%d P=%d V=%d C=%d)\n",
           rf->pc, rf->ir_len, rf->flags,
           rf_test_flag(rf, FLAG_Z), rf_test_flag(rf, FLAG_N),
           rf_test_flag(rf, FLAG_P), rf_test_flag(rf, FLAG_V),
           rf_test_flag(rf, FLAG_C));
}