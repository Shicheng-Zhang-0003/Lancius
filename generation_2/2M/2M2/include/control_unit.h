#ifndef LANCIUS_2M2_CONTROL_UNIT_H
#define LANCIUS_2M2_CONTROL_UNIT_H

#include "isa.h"

typedef struct {
    int     opcode;
    int     operand_a;
    int     operand_b;
    int     immediate;
    char    reasoning[256];
    double  confidence;
} cu_decision_t;

typedef struct {
    int     use_qwen;       /* 1 = call Qwen, 0 = deterministic */
    char    qwen_cmd[4096]; /* Command to call Qwen (python script) */
    int     pc;
    uint8_t flags;
} control_unit_t;

/* Initialize control unit */
void cu_init(control_unit_t *cu, int use_qwen, const char *qwen_cmd);

/* CU decides next instruction based on CPU state */
int cu_decide(control_unit_t *cu, int pc, uint8_t flags,
              const char *program_context, cu_decision_t *decision);

/* Interpret ALU verdict and update flags */
void cu_interpret_verdict(control_unit_t *cu, double verdict, uint8_t *flags_out, char *reasoning, size_t reasoning_size);

/* Cleanup */
void cu_free(control_unit_t *cu);

#endif /* LANCIUS_2M2_CONTROL_UNIT_H */