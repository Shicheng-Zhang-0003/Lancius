#define _POSIX_C_SOURCE 200809L

#include "control_unit.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void cu_init(control_unit_t *cu, int use_qwen, const char *qwen_cmd) {
    if (!cu) return;
    cu->use_qwen = use_qwen;
    if (qwen_cmd) {
        strncpy(cu->qwen_cmd, qwen_cmd, sizeof(cu->qwen_cmd) - 1);
        cu->qwen_cmd[sizeof(cu->qwen_cmd) - 1] = '\0';
    } else {
        cu->qwen_cmd[0] = '\0';
    }
    cu->pc = 0;
    cu->flags = 0;
}

void cu_free(control_unit_t *cu) {
    (void)cu;
    /* Nothing to free */
}

static int cu_default_decide(int pc, uint8_t flags,
                             const char *context, cu_decision_t *dec) {
    (void)context;
    /* Simple deterministic policy:
     * If PC == 0: LOAD R0, 0x100
     * If PC == 1: VERIFY R0, algebra
     * If PC == 2: BRANCH N, 0x03 (if invalid, go to halt)
     * If PC == 3: STORE R0, 0x200
     * If PC == 4: HALT
     */
    (void)flags; (void)context;
    switch (pc) {
        case 0:
            dec->opcode = OP_LOAD;
            dec->operand_a = REG_R0;
            dec->operand_b = 0;
            dec->immediate = 0x100;
            snprintf(dec->reasoning, sizeof(dec->reasoning),
                     "Load feature vector from address 0x100 into R0");
            dec->confidence = 1.0;
            break;
        case 1:
            dec->opcode = OP_VERIFY;
            dec->operand_a = REG_R0;
            dec->operand_b = FAM_ALGEBRA;
            dec->immediate = 1;
            snprintf(dec->reasoning, sizeof(dec->reasoning),
                     "Verify R0 with algebra ALU (clone 1)");
            dec->confidence = 1.0;
            break;
        case 2:
            dec->opcode = OP_BRANCH;
            dec->operand_a = FLAG_N; /* branch if N flag set (invalid) */
            dec->operand_b = 0;
            dec->immediate = 4; /* jump to HALT */
            snprintf(dec->reasoning, sizeof(dec->reasoning),
                     "Branch to HALT if verdict invalid (N flag)");
            dec->confidence = 1.0;
            break;
        case 3:
            dec->opcode = OP_STORE;
            dec->operand_a = REG_R0;
            dec->operand_b = 0;
            dec->immediate = 0x200;
            snprintf(dec->reasoning, sizeof(dec->reasoning),
                     "Store verified result to address 0x200");
            dec->confidence = 1.0;
            break;
        case 4:
        default:
            dec->opcode = OP_HALT;
            dec->operand_a = 0;
            dec->operand_b = 0;
            dec->immediate = 0;
            snprintf(dec->reasoning, sizeof(dec->reasoning),
                     "Halt execution");
            dec->confidence = 1.0;
            break;
    }
    return 0;
}

int cu_decide(control_unit_t *cu, int pc, uint8_t flags,
              const char *program_context, cu_decision_t *decision) {
    if (!cu || !decision) return -1;
    cu->pc = pc;
    cu->flags = flags;

    if (cu->use_qwen && cu->qwen_cmd[0] != '\0') {
        /* Call Qwen via system command */
        char cmd[8192];
        snprintf(cmd, sizeof(cmd),
                 "%s --pc %d --flags %u --context \"%s\" 2>&1",
                 cu->qwen_cmd, pc, flags,
                 program_context ? program_context : "");

        FILE *pipe = popen(cmd, "r");
        if (!pipe) {
            fprintf(stderr, "CU: failed to launch Qwen command\n");
            return cu_default_decide(pc, flags, program_context, decision);
        }

        char output[8192];
        output[0] = '\0';
        char line[256];
        while (fgets(line, sizeof(line), pipe)) {
            strncat(output, line, sizeof(output) - strlen(output) - 1);
        }
        pclose(pipe);

        /* Parse Qwen's response */
        /* Expected format:
           OPCODE: VERIFY
           OPERAND_A: 0
           OPERAND_B: algebra
           IMMEDIATE: 1
           REASONING: ...
           CONFIDENCE: 0.9
        */
        char *op = strstr(output, "OPCODE:");
        char *oa = strstr(output, "OPERAND_A:");
        char *ob = strstr(output, "OPERAND_B:");
        char *im = strstr(output, "IMMEDIATE:");
        char *rs = strstr(output, "REASONING:");
        char *cf = strstr(output, "CONFIDENCE:");

        decision->opcode = OP_HALT;
        decision->operand_a = 0;
        decision->operand_b = 0;
        decision->immediate = 0;
        decision->confidence = 0.5;
        decision->reasoning[0] = '\0';

        if (op) {
            op += 7;
            while (*op == ' ') op++;
            char mnemonic[32] = {0};
            sscanf(op, "%31s", mnemonic);
            if (strcmp(mnemonic, "LOAD") == 0) decision->opcode = OP_LOAD;
            else if (strcmp(mnemonic, "STORE") == 0) decision->opcode = OP_STORE;
            else if (strcmp(mnemonic, "VERIFY") == 0) decision->opcode = OP_VERIFY;
            else if (strcmp(mnemonic, "VERIFY8") == 0) decision->opcode = OP_VERIFY8;
            else if (strcmp(mnemonic, "BRANCH") == 0) decision->opcode = OP_BRANCH;
            else if (strcmp(mnemonic, "JMP") == 0) decision->opcode = OP_JMP;
            else if (strcmp(mnemonic, "HALT") == 0) decision->opcode = OP_HALT;
            else if (strcmp(mnemonic, "NOP") == 0) decision->opcode = OP_NOP;
        }
        if (oa) { oa += 10; while (*oa == ' ') oa++; decision->operand_a = atoi(oa); }
        if (ob) {
            ob += 10; while (*ob == ' ') ob++;
            int fam = isa_family_id(ob); /* from isa.h */
            if (fam >= 0) decision->operand_b = fam;
            else decision->operand_b = atoi(ob);
        }
        if (im) { im += 10; while (*im == ' ') im++; decision->immediate = atoi(im); }
        if (rs) { rs += 10; while (*rs == ' ') rs++; strncpy(decision->reasoning, rs, sizeof(decision->reasoning) - 1); }
        if (cf) { cf += 11; while (*cf == ' ') cf++; decision->confidence = atof(cf); }

        return 0;
    } else {
        return cu_default_decide(pc, flags, program_context, decision);
    }
}

void cu_interpret_verdict(control_unit_t *cu, double verdict, uint8_t *flags_out,
                          char *reasoning, size_t reasoning_size) {
    if (!cu || !flags_out) return;

    uint8_t new_flags = *flags_out;
    new_flags &= (uint8_t)~(FLAG_Z | FLAG_N | FLAG_P | FLAG_V);
    new_flags |= FLAG_V; /* verdict valid */

    if (reasoning) reasoning[0] = '\0';

    if (verdict < VERDICT_NEUTRAL && verdict > -VERDICT_NEUTRAL) {
        new_flags |= FLAG_Z;
        if (reasoning)
            snprintf(reasoning, reasoning_size,
                     "Verdict %+.3f is undecidable (|v| < %.2f). Z flag set.",
                     verdict, VERDICT_NEUTRAL);
    } else if (verdict >= VERDICT_SOUND) {
        new_flags |= FLAG_P;
        new_flags &= (uint8_t)~FLAG_N;
        if (reasoning)
            snprintf(reasoning, reasoning_size,
                     "Verdict %+.3f is fully valid. P flag set.", verdict);
    } else if (verdict <= VERDICT_UNSOUND) {
        new_flags |= FLAG_N;
        new_flags &= (uint8_t)~FLAG_P;
        if (reasoning)
            snprintf(reasoning, reasoning_size,
                     "Verdict %+.3f is fully invalid. N flag set.", verdict);
    } else {
        new_flags |= FLAG_P; /* weakly positive */
        if (reasoning)
            snprintf(reasoning, reasoning_size,
                     "Verdict %+.3f is weakly valid.", verdict);
    }

    *flags_out = new_flags;
    cu->flags = new_flags;
}
