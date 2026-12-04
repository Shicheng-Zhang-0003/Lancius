#define _POSIX_C_SOURCE 200809L

#include "cpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/time.h>
#include <math.h>

static const char *opcode_names[] = {
    [OP_LOAD]   = "LOAD",
    [OP_STORE]  = "STORE",
    [OP_VERIFY] = "VERIFY",
    [OP_VERIFY8]= "VERIFY8",
    [OP_VERIFYALL] = "VERIFYALL",
    [OP_BRANCH] = "BRANCH",
    [OP_JMP]    = "JMP",
    [OP_HALT]   = "HALT",
    [OP_NOP]    = "NOP",
    [OP_CLI]    = "CLI",
    [OP_SEI]    = "SEI",
};

int cpu_init(cpu_t *cpu, const char *models_dir, const char *lancius_cli,
             int load_qwen, const char *qwen_cmd) {
    if (!cpu) return -1;

    memset(cpu, 0, sizeof(*cpu));

    /* Initialize hardware */
    rf_init(&cpu->rf);
    mem_init(&cpu->mem, 16, 64);
    bus_init(&cpu->buses);

    /* Initialize ALU array */
    if (alu_init(&cpu->alu, models_dir, lancius_cli) != 0) {
        fprintf(stderr, "CPU: failed to initialize ALU array\n");
        mem_free(&cpu->mem);
        return -1;
    }

    /* Initialize control unit */
    cu_init(&cpu->cu, load_qwen, qwen_cmd);

    /* Program state */
    cpu->program.instructions = NULL;
    cpu->program.count = 0;
    cpu->program.capacity = 0;
    cpu->pc = 0;
    cpu->halted = 0;

    /* Stats */
    memset(&cpu->stats, 0, sizeof(cpu->stats));
    cpu->cycle_history = NULL;
    cpu->cycle_count = 0;
    cpu->cycle_capacity = 0;

    return 0;
}

void cpu_free(cpu_t *cpu) {
    if (!cpu) return;
    isa_free_program(&cpu->program);
    free(cpu->cycle_history);
    alu_free(&cpu->alu);
    mem_free(&cpu->mem);
    cu_free(&cpu->cu);
}

int cpu_load_program(cpu_t *cpu, const instruction_t *instrs, size_t count,
                     const char *context) {
    if (!cpu || !instrs || count == 0) return -1;

    /* Free existing program */
    isa_free_program(&cpu->program);

    cpu->program.instructions = calloc(count, sizeof(instruction_t));
    if (!cpu->program.instructions) return -1;
    cpu->program.count = count;
    cpu->program.capacity = count;

    for (size_t i = 0; i < count; i++) {
        cpu->program.instructions[i] = instrs[i];
        /* Duplicate raw bytes */
        if (instrs[i].raw_len > 0) {
            cpu->program.instructions[i].raw = malloc(instrs[i].raw_len);
            if (cpu->program.instructions[i].raw) {
                memcpy(cpu->program.instructions[i].raw, instrs[i].raw, instrs[i].raw_len);
            }
        }
    }

    cpu->pc = 0;
    cpu->halted = 0;
    cpu->stats.total_cycles = 0;
    cpu->stats.total_instructions = 0;
    cpu->stats.total_alu_executions = 0;
    cpu->stats.total_time_ms = 0.0;
    cpu->cycle_count = 0;

    (void)context; /* stored for Qwen CU context */

    return 0;
}

int cpu_fetch(cpu_t *cpu) {
    if (!cpu || cpu->halted) return 0;
    if (cpu->pc >= (int)cpu->program.count) {
        cpu->halted = 1;
        return 0;
    }
    cpu->stats.total_cycles++;
    return 1;
}

int cpu_decode(cpu_t *cpu, instruction_t *instr, cu_decision_t *decision) {
    if (!cpu || !instr || !decision) return -1;

    /* Copy instruction to IR */
    cpu->rf.ir_len = instr->raw_len;
    if (instr->raw_len > 0 && instr->raw_len <= 8) {
        memcpy(cpu->rf.ir_raw, instr->raw, instr->raw_len);
    }

    if (cpu->cu.use_qwen && cpu->cu.qwen_cmd[0] != '\0') {
        /* Qwen is the Control Unit: let it decide what to execute */
        char context[256];
        snprintf(context, sizeof(context),
                 "PC=%d instruction=%s flags=0x%02x",
                 cpu->pc, isa_opcode_name(instr->opcode), cpu->rf.flags);
        int rc = cu_decide(&cpu->cu, cpu->pc, cpu->rf.flags, context, decision);
        if (rc != 0) return -1;
    } else {
        /* Deterministic CU: decode the fetched instruction directly */
        decision->opcode = instr->opcode;
        decision->operand_a = instr->operand_a;
        decision->operand_b = instr->operand_b;
        decision->immediate = instr->imm32;
        decision->confidence = 1.0;
        snprintf(decision->reasoning, sizeof(decision->reasoning),
                 "Decoded %s at PC=%d", isa_opcode_name(instr->opcode), cpu->pc);
    }

    /* Drive control bus */
    bus_ctrl_drive(&cpu->buses, decision->opcode,
                   decision->operand_b < 0 ? -1 : decision->operand_b,
                   decision->operand_b > 0 && decision->opcode == OP_VERIFY8 ? decision->operand_b : -1,
                   1);

    return 0;
}

int cpu_execute(cpu_t *cpu, const cu_decision_t *decision, alu_result_t *alu_result) {
    if (!cpu || !decision) return -1;

    switch (decision->opcode) {
        case OP_LOAD: {
            uint32_t addr = (uint32_t)decision->immediate;
            double data[BATCH_SIZE][FEAT_DIM];
            if (mem_read(&cpu->mem, addr, (double*)data)) {
                rf_write_batch(&cpu->rf, decision->operand_a, (double*)data);
                bus_data_drive(&cpu->buses, (double*)data, 0 /* memory */, decision->operand_a);
            } else {
                rf_set_flag(&cpu->rf, FLAG_C); /* cache miss */
            }
            break;
        }

        case OP_STORE: {
            uint32_t addr = (uint32_t)decision->immediate;
            const double *data = rf_read_batch(&cpu->rf, decision->operand_a);
            if (data) {
                mem_write(&cpu->mem, addr, data);
                bus_data_drive(&cpu->buses, data, decision->operand_a, -1 /* memory */);
            }
            break;
        }

        case OP_VERIFY: {
            int family = decision->operand_b;
            int clone = decision->immediate > 0 ? decision->immediate : 1;
            const double *feat = rf_read_feature(&cpu->rf, decision->operand_a);
            if (!feat) break;

            if (alu_execute(&cpu->alu, feat, alu_result, family, clone) == 0) {
                rf_set_verdict_flags(&cpu->rf, alu_result->verdict);
                cpu->stats.total_alu_executions++;

                /* Drive verdict on data bus */
                double verdict_vec[BATCH_SIZE][FEAT_DIM];
                memset(verdict_vec, 0, sizeof(verdict_vec));
                verdict_vec[0][0] = alu_result->verdict;
                bus_data_drive(&cpu->buses, (double*)verdict_vec,
                               decision->operand_b, decision->operand_a);
            }
            break;
        }

        case OP_VERIFY8: {
            int family = cpu->alu.selected_family;
            int clone = decision->operand_b;
            if (clone < 1 || clone > NUM_ALU_CLONES) clone = 1;
            const double *feat = rf_read_feature(&cpu->rf, decision->operand_a);
            if (!feat) break;

            if (alu_execute(&cpu->alu, feat, alu_result, family, clone) == 0) {
                rf_set_verdict_flags(&cpu->rf, alu_result->verdict);
                cpu->stats.total_alu_executions++;
            }
            break;
        }

        case OP_VERIFYALL: {
            /* Ensemble: run all 8 clones of a family, use the median verdict */
            int family = decision->operand_b;
            const double *feat = rf_read_feature(&cpu->rf, decision->operand_a);
            if (!feat) break;

            if (alu_execute_ensemble(&cpu->alu, feat, family, alu_result) == 0) {
                rf_set_verdict_flags(&cpu->rf, alu_result->verdict);
                cpu->stats.total_alu_executions += NUM_ALU_CLONES;
            }
            break;
        }

        case OP_BRANCH: {
            uint8_t cond_mask = decision->operand_a;
            uint32_t addr = (uint32_t)decision->immediate;
            int taken = 0;

            if ((cond_mask & FLAG_Z) && rf_test_flag(&cpu->rf, FLAG_Z)) taken = 1;
            if ((cond_mask & FLAG_N) && rf_test_flag(&cpu->rf, FLAG_N)) taken = 1;
            if ((cond_mask & FLAG_P) && rf_test_flag(&cpu->rf, FLAG_P)) taken = 1;
            if ((cond_mask & FLAG_V) && rf_test_flag(&cpu->rf, FLAG_V)) taken = 1;

            if (taken) {
                cpu->pc = (int)addr;
                cpu->stats.total_cycles++; /* branch penalty */
                return 1; /* don't increment PC */
            }
            break;
        }

        case OP_JMP: {
            cpu->pc = (int)decision->immediate;
            cpu->stats.total_cycles++;
            return 1; /* don't increment PC */
        }

        case OP_HALT:
            cpu->halted = 1;
            return 1;

        case OP_NOP:
            break;

        default:
            break;
    }

    return 0;
}

void cpu_writeback(cpu_t *cpu, const cu_decision_t *decision, const alu_result_t *result,
                   int pc_already_set, int fetch_pc) {
    if (!cpu) return;

    if (!cpu->halted && !pc_already_set) {
        cpu->pc++;
    }

    /* Record cycle */
    if (cpu->cycle_count >= cpu->cycle_capacity) {
        size_t new_cap = cpu->cycle_capacity == 0 ? 64 : cpu->cycle_capacity * 2;
        cpu_cycle_t *new_hist = realloc(cpu->cycle_history, new_cap * sizeof(cpu_cycle_t));
        if (!new_hist) return;
        cpu->cycle_history = new_hist;
        cpu->cycle_capacity = new_cap;
    }

    cpu_cycle_t *cc = &cpu->cycle_history[cpu->cycle_count];
    cc->cycle_number = (int)cpu->cycle_count;
    cc->fetch_pc = fetch_pc;
    cc->decode_opcode = decision->opcode;
    snprintf(cc->decode_name, sizeof(cc->decode_name), "%s",
             opcode_names[decision->opcode]);
    cc->execute_verdict = result ? result->verdict : 0.0;
    cc->execute_flags = cpu->rf.flags;
    cc->execute_cycles_us = result ? result->cycles_us : 0;
    cc->total_time_ms = 0.0; /* filled by caller */

    cpu->cycle_count++;
}

int cpu_cycle(cpu_t *cpu) {
    if (!cpu || cpu->halted) return 0;

    struct timeval t0, t1;
    gettimeofday(&t0, NULL);

    /* FETCH */
    int fetch_pc = cpu->pc;
    if (!cpu_fetch(cpu)) return 0;

    instruction_t instr;
    memset(&instr, 0, sizeof(instr));

    /* Decode raw bytes from program */
    if (cpu->pc >= 0 && cpu->pc < (int)cpu->program.count) {
        instr = cpu->program.instructions[cpu->pc];
    }

    /* DECODE */
    cu_decision_t decision;
    memset(&decision, 0, sizeof(decision));
    if (cpu_decode(cpu, &instr, &decision) != 0) {
        cpu->halted = 1;
        return 0;
    }

    /* EXECUTE */
    alu_result_t alu_result;
    memset(&alu_result, 0, sizeof(alu_result));
    int rc = cpu_execute(cpu, &decision, &alu_result);

    /* WRITEBACK (pc_already_set=1 means BRANCH/JMP already changed pc) */
    cpu_writeback(cpu, &decision, rc == 0 ? &alu_result : NULL, rc != 0, fetch_pc);

    gettimeofday(&t1, NULL);
    double cycle_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_usec - t0.tv_usec) / 1000.0;

    if (cpu->cycle_count > 0) {
        cpu->cycle_history[cpu->cycle_count - 1].total_time_ms = cycle_ms;
    }

    cpu->stats.total_instructions++;
    cpu->stats.total_time_ms += cycle_ms;

    return 1;
}

cpu_stats_t cpu_run(cpu_t *cpu, int max_cycles) {
    if (!cpu) {
        cpu_stats_t empty = {0};
        return empty;
    }

    int cycles_run = 0;
    while (!cpu->halted && cycles_run < max_cycles) {
        if (!cpu_cycle(cpu)) break;
        cycles_run++;
    }

    /* Final stats */
    size_t l1_h, l1_m, l2_h, l2_m;
    l1_stats(&cpu->mem.l1, &l1_h, &l1_m);
    l2_stats(&cpu->mem.l2, &l2_h, &l2_m);
    cpu->stats.l1_hits = l1_h;
    cpu->stats.l1_misses = l1_m;
    cpu->stats.l2_hits = l2_h;
    cpu->stats.l2_misses = l2_m;

    return cpu->stats;
}

void cpu_dump_state(const cpu_t *cpu) {
    if (!cpu) return;
    printf("=== 2M2 CPU State ===\n");
    printf("PC=%d  Halted=%d  Cycles=%ld\n",
           cpu->pc, cpu->halted, cpu->stats.total_cycles);
    rf_dump(&cpu->rf);
    mem_stats(&cpu->mem);
    alu_stats(&cpu->alu);
}