#ifndef LANCIUS_2M2_CPU_H
#define LANCIUS_2M2_CPU_H

#include "isa.h"
#include "registers.h"
#include "cache.h"
#include "bus.h"
#include "alu_interface.h"
#include "control_unit.h"

#define CPU_MAX_CYCLES 10000

typedef struct {
    int     cycle_number;
    int     fetch_pc;
    int     decode_opcode;
    char    decode_name[32];
    double  execute_verdict;
    uint8_t execute_flags;
    long    execute_cycles_us;
    double  total_time_ms;
} cpu_cycle_t;

typedef struct {
    long    total_cycles;
    long    total_instructions;
    long    total_alu_executions;
    double  total_time_ms;
    size_t  l1_hits, l1_misses;
    size_t  l2_hits, l2_misses;
} cpu_stats_t;

typedef struct {
    register_file_t    rf;
    memory_hierarchy_t mem;
    bus_system_t       buses;
    alu_array_t        alu;
    control_unit_t     cu;

    program_t          program;
    int                pc;
    int                halted;

    cpu_stats_t        stats;
    cpu_cycle_t       *cycle_history;
    size_t             cycle_count;
    size_t             cycle_capacity;
} cpu_t;

/* CPU lifecycle */
int  cpu_init(cpu_t *cpu, const char *models_dir, const char *lancius_cli,
              int load_qwen, const char *qwen_cmd);
void cpu_free(cpu_t *cpu);

/* Load program from array of instructions */
int  cpu_load_program(cpu_t *cpu, const instruction_t *instrs, size_t count,
                      const char *context);

/* Run FDE cycle */
int  cpu_fetch(cpu_t *cpu);
int  cpu_decode(cpu_t *cpu, instruction_t *instr, cu_decision_t *decision);
int  cpu_execute(cpu_t *cpu, const cu_decision_t *decision, alu_result_t *alu_result);
void cpu_writeback(cpu_t *cpu, const cu_decision_t *decision, const alu_result_t *result,
                   int pc_already_set, int fetch_pc);
int  cpu_cycle(cpu_t *cpu);

/* Run until halt or max cycles */
cpu_stats_t cpu_run(cpu_t *cpu, int max_cycles);

/* Debug */
void cpu_dump_state(const cpu_t *cpu);

#endif /* LANCIUS_2M2_CPU_H */