#ifndef LANCIUS_2M2_ISA_H
#define LANCIUS_2M2_ISA_H

#include <stdint.h>
#include <stddef.h>

/* =========================================================================
 * 2M2 Instruction Set Architecture (ISA)
 * Qwen-as-CU / Lancius-as-ALU CPU
 * ========================================================================= */

/* --- Opcodes --- */
typedef enum {
    OP_LOAD   = 0x01,  /* LOAD  reg, addr    */
    OP_STORE  = 0x02,  /* STORE reg, addr    */
    OP_VERIFY = 0x10,  /* VERIFY reg, family    */
    OP_VERIFY8= 0x11,  /* VERIFY8 reg, clone    */
    OP_VERIFYALL=0x12, /* VERIFYALL reg, family — all 8 clones, median verdict */
    OP_BRANCH = 0x20,  /* BRANCH cond, addr  */
    OP_JMP    = 0x21,  /* JMP    addr        */
    OP_HALT   = 0x22,  /* HALT               */
    OP_NOP    = 0x30,  /* NOP                */
    OP_CLI    = 0x31,  /* CLI                */
    OP_SEI    = 0x32,  /* SEI                */
} opcode_t;

/* --- Register indices --- */
typedef enum {
    REG_R0 = 0,
    REG_R1 = 1,
    REG_R2 = 2,
    REG_R3 = 3,
    REG_R4 = 4,
    REG_R5 = 5,
    REG_R6 = 6,
    REG_R7 = 7,
    REG_PC = 8,
    REG_IR = 9,
    REG_FLAGS = 10,
    NUM_REGISTERS = 11,
} reg_t;

/* --- Flag register bits --- */
#define FLAG_Z   (1u << 0)  /* Zero: verdict ~0 (undecidable) */
#define FLAG_N   (1u << 1)  /* Negative: verdict < 0 (invalid) */
#define FLAG_P   (1u << 2)  /* Positive: verdict > 0 (valid)  */
#define FLAG_V   (1u << 3)  /* Verdict Valid                  */
#define FLAG_C   (1u << 4)  /* Carry/Overflow                 */
#define FLAG_I   (1u << 5)  /* Interrupt enable               */

/* Verdict thresholds */
#define VERDICT_SOUND      0.8   /* >= +0.8 fully valid */
#define VERDICT_UNSOUND   -0.8   /* <= -0.8 fully invalid */
#define VERDICT_NEUTRAL   0.2    /* |v| < 0.2 undecidable */

/* --- ALU Families (8 families x 8 clones = 64 ALUs) --- */
#define NUM_ALU_FAMILIES 8
#define NUM_ALU_CLONES   8
#define TOTAL_ALUS       64

typedef enum {
    FAM_ALGEBRA        = 0,
    FAM_CALCULUS       = 1,
    FAM_COMBINATORICS  = 2,
    FAM_GEOMETRY       = 3,
    FAM_LINEAR_ALGEBRA = 4,
    FAM_LOGIC          = 5,
    FAM_NUMBER_THEORY  = 6,
    FAM_PROBABILITY    = 7,
} alu_family_t;

/* --- Feature vector dimensions --- */
#define FEAT_DIM   65
#define BATCH_SIZE 128
#define BATCH_ELEMS (BATCH_SIZE * FEAT_DIM)  /* 8320 */

/* --- Instruction encoding ---
 * Variable-length encoding:
 *   [opcode:1][operand_a:1][operand_b:1][immediate:2 or 4]
 * If operand_b bit 7 set, immediate is 4 bytes; else 2 bytes.
 */
typedef struct {
    uint8_t  opcode;
    uint8_t  operand_a;   /* register index or immediate */
    uint8_t  operand_b;   /* register index, family, or flags */
    int16_t  imm16;       /* small immediate */
    int32_t  imm32;       /* large immediate (used if operand_b & 0x80) */
    size_t   raw_len;
    uint8_t *raw;
} instruction_t;

/* --- Assembled program --- */
typedef struct {
    instruction_t *instructions;
    size_t count;
    size_t capacity;
} program_t;

/* Function declarations */
void      isa_init(void);
void      isa_free_program(program_t *prog);
size_t    isa_encode_instruction(const instruction_t *instr, uint8_t *buf, size_t buf_size);
int       isa_decode_instruction(const uint8_t *buf, size_t buf_size, instruction_t *instr);
int       isa_assemble_line(const char *line, instruction_t *instr);
const char *isa_opcode_name(uint8_t opcode);
int       isa_family_id(const char *name);
const char *isa_family_name(int id);

/* Inline helpers */
static inline int is_reg_valid(uint8_t r) { return r <= REG_R7; }
static inline int is_flag_valid(uint8_t f) { return f <= FLAG_I; }

#endif /* LANCIUS_2M2_ISA_H */