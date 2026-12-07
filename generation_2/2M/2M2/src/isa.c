#define _POSIX_C_SOURCE 200809L

#include "isa.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

/* Parse decimal or hexadecimal integer (e.g. "3", "0x100") */
static int parse_num(const char *s) {
    return (int)strtol(s, NULL, 0);
}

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

/* Canonical I7 corpus order: index == feature coord-58 family id ==
 * routing index in alu_interface.c and the 2M4 in-process bridge. */
static const char *family_names[] = {
    "algebra",
    "calculus",
    "linear_algebra",
    "number_theory",
    "probability",
    "combinatorics",
    "geometry",
    "logic",
};

void isa_init(void) {
    /* Nothing to initialize for now */
}

void isa_free_program(program_t *prog) {
    if (!prog) return;
    for (size_t i = 0; i < prog->count; i++) {
        free(prog->instructions[i].raw);
    }
    free(prog->instructions);
    prog->instructions = NULL;
    prog->count = 0;
    prog->capacity = 0;
}

size_t isa_encode_instruction(const instruction_t *instr, uint8_t *buf, size_t buf_size) {
    size_t offset = 0;

    if (offset + 3 > buf_size) return 0;
    buf[offset++] = instr->opcode;
    buf[offset++] = instr->operand_a;
    buf[offset++] = instr->operand_b;

    if (instr->operand_b & 0x80) {
        /* 4-byte immediate */
        if (offset + 4 > buf_size) return 0;
        uint32_t imm = (uint32_t)instr->imm32;
        memcpy(buf + offset, &imm, 4);
        offset += 4;
    } else {
        /* 2-byte immediate */
        if (offset + 2 > buf_size) return 0;
        uint16_t imm = (uint16_t)instr->imm16;
        memcpy(buf + offset, &imm, 2);
        offset += 2;
    }

    return offset;
}

int isa_decode_instruction(const uint8_t *buf, size_t buf_size, instruction_t *instr) {
    if (!buf || !instr || buf_size < 3) return -1;

    size_t offset = 0;
    instr->opcode = buf[offset++];
    instr->operand_a = buf[offset++];
    instr->operand_b = buf[offset++];

    if (instr->operand_b & 0x80) {
        if (offset + 4 > buf_size) return -1;
        uint32_t imm;
        memcpy(&imm, buf + offset, 4);
        instr->imm32 = (int32_t)imm;
        instr->imm16 = (int16_t)(imm & 0xFFFF);
        offset += 4;
    } else {
        if (offset + 2 > buf_size) return -1;
        uint16_t imm;
        memcpy(&imm, buf + offset, 2);
        instr->imm16 = (int16_t)imm;
        instr->imm32 = imm;
        offset += 2;
    }

    /* Store raw bytes */
    instr->raw_len = offset;
    free(instr->raw);
    instr->raw = malloc(offset);
    if (!instr->raw) return -1;
    memcpy(instr->raw, buf, offset);

    return (int)offset;
}

int isa_assemble_line(const char *line, instruction_t *instr) {
    if (!line || !instr) return -1;

    /* Skip leading whitespace */
    while (isspace((unsigned char)*line)) line++;
    if (*line == '\0' || *line == '#' || *line == ';') return 0; /* empty or comment */

    /* Copy line for parsing (so we can strip inline comments) */
    char buf[256];
    strncpy(buf, line, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';

    /* Strip inline comments (; ... or # ...) */
    char *comment = strchr(buf, ';');
    if (comment) *comment = '\0';
    comment = strchr(buf, '#');
    if (comment) *comment = '\0';

    /* Re-skip whitespace after comment stripping */
    char *p = buf;
    while (isspace((unsigned char)*p)) p++;
    if (*p == '\0') return 0;

    /* Tokenize from the stripped buffer */
    char *saveptr;
    char *mnemonic = strtok_r(p, " \t,", &saveptr);
    if (!mnemonic) return 0;

    /* Convert mnemonic to uppercase */
    for (char *p = mnemonic; *p; p++) *p = toupper((unsigned char)*p);

    memset(instr, 0, sizeof(*instr));

    if (strcmp(mnemonic, "LOAD") == 0) {
        instr->opcode = OP_LOAD;
        char *reg_str = strtok_r(NULL, " \t,", &saveptr);
        char *addr_str = strtok_r(NULL, " \t,", &saveptr);
        if (!reg_str || !addr_str) return -1;
        instr->operand_a = (uint8_t)atoi(reg_str + 1); /* R0 -> 0 */
        instr->imm16 = (int16_t)parse_num(addr_str);
        instr->imm32 = instr->imm16;
    } else if (strcmp(mnemonic, "STORE") == 0) {
        instr->opcode = OP_STORE;
        char *reg_str = strtok_r(NULL, " \t,", &saveptr);
        char *addr_str = strtok_r(NULL, " \t,", &saveptr);
        if (!reg_str || !addr_str) return -1;
        instr->operand_a = (uint8_t)atoi(reg_str + 1);
        instr->imm16 = (int16_t)parse_num(addr_str);
        instr->imm32 = instr->imm16;
    } else if (strcmp(mnemonic, "VERIFY") == 0) {
        instr->opcode = OP_VERIFY;
        char *reg_str = strtok_r(NULL, " \t,", &saveptr);
        char *fam_str = strtok_r(NULL, " \t,", &saveptr);
        if (!reg_str || !fam_str) return -1;
        instr->operand_a = (uint8_t)atoi(reg_str + 1);
        int fam_id = isa_family_id(fam_str);
        if (fam_id < 0) return -1;
        instr->operand_b = (uint8_t)fam_id;
        instr->imm16 = 0;
        instr->imm32 = 0;
    } else if (strcmp(mnemonic, "VERIFYALL") == 0) {
        instr->opcode = OP_VERIFYALL;
        char *reg_str = strtok_r(NULL, " \t,", &saveptr);
        char *fam_str = strtok_r(NULL, " \t,", &saveptr);
        if (!reg_str || !fam_str) return -1;
        instr->operand_a = (uint8_t)atoi(reg_str + 1);
        int fam_id = isa_family_id(fam_str);
        if (fam_id < 0) return -1;
        instr->operand_b = (uint8_t)fam_id;
        instr->imm16 = 0;
        instr->imm32 = 0;
    } else if (strcmp(mnemonic, "VERIFY8") == 0) {
        instr->opcode = OP_VERIFY8;
        char *reg_str = strtok_r(NULL, " \t,", &saveptr);
        char *clone_str = strtok_r(NULL, " \t,", &saveptr);
        if (!reg_str || !clone_str) return -1;
        instr->operand_a = (uint8_t)atoi(reg_str + 1);
        instr->operand_b = (uint8_t)parse_num(clone_str);
        instr->imm16 = 0;
        instr->imm32 = 0;
    } else if (strcmp(mnemonic, "BRANCH") == 0) {
        instr->opcode = OP_BRANCH;
        char *cond_str = strtok_r(NULL, " \t,", &saveptr);
        char *addr_str = strtok_r(NULL, " \t,", &saveptr);
        if (!cond_str || !addr_str) return -1;
        instr->operand_a = (uint8_t)parse_num(cond_str);
        instr->imm16 = (int16_t)parse_num(addr_str);
        instr->imm32 = instr->imm16;
    } else if (strcmp(mnemonic, "JMP") == 0) {
        instr->opcode = OP_JMP;
        char *addr_str = strtok_r(NULL, " \t,", &saveptr);
        if (!addr_str) return -1;
        instr->operand_a = 0;
        instr->imm16 = (int16_t)parse_num(addr_str);
        instr->imm32 = instr->imm16;
    } else if (strcmp(mnemonic, "HALT") == 0) {
        instr->opcode = OP_HALT;
        instr->operand_a = 0;
        instr->operand_b = 0;
        instr->imm16 = 0;
        instr->imm32 = 0;
    } else if (strcmp(mnemonic, "NOP") == 0) {
        instr->opcode = OP_NOP;
        instr->operand_a = 0;
        instr->operand_b = 0;
        instr->imm16 = 0;
        instr->imm32 = 0;
    } else if (strcmp(mnemonic, "CLI") == 0) {
        instr->opcode = OP_CLI;
        instr->operand_a = 0;
        instr->operand_b = 0;
        instr->imm16 = 0;
        instr->imm32 = 0;
    } else if (strcmp(mnemonic, "SEI") == 0) {
        instr->opcode = OP_SEI;
        instr->operand_a = 0;
        instr->operand_b = 0;
        instr->imm16 = 0;
        instr->imm32 = 0;
    } else {
        return -1; /* unknown mnemonic */
    }

    /* Encode to raw bytes */
    uint8_t enc[8];
    size_t enc_len = isa_encode_instruction(instr, enc, sizeof(enc));
    free(instr->raw);
    instr->raw = malloc(enc_len);
    if (!instr->raw) return -1;
    memcpy(instr->raw, enc, enc_len);
    instr->raw_len = enc_len;

    return 1; /* successfully assembled one instruction */
}

const char *isa_opcode_name(uint8_t opcode) {
    if (opcode < sizeof(opcode_names) / sizeof(opcode_names[0])) {
        return opcode_names[opcode];
    }
    return "UNKNOWN";
}

int isa_family_id(const char *name) {
    for (int i = 0; i < NUM_ALU_FAMILIES; i++) {
        if (strcmp(name, family_names[i]) == 0) return i;
    }
    return -1;
}

const char *isa_family_name(int id) {
    if (id >= 0 && id < NUM_ALU_FAMILIES) return family_names[id];
    return "unknown";
}