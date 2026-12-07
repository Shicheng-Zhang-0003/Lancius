#define _POSIX_C_SOURCE 200809L

#include "cpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <ctype.h>
#include <errno.h>
#include <sys/socket.h>
#include <sys/un.h>

#define MODELS_DIR      "generation_2/2M/2M1/models"
#define LANCIUS_CLI     "build/bin/lancius"
#define QWEN_CU_DEFAULT "generation_2/2M/2M2/scripts/qwen_cu.py"

static const char *sample_programs[][16] = {
    /* Program 0: Basic verify */
    {
        "LOAD  R0, 0x100",
        "VERIFY R0, algebra",
        "BRANCH 0x02, 3",
        "STORE R0, 0x200",
        "HALT",
        NULL
    },
    /* Program 1: Verify with fallback */
    {
        "LOAD  R0, 0x100",
        "VERIFY R0, algebra",
        "BRANCH 0x02, 6",
        "STORE R0, 0x200",
        "JMP   7",
        "VERIFY R0, calculus",
        "STORE R0, 0x201",
        "HALT",
        NULL
    },
};

#define MAX_PROGRAM_LINES 256

/* Strip comments/whitespace and split off an optional leading "label:".
 * Returns 1 if instruction text remains, 0 for blank/label-only lines. */
static int clean_asm_line(const char *raw, char *out, size_t out_size,
                          char *label_out, size_t label_size) {
    char tmp[256];
    snprintf(tmp, sizeof(tmp), "%s", raw);
    tmp[strcspn(tmp, "\n")] = '\0';

    char *p = tmp;
    while (*p == ' ' || *p == '\t') p++;
    char *comment = strpbrk(p, ";#");
    if (comment) *comment = '\0';

    if (label_out && label_size) label_out[0] = '\0';

    char *colon = strchr(p, ':');
    if (colon) {
        char *name_start = p;
        char *name_end = colon;
        while (name_end > name_start && isspace((unsigned char)name_end[-1])) name_end--;
        int valid = (name_end > name_start);
        for (char *c = name_start; c < name_end; c++) {
            if (isspace((unsigned char)*c)) { valid = 0; break; }
        }
        if (valid) {
            if (label_out && label_size) {
                size_t len = (size_t)(name_end - name_start);
                if (len >= label_size) len = label_size - 1;
                memcpy(label_out, name_start, len);
                label_out[len] = '\0';
            }
            p = colon + 1;
            while (*p == ' ' || *p == '\t') p++;
        }
    }

    /* Trim trailing whitespace */
    size_t len = strlen(p);
    while (len > 0 && isspace((unsigned char)p[len - 1])) p[--len] = '\0';
    if (len == 0) return 0;

    snprintf(out, out_size, "%s", p);
    return 1;
}

/* Assemble pre-read lines, resolving labels to instruction indices. */
static int assemble_lines(const char raw_lines[][256], int raw_count,
                          instruction_t *instrs, size_t *count) {
    char label_names[256][64];
    int label_addrs[256];
    int label_count = 0;

    /* First pass: collect labels and verify all lines parse */
    int instr_index = 0;
    for (int i = 0; i < raw_count; i++) {
        char code[256], label[64];
        int has_code = clean_asm_line(raw_lines[i], code, sizeof(code), label, sizeof(label));
        if (label[0]) {
            if (label_count >= 256) {
                fprintf(stderr, "ERROR: too many labels\n");
                return -1;
            }
            snprintf(label_names[label_count], sizeof(label_names[label_count]), "%s", label);
            label_addrs[label_count] = instr_index;
            label_count++;
        }
        if (!has_code) continue; /* blank or label-only */

        instruction_t tmp;
        if (isa_assemble_line(code, &tmp) < 0) {
            fprintf(stderr, "ERROR: failed to assemble line: %s\n", code);
            return -1;
        }
        free(tmp.raw);
        instr_index++;
    }

    /* Second pass: assemble and resolve */
    size_t idx = 0;
    for (int i = 0; i < raw_count && idx < MAX_PROGRAM_LINES; i++) {
        char code[256], label[64];
        if (!clean_asm_line(raw_lines[i], code, sizeof(code), label, sizeof(label))) {
            continue;
        }
        (void)label;

        instruction_t instr;
        if (isa_assemble_line(code, &instr) < 0) {
            fprintf(stderr, "ERROR: failed to assemble line: %s\n", code);
            return -1;
        }

        /* Resolve label references in branch/jump targets */
        if (instr.opcode == OP_BRANCH || instr.opcode == OP_JMP) {
            char *saveptr;
            (void)strtok_r(code, " \t,", &saveptr); /* skip mnemonic */
            char *target;
            if (instr.opcode == OP_BRANCH) {
                (void)strtok_r(NULL, " \t,", &saveptr); /* skip condition */
                target = strtok_r(NULL, " \t,", &saveptr);
            } else {
                target = strtok_r(NULL, " \t,", &saveptr);
            }

            if (target) {
                char *endp = NULL;
                (void)strtol(target, &endp, 0);
                int numeric = (endp && *endp == '\0' && endp != target);
                if (!numeric) {
                    int found = 0;
                    for (int j = 0; j < label_count; j++) {
                        if (strcmp(target, label_names[j]) == 0) {
                            instr.imm16 = (int16_t)label_addrs[j];
                            instr.imm32 = label_addrs[j];
                            found = 1;
                            break;
                        }
                    }
                    if (!found) {
                        fprintf(stderr, "ERROR: undefined label '%s'\n", target);
                        return -1;
                    }
                }
            }
        }

        /* Re-encode instruction with resolved immediate */
        uint8_t enc[8];
        size_t enc_len = isa_encode_instruction(&instr, enc, sizeof(enc));
        free(instr.raw);
        instr.raw = malloc(enc_len);
        if (instr.raw) {
            memcpy(instr.raw, enc, enc_len);
            instr.raw_len = enc_len;
        }

        instrs[idx++] = instr;
    }

    *count = idx;
    return 0;
}

/* Load assembly program from a text file. */
static int load_asm_file(const char *filepath, instruction_t *instrs, size_t *count) {
    FILE *fp = fopen(filepath, "r");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open %s\n", filepath);
        return -1;
    }

    char lines[MAX_PROGRAM_LINES][256];
    int n = 0;
    while (n < MAX_PROGRAM_LINES && fgets(lines[n], sizeof(lines[n]), fp)) {
        lines[n][strcspn(lines[n], "\n")] = '\0';
        n++;
    }
    fclose(fp);

    return assemble_lines((const char (*)[256])lines, n, instrs, count);
}

/* Quote a string for safe embedding in a /bin/sh command line. */
static void shell_quote(const char *in, char *out, size_t out_size) {
    size_t o = 0;
    if (o + 1 < out_size) out[o++] = '\'';
    for (const char *p = in; *p && o + 5 < out_size; p++) {
        if (*p == '\'') {
            memcpy(out + o, "'\\''", 4);
            o += 4;
        } else {
            out[o++] = *p;
        }
    }
    if (o + 1 < out_size) out[o++] = '\'';
    out[o < out_size ? o : out_size - 1] = '\0';
}

/* Run a command and capture its stdout lines as an assembly program. */
static int capture_plan_lines(const char *cmd, char lines[][256], int *count) {
    FILE *pipe = popen(cmd, "r");
    if (!pipe) {
        fprintf(stderr, "ERROR: failed to run planner command\n");
        return -1;
    }

    int n = 0;
    char line[256];
    while (n < MAX_PROGRAM_LINES && fgets(line, sizeof(line), pipe)) {
        line[strcspn(line, "\n")] = '\0';
        char code[256], label[64];
        if (!clean_asm_line(line, code, sizeof(code), label, sizeof(label)) && !label[0]) {
            continue; /* skip blank/comment-only lines */
        }
        snprintf(lines[n], 256, "%s", line);
        n++;
    }
    int status = pclose(pipe);
    if (status != 0) {
        fprintf(stderr, "WARNING: planner exited with status %d\n", status);
    }

    *count = n;
    return 0;
}

/* ---- Persistent Qwen planner client (Unix socket) ---- */

/* Escape a string for embedding in a JSON string literal. */
static int json_escape(const char *in, char *out, size_t out_size) {
    size_t o = 0;
    for (const char *p = in; *p; p++) {
        unsigned char c = (unsigned char)*p;
        char esc[8];
        const char *rep = NULL;
        switch (c) {
            case '"':  rep = "\\\""; break;
            case '\\': rep = "\\\\"; break;
            case '\n': rep = "\\n"; break;
            case '\r': rep = "\\r"; break;
            case '\t': rep = "\\t"; break;
            default:
                if (c < 0x20) {
                    snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
                    rep = esc;
                }
                break;
        }
        size_t len = rep ? strlen(rep) : 1;
        if (o + len + 1 > out_size) return -1;
        if (rep) memcpy(out + o, rep, len);
        else out[o] = (char)c;
        o += len;
    }
    out[o] = '\0';
    return 0;
}

static int write_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, buf + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        off += (size_t)w;
    }
    return 0;
}

/* Ask a resident qwen_cu.py --serve process for a plan. The protocol is one
 * JSON request line followed by "OK <n>" and n assembly lines. */
static int qwen_socket_plan(const char *socket_path, const char *problem,
                            const char *candidate, const char *family,
                            int ensemble, char lines[][256], int *count) {
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(socket_path) >= sizeof(addr.sun_path)) {
        fprintf(stderr, "ERROR: socket path too long: %s\n", socket_path);
        return -1;
    }
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", socket_path);

    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        perror("ERROR: socket");
        return -1;
    }
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        fprintf(stderr, "ERROR: cannot connect to Qwen planner at %s: %s\n",
                socket_path, strerror(errno));
        close(fd);
        return -1;
    }

    char eproblem[16384], ecandidate[8192], efamily[128];
    if (json_escape(problem, eproblem, sizeof(eproblem)) != 0 ||
        json_escape(candidate ? candidate : "", ecandidate,
                    sizeof(ecandidate)) != 0 ||
        json_escape(family ? family : "", efamily, sizeof(efamily)) != 0) {
        fprintf(stderr, "ERROR: planner request too large\n");
        close(fd);
        return -1;
    }

    char request[32768];
    int req_len = snprintf(
        request, sizeof(request),
        "{\"problem\":\"%s\",\"candidate\":\"%s\",\"family\":\"%s\","
        "\"ensemble\":%s}\n",
        eproblem, ecandidate, efamily, ensemble ? "true" : "false");
    if (req_len < 0 || (size_t)req_len >= sizeof(request)) {
        fprintf(stderr, "ERROR: planner request too large\n");
        close(fd);
        return -1;
    }
    if (write_all(fd, request, (size_t)req_len) != 0) {
        fprintf(stderr, "ERROR: failed to send request to Qwen planner\n");
        close(fd);
        return -1;
    }

    FILE *fp = fdopen(fd, "r");
    if (!fp) {
        perror("ERROR: fdopen");
        close(fd);
        return -1;
    }

    char header[256];
    if (!fgets(header, sizeof(header), fp)) {
        fprintf(stderr, "ERROR: Qwen planner closed the connection\n");
        fclose(fp);
        return -1;
    }
    int n = 0;
    if (sscanf(header, "OK %d", &n) != 1) {
        header[strcspn(header, "\n")] = '\0';
        fprintf(stderr, "ERROR: Qwen planner: %s\n", header);
        fclose(fp);
        return -1;
    }
    if (n < 0 || n > MAX_PROGRAM_LINES) {
        fprintf(stderr, "ERROR: Qwen planner returned %d lines (max %d)\n",
                n, MAX_PROGRAM_LINES);
        fclose(fp);
        return -1;
    }

    int got = 0;
    char line[256];
    while (got < n && fgets(line, sizeof(line), fp)) {
        line[strcspn(line, "\n")] = '\0';
        snprintf(lines[got], 256, "%s", line);
        got++;
    }
    fclose(fp);

    if (got != n) {
        fprintf(stderr, "ERROR: Qwen planner sent %d of %d plan lines\n",
                got, n);
        return -1;
    }

    *count = n;
    return 0;
}

int main(int argc, char *argv[]) {
    const char *models_dir = MODELS_DIR;
    const char *lancius_cli = LANCIUS_CLI;
    int load_qwen = 0;
    const char *qwen_cmd = NULL;
    int max_cycles = CPU_MAX_CYCLES;
    int prog_idx = 0;
    const char *verify_family = NULL;
    int verify_clone = 1;
    const char *asm_file = NULL;
    const char *feature_file = NULL;
    const char *problem = NULL;
    const char *candidate = NULL;
    const char *plan_file = NULL;
    const char *qwen_socket = NULL;  /* resident planner socket */
    int qwen_decide = 0;   /* experimental: ask Qwen per instruction */
    int ensemble = 0;      /* ask the planner for 8-clone VERIFYALL */
    int alu_cli = 0;       /* force `lancius run` subprocess ALU path */
    int full_batch = 0;    /* keep the verifier's native 128-row batch */
    const char *qwen_cu_default = "python3 " QWEN_CU_DEFAULT;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--models") == 0 && i + 1 < argc) models_dir = argv[++i];
        else if (strcmp(argv[i], "--lancius") == 0 && i + 1 < argc) lancius_cli = argv[++i];
        else if (strcmp(argv[i], "--load-qwen") == 0) load_qwen = 1;
        else if (strcmp(argv[i], "--qwen-decide") == 0) qwen_decide = 1;
        else if (strcmp(argv[i], "--qwen-cmd") == 0 && i + 1 < argc) qwen_cmd = argv[++i];
        else if (strcmp(argv[i], "--problem") == 0 && i + 1 < argc) problem = argv[++i];
        else if (strcmp(argv[i], "--candidate") == 0 && i + 1 < argc) candidate = argv[++i];
        else if (strcmp(argv[i], "--plan-file") == 0 && i + 1 < argc) plan_file = argv[++i];
        else if (strcmp(argv[i], "--qwen-socket") == 0 && i + 1 < argc) qwen_socket = argv[++i];
        else if (strcmp(argv[i], "--ensemble") == 0) ensemble = 1;
        else if (strcmp(argv[i], "--alu-cli") == 0) alu_cli = 1;
        else if (strcmp(argv[i], "--full-batch") == 0) full_batch = 1;
        else if (strcmp(argv[i], "--max-cycles") == 0 && i + 1 < argc) max_cycles = atoi(argv[++i]);
        else if (strcmp(argv[i], "--program") == 0 && i + 1 < argc) prog_idx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--family") == 0 && i + 1 < argc) verify_family = argv[++i];
        else if (strcmp(argv[i], "--clone") == 0 && i + 1 < argc) verify_clone = atoi(argv[++i]);
        else if (strcmp(argv[i], "--asm-file") == 0 && i + 1 < argc) asm_file = argv[++i];
        else if (strcmp(argv[i], "--feature-file") == 0 && i + 1 < argc) feature_file = argv[++i];
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Usage: %s [options]\n", argv[0]);
            printf("  --models DIR       Model directory (default: %s)\n", MODELS_DIR);
            printf("  --lancius PATH     Lancius CLI path (default: %s)\n", LANCIUS_CLI);
            printf("  --load-qwen        Use Qwen as Control Unit (plans the program)\n");
            printf("  --problem TEXT     Math problem for the Qwen CU planner\n");
            printf("  --candidate TEXT   Candidate answer for the Qwen CU planner\n");
            printf("  --plan-file FILE   Reuse a previously generated Qwen plan\n");
            printf("  --qwen-socket PATH Ask a resident qwen_cu.py --serve planner\n");
            printf("  --qwen-cmd CMD     Qwen planner command (default: python3 %s)\n", QWEN_CU_DEFAULT);
            printf("  --qwen-decide      Experimental: ask Qwen before every instruction\n");
            printf("  --ensemble         Ask the Qwen planner for 8-clone VERIFYALL\n");
            printf("  --max-cycles N     Maximum FDE cycles\n");
            printf("  --program N        Built-in program index\n");
            printf("  --asm-file FILE    Load assembly program from file\n");
            printf("  --feature-file FILE Load feature vector from binary file\n");
            printf("  --family FAMILY    Override ALU family for VERIFY\n");
            printf("  --clone N          Override clone number for VERIFY\n");
            printf("  --alu-cli          Run ALUs through `lancius run` subprocesses\n");
            printf("  --full-batch       Keep the native 128-row verifier batch\n");
            printf("  --help             Show this help\n");
            return 0;
        }
    }

    if (qwen_decide && !qwen_cmd) {
        fprintf(stderr, "ERROR: --qwen-decide requires --qwen-cmd (per-instruction bridge)\n");
        return 1;
    }

    printf("=================================================================\n");
    printf("  2M2 CPU — Qwen-as-CU / Lancius-as-ALU (C Implementation)\n");
    printf("=================================================================\n\n");

    /* Check prerequisites. The default ALU path is in-process through
     * liblancius; the external CLI is only needed with --alu-cli. */
    if (alu_cli && access(lancius_cli, F_OK) != 0) {
        fprintf(stderr, "ERROR: Lancius CLI not found: %s\n", lancius_cli);
        fprintf(stderr, "Build Lancius first: cd /home/magi-01/Desktop/work/projects/3344-LLMM && make -j$(nproc)\n");
        return 1;
    }
    if (access(models_dir, F_OK) != 0) {
        fprintf(stderr, "ERROR: Models directory not found: %s\n", models_dir);
        fprintf(stderr, "Run Phase 1 first to generate cloned I7 models.\n");
        return 1;
    }

    /* Initialize CPU. Per-instruction Qwen decisions are opt-in; the normal
     * Qwen path is a one-shot planner that emits a program (see below). */
    cpu_t cpu;
    if (cpu_init(&cpu, models_dir, lancius_cli, qwen_decide, qwen_cmd) != 0) {
        fprintf(stderr, "ERROR: failed to initialize CPU\n");
        return 1;
    }
    cpu.alu.force_cli = alu_cli;
    cpu.alu.single_row = full_batch ? 0 : 1;

    /* Load program */
    instruction_t *instrs = calloc(MAX_PROGRAM_LINES, sizeof(instruction_t));
    if (!instrs) {
        fprintf(stderr, "ERROR: out of memory\n");
        cpu_free(&cpu);
        return 1;
    }

    size_t count = 0;
    int loaded = 0;

    if (load_qwen) {
        if (plan_file) {
            printf("Loading Qwen CU plan from %s\n", plan_file);
            if (load_asm_file(plan_file, instrs, &count) != 0) {
                free(instrs);
                cpu_free(&cpu);
                return 1;
            }
            loaded = 1;
        } else if (problem) {
            char plan_lines[MAX_PROGRAM_LINES][256];
            int plan_n = 0;
            int plan_rc = -1;
            printf("Consulting Qwen CU planner...\n");
            fflush(stdout);

            if (qwen_socket) {
                plan_rc = qwen_socket_plan(qwen_socket, problem, candidate,
                                           verify_family, ensemble,
                                           plan_lines, &plan_n);
            } else {
                char qproblem[4096], qcandidate[4096];
                shell_quote(problem, qproblem, sizeof(qproblem));
                snprintf(qcandidate, sizeof(qcandidate), "%s", "");
                if (candidate) shell_quote(candidate, qcandidate, sizeof(qcandidate));

                char cmd[16384];
                int off = snprintf(cmd, sizeof(cmd), "%s --problem %s",
                                   qwen_cmd ? qwen_cmd : qwen_cu_default, qproblem);
                if (off > 0 && off < (int)sizeof(cmd) && candidate) {
                    off += snprintf(cmd + off, sizeof(cmd) - (size_t)off,
                                    " --candidate %s", qcandidate);
                }
                if (off > 0 && off < (int)sizeof(cmd) && verify_family) {
                    char qfamily[64];
                    shell_quote(verify_family, qfamily, sizeof(qfamily));
                    off += snprintf(cmd + off, sizeof(cmd) - (size_t)off,
                                    " --family %s", qfamily);
                }
                if (off > 0 && off < (int)sizeof(cmd) && ensemble) {
                    off += snprintf(cmd + off, sizeof(cmd) - (size_t)off, " --ensemble");
                }

                plan_rc = capture_plan_lines(cmd, plan_lines, &plan_n);
            }

            if (plan_rc == 0 && plan_n > 0) {
                printf("Qwen CU plan (%d lines):\n", plan_n);
                for (int i = 0; i < plan_n; i++) printf("  | %s\n", plan_lines[i]);
                if (assemble_lines((const char (*)[256])plan_lines, plan_n,
                                   instrs, &count) != 0) {
                    free(instrs);
                    cpu_free(&cpu);
                    return 1;
                }
                loaded = 1;
            }
        } else {
            fprintf(stderr, "ERROR: --load-qwen requires --problem or --plan-file\n");
        }

        if (!loaded) {
            fprintf(stderr, "WARNING: Qwen CU produced no usable plan; "
                            "falling back to a built-in program\n");
        }
    }

    if (!loaded && asm_file) {
        if (load_asm_file(asm_file, instrs, &count) != 0) {
            free(instrs);
            cpu_free(&cpu);
            return 1;
        }
        loaded = 1;
    }

    if (!loaded) {
        const char **prog = sample_programs[prog_idx];
        while (prog[count] != NULL) count++;
        for (size_t i = 0; i < count; i++) {
            int rc = isa_assemble_line(prog[i], &instrs[i]);
            if (rc < 0) {
                fprintf(stderr, "ERROR: failed to assemble line %zu: %s\n", i, prog[i]);
                free(instrs);
                cpu_free(&cpu);
                return 1;
            }
            if (rc == 0) continue;
        }
    }

    /* Override family/clone for VERIFY instructions.
     * With a Qwen plan, --family is only a planner hint, so leave the
     * families the planner chose untouched. */
    int fam_override = (verify_family && !load_qwen) ? isa_family_id(verify_family) : -1;
    if (verify_family && fam_override < 0 && !load_qwen) {
        fprintf(stderr, "ERROR: unknown ALU family '%s'\n", verify_family);
        free(instrs);
        cpu_free(&cpu);
        return 1;
    }
    if (fam_override >= 0) {
        cpu.alu.selected_family = fam_override; /* VERIFY8 uses the selected family */
    }
    if (fam_override >= 0 || verify_clone > 1) {
        for (size_t i = 0; i < count; i++) {
            int changed = 0;
            if (instrs[i].opcode == OP_VERIFY) {
                if (fam_override >= 0) {
                    instrs[i].operand_b = (uint8_t)fam_override;
                    changed = 1;
                }
                if (verify_clone > 1) {
                    instrs[i].imm16 = (int16_t)verify_clone;
                    instrs[i].imm32 = (int32_t)verify_clone;
                    changed = 1;
                }
            } else if (instrs[i].opcode == OP_VERIFY8 && verify_clone > 1) {
                instrs[i].operand_b = (uint8_t)verify_clone;
                changed = 1;
            }

            if (changed) {
                uint8_t enc[8];
                size_t enc_len = isa_encode_instruction(&instrs[i], enc, sizeof(enc));
                free(instrs[i].raw);
                instrs[i].raw = malloc(enc_len);
                if (instrs[i].raw) {
                    memcpy(instrs[i].raw, enc, enc_len);
                    instrs[i].raw_len = enc_len;
                }
                printf("  Override: %s R%d -> %s (clone %d)\n",
                       instrs[i].opcode == OP_VERIFY ? "VERIFY" : "VERIFY8",
                       instrs[i].operand_a,
                       fam_override >= 0 ? isa_family_name(fam_override) : "(program family)",
                       verify_clone);
            }
        }
    }

    if (cpu_load_program(&cpu, instrs, count, "2M2 test program") != 0) {
        fprintf(stderr, "ERROR: failed to load program\n");
        free(instrs);
        cpu_free(&cpu);
        return 1;
    }

    free(instrs);

    /* Load feature vector (accepts 65 f64 values or a full 128x65 batch) */
    double feature_vec[FEAT_DIM];
    double batch[BATCH_SIZE][FEAT_DIM];
    for (int i = 0; i < FEAT_DIM; i++) feature_vec[i] = 0.0;

    if (feature_file) {
        FILE *fp = fopen(feature_file, "rb");
        if (!fp) {
            fprintf(stderr, "ERROR: cannot open feature file %s\n", feature_file);
            cpu_free(&cpu);
            return 1;
        }
        if (fseek(fp, 0, SEEK_END) != 0) {
            fprintf(stderr, "ERROR: cannot seek feature file %s\n", feature_file);
            fclose(fp);
            cpu_free(&cpu);
            return 1;
        }
        long file_size = ftell(fp);
        rewind(fp);

        if (file_size == (long)(BATCH_ELEMS * sizeof(double))) {
            /* Full pre-tiled batch */
            size_t rd = fread(batch, sizeof(double), BATCH_ELEMS, fp);
            fclose(fp);
            if (rd != BATCH_ELEMS) {
                fprintf(stderr, "ERROR: short read on feature file (%zu / %d)\n",
                        rd, BATCH_ELEMS);
                cpu_free(&cpu);
                return 1;
            }
            printf("Loaded full %dx%d feature batch from %s\n",
                   BATCH_SIZE, FEAT_DIM, feature_file);
        } else if (file_size == (long)(FEAT_DIM * sizeof(double))) {
            size_t rd = fread(feature_vec, sizeof(double), FEAT_DIM, fp);
            fclose(fp);
            if (rd != FEAT_DIM) {
                fprintf(stderr, "ERROR: feature file has %zu elements, expected %d\n",
                        rd, FEAT_DIM);
                cpu_free(&cpu);
                return 1;
            }
            for (int row = 0; row < BATCH_SIZE; row++) {
                memcpy(batch[row], feature_vec, FEAT_DIM * sizeof(double));
            }
            printf("Loaded feature vector from %s\n", feature_file);
        } else {
            fclose(fp);
            fprintf(stderr,
                    "ERROR: feature file is %ld bytes; expected %zu (65 f64) or %zu (128x65 f64)\n",
                    file_size, FEAT_DIM * sizeof(double), BATCH_ELEMS * sizeof(double));
            cpu_free(&cpu);
            return 1;
        }
    } else {
        /* Default algebra feature vector */
        feature_vec[50] = 1.0;  /* structural validity */
        feature_vec[57] = 0.0;  /* no wrong steps */
        feature_vec[59] = 1.0;  /* overall row */
        feature_vec[60] = 1.0;  /* final step row */
        feature_vec[61] = 1.0;  /* local step valid */
        int fam_id = verify_family ? isa_family_id(verify_family) : FAM_ALGEBRA;
        if (fam_id < 0) fam_id = FAM_ALGEBRA;
        feature_vec[58] = (double)fam_id; /* family ID */
        for (int row = 0; row < BATCH_SIZE; row++) {
            memcpy(batch[row], feature_vec, FEAT_DIM * sizeof(double));
        }
        printf("Using default feature vector (family: %s)\n",
               verify_family ? verify_family : "algebra");
    }

    mem_write(&cpu.mem, 0x100, (double*)batch);

    printf("\nRunning FDE cycle...\n\n");
    cpu_stats_t stats = cpu_run(&cpu, max_cycles);

    /* Print results */
    printf("\n=================================================================\n");
    printf("  Execution Complete\n");
    printf("=================================================================\n");
    printf("Cycles executed:      %ld\n", stats.total_cycles);
    printf("Instructions:         %ld\n", stats.total_instructions);
    printf("ALU executions:       %ld\n", stats.total_alu_executions);
    printf("Total CPU time:       %.2f ms\n", stats.total_time_ms);
    printf("L1 cache:  hits=%zu misses=%zu\n", stats.l1_hits, stats.l1_misses);
    printf("L2 cache:  hits=%zu misses=%zu\n", stats.l2_hits, stats.l2_misses);

    printf("\nCycle History:\n");
    for (size_t i = 0; i < cpu.cycle_count; i++) {
        const cpu_cycle_t *c = &cpu.cycle_history[i];
        char vbuf[16];
        snprintf(vbuf, sizeof(vbuf), "%+.3f", c->execute_verdict);
        printf("  Cycle %3d: PC=%3d  %-10s verdict=%-7s flags=0x%02x  %.1f ms\n",
               c->cycle_number, c->fetch_pc, c->decode_name,
               c->execute_verdict != 0.0 ? vbuf : "-",
               c->execute_flags, c->total_time_ms);
    }

    printf("\nFinal Register State:\n");
    cpu_dump_state(&cpu);

    cpu_free(&cpu);
    return 0;
}