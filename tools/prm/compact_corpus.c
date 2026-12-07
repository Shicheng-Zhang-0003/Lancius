/*
 * compact_corpus: I6/I7-format corpus (FEAT=65 sparse rows) ->
 * compact corpus (FEAT=8) keeping only the informative predicate
 * coordinates {50,53,55,57,59,60,61,58} (in that order).
 *
 * The sparse schema carries exactly eight non-constant coordinates;
 * the other 57 are raw-zero (post-normalization constants). Models
 * retrained on compact rows pay an 8-wide first layer instead of
 * 65-wide. Labels, splits, and group files are copied unchanged;
 * mu_sd.txt is filtered to the kept coordinates.
 *
 * Usage: compact_corpus <in_dir> <out_dir>
 *   If <in_dir> contains per-family subdirectories with corpus.hdr
 *   (I7 combined layout), each is converted and the root hdr/mu_sd
 *   are rewritten. Otherwise <in_dir> itself is treated as one
 *   corpus directory.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/stat.h>
#include <sys/types.h>

static const int KEEP[8] = {50, 53, 55, 57, 59, 60, 61, 58};
#define FEAT_IN 65
#define FEAT_OUT 8

static void mkdir_p(const char* path) {
    char tmp[8192];
    size_t len = strlen(path);
    if (len >= sizeof tmp) len = sizeof tmp - 1;
    memcpy(tmp, path, len); tmp[len] = '\0';
    while (len > 1 && tmp[len-1] == '/') tmp[--len] = '\0';
    for (size_t i = 1; i <= len; i++) {
        if (tmp[i] == '/' || tmp[i] == '\0') {
            char save = tmp[i]; tmp[i] = '\0';
            mkdir(tmp, 0777);
            tmp[i] = save;
        }
    }
}

static int file_exists(const char* path) {
    struct stat st;
    return stat(path, &st) == 0;
}

/* Rewrite <in>/corpus.hdr to <out>/corpus.hdr with FEAT replaced. */
static int convert_hdr(const char* in_dir, const char* out_dir) {
    char ip[8192], op[8192];
    snprintf(ip, sizeof(ip), "%s/corpus.hdr", in_dir);
    snprintf(op, sizeof(op), "%s/corpus.hdr", out_dir);
    FILE* fi = fopen(ip, "rb");
    if (!fi) return -1;
    FILE* fo = fopen(op, "wb");
    if (!fo) { fclose(fi); return -1; }
    char line[8192];
    int saw_feat = 0;
    while (fgets(line, sizeof(line), fi)) {
        if (strncmp(line, "FEAT", 4) == 0 && (line[4] == ' ' || line[4] == '\t')) {
            fprintf(fo, "FEAT %d\n", FEAT_OUT);
            saw_feat = 1;
        } else {
            fputs(line, fo);
        }
    }
    fclose(fi);
    if (fclose(fo) != 0) return -1;
    return saw_feat ? 0 : -1;
}

static int copy_file(const char* ip, const char* op) {
    FILE* fi = fopen(ip, "rb");
    if (!fi) return -1;
    FILE* fo = fopen(op, "wb");
    if (!fo) { fclose(fi); return -1; }
    char buf[1 << 20];
    size_t n;
    int rc = 0;
    while ((n = fread(buf, 1, sizeof(buf), fi)) > 0)
        if (fwrite(buf, 1, n, fo) != n) { rc = -1; break; }
    fclose(fi);
    if (fclose(fo) != 0) rc = -1;
    return rc;
}

static int convert_split(const char* in_dir, const char* out_dir, const char* split) {
    char ip[8192], op[8192];
    double row[FEAT_IN];
    snprintf(ip, sizeof(ip), "%s/%s.X.bin", in_dir, split);
    snprintf(op, sizeof(op), "%s/%s.X.bin", out_dir, split);
    FILE* fi = fopen(ip, "rb");
    if (!fi) {
        if (!file_exists(ip)) return 0; /* absent split: skip */
        return -1;
    }
    FILE* fo = fopen(op, "wb");
    if (!fo) { fclose(fi); return -1; }
    int rc = 0;
    size_t nrows = 0;
    while (fread(row, sizeof(double), FEAT_IN, fi) == FEAT_IN) {
        double out[FEAT_OUT];
        for (int k = 0; k < FEAT_OUT; k++) out[k] = row[KEEP[k]];
        if (fwrite(out, sizeof(double), FEAT_OUT, fo) != FEAT_OUT) { rc = -1; break; }
        nrows++;
    }
    if (ferror(fi)) rc = -1;
    fclose(fi);
    if (fclose(fo) != 0) rc = -1;
    if (rc != 0) return -1;
    const char* kinds[3] = {"L", "S", "A"};
    for (int k = 0; k < 3; k++) {
        snprintf(ip, sizeof(ip), "%s/%s.%s.bin", in_dir, split, kinds[k]);
        snprintf(op, sizeof(op), "%s/%s.%s.bin", out_dir, split, kinds[k]);
        if (file_exists(ip) && copy_file(ip, op) != 0) return -1;
    }
    printf("  %s/%s: %zu rows -> FEAT=%d\n", out_dir, split, nrows, FEAT_OUT);
    return 0;
}

static int convert_one(const char* in_dir, const char* out_dir) {
    mkdir_p(out_dir);
    if (convert_hdr(in_dir, out_dir) != 0) {
        fprintf(stderr, "convert %s: bad/missing corpus.hdr\n", in_dir);
        return -1;
    }
    const char* splits[3] = {"train", "val", "test"};
    for (int i = 0; i < 3; i++)
        if (convert_split(in_dir, out_dir, splits[i]) != 0) {
            fprintf(stderr, "convert %s: split %s failed\n", in_dir, splits[i]);
            return -1;
        }
    return 0;
}

/* Filter mu_sd.txt (one value per MU/SD line) to kept coordinates. */
static int convert_musd(const char* in_dir, const char* out_dir) {
    char ip[8192], op[8192];
    snprintf(ip, sizeof(ip), "%s/mu_sd.txt", in_dir);
    snprintf(op, sizeof(op), "%s/mu_sd.txt", out_dir);
    if (!file_exists(ip)) return 0;
    FILE* fi = fopen(ip, "rb");
    if (!fi) return -1;
    FILE* fo = fopen(op, "wb");
    if (!fo) { fclose(fi); return -1; }
    char line[8192];
    int idx = -1, rc = 0;
    while (fgets(line, sizeof(line), fi)) {
        if (strncmp(line, "MU", 2) == 0 || strncmp(line, "SD", 2) == 0) {
            if (strncmp(line, "MU", 2) == 0 && idx >= 64) idx = -1;
            idx++;
            int keep = 0;
            for (int k = 0; k < FEAT_OUT; k++) if (KEEP[k] == idx) keep = 1;
            if (keep) fputs(line, fo);
        } else {
            fputs(line, fo);
        }
    }
    fclose(fi);
    if (fclose(fo) != 0) rc = -1;
    return rc;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <in_dir> <out_dir>\n", argv[0]);
        return 2;
    }
    const char* in_dir = argv[1];
    const char* out_dir = argv[2];
    if (strlen(in_dir) > 4000 || strlen(out_dir) > 4000) {
        fprintf(stderr, "paths too long\n");
        return 2;
    }
    static const char* FAMS[8] = {"algebra", "calculus", "linear_algebra",
                                  "number_theory", "probability", "combinatorics",
                                  "geometry", "logic"};
    char probe[8192];
    int combined = 0;
    for (int i = 0; i < 8; i++) {
        snprintf(probe, sizeof(probe), "%s/%s/corpus.hdr", in_dir, FAMS[i]);
        if (file_exists(probe)) combined = 1;
    }
    mkdir_p(out_dir);
    if (!combined) {
        if (convert_one(in_dir, out_dir) != 0) return 1;
        if (convert_musd(in_dir, out_dir) != 0) return 1;
        printf("compact_corpus: %s -> %s (FEAT %d->%d)\n", in_dir, out_dir, FEAT_IN, FEAT_OUT);
        return 0;
    }
    /* combined layout: per-family conversion + root hdr/mu_sd */
    int any = 0;
    for (int i = 0; i < 8; i++) {
        char idir[8192], odir[8192], hprobe[8192];
        snprintf(idir, sizeof(idir), "%s/%s", in_dir, FAMS[i]);
        snprintf(odir, sizeof(odir), "%s/%s", out_dir, FAMS[i]);
        snprintf(hprobe, sizeof(hprobe), "%s/corpus.hdr", idir);
        if (!file_exists(hprobe)) continue;
        if (convert_one(idir, odir) != 0) return 1;
        if (convert_musd(idir, odir) != 0) return 1;
        any = 1;
    }
    if (!any) { fprintf(stderr, "no family corpora found under %s\n", in_dir); return 1; }
    snprintf(probe, sizeof(probe), "%s/corpus.hdr", in_dir);
    if (file_exists(probe) && convert_hdr(in_dir, out_dir) != 0) return 1;
    if (convert_musd(in_dir, out_dir) != 0) return 1;
    printf("compact_corpus: %s -> %s (FEAT %d->%d)\n", in_dir, out_dir, FEAT_IN, FEAT_OUT);
    return 0;
}
