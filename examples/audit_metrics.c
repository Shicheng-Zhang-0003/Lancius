/*
 * audit_metrics: the metrics recorder and the TensorBoard event writer.
 *
 * 1. recorder semantics (last write wins, lookup, count, step)
 * 2. JSONL line format
 * 3. CRC32C against the published Castagnoli check value
 * 4. TFRecord round-trip: the audit parses the written file independently
 *    (length, CRCs, protobuf Event fields) and recovers tag/step/value
 * 5. corruption detection: a flipped payload byte fails the CRC
 *
 * Exit 0 iff every check passes.
 */
#include <lancius.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int g_checks = 0;
static int g_fails = 0;

static void check(int cond, const char* what) {
    g_checks++;
    if (!cond) { g_fails++; printf("  FAIL: %s\n", what); }
}

/* Independent reader: validates the framing and decodes the Event subset. */
typedef struct { double wall_time; long step; size_t n_values; char tags[8][64]; double vals[8]; } parsed_event;

static int read_tfrecords(const char* path, parsed_event* out, size_t max_out, size_t* n_out, int* bad_crc) {
    *bad_crc = 0;
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    size_t n = 0;
    for (;;) {
        uint64_t len = 0;
        uint32_t lcrc = 0;
        if (fread(&len, 8, 1, f) != 1) break;
        if (fread(&lcrc, 4, 1, f) != 1) { fclose(f); return -1; }
        if (lcrc != lancius_tfrecord_mask(lancius_crc32c(&len, 8))) *bad_crc = 1;
        if (len > (1u << 20)) { fclose(f); return -1; }
        unsigned char* payload = (unsigned char*)malloc(len ? len : 1);
        uint32_t pcrc = 0;
        if (!payload || fread(payload, 1, len, f) != len || fread(&pcrc, 4, 1, f) != 1) { free(payload); fclose(f); return -1; }
        if (pcrc != lancius_tfrecord_mask(lancius_crc32c(payload, len))) *bad_crc = 1;

        if (n < max_out) {
            parsed_event* e = &out[n];
            memset(e, 0, sizeof(*e));
            /* Minimal protobuf walk: field 1 fixed64 (wall), 2 varint (step),
             * 5 length-delimited (summary). */
            size_t at = 0;
            while (at < len) {
                uint64_t key = 0;
                int shift = 0;
                while (at < len) { unsigned char c = payload[at++]; key |= (uint64_t)(c & 0x7F) << shift; shift += 7; if (!(c & 0x80)) break; }
                uint32_t field = (uint32_t)(key >> 3);
                uint32_t wire = (uint32_t)(key & 7);
                if (wire == 1) {
                    uint64_t v = 0;
                    if (at + 8 > len) break;
                    memcpy(&v, payload + at, 8); at += 8;
                    if (field == 1) memcpy(&e->wall_time, &v, 8);
                } else if (wire == 0) {
                    uint64_t v = 0; int sh = 0;
                    while (at < len) { unsigned char c = payload[at++]; v |= (uint64_t)(c & 0x7F) << sh; sh += 7; if (!(c & 0x80)) break; }
                    if (field == 2) e->step = (long)v;
                } else if (wire == 2) {
                    uint64_t l = 0; int sh = 0;
                    while (at < len) { unsigned char c = payload[at++]; l |= (uint64_t)(c & 0x7F) << sh; sh += 7; if (!(c & 0x80)) break; }
                    if (at + l > len) break;
                    if (field == 5) {
                        /* summary: repeated Value (field 1) */
                        const unsigned char* sp = payload + at;
                        size_t sl = l, sat = 0;
                        while (sat < sl) {
                            uint64_t k2 = 0; int sh2 = 0;
                            while (sat < sl) { unsigned char c = sp[sat++]; k2 |= (uint64_t)(c & 0x7F) << sh2; sh2 += 7; if (!(c & 0x80)) break; }
                            uint64_t l2 = 0; sh2 = 0;
                            while (sat < sl) { unsigned char c = sp[sat++]; l2 |= (uint64_t)(c & 0x7F) << sh2; sh2 += 7; if (!(c & 0x80)) break; }
                            if (sat + l2 > sl) break;
                            const unsigned char* vp = sp + sat;
                            size_t vl = l2, vat = 0;
                            char tag[64] = {0};
                            double val = 0.0;
                            while (vat < vl) {
                                uint64_t k3 = 0; int sh3 = 0;
                                while (vat < vl) { unsigned char c = vp[vat++]; k3 |= (uint64_t)(c & 0x7F) << sh3; sh3 += 7; if (!(c & 0x80)) break; }
                                uint32_t f3 = (uint32_t)(k3 >> 3), w3 = (uint32_t)(k3 & 7);
                                if (w3 == 2) {
                                    uint64_t l3 = 0; sh3 = 0;
                                    while (vat < vl) { unsigned char c = vp[vat++]; l3 |= (uint64_t)(c & 0x7F) << sh3; sh3 += 7; if (!(c & 0x80)) break; }
                                    if (f3 == 1 && l3 < sizeof(tag)) { memcpy(tag, vp + vat, l3); tag[l3] = 0; }
                                    vat += l3;
                                } else if (w3 == 5) {
                                    uint32_t bits = 0;
                                    memcpy(&bits, vp + vat, 4); vat += 4;
                                    if (f3 == 2) { float fv; memcpy(&fv, &bits, 4); val = (double)fv; }
                                } else break;
                            }
                            if (e->n_values < 8) {
                                snprintf(e->tags[e->n_values], sizeof(e->tags[0]), "%s", tag);
                                e->vals[e->n_values] = val;
                                e->n_values++;
                            }
                            sat += l2;
                        }
                    }
                    at += l;
                } else break;
            }
        }
        free(payload);
        n++;
    }
    fclose(f);
    *n_out = n;
    return 0;
}

int main(void) {
    printf("================================================================\n");
    printf("  Lancius metrics audit\n");
    printf("================================================================\n");

    lancius_metrics* m = lancius_metrics_create();
    check(m != NULL, "recorder creates");
    if (!m) return 1;

    check(lancius_metrics_scalar(m, "train/loss", 0.5) == 0, "scalar recorded");
    check(lancius_metrics_scalar(m, "train/loss", 0.25) == 0, "scalar overwritten");
    check(lancius_metrics_scalar(m, "eval/acc", 0.9) == 0, "second scalar recorded");
    check(lancius_metrics_count(m) == 2, "one entry per tag");
    int found = 0;
    check(fabs(lancius_metrics_value(m, "train/loss", &found) - 0.25) < 1e-15 && found,
          "the last write wins");
    check(lancius_metrics_value(m, "nope", &found) == 0.0 && !found, "unknown tag is not found");
    lancius_clear_error();
    check(lancius_metrics_scalar(m, "", 1.0) != 0, "empty tag rejected");
    lancius_clear_error();
    check(lancius_metrics_scalar(m, "x", NAN) != 0, "NaN value rejected");
    lancius_metrics_set_step(m, 7);
    check(lancius_metrics_step(m) == 7, "step set");

    /* JSONL */
    {
        FILE* f = tmpfile();
        check(f != NULL, "jsonl stream opens");
        if (f) {
            check(lancius_metrics_write_jsonl(m, f) == 0, "jsonl written");
            rewind(f);
            char buf[512];
            size_t n = fread(buf, 1, sizeof(buf) - 1, f);
            buf[n] = 0;
            check(strstr(buf, "\"step\":7") && strstr(buf, "\"train/loss\":0.25") &&
                  strstr(buf, "\"eval/acc\":0.9") && buf[n - 1] == '\n', "jsonl line content");
            fclose(f);
        }
    }

    /* CRC32C: the standard check value for "123456789" is 0xE3069283. */
    check(lancius_crc32c("123456789", 9) == 0xE3069283u, "CRC32C passes the standard check value");
    check(lancius_crc32c("", 0) == 0, "CRC32C of empty is 0");
    {
        uint32_t c = lancius_crc32c("abc", 3);
        uint32_t mask = lancius_tfrecord_mask(c);
        check(mask == ((c >> 15) | (c << 17)) + 0xa282ead8u, "TFRecord mask formula");
    }

    /* TensorBoard event round-trip. */
    {
        const char* path = "/tmp/audit_metrics_events.tfevents";
        remove(path);
        check(lancius_metrics_write_tb(m, path) == 0, "tb event written");
        lancius_metrics_set_step(m, 8);
        check(lancius_metrics_scalar(m, "train/loss", 0.125) == 0, "value updated");
        check(lancius_metrics_write_tb(m, path) == 0, "second tb event appended");

        parsed_event evs[8];
        size_t nev = 0;
        int bad = 0;
        check(read_tfrecords(path, evs, 8, &nev, &bad) == 0, "events parse");
        check(!bad, "all CRCs validate");
        check(nev == 3, "preamble + two events");
        if (nev == 3) {
            check(evs[1].step == 7 && evs[2].step == 8, "steps round-trip");
            check(evs[2].n_values == 2, "both tags in the second event");
            int saw_loss = 0, saw_acc = 0;
            for (size_t i = 0; i < evs[2].n_values; i++) {
                if (strcmp(evs[2].tags[i], "train/loss") == 0 && fabs(evs[2].vals[i] - 0.125) < 1e-7) saw_loss = 1;
                if (strcmp(evs[2].tags[i], "eval/acc") == 0 && fabs(evs[2].vals[i] - 0.9) < 1e-7) saw_acc = 1;
            }
            check(saw_loss && saw_acc, "tag/value pairs round-trip");
            check(evs[1].wall_time > 1e9, "wall time is a realtime clock");
        }

        /* Corrupt one payload byte: the CRC must catch it. */
        {
            FILE* f = fopen(path, "r+b");
            if (f) {
                fseek(f, 8 + 4 + 3, SEEK_SET); /* inside the first payload */
                unsigned char c = 0;
                if (fread(&c, 1, 1, f) == 1) {
                    c ^= 0xFF;
                    fseek(f, -1, SEEK_CUR);
                    fwrite(&c, 1, 1, f);
                }
                fclose(f);
            }
            int bad2 = 0;
            size_t nev2 = 0;
            check(read_tfrecords(path, evs, 8, &nev2, &bad2) == 0, "corrupted file still parses");
            check(bad2, "the CRC detects the corruption");
        }
        remove(path);
    }

    lancius_metrics_destroy(m);

    printf("================================================================\n");
    printf("  METRICS AUDIT COMPLETE: %d checks, %d failures\n", g_checks, g_fails);
    printf("================================================================\n");
    return g_fails == 0 ? 0 : 1;
}
