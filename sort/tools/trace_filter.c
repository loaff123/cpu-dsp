/* Host helper for tools/mca_trace.py: reads a qemu-aarch64 exec log
 * (-one-insn-per-tb -d exec,nochain) from stdin, keeps the instructions
 * executed between the first call of trace_begin and the next call of
 * trace_end, and reports
 *   - the dynamic instruction count,
 *   - mispredictions of a gshare predictor (16-bit global history, 64K
 *     2-bit counters) over the conditional branches listed in condfile,
 *   - a sample of the instruction stream: chunks of CHUNK consecutive
 *     instructions, every s-th chunk, s doubling whenever more than
 *     MAXKEEP chunks are kept (so memory stays bounded for any length).
 * usage: trace_filter begin_hex end_hex condfile outfile
 * outfile: one line "count mispredicts conds stride", then per kept
 * chunk a line "chunk i" followed by its PCs in hex. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHUNK 6000
#define MAXKEEP 48

static uint64_t *conds;
static size_t ncond;

static int cmpu(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int is_cond(uint64_t pc)
{
    size_t lo = 0, hi = ncond;
    while (lo < hi) {
        size_t m = (lo + hi) / 2;
        if (conds[m] < pc)
            lo = m + 1;
        else
            hi = m;
    }
    return lo < ncond && conds[lo] == pc;
}

int main(int argc, char **argv)
{
    if (argc != 5)
        return 2;
    uint64_t beg = strtoull(argv[1], 0, 16), end = strtoull(argv[2], 0, 16);
    FILE *cf = fopen(argv[3], "r");
    size_t cap = 1024;
    conds = malloc(cap * 8);
    char line[512];
    while (cf && fgets(line, sizeof line, cf)) {
        if (ncond == cap)
            conds = realloc(conds, (cap *= 2) * 8);
        conds[ncond++] = strtoull(line, 0, 16);
    }
    if (cf)
        fclose(cf);
    qsort(conds, ncond, 8, cmpu);
    static uint8_t ctr[1 << 16];
    memset(ctr, 1, sizeof ctr);
    uint32_t hist = 0;
    uint32_t *keep = malloc((size_t)(MAXKEEP + 1) * CHUNK * 4);
    uint64_t *keepid = malloc((MAXKEEP + 1) * 8);
    uint64_t base = 0;
    int nkeep = 0;
    uint64_t stride = 1, count = 0, mis = 0, nc = 0, prev = 0;
    int on = 0, prevcond = 0;
    while (fgets(line, sizeof line, stdin)) {
        if (strncmp(line, "Trace", 5))
            continue;
        char *p = strchr(line, '[');
        if (!p)
            continue;
        p = strchr(p, '/');
        if (!p)
            continue;
        uint64_t pc = strtoull(p + 1, 0, 16);
        if (!on) {
            if (pc == beg)
                on = 1;
            continue;
        }
        if (pc == end)
            break;
        if (!base)
            base = pc & ~0xffffffffull;
        if (prevcond) {
            int taken = pc != prev + 4;
            uint32_t ix = (uint32_t)((prev >> 2) ^ hist) & 0xffff;
            int pred = ctr[ix] >= 2;
            mis += pred != taken;
            nc++;
            if (taken && ctr[ix] < 3)
                ctr[ix]++;
            if (!taken && ctr[ix] > 0)
                ctr[ix]--;
            hist = ((hist << 1) | (uint32_t)taken) & 0xffff;
        }
        prevcond = is_cond(pc);
        prev = pc;
        uint64_t ch = count / CHUNK;
        if (ch % stride == 0) {
            if (count % CHUNK == 0) {
                if (nkeep == MAXKEEP) {   /* keep every other chunk, double the stride */
                    int w = 0;
                    for (int i = 0; i < nkeep; i++)
                        if (keepid[i] % (2 * stride) == 0) {
                            memmove(keep + (size_t)w * CHUNK, keep + (size_t)i * CHUNK, CHUNK * 4);
                            keepid[w++] = keepid[i];
                        }
                    nkeep = w;
                    stride *= 2;
                }
                if (ch % stride == 0)
                    keepid[nkeep++] = ch;
            }
            if (nkeep && keepid[nkeep - 1] == ch)
                keep[(size_t)(nkeep - 1) * CHUNK + count % CHUNK] = (uint32_t)(pc - base);
        }
        count++;
    }
    FILE *o = fopen(argv[4], "w");
    fprintf(o, "%llu %llu %llu %llu %llx\n", (unsigned long long)count, (unsigned long long)mis,
            (unsigned long long)nc, (unsigned long long)stride, (unsigned long long)base);
    for (int i = 0; i < nkeep; i++) {
        uint64_t len = keepid[i] == count / CHUNK ? count % CHUNK : CHUNK;
        if (!len)
            continue;
        fprintf(o, "chunk %llu %llu\n", (unsigned long long)keepid[i], (unsigned long long)len);
        for (uint64_t j = 0; j < len; j++)
            fprintf(o, "%x\n", keep[(size_t)i * CHUNK + j]);
    }
    fclose(o);
    /* drain stdin so qemu does not block */
    while (fgets(line, sizeof line, stdin))
        ;
    return 0;
}
