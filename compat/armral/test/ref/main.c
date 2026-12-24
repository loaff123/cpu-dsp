/* compat_ref [family ...] [fer=N]: run the side-by-side comparison. */
#include "harness.h"

uint64_t h_rs = 0x9e3779b97f4a7c15ull;
static int nfail;

void h_res_init(struct h_res *r, const char *fn, const char *kind)
{
    memset(r, 0, sizeof *r);
    r->fn = fn;
    r->kind = kind;
}

int h_same(struct h_res *r, const void *a, const void *b, size_t n)
{
    r->cases++;
    if (memcmp(a, b, n) == 0) {
        r->ok++;
        return 1;
    }
    return 0;
}

int h_status(struct h_res *r, armral_status a, armral_status b)
{
    if (a != b) {
        snprintf(r->note, sizeof r->note, "status %d vs ref %d", (int)a, (int)b);
        return 0;
    }
    return 1;
}

void h_numeric(struct h_res *r, const double *ours, const double *ref, const double *exact, size_t n,
               double floor)
{
    double eo = 0, er = 0, nx = 0;
    for (size_t i = 0; i < 2 * n; i++) {
        eo += (ours[i] - exact[i]) * (ours[i] - exact[i]);
        er += (ref[i] - exact[i]) * (ref[i] - exact[i]);
        nx += exact[i] * exact[i];
    }
    if (nx == 0)
        nx = 1;
    eo = sqrt(eo / nx);
    er = sqrt(er / nx);
    r->cases++;
    int ok = !(eo != eo) && eo <= (1.25 * er > floor ? 1.25 * er : floor);
    r->ok += ok;
    if (eo > r->worst)
        r->worst = eo;
    double prev = 0;
    if (r->note[0])
        sscanf(r->note, "ref worst %lf", &prev);
    if (er > prev || !r->note[0])
        snprintf(r->note, sizeof r->note, "ref worst %.3g", er > prev ? er : prev);
}

void h_report(struct h_res *r)
{
    int pass = r->ok == r->cases, info = !strncmp(r->note, "informational", 13);
    nfail += !pass && !info;
    if (r->worst != 0)
        printf("%-4s %-52s %-10s %5ld/%-5ld worst %.3g %s\n", pass ? "OK" : info ? "INFO" : "DIFF", r->fn, r->kind,
               r->ok, r->cases, r->worst, r->note);
    else
        printf("%-4s %-52s %-10s %5ld/%-5ld %s\n", pass ? "OK" : info ? "INFO" : "DIFF", r->fn, r->kind, r->ok,
               r->cases, r->note);
    fflush(stdout);
}

int h_failed(void) { return nfail; }

int main(int argc, char **argv)
{
    static const struct { const char *name; void (*fn)(void); } fam[] = {
        {"crc", t_crc}, {"ldpc", t_ldpc}, {"polar", t_polar}, {"turbo", t_turbo},
        {"tbcc", t_tbcc}, {"math", t_math}, {"linalg", t_linalg}, {"svd", t_svd}, {"fir", t_fir}, {"compress", t_compress}, {"fft", t_fft}, {"dct", t_dct}, {"lowphy", t_lowphy},
    };
    int fer = 0, any = 0;
    for (int i = 1; i < argc; i++)
        if (!strncmp(argv[i], "fer=", 4))
            fer = atoi(argv[i] + 4);
    for (size_t f = 0; f < sizeof fam / sizeof fam[0]; f++) {
        int run = 1;
        for (int i = 1; i < argc; i++)
            if (strncmp(argv[i], "fer=", 4)) {
                run = 0;
                any = 1;
            }
        for (int i = 1; i < argc && !run; i++)
            run = !strcmp(argv[i], fam[f].name);
        (void)any;
        if (run)
            fam[f].fn();
    }
    if (fer)
        t_fer(fer);
    printf("%d function(s) differ\n", nfail);
    return nfail != 0;
}
