/* FFT: numeric against a double DFT, every supported type combination,
 * 1-D and 2-D, lengths including primes and Bluestein sizes. */
#include "harness.h"

typedef struct { double re, im; } cd;

/* double DFT of n0 x n1 (rows of n1), direction dir */
static void ddft2(int n0, int n1, int dir, const cd *x, cd *y)
{
    static cd t[1 << 16];
    for (int r = 0; r < n0; r++)
        for (int k = 0; k < n1; k++) {
            double sr = 0, si = 0;
            for (int j = 0; j < n1; j++) {
                double a = dir * 2 * M_PI * (double)((int64_t)j * k % n1) / n1;
                cd v = x[r * n1 + j];
                sr += v.re * cos(a) - v.im * sin(a);
                si += v.re * sin(a) + v.im * cos(a);
            }
            t[r * n1 + k] = (cd){sr, si};
        }
    for (int c = 0; c < n1; c++)
        for (int k = 0; k < n0; k++) {
            double sr = 0, si = 0;
            for (int j = 0; j < n0; j++) {
                double a = dir * 2 * M_PI * (double)((int64_t)j * k % n0) / n0;
                cd v = t[j * n1 + c];
                sr += v.re * cos(a) - v.im * sin(a);
                si += v.re * sin(a) + v.im * cos(a);
            }
            y[k * n1 + c] = (cd){sr, si};
        }
}

static const int lens[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 25, 32, 48, 60, 64, 67, 96, 100,
                           127, 128, 144, 192, 243, 256, 273, 300, 384, 512, 600, 972, 1024, 1200, 1536, 2048};
static const int plens[] = {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048};

static double scale_of(armral_fft_io_type t)
{
    switch (t) {
    case ARMRAL_FFT_IO_R_Q0_7: return 128;
    case ARMRAL_FFT_IO_R_UQ0_8: return 256;
    case ARMRAL_FFT_IO_R_Q0_15: case ARMRAL_FFT_IO_C_S16: return 32768;
    case ARMRAL_FFT_IO_R_UQ0_16: return 65536;
    case ARMRAL_FFT_IO_R_Q0_31: return 2147483648.0;
    case ARMRAL_FFT_IO_R_UQ0_32: return 4294967296.0;
    default: return 1;
    }
}
static int esize(armral_fft_io_type t)
{
    switch (t) {
    case ARMRAL_FFT_IO_R_Q0_7: case ARMRAL_FFT_IO_R_UQ0_8: return 1;
    case ARMRAL_FFT_IO_R_F16: case ARMRAL_FFT_IO_R_Q0_15: case ARMRAL_FFT_IO_R_UQ0_16: return 2;
    case ARMRAL_FFT_IO_C_F16: case ARMRAL_FFT_IO_C_S16: case ARMRAL_FFT_IO_R_F32:
    case ARMRAL_FFT_IO_R_Q0_31: case ARMRAL_FFT_IO_R_UQ0_32: return 4;
    default: return 8;
    }
}
static int isreal(armral_fft_io_type t) { return t <= ARMRAL_FFT_IO_R_UQ0_32; }
static int isunsigned(armral_fft_io_type t)
{
    return t == ARMRAL_FFT_IO_R_UQ0_8 || t == ARMRAL_FFT_IO_R_UQ0_16 || t == ARMRAL_FFT_IO_R_UQ0_32;
}
/* read element i of type t as double (value, not scaled back) */
static cd rd(armral_fft_io_type t, const void *p, size_t i)
{
    switch (t) {
    case ARMRAL_FFT_IO_R_F16: return (cd){(double)((const armral_half *)p)[i], 0};
    case ARMRAL_FFT_IO_R_F32: return (cd){((const float *)p)[i], 0};
    case ARMRAL_FFT_IO_R_Q0_7: return (cd){((const int8_t *)p)[i] / 128.0, 0};
    case ARMRAL_FFT_IO_R_UQ0_8: return (cd){((const uint8_t *)p)[i] / 256.0, 0};
    case ARMRAL_FFT_IO_R_Q0_15: return (cd){((const int16_t *)p)[i] / 32768.0, 0};
    case ARMRAL_FFT_IO_R_UQ0_16: return (cd){((const uint16_t *)p)[i] / 65536.0, 0};
    case ARMRAL_FFT_IO_R_Q0_31: return (cd){((const int32_t *)p)[i] / 2147483648.0, 0};
    case ARMRAL_FFT_IO_R_UQ0_32: return (cd){((const uint32_t *)p)[i] / 4294967296.0, 0};
    case ARMRAL_FFT_IO_C_F16: return (cd){(double)((const armral_half *)p)[2 * i], (double)((const armral_half *)p)[2 * i + 1]};
    case ARMRAL_FFT_IO_C_F32: return (cd){((const float *)p)[2 * i], ((const float *)p)[2 * i + 1]};
    case ARMRAL_FFT_IO_C_S16: return (cd){((const int16_t *)p)[2 * i] / 32768.0, ((const int16_t *)p)[2 * i + 1] / 32768.0};
    default: return (cd){0, 0};
    }
}
static void wr(armral_fft_io_type t, void *p, size_t i, cd v)
{
    double s = scale_of(t);
    switch (t) {
    case ARMRAL_FFT_IO_R_F16: ((armral_half *)p)[i] = (armral_half)v.re; break;
    case ARMRAL_FFT_IO_R_F32: ((float *)p)[i] = (float)v.re; break;
    case ARMRAL_FFT_IO_R_Q0_7: ((int8_t *)p)[i] = (int8_t)fmax(-128, fmin(127, v.re * s)); break;
    case ARMRAL_FFT_IO_R_UQ0_8: ((uint8_t *)p)[i] = (uint8_t)fmax(0, fmin(255, v.re * s)); break;
    case ARMRAL_FFT_IO_R_Q0_15: ((int16_t *)p)[i] = (int16_t)fmax(-32768, fmin(32767, v.re * s)); break;
    case ARMRAL_FFT_IO_R_UQ0_16: ((uint16_t *)p)[i] = (uint16_t)fmax(0, fmin(65535, v.re * s)); break;
    case ARMRAL_FFT_IO_R_Q0_31: ((int32_t *)p)[i] = (int32_t)fmax(-2147483648.0, fmin(2147483647.0, v.re * s)); break;
    case ARMRAL_FFT_IO_R_UQ0_32: ((uint32_t *)p)[i] = (uint32_t)fmax(0, fmin(4294967295.0, v.re * s)); break;
    case ARMRAL_FFT_IO_C_F16: ((armral_half *)p)[2 * i] = (armral_half)v.re; ((armral_half *)p)[2 * i + 1] = (armral_half)v.im; break;
    case ARMRAL_FFT_IO_C_F32: ((float *)p)[2 * i] = (float)v.re; ((float *)p)[2 * i + 1] = (float)v.im; break;
    case ARMRAL_FFT_IO_C_S16:
        ((int16_t *)p)[2 * i] = (int16_t)fmax(-32768, fmin(32767, v.re * s));
        ((int16_t *)p)[2 * i + 1] = (int16_t)fmax(-32768, fmin(32767, v.im * s));
        break;
    default: break;
    }
}

struct combo { int dir; armral_fft_io_type i; armral_fft_compute_type c; armral_fft_io_type o; const char *name; };

static void run(const struct combo *cb, struct h_res *r, int n0, int n1, int twod)
{
    static cd xin[1 << 16], ex[1 << 16];
    static double d1[1 << 17], d2[1 << 17], dx[1 << 17];
    static uint8_t X[8 << 16], Y1[8 << 16], Y2[8 << 16];
    const int swap = twod && cb->i >= ARMRAL_FFT_IO_C_F16 && cb->o >= ARMRAL_FFT_IO_C_F16;   /* c2c: n0 contiguous */
    const int nl = twod ? (swap ? n0 : n1) : n0, nr = twod ? (swap ? n1 : n0) : 1, nh = nl / 2 + 1;
    const int n = nl * nr;
    const int fixed = cb->c == ARMRAL_FFT_COMPUTE_Q0_7 || cb->c == ARMRAL_FFT_COMPUTE_Q0_15;
    /* amplitude so that integer outputs do not saturate */
    double amp = 0.5;
    if (cb->o == ARMRAL_FFT_IO_C_S16 || (isreal(cb->o) && !fixed && cb->o != ARMRAL_FFT_IO_R_F32 && cb->o != ARMRAL_FFT_IO_R_F16))
        amp = 0.5 / sqrt((double)n) / 3;
    if (isunsigned(cb->o))
        amp *= 0.5;
    if (!isreal(cb->i) && isreal(cb->o) && !fixed && cb->o != ARMRAL_FFT_IO_R_F32 && cb->o != ARMRAL_FFT_IO_R_F16)
        amp = 0.25 / n;                  /* the unnormalised inverse multiplies by n */
    if (!isreal(cb->i) && isreal(cb->o)) {
        /* Hermitian input: build from a real signal's spectrum */
        static cd sig[1 << 16];
        for (int k = 0; k < n; k++) sig[k] = (cd){h_gauss() * amp / (fixed ? 1 : 1) + (isunsigned(cb->o) ? 2 * amp : 0), 0};
        ddft2(nr, nl, -1, sig, ex);
        for (int a = 0; a < nr; a++)
            for (int b = 0; b < nh; b++) wr(cb->i, X, (size_t)a * nh + b, ex[a * nl + b]);
        /* reference from the quantised input */
        for (int a = 0; a < nr; a++)
            for (int b = 0; b < nl; b++) {
                cd v = b < nh ? rd(cb->i, X, (size_t)a * nh + b) : rd(cb->i, X, (size_t)((nr - a) % nr) * nh + (nl - b));
                if (b >= nh) v.im = -v.im;
                xin[a * nl + b] = v;
            }
    } else {
        for (int k = 0; k < n; k++) {
            cd v = {h_gauss() * amp, isreal(cb->i) ? 0 : h_gauss() * amp};
            if (isunsigned(cb->i)) v.re = fabs(v.re) + 0.1;
            wr(cb->i, X, k, v);
            xin[k] = rd(cb->i, X, k);
        }
    }
    ddft2(nr, nl, cb->dir, xin, ex);
    if (fixed)
        for (int k = 0; k < n; k++) { ex[k].re /= n; ex[k].im /= n; }
    armral_fft_plan_t *p1 = NULL, *p2 = NULL;
    armral_status s1 = twod ? armral_fft_create_2d_plan(&p1, n0, n1, cb->dir, cb->i, cb->c, cb->o)
                            : armral_fft_create_plan(&p1, n0, cb->dir, cb->i, cb->c, cb->o);
    armral_status s2 = twod ? ref_armral_fft_create_2d_plan(&p2, n0, n1, cb->dir, cb->i, cb->c, cb->o)
                            : ref_armral_fft_create_plan(&p2, n0, cb->dir, cb->i, cb->c, cb->o);
    int ref_f16 = s2 == ARMRAL_FP16_NOT_ENABLED && s1 == ARMRAL_SUCCESS;
    if (ref_f16) {                       /* this ArmRAL build has no FP16 FFT: check ours alone */
        armral_fft_execute(p1, X, Y1);
        armral_fft_destroy_plan(&p1);
    } else if (!h_status(r, s1, s2) || s1) { r->cases++; r->ok += s1 == s2; if (p1) armral_fft_destroy_plan(&p1); if (p2) ref_armral_fft_destroy_plan(&p2); return; }
    if (!ref_f16) {
        armral_fft_execute(p1, X, Y1);
        ref_armral_fft_execute(p2, X, Y2);
        armral_fft_destroy_plan(&p1);
        ref_armral_fft_destroy_plan(&p2);
    }
    int no = isreal(cb->o) ? n : isreal(cb->i) ? nr * nh : n;
    for (int k = 0; k < no; k++) {
        int a = isreal(cb->i) ? k / nh : k / nl, b = isreal(cb->i) ? k % nh : k % nl;
        cd e = ex[a * nl + b], o1 = rd(cb->o, Y1, k), o2 = rd(cb->o, Y2, k);
        if (cb->o == ARMRAL_FFT_IO_C_S16 || (isreal(cb->o) && cb->o != ARMRAL_FFT_IO_R_F32 && cb->o != ARMRAL_FFT_IO_R_F16))
            ; /* integer: value read back */
        dx[2 * k] = e.re; dx[2 * k + 1] = isreal(cb->o) ? 0 : e.im;
        if (ref_f16) o2 = (cd){dx[2 * k], dx[2 * k + 1]};
        d1[2 * k] = o1.re; d1[2 * k + 1] = o1.im; d2[2 * k] = o2.re; d2[2 * k + 1] = o2.im;
    }
    double fl = 2e-6;
    if (cb->c == ARMRAL_FFT_COMPUTE_F16 || cb->i == ARMRAL_FFT_IO_C_F16 || cb->o == ARMRAL_FFT_IO_R_F16) fl = 3e-3;
    if (cb->o == ARMRAL_FFT_IO_C_S16 || cb->o == ARMRAL_FFT_IO_R_Q0_15 || cb->o == ARMRAL_FFT_IO_R_UQ0_16) fl = 1e-3;
    if (cb->o == ARMRAL_FFT_IO_R_Q0_7) fl = 0.2;   /* 8-bit output quantisation */
    if (cb->o == ARMRAL_FFT_IO_R_UQ0_8) fl = 0.3;  /* unsigned 8 bit: half the levels for the offset signal */
    double before = r->worst;
    h_numeric(r, d1, d2, dx, no, fl);
    if (ref_f16)
        snprintf(r->note, sizeof r->note, "ArmRAL build: FP16 FFT not enabled; ours vs double only");
    if (getenv("H_DEBUG")) {
        double er = 0, nx = 0;
        for (int k = 0; k < 2 * no; k++) { er += (d2[k] - dx[k]) * (d2[k] - dx[k]); nx += dx[k] * dx[k]; }
        printf("   %s n0=%d n1=%d ours %.3g ref %.3g\n", cb->name, n0, n1, r->worst > before ? r->worst : -1.0, sqrt(er / nx));
    }
}

void t_fft(void)
{
    const int F = ARMRAL_FFT_FORWARDS, B = ARMRAL_FFT_BACKWARDS;
    static const struct combo cbs[] = {
        {F, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_F32, "c2c cf32 fwd"},
        {B, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_F32, "c2c cf32 bwd"},
        {F, ARMRAL_FFT_IO_C_F16, ARMRAL_FFT_COMPUTE_F16, ARMRAL_FFT_IO_C_F16, "c2c cf16 fwd"},
        {B, ARMRAL_FFT_IO_C_F16, ARMRAL_FFT_COMPUTE_F16, ARMRAL_FFT_IO_C_F16, "c2c cf16 bwd"},
        {F, ARMRAL_FFT_IO_C_S16, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_S16, "c2c cs16 fwd"},
        {B, ARMRAL_FFT_IO_C_S16, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_S16, "c2c cs16 bwd"},
        {F, ARMRAL_FFT_IO_R_F32, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_F32, "r2c f32"},
        {F, ARMRAL_FFT_IO_R_F16, ARMRAL_FFT_COMPUTE_F16, ARMRAL_FFT_IO_C_F32, "r2c f16"},
        {F, ARMRAL_FFT_IO_R_Q0_7, ARMRAL_FFT_COMPUTE_F16, ARMRAL_FFT_IO_C_F32, "r2c q0.7 (f16)"},
        {F, ARMRAL_FFT_IO_R_UQ0_8, ARMRAL_FFT_COMPUTE_F16, ARMRAL_FFT_IO_C_F32, "r2c uq0.8 (f16)"},
        {F, ARMRAL_FFT_IO_R_Q0_15, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_F32, "r2c q0.15"},
        {F, ARMRAL_FFT_IO_R_UQ0_16, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_F32, "r2c uq0.16"},
        {F, ARMRAL_FFT_IO_R_Q0_31, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_F32, "r2c q0.31"},
        {F, ARMRAL_FFT_IO_R_UQ0_32, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_C_F32, "r2c uq0.32"},
        {F, ARMRAL_FFT_IO_R_Q0_7, ARMRAL_FFT_COMPUTE_Q0_7, ARMRAL_FFT_IO_C_F32, "r2c q0.7 (fixed)"},
        {F, ARMRAL_FFT_IO_R_Q0_15, ARMRAL_FFT_COMPUTE_Q0_15, ARMRAL_FFT_IO_C_F32, "r2c q0.15 (fixed)"},
        {B, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_R_F32, "c2r f32"},
        {B, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_COMPUTE_F16, ARMRAL_FFT_IO_R_F16, "c2r f16"},
        {B, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_COMPUTE_F16, ARMRAL_FFT_IO_R_Q0_7, "c2r q0.7 (f16)"},
        {B, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_COMPUTE_F16, ARMRAL_FFT_IO_R_UQ0_8, "c2r uq0.8 (f16)"},
        {B, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_R_Q0_15, "c2r q0.15"},
        {B, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_R_UQ0_16, "c2r uq0.16"},
        {B, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_R_Q0_31, "c2r q0.31"},
        {B, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_COMPUTE_F32, ARMRAL_FFT_IO_R_UQ0_32, "c2r uq0.32"},
        {B, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_COMPUTE_Q0_7, ARMRAL_FFT_IO_R_Q0_7, "c2r q0.7 (fixed)"},
        {B, ARMRAL_FFT_IO_C_F32, ARMRAL_FFT_COMPUTE_Q0_15, ARMRAL_FFT_IO_R_Q0_15, "c2r q0.15 (fixed)"},
    };
    for (unsigned c = 0; c < sizeof cbs / sizeof cbs[0]; c++) {
        const int fixed = cbs[c].c == ARMRAL_FFT_COMPUTE_Q0_7 || cbs[c].c == ARMRAL_FFT_COMPUTE_Q0_15;
        for (int twod = 0; twod < 2; twod++) {
            char name[96];
            snprintf(name, sizeof name, "armral_fft %s %s", twod ? "2-D" : "1-D", cbs[c].name);
            struct h_res r;
            h_res_init(&r, strdup(name), "numeric");
            if (!twod) {
                const int *L = fixed ? plens : lens;
                int nlen = fixed ? (int)(sizeof plens / sizeof plens[0]) : (int)(sizeof lens / sizeof lens[0]);
                for (int k = 0; k < nlen; k++)
                    run(&cbs[c], &r, L[k], 0, 0);
            } else {
                static const int d2[][2] = {{4, 8}, {6, 10}, {12, 14}, {16, 16}, {3, 64}, {32, 12}, {7, 9}, {64, 32}};
                for (int k = 0; k < 8; k++) {
                    int n0 = d2[k][0], n1 = d2[k][1];
                    if (fixed && ((n0 & (n0 - 1)) || (n1 & (n1 - 1)))) continue;
                    run(&cbs[c], &r, n0, n1, 1);
                }
            }
            h_report(&r);
        }
    }
    /* status for unsupported combinations and the SME entry points */
    struct h_res ru;
    h_res_init(&ru, "armral_fft_create_plan (status, all combinations)", "status");
    int nf16 = 0;
    for (int dir = -1; dir <= 1; dir += 2)
        for (int i = 0; i <= ARMRAL_FFT_IO_C_S16; i++)
            for (int cc = 0; cc <= ARMRAL_FFT_COMPUTE_Q0_15; cc++)
                for (int o = 0; o <= ARMRAL_FFT_IO_C_S16; o++) {
                    armral_fft_plan_t *p1 = NULL, *p2 = NULL;
                    armral_status s1 = armral_fft_create_plan(&p1, 8, dir, i, cc, o);
                    armral_status s2 = ref_armral_fft_create_plan(&p2, 8, dir, i, cc, o);
                    if (s2 == ARMRAL_FP16_NOT_ENABLED) { nf16++; continue; }
                    ru.cases++;
                    ru.ok += s1 == s2;
                    if (p1) armral_fft_destroy_plan(&p1);
                    if (p2) ref_armral_fft_destroy_plan(&p2);
                }
    snprintf(ru.note, sizeof ru.note, "%d FP16 combinations skipped (not in this ArmRAL build)", nf16);
    h_report(&ru);
}

/* DCT-II f16: ArmRAL's convention y_k = 2 sum x_j cos(pi k (2j+1) / 2n) */
void t_dct(void)
{
    static const int ns[] = {2, 3, 4, 5, 6, 7, 8, 9, 11, 17, 51, 12, 25, 49, 54, 103, 170, 896, 300, 648, 735};
    static const int hm[] = {1, 2, 4, 7, 14};
    static armral_half x[16384], y1[16384], y2[16384];
    static double d1[32768], d2[32768], dx[32768];
    struct h_res r;
    h_res_init(&r, "armral_dct_execute_f16 (DCT-II)", "numeric");
    int ref_f16 = 0;
    for (unsigned a = 0; a < sizeof ns / sizeof ns[0]; a++)
        for (unsigned b = 0; b < sizeof hm / sizeof hm[0]; b++) {
            int n = ns[a], h = hm[b], inter = (a + b) & 1;
            if (n * h > 8192) continue;
            int is = inter ? h : 1, id = inter ? 1 : n;
            for (int i = 0; i < n * h; i++) x[i] = (armral_half)(1 + h_unif());
            armral_dct_plan_t *p1 = NULL, *p2 = NULL;
            armral_status s1 = armral_dct_create_batch_plan_f16(&p1, n, h, is, id, is, id);
            armral_status s2 = ref_armral_dct_create_batch_plan_f16(&p2, n, h, is, id, is, id);
            if (s2 == ARMRAL_FP16_NOT_ENABLED) ref_f16 = 1;
            if (s1) { r.cases++; continue; }
            armral_dct_execute_f16(p1, x, y1);
            armral_dct_destroy_plan_f16(&p1);
            if (!s2) { ref_armral_dct_execute_f16(p2, x, y2); ref_armral_dct_destroy_plan_f16(&p2); }
            int c = 0;
            for (int k = 0; k < h; k++)
                for (int q = 0; q < n; q++, c++) {
                    double s = 0;
                    for (int j = 0; j < n; j++) s += (double)x[j * is + k * id] * cos(M_PI * q * (2 * j + 1) / (2.0 * n));
                    dx[2 * c] = 2 * s; dx[2 * c + 1] = 0;
                    d1[2 * c] = (double)y1[q * is + k * id]; d1[2 * c + 1] = 0;
                    d2[2 * c] = s2 ? dx[2 * c] : (double)y2[q * is + k * id]; d2[2 * c + 1] = 0;
                }
            h_numeric(&r, d1, d2, dx, c, 2e-3);
        }
    if (ref_f16)
        snprintf(r.note, sizeof r.note, "ArmRAL build: FP16 not enabled; ours vs double only");
    h_report(&r);
}
