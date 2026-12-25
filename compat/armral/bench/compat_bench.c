/* ArmRAL vs cpu-dsp, one function at a time, through the same ArmRAL API.
 *
 *   compat_bench time [seconds] [filter]  wall clock per call, both libraries
 *   compat_bench trace [filter]           marker() between calls, for
 *                                         tools/mca_trace.py (llvm-mca)
 *   compat_bench list
 *
 * Real ArmRAL is linked with its symbols renamed ref_armral_*
 * (tools/make_ref_lib.sh). Inputs are identical for both libraries. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "armral.h"
#include "ref_proto.h"

__attribute__((noinline)) void marker(void) { __asm__ volatile("" ::: "memory"); }

static uint64_t rs = 0x2545f4914f6cdd1dull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static void fill(void *p, size_t n)
{
    uint8_t *b = p;
    for (size_t i = 0; i + 8 <= n; i += 8) { uint64_t v = rnd(); memcpy(b + i, &v, 8); }
    for (size_t i = n & ~(size_t)7; i < n; i++) b[i] = (uint8_t)rnd();
}
static double gauss(void)
{
    double u = ((rnd() >> 11) + 0.5) / 9007199254740992.0, v = ((rnd() >> 11) + 0.5) / 9007199254740992.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}
static int8_t s8(double x) { long q = lrint(x); return q > 127 ? 127 : q < -127 ? -127 : (int8_t)q; }

#define BUF (1 << 18)
static uint8_t A[BUF], B[BUF], C[BUF], D[BUF], E[BUF], W[4 * BUF];
#define NF 16384
static float FA[NF], FB[NF];

/* one benchmark case: setup once, then run(lib) with lib 0 = cpu-dsp, 1 = ArmRAL */
struct bcase {
    const char *family, *name;
    void (*setup)(void);
    void (*run)(int ref);
};
#define L(ref, fn, ...) ((ref) ? ref_armral_##fn(__VA_ARGS__) : armral_##fn(__VA_ARGS__))

/* ---- FEC ---- */
static void s_bytes(void)
{
    static int done;
    if (done++) return;
    fill(A, BUF); fill(B, BUF);
}
static void r_crc(int ref) { uint64_t c; L(ref, crc_compute, ARMRAL_CRC_24A, 8448, A, &c); }
static void r_ldpc_enc(int ref) { L(ref, ldpc_encode_block, A, LDPC_BASE_GRAPH_1, 384, 0, B); }
static void r_ldpc_rm(int ref) { L(ref, ldpc_rate_matching, LDPC_BASE_GRAPH_1, 384, 25344, 0, 0, 8448, 0, ARMRAL_MOD_QPSK, A, B); }
static void r_ldpc_rr(int ref) { L(ref, ldpc_rate_recovery, LDPC_BASE_GRAPH_1, 384, 25344, 0, 0, 8448, 0, ARMRAL_MOD_QPSK, (int8_t *)A, (int8_t *)B); }
static uint32_t ldpc_n;
static void s_ldpc_dec(void)
{
    /* BG2 Z=128 R=1/3 codeword at an SNR where 2 iterations do not converge */
    fill(A, 1280 / 8);
    armral_ldpc_encode_block(A, LDPC_BASE_GRAPH_2, 128, 0, B);
    ldpc_n = 50 * 128;
    for (uint32_t i = 0; i < ldpc_n; i++)
        ((int8_t *)C)[i] = s8(4 * 2 * ((B[i / 8] >> (7 - i % 8) & 1 ? -1 : 1) + 1.2 * gauss()) / 1.44);
}
static void r_ldpc_dec(int ref)
{
    uint32_t its;
    L(ref, ldpc_decode_block, ldpc_n, (int8_t *)C, LDPC_BASE_GRAPH_2, 128, 0, D, 2, &its,
      ARMRAL_LDPC_CRC_NO | ARMRAL_LDPC_PARITY_CHECK_DISABLE);
}
static uint8_t frozen[1024];
static void s_polar(void)
{
    armral_polar_frozen_mask(512, 432, 164, 0, 0, frozen);
    fill(A, 64);
    armral_polar_subchannel_interleave(512, 164, frozen, A, B);
    armral_polar_encode_block(512, B, C);
    for (int i = 0; i < 512; i++)
        ((int8_t *)D)[i] = s8(8 * ((C[i / 8] >> (7 - i % 8) & 1 ? -1 : 1) + 0.9 * gauss()));
}
static void r_polar_enc(int ref) { L(ref, polar_encode_block, 512, B, E); }
static void r_polar_dec(int ref) { L(ref, polar_decode_block, 512, frozen, 8, (int8_t *)D, E); }
static void r_polar_rm(int ref) { L(ref, polar_rate_matching, 512, 432, 164, ARMRAL_POLAR_IBIL_ENABLE, C, E); }
static void r_polar_rr(int ref) { L(ref, polar_rate_recovery, 512, 432, 164, ARMRAL_POLAR_IBIL_ENABLE, (int8_t *)D, (int8_t *)E); }
static void s_turbo(void)
{
    fill(A, 768);
    armral_turbo_encode_block(A, 1024, B, B + 200, B + 400);
    for (int s = 0; s < 3; s++)
        for (int i = 0; i < 1028; i++)
            ((int8_t *)C)[s * 1028 + i] = s8(8 * ((B[s * 200 + i / 8] >> (7 - i % 8) & 1 ? -1 : 1) + 1.5 * gauss()));
}
static void r_turbo_enc(int ref) { L(ref, turbo_encode_block, A, 6144, D, D + 800, D + 1600); }
static void r_turbo_dec(int ref) { L(ref, turbo_decode_block, (int8_t *)C, (int8_t *)C + 1028, (int8_t *)C + 2056, 1024, D, 2, NULL); }
static void r_turbo_rm(int ref) { L(ref, turbo_rate_matching, 6148, 18444, 0, A, A + 800, A + 1600, D); }
static void r_turbo_rr(int ref) { L(ref, turbo_rate_recovery, 6148, 18444, 0, (int8_t *)B, (int8_t *)D, (int8_t *)D + 6200, (int8_t *)D + 12400); }
static void s_tbcc(void)
{
    fill(A, 16);
    armral_tail_biting_convolutional_encode_block(A, 120, B, B + 16, B + 32);
    for (int s = 0; s < 3; s++)
        for (int i = 0; i < 120; i++)
            ((int8_t *)C)[s * 120 + i] = s8(8 * ((B[s * 16 + i / 8] >> (7 - i % 8) & 1 ? -1 : 1) + 0.8 * gauss()));
}
static void r_tbcc_enc(int ref) { L(ref, tail_biting_convolutional_encode_block, A, 120, D, D + 16, D + 32); }
static void r_tbcc_dec(int ref) { L(ref, tail_biting_convolutional_decode_block, (int8_t *)C, (int8_t *)C + 120, (int8_t *)C + 240, 120, 2, D); }

/* ---- vector / matrix ---- */
static void s_f32(void)
{
    static int done;
    if (done++) return;
    for (int i = 0; i < NF; i++) { FA[i] = (float)gauss(); FB[i] = (float)gauss(); }
    fill(A, 65536); fill(B, 65536);
    for (int i = 0; i < 32768; i++) { ((int16_t *)A)[i] /= 8; ((int16_t *)B)[i] /= 8; }
}
#define CF(p) ((armral_cmplx_f32_t *)(p))
#define CS(p) ((armral_cmplx_int16_t *)(p))
static void r_vecmul16(int ref) { L(ref, cmplx_vecmul_i16, 1024, CS(A), CS(B), CS(C)); }
static void r_vecdot16(int ref) { L(ref, cmplx_vecdot_i16, 1024, CS(A), CS(B), CS(C)); }
static void r_vecdot16_32(int ref) { L(ref, cmplx_vecdot_i16_32bit, 1024, CS(A), CS(B), CS(C)); }
static void r_vecmulf(int ref) { L(ref, cmplx_vecmul_f32, 1024, CF(FA), CF(FB), CF(C)); }
static void r_vecdotf(int ref) { L(ref, cmplx_vecdot_f32, 1024, CF(FA), CF(FB), CF(C)); }
static void r_matmul8(int ref) { L(ref, cmplx_matmul_f32, 8, 8, 8, CF(FA), CF(FB), CF(C)); }
static void r_matmul16(int ref) { L(ref, cmplx_matmul_f32, 16, 16, 16, CF(FA), CF(FB), CF(C)); }
static void r_matmul4(int ref) { L(ref, cmplx_mat_mult_4x4_f32, CF(FA), CF(FB), CF(C)); }
static void r_matmul_i16(int ref) { L(ref, cmplx_matmul_i16, 8, 8, 8, CS(A), CS(B), CS(C)); }
static void r_matmul_i16_32(int ref) { L(ref, cmplx_matmul_i16_32bit, 8, 8, 8, CS(A), CS(B), CS(C)); }
static void r_aah(int ref) { L(ref, cmplx_matmul_aah_f32, 4, 64, CF(FA), CF(C)); }
static void r_ahb(int ref) { L(ref, cmplx_matmul_ahb_f32, 4, 16, 64, CF(FA), CF(FB), CF(C)); }
static void r_mv_batch(int ref) { L(ref, cmplx_mat_vec_mult_batch_f32, 12, 4, 4, 4, CF(FA), CF(FB), CF(C)); }
static void r_mv_batch16(int ref) { L(ref, cmplx_mat_vec_mult_batch_i16, 12, 4, 4, 4, CS(A), CS(B), CS(C)); }
static void s_herm(void)
{
    s_f32();
    /* Hermitian positive definite 16x16 (leading blocks give the smaller ones) */
    for (int n = 2; n <= 16; n *= 2) (void)n;
    armral_cmplx_f32_t *a = CF(D);
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++) {
            float re = 0, im = 0;
            for (int t = 0; t < 16; t++) {
                armral_cmplx_f32_t x = CF(FA)[i * 16 + t], y = CF(FA)[j * 16 + t];
                re += x.re * y.re + x.im * y.im;
                im += x.im * y.re - x.re * y.im;
            }
            a[i * 16 + j].re = re + (i == j ? 16 : 0);
            a[i * 16 + j].im = i == j ? 0 : im;
        }
    for (int n = 2; n <= 8; n *= 2)
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                CF(E)[(n == 2 ? 0 : n == 4 ? 64 : 128) + i * n + j] = a[i * 16 + j];
    /* batch of 48 4x4 matrices, element-major */
    for (int b = 0; b < 48; b++)
        for (int e = 0; e < 16; e++)
            CF(A)[e * 48 + b] = CF(E)[64 + e];
}
static void r_inv4(int ref) { L(ref, cmplx_hermitian_mat_inverse_f32, 4, CF(E) + 64, CF(C)); }
static void r_inv8(int ref) { L(ref, cmplx_hermitian_mat_inverse_f32, 8, CF(E) + 128, CF(C)); }
static void r_inv16(int ref) { L(ref, cmplx_hermitian_mat_inverse_f32, 16, CF(D), CF(C)); }
static void r_ginv4(int ref) { L(ref, cmplx_mat_inverse_f32, 4, CF(E) + 64, CF(C)); }
static void r_inv4b(int ref) { L(ref, cmplx_hermitian_mat_inverse_batch_f32, 48, 4, CF(A), CF(C)); }
static void r_pinv(int ref) { L(ref, cmplx_pseudo_inverse_direct_f32, 4, 32, 0.1f, CF(FA), CF(C)); }
static armral_fixed_point_index yfb[4] = {13, 13, 13, 13};
static void r_solve(int ref) { L(ref, solve_4x4_f32, 96, 4, CS(A), 2 * 96, yfb, FA, FB, 24, CS(C), 2 * 96, ARMRAL_FIXED_POINT_INDEX_Q2_13); }
static void r_svd(int ref)
{
    memcpy(D, FA, 16 * 8 * 8);
    L(ref, svd_cf32, true, 16, 8, CF(D), (float *)E, CF(C), CF(W));
}

/* ---- lower PHY ---- */
static void r_seq(int ref) { L(ref, seq_generator, 10000, 0x1234567, C); }
static void r_scr(int ref) { L(ref, scramble_code_block, A, B, 10000, C); }
static void r_mod(int ref) { L(ref, modulation, 1200 * 8, ARMRAL_MOD_256QAM, A, CS(C)); }
static void r_demod(int ref) { L(ref, demodulation, 1200, 128, ARMRAL_MOD_16QAM, CS(A), (int8_t *)C); }
static void r_corr(int ref) { L(ref, corr_coeff_i16, 1024, CS(A), CS(B), CS(C)); }
static void r_fir32(int ref) { L(ref, fir_filter_cf32, 1024, 32, CF(FA), CF(FB), CF(C)); }
static void r_fir32d(int ref) { L(ref, fir_filter_cf32_decimate_2, 1024, 32, CF(FA), CF(FB), CF(C)); }
static void r_fir16(int ref) { L(ref, fir_filter_cs16, 1024, 16, CS(A), CS(B), CS(C)); }
static void r_bfp9(int ref) { L(ref, block_float_compr_9bit, 273, CS(A), (armral_compressed_data_9bit *)C, NULL); }
static void r_bfp9d(int ref) { L(ref, block_float_decompr_9bit, 273, (armral_compressed_data_9bit *)C, CS(D), NULL); }
static void r_bfp14(int ref) { L(ref, block_float_compr_14bit, 273, CS(A), (armral_compressed_data_14bit *)C, NULL); }
static void r_mulaw8(int ref) { L(ref, mu_law_compr_8bit, 273, CS(A), (armral_compressed_data_8bit *)C, NULL); }
static void r_mulaw8d(int ref) { L(ref, mu_law_decompr_8bit, 273, (armral_compressed_data_8bit *)C, CS(D), NULL); }
static void r_bsc8(int ref) { L(ref, block_scaling_compr_8bit, 273, CS(A), (armral_compressed_data_8bit *)C, NULL); }
static armral_fft_plan_t *fp[2][4];
static void s_fft(void)
{
    s_f32();
    static const int n[4] = {1024, 1200, 2048, 4096};
    for (int l = 0; l < 2; l++)
        for (int k = 0; k < 4; k++) {
            if (fp[l][k]) continue;
            if (k == 2)
                (l ? ref_armral_fft_create_plan_cs16 : armral_fft_create_plan_cs16)(&fp[l][k], n[k], ARMRAL_FFT_FORWARDS);
            else
                (l ? ref_armral_fft_create_plan_cf32 : armral_fft_create_plan_cf32)(&fp[l][k], n[k], ARMRAL_FFT_FORWARDS);
        }
}
static void r_fft1024(int ref) { L(ref, fft_execute_cf32, fp[ref][0], CF(FA), CF(C)); }
static void r_fft1200(int ref) { L(ref, fft_execute_cf32, fp[ref][1], CF(FA), CF(C)); }
static void r_fft2048s(int ref) { L(ref, fft_execute_cs16, fp[ref][2], CS(A), CS(C)); }
static void r_fft4096(int ref) { L(ref, fft_execute_cf32, fp[ref][3], CF(FA), CF(C)); }

static const struct bcase cases[] = {
    {"CRC", "crc_compute CRC24A 8448 bits", s_bytes, r_crc},
    {"LDPC", "ldpc_encode_block BG1 Z=384", s_bytes, r_ldpc_enc},
    {"LDPC", "ldpc_rate_matching E=25344 QPSK", s_bytes, r_ldpc_rm},
    {"LDPC", "ldpc_rate_recovery E=25344 QPSK", s_bytes, r_ldpc_rr},
    {"LDPC", "ldpc_decode_block BG2 Z=128, 2 iterations", s_ldpc_dec, r_ldpc_dec},
    {"Polar", "polar_encode_block N=512", s_polar, r_polar_enc},
    {"Polar", "polar_decode_block N=512 K=164 L=8", s_polar, r_polar_dec},
    {"Polar", "polar_rate_matching N=512 E=432 i_bil", s_polar, r_polar_rm},
    {"Polar", "polar_rate_recovery N=512 E=432 i_bil", s_polar, r_polar_rr},
    {"Turbo", "turbo_encode_block K=6144", s_bytes, r_turbo_enc},
    {"Turbo", "turbo_decode_block K=1024, 2 iterations", s_turbo, r_turbo_dec},
    {"Turbo", "turbo_rate_matching K=6144 E=18444", s_bytes, r_turbo_rm},
    {"Turbo", "turbo_rate_recovery K=6144 E=18444", s_bytes, r_turbo_rr},
    {"TBCC", "tail_biting_conv_encode K=120", s_tbcc, r_tbcc_enc},
    {"TBCC", "tail_biting_conv_decode K=120, 2 passes", s_tbcc, r_tbcc_dec},
    {"Vector", "cmplx_vecmul_i16 n=1024", s_f32, r_vecmul16},
    {"Vector", "cmplx_vecdot_i16 n=1024", s_f32, r_vecdot16},
    {"Vector", "cmplx_vecdot_i16_32bit n=1024", s_f32, r_vecdot16_32},
    {"Vector", "cmplx_vecmul_f32 n=1024", s_f32, r_vecmulf},
    {"Vector", "cmplx_vecdot_f32 n=1024", s_f32, r_vecdotf},
    {"Matrix", "cmplx_mat_mult_4x4_f32", s_f32, r_matmul4},
    {"Matrix", "cmplx_matmul_f32 8x8x8", s_f32, r_matmul8},
    {"Matrix", "cmplx_matmul_f32 16x16x16", s_f32, r_matmul16},
    {"Matrix", "cmplx_matmul_i16 8x8x8", s_f32, r_matmul_i16},
    {"Matrix", "cmplx_matmul_i16_32bit 8x8x8", s_f32, r_matmul_i16_32},
    {"Matrix", "cmplx_matmul_aah_f32 4x64", s_f32, r_aah},
    {"Matrix", "cmplx_matmul_ahb_f32 4x16x64", s_f32, r_ahb},
    {"Matrix", "cmplx_mat_vec_mult_batch_f32 12x4 4x4", s_f32, r_mv_batch},
    {"Matrix", "cmplx_mat_vec_mult_batch_i16 12x4 4x4", s_f32, r_mv_batch16},
    {"Inverse", "hermitian_mat_inverse_f32 4x4", s_herm, r_inv4},
    {"Inverse", "hermitian_mat_inverse_f32 8x8", s_herm, r_inv8},
    {"Inverse", "hermitian_mat_inverse_f32 16x16", s_herm, r_inv16},
    {"Inverse", "mat_inverse_f32 4x4", s_herm, r_ginv4},
    {"Inverse", "hermitian_mat_inverse_batch_f32 48x 4x4", s_herm, r_inv4b},
    {"Inverse", "pseudo_inverse_direct_f32 4x32", s_f32, r_pinv},
    {"Solve", "solve_4x4_f32 96 subcarriers", s_f32, r_solve},
    {"SVD", "svd_cf32 16x8 with vectors", s_f32, r_svd},
    {"Sequence", "seq_generator 10000 bits", s_bytes, r_seq},
    {"Sequence", "scramble_code_block 10000 bits", s_bytes, r_scr},
    {"Modem", "modulation 256QAM 1200 symbols", s_bytes, r_mod},
    {"Modem", "demodulation 16QAM 1200 symbols", s_f32, r_demod},
    {"Correlation", "corr_coeff_i16 n=1024", s_f32, r_corr},
    {"FIR", "fir_filter_cf32 1024 x 32 taps", s_f32, r_fir32},
    {"FIR", "fir_filter_cf32_decimate_2 1024 x 32", s_f32, r_fir32d},
    {"FIR", "fir_filter_cs16 1024 x 16 taps", s_f32, r_fir16},
    {"Fronthaul", "block_float_compr_9bit 273 PRB", s_f32, r_bfp9},
    {"Fronthaul", "block_float_decompr_9bit 273 PRB", s_f32, r_bfp9d},
    {"Fronthaul", "block_float_compr_14bit 273 PRB", s_f32, r_bfp14},
    {"Fronthaul", "mu_law_compr_8bit 273 PRB", s_f32, r_mulaw8},
    {"Fronthaul", "mu_law_decompr_8bit 273 PRB", s_f32, r_mulaw8d},
    {"Fronthaul", "block_scaling_compr_8bit 273 PRB", s_f32, r_bsc8},
    {"FFT", "fft_execute_cf32 n=1024", s_fft, r_fft1024},
    {"FFT", "fft_execute_cf32 n=1200", s_fft, r_fft1200},
    {"FFT", "fft_execute_cs16 n=2048", s_fft, r_fft2048s},
    {"FFT", "fft_execute_cf32 n=4096", s_fft, r_fft4096},
};
#define NCASES (int)(sizeof cases / sizeof cases[0])

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int match(const struct bcase *c, const char *f) { return !f || strstr(c->name, f) || strstr(c->family, f); }

int main(int argc, char **argv)
{
    const char *mode = argc > 1 ? argv[1] : "time";
    if (!strcmp(mode, "list")) {
        for (int i = 0; i < NCASES; i++)
            printf("%d\t%s\t%s\n", i, cases[i].family, cases[i].name);
        return 0;
    }
    if (!strcmp(mode, "trace")) {
        /* per case: setup, warm both, then marker | cpu-dsp | marker | ArmRAL | marker */
        const char *f = argc > 2 ? argv[2] : NULL;
        for (int i = 0; i < NCASES; i++) {
            if (f && *f >= '0' && *f <= '9' ? i != atoi(f) : !match(&cases[i], f))
                continue;
            cases[i].setup();
            cases[i].run(0);
            cases[i].run(1);
            marker();
            cases[i].run(0);
            marker();
            cases[i].run(1);
            marker();
        }
        return 0;
    }
    double secs = argc > 2 ? atof(argv[2]) : 0.2;
    const char *f = argc > 3 ? argv[3] : NULL;
    printf("%-12s %-44s %12s %12s %7s\n", "family", "case", "cpu-dsp ns", "ArmRAL ns", "speedup");
    for (int i = 0; i < NCASES; i++) {
        if (!match(&cases[i], f))
            continue;
        cases[i].setup();
        double t[2];
        for (int l = 0; l < 2; l++) {
            cases[i].run(l);
            long n = 0;
            double t0 = now(), t1;
            do {
                for (int k = 0; k < 16; k++)
                    cases[i].run(l);
                n += 16;
                t1 = now();
            } while (t1 - t0 < secs);
            t[l] = (t1 - t0) / n * 1e9;
        }
        printf("%-12s %-44s %12.0f %12.0f %6.2fx\n", cases[i].family, cases[i].name, t[0], t[1], t[1] / t[0]);
        fflush(stdout);
    }
    return 0;
}
