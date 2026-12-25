/* Golden-vector test of the bit-exact functions, for any target.
 *
 * Each case runs one function on inputs from a fixed PRNG and hashes the
 * output (FNV-1a, 64 bit). Built with -DGOLDEN_GEN against real ArmRAL
 * (renamed ref_armral_*, AArch64) it prints golden.h; built normally it
 * checks libarmral_compat against golden.h, so x86 and scalar builds are
 * verified bit for bit against ArmRAL without running it. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "armral.h"
#ifdef GOLDEN_GEN
#include "ref_proto.h"
#define F(fn) ref_##fn
#else
#define F(fn) fn
#include "golden.h"
#endif

static uint64_t rs;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static void fill(void *p, size_t n) { uint8_t *b = p; for (size_t i = 0; i < n; i++) b[i] = (uint8_t)rnd(); }
static uint64_t h;
static void hash(const void *p, size_t n)
{
    const uint8_t *b = p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ull; }
}
static void hash_bits(const uint8_t *p, uint32_t nbits)   /* ignore padding bits */
{
    hash(p, nbits / 8);
    if (nbits % 8) { uint8_t t = p[nbits / 8] & (uint8_t)(0xff00 >> (nbits % 8)); hash(&t, 1); }
}

static uint8_t A[1 << 17], B[1 << 17], C[1 << 17], D[1 << 17];
#define CASES(X) X(crc) X(ldpc_enc) X(ldpc_rm) X(ldpc_rr) X(polar) X(turbo_enc) X(turbo_rm) \
    X(turbo_rr) X(turbo_perm) X(tbcc) X(vec_i16) X(mat_i16) X(seq) X(scramble) X(mod) X(demod) \
    X(corr) X(fir16) X(bfp) X(bscale) X(mulaw)

static void c_crc(void)
{
    for (int t = 0; t < 6; t++)
        for (int it = 0; it < 40; it++) {
            uint32_t n = (uint32_t)(rnd() % 6000);
            fill(A, 800);
            uint64_t c = 0;
            F(armral_crc_compute)(t, n, A, &c);
            hash(&c, 8);
            F(armral_crc_attach)(t, n, A);
            hash_bits(A, n + 24);
        }
}
static const uint16_t lift[51] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20,
    22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96, 104, 112, 120,
    128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384};
static void c_ldpc_enc(void)
{
    for (int g = 0; g < 2; g++)
        for (int z = 0; z < 51; z++) {
            uint32_t K = (g ? 10 : 22) * lift[z], N = (g ? 50 : 66) * lift[z];
            uint32_t Fl = (uint32_t)(rnd() % (K - 2 * lift[z]));
            fill(A, 1100);
            F(armral_ldpc_encode_block)(A, g, lift[z], Fl, B);
            hash_bits(B, N);
        }
}
static void c_ldpc_rm(void)
{
    for (int it = 0; it < 200; it++) {
        int g = it & 1, mod = (int)(rnd() % 4), qm = 2 + 2 * mod;
        uint32_t z = lift[rnd() % 51], K = (g ? 10 : 22) * z, N = (g ? 50 : 66) * z;
        uint32_t e = (uint32_t)(qm + rnd() % (N - qm)) / qm * qm, rv = it % 4 ? 0 : (uint32_t)(rnd() % 4);
        fill(A, N / 8 + 1);
        F(armral_ldpc_rate_matching)(g, z, e, 0, 0, K, rv, mod, A, B);  /* no filler, no repetition */
        hash_bits(B, e);
    }
}
static void c_ldpc_rr(void)
{
    for (int it = 0; it < 200; it++) {
        int g = it & 1, mod = (int)(rnd() % 4), qm = 2 + 2 * mod;
        uint32_t z = lift[rnd() % 51], K = (g ? 10 : 22) * z, N = (g ? 50 : 66) * z;
        uint32_t e = (uint32_t)(qm + rnd() % (2 * N)) / qm * qm, rv = e > N ? 0 : (uint32_t)(rnd() % 4);
        fill(A, e);
        fill(B, N);
        F(armral_ldpc_rate_recovery)(g, z, e, 0, 0, K, rv, mod, (const int8_t *)A, (int8_t *)B);
        hash(B, N);
    }
}
static void c_polar(void)
{
    for (int it = 0; it < 300; it++) {
        uint32_t n = 32u << (rnd() % 6), npc = it % 2 ? 3 : 0;
        uint32_t k = 1 + (uint32_t)(rnd() % (n - npc - 1)), e = k + npc + (uint32_t)(rnd() % (2 * n));
        if (e > 8192) e = 8192;
        if (F(armral_polar_frozen_mask)(n, e, k, npc, 0, C)) continue;
        hash(C, n);
        fill(A, 200);
        F(armral_polar_subchannel_interleave)(n, k + npc, C, A, B);
        hash(B, n / 8);
        F(armral_polar_encode_block)(n, B, D);
        hash(D, n / 8);
        F(armral_polar_rate_matching)(n, e, k, it & 1, D, A);
        hash_bits(A, e);
        fill(A, e);
        F(armral_polar_rate_recovery)(n, e, k, it & 1, (const int8_t *)A, (int8_t *)B);
        hash(B, n);
    }
}
static uint32_t tk(int i) { return i < 60 ? 40 + 8 * i : i < 92 ? 512 + 16 * (i - 59) : i < 124 ? 1024 + 32 * (i - 91) : 2048 + 64 * (i - 123); }
static void c_turbo_enc(void)
{
    for (int i = 0; i < 188; i++) {
        uint32_t k = tk(i);
        fill(A, k / 8);
        F(armral_turbo_encode_block)(A, k, B, C, D);
        hash_bits(B, k + 4); hash_bits(C, k + 4); hash_bits(D, k + 4);
    }
}
static void c_turbo_rm(void)
{
    for (int it = 0; it < 150; it++) {
        uint32_t d = tk((int)(rnd() % 188)) + 4, e = 1 + (uint32_t)(rnd() % (3 * d)), rv = (uint32_t)(rnd() % 4);
        fill(A, d / 8 + 1); fill(B, d / 8 + 1); fill(C, d / 8 + 1);
        F(armral_turbo_rate_matching)(d, e, rv, A, B, C, D);
        hash_bits(D, e);
    }
}
static void c_turbo_rr(void)
{
    for (int it = 0; it < 150; it++) {
        uint32_t d = tk((int)(rnd() % 188)) + 4, e = 1 + (uint32_t)(rnd() % (3 * d)), rv = (uint32_t)(rnd() % 4);
        fill(A, e); fill(B, 3 * d);
        F(armral_turbo_rate_recovery)(d, e, rv, (const int8_t *)A, (int8_t *)B, (int8_t *)B + d, (int8_t *)B + 2 * d);
        hash(B, 3 * d);
    }
}
static void c_turbo_perm(void)
{
    uint16_t *p = malloc(1065744 * 2);
    F(armral_turbo_perm_idx_init)(p);
    hash(p, 1065744 * 2);
    free(p);
}
static void c_tbcc(void)
{
    for (int it = 0; it < 100; it++) {
        uint32_t k = 8 + (uint32_t)(rnd() % 1000);
        fill(A, 200);
        F(armral_tail_biting_convolutional_encode_block)(A, k, B, C, D);
        hash_bits(B, k); hash_bits(C, k); hash_bits(D, k);
    }
}
static void c_vec_i16(void)
{
    for (int it = 0; it < 100; it++) {
        uint32_t n = 1 + (uint32_t)(rnd() % 500);
        fill(A, 4 * n); fill(B, 4 * n);
        const armral_cmplx_int16_t *a = (const void *)A, *b = (const void *)B;
        armral_cmplx_int16_t *c = (void *)C, s;
        F(armral_cmplx_vecmul_i16)(n, a, b, c);
        hash(c, 4 * n);
        F(armral_cmplx_vecdot_i16)(n, a, b, &s); hash(&s, 4);
        F(armral_cmplx_vecdot_i16_32bit)(n, a, b, &s); hash(&s, 4);
    }
}
static void c_mat_i16(void)
{
    for (int it = 0; it < 100; it++) {
        uint16_t m = 1 + rnd() % 16, n = 1 + rnd() % 16, k = 1 + rnd() % 16;
        fill(A, 4 * m * k); fill(B, 4 * k * n);
        F(armral_cmplx_matmul_i16)(m, n, k, (const void *)A, (const void *)B, (void *)C);
        hash(C, 4 * m * n);
        F(armral_cmplx_matmul_i16_32bit)(m, n, k, (const void *)A, (const void *)B, (void *)C);
        hash(C, 4 * m * n);
        F(armral_cmplx_mat_vec_mult_i16)(m, k, (const void *)A, (const void *)B, (void *)C);
        hash(C, 4 * m);
    }
}
static void c_seq(void)
{
    for (int it = 0; it < 100; it++) {
        uint32_t n = (uint32_t)(rnd() % 50000), s = (uint32_t)rnd();
        F(armral_seq_generator)(n, s, A);
        hash(A, (n + 7) / 8);
    }
}
static void c_scramble(void)
{
    fill(A, 10000); fill(B, 10000);
    F(armral_scramble_code_block)(A, B, 77777, C);
    hash(C, 77777 / 8 + 1);
}
static void c_mod(void)
{
    for (int m = 0; m < 4; m++) {
        uint32_t nb = 1200 * (2 + 2 * m);
        fill(A, nb / 8);
        F(armral_modulation)(nb, m, A, (void *)B);
        hash(B, 4 * 1200);
    }
}
static void c_demod(void)
{
    for (int m = 0; m < 4; m++)
        for (int u = 1; u < 4000; u += 997) {
            fill(A, 4 * 1003);
            F(armral_demodulation)(1003, (uint16_t)u, m, (const void *)A, (int8_t *)B);
            hash(B, 1003 * (2 + 2 * m));
        }
}
static void c_corr(void)
{
    for (int it = 0; it < 50; it++) {
        uint32_t n = 1 + (uint32_t)(rnd() % 2000);
        int16_t *a = (int16_t *)A, *b = (int16_t *)B;
        for (uint32_t i = 0; i < 2 * n; i++) { a[i] = (int16_t)((int)(rnd() % 4001) - 2000); b[i] = (int16_t)(a[i] / 2 + (int)(rnd() % 2001) - 1000); }
        armral_cmplx_int16_t c;
        F(armral_corr_coeff_i16)(n, (const void *)A, (const void *)B, &c);
        hash(&c, 4);
    }
}
static void c_fir16(void)
{
    for (int it = 0; it < 40; it++) {
        uint32_t size = 8 * (1 + (uint32_t)(rnd() % 100)), taps = 1 + (uint32_t)(rnd() % 32);
        int16_t *x = (int16_t *)A, *b = (int16_t *)B;
        memset(A, 0, 4 * (size + taps + 16)); memset(B, 0, 4 * 40);
        for (uint32_t i = 0; i < 2 * (size + taps); i++) x[i] = (int16_t)((int)(rnd() % 20001) - 10000);
        for (uint32_t i = 0; i < 2 * taps; i++) b[i] = (int16_t)((int)(rnd() % 4001) - 2000);
        F(armral_fir_filter_cs16)(size, taps, (const void *)A, (const void *)B, (void *)C);
        hash(C, 4 * size);
        F(armral_fir_filter_cs16_decimate_2)(size, taps, (const void *)A, (const void *)B, (void *)C);
        hash(C, 2 * size);
    }
}
#define CMP(KIND, W)                                                                     \
    do {                                                                                 \
        static armral_compressed_data_##W##bit cd[100];                                  \
        fill(A, 4 * 12 * 100);                                                           \
        armral_cmplx_int16_t sc = {12345, -2345};                                        \
        for (int s = 0; s < 2; s++) {                                                    \
            F(armral_##KIND##_compr_##W##bit)(100, (const void *)A, cd, s ? &sc : NULL); \
            hash(cd, sizeof cd);                                                         \
            F(armral_##KIND##_decompr_##W##bit)(100, cd, (void *)C, s ? &sc : NULL);     \
            hash(C, 4 * 12 * 100);                                                       \
        }                                                                                \
    } while (0)
static void c_bfp(void) { CMP(block_float, 8); CMP(block_float, 9); CMP(block_float, 12); CMP(block_float, 14); }
static void c_bscale(void) { CMP(block_scaling, 8); CMP(block_scaling, 9); CMP(block_scaling, 14); }
static void c_mulaw(void) { CMP(mu_law, 8); CMP(mu_law, 9); CMP(mu_law, 14); }

int main(void)
{
    static const struct { const char *name; void (*fn)(void); } cases[] = {
#define X(n) {#n, c_##n},
        CASES(X)
#undef X
    };
    int fail = 0;
#ifdef GOLDEN_GEN
    printf("/* Generated by golden_gen against ArmRAL 26.10 (AArch64 NEON build); do not edit. */\n");
    printf("static const struct { const char *name; unsigned long long hash; } golden[] = {\n");
#endif
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        rs = 0x9e3779b97f4a7c15ull + c;
        h = 0xcbf29ce484222325ull;
        cases[c].fn();
#ifdef GOLDEN_GEN
        printf("    {\"%s\", 0x%016llxull},\n", cases[c].name, (unsigned long long)h);
#else
        int ok = golden[c].hash == h && !strcmp(golden[c].name, cases[c].name);
        printf("%-4s %s\n", ok ? "OK" : "FAIL", cases[c].name);
        fail += !ok;
#endif
    }
#ifdef GOLDEN_GEN
    printf("};\n");
#endif
    return fail != 0;
}
