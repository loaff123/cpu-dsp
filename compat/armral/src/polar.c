/* Polar coding in ArmRAL conventions (packed bits, int8 LLRs). Decoder:
 * cpu-fec's fast-SSCL list decoder. Code construction follows TS 38.212
 * 5.3.1.2 (see docs/compatibility.md for the one place ArmRAL differs). */
#include <stdlib.h>
#include "compat_int.h"
#include "nr5g/nr5g.h"
#include "nr5g/tables.h"
#include "polar_qn.h"                    /* cpu-fec: Q_0^{N-1} per N */

static int log2n(uint32_t n)
{
    for (int i = 5; i <= 10; i++)
        if (n == (1u << i))
            return i;
    return -1;
}

static int popc(unsigned x) { return __builtin_popcount(x); }

/* The last frozen-mask parameters of this thread: the decoder uses them to
 * let cpu-fec cache the code construction and its decoding schedule
 * (verified against the mask it is given, so any mask still works). */
static __thread struct { uint32_t n, e, k, npc, wm; } mask_params[4];
static __thread unsigned mask_next;

armral_status armral_polar_frozen_mask(uint32_t n, uint32_t e, uint32_t k, uint32_t n_pc,
                                       uint32_t n_pc_wm, uint8_t *frozen)
{
    for (unsigned i = 0; i < 4; i++)
        if (mask_params[i].n == n && mask_params[i].e == e && mask_params[i].k == k &&
            mask_params[i].npc == n_pc && mask_params[i].wm == n_pc_wm)
            goto known;
    mask_params[mask_next & 3].n = n;
    mask_params[mask_next & 3].e = e;
    mask_params[mask_next & 3].k = k;
    mask_params[mask_next & 3].npc = n_pc;
    mask_params[mask_next & 3].wm = n_pc_wm;
    mask_next++;
known:;
    int ln = log2n(n);
    /* like ArmRAL, only n and the parity-bit combination are checked */
    if (ln < 0 || !frozen || !((n_pc == 0 && n_pc_wm == 0) || (n_pc == 3 && n_pc_wm <= 1)))
        return ARMRAL_ARGUMENT_ERROR;
    const uint32_t N = n, B = N / 32;
    uint8_t ftmp[1024] = {0};
    if (e < N) {
        if (16 * k <= 7 * e) {           /* puncturing */
            for (uint32_t i = 0; i < N - e; i++)
                ftmp[nr5g_subblock_pi[i / B] * B + i % B] = 1;
            uint32_t lim = 4 * e >= 3 * N ? 3 * (N / 4) - e / 2 : 9 * (N / 16) - e / 4;
            for (uint32_t i = 0; i < lim && i < N; i++)
                ftmp[i] = 1;
        } else {                         /* shortening */
            for (uint32_t i = e; i < N; i++)
                ftmp[nr5g_subblock_pi[i / B] * B + i % B] = 1;
        }
    }
    memset(frozen, ARMRAL_POLAR_FROZEN_BIT, N);
    const uint16_t *qn = polar_qn + polar_qn_off[ln - 5];
    uint16_t info[1024];
    uint32_t ni = 0;
    for (int i = (int)N - 1; i >= 0 && ni < k + n_pc; i--)
        if (!ftmp[qn[i]])
            info[ni++] = qn[i];          /* most reliable first */
    for (uint32_t i = 0; i < ni; i++)
        frozen[info[i]] = ARMRAL_POLAR_INFO_BIT;
    for (uint32_t i = 0; i < n_pc - n_pc_wm && i < ni; i++)
        frozen[info[ni - 1 - i]] = ARMRAL_POLAR_PARITY_BIT;
    if (n_pc_wm && ni > n_pc - n_pc_wm) {
        /* minimum row weight among the K most reliable (at least one) */
        int best = 0;
        for (uint32_t i = 1; i < k && i < ni - (n_pc - n_pc_wm); i++)
            if (popc(info[i]) < popc(info[best]))
                best = (int)i;
        frozen[info[best]] = ARMRAL_POLAR_PARITY_BIT;
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_polar_subchannel_interleave(uint32_t n, uint32_t kplus, const uint8_t *frozen,
                                                 const uint8_t *c, uint8_t *u)
{
    if (log2n(n) < 0 || !frozen || !u)   /* c is only read for information bits */
        return ARMRAL_ARGUMENT_ERROR;
    (void)kplus;
    unsigned y = 0;                      /* PC register, TS 38.212 5.3.1.2 */
    uint32_t src = 0;
    for (uint32_t i = 0; i < n; i += 8) {
        unsigned v = 0;
        for (int b = 0; b < 8; b++) {
            y = ((y << 1) | (y >> 4)) & 31;
            unsigned bit = 0;
            uint8_t f = frozen[i + b];
            if (f == ARMRAL_POLAR_INFO_BIT) {
                bit = (unsigned)ac_getbit(c, src++);
                y ^= bit;
            } else if (f == ARMRAL_POLAR_PARITY_BIT) {
                bit = y & 1;
            }
            v = v << 1 | bit;
        }
        u[i / 8] = (uint8_t)v;
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_polar_subchannel_deinterleave(uint32_t k, const uint8_t *frozen,
                                                   const uint8_t *u, uint8_t *c)
{
    if (!frozen || !u || !c)
        return ARMRAL_ARGUMENT_ERROR;
    uint32_t d = 0;
    unsigned v = 0;
    for (uint32_t i = 0; d < k; i++)
        if (frozen[i] == ARMRAL_POLAR_INFO_BIT) {
            v = v << 1 | (unsigned)ac_getbit(u, i);
            d++;
            if ((d & 7) == 0)
                c[d / 8 - 1] = (uint8_t)v;
        }
    if (d & 7)
        c[d / 8] = (uint8_t)(v << (8 - (d & 7)));
    return ARMRAL_SUCCESS;
}

static inline uint64_t load_be64(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return __builtin_bswap64(v);
}
static inline void store_be64(uint8_t *p, uint64_t v)
{
    v = __builtin_bswap64(v);
    memcpy(p, &v, 8);
}

/* d = u G_N on packed bits: index i at bit 63 - (i mod 64) of word i / 64;
 * stage s XORs index i + 2^s into index i (bit s of i clear). */
static void polar_xform(uint32_t n, const uint8_t *in, uint8_t *out)
{
    uint64_t w[16];
    uint32_t nw = n / 64;
    if (n == 32) {
        uint32_t x = (uint32_t)in[0] << 24 | (uint32_t)in[1] << 16 | (uint32_t)in[2] << 8 | in[3];
        x ^= (x << 1) & 0xaaaaaaaau;
        x ^= (x << 2) & 0xccccccccu;
        x ^= (x << 4) & 0xf0f0f0f0u;
        x ^= (x << 8) & 0xff00ff00u;
        x ^= (x << 16) & 0xffff0000u;
        out[0] = (uint8_t)(x >> 24); out[1] = (uint8_t)(x >> 16);
        out[2] = (uint8_t)(x >> 8); out[3] = (uint8_t)x;
        return;
    }
    for (uint32_t i = 0; i < nw; i++) {
        uint64_t x = load_be64(in + 8 * i);
        x ^= (x << 1) & 0xaaaaaaaaaaaaaaaaull;
        x ^= (x << 2) & 0xccccccccccccccccull;
        x ^= (x << 4) & 0xf0f0f0f0f0f0f0f0ull;
        x ^= (x << 8) & 0xff00ff00ff00ff00ull;
        x ^= (x << 16) & 0xffff0000ffff0000ull;
        x ^= (x << 32) & 0xffffffff00000000ull;
        w[i] = x;
    }
    for (uint32_t h = 1; h < nw; h <<= 1)
        for (uint32_t i = 0; i < nw; i++)
            if (!(i & h))
                w[i] ^= w[i | h];
    for (uint32_t i = 0; i < nw; i++)
        store_be64(out + 8 * i, w[i]);
}

/* out of line, so that the call to the ArmRAL-derived encoder needs no frame */
static __attribute__((noinline)) armral_status polar_encode(uint32_t n, const uint8_t *u, uint8_t *d)
{
    if (log2n(n) < 0 || !u || !d)
        return ARMRAL_ARGUMENT_ERROR;
    polar_xform(n, u, d);
    return ARMRAL_SUCCESS;
}

armral_status armral_polar_encode_block(uint32_t n, const uint8_t *p_u_seq_in, uint8_t *p_d_seq_out)
{
    AC_TP_USE(n >= 32 && n <= 1024 && !(n & (n - 1)) && p_u_seq_in && p_d_seq_out,
              cpudsp_armral_polar_encode_block(n, p_u_seq_in, p_d_seq_out));
    return polar_encode(n, p_u_seq_in, p_d_seq_out);
}

/* ---- decoder ---- */
struct collect {
    uint8_t (*c)[1024];
    int max, got;
};

static int collect_fn(const uint8_t *c, int K, void *ctx)
{
    struct collect *x = ctx;
    if (x->got < x->max)
        memcpy(x->c[x->got++], c, (size_t)K);
    return 0;                            /* ask for every path, best first */
}

armral_status armral_polar_decode_block(uint32_t n, const uint8_t *frozen, uint32_t l,
                                        const int8_t *p_llr_in, uint8_t *p_u_seq_out)
{
    int ln = log2n(n);
    if (ln < 0 || !frozen || !p_llr_in || !p_u_seq_out || (l != 1 && l != 2 && l != 4 && l != 8))
        return ARMRAL_ARGUMENT_ERROR;
    AC_TP_USE(AC_TP_ALL, cpudsp_armral_polar_decode_block(n, frozen, l, p_llr_in, p_u_seq_out));
    struct nr5g_polar_dec *dec = ac_polar_dec((int)l);
    if (!dec)
        return ARMRAL_FAIL;
    /* a construction cpu-fec can cache (schedule reused between calls) */
    const struct nr5g_polar *cached = NULL;
    for (unsigned i = 0; i < 4 && !cached; i++) {
        if (mask_params[i].n != n)
            continue;
        const struct nr5g_polar *c = nr5g_polar_dec_code(dec, (int)mask_params[i].k, (int)mask_params[i].e,
                                                         ln, 0, 0, (int)mask_params[i].npc,
                                                         (int)mask_params[i].wm);
        if (!c || c->N != n)
            continue;
        uint32_t j = 0;
        for (; j < n; j++) {
            uint8_t f = frozen[j];
            uint8_t kd = f == ARMRAL_POLAR_INFO_BIT ? 1 : f == ARMRAL_POLAR_PARITY_BIT ? 2 : 0;
            if (c->kind[j] != kd)
                break;
        }
        if (j == n)
            cached = c;
    }
    struct nr5g_polar *p = cached ? (struct nr5g_polar *)cached : ac_scratch(1, sizeof *p);
    if (!p)
        return ARMRAL_FAIL;
    if (!cached) {
        memset(p, 0, offsetof(struct nr5g_polar, kind));
        int K = 0, npc = 0;
        for (uint32_t i = 0; i < n; i++) {
            uint8_t f = frozen[i];
            p->kind[i] = f == ARMRAL_POLAR_INFO_BIT ? 1 : f == ARMRAL_POLAR_PARITY_BIT ? 2 : 0;
            K += f == ARMRAL_POLAR_INFO_BIT;
            npc += f == ARMRAL_POLAR_PARITY_BIT;
        }
        if (K == 0)
            return ARMRAL_ARGUMENT_ERROR;
        p->K = (uint16_t)K;
        p->E = (uint16_t)n;
        p->N = (uint16_t)n;
        p->n = (uint8_t)ln;
        p->nmax = 10;
        p->n_pc = (uint8_t)npc;
    }
    int16_t llr[1024];
    for (uint32_t i = 0; i < n; i++)
        llr[i] = p_llr_in[i] == -128 ? -127 : p_llr_in[i];
    static __thread uint8_t cand[8][1024];
    struct collect x = {cand, (int)l, 0};
    uint8_t best[1024];
    nr5g_polar_decode(dec, p, llr, collect_fn, &x, best);
    if (x.got == 0) {
        memcpy(cand[0], best, (size_t)p->K);
        x.got = 1;
    }
    /* Rebuild each candidate's u (frozen 0, PC bits from the register). */
    for (uint32_t c = 0; c < l; c++) {
        const uint8_t *b = cand[c < (uint32_t)x.got ? c : (uint32_t)x.got - 1];
        uint8_t *u = p_u_seq_out + c * (n / 8);
        unsigned y = 0;
        int k = 0;
        for (uint32_t i = 0; i < n; i += 8) {
            unsigned v = 0;
            for (int j = 0; j < 8; j++) {
                y = ((y << 1) | (y >> 4)) & 31;
                unsigned bit = 0;
                if (p->kind[i + j] == 1) {
                    bit = b[k++];
                    y ^= bit;
                } else if (p->kind[i + j] == 2) {
                    bit = y & 1;
                }
                v = v << 1 | bit;
            }
            u[i / 8] = (uint8_t)v;
        }
    }
    return ARMRAL_SUCCESS;
}

/* ---- rate matching (5.4.1) ---- */
static int rm_check(uint32_t n, uint32_t e, uint32_t k)
{
    return log2n(n) >= 0 && e > 0 && k > 0 && e <= 8192;
}

/* source index in the sub-block interleaved y for output position t < e */
static inline uint32_t sel_index(uint32_t n, uint32_t e, uint32_t k, uint32_t t)
{
    if (e >= n)
        return t % n;
    return 16 * k <= 7 * e ? t + n - e : t;
}
static inline uint32_t sbi(uint32_t n, uint32_t y)  /* y[y] = d[sbi(y)] */
{
    uint32_t B = n / 32;
    return nr5g_subblock_pi[y / B] * B + y % B;
}

static int tri_size(uint32_t e)
{
    int T = 0;
    while ((uint32_t)(T * (T + 1) / 2) < e)
        T++;
    return T;
}

static armral_status rate_match(uint32_t n, uint32_t e, uint32_t k, armral_polar_ibil_type i_bil,
                                const uint8_t *d, uint8_t *f, uint8_t *ebuf)
{
    if (!rm_check(n, e, k) || !d || !f || !ebuf)
        return ARMRAL_ARGUMENT_ERROR;
    uint8_t *o = i_bil ? ebuf : f;
    memset(o, 0, (e + 7) / 8);
    for (uint32_t t = 0; t < e; t++)
        if (ac_getbit(d, sbi(n, sel_index(n, e, k, t))))
            o[t >> 3] |= (uint8_t)(0x80u >> (t & 7));
    if (i_bil) {
        memset(f, 0, (e + 7) / 8);
        int T = tri_size(e);
        uint32_t q = 0;
        for (int j = 0; j < T; j++)
            for (int i = 0; i < T - j; i++) {
                uint32_t idx = (uint32_t)(i * T - i * (i - 1) / 2 + j);
                if (idx < e) {
                    if (ac_getbit(ebuf, idx))
                        f[q >> 3] |= (uint8_t)(0x80u >> (q & 7));
                    q++;
                }
            }
    }
    return ARMRAL_SUCCESS;
}

armral_status armral_polar_rate_matching(uint32_t n, uint32_t e, uint32_t k,
                                         armral_polar_ibil_type i_bil, const uint8_t *p_d_seq_in,
                                         uint8_t *p_f_seq_out)
{
    uint8_t ebuf[1024 + 16];
    return rate_match(n, e, k, i_bil, p_d_seq_in, p_f_seq_out, ebuf);
}

armral_status armral_polar_rate_matching_noalloc(uint32_t n, uint32_t e, uint32_t k,
                                                 armral_polar_ibil_type i_bil,
                                                 const uint8_t *p_d_seq_in, uint8_t *p_f_seq_out,
                                                 void *buffer)
{
    uint8_t ebuf[1024 + 16];
    (void)buffer;
    return rate_match(n, e, k, i_bil, p_d_seq_in, p_f_seq_out, ebuf);
}

static armral_status rate_recover(uint32_t n, uint32_t e, uint32_t k, armral_polar_ibil_type i_bil,
                                  const int8_t *in, int8_t *out)
{
    if (!rm_check(n, e, k) || !in || !out)
        return ARMRAL_ARGUMENT_ERROR;
    int8_t ebuf[8192], y[1024];
    const int8_t *x = in;
    if (i_bil) {
        int T = tri_size(e);
        uint32_t q = 0;
        for (int j = 0; j < T; j++)
            for (int i = 0; i < T - j; i++) {
                uint32_t idx = (uint32_t)(i * T - i * (i - 1) / 2 + j);
                if (idx < e)
                    ebuf[idx] = in[q++];
            }
        x = ebuf;
    }
    if (e >= n) {
        memcpy(y, x, n);
        for (uint32_t t = n; t < e; t++)
            y[t % n] = ac_sat8(y[t % n] + x[t]);
    } else if (16 * k <= 7 * e) {
        memset(y, 0, n - e);
        memcpy(y + n - e, x, e);
    } else {
        memcpy(y, x, e);
        memset(y + e, 127, n - e);
    }
    const uint32_t B = n / 32;
    for (uint32_t i = 0; i < 32; i++)
        memcpy(out + nr5g_subblock_pi[i] * B, y + i * B, B);
    return ARMRAL_SUCCESS;
}

armral_status armral_polar_rate_recovery(uint32_t n, uint32_t e, uint32_t k,
                                         armral_polar_ibil_type i_bil, const int8_t *p_llr_in,
                                         int8_t *p_llr_out)
{
    AC_TP_USE(AC_TP_ALL, cpudsp_armral_polar_rate_recovery(n, e, k, i_bil, p_llr_in, p_llr_out));
    return rate_recover(n, e, k, i_bil, p_llr_in, p_llr_out);
}

armral_status armral_polar_rate_recovery_noalloc(uint32_t n, uint32_t e, uint32_t k,
                                                 armral_polar_ibil_type i_bil,
                                                 const int8_t *p_llr_in, int8_t *p_llr_out,
                                                 void *buffer)
{
    (void)buffer;
    return rate_recover(n, e, k, i_bil, p_llr_in, p_llr_out);
}

/* ---- legacy CRC24B attachment / check ---- */
armral_status armral_polar_crc_attachment(const uint8_t *data_in, uint32_t a, uint8_t *data_out)
{
    if (!data_in || !data_out || a == 0)
        return ARMRAL_ARGUMENT_ERROR;
    uint32_t r = ac_crc_bits(ARMRAL_CRC_24B, data_in, a);
    memset(data_out, 0, (a + 24 + 7) / 8);
    ac_copy_bits(data_out, 0, data_in, 0, a);
    for (int i = 0; i < 24; i++)
        ac_setbit(data_out, a + (uint32_t)i, (r >> (23 - i)) & 1);
    return ARMRAL_SUCCESS;
}

armral_status armral_polar_crc_attachment_noalloc(const uint8_t *data_in, uint32_t a,
                                                  uint8_t *data_out, void *buffer)
{
    (void)buffer;
    return armral_polar_crc_attachment(data_in, a, data_out);
}

uint32_t armral_polar_crc_attachment_noalloc_buffer_size(uint32_t a)
{
    return (a + 127) / 128 * 16;
}

bool armral_polar_crc_check(const uint8_t *data_in, uint32_t k)
{
    return data_in && ac_crc_bits(ARMRAL_CRC_24B, data_in, k) == 0;
}

bool armral_polar_crc_check_noalloc(const uint8_t *data_in, uint32_t k, void *buffer)
{
    (void)buffer;
    return armral_polar_crc_check(data_in, k);
}

uint32_t armral_polar_crc_check_noalloc_buffer_size(uint32_t k)
{
    return (k + 127) / 128 * 16;
}
