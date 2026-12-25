/* 5G NR LDPC in ArmRAL conventions, backed by cpu-fec (encoder, decoder).
 *
 * Rate matching / recovery follow TS 38.212 5.4.2 exactly, including a
 * limited buffer (nref): Ncb = min(N, nref), k0 = floor(c Ncb / (n Z)) Z,
 * and the circular buffer wraps at Ncb. ArmRAL 26.10 computes k0 as
 * c Z (Ncb / N) with integer division (0 for rv > 0 when Ncb < N) and wraps
 * at N; the two agree whenever Ncb = N. See docs/compatibility.md. */
#include <pthread.h>
#include <stdlib.h>
#include "compat_int.h"
#include "nr5g/nr5g.h"
#include "nr5g/tables.h"

static int lift_index(uint32_t z)
{
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
            if (nr5g_lift_sets[i][j] == z)
                return i;
    return -1;
}

/* cpu-fec segment description of one code block of K = kb z bits. */
static int make_seg(armral_ldpc_graph_t bg, uint32_t z, uint32_t F, struct nr5g_ldpc_seg *s)
{
    int ils = lift_index(z);
    if ((bg != LDPC_BASE_GRAPH_1 && bg != LDPC_BASE_GRAPH_2) || ils < 0)
        return -1;
    uint32_t kb = bg == LDPC_BASE_GRAPH_1 ? 22 : 10;
    if (F >= (kb - 2) * z)
        return -1;
    memset(s, 0, sizeof *s);
    s->bg = bg == LDPC_BASE_GRAPH_1 ? 1 : 2;
    s->Z = (uint16_t)z;
    s->i_ls = (uint8_t)ils;
    s->C = 1;
    s->K = (uint16_t)(kb * z);
    s->F = (uint16_t)F;
    s->K_prime = (uint16_t)(s->K - F);
    s->L = 0;
    s->N = (bg == LDPC_BASE_GRAPH_1 ? 66 : 50) * z;
    return 0;
}

/* ---- base graphs in ArmRAL's compressed-row layout ---- */
static uint32_t bg_rs[2][47], bg_col[2][NR5G_BG1_NNZ], bg_sh[2][NR5G_BG1_NNZ * 8];
static armral_ldpc_base_graph_t bgs[2];
static pthread_once_t bg_once = PTHREAD_ONCE_INIT;

static void bg_build(void)
{
    for (int g = 0; g < 2; g++) {
        const struct nr5g_bg_edge *e = g ? nr5g_bg2_edges : nr5g_bg1_edges;
        int nnz = g ? NR5G_BG2_NNZ : NR5G_BG1_NNZ, rows = g ? NR5G_BG2_ROWS : NR5G_BG1_ROWS;
        for (int r = 0, i = 0; r <= rows; r++) {
            bg_rs[g][r] = (uint32_t)i;
            while (i < nnz && e[i].row == r)
                i++;
        }
        for (int r = 0; r < rows; r++) {
            uint32_t s = bg_rs[g][r], nc = bg_rs[g][r + 1] - s;
            for (uint32_t j = 0; j < nc; j++) {
                bg_col[g][s + j] = e[s + j].col;
                for (int l = 0; l < 8; l++)
                    bg_sh[g][s * 8 + l * nc + j] = e[s + j].v[l];
            }
        }
        bgs[g].nrows = (uint32_t)rows;
        bgs[g].nmessage_bits = g ? 10 : 22;
        bgs[g].ncodeword_bits = g ? 50 : 66;
        bgs[g].row_start_inds = bg_rs[g];
        bgs[g].col_inds = bg_col[g];
        bgs[g].shifts = bg_sh[g];
    }
}

const armral_ldpc_base_graph_t *armral_ldpc_get_base_graph(armral_ldpc_graph_t bg)
{
    pthread_once(&bg_once, bg_build);
    return &bgs[bg == LDPC_BASE_GRAPH_1 ? 0 : 1];
}

/* ---- encoder ---- */
static armral_status encode(const uint8_t *in, armral_ldpc_graph_t bg, uint32_t z, uint32_t F,
                            uint8_t *out, uint8_t *c)
{
    struct nr5g_ldpc_seg s;
    if (!in || !out || make_seg(bg, z, F, &s))
        return ARMRAL_ARGUMENT_ERROR;
    uint32_t kp = s.K_prime, kbytes = (s.K + 7u) / 8;
    memcpy(c, in, (kp + 7) / 8);
    if (kp & 7)
        c[kp / 8] &= (uint8_t)(0xff00u >> (kp & 7));
    memset(c + (kp + 7) / 8, 0, kbytes - (kp + 7) / 8);
    nr5g_ldpc_encode_packed(&s, c, out);
    return ARMRAL_SUCCESS;
}

armral_status armral_ldpc_encode_block(const uint8_t *data_in, armral_ldpc_graph_t bg, uint32_t z,
                                       uint32_t len_filler_bits, uint8_t *data_out)
{
    uint8_t c[8448 / 8 + 16];
    return encode(data_in, bg, z, len_filler_bits, data_out, c);
}

armral_status armral_ldpc_encode_block_noalloc(const uint8_t *data_in, armral_ldpc_graph_t bg,
                                               uint32_t z, uint32_t len_filler_bits,
                                               uint8_t *data_out, void *buffer)
{
    if (!buffer)
        return ARMRAL_ARGUMENT_ERROR;
    return encode(data_in, bg, z, len_filler_bits, data_out, buffer);
}

uint32_t armral_ldpc_encode_block_noalloc_buffer_size(armral_ldpc_graph_t bg, uint32_t z,
                                                      uint32_t len_filler_bits)
{
    (void)len_filler_bits;
    return ((bg == LDPC_BASE_GRAPH_1 ? 22 : 10) * z + 7) / 8 + 16;
}

/* ---- decoder ---- */
static int opt_group(uint32_t o, uint32_t a, uint32_t b, int dflt)
{
    o &= a | b;
    return o == 0 ? dflt : o == a ? 1 : o == b ? 0 : -1;
}

static armral_status decode(uint32_t n, const int8_t *llrs, armral_ldpc_graph_t bg, uint32_t z,
                            uint32_t F, uint8_t *out, uint32_t its_max, uint32_t *its_out,
                            uint32_t options)
{
    struct nr5g_ldpc_seg s;
    if (!llrs || !out || !its_out || make_seg(bg, z, F, &s))
        return ARMRAL_ARGUMENT_ERROR;
    uint32_t crcm = options & (ARMRAL_LDPC_CRC_NO | ARMRAL_LDPC_CRC_16 | ARMRAL_LDPC_CRC_24A |
                               ARMRAL_LDPC_CRC_24B);
    int crc = -1;                        /* -1: none */
    switch (crcm) {
    case 0: case ARMRAL_LDPC_CRC_NO: break;
    case ARMRAL_LDPC_CRC_16: crc = ARMRAL_CRC_16; break;
    case ARMRAL_LDPC_CRC_24A: crc = ARMRAL_CRC_24A; break;
    case ARMRAL_LDPC_CRC_24B: crc = ARMRAL_CRC_24B; break;
    default: return ARMRAL_ARGUMENT_ERROR;
    }
    int every = opt_group(options, ARMRAL_LDPC_CRC_EVERY_ITER, ARMRAL_LDPC_CRC_END_ITER, 1);
    int implicit = opt_group(options, ARMRAL_LDPC_FILLER_BITS_IMPLICIT,
                             ARMRAL_LDPC_FILLER_BITS_EXPLICIT, 0);
    int parity = opt_group(options, ARMRAL_LDPC_PARITY_CHECK_ENABLE,
                           ARMRAL_LDPC_PARITY_CHECK_DISABLE, 1);
    if (every < 0 || implicit < 0 || parity < 0)
        return ARMRAL_ARGUMENT_ERROR;
    const uint32_t kb = s.bg == 1 ? 22 : 10, N = s.N;
    const uint32_t nn = implicit ? n + F : n;
    if (nn <= z * (kb - 2) || nn > N)
        return ARMRAL_ARGUMENT_ERROR;
    if (its_max == 0) {
        *its_out = 0;
        return ARMRAL_FAIL;
    }
    struct nr5g_ldpc_dec *dec = ac_ldpc_dec();
    int8_t *w = ac_scratch(0, N + 64);
    uint8_t *c = ac_scratch(1, s.K + 64);
    if (!dec || !w || !c)
        return ARMRAL_FAIL;
    const uint32_t flo = s.K_prime - 2 * z;  /* first filler position in w */
    if (implicit && F) {
        memcpy(w, llrs, flo);
        memset(w + flo, 127, F);
        memcpy(w + flo + F, llrs + flo, n - flo);
    } else {
        memcpy(w, llrs, n);
    }
    memset(w + nn, 0, N - nn);
    for (uint32_t i = 0; i < nn; i++)    /* the decoder does not use -128 */
        if (w[i] == -128)
            w[i] = -127;
    struct nr5g_ldpc_dec_cfg cfg = {
        .max_iter = (int)its_max, .offset = 2, .n_rx = nn,
        .fixed_iter = !parity && crc < 0,
    };
    int it = nr5g_ldpc_decode(dec, &s, &cfg, w, c);
    *its_out = (uint32_t)(it < 0 ? -it : it);
    nr5g_pack(c, out, s.K_prime);
    if (it > 0 && parity)
        return ARMRAL_SUCCESS;           /* converged: as ArmRAL, no CRC verdict needed */
    if (crc < 0)
        return ARMRAL_SUCCESS;
    (void)every;                         /* CRC is checked once, after decoding */
    return ac_crc_bits((armral_crc_type)crc, out, s.K_prime) == 0 ? ARMRAL_SUCCESS : ARMRAL_FAIL;
}

armral_status armral_ldpc_decode_block(uint32_t n, const int8_t *llrs, armral_ldpc_graph_t bg,
                                       uint32_t z, uint32_t len_filler_bits, uint8_t *data_out,
                                       uint32_t its_max, uint32_t *its_out, uint32_t options)
{
    return decode(n, llrs, bg, z, len_filler_bits, data_out, its_max, its_out, options);
}

armral_status armral_ldpc_decode_block_noalloc(uint32_t n, const int8_t *llrs,
                                               armral_ldpc_graph_t bg, uint32_t z,
                                               uint32_t len_filler_bits, uint8_t *data_out,
                                               uint32_t its_max, uint32_t *its_out,
                                               uint32_t options, void *buffer)
{
    (void)buffer;
    return decode(n, llrs, bg, z, len_filler_bits, data_out, its_max, its_out, options);
}

uint32_t armral_ldpc_decode_block_noalloc_buffer_size(armral_ldpc_graph_t bg, uint32_t z,
                                                      uint32_t its_max)
{
    (void)its_max;
    return (bg == LDPC_BASE_GRAPH_1 ? 68 : 52) * z + 64;
}

/* ---- rate matching (5.4.2) ---- */
struct rm {
    uint32_t N, Ncb, k0, E, Qm, flo, fhi;
};

static int rm_setup(armral_ldpc_graph_t bg, uint32_t z, uint32_t e, uint32_t nref, uint32_t F,
                    uint32_t k, uint32_t rv, armral_modulation_type mod, struct rm *r)
{
    static const uint8_t num[2][4] = {{0, 17, 33, 56}, {0, 13, 25, 43}};
    if ((bg != LDPC_BASE_GRAPH_1 && bg != LDPC_BASE_GRAPH_2) || lift_index(z) < 0 || rv > 3 ||
        (unsigned)mod > ARMRAL_MOD_256QAM || e == 0)
        return -1;
    const int g = bg == LDPC_BASE_GRAPH_1 ? 0 : 1;
    r->N = (g ? 50 : 66) * z;
    r->Ncb = nref && nref < r->N ? nref : r->N;
    r->k0 = (uint32_t)((uint64_t)num[g][rv] * r->Ncb / ((uint64_t)(g ? 50 : 66) * z)) * z;
    r->E = e;
    r->Qm = 2 + 2 * (uint32_t)mod;
    if (e % r->Qm || k < 2 * z + F || k > r->N)
        return -1;
    r->flo = k - 2 * z - F;
    r->fhi = k - 2 * z;
    if (r->fhi > r->Ncb || r->flo == r->Ncb)
        return -1;
    return 0;
}

/* Visit the circular buffer from k0 skipping filler: calls body for runs
 * (e index t, buffer position p, length len). */
#define RM_RUNS(r, BODY)                                                        \
    do {                                                                        \
        uint32_t t_ = 0, j_ = (r)->k0;                                          \
        while (t_ < (r)->E) {                                                   \
            if (j_ >= (r)->Ncb)                                                 \
                j_ = 0;                                                         \
            if (j_ >= (r)->flo && j_ < (r)->fhi) {                              \
                j_ = (r)->fhi;                                                  \
                continue;                                                       \
            }                                                                   \
            uint32_t end_ = j_ < (r)->flo ? (r)->flo : (r)->Ncb;                \
            uint32_t len_ = end_ - j_;                                          \
            if (len_ > (r)->E - t_)                                             \
                len_ = (r)->E - t_;                                             \
            { const uint32_t T = t_, P = j_, LEN = len_; BODY }                 \
            t_ += len_;                                                         \
            j_ += len_;                                                         \
        }                                                                       \
    } while (0)

static armral_status rate_match(armral_ldpc_graph_t bg, uint32_t z, uint32_t e, uint32_t nref,
                                uint32_t F, uint32_t k, uint32_t rv, armral_modulation_type mod,
                                const uint8_t *src, uint8_t *dst, uint8_t *sel)
{
    struct rm r;
    if (!src || !dst || rm_setup(bg, z, e, nref, F, k, rv, mod, &r))
        return ARMRAL_ARGUMENT_ERROR;
    struct nr5g_ldpc_seg sg;
    if (!make_seg(bg, z, F, &sg) && k == sg.K) {
        /* cpu-fec's byte-domain rate matcher between NEON unpack / pack */
        uint8_t *d = sel, *ev = sel + r.N + 64;
        struct nr5g_ldpc_rm rm = {.E = e, .Ncb = r.Ncb, .k0 = r.k0, .Qm = (uint8_t)r.Qm};
        nr5g_unpack(src, d, r.N);
        nr5g_ldpc_rate_match(&sg, &rm, d, ev);
        nr5g_pack(ev, dst, e);
        return ARMRAL_SUCCESS;
    }
    /* bit selection into sel (packed), then the Qm x E/Qm transpose */
    RM_RUNS(&r, { ac_copy_bits(sel, T, src, P, LEN); });
    const uint32_t Q = r.Qm, R = e / Q;
    memset(dst, 0, (e + 7) / 8);
    for (uint32_t j = 0; j < R; j++)
        for (uint32_t i = 0; i < Q; i++)
            if (ac_getbit(sel, i * R + j))
                dst[(j * Q + i) >> 3] |= (uint8_t)(0x80u >> ((j * Q + i) & 7));
    return ARMRAL_SUCCESS;
}

armral_status armral_ldpc_rate_matching(armral_ldpc_graph_t bg, uint32_t z, uint32_t e,
                                        uint32_t nref, uint32_t len_filler_bits, uint32_t k,
                                        uint32_t rv, armral_modulation_type mod,
                                        const uint8_t *src, uint8_t *dst)
{
    uint8_t *sel = ac_scratch(2, 68 * 384 + e + 256);
    if (!sel)
        return ARMRAL_FAIL;
    return rate_match(bg, z, e, nref, len_filler_bits, k, rv, mod, src, dst, sel);
}

armral_status armral_ldpc_rate_matching_noalloc(armral_ldpc_graph_t bg, uint32_t z, uint32_t e,
                                                uint32_t nref, uint32_t len_filler_bits,
                                                uint32_t k, uint32_t rv,
                                                armral_modulation_type mod, const uint8_t *src,
                                                uint8_t *dst, void *buffer)
{
    if (!buffer)
        return ARMRAL_ARGUMENT_ERROR;
    return rate_match(bg, z, e, nref, len_filler_bits, k, rv, mod, src, dst, buffer);
}

/* ---- rate recovery ---- */
static void deinterleave(const int8_t *e, int8_t *t, uint32_t E, uint32_t Q)
{
    const uint32_t R = E / Q;
    uint32_t j = 0;
#if AC_NEON
    if (Q == 2)
        for (; j + 16 <= R; j += 16) {
            int8x16x2_t v = vld2q_s8(e + 2 * j);
            vst1q_s8(t + j, v.val[0]);
            vst1q_s8(t + R + j, v.val[1]);
        }
    else if (Q == 4)
        for (; j + 16 <= R; j += 16) {
            int8x16x4_t v = vld4q_s8(e + 4 * j);
            for (int i = 0; i < 4; i++)
                vst1q_s8(t + i * R + j, v.val[i]);
        }
#endif
    for (; j < R; j++)
        for (uint32_t i = 0; i < Q; i++)
            t[i * R + j] = e[j * Q + i];
}

static inline void add_sat(int8_t *w, const int8_t *x, uint32_t n)
{
    uint32_t i = 0;
#if AC_NEON
    for (; i + 16 <= n; i += 16)
        vst1q_s8(w + i, vqaddq_s8(vld1q_s8(w + i), vld1q_s8(x + i)));
#endif
    for (; i < n; i++)
        w[i] = ac_sat8(w[i] + x[i]);
}

static armral_status rate_recover(armral_ldpc_graph_t bg, uint32_t z, uint32_t e, uint32_t nref,
                                  uint32_t F, uint32_t k, uint32_t rv, armral_modulation_type mod,
                                  const int8_t *src, int8_t *dst, int8_t *t)
{
    struct rm r;
    if (!src || !dst || rm_setup(bg, z, e, nref, F, k, rv, mod, &r))
        return ARMRAL_ARGUMENT_ERROR;
    deinterleave(src, t, e, r.Qm);
    /* first pass over the buffer overwrites, repetitions combine */
    uint32_t first = r.Ncb - (r.fhi - r.flo);
    RM_RUNS(&r, {
        uint32_t ov = T < first ? (first - T < LEN ? first - T : LEN) : 0;
        if (ov)
            memcpy(dst + P, t + T, ov);
        if (LEN > ov)
            add_sat(dst + P + ov, t + T + ov, LEN - ov);
    });
    memset(dst + r.flo, 127, r.fhi - r.flo);
    return ARMRAL_SUCCESS;
}

armral_status armral_ldpc_rate_recovery(armral_ldpc_graph_t bg, uint32_t z, uint32_t e,
                                        uint32_t nref, uint32_t len_filler_bits, uint32_t k,
                                        uint32_t rv, armral_modulation_type mod,
                                        const int8_t *src, int8_t *dst)
{
    int8_t *t = ac_scratch(2, e + 16);
    if (!t)
        return ARMRAL_FAIL;
    return rate_recover(bg, z, e, nref, len_filler_bits, k, rv, mod, src, dst, t);
}

armral_status armral_ldpc_rate_recovery_noalloc(armral_ldpc_graph_t bg, uint32_t z, uint32_t e,
                                                uint32_t nref, uint32_t len_filler_bits,
                                                uint32_t k, uint32_t rv,
                                                armral_modulation_type mod, const int8_t *src,
                                                int8_t *dst, void *buffer)
{
    if (!buffer)
        return ARMRAL_ARGUMENT_ERROR;
    return rate_recover(bg, z, e, nref, len_filler_bits, k, rv, mod, src, dst, buffer);
}
