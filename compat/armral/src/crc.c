/* CRC (TS 38.212 5.1) on cpu-fec's carry-less multiply CRC. */
#include "compat_int.h"
#include "nr5g/nr5g.h"

static const struct { enum nr5g_crc_type t; uint8_t len; uint32_t poly; } crcs[6] = {
    [ARMRAL_CRC_6] = {NR5G_CRC6, 6, 0x21},
    [ARMRAL_CRC_11] = {NR5G_CRC11, 11, 0x621},
    [ARMRAL_CRC_16] = {NR5G_CRC16, 16, 0x1021},
    [ARMRAL_CRC_24A] = {NR5G_CRC24A, 24, 0x864cfb},
    [ARMRAL_CRC_24B] = {NR5G_CRC24B, 24, 0x800063},
    [ARMRAL_CRC_24C] = {NR5G_CRC24C, 24, 0xb2b117},
};

int ac_crc_len(armral_crc_type t) { return crcs[t].len; }

/* Whole bytes with cpu-fec, then the last nbits % 8 bits one at a time. */
uint32_t ac_crc_bits(armral_crc_type t, const uint8_t *p, uint32_t nbits)
{
    uint32_t nb = nbits >> 3, L = crcs[t].len, top = 1u << (L - 1), mask = (top << 1) - 1;
    uint32_t r = nb ? nr5g_crc_packed(crcs[t].t, p, nb) : 0;
    for (uint32_t i = nb * 8; i < nbits; i++) {
        uint32_t fb = ((r & top) != 0) ^ (uint32_t)ac_getbit(p, i);
        r = (r << 1) & mask;
        if (fb)
            r ^= crcs[t].poly;
    }
    return r;
}

static int valid(armral_crc_type t) { return (unsigned)t <= ARMRAL_CRC_24C; }

armral_status armral_crc_compute(armral_crc_type type, uint32_t nbits, const uint8_t *input,
                                 uint64_t *crc)
{
    if (!crc || (!input && nbits) || !valid(type))
        return ARMRAL_ARGUMENT_ERROR;
    *crc = ac_crc_bits(type, input, nbits);
    return ARMRAL_SUCCESS;
}

armral_status armral_crc_attach(armral_crc_type type, uint32_t nbits, uint8_t *input)
{
    if (!input || !valid(type))
        return ARMRAL_ARGUMENT_ERROR;
    uint32_t r = ac_crc_bits(type, input, nbits), L = crcs[type].len;
    for (uint32_t i = 0; i < L; i++)
        ac_setbit(input, nbits + i, (r >> (L - 1 - i)) & 1);
    return ARMRAL_SUCCESS;
}

/* Legacy forms: size bytes; "be" is natural byte order, "le" reverses the
 * bytes of every 64-bit word. */
static void legacy(armral_crc_type t, int le, uint32_t size, const uint64_t *input, uint64_t *crc)
{
    const uint8_t *p = (const uint8_t *)input;
    if (!le) {
        *crc = size ? nr5g_crc_packed(crcs[t].t, p, size) : 0;
        return;
    }
    uint8_t buf[256];
    uint32_t r = 0, L = crcs[t].len, top = 1u << (L - 1), mask = (top << 1) - 1;
    uint32_t done = 0;
    while (done < size) {
        uint32_t n = size - done < sizeof buf ? size - done : (uint32_t)sizeof buf;
        for (uint32_t i = 0; i < n; i++) {
            uint32_t j = done + i;
            buf[i] = p[(j & ~7u) + 7 - (j & 7)];
        }
        /* continue the register over n more bytes: r * x^(8n) + crc(buf) */
        uint32_t c = nr5g_crc_packed(crcs[t].t, buf, n);
        for (uint32_t i = 0; i < 8 * n; i++)
            r = ((r << 1) & mask) ^ ((r & top) ? crcs[t].poly : 0);
        r ^= c;
        done += n;
    }
    *crc = r;
}

#define LEGACY(name, T)                                                                     \
    armral_status armral_##name##_le(uint32_t size, const uint64_t *input, uint64_t *crc)   \
    {                                                                                       \
        legacy(T, 1, size, input, crc);                                                     \
        return ARMRAL_SUCCESS;                                                              \
    }                                                                                       \
    armral_status armral_##name##_be(uint32_t size, const uint64_t *input, uint64_t *crc)   \
    {                                                                                       \
        legacy(T, 0, size, input, crc);                                                     \
        return ARMRAL_SUCCESS;                                                              \
    }
LEGACY(crc24_a, ARMRAL_CRC_24A)
LEGACY(crc24_b, ARMRAL_CRC_24B)
LEGACY(crc24_c, ARMRAL_CRC_24C)
LEGACY(crc16, ARMRAL_CRC_16)
LEGACY(crc11, ARMRAL_CRC_11)
LEGACY(crc6, ARMRAL_CRC_6)
