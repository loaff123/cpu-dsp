/* Input of tools/gen_qam_a55.py: the NEON QAM kernels (cs16 -> int8,
 * block noise variance, scale exponent 0), one global function per
 * modulation, compiled by GCC; the generator reschedules their loops for
 * the Cortex-A55. Not part of the library build. */
#include "../src/demod_qam.c"

#define W(M)                                                                                  \
    void dsp_qam_a55_m##M(const dsp_cs16_t *restrict x, size_t n, int16_t scale, int8_t *restrict llr) \
    {                                                                                         \
        struct qscale sc = {scale, 0};                                                        \
        qam_neon16(&dsp_qam_par[M], x, n, sc, NULL, 0, llr, 0, M, 0, QU16_##M);              \
    }
W(2)
W(3)
W(4)
