/* The two generated-kernel sets as tables (see fft_kset.h). */
#include "fft_internal.h"
#include "fft_kset.h"
#include "fft_a55.h"

void fft_a55_f32_mid4s4(const float *, float *, long, const float *, long, long);
void fft_a55_f32_mid4q(const float *, float *, long, const float *, long, long, long);
void fft_a55_f32_first4(const void *, float *, float *, long, const float *, long);
void fft_a55_f32_first4i(const void *, float *, float *, long, const float *, long);
void fft_a55_f32_last4(const float *, void *, long, long, long);
void fft_a55_f32_last4i(const float *, void *, long, long, long);
void fft_a55_f32_last8(const float *, void *, long, long, long);
void fft_a55_f32_last8i(const float *, void *, long, long, long);
void fft_a55_f32_mid3s4(const float *, float *, long, const float *, long, long);
void fft_a55_f32_mid3q(const float *, float *, long, const float *, long, long, long);
void fft_a55_f32_last3(const float *, void *, long, long, long);
void fft_a55_f32_last3i(const float *, void *, long, long, long);
void fft_a55_f32_mid5s4(const float *, float *, long, const float *, long, long);
void fft_a55_f32_mid5q(const float *, float *, long, const float *, long, long, long);
void fft_a55_f32_last5(const float *, void *, long, long, long);
void fft_a55_f32_last5i(const float *, void *, long, long, long);
void fft_a55_s16_first4_0(const int16_t *, int16_t *, int16_t *, long, const int16_t *, long);
void fft_a55_s16_first4_1(const int16_t *, int16_t *, int16_t *, long, const int16_t *, long);
void fft_a55_s16_first4i_0(const int16_t *, int16_t *, int16_t *, long, const int16_t *, long);
void fft_a55_s16_first4i_1(const int16_t *, int16_t *, int16_t *, long, const int16_t *, long);
void fft_a55_s16_mid4s4_0(const int16_t *, int16_t *, long, const int16_t *, long, long);
void fft_a55_s16_mid4s4_1(const int16_t *, int16_t *, long, const int16_t *, long, long);
void fft_a55_s16_mid4q_0(const int16_t *, int16_t *, long, const int16_t *, long, long, long);
void fft_a55_s16_mid4q_1(const int16_t *, int16_t *, long, const int16_t *, long, long, long);
void fft_a55_s16_last4_0(const int16_t *, int16_t *, long, long, long);
void fft_a55_s16_last4_1(const int16_t *, int16_t *, long, long, long);
void fft_a55_s16_last4i_0(const int16_t *, int16_t *, long, long, long);
void fft_a55_s16_last4i_1(const int16_t *, int16_t *, long, long, long);
void fft_big_f32_mid4s4(const float *, float *, long, const float *, long, long);
void fft_big_f32_mid4q(const float *, float *, long, const float *, long, long, long);
void fft_big_f32_first4(const void *, float *, float *, long, const float *, long);
void fft_big_f32_first4i(const void *, float *, float *, long, const float *, long);
void fft_big_f32_last4(const float *, void *, long, long, long);
void fft_big_f32_last4i(const float *, void *, long, long, long);
void fft_big_f32_last8(const float *, void *, long, long, long);
void fft_big_f32_last8i(const float *, void *, long, long, long);
void fft_big_f32_mid3s4(const float *, float *, long, const float *, long, long);
void fft_big_f32_mid3q(const float *, float *, long, const float *, long, long, long);
void fft_big_f32_last3(const float *, void *, long, long, long);
void fft_big_f32_last3i(const float *, void *, long, long, long);
void fft_big_f32_mid5s4(const float *, float *, long, const float *, long, long);
void fft_big_f32_mid5q(const float *, float *, long, const float *, long, long, long);
void fft_big_f32_last5(const float *, void *, long, long, long);
void fft_big_f32_last5i(const float *, void *, long, long, long);
void fft_big_s16_first4_0(const int16_t *, int16_t *, int16_t *, long, const int16_t *, long);
void fft_big_s16_first4_1(const int16_t *, int16_t *, int16_t *, long, const int16_t *, long);
void fft_big_s16_first4i_0(const int16_t *, int16_t *, int16_t *, long, const int16_t *, long);
void fft_big_s16_first4i_1(const int16_t *, int16_t *, int16_t *, long, const int16_t *, long);
void fft_big_s16_mid4s4_0(const int16_t *, int16_t *, long, const int16_t *, long, long);
void fft_big_s16_mid4s4_1(const int16_t *, int16_t *, long, const int16_t *, long, long);
void fft_big_s16_mid4q_0(const int16_t *, int16_t *, long, const int16_t *, long, long, long);
void fft_big_s16_mid4q_1(const int16_t *, int16_t *, long, const int16_t *, long, long, long);
void fft_big_s16_last4_0(const int16_t *, int16_t *, long, long, long);
void fft_big_s16_last4_1(const int16_t *, int16_t *, long, long, long);
void fft_big_s16_last4i_0(const int16_t *, int16_t *, long, long, long);
void fft_big_s16_last4i_1(const int16_t *, int16_t *, long, long, long);

const struct fft_kset fft_kset_a55 = {
    .f32_mid4s4 = fft_a55_f32_mid4s4,
    .f32_mid4q = fft_a55_f32_mid4q,
    .f32_first4 = fft_a55_f32_first4,
    .f32_first4i = fft_a55_f32_first4i,
    .f32_last4 = fft_a55_f32_last4,
    .f32_last4i = fft_a55_f32_last4i,
    .f32_last8 = fft_a55_f32_last8,
    .f32_last8i = fft_a55_f32_last8i,
    .f32_mid3s4 = fft_a55_f32_mid3s4,
    .f32_mid3q = fft_a55_f32_mid3q,
    .f32_last3 = fft_a55_f32_last3,
    .f32_last3i = fft_a55_f32_last3i,
    .f32_mid5s4 = fft_a55_f32_mid5s4,
    .f32_mid5q = fft_a55_f32_mid5q,
    .f32_last5 = fft_a55_f32_last5,
    .f32_last5i = fft_a55_f32_last5i,
    .s16_first4 = {fft_a55_s16_first4_0, fft_a55_s16_first4_1},
    .s16_first4i = {fft_a55_s16_first4i_0, fft_a55_s16_first4i_1},
    .s16_mid4s4 = {fft_a55_s16_mid4s4_0, fft_a55_s16_mid4s4_1},
    .s16_mid4q = {fft_a55_s16_mid4q_0, fft_a55_s16_mid4q_1},
    .s16_last4 = {fft_a55_s16_last4_0, fft_a55_s16_last4_1},
    .s16_last4i = {fft_a55_s16_last4i_0, fft_a55_s16_last4i_1},
    .m_f32_mid4s4 = FFT_A55_F32_MID4S4_MIN,
    .m_f32_mid4q = FFT_A55_F32_MID4Q_MIN,
    .m_f32_first4 = FFT_A55_F32_FIRST4_MIN,
    .m_f32_first4i = FFT_A55_F32_FIRST4I_MIN,
    .m_f32_last4 = FFT_A55_F32_LAST4_MIN,
    .m_f32_last4i = FFT_A55_F32_LAST4I_MIN,
    .m_f32_last8 = FFT_A55_F32_LAST8_MIN,
    .m_f32_last8i = FFT_A55_F32_LAST8I_MIN,
    .m_f32_mid3s4 = FFT_A55_F32_MID3S4_MIN,
    .m_f32_mid3q = FFT_A55_F32_MID3Q_MIN,
    .m_f32_last3 = FFT_A55_F32_LAST3_MIN,
    .m_f32_last3i = FFT_A55_F32_LAST3I_MIN,
    .m_f32_mid5s4 = FFT_A55_F32_MID5S4_MIN,
    .m_f32_mid5q = FFT_A55_F32_MID5Q_MIN,
    .m_f32_last5 = FFT_A55_F32_LAST5_MIN,
    .m_f32_last5i = FFT_A55_F32_LAST5I_MIN,
    .m_s16_first4 = FFT_A55_S16_FIRST4_0_MIN > FFT_A55_S16_FIRST4_1_MIN ? FFT_A55_S16_FIRST4_0_MIN : FFT_A55_S16_FIRST4_1_MIN,
    .m_s16_first4i = FFT_A55_S16_FIRST4I_0_MIN > FFT_A55_S16_FIRST4I_1_MIN ? FFT_A55_S16_FIRST4I_0_MIN : FFT_A55_S16_FIRST4I_1_MIN,
    .m_s16_mid4s4 = FFT_A55_S16_MID4S4_0_MIN > FFT_A55_S16_MID4S4_1_MIN ? FFT_A55_S16_MID4S4_0_MIN : FFT_A55_S16_MID4S4_1_MIN,
    .m_s16_mid4q = FFT_A55_S16_MID4Q_0_MIN > FFT_A55_S16_MID4Q_1_MIN ? FFT_A55_S16_MID4Q_0_MIN : FFT_A55_S16_MID4Q_1_MIN,
    .m_s16_last4 = FFT_A55_S16_LAST4_0_MIN > FFT_A55_S16_LAST4_1_MIN ? FFT_A55_S16_LAST4_0_MIN : FFT_A55_S16_LAST4_1_MIN,
    .m_s16_last4i = FFT_A55_S16_LAST4I_0_MIN > FFT_A55_S16_LAST4I_1_MIN ? FFT_A55_S16_LAST4I_0_MIN : FFT_A55_S16_LAST4I_1_MIN,
};

const struct fft_kset fft_kset_big = {
    .f32_mid4s4 = fft_big_f32_mid4s4,
    .f32_mid4q = fft_big_f32_mid4q,
    .f32_first4 = fft_big_f32_first4,
    .f32_first4i = fft_big_f32_first4i,
    .f32_last4 = fft_big_f32_last4,
    .f32_last4i = fft_big_f32_last4i,
    .f32_last8 = fft_big_f32_last8,
    .f32_last8i = fft_big_f32_last8i,
    .f32_mid3s4 = fft_big_f32_mid3s4,
    .f32_mid3q = fft_big_f32_mid3q,
    .f32_last3 = fft_big_f32_last3,
    .f32_last3i = fft_big_f32_last3i,
    .f32_mid5s4 = fft_big_f32_mid5s4,
    .f32_mid5q = fft_big_f32_mid5q,
    .f32_last5 = fft_big_f32_last5,
    .f32_last5i = fft_big_f32_last5i,
    .s16_first4 = {fft_big_s16_first4_0, fft_big_s16_first4_1},
    .s16_first4i = {fft_big_s16_first4i_0, fft_big_s16_first4i_1},
    .s16_mid4s4 = {fft_big_s16_mid4s4_0, fft_big_s16_mid4s4_1},
    .s16_mid4q = {fft_big_s16_mid4q_0, fft_big_s16_mid4q_1},
    .s16_last4 = {fft_big_s16_last4_0, fft_big_s16_last4_1},
    .s16_last4i = {fft_big_s16_last4i_0, fft_big_s16_last4i_1},
    .m_f32_mid4s4 = FFT_BIG_F32_MID4S4_MIN,
    .m_f32_mid4q = FFT_BIG_F32_MID4Q_MIN,
    .m_f32_first4 = FFT_BIG_F32_FIRST4_MIN,
    .m_f32_first4i = FFT_BIG_F32_FIRST4I_MIN,
    .m_f32_last4 = FFT_BIG_F32_LAST4_MIN,
    .m_f32_last4i = FFT_BIG_F32_LAST4I_MIN,
    .m_f32_last8 = FFT_BIG_F32_LAST8_MIN,
    .m_f32_last8i = FFT_BIG_F32_LAST8I_MIN,
    .m_f32_mid3s4 = FFT_BIG_F32_MID3S4_MIN,
    .m_f32_mid3q = FFT_BIG_F32_MID3Q_MIN,
    .m_f32_last3 = FFT_BIG_F32_LAST3_MIN,
    .m_f32_last3i = FFT_BIG_F32_LAST3I_MIN,
    .m_f32_mid5s4 = FFT_BIG_F32_MID5S4_MIN,
    .m_f32_mid5q = FFT_BIG_F32_MID5Q_MIN,
    .m_f32_last5 = FFT_BIG_F32_LAST5_MIN,
    .m_f32_last5i = FFT_BIG_F32_LAST5I_MIN,
    .m_s16_first4 = FFT_BIG_S16_FIRST4_0_MIN > FFT_BIG_S16_FIRST4_1_MIN ? FFT_BIG_S16_FIRST4_0_MIN : FFT_BIG_S16_FIRST4_1_MIN,
    .m_s16_first4i = FFT_BIG_S16_FIRST4I_0_MIN > FFT_BIG_S16_FIRST4I_1_MIN ? FFT_BIG_S16_FIRST4I_0_MIN : FFT_BIG_S16_FIRST4I_1_MIN,
    .m_s16_mid4s4 = FFT_BIG_S16_MID4S4_0_MIN > FFT_BIG_S16_MID4S4_1_MIN ? FFT_BIG_S16_MID4S4_0_MIN : FFT_BIG_S16_MID4S4_1_MIN,
    .m_s16_mid4q = FFT_BIG_S16_MID4Q_0_MIN > FFT_BIG_S16_MID4Q_1_MIN ? FFT_BIG_S16_MID4Q_0_MIN : FFT_BIG_S16_MID4Q_1_MIN,
    .m_s16_last4 = FFT_BIG_S16_LAST4_0_MIN > FFT_BIG_S16_LAST4_1_MIN ? FFT_BIG_S16_LAST4_0_MIN : FFT_BIG_S16_LAST4_1_MIN,
    .m_s16_last4i = FFT_BIG_S16_LAST4I_0_MIN > FFT_BIG_S16_LAST4I_1_MIN ? FFT_BIG_S16_LAST4I_0_MIN : FFT_BIG_S16_LAST4I_1_MIN,
};
