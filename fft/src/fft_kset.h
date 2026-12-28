/* Generated-kernel sets: fft_a55_* (scheduled for the A55 as measured,
 * HwMachine) and fft_big_* (llvm-mca rules, LDR Q: faster on out-of-order
 * cores). Identical arithmetic, identical results. */
#ifndef FFT_KSET_H
#define FFT_KSET_H
#include <stdint.h>

struct fft_kset {
    void (*f32_mid4s4)(const float *, float *, long, const float *, long, long);
    void (*f32_mid4q)(const float *, float *, long, const float *, long, long, long);
    void (*f32_first4)(const void *, float *, float *, long, const float *, long);
    void (*f32_first4i)(const void *, float *, float *, long, const float *, long);
    void (*f32_last4)(const float *, void *, long, long, long);
    void (*f32_last4i)(const float *, void *, long, long, long);
    void (*f32_last8)(const float *, void *, long, long, long);
    void (*f32_last8i)(const float *, void *, long, long, long);
    void (*f32_mid3s4)(const float *, float *, long, const float *, long, long);
    void (*f32_mid3q)(const float *, float *, long, const float *, long, long, long);
    void (*f32_last3)(const float *, void *, long, long, long);
    void (*f32_last3i)(const float *, void *, long, long, long);
    void (*f32_mid5s4)(const float *, float *, long, const float *, long, long);
    void (*f32_mid5q)(const float *, float *, long, const float *, long, long, long);
    void (*f32_last5)(const float *, void *, long, long, long);
    void (*f32_last5i)(const float *, void *, long, long, long);
    void (*s16_first4[2])(const int16_t *, int16_t *, int16_t *, long, const int16_t *, long);
    void (*s16_first4i[2])(const int16_t *, int16_t *, int16_t *, long, const int16_t *, long);
    void (*s16_mid4s4[2])(const int16_t *, int16_t *, long, const int16_t *, long, long);
    void (*s16_mid4q[2])(const int16_t *, int16_t *, long, const int16_t *, long, long, long);
    void (*s16_last4[2])(const int16_t *, int16_t *, long, long, long);
    void (*s16_last4i[2])(const int16_t *, int16_t *, long, long, long);
    int m_f32_mid4s4;
    int m_f32_mid4q;
    int m_f32_first4;
    int m_f32_first4i;
    int m_f32_last4;
    int m_f32_last4i;
    int m_f32_last8;
    int m_f32_last8i;
    int m_f32_mid3s4;
    int m_f32_mid3q;
    int m_f32_last3;
    int m_f32_last3i;
    int m_f32_mid5s4;
    int m_f32_mid5q;
    int m_f32_last5;
    int m_f32_last5i;
    int m_s16_first4;
    int m_s16_first4i;
    int m_s16_mid4s4;
    int m_s16_mid4q;
    int m_s16_last4;
    int m_s16_last4i;
};

extern const struct fft_kset fft_kset_a55, fft_kset_big;
#endif
