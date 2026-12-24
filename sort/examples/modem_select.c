/* dsp_sort in a receiver: a PRACH-like correlation peak search, noise
 * floor from a median, top-k beams with indices, a scheduler ranking and
 * one SCL list step. Build against an installed library:
 *   cmake -S examples -B build-ex -DCMAKE_PREFIX_PATH=<install prefix>
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "dsp/sort.h"

int main(void)
{
    enum { N = 839 * 8 };                 /* correlation length (cyclic) */
    static float corr[N];
    unsigned s = 1;
    for (int i = 0; i < N; i++) {          /* noise ... */
        s = s * 1103515245u + 12345u;
        corr[i] = (float)((s >> 8) & 0xffff) / 65536.0f;
    }
    corr[100] = 9.0f;                      /* ... and three preambles, one */
    corr[103] = 8.5f;                      /* with a second path nearby    */
    corr[N - 2] = 7.0f;
    corr[4000] = 6.0f;

    /* noise floor: median of the correlation power (unchanged input) */
    float med = dsp_sort_median_f32(corr, N, NULL);
    float thr = 10.0f * med;

    /* peaks above the threshold, at least 8 samples apart, cyclic */
    uint32_t pk[16];
    size_t np = dsp_search_peaks_f32(corr, N, thr, 8, DSP_SEARCH_CIRCULAR, pk, 16);
    printf("median %.3f, threshold %.3f, %zu peaks:", med, thr, np);
    for (size_t i = 0; i < np; i++)
        printf(" %u (%.1f)", pk[i], corr[pk[i]]);
    printf("\n");

    /* strongest 4 beams with their indices, best first */
    float bv[4];
    uint32_t bi[4];
    size_t nb = dsp_sort_topk_f32(corr, N, 4, DSP_SORT_DESC, bv, bi);
    printf("top %zu:", nb);
    for (size_t i = 0; i < nb; i++)
        printf(" %u=%.1f", bi[i], bv[i]);
    printf("\n");

    /* scheduler: rank 10 UEs by metric, stable, best first */
    int32_t metric[10] = {50, 70, 70, 20, 90, 70, 10, 90, 30, 60};
    uint32_t rank[10];
    dsp_sort_argsort_i32(metric, rank, 10, DSP_SORT_DESC, NULL);
    printf("UE order:");
    for (int i = 0; i < 10; i++)
        printf(" %u", rank[i]);
    printf("\n");

    /* SCL list decoding, L = 8: keep the 8 best of 16 path metrics */
    int32_t pm[16];
    for (int j = 0; j < 16; j++)
        pm[j] = (j * 37) % 23 * 100 + j;
    uint8_t keep[16], order[8];
    unsigned nk = dsp_sort_lbest_i32(pm, 16, 8, keep, order);
    printf("SCL keep %u:", nk);
    for (int j = 0; j < 16; j++)
        printf("%d", keep[j]);
    printf(" order:");
    for (unsigned i = 0; i < nk; i++)
        printf(" %u", order[i]);
    printf("\nkernel variant: %s\n", dsp_sort_variant());
    return 0;
}
