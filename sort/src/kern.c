/* Kernel variants. This file is compiled once per variant:
 *   KVAR=0 portable scalar C (all targets),
 *   KVAR=1 NEON scheduled for in-order cores (Cortex-A55: -mtune=cortex-a55),
 *   KVAR=2 NEON scheduled for out-of-order cores (Cortex-A78: -mtune=cortex-a78).
 * The variants differ in instruction choice where the cores' costs differ
 * (lane reversal by TBL vs REV64+EXT, ZIP vs TRN pairs, mask extraction)
 * and in compiler scheduling; their results are identical. */
#include "internal.h"

#ifndef KVAR
#define KVAR 0
#endif
#if KVAR == 1
#define K(f) f##_a55
#define KA55 1
#elif KVAR == 2
#define K(f) f##_a78
#define KA55 0
#else
#define K(f) f##_scalar
#define KA55 0
#endif
#if KVAR != 0 && DSP_ARM
#define KNEON 1
#include <arm_neon.h>
#else
#define KNEON 0
#endif

#define RADIX32_MIN_OOO 1024   /* N1 model: radix 18.4k vs quicksort 20.1k cycles at 1024 */
#define RADIX64_MIN_OOO 1024   /* N1: radix 84k vs quicksort 99k at 2048 */
#include "k_sort32.h"
#include "k_sort64.h"
#include "k_select.h"
#include "k_search.h"

const struct dsp_kern K(dsp_kern) = {
#if KVAR == 1
    /* Cortex-A55 (llvm-mca): radix costs ~92 cycles per int32 key at any
     * n, the vector quicksort 54 at 4K, 69 at 64K, 84 at 1M */
    .name = "a55",
    .radix32_min = (size_t)1 << 22,
    .radix64_min = (size_t)1 << 18,
#elif KVAR == 2
    .name = "a78",
    .radix32_min = RADIX32_MIN_OOO,
    .radix64_min = RADIX64_MIN_OOO,
#else
    .name = "scalar",
    .radix32_min = 1024,
    .radix64_min = 2048,
#endif
    .sort32 = K(sort32),
    .sort64 = K(sort64),
    .nth32 = K(nth32),
    .nth64 = K(nth64),
    .merge32 = K(merge32),
    .merge64 = K(merge64),
    .lbest = K(lbest),
    .scan32 = K(scan32),
    .scan16 = K(scan16),
    .scanflt = K(scanflt),
    .scanm32 = K(scanm32),
    .scanm16 = K(scanm16),
    .scanmf = K(scanmf),
    .argext16 = K(argext16),
    .argext32 = K(argext32),
    .argextf = K(argextf),
    .count16 = K(count16),
    .count32 = K(count32),
    .countf = K(countf),
    .bound32 = K(bound32),
    .bound32_batch = K(bound32_batch),
    .btree_lb = K(btree_lb),
    .btree_lb_batch = K(btree_lb_batch),
    .peak_cand32 = K(peak_cand32),
    .peak_candf = K(peak_candf),
};
