/* Precoding kernels scheduled for the Cortex-A55 (see precode_kern.h). */
#define PK(name) ofdm_##name##_a55
#define PRECODE16_VECB 1
#if defined(__aarch64__)
#define PRECODE_ASM 1          /* 4-port groups in precode_a55_asm.S */
#endif
#include "precode_kern.h"
