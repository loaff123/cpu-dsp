/* Internal declarations of the equalizer library (not installed). */
#ifndef EQ_INTERNAL_H
#define EQ_INTERNAL_H

#define EQ_HIDDEN __attribute__((visibility("hidden")))

/* 1 (default): use the generated Cortex-A55 assembly kernels where they
 * exist; 0: C/NEON kernels only (the tests compare both, bit for bit). */
EQ_HIDDEN extern int eq_use_asm;
/* generated kernel set: -1 by core type (default), 1 Cortex-A55 set,
 * 2 LDR Q set (out-of-order cores) */
EQ_HIDDEN extern int eq_kernel_set;
EQ_HIDDEN extern int eq_lq_grouped;   /* LDR Q set grouped kernels: -1 auto, 0, 1 */
/* 1 when the calling thread runs on a little (in-order) core: Cortex-A53,
 * A55, A510, A520 */
EQ_HIDDEN int eq_cpu_little(void);

#endif
