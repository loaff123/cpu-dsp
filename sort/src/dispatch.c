/* Run-time kernel selection.
 *
 * AArch64: the core type of every CPU is read once from sysfs (MIDR_EL1:
 * Cortex-A53/A55/A510/A520-class in-order cores get the "a55" variant,
 * everything else the "a78" variant). If all CPUs are of one class, that
 * variant is used without further cost. On a big.LITTLE system each call
 * looks up the current CPU with sched_getcpu() (glibc reads it from the
 * rseq area: a few instructions). A thread that migrates during a call
 * finishes it with the other core's variant: both are correct on every
 * core, so the only cost is speed. DSP_SORT_VARIANT=a55|a78|scalar in the
 * environment or dsp_sort_set_variant() forces one variant. */
#define _GNU_SOURCE
#include "internal.h"
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if DSP_ARM
#include <sched.h>
#endif

#define MAXCPU 256

static _Atomic int forced;            /* 0 auto, 1 in-order, 2 ooo, 3 scalar */
static _Atomic int state;             /* 0 not initialized, 1 busy, 2 ready */
static const struct dsp_kern *uniform;
/* fast path: the kernel table to use when it does not depend on the CPU
 * (forced, or all cores of one class); NULL otherwise or before init */
static const struct dsp_kern *_Atomic fixed;
#if DSP_ARM
static const struct dsp_kern *percpu[MAXCPU];
#endif

static const struct dsp_kern *by_variant(int v)
{
#if DSP_ARM
    if (v == DSP_SORT_VARIANT_INORDER)
        return &dsp_kern_a55;
    if (v == DSP_SORT_VARIANT_OOO)
        return &dsp_kern_a78;
#endif
    (void)v;
    return &dsp_kern_scalar;
}

#if DSP_ARM
static int inorder_part(unsigned impl, unsigned part)
{
    if (impl != 0x41)                     /* Arm Ltd. */
        return 0;
    return part == 0xd03 || part == 0xd04 || part == 0xd05 || part == 0xd46 || part == 0xd80;
}
#endif

static void init(void)
{
    int expect = 0;
    if (!atomic_compare_exchange_strong(&state, &expect, 1)) {
        while (atomic_load_explicit(&state, memory_order_acquire) != 2)
            ;
        return;
    }
    const char *e = getenv("DSP_SORT_VARIANT");
    if (e) {
        int v = !strcmp(e, "a55") ? 1 : !strcmp(e, "a78") ? 2 : !strcmp(e, "scalar") ? 3 : 0;
        if (v && !atomic_load(&forced))
            atomic_store(&forced, v);
    }
#if DSP_ARM
    const struct dsp_kern *def = &dsp_kern_a55, *first = NULL;
    int mixed = 0;
    for (int c = 0; c < MAXCPU; c++) {
        char path[96];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", c);
        FILE *f = fopen(path, "r");
        const struct dsp_kern *k = def;
        if (f) {
            unsigned long long midr = 0;
            if (fscanf(f, "%llx", &midr) == 1) {
                unsigned impl = (unsigned)(midr >> 24) & 0xff, part = (unsigned)(midr >> 4) & 0xfff;
                k = inorder_part(impl, part) ? &dsp_kern_a55 : &dsp_kern_a78;
                if (first && k != first)
                    mixed = 1;
                if (!first)
                    first = k;
            }
            fclose(f);
        }
        percpu[c] = k;
    }
    if (!first)
        first = def;                      /* unknown: the in-order schedule is safe everywhere */
    if (!mixed)
        uniform = first;
    else
        for (int c = 0; c < MAXCPU; c++)
            if (!percpu[c])
                percpu[c] = def;
#else
    uniform = &dsp_kern_scalar;
#endif
    int f = atomic_load(&forced);
    atomic_store(&fixed, f ? by_variant(f) : uniform);
    atomic_store_explicit(&state, 2, memory_order_release);
}

const struct dsp_kern *dsp_kern_get(void)
{
    const struct dsp_kern *k = atomic_load_explicit(&fixed, memory_order_relaxed);
    if (DSP_LIKELY(k != NULL))
        return k;
    if (DSP_UNLIKELY(atomic_load_explicit(&state, memory_order_acquire) != 2))
        init();
    int f = atomic_load_explicit(&forced, memory_order_relaxed);
    if (f)
        return by_variant(f);
    if (uniform)
        return uniform;
#if DSP_ARM
    int c = sched_getcpu();
    if (c >= 0 && c < MAXCPU)
        return percpu[c];
    return &dsp_kern_a55;
#else
    return &dsp_kern_scalar;
#endif
}

void dsp_sort_set_variant(int variant)
{
    if (atomic_load_explicit(&state, memory_order_acquire) != 2)
        init();
    int v = variant >= 0 && variant <= 3 ? variant : 0;
    atomic_store(&forced, v);
    atomic_store(&fixed, v ? by_variant(v) : uniform);
}

const char *dsp_sort_variant(void)
{
    return dsp_kern_get()->name;
}

void *dsp_tmp_get(void *tmp, size_t bytes, void **owned)
{
    *owned = NULL;
    if (tmp)
        return tmp;
    *owned = malloc(bytes ? bytes : 1);
    return *owned;
}

void dsp_tmp_put(void *owned)
{
    free(owned);
}
