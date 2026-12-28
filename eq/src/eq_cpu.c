/* Core type of the calling CPU, for the choice between the kernel set
 * scheduled for the in-order Cortex-A55 and the one for out-of-order cores.
 *
 * At load time (constructor, before any thread can call the library) the
 * MIDR of every CPU is read from sysfs into a table; a call looks up its
 * current CPU with sched_getcpu() (a vDSO call). A thread that migrates
 * during a call only runs the other core's schedule for that call: both
 * kernel sets compute bit-identical results. Without the information (not
 * Linux, no sysfs) the Cortex-A55 set is used. */
#define _GNU_SOURCE
#include <stdio.h>
#include "eq_internal.h"

#if defined(__linux__) && defined(__aarch64__)
#include <sched.h>

enum { MAXCPU = 256 };
static unsigned char little[MAXCPU];   /* 0 unknown, 1 little, 2 big */

static int is_little_part(unsigned part)
{
    /* Arm Cortex-A53, A55, A510, A520 (in-order) */
    return part == 0xd03 || part == 0xd05 || part == 0xd46 || part == 0xd80;
}

__attribute__((constructor)) static void eq_cpu_init(void)
{
    for (int c = 0; c < MAXCPU; c++) {
        char path[96];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", c);
        FILE *f = fopen(path, "r");
        if (!f)
            continue;
        unsigned long long midr = 0;
        if (fscanf(f, "%llx", &midr) == 1) {
            unsigned impl = (unsigned)(midr >> 24) & 0xff, part = (unsigned)(midr >> 4) & 0xfff;
            little[c] = impl == 0x41 && is_little_part(part) ? 1 : 2;
        }
        fclose(f);
    }
}

int eq_cpu_little(void)
{
    int c = sched_getcpu();
    if (c < 0 || c >= MAXCPU || !little[c])
        return 1;
    return little[c] == 1;
}
#else
int eq_cpu_little(void) { return 1; }
#endif
