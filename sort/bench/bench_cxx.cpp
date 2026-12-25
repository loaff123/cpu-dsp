// C/C++ baselines for dsp_sort, same generator and trace markers as
// bench/bench_sort.c: qsort, std::sort, std::stable_sort,
// std::nth_element, std::partial_sort, std::lower_bound, Highway VQSort.
// Not part of the CMake build (needs a C++ cross compiler and Highway):
//   aarch64-linux-gnu-g++ -O3 -mcpu=cortex-a55 -static -DWITH_HWY \
//     -DVQSORT_ONLY_STATIC=1 -I<highway checkout> bench_cxx.cpp -o bench_cxx
// (Highway's static NEON target; omit -DWITH_HWY for the std/libc set.)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef WITH_HWY
#define HWY_COMPILE_ONLY_STATIC 1
#include "hwy/contrib/sort/vqsort-inl.h"
#endif
extern "C" __attribute__((noinline)) void trace_begin(void) { __asm__ volatile(""); }
extern "C" __attribute__((noinline)) void trace_end(void) { __asm__ volatile(""); }
static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static int ci32(const void *a, const void *b) { int32_t x = *(const int32_t *)a, y = *(const int32_t *)b; return (x > y) - (x < y); }
static int ci64(const void *a, const void *b) { int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return (x > y) - (x < y); }
int main(int argc, char **argv)
{
    const char *op = argv[1];
    size_t n = strtoul(argv[2], 0, 0), reps = argc > 3 ? strtoul(argv[3], 0, 0) : 1;
    const char *dist = argc > 4 ? argv[4] : "rand";
    size_t total = n * reps;
    std::vector<int32_t> a(total + 16);
    std::vector<int64_t> b(total + 16);
    std::vector<float> f(total + 16);
    std::vector<uint32_t> ix(total + 16);
    for (size_t i = 0; i < total; i++) {
        uint64_t r = rnd();
        if (!strcmp(dist, "small")) r %= 64;
        else if (!strcmp(dist, "sorted")) r = i % n;
        else if (!strcmp(dist, "few")) r %= 4;
        a[i] = (int32_t)r; b[i] = (int64_t)r; f[i] = (float)(int32_t)r * (1.0f / 65536);
    }
    if (!strncmp(op, "bound", 5)) {
        for (size_t i = 0; i < n; i++) a[i] = (int32_t)(3 * i);
        for (size_t i = 0; i < reps; i++) ix[i] = (uint32_t)(rnd() % (3 * n + 3));
    }
    size_t K = getenv("K") ? strtoul(getenv("K"), 0, 0) : 16, sink = 0;
    trace_begin();
#define EACH for (size_t r = 0; r < reps; r++)
    if (!strcmp(op, "qsort_i32")) EACH qsort(&a[r * n], n, 4, ci32);
    else if (!strcmp(op, "qsort_i64")) EACH qsort(&b[r * n], n, 8, ci64);
    else if (!strcmp(op, "std_sort_i32")) EACH std::sort(&a[r * n], &a[r * n] + n);
    else if (!strcmp(op, "std_sort_f32")) EACH std::sort(&f[r * n], &f[r * n] + n);
    else if (!strcmp(op, "std_sort_i64")) EACH std::sort(&b[r * n], &b[r * n] + n);
    else if (!strcmp(op, "std_stable_pairs")) EACH {
        // stable sort of (key, index) by key: the argsort baseline
        std::vector<std::pair<int32_t, uint32_t>> p(n);
        for (size_t i = 0; i < n; i++) p[i] = {a[r * n + i], (uint32_t)i};
        std::stable_sort(p.begin(), p.end(), [](auto &x, auto &y) { return x.first < y.first; });
        sink += p[0].second;
    }
    else if (!strcmp(op, "std_nth_i32")) EACH std::nth_element(&a[r * n], &a[r * n] + n / 2, &a[r * n] + n);
    else if (!strcmp(op, "std_topk_i32")) EACH {
        // k largest with indices: partial_sort over (value, index) pairs
        std::vector<std::pair<int32_t, uint32_t>> p(n);
        for (size_t i = 0; i < n; i++) p[i] = {a[r * n + i], (uint32_t)i};
        size_t k = K < n ? K : n;
        std::partial_sort(p.begin(), p.begin() + k, p.end(), [](auto &x, auto &y) { return x.first > y.first || (x.first == y.first && x.second < y.second); });
        sink += p[0].second;
    }
    else if (!strcmp(op, "std_maxelem_i32")) EACH sink += std::max_element(&a[r * n], &a[r * n] + n) - &a[r * n];
    else if (!strcmp(op, "bound_std")) EACH sink += std::lower_bound(&a[0], &a[0] + n, (int32_t)ix[r]) - &a[0];
#ifdef WITH_HWY
    else if (!strcmp(op, "vqsort_i32")) EACH hwy::HWY_NAMESPACE::VQSortStatic(&a[r * n], n, hwy::SortAscending());
    else if (!strcmp(op, "vqsort_i64")) EACH hwy::HWY_NAMESPACE::VQSortStatic(&b[r * n], n, hwy::SortAscending());
    else if (!strcmp(op, "vqsort_f32")) EACH hwy::HWY_NAMESPACE::VQSortStatic(&f[r * n], n, hwy::SortAscending());
    else if (!strcmp(op, "vqselect_i32")) EACH hwy::HWY_NAMESPACE::VQSelectStatic(&a[r * n], n, n / 2, hwy::SortAscending());
    else if (!strcmp(op, "vqpartial_i32")) EACH hwy::HWY_NAMESPACE::VQPartialSortStatic(&a[r * n], n, K, hwy::SortDescending());
#endif
    else { fprintf(stderr, "unknown op\n"); return 2; }
    trace_end();
    if (sink == 1234567) printf("x\n");
    return 0;
}
