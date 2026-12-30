# cpu-dsp

Fast signal-processing libraries for general-purpose CPUs: Arm (NEON,
Cortex-A55 first; SVE with 256/512-bit vectors) and x86 (SSE4.1, AVX2,
AVX-512BW). Each library is a plain C API with run-time kernel selection
and bit-identical results on every target.

| Library | Directory, CMake target | Scope | Status |
|---|---|---|---|
| **cpu-fec** | [`fec/`](fec/README.md), `cpufec::nr5g` | channel coding: 5G NR LDPC/polar/small codes, LTE turbo, DVB-S2/S2X LDPC+BCH, CRC, rate matching, HARQ | working, verified |
| **fft** | [`fft/`](fft/README.md), `cpudsp::fft` | complex FFT 12..8192 (all 2^a 3^b 5^c sizes incl. DFT-s-OFDM), real FFT 32..8192, cf32 and Q15 | working, verified |
| **filter** | [`filter/`](filter/README.md), `cpudsp::filter` | FIR, polyphase resampling for 5G/LTE rates, DVB-S2 RRC, DC/IQ/AGC, sample formats, O-RAN BFP and mu-law compression | working, verified |
| **sync** | [`sync/`](sync/README.md), `cpudsp::sync` | NR/LTE cell search (PSS/SSS/PBCH DMRS), CFO/NCO, PRACH detection, DVB-S2 frame/timing/carrier sync, measurements | working, verified |
| **ofdm** | [`ofdm/`](ofdm/README.md), `cpudsp::ofdm` | Gold/ZC/low-PAPR/PSS/SSS/DMRS/PTRS/CRS sequences, scrambling, CP and phase compensation, RE mapping/extraction, layer mapping, precoding | working, verified |
| **eq** | [`eq/`](eq/README.md), `cpudsp::eq` | DM-RS LS channel estimation, interpolation, noise estimation; ZF/MMSE/IRC MIMO equalization 1-8 rx x 1-4 layers with per-RE SINR for the demapper | working, verified |
| **modem** | [`modem/`](modem/README.md), `cpudsp::modem` | mapping and exact max-log soft demapping: NR/LTE pi/2-BPSK..1024QAM, all 49 DVB-S2/S2X constellations; int8 LLRs at cpu-fec's scale, fused descrambling | working, verified |
| **sort** | [`sort/`](sort/README.md), `cpudsp::sort` | sorting (all int/float widths, stable pairs, argsort), top-k and streaming top-k, nth/median/quantile, SCL L-best, merge/dedup, argmax, peak search, lower/upper bound, B-tree search | working, verified |
| **ArmRAL-compatible API** | [`compat/armral/`](compat/armral/README.md), `cpudsp::armral_compat` | all 183 functions of ArmRAL 26.10's `armral.h`, backed by the libraries above plus new code (matrix families, inverses, SVD, solve, TBCC, DCT); recompile an ArmRAL application against it unchanged | working, verified (see its compatibility notes) |

The DSP libraries (everything except cpu-fec's x86 paths) target Arm:
Cortex-A55 and Cortex-A78 are the main cores, with kernels picked per call
or per plan so mixed A55+A78 systems are handled; a portable scalar build
runs everywhere and gives the same results. Each library builds on its
own or together from the root (`cmake -B build && cmake --build build`),
exports only its own prefix (`dsp_fft_`, `dsp_filt_`/`dsp_fh_`,
`dsp_sync_`, `dsp_ofdm_`/`dsp_seq_`), and installs a CMake package and
a pkg-config file.

### DSP libraries against ArmRAL 26.10 (Cortex-A55 model, not yet measured)

Cycles from llvm-mca on the instruction stream of one call (qemu trace),
ArmRAL 26.10 built for NEON with `-mcpu=cortex-a55`. Model numbers: the
LDPC measurements in #9 show llvm-mca's A55 model is optimistic for code
scheduled against it, so these ratios may move either way on silicon;
measurements are being collected in #11. Full tables, A78-class numbers and accuracy are in
each library's docs.

| Kernel | cpu-dsp | ArmRAL | Faster by |
|---|---|---|---|
| FFT cf32 1024* | 15.6k cycles | 37.3k | 2.4x |
| FFT cs16 (Q15) 1024* | 9.3k | 45.1k | 4.9x |
| FFT cf32 4096* | 72.2k | 167k | 2.3x |
| DFT-s-OFDM cf32 1200* | 21.3k | 49.4k | 2.3x |
| Real FFT f32 4096* | 45.3k | 91.3k | 2.0x |
| FIR cf32 complex taps, 32 taps (per output per tap)* | 2.18 | 3.23 | 1.5x |
| Half-band decimation by 2 (per output; 47 vs 48 taps)* | 30.5 | 136.6 | 4.5x |
| O-RAN BFP 9-bit compress / decompress (per PRB)** | 59.3 / 37.7 | 67.0 / 52.8 | 1.13x / 1.40x |
| O-RAN BFP 12-bit compress / decompress (per PRB)** | 47.9 / 40.6 | 57.5 / 41.8 | 1.20x / 1.03x |
| O-RAN mu-law 9-bit compress / decompress (per PRB)** | 90.6 / 81.7 | 110.9 / 99.2 | 1.22x / 1.21x |
| O-RAN mu-law 14-bit compress / decompress (per PRB)** | 88.0 / 92.9 | 119.2 / 97.9 | 1.36x / 1.05x |
| Gold sequence (per bit)* | 0.132 | 0.354 | 2.7x |
| Precoding cf32 4x4 (per RE)* | 22.2 | 131 | 5.9x |
| Precoding cs16 4x4 (per RE)* | 10.3 | 115 | 11x |
| PSS correlation, 2048 lags x 3 (vs ArmRAL vecdot i16 32-bit)* | 300k | 1.61M | 5.4x |
| MIMO equalization 1x2 MRC (per RE; ArmRAL: solve only)* | 9.2 | 13.8 | 1.5x |
| MIMO 2x2 MMSE per RE (ArmRAL: inverse + solve)* | 33.7 | 38.1 | 1.13x |
| MIMO 2x4 MMSE per RE* | 45.7 | 50.1 | 1.10x |
| MIMO 4x4 ZF / MMSE per RE (ArmRAL: no Gram matrix)* | 144.8 / 156.2 | 156.4 | 1.08x / 1.00x |
| MIMO 2x2 / 4x4 MMSE, one channel per 4 REs* | 19.7 / 80.6 | 18.8 / 66.8 | 0.95x / 0.83x |
| QPSK soft demap cs16 to int8 (per symbol) | 2.01 | 2.69 | 1.3x |
| 16QAM / 64QAM / 256QAM soft demap, exact max-log (per symbol; ArmRAL: approximation) | 5.07 / 8.96 / 12.1 | 4.07 / 5.44 / 7.45 | 0.80x / 0.61x / 0.62x |
| 16QAM / 64QAM / 256QAM soft demap, approximate mode (per symbol) | 3.68 / 5.11 / 5.97 | 4.07 / 5.44 / 7.45 | 1.1x / 1.06x / 1.25x |
| 16QAM / 64QAM / 256QAM mapping (per symbol) | 3.57 / 4.50 / 4.23 | 5.90 / 6.92 / 5.42 | 1.7x / 1.5x / 1.3x |

The FFT comparison was re-measured independently of the agent that
wrote it under llvm-mca (same tools, results within 0.1%); the starred
FFT rows now use the measured A55 rules, under which llvm-mca had been
about 40% optimistic for our kernels and much less for ArmRAL's, so the
ratios dropped from 2.2-5.6x to 2.0-4.9x; all libraries' tests were
re-run independently on x86, AArch64 and the scalar build. Bit-exact
where the output is defined by a standard: the O-RAN compression output
is byte-identical to ArmRAL's, the Gold sequence matches ArmRAL and
Sionna.

\* Rows marked with an asterisk use the A55 issue rules measured on
silicon (#9, `fec/tools/a55sched.py` HwMachine) for both libraries instead of
llvm-mca's A55 model; their kernels were regenerated against those rules.

Other headline numbers (A55 model, 1.8-2 GHz class core): a 20 ms PSS
search at 1.92 Msps takes about 15% of one core (5.3M cycles under the
measured rules); NR SSS detection 69k
cycles (336 hypotheses); PRACH detection (L = 839, 64 preambles) 112k
cycles per antenna; a 273-PRB, 4-layer TX slot (mapping, precoding,
CP; no IFFT) about 3.1M cycles as separate passes (about 1.8M fused,
measured rules). ** Fronthaul rows: measured rules including the
measured penalties of unaligned accesses (compressed PRBs are 1 + 3w
bytes), from traced data addresses (filter/tools/filt_mca.py a55-hw-addr);
big-core numbers in filter/docs/performance.md.

ArmRAL's MIMO figures cover its matrix inverse plus solve only (no Gram
matrix, no G = A^-1 H^H); the eq rows are complete receivers. The eq
kernels, including the 4x4 Gram phase, are generated A55 assembly with a
second kernel set for out-of-order cores, chosen per call. On correlated
4x4 channels at 30 dB eq reaches -76 / -56 dB mean / worst RE error
(ArmRAL's inverse: -60 / -30 dB).

**sort** (A55 model, cycles per call): int32 sort of 4096 keys 223k
against Google Highway VQSort 213k and `std::sort` 753k; top-16 of 64K
keys with indices 104k against VQSort's partial sort 514k; SCL L-best
(L = 32 of 64) 654 against cpu-fec's own fallback 10510. VQSort stays
5-15% ahead between 256 and 4096 int32 keys and on int64.

**ArmRAL-compatible API**: an application that includes `armral.h` and
links `libarmral_compat` gets cpu-dsp underneath. 91 of ArmRAL's own 97
tests pass; the six that do not are an SME-only test, decoder tests that
compare against a model of ArmRAL's own decoder on random LLRs, and LDPC
rate matching tests that encode ArmRAL's departure from TS 38.212 for
limited buffers (cpu-dsp follows the standard). Decoder FER through the
API is equal or better (LDPC about 0.2-0.3 dB). Geometric-mean speedup
over ArmRAL across 55 cases: 1.50x on the A55 llvm-mca model, 1.52x on the
silicon-measured A55 rules (#9), 1.47x / 1.46x on the A78 / N1 models; LDPC
9.6x, turbo 2.7x, TBCC 3.2x, FFT 2.0x on the A55 rules. On AArch64 a set
of compat functions (polar, TBCC encoding, small inverses, solve, some
vector/matrix, modem, cs16 FIR and block-scaling kernels) runs code copied
from ArmRAL 26.10 (`third_party/armral`) per core class; the list and
the per-case numbers are in `compat/armral/docs/performance.md`.

Soft demapping: the modem library's default is exact max-log; ArmRAL's
16-256QAM demodulator uses a threshold approximation, which the modem
library offers as `dsp_demod_llr_*_approx` (generated A55 assembly; 2.83 /
4.28 / 5.69 cycles per symbol at 16/64/256QAM under the A55 rules measured
on silicon, #9). At the same LLR scale ArmRAL's LLRs are off by 4-10 LSB
on average (up to 55) against 0.02 (up to 1) for the modem library. With
the min-sum LDPC decoder both give the same BLER at 16/64/256QAM (1000
frames per point, same frames).

## cpu-fec

Channel coding for 5G NR, LTE and DVB-S2/S2X (LDPC, polar, turbo, BCH,
CRC, rate matching, HARQ), the first and most complete library of
cpu-dsp: its API, performance tables, SNR tables, design notes and
verification are in [fec/README.md](fec/README.md) and
[fec/docs/](fec/docs/api.md).

Contributions from people and AI agents are welcome: see
[CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md) and the
[issues](https://github.com/wrouwet/cpu-dsp/issues).

## Build

```
cmake -B build && cmake --build build && ctest --test-dir build        # all libraries, x86 portable
cmake -B build-a64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake
cmake --build build-a64 && ctest --test-dir build-a64                  # AArch64 NEON, tests via qemu
cmake --install build --prefix /opt/cpudsp                             # libraries, CMake packages, pkg-config
```

Each library also builds on its own (`cmake -S <lib> -B build-<lib>`).
Binaries of library `<lib>` are in `build/<lib>/`.

## License

Apache-2.0

Includes code from the Arm RAN Acceleration Library 26.10 (BSD-3-Clause), see third_party/armral/LICENSE.
