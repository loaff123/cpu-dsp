# ArmRAL 26.10 function inventory

Every function of ArmRAL's armral.h (183), the cpu-dsp code behind it, and how
the harness (test/ref, `compat_ref`) verifies it against real ArmRAL. All are
implemented; none returns ARMRAL_UNSUPPORTED except where ArmRAL itself does
(SME entry points without SME, FFT type combinations it does not support).
`docs/compatibility.md` lists every place where results can differ.

| Family | Function | Backing in cpu-dsp | Verification against ArmRAL |
|---|---|---|---|
| CRC | `armral_crc11_be` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_crc11_le` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_crc16_be` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_crc16_le` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_crc24_a_be` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_crc24_a_le` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_crc24_b_be` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_crc24_b_le` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_crc24_c_be` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_crc24_c_le` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_crc6_be` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_crc6_le` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_crc_attach` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_crc_compute` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_polar_crc_attachment` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_polar_crc_attachment_noalloc` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_polar_crc_attachment_noalloc_buffer_size` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_polar_crc_check` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_polar_crc_check_noalloc` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| CRC | `armral_polar_crc_check_noalloc_buffer_size` | wrap cpu-fec (nr5g_crc_packed, PMULL) | bit-exact |
| Common | `armral_status_to_string` | new (src/common.c) | strings identical |
| Correlation | `armral_corr_coeff_i16` | new (ArmRAL fixed point; sync/ has no equivalent) | bit-exact |
| DCT | `armral_dct_create_batch_plan_f16` | new (Makhoul on the FFT engine) | numeric vs double (reference ArmRAL build lacks FP16) |
| DCT | `armral_dct_destroy_plan_f16` | new (Makhoul on the FFT engine) | numeric vs double (reference ArmRAL build lacks FP16) |
| DCT | `armral_dct_execute_f16` | new (Makhoul on the FFT engine) | numeric vs double (reference ArmRAL build lacks FP16) |
| DCT | `armral_dct_print_plan_f16` | new (Makhoul on the FFT engine) | numeric vs double (reference ArmRAL build lacks FP16) |
| FFT | `armral_fft_create_2d_plan` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_2d_plan_cf16` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_2d_plan_cf32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_2d_plan_cf32_f16` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_2d_plan_cf32_f32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_2d_plan_cs16` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_2d_plan_f16_cf32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_2d_plan_f32_cf32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_plan` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_plan_cf16` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_plan_cf32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_plan_cf32_f16` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_plan_cf32_f32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_plan_cs16` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_plan_f16_cf32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_create_plan_f32_cf32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_destroy_plan` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_destroy_plan_cf16` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_destroy_plan_cf32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_destroy_plan_cf32_f16` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_destroy_plan_cf32_f32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_destroy_plan_cs16` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_destroy_plan_f16_cf32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_destroy_plan_f32_cf32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_execute` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_execute_cf16` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_execute_cf32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_execute_cf32_f16` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_execute_cf32_f32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_execute_cs16` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_execute_f16_cf32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT | `armral_fft_execute_f32_cf32` | wrap sibling fft/ (dsp_fft) for its sizes; compat Stockham/Bluestein engine otherwise | numeric; status codes identical |
| FFT/vector (SME) | `armral_cmplx_vecdot_i16_sme` | returns ARMRAL_SME_NOT_ENABLED (as ArmRAL without SME) | status |
| FFT/vector (SME) | `armral_fft_create_2d_plan_sme` | returns ARMRAL_SME_NOT_ENABLED (as ArmRAL without SME) | status |
| FFT/vector (SME) | `armral_fft_create_plan_sme` | returns ARMRAL_SME_NOT_ENABLED (as ArmRAL without SME) | status |
| FIR | `armral_fir_filter_cf16` | new (NEON; filter/ has real-tap cs16 and fixed resamplers only) | cs16 bit-exact; float numeric |
| FIR | `armral_fir_filter_cf16_decimate_2` | new (NEON; filter/ has real-tap cs16 and fixed resamplers only) | cs16 bit-exact; float numeric |
| FIR | `armral_fir_filter_cf32` | wrap sibling filter/ (dsp_filt_fir, complex taps) | numeric |
| FIR | `armral_fir_filter_cf32_decimate_2` | new (NEON; filter/ has real-tap cs16 and fixed resamplers only) | cs16 bit-exact; float numeric |
| FIR | `armral_fir_filter_cs16` | new (NEON; filter/ has real-tap cs16 and fixed resamplers only) | cs16 bit-exact; float numeric |
| FIR | `armral_fir_filter_cs16_decimate_2` | new (NEON; filter/ has real-tap cs16 and fixed resamplers only) | cs16 bit-exact; float numeric |
| Fronthaul | `armral_block_float_compr_12bit` | wrap sibling filter/ (dsp_fh_*), scale in compat | bit-exact |
| Fronthaul | `armral_block_float_compr_14bit` | wrap sibling filter/ (dsp_fh_*), scale in compat | bit-exact |
| Fronthaul | `armral_block_float_compr_8bit` | wrap sibling filter/ (dsp_fh_*), scale in compat | bit-exact |
| Fronthaul | `armral_block_float_compr_9bit` | wrap sibling filter/ (dsp_fh_*), scale in compat | bit-exact |
| Fronthaul | `armral_block_float_decompr_12bit` | wrap sibling filter/ (dsp_fh_*), scale in compat | bit-exact |
| Fronthaul | `armral_block_float_decompr_14bit` | wrap sibling filter/ (dsp_fh_*), scale in compat | bit-exact |
| Fronthaul | `armral_block_float_decompr_8bit` | wrap sibling filter/ (dsp_fh_*), scale in compat | bit-exact |
| Fronthaul | `armral_block_float_decompr_9bit` | wrap sibling filter/ (dsp_fh_*), scale in compat | bit-exact |
| Fronthaul | `armral_block_scaling_compr_14bit` | new (ArmRAL formulation) | bit-exact |
| Fronthaul | `armral_block_scaling_compr_8bit` | new (ArmRAL formulation) | bit-exact |
| Fronthaul | `armral_block_scaling_compr_9bit` | new (ArmRAL formulation) | bit-exact |
| Fronthaul | `armral_block_scaling_decompr_14bit` | new (ArmRAL formulation) | bit-exact |
| Fronthaul | `armral_block_scaling_decompr_8bit` | new (ArmRAL formulation) | bit-exact |
| Fronthaul | `armral_block_scaling_decompr_9bit` | new (ArmRAL formulation) | bit-exact |
| Fronthaul | `armral_mu_law_compr_14bit` | wrap sibling filter/ (dsp_fh_*), scale in compat | bit-exact |
| Fronthaul | `armral_mu_law_compr_8bit` | wrap sibling filter/ (dsp_fh_*), scale in compat | bit-exact |
| Fronthaul | `armral_mu_law_compr_9bit` | wrap sibling filter/ (dsp_fh_*), scale in compat | bit-exact |
| Fronthaul | `armral_mu_law_decompr_14bit` | wrap sibling filter/ (dsp_fh_*), scale in compat | bit-exact |
| Fronthaul | `armral_mu_law_decompr_8bit` | wrap sibling filter/ (dsp_fh_*), scale in compat | bit-exact |
| Fronthaul | `armral_mu_law_decompr_9bit` | wrap sibling filter/ (dsp_fh_*), scale in compat | bit-exact |
| Inverse | `armral_cmplx_hermitian_mat_inverse_batch_f32` | new (closed forms, 4-lane batches, Gauss-Jordan) | numeric |
| Inverse | `armral_cmplx_hermitian_mat_inverse_batch_f32_pa` | new (closed forms, 4-lane batches, Gauss-Jordan) | numeric |
| Inverse | `armral_cmplx_hermitian_mat_inverse_f16` | new (closed forms, 4-lane batches, Gauss-Jordan) | numeric |
| Inverse | `armral_cmplx_hermitian_mat_inverse_f32` | new (closed forms, 4-lane batches, Gauss-Jordan) | numeric |
| Inverse | `armral_cmplx_mat_inverse_batch_f32` | new (closed forms, 4-lane batches, Gauss-Jordan) | numeric |
| Inverse | `armral_cmplx_mat_inverse_batch_f32_pa` | new (closed forms, 4-lane batches, Gauss-Jordan) | numeric |
| Inverse | `armral_cmplx_mat_inverse_f32` | new (closed forms, 4-lane batches, Gauss-Jordan) | numeric |
| Inverse | `armral_cmplx_pseudo_inverse_direct_f32` | new (closed forms, 4-lane batches, Gauss-Jordan) | numeric |
| Inverse | `armral_cmplx_pseudo_inverse_direct_f32_noalloc` | new (closed forms, 4-lane batches, Gauss-Jordan) | numeric |
| LDPC | `armral_ldpc_decode_block` | wrap cpu-fec (nr5g_ldpc_decode) | FER equal or better |
| LDPC | `armral_ldpc_decode_block_noalloc` | wrap cpu-fec (nr5g_ldpc_decode) | FER equal or better |
| LDPC | `armral_ldpc_decode_block_noalloc_buffer_size` | wrap cpu-fec (nr5g_ldpc_decode) | FER equal or better |
| LDPC | `armral_ldpc_encode_block` | wrap cpu-fec (nr5g_ldpc_encode_packed) | bit-exact |
| LDPC | `armral_ldpc_encode_block_noalloc` | wrap cpu-fec (nr5g_ldpc_encode_packed) | bit-exact |
| LDPC | `armral_ldpc_encode_block_noalloc_buffer_size` | wrap cpu-fec (nr5g_ldpc_encode_packed) | bit-exact |
| LDPC | `armral_ldpc_get_base_graph` | new, from cpu-fec tables | bit-exact |
| LDPC | `armral_ldpc_rate_matching` | new (TS 38.212 5.4.2, packed) | bit-exact where ArmRAL follows TS 38.212; TS model 100% |
| LDPC | `armral_ldpc_rate_matching_noalloc` | new (TS 38.212 5.4.2, packed) | bit-exact where ArmRAL follows TS 38.212; TS model 100% |
| LDPC | `armral_ldpc_rate_recovery` | new (TS 38.212 5.4.2, packed) | bit-exact where ArmRAL follows TS 38.212; TS model 100% |
| LDPC | `armral_ldpc_rate_recovery_noalloc` | new (TS 38.212 5.4.2, packed) | bit-exact where ArmRAL follows TS 38.212; TS model 100% |
| MIMO solve | `armral_solve_1x2_f32` | new (NEON, ArmRAL FMA order) | numeric (298/300 bit-identical) |
| MIMO solve | `armral_solve_1x4_f32` | new (NEON, ArmRAL FMA order) | numeric (298/300 bit-identical) |
| MIMO solve | `armral_solve_2x2_f32` | new (NEON, ArmRAL FMA order) | numeric (298/300 bit-identical) |
| MIMO solve | `armral_solve_2x4_f32` | new (NEON, ArmRAL FMA order) | numeric (298/300 bit-identical) |
| MIMO solve | `armral_solve_4x4_f32` | new (NEON, ArmRAL FMA order) | numeric (298/300 bit-identical) |
| Matrix | `armral_cmplx_mat_mult_2x2_f16` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_mult_2x2_f32` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_mult_2x2_f32_iq` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_mult_4x4_f16` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_mult_4x4_f32` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_mult_4x4_f32_iq` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_vec_mult_batch_f32` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_vec_mult_batch_f32_pa` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_vec_mult_batch_i16` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_vec_mult_batch_i16_32bit` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_vec_mult_batch_i16_32bit_pa` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_vec_mult_batch_i16_pa` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_vec_mult_f16` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_vec_mult_f32` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_vec_mult_i16` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_mat_vec_mult_i16_32bit` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_matmul_aah_f32` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_matmul_ahb_f32` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_matmul_f32` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_matmul_i16` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_matmul_i16_32bit` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Matrix | `armral_cmplx_matmul_i16_noalloc` | new (NEON GEMM kernels; ofdm/ precoding uses another layout) | int16 bit-exact; float numeric |
| Modem | `armral_demodulation` | new (ArmRAL arithmetic) | bit-exact |
| Modem | `armral_modulation` | new (ArmRAL arithmetic) | bit-exact |
| Polar | `armral_polar_decode_block` | wrap cpu-fec (nr5g_polar_decode, fast-SSCL) | FER equal; noiseless bit-exact |
| Polar | `armral_polar_encode_block` | new (packed bits) | bit-exact |
| Polar | `armral_polar_frozen_mask` | new (cpu-fec construction) | bit-exact (n_pc_wm=1: TS 38.212, see compatibility.md) |
| Polar | `armral_polar_rate_matching` | new (packed bits) | bit-exact |
| Polar | `armral_polar_rate_matching_noalloc` | new (packed bits) | bit-exact |
| Polar | `armral_polar_rate_recovery` | new (packed bits) | bit-exact |
| Polar | `armral_polar_rate_recovery_noalloc` | new (packed bits) | bit-exact |
| Polar | `armral_polar_subchannel_deinterleave` | new (packed bits) | bit-exact |
| Polar | `armral_polar_subchannel_interleave` | new (packed bits) | bit-exact |
| SVD | `armral_svd_cf32` | new (one-sided Jacobi, NEON) | numeric |
| SVD | `armral_svd_cf32_noalloc` | new (one-sided Jacobi, NEON) | numeric |
| SVD | `armral_svd_cf32_noalloc_buffer_size` | new (one-sided Jacobi, NEON) | numeric |
| Sequence | `armral_scramble_code_block` | new (XOR with the caller's sequence; ofdm/ generates its own) | bit-exact |
| Sequence | `armral_seq_generator` | wrap sibling ofdm/ (dsp_seq_gold_packed) | bit-exact |
| TBCC | `armral_tail_biting_convolutional_decode_block` | new (NEON wrap-around Viterbi) | FER equal; noiseless bit-exact |
| TBCC | `armral_tail_biting_convolutional_decode_block_noalloc` | new (NEON wrap-around Viterbi) | FER equal; noiseless bit-exact |
| TBCC | `armral_tail_biting_convolutional_decode_block_noalloc_buffer_size` | new (NEON wrap-around Viterbi) | FER equal; noiseless bit-exact |
| TBCC | `armral_tail_biting_convolutional_encode_block` | new | bit-exact |
| Turbo | `armral_turbo_decode_batch` | wrap cpu-fec (lte_turbo_decode) | FER equal or better |
| Turbo | `armral_turbo_decode_batch_noalloc` | wrap cpu-fec (lte_turbo_decode) | FER equal or better |
| Turbo | `armral_turbo_decode_batch_noalloc_buffer_size` | wrap cpu-fec (lte_turbo_decode) | FER equal or better |
| Turbo | `armral_turbo_decode_block` | wrap cpu-fec (lte_turbo_decode) | FER equal or better |
| Turbo | `armral_turbo_decode_block_noalloc` | wrap cpu-fec (lte_turbo_decode) | FER equal or better |
| Turbo | `armral_turbo_decode_block_noalloc_buffer_size` | wrap cpu-fec (lte_turbo_decode) | FER equal or better |
| Turbo | `armral_turbo_encode_block` | wrap cpu-fec (lte_turbo_encode) | bit-exact |
| Turbo | `armral_turbo_encode_block_noalloc` | wrap cpu-fec (lte_turbo_encode) | bit-exact |
| Turbo | `armral_turbo_perm_idx_init` | new (TS 36.212 5.1.4.1, packed) | bit-exact |
| Turbo | `armral_turbo_rate_matching` | new (TS 36.212 5.1.4.1, packed) | bit-exact |
| Turbo | `armral_turbo_rate_matching_noalloc` | new (TS 36.212 5.1.4.1, packed) | bit-exact |
| Turbo | `armral_turbo_rate_matching_noalloc_buffer_size` | new (TS 36.212 5.1.4.1, packed) | bit-exact |
| Turbo | `armral_turbo_rate_recovery` | new (TS 36.212 5.1.4.1, packed) | bit-exact |
| Turbo | `armral_turbo_rate_recovery_noalloc` | new (TS 36.212 5.1.4.1, packed) | bit-exact |
| Turbo | `armral_turbo_rate_recovery_noalloc_buffer_size` | new (TS 36.212 5.1.4.1, packed) | bit-exact |
| Vector | `armral_cmplx_vecdot_f16` | new (NEON) | int16 bit-exact; float numeric |
| Vector | `armral_cmplx_vecdot_f16_2` | new (NEON) | int16 bit-exact; float numeric |
| Vector | `armral_cmplx_vecdot_f32` | new (NEON) | int16 bit-exact; float numeric |
| Vector | `armral_cmplx_vecdot_f32_2` | new (NEON) | int16 bit-exact; float numeric |
| Vector | `armral_cmplx_vecdot_i16` | new (NEON) | int16 bit-exact; float numeric |
| Vector | `armral_cmplx_vecdot_i16_2` | new (NEON) | int16 bit-exact; float numeric |
| Vector | `armral_cmplx_vecdot_i16_2_32bit` | new (NEON) | int16 bit-exact; float numeric |
| Vector | `armral_cmplx_vecdot_i16_32bit` | new (NEON) | int16 bit-exact; float numeric |
| Vector | `armral_cmplx_vecmul_f16` | new (NEON) | int16 bit-exact; float numeric |
| Vector | `armral_cmplx_vecmul_f16_2` | new (NEON) | int16 bit-exact; float numeric |
| Vector | `armral_cmplx_vecmul_f32` | new (NEON) | int16 bit-exact; float numeric |
| Vector | `armral_cmplx_vecmul_f32_2` | new (NEON) | int16 bit-exact; float numeric |
| Vector | `armral_cmplx_vecmul_i16` | new (NEON) | int16 bit-exact; float numeric |
| Vector | `armral_cmplx_vecmul_i16_2` | new (NEON) | int16 bit-exact; float numeric |

Summary: new in compat 97, status only 3, wrap cpu-fec 35, wrap sibling 48.
