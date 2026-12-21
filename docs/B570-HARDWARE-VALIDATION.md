# Intel Arc B570 hardware validation log

**Status:** representative standalone native-operator validation completed. ComfyUI integration and workflow results are documented separately in `COMFYUI-INTEGRATION-STATUS.md` and `b570-runtime-validation.md`. This document records only tests actually run on physical hardware.  
**Last updated:** 2026-12-21  
**Test scope:** native `omni_xpu_kernel` wheel smoke and numerical checks. This is not a claim that all OmniXPU operators or the full ComfyUI integration are supported.

## 1. Test platform

| Item | Value |
|---|---|
| GPU | Intel Arc B570 Graphics |
| PCI device ID | `0xE20C` |
| Reported XPU memory | 9872 MB |
| Python | CPython 3.13 x64 |
| PyTorch | `2.14.1+xpu` |
| Intel XPU runtime | 2026.1.0 |
| Wheel | `omni_xpu_kernel-0.2.0b4+torch214.bmg-cp313-cp313-win_amd64.whl` |
| Build profile | BMG, core-only; CUTE disabled |
| Install/test environment | Official ComfyUI embedded Python environment |

The wheel was installed with `pip install --no-deps`. Import succeeded, `torch.xpu.is_available()` returned true, and PyTorch identified the device as Intel Arc B570.

## 2. Device identification and policy warning

The runtime identifies the physical device ID `0xE20C`, but the current package does not map it to a named BMG SKU:

- `physical_bmg_sku = unknown`
- `bmg_sku = unknown`
- `kernel_profile = generic-bmg`
- `policy_id = generic-bmg-v1`
- `policy_status = experimental-fallback`
- `performance_claim_allowed = false`

The runtime emits a warning that functional support may be accepted independently, while performance claims are not allowed. This warning did **not** prevent the tested operators from running. It must not be interpreted as proof of B570-specific tuning or vendor certification.

Do not force-map B570 to B580 merely to obtain a named SKU policy.

## 3. Tests completed

All tests below were run on the physical B570, not on the GitHub Actions runner.

### 3.1 RMSNorm

Operator: `omni_xpu_kernel.norm.rms_norm(weight, input, eps)`

Input shape was `[4, hidden_size]`; weight shape was `[hidden_size]`. The reference computed the RMS normalization in FP32 and cast the result back to the tested dtype.

| Input dtype | Hidden size | Max absolute error | Mean absolute error | NaN / Inf | Result |
|---|---:|---:|---:|---|---|
| FP16 | 1024 | 0 | 0 | none | PASS |
| FP16 | 4096 | 0 | 0 | none | PASS |
| FP16 | 8192 | 0 | 0 | none | PASS |
| BF16 | 1024 | 0.00390625 | 0.0000009537 | none | PASS |
| BF16 | 4096 | 0 | 0 | none | PASS |
| BF16 | 8192 | 0 | 0 | none | PASS |

The BF16 / 1024 case had a small non-zero difference; it was not treated as an exact-match result. All tested outputs were finite.

### 3.2 INT8 matrix multiplication

Operator: `omni_xpu_kernel.int8.mm_int8(a, b)`

- A: INT8 `[64, 256]`
- B: INT8 `[256, 128]`
- Output: XPU INT32 `[64, 128]`
- Reference: CPU INT32 matrix multiplication

**Result:** PASS. Maximum absolute error was 0; output exactly matched the CPU reference.

### 3.3 Rowwise activation quantization and dequantization

Operators:

- `omni_xpu_kernel.int8.quantize_int8_rowwise(x)`
- `omni_xpu_kernel.int8.dequantize_int8_simple(q, scale)`

Input shape: `[4, 1024]`; tested FP16 and BF16.

| Input dtype | Quantized dtype / range | Scale dtype / shape | Max abs. error after dequantization | Mean abs. error | NaN / Inf | Result |
|---|---|---|---:|---:|---|---|
| FP16 | INT8, -127..127 | FP32, [4, 1] | 0.01355273 | 0.00648718 | none | PASS |
| BF16 | INT8, -127..127 | FP32, [4, 1] | 0.01444082 | 0.00657980 | none | PASS |

The dequantized output is FP32. These differences are quantization error, not an exact-match comparison.

### 3.4 INT8 Linear

Operator: `omni_xpu_kernel.int8.int8_linear(x, weight, weight_scale, bias=None, out_dtype=...)`

First test:

- Activation: `[4, 256]`
- Weight: INT8 `[128, 256]`
- Weight scale: per-output-channel
- Bias: omitted
- Output: `[4, 128]`
- Tested activation/output dtypes: FP16 and BF16
- Reference: same rowwise-quantized activation and INT8 weight, CPU INT32 accumulation, scale multiplication, and cast to output dtype

| Dtype | Max absolute error | Mean absolute error | NaN / Inf | Result |
|---|---:|---:|---|---|
| FP16 | 0 | 0 | none | PASS |
| BF16 | 0 | 0 | none | PASS |

Both outputs exactly matched the independently calculated reference for these test inputs.


### 3.5 Larger INT8 Linear case

A second, larger INT8 Linear test was completed after the initial case:

- Activation: `[16, 1024]`
- Weight: INT8 `[512, 1024]`
- Output: `[16, 512]`
- Bias: enabled
- Tested activation/output dtypes: FP16 and BF16
- Reference: rowwise-quantized activation, CPU INT32 matrix multiplication, activation/weight scale multiplication, bias addition, then cast to the requested output dtype

| Dtype | Max absolute error | Mean absolute error | NaN / Inf | Result |
|---|---:|---:|---|---|
| FP16 | 0 | 0 | none | PASS |
| BF16 | 0 | 0 | none | PASS |

Both tested outputs exactly matched the independently calculated reference. This extends the tested INT8 Linear coverage, but does not establish support for arbitrary dimensions or all optional paths.

### 3.6 FP8 quantize and dequantize

Python exports inspected in `omni_xpu_kernel.fp8`:

- `quantize_per_tensor(x, scale, out_dtype=torch.float8_e4m3fn)`
- `dequantize_per_tensor(x, scale, out_dtype=torch.bfloat16)`
- `stochastic_rounding(x, rng, out_dtype=torch.float8_e4m3fn)`

The native capability report listed `quantize_per_tensor`, `dequantize_per_tensor`, and `stochastic_rounding`. The tested scale was an XPU FP32 scalar with value `1.0`; input shape was `[4, 1024]`.

| Input dtype | FP8 dtype | Dequantized output dtype | Max / mean abs. error vs direct FP8 cast reference | Result |
|---|---|---|---:|---|
| FP16 | E4M3FN | FP16 | 0 / 0 | PASS |
| BF16 | E4M3FN | BF16 | 0 / 0 | PASS |
| FP16 | E5M2 | FP16 | 0 / 0 | PASS |
| BF16 | E5M2 | BF16 | 0 / 0 | PASS |

**Reference interpretation:** the reference was the input converted to the same FP8 dtype and then cast back to the original input dtype. Therefore, zero error establishes agreement with that direct-cast reference for these inputs; it does not mean FP8 quantization is lossless relative to the original full-precision values.

### 3.7 FP8 stochastic rounding

The stochastic rounding kernel was tested with input shape `[4, 1024]` for all four combinations of FP16/BF16 input and E4M3FN/E5M2 output. All calls completed successfully; output dtype, shape, and XPU device were correct. Because PyTorch XPU does not implement `isinf` for these FP8 tensors (and some direct FP8 arithmetic such as `abs` is also unsupported), finite-value checks were performed after converting the output to FP32.

A follow-up RNG behavior test used shape `[16, 1024]` (16,384 elements) for each combination. It compared two executions with the same RNG tensor, a run with a different RNG tensor, and ordinary `quantize_per_tensor` output:

| Input → FP8 | Same RNG repeat identical | Elements changed with different RNG | Different RNG changed (%) | Different from deterministic quantize | Stochastic max abs. error vs input | Deterministic max abs. error vs input |
|---|---|---:|---:|---:|---:|---:|
| FP16 → E4M3FN | yes | 5,421 / 16,384 | 33.09% | 4,048 | 0.2421875 | 0.125 |
| BF16 → E4M3FN | yes | 5,388 / 16,384 | 32.88% | 4,062 | 0.234375 | 0.125 |
| FP16 → E5M2 | yes | 5,441 / 16,384 | 33.21% | 4,064 | 0.6484375 | 0.3515625 |
| BF16 → E5M2 | yes | 5,495 / 16,384 | 33.54% | 4,149 | 0.46875 | 0.3125 |

**Result:** reproducibility and RNG sensitivity both PASS for all four combinations. Identical input plus identical RNG produced bitwise-identical FP32-converted outputs; changing the RNG changed roughly one third of the output elements. The stochastic outputs also differed from deterministic quantization as expected.

The stochastic maximum absolute errors were higher than the deterministic round-to-nearest comparison in these samples. This is not by itself a failure: stochastic rounding can select either adjacent representable value rather than always selecting the nearest one. However, these tests do **not** establish statistical unbiasedness, error-distribution quality, or long-run RNG quality. Those require separate repeated-sample statistical tests.

The runtime continued to emit the generic BMG `experimental-fallback` warning for device ID `0xE20C`; the warning did not prevent these FP8 tests from executing and does not authorize performance claims.

## 4. API inventory observation

The runtime's earlier `native_capabilities()` report listed `quantize_int8_rowwise_fused`, but the Python `omni_xpu_kernel.int8` module did not export that attribute when checked with `hasattr`. The non-fused `quantize_int8_rowwise` function is exported and was tested successfully.

This is recorded as an API/capability-report discrepancy to investigate; it is not evidence that the underlying fused native implementation is broken.

## 5. What these results establish — and what they do not

Established for the tested wheel and test inputs:

- The wheel imports in the stated Windows / Python / PyTorch XPU environment.
- The tested FP16/BF16 RMSNorm cases execute and produce finite outputs.
- The tested INT8 GEMM exactly matches an INT32 CPU reference.
- The tested rowwise quantization/dequantization paths execute for FP16 and BF16.
- The tested INT8 Linear cases execute for FP16 and BF16 and exactly match their quantized CPU references, including one larger biased case.
- The tested FP8 quantize/dequantize cases agree with the direct FP8-cast reference for FP16/BF16 inputs and E4M3FN/E5M2 outputs.
- FP8 stochastic rounding executes for all four dtype combinations; same-RNG reproducibility and different-RNG sensitivity passed.
- The oneDNN FP8 W8A16 GEMM path executes for FP16/BF16 activations and E4M3FN/E5M2 weights at the tested shapes, with and without bias, and with non-unit per-output-channel scales.
- A final contiguous FP8 GEMM M sweep passed for M=1, 2, 4, 8, 16, 32, and 64 at K=2048, N=128, across all four FP16/BF16 × E4M3FN/E5M2 combinations.
- The final layout probes established explicit interface constraints: activation and weight tensors must be contiguous, and the tested GEMM entry point requires a 2D activation tensor `[M, K]`.

Not established:

- Compatibility of every exported native operator, shape, dtype, or layout. In particular, non-contiguous inputs/weights and 3D activations are rejected by the tested FP8 GEMM entry point.
- Performance, stability under long workloads, or memory-pressure behavior. These will be observed during ordinary ComfyUI use rather than claimed from the current operator tests.
- B570-specific optimization; the runtime currently reports a generic BMG experimental fallback and disallows performance claims.
- CUTE / FMHA support (CUTE was excluded from this build).
- Full compatibility with every `comfy_kitchen` operator, AIMDO XPU integration, every `ComfyUI-OmniXPU` adapter, or arbitrary end-to-end ComfyUI workflow. Scoped Kitchen-provider and ComfyUI workflow integration has since been validated separately; see `b570-runtime-validation.md`.
- Compatibility with other Battlemage GPUs or other driver/runtime versions.

## 6. Remaining work and relationship to ComfyUI integration

The representative standalone operator-validation phase is complete for the current project milestone. Testing every exported operator, shape, dtype, and layout remains out of scope.

The following native-operator limitations remain:

- Statistical unbiasedness and long-run RNG quality of FP8 stochastic rounding.
- Non-contiguous FP8 GEMM tensors: the tested API explicitly rejects non-contiguous activation and weight tensors.
- 3D or higher-rank activation input to `try_onednn_w8a16_fp8`: the tested entry point requires a 2D `[M, K]` activation.
- FP8 GEMM shapes outside the recorded M sweep and previously recorded K/N combinations.
- Other native operator families not shown to be required by the tested ComfyUI workflows, including CUTE/FMHA.
- Long-duration native workload stability, memory-pressure behavior, and comparative performance.
- Compatibility with other Battlemage GPUs or other driver/runtime versions.

**ComfyUI integration is no longer the next phase:** scoped integration with the matching Kitchen XPU provider and end-to-end SD 1.5 / Z-Image Turbo workflows has since been completed on the B570. See `b570-runtime-validation.md` for the actual runtime evidence and its limits, and `COMFYUI-INTEGRATION-STATUS.md` for the consolidated project status.

Remaining project work includes broader model/workflow coverage and, after that work, a longer observation/diagnosis effort for the intermittent Z-Image Turbo sampler slowdown. Short-batch repeat checks have already been performed; long-duration stress, multi-hour memory-leak behavior, and OOM recovery have not. The slowdown remains unresolved with unknown cause and is deferred until the other functional coverage is addressed.

A build or import success must not be presented as an operator runtime pass. Unsupported layouts/ranks above are interface constraints observed in this test, not evidence of a B570 hardware failure.


### 3.8 FP8 GEMM (oneDNN W8A16)

Operator inspected and tested: `omni_xpu_kernel.linear.onednn_w8a16_fp8(x, weight, scales, bias=None)`, with the optional `try_onednn_w8a16_fp8` wrapper used for primitive availability checks.

The exposed interface accepts activation `x [..., K]` in FP16/BF16, FP8 weight `[N, K]`, FP32 per-output-channel scales `[N]`, optional bias `[N]`, and returns `[..., N]` in the activation dtype.

**Shape constraint discovered during testing:** an initial probe at `M=16, K=256, N=128` was rejected with `FP8 GEMM shape outside efficient range`; the implementation reported the requirements `M<=8192, K>=2048, effective_N<=4096`. This was a precondition failure before primitive creation, not evidence of unsupported B570 hardware. All subsequent tests used `K=2048`.

#### Primitive and correctness test: M=16, K=2048, N=128, bias enabled

- Weight formats: E4M3FN and E5M2.
- Activation/output formats: FP16 and BF16.
- Per-channel scales: FP32 XPU tensor of ones.
- Bias: enabled.
- Reference: CPU/XPU-independent FP32 matrix multiplication using the actual quantized FP8 weights, followed by bias addition and cast to the activation dtype.

| Activation dtype | Weight dtype | Primitive | Max abs. error | Mean abs. error | NaN / Inf | Result |
|---|---|---|---:|---:|---|---|
| FP16 | E4M3FN | available | 0 | 0 | none | PASS |
| BF16 | E4M3FN | available | 0 | 0 | none | PASS |
| FP16 | E5M2 | available | 0.001953125 | 0.0000010729 | none | PASS |
| BF16 | E5M2 | available | 0 | 0 | none | PASS |

After this test, the success cache contained four entries (4 misses, size 4); the failure cache had zero failures and zero negative hits.

#### Larger no-bias test: M=64, K=2048, N=512

- Bias: omitted (`None`).
- Per-channel scales: FP32 XPU tensor of ones.
- Reference: CPU FP32 matrix multiplication using the actual FP8 weights, then cast to the activation dtype.

| Activation dtype | Weight dtype | Primitive | Max abs. error | Mean abs. error | NaN / Inf | Result |
|---|---|---|---:|---:|---|---|
| FP16 | E4M3FN | available | 0.001953125 | 0.0000002103 | none | PASS |
| BF16 | E4M3FN | available | 0.0000076294 | 0.000000000233 | none | PASS |
| FP16 | E5M2 | available | 0.00390625 | 0.0000005677 | none | PASS |
| BF16 | E5M2 | available | 0.0009765625 | 0.00000003167 | none | PASS |

All outputs had shape `[64, 512]`, the expected activation dtype, and finite values.

#### Non-unit per-output-channel scale test: M=64, K=2048, N=512

- Bias: omitted (`None`).
- Scales: independent FP32 values per output channel, generated in the approximate range 0.1–1.0.
- Reference: CPU FP32 matrix multiplication using the actual FP8 weights multiplied by their corresponding per-channel scales.

| Activation dtype | Weight dtype | Primitive | Max abs. error | Mean abs. error | NaN / Inf | Result |
|---|---|---|---:|---:|---|---|
| FP16 | E4M3FN | available | 0.001953125 | 0.0000003974 | none | PASS |
| BF16 | E4M3FN | available | 0.015625 | 0.0000008123 | none | PASS |
| FP16 | E5M2 | available | 0.00390625 | 0.0000004752 | none | PASS |
| BF16 | E5M2 | available | 0.0078125 | 0.0000005044 | none | PASS |

All outputs had shape `[64, 512]`, the expected activation dtype, and finite values. The BF16/E4M3FN case had a maximum absolute difference of 0.015625 but a mean absolute difference below 1e-6; this is recorded as a measured difference, not an exact match.

**Current conclusion:** on this physical Arc B570 and the stated wheel/runtime stack, the oneDNN FP8 W8A16 GEMM path successfully created and executed primitives for all four activation/weight dtype combinations at the tested shapes. Both bias-present and bias-omitted calls passed; non-unit per-output-channel scales also passed the finite-output and CPU-reference comparisons. No primitive failures were recorded in the reported cache statistics.

This does not establish support for arbitrary shapes, all layouts, extreme scale values, performance, or end-to-end ComfyUI integration. The implementation's reported shape precondition must be respected; the `K=256` probe was rejected before primitive creation.


#### Expanded per-channel scale range: approximately 0.1–4.0

A further no-bias test used M=64, K=2048, N=512, with independent FP32 scales per output channel spanning approximately 0.1–4.0. The reference used CPU FP64 matrix multiplication with the actual FP8 weights and scales, then cast to the activation dtype.

| Activation dtype | Weight dtype | Observed scale range | Max abs. error | Mean abs. error | Different elements | NaN / Inf | Result |
|---|---|---:|---:|---:|---:|---|---|
| FP16 | E4M3FN | 0.1150–3.9677 | 0.015625 | 0.0000015120 | 22 / 32768 | none | PASS |
| FP16 | E5M2 | 0.1019–3.9987 | 0.0078125 | 0.0000005372 | 20 / 32768 | none | PASS |
| BF16 | E4M3FN | 0.1003–3.9947 | 0.00048828125 | 0.00000001583 | 2 / 32768 | none | PASS |
| BF16 | E5M2 | 0.1087–3.9981 | 0.0000152588 | 0.000000000597 | 3 / 32768 | none | PASS |

All four calls returned [64, 512] outputs in the activation dtype. No NaN or Inf was observed. These results extend the tested scale range; they do not establish behavior for arbitrary or extreme scales.

#### Bias combined with non-unit per-channel scales

A test combined optional bias with independent per-output-channel FP32 scales in approximately the range 0.1–4.0, using M=64, K=2048, N=512. Bias was generated in the same dtype as the activation. The reference used CPU FP64 for the scaled matrix multiplication and bias addition, followed by conversion to the activation dtype.

| Activation dtype | Weight dtype | Observed scale range | Max abs. error | Mean abs. error | Different elements | NaN / Inf | Result |
|---|---|---:|---:|---:|---:|---|---|
| FP16 | E4M3FN | 0.1074–3.9915 | 0.0078125 | 0.0000003057 | 21 / 32768 | none | PASS |
| FP16 | E5M2 | 0.1018–3.9940 | 0.015625 | 0.0000009236 | 18 / 32768 | none | PASS |
| BF16 | E4M3FN | 0.1065–3.9896 | 0 | 0 | 0 / 32768 | none | PASS |
| BF16 | E5M2 | 0.1054–3.9974 | 0.03125 | 0.0000011921 | 2 / 32768 | none | PASS |

**API constraint observed:** the native call rejects a bias whose dtype differs from the activation dtype (RuntimeError: bias dtype must match x dtype). An initial FP16-input test using FP32 bias stopped at this validation error; after casting bias to FP16 (and using BF16 bias for BF16 input), all four combinations passed. This is an argument validation requirement, not a GPU capability failure.

#### FP8 weight value-boundary test (sparse)

A sparse boundary test used M=64, K=2048, N=512, scale=1, no bias, and one non-zero weight per output channel. The tested values included zero, positive/negative minimum subnormal, minimum normal, ±1, ±half maximum finite, and ±maximum finite for each FP8 format.

| Activation dtype | Weight dtype | Maximum finite weight magnitude | Output max abs. | Max / mean abs. error vs CPU FP64 reference cast to activation dtype | NaN / Inf | Result |
|---|---|---:|---:|---:|---|---|
| FP16 | E4M3FN | 448 | 419.0 | 0 / 0 | none | PASS |
| FP16 | E5M2 | 57344 | 61056.0 | 0 / 0 | none | PASS |
| BF16 | E4M3FN | 448 | 412.0 | 0 / 0 | none | PASS |
| BF16 | E5M2 | 57344 | 50688.0 | 0 / 0 | none | PASS |

The FP8 weight tensors contained no NaN or Inf after conversion. All outputs were finite and exactly matched the stated casted CPU FP64 reference for this sparse pattern. This is a sparse value-boundary test, not a dense worst-case accumulation test.

#### Dense medium-to-high-magnitude FP8 weights

A dense test used all non-zero weights, M=64, K=2048, N=512, no bias, scale=1. Weight magnitudes were randomly distributed between 50% and 90% of the corresponding FP8 maximum finite value, with random signs. Input amplitudes were scaled down (0.01 for E4M3FN and 0.0005 for E5M2) to keep outputs in range. The reference used CPU FP64 matrix multiplication and cast to the activation dtype.

| Activation dtype | Weight dtype | Observed weight range | Output max abs. | Max abs. error | Mean abs. error | Different elements | NaN / Inf | Result |
|---|---|---:|---:|---:|---:|---:|---|---|
| FP16 | E4M3FN | -416 to 416 | 545.0 | 0.125 | 0.0000111461 | 17 / 32768 | none | PASS |
| FP16 | E5M2 | -49152 to 49152 | 4058.0 | 0 | 0 | 0 / 32768 | none | PASS |
| BF16 | E4M3FN | -416 to 416 | 596.0 | 0.0625 | 0.00000190735 | 1 / 32768 | none | PASS |
| BF16 | E5M2 | -49152 to 49152 | 4000.0 | 0.0000610352 | 0.000000001863 | 1 / 32768 | none | PASS |

The weight non-zero ratio was 100% in all cases. All four outputs were finite and had the expected shape and dtype. The non-zero differences were sparse; the table reports measured differences rather than exact matches.

#### Dense maximum-finite FP8 weights

A further dense test set every weight element to either the positive or negative maximum finite value of its FP8 format, with random signs. It used M=64, K=2048, N=512, scale=1, no bias, and reduced input amplitudes (0.01 for E4M3FN and 0.0005 for E5M2). The reference used CPU FP64 matrix multiplication and cast to the activation dtype.

| Activation dtype | Weight dtype | Weight values | Output max abs. | Max abs. error | Mean abs. error | Different elements | NaN / Inf | Result |
|---|---|---|---:|---:|---:|---:|---|---|
| FP16 | E4M3FN | ±448 | 910.0 | 0.0625 | 0.00000907364 | 22 / 32768 | none | PASS |
| FP16 | E5M2 | ±57344 | 5532.0 | 0 | 0 | 0 / 32768 | none | PASS |
| BF16 | E4M3FN | ±448 | 900.0 | 0 | 0 | 0 / 32768 | none | PASS |
| BF16 | E5M2 | ±57344 | 5376.0 | 0.00390625 | 0.000000178814 | 2 / 32768 | none | PASS |

All weight tensors had a 100% non-zero ratio, and no weight or output NaN/Inf was observed. All four calls returned the expected output shape and dtype.

**Interpretation limit:** signs were randomized, so positive and negative products partially cancel. This demonstrates successful dense execution with maximum-finite FP8 weight magnitudes for these inputs; it does not test the worst-case same-sign accumulation or prove that output overflow handling is correct. A separate controlled accumulation-boundary test remains planned.


#### Dense same-sign accumulation and FP16 output overflow boundary

A controlled accumulation stress test used M=64, K=2048, N=512, dense E5M2 weights set uniformly to the positive maximum finite value (57344), per-output-channel scales of 1.0, and no bias. Every activation element was also positive and constant within each test, eliminating cancellation from mixed signs. FP16 and BF16 activations were tested.

For the initial sweep, the activation levels were 0.0001, 0.00025, 0.0005, 0.00075, and 0.001. The reference was calculated from the actual stored activation scalar in FP64, multiplied by K and the FP8 weight value, then converted to the activation/output dtype.

| Activation dtype | Input level | FP64 reference | Reference cast | Actual output | NaN / Inf | Result |
|---|---:|---:|---:|---:|---|---|
| FP16 | 0.0001 | 11746 | 11744 | 11744 | none | PASS |
| FP16 | 0.00025 | 29372 | 29376 | 29376 | none | PASS |
| FP16 | 0.0005 | 58744 | 58752 | 58752 | none | PASS |
| FP16 | 0.00075 | 88088 | Inf | Inf | 32768 Inf, no NaN | PASS |
| FP16 | 0.001 | 117488 | Inf | Inf | 32768 Inf, no NaN | PASS |
| BF16 | 0.0001 | 11760 | 11776 | 11776 | none | PASS |
| BF16 | 0.00025 | 29344 | 29312 | 29312 | none | PASS |
| BF16 | 0.0005 | 58688 | 58624 | 58624 | none | PASS |
| BF16 | 0.00075 | 88256 | 88064 | 88064 | none | PASS |
| BF16 | 0.001 | 117376 | 117248 | 117248 | none | PASS |

All finite outputs exactly matched the reference after conversion to the activation dtype. FP16 overflowed only where the reference conversion also produced Inf; BF16 remained finite for all tested levels.

A follow-up boundary probe tested two adjacent FP16 input values around the output conversion overflow threshold:

| Activation dtype | Actual stored input | FP64 reference | Reference cast | Actual output | NaN / Inf | Result |
|---|---:|---:|---:|---:|---|---|
| FP16 | 0.0005574226379394531 | 65464 | 65472 | 65472 | none | PASS |
| FP16 | 0.0005578994750976562 | 65520 | Inf | Inf | 32768 Inf, no NaN | PASS |
| BF16 | 0.00055694580078125 | 65408 | 65536 | 65536 | none | PASS |
| BF16 | 0.00055694580078125 | 65408 | 65536 | 65536 | none | PASS |

The two requested decimal values in the BF16 probe both rounded to the same stored BF16 input value (0.00055694580078125); therefore, these are duplicate BF16 input cases, not two distinct BF16 boundary points.

**Interpretation:** for this shape and controlled all-positive E5M2 maximum-weight pattern, the oneDNN FP8 GEMM output agrees with the independent FP64 reference after conversion to FP16/BF16. The FP16 result remains finite at the lower probe and becomes Inf at the next tested representable input, exactly where the reference conversion does. BF16 remains finite and returns 65536 at the corresponding tested input. These are output-dtype conversion observations under a deliberately constructed stress pattern; they do not establish behavior for every shape or every accumulation pattern.


#### Final representative shape and layout validation

The final standalone FP8 GEMM test used `linear.try_onednn_w8a16_fp8` on the physical B570 with K=2048 and N=128 for the M sweep. All calls used contiguous activation and weight tensors, per-channel FP32 scales equal to 1, and no bias. The four combinations were FP16/BF16 activations with E4M3FN/E5M2 weights.

**A. Contiguous M sweep**

| M | FP16 / E4M3FN | FP16 / E5M2 | BF16 / E4M3FN | BF16 / E5M2 |
|---:|---|---|---|---|
| 1 | PASS | PASS | PASS | PASS |
| 2 | PASS | PASS | PASS | PASS |
| 4 | PASS | PASS | PASS | PASS |
| 8 | PASS | PASS | PASS | PASS |
| 16 | PASS | PASS | PASS | PASS |
| 32 | PASS | PASS | PASS | PASS |
| 64 | PASS | PASS | PASS | PASS |

All 28 calls returned the expected `[M, 128]` shape and activation dtype. All outputs were finite (no NaN/Inf). The largest observed absolute difference from the CPU FP64 reference, converted to the activation dtype, was 0.015625 (FP16/E4M3FN at M=8); other non-exact cases had small, sparse differences. Zero error was observed for all BF16 combinations in this sweep. These are per-sample numerical observations, not a universal error bound.

Cache statistics after the sweep and layout probes:
- Success cache: 28 misses, size 28, 0 hits.
- Failure cache: 0 failures, 0 negative hits, size 0.

No call returned `None` in the tested sweep.

**B. Non-contiguous activation**

The activation was created as a sliced view with shape `[64, 2048]`, stride `(4096, 2)`. All four dtype combinations were rejected with:

```text
RuntimeError: x must be contiguous
```

**Result:** the tested FP8 GEMM entry point requires contiguous activation input. This is an explicit API/layout restriction observed at runtime, not a B570 hardware failure. Whether an upstream caller makes the tensor contiguous before dispatch was not tested here.

**C. Non-contiguous FP8 weight**

The FP8 weight was created as a sliced view with shape `[128, 2048]`, stride `(4096, 2)`. All four dtype combinations were rejected with:

```text
RuntimeError: weight must be contiguous
```

**Result:** the tested entry point requires contiguous FP8 weights. Whether an upstream caller materializes a contiguous weight before dispatch was not tested here.

**D. Three-dimensional activation**

A contiguous activation with shape `[4, 16, 2048]` was passed directly. All four dtype combinations were rejected with:

```text
RuntimeError: x must be 2D [M, K]
```

**Result:** this entry point accepts a 2D activation matrix, not an arbitrary `[..., K]` tensor as its Python doc summary might suggest. Flattening batch dimensions to `[M, K]` may be possible at the caller level, but was not part of this direct API test and is not claimed as verified.

**Final operator-level conclusion:** the representative FP8 GEMM validation is complete for this milestone. Contiguous 2D activation matrices passed the tested M range (1–64) for all four dtype combinations at K=2048/N=128. Non-contiguous activation, non-contiguous weights, and direct 3D activation were explicitly rejected by the API. These limitations will be checked against the actual ComfyUI integration call path rather than expanding standalone tests speculatively.
