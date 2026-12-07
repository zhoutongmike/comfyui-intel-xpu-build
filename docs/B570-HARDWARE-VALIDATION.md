# Intel Arc B570 hardware validation log

**Status:** ongoing; this document records only tests actually run on physical hardware.  
**Last updated:** 2026-12-07  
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

## 4. API inventory observation

The runtime's earlier `native_capabilities()` report listed `quantize_int8_rowwise_fused`, but the Python `omni_xpu_kernel.int8` module did not export that attribute when checked with `hasattr`. The non-fused `quantize_int8_rowwise` function is exported and was tested successfully.

This is recorded as an API/capability-report discrepancy to investigate; it is not evidence that the underlying fused native implementation is broken.

## 5. What these results establish — and what they do not

Established for the tested wheel and test inputs:

- The wheel imports in the stated Windows / Python / PyTorch XPU environment.
- The tested FP16/BF16 RMSNorm cases execute and produce finite outputs.
- The tested INT8 GEMM exactly matches an INT32 CPU reference.
- The tested rowwise quantization/dequantization paths execute for FP16 and BF16.
- The tested INT8 Linear cases execute for FP16 and BF16 and exactly match their quantized CPU references.

Not established:

- Compatibility of every exported native operator, shape, dtype, or layout.
- Performance, stability under long workloads, or memory-pressure behavior.
- B570-specific optimization; the runtime currently reports a generic BMG experimental fallback and disallows performance claims.
- CUTE / FMHA support (CUTE was excluded from this build).
- Integration with `comfy_kitchen`, AIMDO, `ComfyUI-OmniXPU`, or any end-to-end ComfyUI workflow.
- Compatibility with other Battlemage GPUs or other driver/runtime versions.

## 6. Next planned checks

Not yet run as of this update:

- Larger INT8 Linear case: activation `[16, 1024]`, weight `[512, 1024]`, output `[16, 512]`, with bias; FP16 and BF16.
- Broader shapes, edge cases, and additional operator families.
- End-to-end ComfyUI integration tests.

Test reports should be appended only after the corresponding command has actually run. A build or import success must not be presented as an operator runtime pass.
