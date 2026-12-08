# Intel Arc B570 runtime validation

**Validation date:** 2026-12-08  
**Status:** Kitchen XPU provider and selected operators pass in an isolated Windows ComfyUI process. Full model inference has not yet been tested.

## Scope and safety boundary

All local runtime validation described here was performed in the disposable copy:

`C:\\ComfyUI-XPU-Compat-Kitchen`

The original `C:\\ComfyUI` installation and the baseline copy `C:\\ComfyUI-XPU-Compat` were not modified. The test did not install the AIMDO XPU provider, replace PyTorch, enable the optional experimental adapter patches, load a model, or execute a workflow.

The Kitchen 0.2.42 installation in the disposable copy was backed up before replacing it with the matching 0.2.41 canonical package and XPU provider. The backup is under the local experiment's `_rollback/kitchen-0.2.42` directory.

## Runtime stack

| Component | Tested value |
|---|---|
| OS/runtime | Windows x64 portable environment |
| Python | 3.13.14 x64 |
| PyTorch | 2.14.1+xpu |
| torchvision | 0.29.1+xpu |
| torchaudio | 2.11.0+xpu |
| GPU | Intel Arc B570 |
| ComfyUI | 0.47.0, commit `4ff9e8438fef74e5953a852e9ce22b738f0c837a` |
| Intel llm-scaler adapter source | `3f107f5a1ef18596d525ae37357db30ede235179` |
| OmniXPU kernel | `0.2.0b4+torch214.bmg` |
| canonical comfy-kitchen | 0.2.41 |
| comfy-kitchen-xpu-runtime | 0.2.41 |
| comfy-aimdo | 0.6.0 (existing package; no XPU provider installed) |
| OmniXPU target | `bmg`, core-only |

### Provider artifact provenance

Kitchen XPU provider source revision:

`f0c819df483e7db89da8535b1e0d6e2f80eb91fa`

Locally downloaded wheel SHA256 values matched the GitHub Actions artifact:

- `comfy_kitchen-0.2.41-py3-none-any.whl`: `d0c5b91d5a75d538440c595b9d613a47ab9bd68d4bb90a3ef75ea320686f6f91`
- `comfy_kitchen_xpu_runtime-0.2.41-py3-none-any.whl`: `c84a587b8d8c87dff1d0e3b300c7822a4e86594d1860c79c3eb5442779706257`

The provider manifest was checked for the canonical package/version, provider version, pinned source revision, source wheel hash, Windows platform, Torch XPU version, BMG target, and vendored source-file hashes. The provider is a third-party implementation referenced by Intel's integration/build scripts; it is not Intel-maintained code.

## Independent Kitchen operator tests

The following tests were run on the actual Arc B570 using the matching Kitchen XPU provider. The selected backend was explicitly checked through Kitchen's registry.

### FP16 Linear

- Shape: input `(8, 64)`, weight `(32, 64)`.
- Backend: `xpu`.
- Output: `xpu:0`, FP16, shape `(8, 32)`.
- CPU `torch.nn.functional.linear` comparison: maximum absolute error 0; mean absolute error 0.
- Result: **PASS**.

### INT8 matrix multiplication

- Inputs: INT8 matrices `(8, 64)` and `(64, 32)`, values in `[-8, 8]`.
- Native `omni_xpu_kernel._C.int8.mm_int8` was present.
- Backend: `xpu`.
- Output: `xpu:0`, INT32, shape `(8, 32)`.
- CPU INT32 matrix multiplication comparison: exact match, maximum and mean error 0.
- Result: **PASS**.

### INT8 Linear

- Input shape: `(8, 64)`; output width: 32.
- Both FP16 and BF16 activation paths executed on XPU and produced finite outputs with the expected device, dtype, and shape.
- Comparison against the CPU reference:
  - FP16: maximum absolute error 0.011962890625; mean absolute error 0.0022947490215301514.
  - BF16: maximum absolute error 0.03125; mean absolute error 0.007913053035736084.
- Result: **execution PASS; numerical discrepancy remains under investigation**. The result is not described as bitwise equivalent.

### Rowwise quantization and prequantized INT8 Linear

The rowwise quantization and prequantized linear stages were tested separately.

- FP16 rowwise quantization: 7 of 512 INT8 values differed between CPU and XPU; reported scale maximum and mean absolute errors were both 0.
- BF16 rowwise quantization: 55 of 512 INT8 values differed; scale maximum absolute error was (1.862645149230957 \\times 10^{-9}), mean absolute error (4.656612873077393 \\times 10^{-10}).
- The precise cause of the quantized-value mismatches has not yet been established; rounding-boundary behavior is a hypothesis, not a confirmed diagnosis.
- Using the same XPU-produced quantized activation and its scale, native prequantized INT8 Linear was compared with a CPU INT32-GEMM reference. For FP32, FP16, and BF16 output modes, maximum and mean absolute errors were 0 in both activation dtype test cases.
- Result: **prequantized INT8 Linear PASS for the tested shapes and values**. This isolates the observed discrepancy to a stage before or during activation quantization rather than demonstrating a mismatch in the tested prequantized GEMM/rescale/output conversion path.

These are operator-level tests, not a full model-level validation.

## ComfyUI same-process integration test

ComfyUI was started from the isolated copy on:

`http://127.0.0.1:8189`

The startup log and a temporary diagnostic custom node provided the following evidence:

1. ComfyUI executed the `ComfyUI-OmniXPU` prestartup script.
2. ComfyUI enumerated the Kitchen XPU backend as `available: True`, `disabled: False`, with no unavailable reason.
3. The diagnostic node imported `comfy_kitchen` from the provider's vendored path under `comfy_kitchen_xpu_runtime\\_vendor\\comfy_kitchen`, confirming that provider routing was active in the ComfyUI process.
4. The diagnostic node confirmed the GPU as `Intel(R) Arc(TM) B570 Graphics` and the Torch build as `2.14.1+xpu`.
5. Kitchen registry selection returned `xpu` for `fp16_linear`.
6. The diagnostic node executed FP16 Linear on `xpu:0`; output shape was `(4, 32)`, output was finite, and CPU reference maximum/mean absolute errors were both 0.
7. ComfyUI proceeded to `Starting server` and logged the listening URL `http://127.0.0.1:8189`.

The OmniXPU adapter logged its optional patches as skipped/disabled, including attention, rotary, norm, FP8 model, INT8 FFN, writable-weight, and other model-specific patches. This was intentional for the first integration smoke test. The AIMDO memory compiler adapter was also skipped by environment configuration.

### Warnings and interpretation

- ComfyUI warned that installed Kitchen 0.2.41 is below its recommended 0.2.42. Version 0.2.41 is intentional here because the provider manifest is pinned to canonical Kitchen 0.2.41. Do not upgrade it independently without a matching provider.
- The existing AIMDO package logged that it could not autodetect an AIMDO implementation and assumed Nvidia. The AIMDO XPU provider was deliberately not installed, and AIMDO memory-compiler takeover was not tested.
- The log confirms that ComfyUI reached server startup. It does not by itself prove browser interaction, model loading, or image generation.

## Current conclusion

**Validated on the actual Arc B570:**

- The Windows BMG OmniXPU native wheel imports and its tested native operators execute.
- The Kitchen XPU provider routes imports to its vendored Kitchen implementation.
- Kitchen reports an available XPU backend.
- FP16 Linear and INT8 matrix multiplication match their tested CPU references exactly.
- Prequantized INT8 Linear matches the tested CPU INT32 reference for FP32, FP16, and BF16 outputs.
- The Kitchen XPU backend can be selected and an operator executed from within the actual ComfyUI process.
- ComfyUI 0.47.0 starts successfully in the isolated XPU environment.

**Not yet validated:**

- Full model loading and end-to-end ComfyUI inference.
- Actual workflow integration with model-specific OmniXPU patches.
- AIMDO XPU provider and DynamicVRAM integration.
- Optional adapter patches that were disabled for this smoke test.
- Numerical cause of the small CPU/XPU rowwise quantization differences.
- Performance, memory pressure, long-run stability, and broader model coverage.

The next meaningful milestone is a controlled model-load and single-workflow inference test in this same isolated environment, with model and workflow selection recorded before execution.
