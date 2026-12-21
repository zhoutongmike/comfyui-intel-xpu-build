# Intel Arc B570 runtime validation

**Validation date:** 2026-12-09  
**Status:** Z-Image Turbo INT8 and SD 1.5 inference both complete in the tested isolated environment. Kitchen XPU dispatch was observed during Z-Image sampling; an OmniXPU LayerNorm fast path was observed during SD 1.5 inference and traced through source to an ESIMD kernel implementation. This remains a scoped compatibility result, not a claim that every ComfyUI model, node, or optional acceleration path is supported.

## Scope and safety boundary

All local runtime validation described here was performed in the disposable copy:

`C:\\ComfyUI-XPU-Compat-Kitchen`

The original `C:\\ComfyUI` installation and baseline copy `C:\\ComfyUI-XPU-Compat` were not modified. Model files were read from the original installation through the experiment's `extra_model_paths_b570_test.yaml`; the experiment used its own ComfyUI and Python environment.

The Kitchen 0.2.42 installation in the disposable copy was backed up before replacing it with the matching 0.2.41 canonical package and XPU provider. The backup is under the local experiment's `_rollback/kitchen-0.2.42` directory.

Optional ComfyUI-OmniXPU model-specific patches remained disabled. No AIMDO XPU provider was installed, and no optional patch flags were enabled as part of this validation.

## Runtime stack

| Component | Tested value |
|---|---|
| OS/runtime | Windows x64 portable environment |
| Python | 3.13.14 x64 |
| PyTorch | 2.14.1+xpu |
| torchvision | 0.29.1+xpu |
| torchaudio | 2.11.0+xpu |
| GPU | Intel Arc B570, 10 GB |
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

These are operator-level tests, not a general model-level validation.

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

This integration test preceded model inference and is retained as a separate milestone.

## End-to-end Z-Image Turbo INT8 workflow

**Result: PASS, twice.**

A ComfyUI workflow based on the Z-Image Turbo INT8 text-to-image graph was run twice in the isolated environment.

### Workflow and models

- Diffusion model: `z_image_turbo_int8_convrot.safetensors`
- Text encoder: `qwen_3_4b_fp8_mixed.safetensors`
- VAE: `ae.safetensors`
- Resolution: 1024 × 1024
- Batch size: 1
- KSampler: 8 steps, CFG 1, `res_multistep`, `simple` scheduler, denoise 1
- Model sampling: AuraFlow, shift 3
- Seed: 42, fixed for both runs
- The three models were reported as loaded on `xpu:0`.

### Runs

| Run | Prompt | Result | ComfyUI execution time |
|---|---|---|---:|
| 1 | Initial image-generation prompt | Completed; output image generated | 59.60 s |
| 2 | Changed prompt; same workflow seed | Completed; output image generated | 62.63 s |

The second run changed the prompt but retained the workflow's fixed seed of 42. These runs demonstrate repeated successful execution, but they are not independent-seed coverage or a long-duration stress test.

### Runtime dispatch evidence

A ComfyUI DEBUG log was collected during the second successful generation.

During the KSampler progress interval, repeated records included:

- `Backend xpu selected for dequantize_int8_convrot_weight_dtype`
- `Backend xpu selected for rms_rope`

These entries appeared after sampling began and continued during the sampler steps. They establish that Kitchen's registry selected its XPU provider implementations for these operations during the real model run.

Other observations:

- `Backend xpu selected for dequantize_per_tensor_fp8` and `Backend xpu selected for apply_rope_split_half` also appeared in the log. The collected excerpts do not establish their exact model stage, so they are not attributed specifically to KSampler.
- `Backend eager selected for dequantize_nvfp4` appeared repeatedly. Eager is Kitchen's generic PyTorch implementation, not a synonym for CPU. The inspected implementation moves its lookup table to `qx.device` and performs tensor operations on its input device. The log alone does not identify the device of every individual eager operation.
- The workflow completed and ComfyUI reported `Prompt executed in 62.63 seconds`.

### Kitchen-to-OmniXPU source trace

Read-only inspection of the installed provider and OmniXPU package established the following source-level call relationships:

| Kitchen API selected by the registry | Kitchen XPU implementation | OmniXPU API / native binding |
|---|---|---|
| `dequantize_int8_convrot_weight_dtype` | XPU provider wrapper in `backends/xpu/__init__.py` | `int8.dequantize_int8_convrot_weight` → `omni_xpu::int8_ops::dequantize_int8_convrot_weight` |
| `rms_rope` | `backends/xpu/rope.py` | `rotary.rms_kitchen_rope` → `omni_xpu::rotary::rms_kitchen_rope` |
| `apply_rope_split_half` | `backends/xpu/rope.py` | `rotary.apply_kitchen_rope_split_half` → `omni_xpu::rotary::apply_kitchen_rope_split_half` |
| `dequantize_per_tensor_fp8` | `backends/xpu/fp8.py` | `fp8.dequantize_per_tensor` → `omni_xpu::fp8::dequantize_per_tensor` |

The inspected OmniXPU Python wrappers load the compiled `omni_xpu_kernel._C` extension and call its exposed native functions when those functions are available (outside the relevant `torch.compiler.is_compiling()` path). The C++ bindings in `csrc/bindings.cpp` map the Python API names to the corresponding C++ symbols.

The installed source tree also contains matching native implementations:

- `csrc/int8_convrot_dequant_esimd.cpp`: SYCL ESIMD kernel submission for INT8 ConvRoT dequantization; the submitted kernel is named `int8_convrot_dequant_fused`.
- `csrc/kitchen_rms_rope_sycl.cpp`: SYCL kernels for RMS/RoPE paths, using work-groups, local accessors, barriers, and subgroup operations.
- `csrc/kitchen_rope_sycl.cpp`: SYCL RoPE implementations and device-policy-dependent routing.
- `csrc/fp8_dequant_esimd.cpp`: SYCL ESIMD FP8 dequantization kernel; the submitted kernel is named `fp8_dequantize_esimd`.

**Evidence boundary:** the DEBUG log proves Kitchen selected the XPU provider functions during the model run. The Python wrappers, C++ bindings, and native source establish the corresponding native call path and available SYCL/ESIMD implementations. This test did not collect per-kernel GPU profiler traces or native kernel counters, so it does not claim to have independently traced every individual kernel launch in that specific run.

### B570 device policy and performance claims

The runtime reported:

- Physical device ID: `0xe20c`
- Physical SKU: `unknown`
- Kernel profile: `generic-bmg`
- Policy ID: `generic-bmg-v1`
- Support: `experimental-fallback`
- `performance_claim=false`

The inspected RoPE source contains specialized policy branches for other BMG profiles, including B60. Their presence in the source does not establish that the B570 executed those branches.

Therefore, the successful inference validates functional execution on the B570, but **does not establish B570-specific kernel tuning, vendor certification, or a performance guarantee**.

## SD 1.5 inference and OmniXPU LayerNorm dispatch

**Result: PASS for the tested SD 1.5 workflow.**

A separate SD 1.5 text-to-image workflow was run successfully in the same isolated ComfyUI environment. The latest recorded run completed with:

- Sampler steps: 20.
- Latent shape: (1, 4, 64, 64).
- ComfyUI execution time: 17.00 seconds.
- The diffusion model, CLIP text encoder, and VAE were reported loaded on `xpu:0` in the collected log.
- The first sampler-step sigma and denoised latent were also reported on XPU.

This is a successful run of the tested SD 1.5 graph, not broad validation of all SD 1.x checkpoints, extensions, or workflows.

### Runtime evidence for the OmniXPU LayerNorm path

The SD 1.5 DEBUG log contained:

```text
[OmniXPU] norm first use: LayerNorm shape=torch.Size([1, 77, 768])
```

Read-only inspection of the installed `ComfyUI-OmniXPU/adapters/norm.py` established that the LayerNorm first-use message is emitted by the patched LayerNorm fast path. For eligible inputs, that path reshapes the tensor to 2D, calls `_run_layer_norm`, and invokes `_omni_norm.layer_norm`; it does not take the adapter's `torch.nn.functional.layer_norm` fallback branch.

The inspected Python/native source chain is:

1. The OmniXPU LayerNorm adapter obtains the native norm module from the OmniXPU probe and calls `_omni_norm.layer_norm(...)`.
2. `omni_xpu_kernel/norm/__init__.py` routes the ordinary eager path through `_get_native().layer_norm(input.contiguous(), weight, bias, eps)`.
3. `csrc/bindings.cpp` binds Python `norm.layer_norm` to `omni_xpu::norm::layer_norm`.
4. The public C++ function in `csrc/norm.cpp` validates a 2D contiguous input, creates output on the input device, dispatches by hidden size and dtype, and invokes the function returned by `select_ln_kernel`.
5. `select_ln_kernel` directly returns an instantiation of `layer_norm_kernel<IT, GS, BS>`. That kernel uses SYCL `parallel_for`, `SYCL_ESIMD_KERNEL`, ESIMD `simd` operations, block loads/stores, and `utils::submit_kernel`.

For the logged shape `[1, 77, 768]`, the adapter's 2D reshape produces `[77, 768]`. The C++ dispatch therefore takes the `BS=32` branch because hidden size 768 is not divisible by 64 and is below 2048. Here `nb=768/32=24`, so `select_ln_kernel` selects `GS=32`. The selected template is consequently `layer_norm_kernel<IT, 32, 32>`; `IT` depends on the runtime input dtype, which was not separately recorded in this log.

The C++ entry point supports FP32, FP16, and BF16 input types, subject to its shape, contiguity, and parameter checks. The inspected adapter's eligibility checks and the successful native call establish that the tested input entered the OmniXPU LayerNorm path.

**Evidence boundary:** the runtime first-use log establishes that the OmniXPU LayerNorm fast path was reached during this SD 1.5 run. Source inspection traces that path through the Python wrapper, native binding, C++ dispatch, and ESIMD kernel implementation. The log shape `[1, 77, 768]` is consistent with an SD 1.5 CLIP text-encoder LayerNorm input, but the log does not include a call stack or component label, so that exact attribution is not independently proven. No GPU profiler trace or native kernel counter was collected; therefore this is runtime fast-path evidence plus static source-path evidence, not direct profiler observation of the hardware kernel launch.

### Kitchen dispatch distinction

The same DEBUG log contained two Kitchen records selecting the XPU backend for `fp16_linear`. These records were emitted inside the separate `[Kitchen XPU Diagnostic]` custom-node test, which explicitly exercised a small FP16 Linear operation and compared it with a CPU reference. They are **not evidence that the SD 1.5 model itself dispatched its Linear layers through Kitchen**. The SD 1.5 runtime evidence documented in this section concerns the OmniXPU LayerNorm adapter only.

## Warnings and interpretation

- ComfyUI warned that installed Kitchen 0.2.41 is below its recommended 0.2.42. Version 0.2.41 is intentional because the provider manifest is matched to canonical Kitchen 0.2.41. Do not upgrade it independently without a matching provider.
- The existing AIMDO package logged that it could not autodetect an AIMDO implementation and assumed Nvidia. The AIMDO XPU provider was deliberately not installed; AIMDO memory-compiler takeover and DynamicVRAM integration were not tested.
- The optional ComfyUI-OmniXPU patches (including attention, rotary, norm, FP8 model, INT8 FFN, writable-weight, and other model-specific patches) remained disabled. The successful workflow therefore validates the Kitchen XPU route used by this graph, not those optional adapter patches.
- The first Windows BMG build is core-only; CUTE is disabled. CUTE FMHA compilation and routing were not validated.
- GitHub-hosted runners have no Intel Arc GPU. CI build success alone cannot prove B570 runtime behavior.

## Current conclusion

**Validated on the actual Intel Arc B570 in the stated environment:**

- The Windows BMG OmniXPU native wheel imports and previously tested native operators execute.
- Kitchen's XPU provider is available in the isolated ComfyUI process.
- The tested FP16 Linear, INT8 matrix multiplication, and prequantized INT8 Linear paths execute on XPU with the numerical results described above.
- ComfyUI 0.47.0 starts in the isolated environment.
- The Z-Image Turbo INT8 workflow completes end-to-end twice at 1024 × 1024 with 8 sampling steps.
- During the second model run, Kitchen DEBUG logs show XPU provider selection for INT8 ConvRoT weight dequantization and RMS/RoPE.
- Source inspection traces those provider functions through OmniXPU Python APIs and C++ bindings to native SYCL/ESIMD implementation files.

**Practical assessment:** the B570 is now demonstrated to be capable of running ComfyUI and generating an image with this specific Z-Image Turbo INT8 workflow in the pinned test stack. It is reasonable to continue using this isolated setup for this workload. This should not be generalized to all ComfyUI workflows, custom nodes, models, or optional acceleration features.

**Not yet validated:**

- Other model architectures, checkpoint formats, quantization formats, and ComfyUI workflows.
- Broad custom-node coverage, ControlNet, LoRA combinations, video workflows, and other advanced pipelines.
- Optional ComfyUI-OmniXPU patches, CUTE FMHA, AIMDO XPU provider, and DynamicVRAM/memory-compiler takeover.
- Long-duration stability, repeated multi-hour workload behavior, memory-leak behavior, and recovery after out-of-memory conditions.
- Comparative performance, throughput scaling, and B570-specific tuning.
- Per-kernel runtime profiling proving which exact native kernel variant was launched for each individual call.
- The numerical cause of the small CPU/XPU rowwise quantization differences described above.

## Repeat-generation observations and unresolved Z-Image slowdown

Short-batch repeat checks have since been completed in the same isolated environment:

- **SD 1.5:** five consecutive generations completed, each at approximately 2.1 seconds.
- **Z-Image Turbo INT8:** eight consecutive same-prompt generations completed. Sampler time varied substantially between fast and slow runs; the behavior was intermittent rather than consistently reproducible.

Earlier Z-Image observations included KSampler durations ranging from roughly 6–10 seconds to several minutes for the same 1024 × 1024 / 8-step workload. The official template also showed the behavior. Existing comparisons and a short resource snapshot did not establish a cause. See the dedicated performance-instability record in [the adapter audit](COMFYUI-OMNIXPU-ADAPTER-AUDIT.md#3-intermittent-z-image-turbo-performance-instability) for the detailed run observations and evidence limits.

**Status: unresolved follow-up item; investigation deferred, not cancelled.** The earlier rounds of reproduction were inconclusive because the slowdown was difficult to trigger consistently. Priority is currently given to broader model/workflow coverage and the remaining integration work. After those tasks, return to longer-duration observation and targeted diagnosis. Do not claim the issue is fixed or attribute it to the driver, memory pressure, Kitchen, OmniXPU, or a particular kernel without new evidence.

**Still not tested:** multi-hour stress, long-duration memory-leak behavior, and recovery after out-of-memory conditions. The short repeat checks above do not establish those properties.

The next project steps are to broaden workflows/models relevant to intended usage, then return to the Z-Image slowdown for a longer observation window. Performance benchmarking should follow only after functional coverage and stability evidence are broader.
