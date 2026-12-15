# ComfyUI-OmniXPU adapter audit and runtime observations

**Last updated:** 2026-12-15  
**Environment:** isolated Windows ComfyUI 0.47.0 / Intel Arc B570  
**Status:** Kitchen XPU provider integration and selected model paths have runtime evidence. Optional OmniXPU adapters are being reviewed individually; the master switch remains disabled in the current stable baseline. This document records source-review findings separately from runtime validation.

## 1. Scope and safety boundary

All current integration work is performed in the disposable experiment:

- Experiment: C:\ComfyUI-XPU-Compat-Kitchen
- Original installation: C:\ComfyUI — not modified
- Baseline copy: C:\ComfyUI-XPU-Compat — not modified

The current stable configuration uses OMNIXPU_ENABLE=0. This disables the optional ComfyUI-OmniXPU adapters; it does not disable the separately registered Kitchen XPU provider. Kitchen XPU dispatch remains available, with Kitchen's eager backend retained as a fallback.

The matching canonical Kitchen and XPU provider pair is 0.2.41 / 0.2.41. The ComfyUI warning that 0.2.41 is below the upstream recommended 0.2.42 is expected in this environment: the provider manifest is paired with 0.2.41. Do not upgrade either package independently.

No package installation, dependency replacement, source modification, or optional adapter activation is implied by this audit.

## 2. Runtime baseline

| Component | Current tested value |
|---|---|
| GPU | Intel Arc B570, 10 GB |
| Device ID | 0xE20C |
| Python | 3.13.14 x64 |
| PyTorch | 2.14.1+xpu |
| torchvision | 0.29.1+xpu |
| torchaudio | 2.11.0+xpu |
| ComfyUI | 0.47.0, commit 4ff9e8438fef74e5953a852e9ce22b738f0c837a |
| OmniXPU native package | 0.2.0b4+torch214.bmg |
| OmniXPU target | BMG, core-only; CUTE disabled |
| canonical comfy-kitchen | 0.2.41 |
| comfy-kitchen-xpu-runtime | 0.2.41 |
| comfy-aimdo | 0.6.0; no AIMDO XPU provider |
| ComfyUI port | 8189 |

The runtime reports generic-bmg / generic-bmg-v1 with experimental-fallback support and performance_claim=false. This permits the recorded functional observations but does not establish B570-specific tuning or a performance guarantee.

## 3. Intermittent Z-Image Turbo performance instability

### 3.1 Observed behavior

The Z-Image Turbo INT8 workflow used 1024 × 1024 output and 8 KSampler steps. Within the same general experiment, sampler speed varied substantially:

| Run | KSampler observation | Total ComfyUI execution |
|---|---:|---:|
| 1 | 1.32 s/step | 56.58 s |
| 2 | 5.93 s/step | 83.33 s |
| 3 | 22.48 s/step | 207.00 s |
| 4 | 1.18 steps/s | 35.82 s |
| 5 | Manually stopped after 13.92 s; no completed result | Not applicable |
| 6 | 26.46 s/step | 244.22 s |

The official Z-Image Turbo INT8 template also exhibited the fast/slow behavior, so the issue was not isolated to one custom workflow graph.

A further same-process repeat series using the same prompt showed intermittent KSampler durations of approximately 12 seconds versus 114–118 seconds. Six different prompts showed similar variability. In another later series, ten consecutive generations completed normally. The slow behavior is therefore intermittent and was not reliably reproducible on demand.

An older comparison environment (Torch 2.13, ComfyUI 0.34, Kitchen 0.2.31, OmniXPU 0.2.0b2) ran the comparable workload at roughly 40 seconds. Because multiple software components and versions differed, this comparison does not identify the cause.

An eager-only comparison was extremely slow (approximately 56–70 seconds per step during a two-step attempt) and was stopped. The captured evidence did not prove the exact per-operation dispatch route for that run; it is not a valid basis for attributing the original slowdown to a specific backend.

### 3.2 Resource snapshot and interpretation

One snapshot during a slow period showed approximately:

- Available system RAM: 2.28 GiB
- System commit: 33.44 / 40.03 GB
- ComfyUI private memory: 18.39 GiB
- Compressed working set: 8.54 GiB

However, the short sampled interval showed Pages Input/sec near zero and Pages Output/sec / Page Writes/sec at zero. These observations do not establish active paging as the cause. They also do not prove that memory pressure is irrelevant.

No reliable evidence currently attributes the intermittent slowdown to the driver, Kitchen, OmniXPU, memory pressure, paging, or a particular GPU kernel.

### 3.3 Current disposition

**Known intermittent performance issue; root cause unknown; not resolved.**

The user chose to stop dedicated reproduction and profiling because the slowdown is unstable and cannot be consistently reproduced. Do not continue requesting targeted slow-run reproduction or additional memory/GPU sampling unless a new, reliably reproducible failure appears during normal use.

The practical plan is to retain representative logs and ordinary-use observations while completing the broader functional integration work. Do not describe the issue as fixed or assign an unproven root cause.

## 4. OmniXPU master switch and patch lifecycle

### 4.1 Important configuration behavior

The plugin configuration defines a master flag from OMNIXPU_ENABLE, defaulting to enabled when the variable is absent. Most adapter flags also default to enabled when the master flag is enabled. Therefore, setting OMNIXPU_ENABLE=1 without explicitly disabling unrelated adapters can activate many patches at once.

OMNIXPU_ENABLE=0 makes the component flags false. The patch manager records each component as skipped and does not load or call its apply() function. This is a useful clean baseline for testing Kitchen independently of optional OmniXPU patches.

Examples of adapter flags that default on under the master switch include attention, sparse attention, rotary, norm, H3 RMS modulation, FP8 GEMM, quantized matmul, INT8 FFN, LoRA memory, writable weights, Qwen Image 2.1 cache, SeedVR reshape/capacity, large-video preprocessing, DynamicVRAM boundary trimming, XPU RAM staging, and Qwen 3.5 GDN precision. Some specialized patches are opt-in or default off, including H3 TE INT8 ConvRoT, Qwen Image 2.1 QKV, and legacy interpolate/median fixes.

For any future single-adapter test, the master switch must be enabled while every unrelated adapter is explicitly disabled. Do not use OMNIXPU_ENABLE=1 alone as a single-adapter test configuration.

### 4.2 Initialization lifecycle

The plugin's top-level initialization sequence is:

1. Check torch.xpu.is_available().
2. Load and run probe.probe().
3. Load config.
4. Load the patch manager.
5. Call apply_all_patches(config) once from the plugin initializer.
6. Load diagnostic nodes.

A repository-wide search found one call site for apply_all_patches() plus the function definition. Normal plugin initialization therefore calls the patch manager once. This is not an absolute hot-reload guarantee: the plugin loader creates and executes modules again, and individual adapters do not all have their own idempotence markers. The FP8 adapter in particular has no explicit repeat-patch marker. No duplicate patching was observed in the normal startup flow.

## 5. Adapter audit summary

The findings below distinguish runtime observations from static source review. Unless explicitly stated as runtime-tested, an adapter should be treated as not validated in a real ComfyUI model workflow.

| Adapter / area | Current assessment | Evidence status |
|---|---|---|
| Norm | One LayerNorm route was observed in an SD 1.5 run; other norm branches remain unverified | Runtime first-use log plus source trace |
| Rotary | Current adapter targets LTX split-half rotary boundary, not Z-Image's RoPE path | Static source review |
| Attention | Windows default is PyTorch SDPA; keep Omni attention adapter disabled | Static source review and build inventory |
| Quantized matmul | Narrow eligibility wrapper; promising single-adapter candidate | Static review and independent Kitchen capability probe |
| H3 TE INT8 ConvRoT | MiniMax H3-specific path; not a general INT8 switch | Static source review; no H3 model run |
| FP8 GEMM | oneDNN W8A16 kernel independently tested, but ComfyUI adapter has unresolved fallback/compatibility risks | Independent native tests plus static adapter review |

### 5.1 Norm adapter

The adapter describes eligible LayerNorm/RMSNorm operations and selected GroupNorm shapes. It routes eligible LayerNorm calls to the native OmniXPU norm API while retaining Torch fallback behavior for ineligible inputs.

A runtime log during an SD 1.5 workflow contained:

~~~
[OmniXPU] norm first use: LayerNorm shape=torch.Size([1, 77, 768])
~~~

This establishes that the adapter's LayerNorm first-use path was reached at least once. The shape is consistent with a common SD 1.5 text-encoder LayerNorm shape, but the log contains no component label or call stack; the exact module attribution is not proven.

The first recorded run completed in 15.50 seconds including model loading. Subsequent cached runs completed in 1.87 and 1.85 seconds. These timings are not a controlled kernel benchmark.

Only this LayerNorm route is confirmed. RMSNorm and GroupNorm adapter branches have not been established as exercised by a model workflow.

### 5.2 Rotary adapter

The adapter docstring and implementation target the LTX split-half cos/sin rotary operation by patching apply_split_rotary_emb in comfy.ldm.lightricks.model. This is not the same call site as the Z-Image Turbo RoPE operations selected by Kitchen.

It should not be enabled as a Z-Image acceleration switch. Its intended model-specific route requires separate LTX validation.

### 5.3 Attention adapter

On Windows, the default OMNI_ATTN_BACKEND is torch. In that mode the adapter returns without patching ComfyUI attention functions, preserving PyTorch SDPA.

The CUTE route requires a compiled CUTE FMHA extension. The current core-only package does not include the expected extension binary. The ESIMD route uses a different implementation and has a documented FP16-accumulator overflow concern in the reviewed source. The adapter also patches broad ComfyUI attention entry points when enabled.

**Disposition:** keep the attention adapter disabled; retain PyTorch SDPA. CUTE and ESIMD routes are not validated in this environment.

### 5.4 Quantized matmul adapter

This adapter does not implement a matrix multiplication kernel. It wraps comfy.ops.get_disabled_quant_formats() and conditionally removes selected formats from ComfyUI's disabled-format list when Kitchen reports the required XPU implementations.

An independent probe in the experiment environment found the Kitchen XPU backend available and returned XPU as the capable backend for all six required INT8 operations:

- int8_linear
- quantize_int8_rowwise
- quantize_int8_tensorwise
- dequantize_int8_simple_dtype
- quantize_int8_convrot_weight
- dequantize_int8_convrot_weight_dtype

This establishes that the adapter's main INT8 tensorwise eligibility condition is satisfied in the standalone capability probe. It does not establish that a ComfyUI model selected that format or executed the resulting path.

The adapter also contains separate W4A8 and ConvRoT W4A4 eligibility checks. Static review of the helper functions established:

- `_packed_w4_available()` imports `omni_xpu_kernel.int8`, obtains `supports_w4a8_linear_prequantized`, and returns true only when that attribute is callable and the predicate returns true.
- `_cr_w4a4_available(device)` imports Kitchen's `supports_convrot_w4a4_dpas`; an `ImportError` makes the helper return false. Otherwise it returns true only when the predicate is callable and returns true for the supplied device.
- These helpers are preliminary capability predicates, not kernel dispatch or execution evidence. The wrapper additionally requires Kitchen Registry to report `xpu` for `w4a8_int8_linear` before removing `asym_w4a8_int8`, and for `convrot_w4a4_linear` before removing `convrot_w4a4`.
- No result from invoking these two W4 predicates on the B570 has been collected yet. Therefore neither W4 format is currently claimed as eligible or runtime-tested.

The main INT8 capability probe described above is separate from these W4 checks.

The wrapper affects ComfyUI's quantized-format eligibility and can influence model operation selection. It is not a generic performance toggle and does not itself quantize weights or create native kernels.

**Disposition:** retain as a candidate for a carefully isolated single-adapter test after the remaining source review. Do not enable it together with H3-specific patches.

### 5.5 H3 TE INT8 ConvRoT adapter

This is a separate MiniMax H3 text-encoder integration. The reviewed code modifies MiniMaxH3ClipModel initialization and supplies a custom Linear implementation for a narrow TensorWiseINT8Layout / ConvRoT case under specific inference, device, dtype, LoRA, bias-function, and training-state constraints.

It depends on the quantized-format eligibility behavior but is not a general INT8 adapter. No MiniMax H3 model workflow has been tested.

**Disposition:** keep disabled until a MiniMax H3 workflow is available for targeted validation.

### 5.6 FP8 GEMM adapter

The native interface is omni_xpu_kernel.linear.onednn_w8a16_fp8, which calls the compiled native linear extension for Intel oneDNN W8A16 FP8 GEMM. The try_ wrapper returns None for explicitly marked unsupported primitive descriptors; other validation/runtime failures propagate to the caller.

The standalone native FP8 GEMM tests are documented in the B570 hardware validation record. They include E4M3FN and E5M2 weights, FP16/BF16 activations, bias and non-unit per-channel scales, and a contiguous 2D M sweep. Therefore, E5M2 has independent native-kernel test evidence; it is not correct to describe the native E5M2 kernel as wholly untested.

The ComfyUI adapter itself has not been exercised in a real model workflow. Static review identified the following issues and boundaries:

1. The legacy fp8_linear interception flattens a 3D activation before trying oneDNN. If the fast path returns None or raises a non-fatal exception, it calls the original fp8_linear with the already-flattened 2D tensor. The original ComfyUI 0.47.0 implementation restores a 3D output only when its own input was 3D. Therefore, the adapter fallback can return a 2D output for a 3D caller. This is a source-level fallback-shape defect conditional on a 3D input taking the fallback route.
2. The original ComfyUI legacy fp8_linear accepts E4M3FN only. The OmniXPU adapter recognizes E4M3FN and E5M2. Native E5M2 execution has standalone evidence, but E5M2 fallback compatibility with the original legacy implementation is not established.
3. The legacy fp8_linear path calls cast_bias_weight with bias_dtype=input_dtype, which aligns the bias with the activation dtype. The mixed-precision _forward interception passes the incoming bias directly and relies on upstream dtype preparation. The mixed-precision forward interception explicitly casts bias to input dtype.
4. The mixed-precision forward route reads QuantizedTensor storage and scale directly and moves them to the input device. The exact compatibility of all weight lifecycle/layout cases has not been established. Dynamic weight lifecycle and non-empty LoRA weight/bias functions are excluded from this direct fast path.
5. Non-fatal exceptions are logged and fall back to the original implementation; fatal accelerator errors are re-raised. This does not make every fallback semantically equivalent, as the 3D shape issue illustrates.
6. The adapter does not contain an explicit idempotence marker. Normal startup has one centralized apply_all_patches() call, but hot reload/re-import behavior is not guarded at this adapter boundary.

**Disposition:** do not enable FP8 GEMM adapter in the current baseline. Preserve the native standalone FP8 test results, but defer ComfyUI adapter activation until fallback shape and format handling are addressed and the mixed-precision path is reviewed/tested.

## 6. Current working decisions

- Keep OMNIXPU_ENABLE=0 as the stable baseline while continuing to use the Kitchen XPU provider.
- Do not enable all OmniXPU adapters together.
- Do not enable the Attention adapter; use PyTorch SDPA on Windows.
- Do not enable the LTX rotary adapter as a Z-Image optimization.
- Keep H3-specific INT8 and FP8 GEMM adapters disabled pending model-specific validation and review.
- Continue reviewing quantized_matmul as a possible first isolated adapter candidate.
- Treat intermittent Z-Image slowdowns as a known issue with unknown cause; do not claim resolution or attribution.
- Keep the original ComfyUI and baseline copy untouched.

## 7. Next work

1. Finish the source-level review of quantized_matmul and its interaction with ComfyUI's quantized-format selection.
2. Select one narrowly scoped adapter and prepare an explicit environment configuration that enables only that adapter.
3. Before any activation, document the exact environment changes, backup, and rollback procedure and obtain explicit approval.
4. Validate the selected adapter with a relevant real ComfyUI workflow and logs; distinguish capability checks, dispatch selection, and actual model execution.
5. Continue broader model/workflow coverage without reopening the unstable slow-run reproduction effort unless a new reproducible failure appears.

