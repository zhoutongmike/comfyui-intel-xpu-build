# ComfyUI-OmniXPU adapter audit and runtime observations

**Last updated:** 2026-12-21  
**Environment:** isolated Windows ComfyUI 0.47.0 / Intel Arc B570  
**Status:** Static source review of all 22 registered OmniXPU components is complete. Selected Kitchen XPU and model paths have runtime evidence; most optional adapters remain untested in real model workflows and disabled in the stable baseline. This document keeps static findings separate from runtime validation.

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

Dedicated reproduction and profiling did not identify a cause because the slowdown is unstable and cannot be consistently reproduced. The investigation is deferred while higher-priority model/workflow coverage and integration work are completed; it is not cancelled or permanently paused. After those tasks, return to longer-duration observation and targeted diagnosis. In the meantime, retain representative logs and ordinary-use observations. Do not describe the issue as fixed or assign an unproven root cause.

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

## 5. Adapter audit summary (historical snapshot)

This section and its earlier per-adapter subsections are retained as the chronological audit record. Their interim status and next-work wording are superseded by the completed 22-component disposition in Section 10. The findings below distinguish runtime observations from static source review. Unless explicitly stated as runtime-tested, an adapter should be treated as not validated in a real ComfyUI model workflow.

| Adapter / area | Current assessment | Evidence status |
|---|---|---|
| Norm | One LayerNorm route was observed in an SD 1.5 run; other norm branches remain unverified | Runtime first-use log plus source trace |
| Rotary | Current adapter targets LTX split-half rotary boundary, not Z-Image's RoPE path | Static source review |
| Attention | Windows default is PyTorch SDPA; keep Omni attention adapter disabled | Static source review and build inventory |
| Quantized matmul | Narrow eligibility wrapper; promising single-adapter candidate | Static review; INT8 x6 plus W4A8/W4A4 independent Kitchen capability/backend probes |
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

This adapter does not implement a matrix multiplication kernel. It wraps `comfy.ops.get_disabled_quant_formats()` and conditionally removes selected formats from ComfyUI's disabled-format list when Kitchen reports the required XPU implementations.

An independent probe in the experiment environment found the Kitchen XPU backend available and returned XPU as the capable backend for all six required INT8 operations:

- `int8_linear`
- `quantize_int8_rowwise`
- `quantize_int8_tensorwise`
- `dequantize_int8_simple_dtype`
- `quantize_int8_convrot_weight`
- `dequantize_int8_convrot_weight_dtype`

This establishes that the adapter's main INT8 tensorwise eligibility condition is satisfied in the standalone capability probe. It does not establish that a ComfyUI model selected that format or executed the resulting path.

The original ComfyUI implementation defines `_INT8_COMPUTE_FORMATS` as `("int8_tensorwise", "convrot_w4a4", *_GROUPED_INT8_FORMATS)`. When `supports_int8_compute(device)` is false, all formats in that tuple are disabled. The OmniXPU wrapper's main INT8 condition removes only `int8_tensorwise`, and only after all six Kitchen operations above report XPU capability. It does not indiscriminately enable every INT8 format.

The two W4 eligibility paths are separate:

- `_packed_w4_available()` checks whether `omni_xpu_kernel.int8.supports_w4a8_linear_prequantized` exists, is callable, and returns true. The wrapper additionally requires Kitchen Registry to report XPU for `w4a8_int8_linear` before removing `asym_w4a8_int8`.
- `_cr_w4a4_available(device)` checks Kitchen's `supports_convrot_w4a4_dpas(device)` predicate; an import failure or a false/non-callable predicate keeps the format unavailable. The wrapper additionally requires Registry XPU capability for `convrot_w4a4_linear` before removing `convrot_w4a4`.

A standalone probe using the experiment's embedded Python on 2026-12-16 returned `supports_w4a8_linear_prequantized() == True` and `supports_convrot_w4a4_dpas(xpu:0) == True`. Kitchen Registry independently returned `xpu` for both `w4a8_int8_linear` and `convrot_w4a4_linear`. This confirms that both W4 eligibility predicates and their matching Registry capability checks pass in the current B570 environment. It does not prove that a ComfyUI model contains either format, that the adapter actually removes either format from the disabled list during model construction, or that either W4 kernel executes correctly in a real workflow. No W4 numerical or performance validation has been performed.

#### ComfyUI integration and effect

Static inspection of ComfyUI 0.47.0 established these parts of the path:

1. `pick_operations()` calls `get_disabled_quant_formats(load_device)` when a model has a quantization config, then passes the resulting list to `mixed_precision_ops()`. The adapter can therefore affect operation eligibility during quantized model operation construction.
2. During quantized weight loading, `_load_quantized_module()` reads the per-layer `comfy_quant` metadata. It records `full_precision_matrix_mult` in `_full_precision_mm_config`; if the quant format is disabled, it forces `_full_precision_mm=True`. Removing `int8_tensorwise` from the disabled list can prevent that particular automatic full-precision fallback for layers using the format. An explicit per-layer `full_precision_matrix_mult: true` remains a separate constraint.
3. `MixedPrecisionOp.can_use_quantized_matmul()` also checks that the format is in `QUANT_ALGOS`, the layer is not explicitly configured for full-precision matrix multiplication, and the format is absent from both the module-level and call-level disabled lists.
4. `Linear.forward()` only takes the quantized input path when a layout exists, the input is not already a `QuantizedTensor`, full-precision mode is off, forced weight casting is off, and there are no weight or bias functions (including relevant LoRA hooks). For inference it quantizes the input when the format's `quantize_input` setting requires it, then invokes the weight-cast/Linear path. This describes ComfyUI's source-level route, not proof that a specific B570 model reached a native XPU GEMM.
5. `use_quantized_matmul(model, device)` temporarily sets eligible modules' `_full_precision_mm` to false and restores their prior values in a `finally` block. Repository-wide search found three ComfyUI call sites outside the definition: `comfy/sd.py` text-model generation, `comfy/text_encoders/ace15.py` ACE-Step text generation, and `comfy_extras/nodes_wevisone.py` WeVisOne mask decoding. No call site was found in the ordinary KSampler path. This does not negate the separate effect on `pick_operations()` and quantized weight loading. A subsequent repository-wide search also matched `ComfyUI-OmniXPU/adapters/h3_text_encoder.py` because that file calls the similarly named method `can_use_quantized_matmul(disabled_formats)`; this is not an additional `use_quantized_matmul()` context-manager call site. The three context-manager call sites remain the only non-definition calls found.

#### Other quantized consumers: MoEExperts and Embedding

The same ComfyUI source section contains two additional consumers that need to be distinguished:

- `MoEExperts` inherits `MixedPrecisionOp`, carries the per-format disabled list, and has an expert-linear path that can use a quantized fast matmul when `_full_precision_mm` is false, the selected layout reports `supports_fast_matmul()`, and the expert input is 2D. It quantizes the input when the format's `quantize_input` policy requires it, then calls `torch.nn.functional.linear` with the quantized tensors. This is a potential affected path, subject to its format/layout/runtime capabilities; no MoE model workflow has been validated.
- `MixedPrecisionOps.Embedding` uses a separate `_load_from_state_dict` implementation. It directly recognizes FP8 and `int8_tensorwise` metadata and constructs the corresponding `QuantizedTensor`; its INT8 lookup path dequantizes selected rows through the layout. In the inspected code it does not consult `get_disabled_quant_formats()` or `can_use_quantized_matmul()`. Thus the quantized-matmul adapter's eligibility wrapper is not the mechanism that enables this Embedding path, and INT8 Embedding support must not be attributed to this adapter.

This narrows the earlier scope statement: the adapter's disabled-format gating applies to eligible `MixedPrecisionOp` quantized matrix-multiplication modules (including Linear and potentially MoEExperts), not to the separate Embedding row-lookup/dequantization implementation.

#### Loader-level confirmation of the disabled-format gate

A further source inspection of `_load_quantized_module()` in `comfy/ops.py` confirms that the per-module `_disabled_formats` set is read directly during quantized weight loading. After parsing each layer's `comfy_quant` metadata, the loader sets `module._full_precision_mm_config` from `full_precision_matrix_mult`; if that per-layer flag is absent/false, the module retains the operation class's configured full-precision state. It then forces `module._full_precision_mm = True` whenever `module.quant_format` is present in `disabled_formats`.

Consequently, when `pick_operations()` constructs the mixed-precision operation class using the adapter-wrapped `get_disabled_quant_formats(load_device)`, removing `int8_tensorwise` from that set prevents this loader-level forced full-precision fallback for matching layers, provided no other full-precision policy requires it. The audited Z-Image checkpoint has no per-layer `full_precision_matrix_mult: true` flags in its 202 INT8 ConvRot metadata records.

This closes the static source chain from adapter capability checks -> ComfyUI disabled-format calculation -> mixed-precision operation construction -> per-layer quantized weight loading -> full-precision fallback decision. It remains conditional on the actual Z-Image load path using this quantized operation class and on downstream runtime dispatch; it is not evidence that all 202 layers were loaded as eligible Linear modules or that a native XPU INT8 GEMM was observed during sampling.


The adapter therefore changes quantized-format eligibility and may alter whether eligible pre-quantized layers use their quantized matrix-multiplication path. It does not quantize ordinary weights, manufacture an INT8 layout, or implement the kernel.

#### Existing Z-Image Turbo INT8 ConvRot checkpoint metadata

A read-only Safetensors inspection of the existing experiment model at `C:\\ComfyUI\\ComfyUI\\models\\diffusion_models\\z_image_turbo_int8_convrot.safetensors` found:

- 202 `comfy_quant` metadata entries.
- All 202 entries use `format: int8_tensorwise`.
- All 202 entries have `convrot: true` and `convrot_groupsize: 256`.
- All 202 entries have a matching `weight` tensor; no metadata entry was missing its weight.
- None of the 202 entries sets `full_precision_matrix_mult: true`.
- Representative weight shapes include [3840, 3840], [11520, 3840], [10240, 3840], [3840, 10240], and [15360, 256].

This makes the existing Z-Image Turbo INT8 ConvRot checkpoint a structurally relevant candidate for a targeted test of the `int8_tensorwise` eligibility wrapper: its metadata has the exact format targeted by the wrapper and does not request full-precision matrix multiplication per layer. This is still checkpoint-metadata evidence only. It does not establish that every entry maps to an eligible `MixedPrecisionOp.Linear`, that the model loader chooses the expected operations, or that a native XPU INT8 Linear kernel is reached during generation. The checkpoint is being read from the original model directory; no model file was modified.

#### ComfyUI's native INT8 eligibility policy on Intel XPU

Inspection of the experiment checkout's `comfy/model_management.py` at `supports_int8_compute()` (ComfyUI 0.47.0) confirms an explicit Intel XPU exclusion:

```python
if is_intel_xpu():
    return False
```

The same function returns false for CPU and MPS under its respective conditions. In `comfy/ops.py`, `get_disabled_quant_formats(device)` adds `_INT8_COMPUTE_FORMATS` when `supports_int8_compute(device)` is false. That tuple contains `int8_tensorwise`, `convrot_w4a4`, and the grouped INT8 formats. Thus, for the current Intel Arc B570 XPU, the upstream ComfyUI policy disables these formats regardless of the Kitchen backend capability.

The previously inspected OmniXPU `quantized_matmul` wrapper checks that Kitchen's XPU backend is available and that all six INT8 operations report XPU capability before removing `int8_tensorwise` from the disabled-format set. In the current environment, all six capability checks returned `xpu`. This is the exact policy gap the adapter is designed to bridge for tensorwise INT8. It does not by itself prove a model layer takes the native path at runtime.



#### Relationship to H3 TE INT8 ConvRoT

The separate H3 text-encoder adapter subclasses/patches the Linear behavior and consults `ops.get_disabled_quant_formats(input.device)` in its specialized forward path. Its load hook permits the non-full-precision route only for `int8_tensorwise` weights that are `QuantizedTensor` instances with ConvRoT metadata; other formats are forced back to full precision. Its specialized fast-path also requires TensorWiseINT8Layout, ConvRoT, non-transposed weights, XPU input, supported activation dtype, inference/no-grad state, no forced weight cast, and no weight/bias functions. FP32 activations are converted to BF16 for `ck.int8_linear`; FP16/BF16 activations are passed through the parent path.

This is a model-specific consumer of the eligibility wrapper, not evidence that the generic adapter is itself an H3 implementation. The H3 flag is separately default-off in the reviewed configuration; it must remain disabled during any generic `quantized_matmul`-only test.

#### Current evidence and disposition

- **Capability evidence:** all six required INT8 Kitchen operations report XPU in the independent probe. A separate B570 probe also passed both W4 capability predicates and reported XPU Registry capability for `w4a8_int8_linear` and `convrot_w4a4_linear`.
- **Source evidence:** ComfyUI model-operation selection, per-layer full-precision fallback, quantized Linear conditions, three runtime context call sites, and H3's dependent specialized path have been inspected.
- **Missing evidence:** no ComfyUI model workflow has yet shown that this adapter changes an eligible layer from full-precision to INT8 execution or that such a layer reaches a native XPU INT8 Linear kernel. The current Z-Image logs proving Kitchen INT8 ConvRoT dequantization and RoPE dispatch are not, by themselves, evidence of this adapter's Linear/GEMM route. The W4 capability predicates and Registry checks now pass in a standalone B570 probe, but actual W4 format selection, kernel execution, numerical correctness, and performance remain untested.
- **Scope caution:** the wrapper is broader than one runtime context because it participates in quantized operation selection/loading, but the explicit runtime context-manager call sites are text generation and mask decoding rather than ordinary KSampler execution.

**Disposition:** retain as a promising but not yet runtime-validated single-adapter candidate. Do not treat it as a general Z-Image acceleration switch. Before enabling it, identify a model/workflow that contains eligible `int8_tensorwise` ComfyUI Linear layers and can provide a meaningful before/after dispatch check. Keep the H3 adapter and all unrelated OmniXPU adapters disabled during a generic test.
#### TensorWise INT8 Linear: Kitchen-to-OmniXPU source path

A focused read-only review of the installed canonical Kitchen XPU provider at `python_embeded/Lib/site-packages/comfy_kitchen/backends/xpu/__init__.py` closes most of the static call path for TensorWise INT8 Linear.

**Provider initialization and native API contract**

The provider imports the Python interface with `from omni_xpu_kernel import int8 as _int8`, then loads the native extension and obtains its separate native INT8 module using `_native_int8 = getattr(_extension, "int8", None)`. These are distinct layers: Kitchen's regular Python wrapper calls `_int8.int8_linear(...)`; the native module is separately inspected for required API availability and is also used by specialized prequantized/residual paths.

The provider's `_REQUIRED_NATIVE_INT8_OPS` set contains six required native functions:

- `dequantize_int8_simple`
- `dequantize_int8_simple_dtype`
- `int8_linear`
- `mm_int8`
- `quantize_int8_rowwise`
- `quantize_int8_tensorwise`

The provider sets `_INT8_AVAILABLE=True` only when every required function is callable on the native INT8 module. A missing function records `_INT8_ERROR` instead.

**Capability construction and registration**

The `_build_constraints()` capability table defines `int8_linear` for the XPU device. Its reviewed parameter constraints include FP16/BF16 activation, a two-dimensional INT8 weight, FP32 weight scale, supported floating-point bias/output dtypes, ConvRot boolean and group-size arguments, and optional input-activation parameters.

The function then explicitly clears the capability table when `_INT8_AVAILABLE` is false. When INT8 is available, the ordinary INT8 capabilities remain in the table; optional modulated and W4A8 capabilities have additional native-function requirements. Finally, `_register()` registers the XPU provider module together with the resulting capability table, provided the overall provider is available and the table is non-empty.

An independent capability query in the experiment environment previously returned `xpu` for `int8_linear` and the six required INT8 operations. This is evidence that the current provider's Registry advertises the XPU implementation; it is not proof that a particular model invocation selected or executed it.

**ComfyUI layout handler and Kitchen dispatch**

The reviewed canonical Kitchen `comfy_kitchen/tensor/int8.py` defines `TensorWiseINT8Layout`. Its registered handler for `torch.ops.aten.linear.default` checks that the weight is a matching `QuantizedTensor` layout and is not transposed. For the eligible route, it extracts quantized weight data and scale, then calls `torch.ops.comfy_kitchen.int8_linear(...)`. Ineligible layouts/conditions can take a dequantize-plus-`F.linear` fallback instead.

The Kitchen XPU provider defines the `int8_linear` wrapper. In the ordinary non-compiled path, it calls the Python OmniXPU entry point `_int8.int8_linear(...)`, passing the activation, quantized weight, scale, output dtype, ConvRot settings, and optional activation/residual arguments. Under compilation, the provider's custom-op wrapper also routes to `_int8.int8_linear(...)`. Specialized prequantized/residual paths may instead call native prequantized APIs.

This establishes the reviewed static route:

`ComfyUI MixedPrecisionOp / TensorWiseINT8Layout` → `aten.linear` layout handler → `torch.ops.comfy_kitchen.int8_linear` → Kitchen XPU `int8_linear()` → OmniXPU Python `_int8.int8_linear()` → native extension.

**Relevance to the Z-Image Turbo checkpoint**

The read-only checkpoint metadata inspection recorded above found 202 `int8_tensorwise` ConvRot layers, all with matching weight tensors and no per-layer `full_precision_matrix_mult: true` flag. The current standalone Kitchen capability probe reports XPU for `int8_linear`, and the provider's reviewed constraints include the relevant FP16/BF16 activation and 2D INT8 weight contract.

These facts make the checkpoint structurally relevant to this route. They do not prove that all 202 metadata entries become eligible `MixedPrecisionOp.Linear` instances, that every layer satisfies the runtime constraints, or that the model's KSampler forward actually invokes the Kitchen INT8 Linear handler.

**Evidence boundary**

- **Confirmed by source review:** separation of Python and native INT8 interfaces; six-function native API gate; capability clearing when INT8 is unavailable; XPU `int8_linear` constraints; TensorWiseINT8 `aten.linear` handler; Kitchen wrapper's call to OmniXPU Python INT8 API.
- **Confirmed by independent capability probe:** current Kitchen Registry reports `xpu` for `int8_linear` and the required INT8 operations.
- **Not confirmed:** a runtime trace showing a Z-Image sampling Linear invocation entering `torch.ops.comfy_kitchen.int8_linear` or the native INT8 kernel. Existing logs showing INT8 ConvRot dequantization and RoPE dispatch do not establish INT8 Linear/GEMM execution.

**Disposition:** the static call chain and provider capability conditions are now sufficiently documented. Keep the quantized-matmul adapter classified as a promising but not yet model-runtime-validated candidate. Do not claim that Z-Image sampling has been proven to execute the native INT8 Linear kernel.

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

## 6. Current working decisions (updated after audit closure)

- Keep OMNIXPU_ENABLE=0 as the stable baseline while continuing to use the Kitchen XPU provider.
- Do not enable all OmniXPU adapters together.
- Do not enable the Attention adapter; use PyTorch SDPA on Windows.
- Do not enable the LTX rotary adapter as a Z-Image optimization.
- Keep H3-specific INT8 and FP8 GEMM adapters disabled pending model-specific validation and review.
- The source-level audit of all 22 registered components is now complete; see Section 10 for the final disposition. Any runtime adapter test remains a separate, opt-in task.
- Treat intermittent Z-Image slowdowns as an unresolved follow-up item with unknown cause. Defer its longer observation/diagnosis until broader model/workflow coverage is complete; do not claim resolution or attribution.
- Keep the original ComfyUI and baseline copy untouched.

## 7. Remaining work and priority

1. Broaden model/workflow coverage using the model assets already available. Record the exact workflow, output correctness, and runtime dispatch evidence; do not download large model families solely to test every model-specific adapter.
2. If an adapter is relevant to an available model, consider a narrowly scoped runtime test. Explicitly disable unrelated components, document the environment change plus backup/rollback plan, and obtain approval before activation.
3. After broader functional coverage is complete, return to the intermittent Z-Image Turbo sampler slowdown for longer-duration observation and targeted diagnosis. This remains an unresolved follow-up item, not a cancelled investigation. Earlier tests were inconclusive because the behavior was intermittent and difficult to reproduce.
4. Long-duration stress, multi-hour memory-leak behavior, and OOM recovery remain unvalidated.

Keep the original ComfyUI and baseline copy untouched.

## 8. Additional adapter source reviews (2026-12-21)

The following entries record further read-only source audits in the isolated experiment checkout. They are static findings, not model-workflow validation. No adapter was enabled as part of these reviews.

### 8.1 INT8 FFN adapter

The adapter targets three narrow model families/implementations: Lumina FeedForward, OmniGen2 LuminaFeedForward, and an opt-in Krea2 SwiGLU route. The Lumina/OmniGen2 route requires three eligible TensorWiseINT8Layout weights (w1/w3/w2 or linear_1/linear_3/linear_2), no bias or weight/bias functions, XPU FP16/BF16 inference input, compatible dimensions, and consistent ConvRot metadata. It then uses shared-input INT8 Linear calls, fused SwiGLU, and prequantized down-projection; unsupported cases fall back to the original forward and record a reason.

The Krea2 path is separate and has strict BMG, shape, dtype, contiguity, and no-grad guards. Its fused operation replaces the exact SwiGLU activation/multiply stage only when those guards pass.

The native API symbols, Python wrappers, C++ bindings, and ESIMD fused rowwise quantization implementation were inspected. The fused quantize path recomputes the rounded SwiGLU value for scale and quantization passes to avoid materializing a full floating-point intermediate. The native fused operation's FP16 handling clamps/normalizes exceptional values in a manner intended to match Lumina's FP16 clamp behavior. This is source-level evidence; no model runtime route or numerical comparison was performed.

The current model inventory has no Lumina, OmniGen2, or Krea2 weights. **Disposition:** retain as a model-specific candidate, but keep disabled and do not test without a matching model.

### 8.2 DynamicVRAM boundary adapter

This Windows-only adapter wraps `comfy.model_management.load_models_gpu`. Its trim pass is gated on the requested model patchers all reporting `is_dynamic()`; it walks currently loaded models and calls `partially_unload` to address a calculated memory shortfall. It may also scope AIMDO's inference-memory budget around the original loader.

The inspected ComfyUI `ModelPatcher.is_dynamic()` returns false; `ModelPatcherDynamic` returns true. The visible standard construction site found in the checkout is `writable_model()`; no ordinary SD 1.5 or Z-Image loading path was found constructing a dynamic patcher. This does not exclude indirect use by custom nodes.

The dynamic patcher's `partially_unload()` uses AIMDO ModelVBAR and may restore loaded backups. The current installation has no AIMDO XPU provider, and the XPU behavior of this VBAR path has not been established. **Disposition:** keep disabled. No applicable dynamic model workflow or verified AIMDO XPU backend is currently available.

### 8.3 XPU RAM staging adapter

The adapter attempts to expose ComfyUI's pinned-host-memory staging path to discrete Intel XPU. It sets a Windows pinned-memory budget derived from 40% of host RAM (about 6.4 GiB on the current 16 GiB system); this is a budget, not proof of immediate physical allocation.

The adapter substitutes a compatibility object whose `cudaHostRegister` and `cudaHostUnregister` methods return success for ComfyUI's registration calls. The reviewed ComfyUI pinning path then records pinned-memory accounting. However, AIMDO's HostBuffer implementation has separate native registration/read/write APIs, and its stream parameters are documented as CUDA streams. AIMDO's vendor detection recognizes CUDA/ROCm but not Torch +XPU, and its implementation map has no XPU backend.

Consequently, the adapter's compatibility shim at the ComfyUI pinning layer does not establish that AIMDO's native HostBuffer operations or stream handling are XPU-compatible. The current 16 GiB host-RAM capacity is also a practical constraint. **Disposition:** keep disabled; do not infer full XPU staging support from the successful Python-level shim alone.

### 8.4 LoRA memory accounting adapter

The adapter caches aligned byte-size estimates for tensors held in model patch entries, deduplicates tensors by identity, and adds the resulting budget to both `memory_required` and `minimum_memory_required` passed to `load_models_gpu`. It wraps LoRA loading to record newly introduced patch tensors and wraps model loading to add the cached estimate and optionally capture XPU memory snapshots.

Static inspection of ComfyUI's loader confirms these arguments affect memory-release targets and the calculation of low-VRAM model memory. Therefore, the adapter can cause earlier model unloading or reduce the amount of model weight retained in VRAM. Its estimate represents patch tensor payload/staging accounting; it is not a direct measurement of actual XPU residency, AIMDO HostBuffer allocation, or peak temporary memory.

The current model inventory does not include a usable LoRA test asset. **Disposition:** keep disabled and retain as a candidate for a future real-LoRA workflow; no reason to download a LoRA solely for this audit.

### 8.5 Writable Weight adapter

The adapter patches ComfyUI's tensor file-slice read/write functions and `WritableWeight.writeback`, translating stream access to an XPU SYCL queue pointer. The inspected ComfyUI functions pass stream values into AIMDO native HostBuffer file read/write routines whose Python wrappers and comments describe CUDA-stream parameters. AIMDO's control layer has no XPU implementation and detects Torch +XPU as an unknown vendor.

A Python-level replacement of the stream pointer with `stream.sycl_queue` does not establish that the underlying AIMDO native library accepts or correctly interprets a SYCL queue. Also, constructing a `WritableWeight` does not itself prove that file-backed writeback is used; the reviewed access path invokes writeback only under specific write/signature conditions.

**Disposition:** keep disabled. The native stream contract and AIMDO XPU support are unverified, and current model workflows do not establish a need for this path.

### 8.6 Qwen Image 2.1 cache adapter

The adapter modifies Qwen Image 2.1 / shared Wan cache behavior, including prefix-cache guards and pinned CPU cache writes. Its experimental prefix-input copy path has additional requirements: an eligible attention backend, no conflicting attention/compile/patch overrides, BMG target, exact BF16 XPU tensor shapes/strides/alignment, and a recognized BMG device ID.

The reviewed upstream code confirms that Qwen Image 2.1 prefix-cache slots can use `WritableWeight`, while the shared `PoseBranchCache` also stores ordinary tensors and uses asynchronous stream-based prefetch/cast operations. These are related cache mechanisms but not one identical file-backed WritableWeight path. The adapter's pinned-write modification does not by itself prove the complete asynchronous prefetch lifecycle is XPU-safe.

The current device probe reported physical SKU unknown/generic-BMG fallback; the adapter's own device-classifier result has not been separately established. The model inventory contains no Qwen Image 2.1 weights. **Disposition:** keep disabled; defer until a matching model and a verified device-classifier/cache execution path are available.

### 8.7 SeedVR capacity and Ada reshape patches

The SeedVR capacity adapter groups eligible large video-window attention materialization into smaller groups. Its reviewed guards include a 4 GiB estimated attention threshold and a 256 MiB grouping target; the latter is not a hard cap for a single oversized window. It retains the existing attention backend and projections, but grouped execution and text-output aggregation have not been compared numerically against the original path. The guard is not explicitly XPU-only.

The SeedVR Ada patch changes embedding reshape interpretation and replaces token-wise `repeat_interleave` with per-sample modulation using `hid_len.tolist()`. This may reduce an expanded intermediate, but the changed reshape semantics require validation against the actual embedding layout. Converting lengths to a Python list may synchronize an XPU tensor, and the per-sample loop changes execution granularity.

No SeedVR model is present in the current inventory. **Disposition:** keep both patches disabled. The capacity patch remains a candidate for a matching large-video workload; the Ada patch requires shape/value equivalence validation before any performance evaluation.

### 8.8 Large Video Preprocess adapter

This adapter applies three source-guarded patches as a unit: Lanczos resizing, SeedVR2 padding, and VAE CPU-to-XPU staging. Its `apply()` path checks all three upstream source contracts before patching; it does not expose an independent per-branch activation switch.

**Lanczos:** comparison against the current ComfyUI 0.47.0 `comfy.utils.lanczos()` confirms matching 4D grayscale squeeze and multi-channel dimension movement, PIL/NumPy uint8 conversion, PIL Lanczos resize, HWC-to-CHW conversion for color output, and final device/dtype conversion. The adapter changes result assembly from a list plus `torch.stack` to a preallocated result filled frame by frame. This is a plausible reduction in intermediate allocation, but pixel-for-pixel equivalence and unusual input-layout cases have not been runtime-tested.

**SeedVR2 padding:** static comparison found matching channel truncation, batch normalization, clamping, right/bottom zero padding to multiples of 16, temporal padding to a 4n+1 frame count by repeating the last frame, and BTHWC output layout. The adapter uses preallocation/copy rather than the original pad/repeat/cat sequence. No runtime tensor-equivalence test has been performed.

**VAE staging:** the upstream `VAE._encode_tiled_owned()` preprocesses the complete CPU tensor, casts it, transfers it to the VAE device, and calls `encode_tiled` once. The adapter allocates a full destination staging tensor on the XPU, processes CPU input in temporal groups, copies each processed group into the staging tensor, then calls `encode_tiled` once. The inspected `process_input` assignments in the relevant VAE initialization paths are identity or elementwise scaling, for which temporal grouping is mathematically compatible. This reduces the size of intermediate CPU-to-XPU transfer groups, but it does not remove the full destination staging tensor or the VAE's activation peak. The 256 MiB group target is an estimate, not a hard cap. No runtime value comparison or model workflow has been performed.

The current inventory contains no SeedVR or Qwen Image 2.1 model. **Disposition:** keep the combined adapter disabled. Static review found no obvious semantic mismatch in the reviewed padding and VAE branches; Lanczos source-level behavior also matches the upstream transformations. These findings are not a substitute for runtime equivalence testing.

### 8.9 Model inventory and practical testability

The current available model set remains limited to SD 1.5, Z-Image Turbo INT8 ConvRot, and its Qwen3 4B FP8 text encoder. There are no matching Lumina/OmniGen2/Krea2, MiniMax H3, Qwen Image 2.1, or SeedVR weights, and no LoRA test asset has been identified. This limits the number of adapters that can be meaningfully validated without introducing new model downloads.

## 9. Updated adapter disposition

| Adapter / area | Current disposition | Main reason |
|---|---|---|
| Norm | One LayerNorm route has runtime evidence; other branches unverified | Keep isolated from unrelated adapters |
| Rotary | Disabled | LTX-specific, not Z-Image RoPE |
| Attention | Disabled | Keep PyTorch SDPA; CUTE binary unavailable and ESIMD concerns |
| Quantized matmul | Candidate for a carefully isolated test | Capability and source chain established; model Linear runtime route not yet proven |
| INT8 FFN | Disabled; model-specific candidate | No matching model weights |
| FP8 GEMM | Disabled | ComfyUI adapter fallback/shape risks remain |
| H3 TE INT8 ConvRoT | Disabled | No MiniMax H3 workflow |
| DynamicVRAM boundary | Disabled | No normal dynamic-patcher workload found; no AIMDO XPU backend |
| XPU RAM staging | Disabled | AIMDO native HostBuffer/stream XPU contract unverified |
| LoRA memory accounting | Disabled; future LoRA candidate | No LoRA workflow; accounting is estimated rather than measured residency |
| Writable Weight | Disabled | AIMDO native file I/O stream contract not established for SYCL |
| Qwen Image 2.1 cache | Disabled | No matching model; cache/pinned async path unverified |
| SeedVR capacity | Disabled; future model candidate | No SeedVR model; grouped output not numerically compared |
| SeedVR Ada reshape | Disabled | No SeedVR model; reshape semantics need value validation |
| Large Video Preprocess | Disabled | Static review only; no matching model/runtime equivalence tests |

The stable baseline remains `OMNIXPU_ENABLE=0`. No package, model, source file, or runtime configuration was changed during these audits.


## 10. Final audit closure (2026-12-21)

This section supersedes the earlier "review in progress" wording in Sections 5–7. The source-level review of all 22 components registered in `patches/COMPONENTS` is now complete. This is a completion of the **static audit**, not a claim that all components were executed on the B570. No optional adapter was enabled during this review.

### 10.1 Complete component disposition

| Registered component | Source-review result | B570/model runtime evidence | Disposition |
|---|---|---|---|
| `aimdo_memory_compiler_adapter` | AIMDO Memory Compiler explicitly lacks the required XPU implementation in this environment; the adapter attempts to take over allocator/graph/stream/prefetch/GC lifecycle. | No supported AIMDO XPU provider or native-owner sidecar established; current Torch build is outside the reviewed release compatibility whitelist. | Disabled; high-risk integration boundary. |
| `quantized_matmul_adapter` | Changes ComfyUI quantized-format eligibility; it does not implement GEMM. The INT8 capability gate and ComfyUI loader/Linear source path were reviewed. | Kitchen capability probes pass, and the Z-Image checkpoint metadata is structurally relevant. No KSampler trace proves a model Linear reached native INT8 GEMM. | Candidate for a future isolated test; not model-runtime validated. |
| `sparse_attention_adapter` | Primarily relaxes upstream CUDA eligibility to permit XPU while retaining other eligibility checks. It depends on Kitchen Sol and OmniXPU native CUTE/SYCL operations. | Native Sol availability and actual B570 execution were not established; core-only build excludes CUTE FMHA. | Disabled. |
| `h3_te_int8_cr_adapter` | MiniMax H3 text-encoder-specific INT8 ConvRoT path, not a general INT8 switch. | No matching H3 model/workflow. | Disabled; model-specific. |
| `attention_adapter` | Windows defaults to PyTorch SDPA; optional CUTE path requires a missing extension, while the reviewed ESIMD route has an FP16 accumulator concern. | No optional attention route tested. | Disabled; retain PyTorch SDPA. |
| `rotary_adapter` | Targets LTX split-half rotary, not the Z-Image RoPE route. | No LTX model test. | Disabled; model-specific. |
| `norm_adapter` | Patches eligible normalization operations with fallback behavior. | One LayerNorm first-use path was observed during an SD 1.5 workflow and traced statically to the native binding/ESIMD implementation. RMSNorm and GroupNorm branches remain unverified. | Partial runtime evidence; do not generalize to every norm branch. |
| `qwen35_gdn_precision` | Narrow Qwen3.5 Gated Delta Net prefill precision patch: eligible L2 normalization intermediates are kept in FP32; decode is not the target path. | Static review only; no Qwen3.5 model test. | Disabled; narrow model-specific precision patch. |
| `h3_rms_modulation_adapter` | Native H3 RMS modulation path and BF16/segment guards reviewed; native execution errors are not automatically converted to upstream fallback. | No H3 model or B570 runtime validation. | Disabled; model-specific. |
| `fp8_model_adapter` | Native oneDNN W8A16 FP8 GEMM has independent operator tests, but the ComfyUI interception has unresolved 3D fallback-shape and format-compatibility risks. | Native tests exist; the ComfyUI adapter was not validated in a model workflow. | Disabled. |
| `int8_ffn_adapter` | Narrow Lumina/OmniGen2 and opt-in Krea2 fused FFN routes; source and native bindings reviewed. | No matching model weights or model-level numerical comparison. | Disabled; model-specific. |
| `dynamic_vram_boundary_trim` | Targets dynamic ModelPatcher unloading and may interact with AIMDO ModelVBAR. | No ordinary tested workflow was found using the required dynamic patcher; AIMDO XPU behavior is unverified. | Disabled. |
| `xpu_ram_staging_adapter` | Python-level pinned-memory compatibility shim does not prove AIMDO native HostBuffer or CUDA-stream interfaces accept XPU/SYCL objects. | No native XPU staging validation. | Disabled. |
| `lora_memory_adapter` | Adds estimated LoRA patch-tensor bytes to ComfyUI memory-release budgets; can trigger earlier unloading or reduce VRAM residency. | No suitable LoRA asset/workflow; estimates are not direct residency measurements. | Disabled; defer until a real LoRA workflow exists. |
| `writable_weight_adapter` | Passes an XPU SYCL queue pointer into AIMDO file I/O interfaces whose reviewed contract is CUDA-stream-oriented. | Native acceptance/semantics of a SYCL queue are unverified. | Disabled. |
| `qwen_image21_qkv_adapter` | Reuses ConvRot rotation and rowwise activation quantization once per Q/K/V attention call, then performs three separate weight projections. It has strict BF16/XPU/no-grad/default-Linear/ConvRot/registry guards and does not cache activations across calls. Native execution exceptions do not automatically fall back. | No Qwen Image 2.1 model test. | Disabled; narrow model-specific candidate. |
| `qwen_image21_cache_adapter` | Rewrites prefix-cache attention/copy and shared `PoseBranchCache` behavior. Its pinned CPU allocation path can bypass ComfyUI's pinned-memory registration/accounting ledger; the prefix-copy path allocates additional full K/V concatenation buffers. | No Qwen Image 2.1 model test. The B570 is reported as unknown SKU/generic-BMG fallback; the adapter's exact device-classifier result was not established. | Disabled; material memory-accounting and device-eligibility uncertainties. |
| `seedvr_ada_reshape_patch` | Changes SeedVR embedding reshape/modulation behavior; shape semantics and per-sample loop need value-equivalence testing. | No SeedVR model. | Disabled. |
| `seedvr_capacity_adapter` | Groups large video attention materialization; grouping threshold is not a hard cap for a single oversized window. | No SeedVR model or numerical equivalence test. | Disabled; model-specific candidate. |
| `large_video_preprocess_adapter` | Applies Lanczos, SeedVR padding, and VAE staging changes as one guarded patch set. Static comparison is encouraging, but output equivalence has not been tested. | No matching SeedVR/video workflow. | Disabled. |
| `legacy_interpolate_fix` | Globally wraps `torch.nn.functional.interpolate`; every XPU input is copied to CPU for interpolation and copied back. This is a compatibility fallback, not an XPU optimization. | No B570-specific unsupported/interpolation failure established. | Disabled; broad scope and transfer overhead. |
| `legacy_median_fix` | Replaces XPU dimension-reduction `torch.median`/`torch.nanmedian` with an odd-even compare-exchange network for N ≤ 16 or `torch.sort` for larger N; NaN and unsupported cases fall back. Default tie-index selection is a valid matching position, not necessarily the same tie-break as the original. | The documented pathological slowdown was measured on Arc B60/B70 with Torch 2.10, not this Arc B570 + Torch 2.14.1 stack. No local runtime/performance validation. | Disabled; do not transfer the upstream performance claim to B570. |

### 10.2 Qwen Image 2.1 QKV and cache interaction

The component registry places `qwen_image21_qkv_adapter` immediately before `qwen_image21_cache_adapter`. Inspection of `apply_all_patches()` confirms that it iterates `COMPONENTS` in definition order, loads each enabled component, and invokes its `apply()` function. A failure is recorded for that component and the loop continues.

The two adapters patch different primary functions:

- QKV replaces `qwen.Attention.forward`'s three Q/K/V projection statements while retaining the later normalization, attention patches, RoPE, attention call, and output projection.
- Cache replaces `qwen.prefix_cached_attention`, modifies shared `PoseBranchCache` methods, and installs the Qwen Image 2.1 model wrapper.

No direct same-function overwrite was found, so the registration order does not reveal an obvious direct collision. This is a static compatibility observation only; their combined runtime behavior has not been tested.

Important QKV constraints and limits:

- Eligible path is restricted to inference on XPU BF16, no-grad, contiguous 3D input, default ComfyUI Linear methods, TensorWise INT8 ConvRoT weights, compatible common group size, no relevant module hooks/functions/scales, and Kitchen registry selection of the XPU INT8 Linear implementation.
- Rotation and rowwise activation quantization are shared only within one QKV call; each projection still uses its own weight and scale.
- The adapter checks module hooks and several custom-weight conditions because it bypasses each projection module's ordinary `__call__` path.
- Native execution failures after the fast path is selected are not caught for automatic per-layer fallback.
- No Qwen Image 2.1 model is available in the current inventory.

Important Cache constraints and limits:

- The reviewed upstream model path selects/creates a prefix cache, writes per-block prefix K/V, retrieves it on later calls, and prefetches the next block through stream-aware staging. The ordinary `PoseBranchCache` path and externally supplied `PrefixCache` path are distinct.
- The adapter patches shared `PoseBranchCache.select`/`put` behavior. Because that class is also used by Wan-related code, the shared method patch is not conceptually limited to Qwen Image 2.1, even though the model wrapper is Qwen-specific.
- The direct `torch.empty(..., pin_memory=True)` allocation path skips ComfyUI's `pin_memory()` registration path when successful. ComfyUI's path performs budget checks, host registration, and `TOTAL_PINNED_MEMORY` ledger updates. The direct allocation is therefore not represented in that ledger and is not released through ComfyUI's matching `unpin_memory()` bookkeeping. PyTorch's pinned allocator may manage its own lifetime, but this audit did not establish that it respects ComfyUI's pinned-memory budget. This is a potential accounting/budget gap, not proof of a crash.
- The experimental prefix-copy path concatenates prefix and current K/V into new full-size tensors. For BF16, 32 heads, and head dimension 128, the additional K/V storage is approximately `2 × (L_prefix + L_current) × 32 × 128 × 2` bytes, excluding other temporaries.
- The prefix-copy eligibility requires a recognized BMG device ID and exact tensor/layout/backend conditions. The runtime's generic-BMG/unknown-SKU report does not prove that the adapter's classifier accepts device ID `0xe20c`.

**Disposition:** keep both adapters disabled. QKV is a narrowly guarded candidate, but there is no matching model. Cache has additional host pinned-memory accounting and device-eligibility uncertainties, and its shared cache-method patch broadens its impact beyond Qwen Image 2.1.

### 10.3 Legacy compatibility fixes

**Interpolate:** `legacy_interpolate.py` replaces the `torch.nn.functional.interpolate` module attribute. Calls made through that attribute with an XPU input are transferred to CPU, interpolated using the original function, and transferred back. Functions that imported and retained a separate reference before the patch may not be affected. The patch is global in scope for the module attribute and can impose device-transfer overhead. No B570-specific failure justifying this workaround was established.

**Median:** `legacy_median.py` patches `torch.median` and `torch.nanmedian` only for supported XPU tensors with an explicit non-empty reduction dimension and no `out` argument. Small reductions use a Batcher odd-even network; larger reductions sort along the reduction dimension and select the lower median. NaN-containing floating inputs and unsupported cases use the original functions. The default fast path returns a valid index associated with the selected median value; equal-value tie-breaking may differ. The optional strict-index mode uses `kthvalue`, but has no B570 runtime validation. The source comment's performance basis is Arc B60/B70 with Torch 2.10 and must not be generalized to Arc B570 with Torch 2.14.1.

**Disposition:** keep both legacy fixes disabled unless a concrete failure is reproduced on the current hardware/software stack and a targeted test demonstrates semantic correctness and benefit.

### 10.4 Patch manager ordering and failure isolation

The component table is traversed in its declared tuple order. For each component, a false config flag records `skipped (disabled by env)`; otherwise the module is loaded and its `apply()` is invoked. A successful return is recorded as applied, a false return as skipped, and an exception as failed. Exceptions are caught per component, so a failure in one component does not inherently stop later components from being attempted.

This means successful ComfyUI startup alone is not proof that every requested patch was applied. The component status registry/log must be checked when testing a single adapter.

### 10.5 Final working baseline and next phase

- Keep `OMNIXPU_ENABLE=0` as the stable baseline. This disables the optional OmniXPU component patches while leaving the separately registered Kitchen XPU provider available.
- Do not set `OMNIXPU_ENABLE=1` by itself for testing; most component flags default on under the master switch. Any future adapter test must explicitly disable every unrelated component.
- No adapter was enabled as part of this audit. No package, dependency, source file, or model was changed.
- The existing Z-Image Turbo speed variation remains intermittent, unresolved, and of unknown cause. Short-batch repeat checks have been performed; the next investigation stage is deliberately deferred until broader model/workflow coverage is complete, after which longer-duration observation and targeted diagnosis should resume.
- The immediate next phase is broader model/workflow validation using matching assets already available, followed by documentation of exact workflow, dispatch evidence, output correctness, and limitations. Do not download large model families solely to make every model-specific adapter testable.
- Long-duration stress, multi-hour memory-leak behavior, and OOM recovery remain open validation items.
