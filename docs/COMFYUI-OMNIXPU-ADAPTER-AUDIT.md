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

