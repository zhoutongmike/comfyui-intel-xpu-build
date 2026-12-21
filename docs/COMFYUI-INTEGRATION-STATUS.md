# ComfyUI XPU integration investigation (Windows / Arc B570)

**Status:** matching Kitchen XPU provider integration, scoped Z-Image Turbo INT8 / SD 1.5 workflows, and static review of all 22 registered OmniXPU adapters are complete. Broader model coverage and the intermittent Z-Image slowdown investigation remain open.  
**Last updated:** 2026-12-21

This document records the relationship between Intel's official LLM Scaler Omni integration and the separately maintained XPU runtime-provider repositories, plus the checks performed in the isolated Windows test environment.

## 1. Project scope and terminology

The target is Intel's **official LLM Scaler Omni / ComfyUI-OmniXPU integration**, adapted and tested in an isolated Windows environment on an Intel Arc B570.

"Official integration" does not mean every dependency is owned or maintained by Intel. The current architecture separates:

1. Intel's `omni_xpu_kernel` native XPU kernels and the Intel `ComfyUI-OmniXPU` adapter, maintained in [intel/llm-scaler](https://github.com/intel/llm-scaler).
2. The upstream Comfy-Org `comfy-kitchen` and `comfy-aimdo` packages, which provide public APIs and generic dispatch contracts.
3. Separately packaged XPU runtime providers, which supply XPU-specific implementations while co-installing with the upstream packages.

Intel's official `llm-scaler` documentation explicitly names the matching provider repositories and pins source revisions in its build/deployment instructions. These are therefore **officially referenced dependencies of Intel's integration**, not arbitrary community packages selected for this test. However, the provider repositories remain third-party repositories; an explicit Intel reference is not the same as a separate vendor certification, a transfer of ownership, or a guarantee of support for every GPU, OS, or workflow.

Relevant upstream references:
- [Intel LLM Scaler Omni README](https://github.com/intel/llm-scaler/blob/main/omni/README.md)
- [Intel ComfyUI-OmniXPU README](https://github.com/intel/llm-scaler/blob/main/omni/ComfyUI-OmniXPU/README.md)
- [Intel Windows Portable guide](https://github.com/intel/llm-scaler/blob/main/omni/docs/WINDOWS_PORTABLE.md)
- [Comfy Kitchen XPU provider](https://github.com/xiangyuT/comfy-kitchen-xpu)
- [Comfy AIMDO XPU provider](https://github.com/xiangyuT/comfy-aimdo-xpu)

## 2. Component ownership and responsibility

| Layer | Component | Role / ownership |
|---|---|---|
| Native XPU kernels | `omni_xpu_kernel` | Intel project in `intel/llm-scaler`; target-specific native operators |
| Generic operator API | `comfy-kitchen` | Upstream Comfy-Org package; API, capability and dispatch contract |
| Kitchen XPU provider | `comfy-kitchen-xpu-runtime` | Separately packaged XPU implementation from the provider source explicitly referenced by Intel |
| Generic memory API | `comfy-aimdo` | Upstream Comfy-Org package |
| AIMDO XPU provider | `comfy-aimdo-xpu-runtime` | Separately packaged XPU implementation from the provider source explicitly referenced by Intel |
| ComfyUI adapter | `ComfyUI-OmniXPU` | Intel project; connects ComfyUI call sites to supported XPU capabilities/providers |

The provider packages are separate from the upstream Kitchen/AIMDO packages. Intel's adapter validates provider metadata, including canonical package version, Torch XPU build, platform/target, source revision and hashes, before activating a provider. A provider built for one Kitchen/AIMDO release must not be assumed compatible with another release merely because its Python package imports.

## 3. Intel-pinned integration baseline

The Intel Omni source-build documentation describes a baseline including:

- upstream ComfyUI v0.45.0, pinned to `989d93d0d968e704c589ce0146bb18c77f6b50cc`;
- upstream `comfy-kitchen==0.2.41` with its matching XPU provider source;
- upstream `comfy-aimdo==0.6.0` with its matching XPU provider source;
- `omni_xpu_kernel` built for the selected Torch minor version and XPU target;
- Intel's `ComfyUI-OmniXPU` adapter.

The Intel Windows Portable guide also documents a separate historical Windows acceptance combination (ComfyUI 0.34.0, Torch 2.13.0+xpu, Kitchen 0.2.31 and matching provider, AIMDO 0.4.15 and matching provider, with Arc Pro B70). That historical Windows result is **not** evidence that the current B570 / Torch 2.14 / ComfyUI 0.47 stack is validated.

Exact provider source revisions must be taken from the corresponding Intel build inputs and provider manifests. Do not mix a provider wheel with a different canonical Kitchen/AIMDO version or Torch ABI.

## 4. Current isolated B570 test environment

All integration experiments are kept separate from the original `C:\ComfyUI` installation.

| Item | Current test value |
|---|---|
| GPU | Intel Arc B570, PCI device ID `0xE20C` |
| OS | Windows 11, build 26300 |
| ComfyUI | 0.47.0, commit `4ff9e8438fef74e5953a852e9ce22b738f0c837a` |
| Python | CPython 3.13 x64, copied into isolated test directory |
| PyTorch | `2.14.1+xpu` |
| torchvision | `0.29.1+xpu` |
| torchaudio | `2.11.0+xpu` |
| Kitchen | upstream `comfy-kitchen==0.2.41` |
| AIMDO | `comfy-aimdo==0.6.0` |
| Omni native kernel | `0.2.0b4+torch214.bmg`, core-only Windows wheel |
| Kitchen XPU provider | Matching `comfy-kitchen-xpu-runtime==0.2.41` installed and active |
| AIMDO XPU provider | Not installed |

### Runtime integration status

The initial provider-free startup check above has been superseded by the matched Kitchen 0.2.41 / XPU provider 0.2.41 installation documented in [B570 runtime validation](b570-runtime-validation.md).

Current evidence includes:

- ComfyUI 0.47.0 starts in the isolated environment and detects `Intel(R) Arc(TM) B570 Graphics` on `xpu:0`.
- Kitchen reports its XPU backend available in the ComfyUI process; a diagnostic node executed an FP16 Linear on `xpu:0` and matched the CPU reference for the tested shape.
- The Z-Image Turbo INT8 workflow completed twice at 1024 × 1024 / 8 steps. A DEBUG log captured Kitchen XPU provider selections for INT8 ConvRoT dequantization and RMS/RoPE during sampling.
- A separate SD 1.5 workflow completed. Its log showed the OmniXPU LayerNorm fast path being reached; the Python/native source chain was traced to an ESIMD kernel implementation.
- The current stable baseline has `OMNIXPU_ENABLE=0`, so optional OmniXPU adapters are skipped while Kitchen's own XPU provider remains available.
- AIMDO XPU provider is still absent; AIMDO memory-compiler takeover and DynamicVRAM integration are not validated.

The evidence establishes scoped functional integration, not complete ComfyUI compatibility, a per-kernel profiler trace, or B570-specific performance tuning. See the linked runtime validation and adapter audit for evidence boundaries and known issues.

## 5. Third-party Kitchen provider source review

The Intel-referenced Kitchen provider source was inspected at the pinned revision used in the investigated Intel baseline:

- Repository: [xiangyuT/comfy-kitchen-xpu](https://github.com/xiangyuT/comfy-kitchen-xpu)
- Investigated commit: `f0c819df483e7db89da8535b1e0d6e2f80eb91fa`
- Declared Kitchen source/package baseline: `0.2.41`
- Its README describes the project as an experimental Intel XPU fork of Comfy-Org/comfy-kitchen. Its documented primary development/validation environment is Ubuntu 24.04 with Arc Pro B70; this is not a claim of Windows or B570 validation.

### Findings relevant to this test

1. The provider is designed to pair with a specific canonical Kitchen package version and source/wheel identity. It must not be treated as a drop-in provider for the currently installed Kitchen 0.2.42.
2. The inspected source has a W4A8 geometry validation path that accepts bit widths 4 and 6, while the newer ComfyUI/Kitchen surface includes additional grouped formats such as W3A8 and W5A8.
3. The W4A8 public function dispatches through the registered implementation; the inspected XPU implementation calls operand validation that only accepts W4/W6. The XPU native-call precheck does not itself filter all unsupported bit widths, and the execution path does not provide an automatic eager retry after this validation failure.
4. Therefore, if W3A8/W5A8 inputs reach this specific provider path, the inspected implementation is expected to reject them at validation. This is a source-level compatibility risk for those formats, not evidence of a B570 hardware fault. It has not yet been reproduced in a running ComfyUI workflow.
5. The source contains a device-specific native path with a hard-coded device ID `0xE223` for a particular B70 kernel case. The B570 reports `0xE20C`; that specific path should not be assumed applicable to the B570. This does not by itself establish that the provider's entire XPU backend is incompatible with B570.

These findings apply to the inspected third-party provider revision and the specific code paths described. They must not be generalized to all Kitchen operators or attributed to Intel's native kernel project.

## 6. Current conclusions

- The project direction remains Intel's official LLM Scaler Omni / ComfyUI-OmniXPU integration, while preserving the distinction between Intel-maintained code and third-party provider repositories.
- The matching Kitchen 0.2.41 / XPU provider 0.2.41 pair is active in the isolated ComfyUI 0.47.0 / Torch 2.14.1+xpu environment.
- The B570 has completed scoped end-to-end Z-Image Turbo INT8 and SD 1.5 workflows, with the dispatch evidence and attribution limits documented separately.
- The runtime's `generic-bmg` / `experimental-fallback` policy reports `performance_claim=false`; no B570-specific performance claim is made.
- Static source review of all 22 registered OmniXPU adapter components is complete; this does not mean all adapters were runtime-tested. The stable baseline remains `OMNIXPU_ENABLE=0`.
- Short-batch repeat checks have been completed (SD 1.5: five consecutive runs at about 2.1 seconds; Z-Image Turbo: eight same-prompt runs). Z-Image sampler speed still shows intermittent large slowdowns; the cause is unknown and no component is implicated.

See [B570 runtime validation](b570-runtime-validation.md) and [ComfyUI-OmniXPU adapter audit](COMFYUI-OMNIXPU-ADAPTER-AUDIT.md) for current details.

## 7. Remaining work and priority

Completed in the current milestone:

1. Matching Kitchen 0.2.41 / XPU provider 0.2.41 integration in the isolated B570 environment.
2. Scoped SD 1.5 and Z-Image Turbo INT8 end-to-end workflows, including the recorded Kitchen dispatch evidence.
3. Static source review of all 22 registered OmniXPU adapter components and their current risk/disposition.
4. Short-batch repeat checks: five consecutive SD 1.5 generations (about 2.1 seconds each) and eight consecutive same-prompt Z-Image Turbo generations. The Z-Image series showed intermittent fast/slow behavior.

Remaining work, in priority order:

1. Broaden model/workflow coverage using model assets already available; record exact workflow, output correctness, and dispatch evidence. Do not download large model families solely to exercise model-specific adapters.
2. Consider isolated runtime validation only for adapters relevant to an available model. Before any activation, document the exact environment change, backup, and rollback procedure and obtain explicit approval. Never enable the master switch without disabling unrelated adapters.
3. After the other functional coverage is complete, return to the intermittent Z-Image Turbo sampler slowdown for longer-duration observation and targeted diagnosis. It is unresolved, not permanently paused: earlier tests were inconclusive because the behavior was intermittent and difficult to reproduce. Do not attribute it to the driver, memory, Kitchen, OmniXPU, or a specific kernel without new evidence.
4. Long-duration stress, multi-hour memory-leak behavior, OOM recovery, broad custom-node compatibility, and comparative performance remain unvalidated.

The original `C:\ComfyUI` environment and baseline copy remain outside the experiment boundary.

tus:** matching Kitchen XPU provider integration, scoped Z-Image Turbo INT8 / SD 1.5 workflows, and static review of all 22 registered OmniXPU adapters are complete. Broader model coverage and the intermittent Z-Image slowdown investigation remain open.  
**Last updated:** 2026-12-21

This document records the relationship between Intel's official LLM Scaler Omni integration and the separately maintained XPU runtime-provider repositories, plus the checks performed in the isolated Windows test environment.

## 1. Project scope and terminology

The target is Intel's **official LLM Scaler Omni / ComfyUI-OmniXPU integration**, adapted and tested in an isolated Windows environment on an Intel Arc B570.

"Official integration" does not mean every dependency is owned or maintained by Intel. The current architecture separates:

1. Intel's `omni_xpu_kernel` native XPU kernels and the Intel `ComfyUI-OmniXPU` adapter, maintained in [intel/llm-scaler](https://github.com/intel/llm-scaler).
2. The upstream Comfy-Org `comfy-kitchen` and `comfy-aimdo` packages, which provide public APIs and generic dispatch contracts.
3. Separately packaged XPU runtime providers, which supply XPU-specific implementations while co-installing with the upstream packages.

Intel's official `llm-scaler` documentation explicitly names the matching provider repositories and pins source revisions in its build/deployment instructions. These are therefore **officially referenced dependencies of Intel's integration**, not arbitrary community packages selected for this test. However, the provider repositories remain third-party repositories; an explicit Intel reference is not the same as a separate vendor certification, a transfer of ownership, or a guarantee of support for every GPU, OS, or workflow.

Relevant upstream references:
- [Intel LLM Scaler Omni README](https://github.com/intel/llm-scaler/blob/main/omni/README.md)
- [Intel ComfyUI-OmniXPU README](https://github.com/intel/llm-scaler/blob/main/omni/ComfyUI-OmniXPU/README.md)
- [Intel Windows Portable guide](https://github.com/intel/llm-scaler/blob/main/omni/docs/WINDOWS_PORTABLE.md)
- [Comfy Kitchen XPU provider](https://github.com/xiangyuT/comfy-kitchen-xpu)
- [Comfy AIMDO XPU provider](https://github.com/xiangyuT/comfy-aimdo-xpu)

## 2. Component ownership and responsibility

| Layer | Component | Role / ownership |
|---|---|---|
| Native XPU kernels | `omni_xpu_kernel` | Intel project in `intel/llm-scaler`; target-specific native operators |
| Generic operator API | `comfy-kitchen` | Upstream Comfy-Org package; API, capability and dispatch contract |
| Kitchen XPU provider | `comfy-kitchen-xpu-runtime` | Separately packaged XPU implementation from the provider source explicitly referenced by Intel |
| Generic memory API | `comfy-aimdo` | Upstream Comfy-Org package |
| AIMDO XPU provider | `comfy-aimdo-xpu-runtime` | Separately packaged XPU implementation from the provider source explicitly referenced by Intel |
| ComfyUI adapter | `ComfyUI-OmniXPU` | Intel project; connects ComfyUI call sites to supported XPU capabilities/providers |

The provider packages are separate from the upstream Kitchen/AIMDO packages. Intel's adapter validates provider metadata, including canonical package version, Torch XPU build, platform/target, source revision and hashes, before activating a provider. A provider built for one Kitchen/AIMDO release must not be assumed compatible with another release merely because its Python package imports.

## 3. Intel-pinned integration baseline

The Intel Omni source-build documentation describes a baseline including:

- upstream ComfyUI v0.45.0, pinned to `989d93d0d968e704c589ce0146bb18c77f6b50cc`;
- upstream `comfy-kitchen==0.2.41` with its matching XPU provider source;
- upstream `comfy-aimdo==0.6.0` with its matching XPU provider source;
- `omni_xpu_kernel` built for the selected Torch minor version and XPU target;
- Intel's `ComfyUI-OmniXPU` adapter.

The Intel Windows Portable guide also documents a separate historical Windows acceptance combination (ComfyUI 0.34.0, Torch 2.13.0+xpu, Kitchen 0.2.31 and matching provider, AIMDO 0.4.15 and matching provider, with Arc Pro B70). That historical Windows result is **not** evidence that the current B570 / Torch 2.14 / ComfyUI 0.47 stack is validated.

Exact provider source revisions must be taken from the corresponding Intel build inputs and provider manifests. Do not mix a provider wheel with a different canonical Kitchen/AIMDO version or Torch ABI.

## 4. Current isolated B570 test environment

All integration experiments are kept separate from the original `C:\ComfyUI` installation.

| Item | Current test value |
|---|---|
| GPU | Intel Arc B570, PCI device ID `0xE20C` |
| OS | Windows 11, build 26300 |
| ComfyUI | 0.47.0, commit `4ff9e8438fef74e5953a852e9ce22b738f0c837a` |
| Python | CPython 3.13 x64, copied into isolated test directory |
| PyTorch | `2.14.1+xpu` |
| torchvision | `0.29.1+xpu` |
| torchaudio | `2.11.0+xpu` |
| Kitchen | upstream `comfy-kitchen==0.2.41` |
| AIMDO | `comfy-aimdo==0.6.0` |
| Omni native kernel | `0.2.0b4+torch214.bmg`, core-only Windows wheel |
| Kitchen XPU provider | Matching `comfy-kitchen-xpu-runtime==0.2.41` installed and active |
| AIMDO XPU provider | Not installed |

### Runtime integration status

The initial provider-free startup check above has been superseded by the matched Kitchen 0.2.41 / XPU provider 0.2.41 installation documented in [B570 runtime validation](b570-runtime-validation.md).

Current evidence includes:

- ComfyUI 0.47.0 starts in the isolated environment and detects `Intel(R) Arc(TM) B570 Graphics` on `xpu:0`.
- Kitchen reports its XPU backend available in the ComfyUI process; a diagnostic node executed an FP16 Linear on `xpu:0` and matched the CPU reference for the tested shape.
- The Z-Image Turbo INT8 workflow completed twice at 1024 × 1024 / 8 steps. A DEBUG log captured Kitchen XPU provider selections for INT8 ConvRoT dequantization and RMS/RoPE during sampling.
- A separate SD 1.5 workflow completed. Its log showed the OmniXPU LayerNorm fast path being reached; the Python/native source chain was traced to an ESIMD kernel implementation.
- The current stable baseline has `OMNIXPU_ENABLE=0`, so optional OmniXPU adapters are skipped while Kitchen's own XPU provider remains available.
- AIMDO XPU provider is still absent; AIMDO memory-compiler takeover and DynamicVRAM integration are not validated.

The evidence establishes scoped functional integration, not complete ComfyUI compatibility, a per-kernel profiler trace, or B570-specific performance tuning. See the linked runtime validation and adapter audit for evidence boundaries and known issues.

## 5. Third-party Kitchen provider source review

The Intel-referenced Kitchen provider source was inspected at the pinned revision used in the investigated Intel baseline:

- Repository: [xiangyuT/comfy-kitchen-xpu](https://github.com/xiangyuT/comfy-kitchen-xpu)
- Investigated commit: `f0c819df483e7db89da8535b1e0d6e2f80eb91fa`
- Declared Kitchen source/package baseline: `0.2.41`
- Its README describes the project as an experimental Intel XPU fork of Comfy-Org/comfy-kitchen. Its documented primary development/validation environment is Ubuntu 24.04 with Arc Pro B70; this is not a claim of Windows or B570 validation.

### Findings relevant to this test

1. The provider is designed to pair with a specific canonical Kitchen package version and source/wheel identity. It must not be treated as a drop-in provider for the currently installed Kitchen 0.2.42.
2. The inspected source has a W4A8 geometry validation path that accepts bit widths 4 and 6, while the newer ComfyUI/Kitchen surface includes additional grouped formats such as W3A8 and W5A8.
3. The W4A8 public function dispatches through the registered implementation; the inspected XPU implementation calls operand validation that only accepts W4/W6. The XPU native-call precheck does not itself filter all unsupported bit widths, and the execution path does not provide an automatic eager retry after this validation failure.
4. Therefore, if W3A8/W5A8 inputs reach this specific provider path, the inspected implementation is expected to reject them at validation. This is a source-level compatibility risk for those formats, not evidence of a B570 hardware fault. It has not yet been reproduced in a running ComfyUI workflow.
5. The source contains a device-specific native path with a hard-coded device ID `0xE223` for a particular B70 kernel case. The B570 reports `0xE20C`; that specific path should not be assumed applicable to the B570. This does not by itself establish that the provider's entire XPU backend is incompatible with B570.

These findings apply to the inspected third-party provider revision and the specific code paths described. They must not be generalized to all Kitchen operators or attributed to Intel's native kernel project.

## 6. Current conclusions

- The project direction remains Intel's official LLM Scaler Omni / ComfyUI-OmniXPU integration, while preserving the distinction between Intel-maintained code and third-party provider repositories.
- The matching Kitchen 0.2.41 / XPU provider 0.2.41 pair is active in the isolated ComfyUI 0.47.0 / Torch 2.14.1+xpu environment.
- The B570 has completed scoped end-to-end Z-Image Turbo INT8 and SD 1.5 workflows, with the dispatch evidence and attribution limits documented separately.
- The runtime's `generic-bmg` / `experimental-fallback` policy reports `performance_claim=false`; no B570-specific performance claim is made.
- Static source review of all 22 registered OmniXPU adapter components is complete; this does not mean all adapters were runtime-tested. The stable baseline remains `OMNIXPU_ENABLE=0`.
- Short-batch repeat checks have been completed (SD 1.5: five consecutive runs at about 2.1 seconds; Z-Image Turbo: eight same-prompt runs). Z-Image sampler speed still shows intermittent large slowdowns; the cause is unknown and no component is implicated.

See [B570 runtime validation](b570-runtime-validation.md) and [ComfyUI-OmniXPU adapter audit](COMFYUI-OMNIXPU-ADAPTER-AUDIT.md) for current details.

## 7. Next validation steps

1. Finish read-only source review of the quantized-matmul eligibility wrapper, including its W4 format capability predicates and ComfyUI call sites.
2. Select one narrowly scoped optional adapter, and configure all unrelated adapter flags off before any test.
3. Before activating an adapter, document the exact environment change, backup and rollback procedure, then obtain explicit approval.
4. Validate the selected adapter with a relevant ComfyUI workflow, separating capability checks, dispatch selection, model-level execution and numerical correctness.
5. Continue broader model/workflow coverage during normal use. Do not reopen unstable slowdown reproduction solely for more sampling unless a new reproducible failure appears.

No changes have been made to the original `C:\ComfyUI` environment.
