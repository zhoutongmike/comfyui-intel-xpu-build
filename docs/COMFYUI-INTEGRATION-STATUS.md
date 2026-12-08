# ComfyUI XPU integration investigation (Windows / Arc B570)

**Status:** dependency-source investigation and initial compatibility checks completed; end-to-end workflow validation remains pending.  
**Last updated:** 2026-12-08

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
| Kitchen | upstream `comfy-kitchen==0.2.42` |
| AIMDO | `comfy-aimdo==0.6.0` |
| Omni native kernel | `0.2.0b4+torch214.bmg`, core-only Windows wheel |
| Kitchen XPU provider | Not installed |
| AIMDO XPU provider | Not installed |

### Startup check

ComfyUI 0.47.0 successfully started in the isolated environment and reported:

- `Device: xpu:0 Intel(R) Arc(TM) B570 Graphics`
- `pytorch version: 2.14.1+xpu`
- server started at `http://127.0.0.1:8188`.

However:
- Kitchen's backend list did not include `xpu`.
- AIMDO warned that it could not autodetect an AIMDO implementation and assumed Nvidia.
- Neither matching XPU provider was installed.

**Interpretation:** this proves that this ComfyUI checkout can start under the current PyTorch XPU environment and detect the B570. It does not prove that Kitchen/AIMDO XPU dispatch or an end-to-end workflow works.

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

- The project direction remains Intel's official LLM Scaler Omni / ComfyUI-OmniXPU integration.
- Intel's own documentation explicitly references and pins third-party XPU provider source repositories as part of that integration. Using the matching provider is consistent with the official integration path.
- The provider's repository ownership and maintenance remain third-party; describe it as an Intel-referenced provider dependency, not as Intel-owned code or independently Intel-certified software.
- The current test environment is newer than the documented Intel baseline in several dimensions (ComfyUI 0.47.0, Kitchen 0.2.42 and Torch 2.14.1+xpu). The provider's exact manifest contract must be checked before attempting activation.
- Successful native operator tests and ComfyUI startup are separate milestones. No end-to-end workflow has yet been validated with the complete matching provider stack on the B570.

## 7. Next validation steps

1. Reconcile exact provider source revisions, provider manifests, official package versions and Torch/platform/target constraints from Intel's current build configuration.
2. Decide whether to reproduce Intel's pinned baseline first or test a carefully matched provider build against the newer isolated environment. Do not silently mix versions.
3. Install or replace packages only after the exact compatibility contract and rollback plan are documented.
4. Confirm provider activation from startup logs and capability/dispatch reports.
5. Run a representative ComfyUI workflow on the B570, record errors and resource usage, and distinguish successful startup from successful operator dispatch and successful image generation.

No changes have been made to the original `C:\ComfyUI` environment.
