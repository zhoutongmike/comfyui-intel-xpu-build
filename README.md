# ComfyUI Intel XPU native build (Windows)

This repository builds a **Windows x64** `omni_xpu_kernel` wheel for Intel Arc
Battlemage (`OMNI_XPU_DEVICE=bmg`) on a disposable GitHub-hosted Windows runner.
It does not install anything on the owner's PC.

## Current build target

- Intel `llm-scaler` source: pinned commit
  `3f107f5a1ef18596d525ae37357db30ede235179` (2026-12-04).
- `omni_xpu_kernel`: source version `0.2.0-b4`.
- Python: 3.13 x64.
- PyTorch: `2.14.1+xpu` (the user's current official ComfyUI stack).
- AOT target: `bmg`.
- Windows build mode: **core-only**. CUTE is intentionally disabled for the
  first build; CUTE compilation and runtime routing are separate opt-ins and
  require their own validation.
- oneAPI compiler: 2026.1 series.
- oneDNN: v3.12.3 built from source with Intel's checked-in BF16/INT4 patch.

The source supports Torch 2.14 by minor ABI, but Intel's Windows guide explicitly
states that the 2.14 Windows wheel has not yet completed build/install acceptance.
This workflow is an experimental build attempt, not a vendor-validated binary.

## Run

Open **Actions → Build Windows BMG wheel → Run workflow**. A push to `main`
that changes the workflow also starts a build.

The resulting artifact is named `omni-xpu-kernel-windows-bmg`. It contains the
wheel, SHA256 manifest, build metadata, and a wheel file listing.

## Runtime validation

The Windows BMG wheel, matching Kitchen XPU provider, and ComfyUI-OmniXPU
LayerNorm path have now been exercised on an actual Intel Arc B570 in an
isolated ComfyUI 0.47.0 environment.

- Independent Kitchen XPU operator tests passed for the tested FP16 Linear,
  INT8 matrix multiplication, and prequantized INT8 Linear cases.
- ComfyUI started successfully with the Kitchen XPU provider available.
- The Z-Image Turbo INT8 workflow completed end-to-end twice at 1024 × 1024
  with 8 sampling steps.
- A separate SD 1.5 workflow completed; its runtime log showed the OmniXPU
  LayerNorm fast path being reached. Source inspection traced that path through
  the Python adapter and C++ binding to an ESIMD kernel implementation.
- A DEBUG log from the second run shows Kitchen selecting its XPU provider for
  INT8 ConvRoT weight dequantization and RMS/RoPE during sampling.
- Source inspection traces these provider implementations through OmniXPU
  Python wrappers and C++ bindings to native SYCL/ESIMD implementation files.

See [B570 runtime validation](docs/b570-runtime-validation.md) for the exact
software stack, wheel hashes, workflow configuration, run results, dispatch
evidence, native source trace, warnings, and remaining limitations.

See [ComfyUI integration status](docs/COMFYUI-INTEGRATION-STATUS.md) for the consolidated milestone summary, completed work, remaining model/workflow coverage, and deferred Z-Image slowdown investigation.

See [ComfyUI-OmniXPU adapter audit](docs/COMFYUI-OMNIXPU-ADAPTER-AUDIT.md)
for the completed static review of all 22 registered components, their individual
risk/disposition, the Qwen Image 2.1 QKV/cache interaction review, and the
intermittent Z-Image performance-instability record. Static review completion
does not mean all adapters were runtime-tested; the stable baseline keeps
`OMNIXPU_ENABLE=0` while retaining the separate Kitchen XPU provider.

**Scope:** this demonstrates that the B570 can run ComfyUI and complete this
specific Z-Image Turbo INT8 workflow with the pinned stack. It is not a claim
of complete ComfyUI compatibility, B570-specific performance tuning, or
vendor certification.

## Important limitations

- GitHub-hosted runners have no Intel Arc GPU. CI can compile and inspect the
  wheel, but cannot prove that it loads or runs on the B570.
- The first build deliberately excludes the CUTE FMHA extension. It is not a
  complete OmniXPU/ComfyUI deployment and does not include Kitchen/AIMDO
  providers or the ComfyUI adapter.
- The validated runtime uses the matching `comfy-kitchen` 0.2.41 and
  `comfy-kitchen-xpu-runtime` 0.2.41 pair. Do not upgrade one independently.
- The B570 was identified with `generic-bmg` / `generic-bmg-v1` and
  `experimental-fallback`; the runtime reported `performance_claim=false`.
  No B570-specific performance claim is made.
- Broader model families and custom-node coverage, optional adapter runtime
  paths, AIMDO XPU, DynamicVRAM, long-duration stress, OOM recovery, and
  comparative performance remain unvalidated. Short-batch SD 1.5 and Z-Image
  repeat checks have been completed; the intermittent Z-Image slowdown remains
  unresolved and is scheduled for longer observation after broader coverage.
- Do not install experimental artifacts into the existing production ComfyUI
  environment before testing them in a separate environment.

## Upstream references

- [Intel llm-scaler](https://github.com/intel/llm-scaler)
- [Windows wheel build guide](https://github.com/intel/llm-scaler/blob/3f107f5a1ef18596d525ae37357db30ede235179/omni/omni_xpu_kernel/WHL_BUILD_INSTALL.md)
- [Intel PyTorch 2.14 prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-14.html)
