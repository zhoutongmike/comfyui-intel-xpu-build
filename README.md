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

The Windows BMG wheel and Kitchen XPU provider have now been exercised on an
actual Intel Arc B570. The Kitchen provider was also loaded inside an isolated
ComfyUI 0.47.0 process, where the XPU backend was selected and an FP16 Linear
operator executed successfully.

See [B570 runtime validation](docs/b570-runtime-validation.md) for the tested
stack, artifact hashes, operator-level numerical results, ComfyUI startup
evidence, warnings, and remaining limitations. This is **not yet an
end-to-end model inference result**.

## Important limitations

- GitHub-hosted runners have no Intel Arc GPU. CI can compile and inspect the
  wheel, but cannot prove that it loads or runs on the B570.
- The first build deliberately excludes the CUTE FMHA extension. It is not a
  complete OmniXPU/ComfyUI deployment and does not include Kitchen/AIMDO
  providers or the ComfyUI adapter.
- A successful build must still be installed with `pip install --no-deps` in
  a separate test environment using the matching Torch XPU stack, then tested
  on the actual B570.
- Do not install this wheel into the existing production ComfyUI environment
  before the isolated install and smoke tests pass.

## Upstream references

- [Intel llm-scaler](https://github.com/intel/llm-scaler)
- [Windows wheel build guide](https://github.com/intel/llm-scaler/blob/3f107f5a1ef18596d525ae37357db30ede235179/omni/omni_xpu_kernel/WHL_BUILD_INSTALL.md)
- [Intel PyTorch 2.14 prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-14.html)
