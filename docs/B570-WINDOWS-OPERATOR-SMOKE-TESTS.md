# Windows / Arc B570 operator smoke-test guide

This guide records repeatable operator checks for the Windows BMG wheels on a
real Intel Arc B570. It is intended to avoid repeatedly rediscovering Python
paths, package versions, extension-loading order, API signatures, and shape
constraints.

These are **operator smoke tests**, not a complete ComfyUI compatibility suite,
performance benchmark, or vendor certification.

## 1. Tested environment snapshot

| Component | Tested value |
|---|---|
| GPU | Intel Arc B570, 10 GB (PCI ID 0xE20C) |
| OS | Windows x64 |
| ComfyUI | 0.49.0 |
| Python | 3.13.14 x64 |
| PyTorch | 2.14.1+xpu |
| torchvision | 0.29.1+xpu |
| torchaudio | 2.11.0+xpu |
| comfy-aimdo | 0.6.2 |
| comfy-kitchen | 0.2.41 |
| comfy-kitchen-xpu-runtime | 0.2.41 |
| omni-xpu-kernel | 0.2.0b4+torch214.bmg |
| OmniXPU target | bmg, core-only |

The tested Portable root was C:\ComfyUI. **Do not assume that path on another
machine.** Set the variables below to the actual Portable root before running
any test.

~~~powershell
$ComfyRoot = "C:\ComfyUI"   # Change this to your own Portable root.
$Python = Join-Path $ComfyRoot "python_embeded\python.exe"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Portable Python not found: $Python. Check ComfyRoot."
}

Write-Host "ComfyUI root : $ComfyRoot"
Write-Host "Python       : $Python"
& $Python --version
~~~

Run all Python checks through this Python executable. Do not accidentally use
system Python, a venv from another ComfyUI installation, or a different
Portable's interpreter.

## 2. Environment and XPU preflight

Run this before operator tests. It confirms package versions, the Torch XPU
runtime, and the actual device.

~~~powershell
@'
import importlib.metadata as md
import torch

packages = (
    "torch",
    "torchvision",
    "torchaudio",
    "comfy-aimdo",
    "comfy-kitchen",
    "comfy-kitchen-xpu-runtime",
    "omni-xpu-kernel",
)

print("===== Package versions =====")
for name in packages:
    try:
        print(f"{name}: {md.version(name)}")
    except md.PackageNotFoundError:
        print(f"{name}: NOT INSTALLED")

print("\n===== Torch XPU =====")
print("Torch:", torch.__version__)
print("XPU available:", torch.xpu.is_available())
if torch.xpu.is_available():
    print("Device:", torch.xpu.get_device_name(0))
    print("Device count:", torch.xpu.device_count())
'@ | & $Python -
~~~

Expected essentials for the tested bundle:

- Torch reports 2.14.1+xpu.
- torch.xpu.is_available() is True.
- Device 0 identifies as Intel(R) Arc(TM) B570 Graphics.
- Kitchen and its XPU runtime provider are the matching 0.2.41 pair.

A package being installed is not proof that its native extension loaded or that
an operator ran. Continue with backend and operator checks.

## 3. Load the extension through the supported loader

On Windows, avoid starting diagnostics with a direct
import omni_xpu_kernel._C. In this environment that direct import produced
ImportError: DLL load failed when the extension's DLL loading context had not
been established. Kitchen initialization successfully loaded the same .pyd.

Use Kitchen's backend import and OmniXPU's own loader:

~~~powershell
@'
import torch
from comfy_kitchen.backends import xpu
from omni_xpu_kernel import _load_extension

print("GPU:", torch.xpu.get_device_name(0))
print("Kitchen XPU available:", xpu._AVAILABLE)
print("Kitchen XPU error:", xpu._ERROR)
print("Loaded extension:", xpu._extension)
print("Extension path:", getattr(xpu._extension, "__file__", None))

native = _load_extension()
print("Native linear module:", native.linear)
print("Native FP8 GEMM:", native.linear.onednn_w8a16_fp8)
print("Native FP8 GEMM docs:", native.linear.onednn_w8a16_fp8.__doc__)
'@ | & $Python -
~~~

Expected:

- xpu._AVAILABLE is True.
- xpu._ERROR is None.
- The extension path ends in _C.cp313-win_amd64.pyd.
- _load_extension() returns the native module.

The Kitchen backend import is also a useful check that backend initialization
completed. Do not infer that every registered operation works solely from
_AVAILABLE=True.

### Related source/API discovery pitfalls

- The compile metadata module is omni_xpu_kernel._compile_meta, not
  omni_xpu_kernel.linear._meta. The linear package imports it internally as
  _meta.
- linear_fp8 in _compile_meta is a compile-time output-shape function; it does
  not document native runtime scale layout.
- For native FP8 GEMM, inspect the loaded function through
  _load_extension().linear.onednn_w8a16_fp8. Its pybind11 signature may not be
  available through inspect.signature; its docstring provides the native
  contract.

## 4. Kitchen backend registry

The XPU backend and generic eager backend are separate implementations. Check
the registry's runtime state rather than relying only on package metadata.

~~~powershell
@'
from comfy_kitchen.backends import xpu
from comfy_kitchen.registry import registry

print("XPU module available:", xpu._AVAILABLE)
print("XPU module error:", xpu._ERROR)

print("\nRegistered backend state:")
print(registry.list_backends())
'@ | & $Python -
~~~

If the installed Kitchen build exposes the registry at a different import path,
inspect comfy_kitchen and its registry module in that exact build rather than
assuming an API from another Kitchen version. The tested 0.2.41 build exposes
BackendRegistry methods including list_backends, get_capable_backend,
get_implementation, and is_available.

A useful expected observation is an xpu backend marked available, not
disabled, and without an unavailable reason. eager may also be available;
that is normal and does not mean the XPU backend is inactive.

## 5. Operator smoke tests

Run tests individually so a failure identifies one API/path. The shapes below
are deliberately small, except FP8 GEMM where the native oneDNN path imposes a
minimum K dimension.

### 5.1 RMSNorm — FP16 and BF16

The native omni_xpu_kernel.norm.rms_norm API accepts
rms_norm(weight, input, eps=1e-6). The tested shape was (4, 1024), with FP16
and BF16 input/weight. Both ran on xpu:0 and matched an FP32 PyTorch reference
converted back to the tested dtype for those test cases.

~~~powershell
@'
import torch
from omni_xpu_kernel.norm import rms_norm

device = "xpu"
shape = (4, 1024)
eps = 1e-6

print("Device:", torch.xpu.get_device_name(0))

for dtype in (torch.float16, torch.bfloat16):
    torch.manual_seed(42)
    x = torch.randn(*shape, device=device, dtype=dtype)
    weight = torch.randn(shape[-1], device=device, dtype=dtype)

    y = rms_norm(weight, x, eps)
    torch.xpu.synchronize()

    reference = (
        x.float()
        * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
        * weight.float()
    ).to(dtype)

    diff = (y - reference).float()
    print(
        dtype,
        "shape=", tuple(y.shape),
        "device=", y.device,
        "max_abs_error=", diff.abs().max().item(),
        "mean_abs_error=", diff.abs().mean().item(),
        "finite=", torch.isfinite(y).all().item(),
    )
'@ | & $Python -
~~~

### 5.2 INT8 dynamic-activation Linear

This calls the native OmniXPU API directly. The input is BF16; weights are
per-output-channel INT8 with FP32 scales. int8_linear dynamically quantizes
the activation internally, so compare against the dequantized-weight FP32
reference using an error metric rather than expecting exact equality.

~~~powershell
@'
import torch
import torch.nn.functional as F
from omni_xpu_kernel.int8 import int8_linear

device = "xpu"
M, K, N = 4, 256, 128

try:
    torch.manual_seed(42)
    x = torch.randn(M, K, device=device, dtype=torch.bfloat16)

    weight_fp32 = torch.randn(N, K, device=device, dtype=torch.float32) * 0.1
    weight_scale = weight_fp32.abs().amax(dim=1, keepdim=True) / 127.0
    weight_int8 = (
        torch.round(weight_fp32 / weight_scale)
        .clamp(-127, 127)
        .to(torch.int8)
    )

    output = int8_linear(
        x, weight_int8, weight_scale, out_dtype=torch.float32
    )
    torch.xpu.synchronize()

    weight_dequant = weight_int8.float() * weight_scale
    reference = F.linear(x.float(), weight_dequant)
    diff = output - reference
    relative_rmse = (
        diff.square().mean().sqrt() / reference.square().mean().sqrt()
    ).item()

    print("Execution: PASS")
    print("Output:", tuple(output.shape), output.dtype, output.device)
    print("Max absolute error:", diff.abs().max().item())
    print("Mean absolute error:", diff.abs().mean().item())
    print("Relative RMSE:", relative_rmse)
    print("Output finite:", torch.isfinite(output).all().item())
except Exception as exc:
    print("Execution: FAIL")
    print(type(exc).__name__ + ":", exc)
'@ | & $Python -
~~~

### 5.3 INT8 prequantized Linear

This separately validates the prequantized activation API. The reference uses
the exact dequantized INT8 activation and weights supplied to the operation.

~~~powershell
@'
import torch
import torch.nn.functional as F
from omni_xpu_kernel.int8 import (
    int8_linear_prequantized,
    quantize_int8_rowwise,
)

device = "xpu"
M, K, N = 4, 256, 128

try:
    torch.manual_seed(42)
    x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    x_int8, x_scale = quantize_int8_rowwise(x)

    weight_fp32 = torch.randn(N, K, device=device, dtype=torch.float32) * 0.1
    weight_scale = weight_fp32.abs().amax(dim=1, keepdim=True) / 127.0
    weight_int8 = (
        torch.round(weight_fp32 / weight_scale)
        .clamp(-127, 127)
        .to(torch.int8)
    )

    output = int8_linear_prequantized(
        x_int8, x_scale, weight_int8, weight_scale,
        out_dtype=torch.float32,
    )
    torch.xpu.synchronize()

    x_dequant = x_int8.float() * x_scale
    weight_dequant = weight_int8.float() * weight_scale
    reference = F.linear(x_dequant, weight_dequant)
    diff = output - reference
    relative_rmse = (
        diff.square().mean().sqrt() / reference.square().mean().sqrt()
    ).item()

    print("Execution: PASS")
    print("Output:", tuple(output.shape), output.dtype, output.device)
    print("Max absolute error:", diff.abs().max().item())
    print("Mean absolute error:", diff.abs().mean().item())
    print("Relative RMSE:", relative_rmse)
    print("Output finite:", torch.isfinite(output).all().item())
except Exception as exc:
    print("Execution: FAIL")
    print(type(exc).__name__ + ":", exc)
'@ | & $Python -
~~~

### 5.4 FP8 E4M3 quantize / dequantize

This validates the FP8 conversion kernels. It is not a GEMM test. The scale
maps the maximum absolute input value to the E4M3 finite maximum (448).

~~~powershell
@'
import torch
from omni_xpu_kernel.fp8 import quantize_per_tensor, dequantize_per_tensor

device = "xpu"
torch.manual_seed(42)
x = torch.randn(4, 256, device=device, dtype=torch.float32)
scale = (x.abs().amax() / 448.0).reshape(())

x_fp8 = quantize_per_tensor(
    x, scale, out_dtype=torch.float8_e4m3fn
)
torch.xpu.synchronize()

x_dequant = dequantize_per_tensor(
    x_fp8, scale, out_dtype=torch.float32
)
torch.xpu.synchronize()

diff = x_dequant - x
relative_rmse = (
    diff.square().mean().sqrt() / x.square().mean().sqrt()
).item()

print("Execution: PASS")
print("FP8 dtype:", x_fp8.dtype)
print("Output:", x_dequant.dtype, x_dequant.device)
print("Max absolute error:", diff.abs().max().item())
print("Mean absolute error:", diff.abs().mean().item())
print("Relative RMSE:", relative_rmse)
print("Output finite:", torch.isfinite(x_dequant).all().item())
'@ | & $Python -
~~~

### 5.5 oneDNN W8A16 FP8 GEMM

This is the native FP8-weight / FP16-or-BF16-activation matrix multiplication
path:

    omni_xpu_kernel.linear.onednn_w8a16_fp8(x, weight, scales, bias=None)

The native extension documents:

- x: [M, K], FP16 or BF16.
- weight: [N, K], FP8 E4M3 or E5M2.
- scales: [N], FP32.
- bias: optional [N].
- output: [M, N], same dtype as x.

**Shape constraint observed in the tested build:** M <= 8192, K >= 2048,
and effective_N <= 4096. A smaller K (for example 256) is rejected before
the GEMM executes with "shape outside efficient range". This is a shape
constraint, not evidence that the GPU or extension is broken.

Use a shape that satisfies the constraint. The tested smoke-test shape was
M=16, K=2048, N=128. Bias is omitted to avoid introducing a separate
bias-dtype compatibility variable.

~~~powershell
@'
import torch
import torch.nn.functional as F
from omni_xpu_kernel.linear import onednn_w8a16_fp8, fp8_cache_stats

device = "xpu"
M, K, N = 16, 2048, 128

try:
    torch.manual_seed(42)
    x = torch.randn(M, K, device=device, dtype=torch.bfloat16)

    weight_fp32 = torch.randn(N, K, device=device, dtype=torch.float32) * 0.1
    scales = (weight_fp32.abs().amax(dim=1) / 448.0).clamp_min(1e-12)
    weight_fp8 = (
        weight_fp32 / scales.unsqueeze(1)
    ).to(torch.float8_e4m3fn)

    output = onednn_w8a16_fp8(x, weight_fp8, scales)
    torch.xpu.synchronize()

    weight_dequant = weight_fp8.float() * scales.unsqueeze(1)
    reference = F.linear(x.float(), weight_dequant)
    diff = output.float() - reference
    relative_rmse = (
        diff.square().mean().sqrt() / reference.square().mean().sqrt()
    ).item()

    print("Execution: PASS")
    print("Output:", tuple(output.shape), output.dtype, output.device)
    print("Max absolute error:", diff.abs().max().item())
    print("Mean absolute error:", diff.abs().mean().item())
    print("Relative RMSE:", relative_rmse)
    print("Output finite:", torch.isfinite(output).all().item())
    print("FP8 cache stats:", fp8_cache_stats())
except Exception as exc:
    print("Execution: FAIL")
    print(type(exc).__name__ + ":", exc)
'@ | & $Python -
~~~

The reference uses FP32 arithmetic over dequantized FP8 weights. The native
result is BF16, so output rounding contributes to the measured difference.
Cache statistics are supporting evidence only; a successful XPU output,
correct shape/dtype/device, and finite values are the primary execution checks.

## 6. Interpreting failures

| Observation | Interpretation / next check |
|---|---|
| torch.xpu.is_available() is false | Resolve Torch/XPU driver/runtime setup before testing OmniXPU. |
| xpu._AVAILABLE is false | Read xpu._ERROR; inspect package pairing and native extension initialization. |
| Direct import omni_xpu_kernel._C reports missing DLL | Do not immediately reinstall. Import Kitchen's XPU backend and use OmniXPU's _load_extension() first; compare whether that loader succeeds. |
| inspect.signature() fails on a native pybind function | Normal for some built-ins. Read __doc__ from the loaded native function. |
| K < 2048 FP8 GEMM reports shape outside efficient range | Increase K to at least 2048; this is a precondition rejection, not a kernel execution failure. |
| Native operation returns on CPU or wrong device | Treat as a failed XPU-path check even if numerical output looks correct. |
| Output contains NaN/Inf or shape/dtype is wrong | Failed operator check; preserve the complete exception and environment output. |
| FP8 GEMM raises an unsupported-primitive error | Record exact shape/dtypes and inspect fp8_failure_cache_stats(); do not assume every shape is supported. |

Do not use one operator's success as proof that all OmniXPU or Kitchen
operations work. Keep API discovery, backend registration, native extension
loading, operator execution, numerical comparison, and end-to-end ComfyUI
workflow validation as separate evidence categories.

## 7. Results recorded for the current Release

The following results were observed on the new C:\ComfyUI Portable stack listed
above. They are a historical record of this test run, not universal acceptance
thresholds.

| Test | Shape / dtype | Result |
|---|---|---|
| Kitchen XPU backend | xpu._AVAILABLE=True, _ERROR=None; native _C loaded through Kitchen | PASS |
| RMSNorm | (4, 1024), FP16 and BF16 | PASS; max absolute error 0 for both tested cases |
| INT8 dynamic Linear | input (4, 256) BF16; weight (128, 256) INT8 | PASS; relative RMSE 0.0062883 |
| INT8 prequantized Linear | input (4, 256) INT8; weight (128, 256) INT8 | PASS; relative RMSE 1.5668e-7 |
| FP8 E4M3 quantize/dequantize | (4, 256), FP32 | PASS; relative RMSE 0.0278718 |
| oneDNN W8A16 FP8 GEMM | M=16, K=2048, N=128; BF16 x FP8 E4M3 | PASS; relative RMSE 0.00161536 |

The first FP8 GEMM attempt used K=256 and was rejected by the native shape
constraint. The corrected K=2048 test completed successfully.

## 8. What these tests do not establish

- They do not validate every operation exposed by OmniXPU or Kitchen.
- They do not validate optional CUTE/FMHA paths, Triton on Windows, AIMDO XPU,
  DynamicVRAM, or all ComfyUI-OmniXPU adapters.
- They do not establish performance superiority or B570-specific tuning.
- They do not replace same-process ComfyUI startup and real model workflow tests.
- They do not establish long-duration stability, OOM recovery, or custom-node
  compatibility.

After the operator smoke tests pass, proceed to a ComfyUI same-process check
and then a real model workflow. Record the exact workflow, model files,
resolution, sampler settings, logs, output correctness, and observed backend
dispatch separately.
