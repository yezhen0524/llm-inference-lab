"""Cross-check weighted RMSNorm and optionally benchmark a CUDA device."""
import argparse
import ctypes
import json
import os
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def norm_kernel(X, W, Y, STRIDE, WIDTH: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    values = tl.load(X + row * STRIDE + cols, mask=mask, other=0.0)
    weights = tl.load(W + cols, mask=mask, other=0.0)
    scale = tl.rsqrt(tl.sum(values * values, axis=0) / WIDTH + EPS)
    tl.store(Y + row * WIDTH + cols, values * scale * weights, mask=mask)


def run_kernel(x, weight):
    rows, width = x.shape
    out = torch.empty((rows, width), device=x.device, dtype=torch.float32)
    norm_kernel[(rows,)](x, weight, out, x.stride(0), width, triton.next_power_of_2(width), 1e-5)
    return out


def configure_reference(folder):
    library = Path(folder) / "rmsnorm.so"
    subprocess.run(["c++", "-std=c++17", "-O2", "-shared", "-fPIC",
                    str(Path(__file__).with_name("reference.cpp")), "-o", str(library)], check=True)
    ref = ctypes.CDLL(str(library)).rmsnorm_reference
    ref.restype = None
    ref.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_double]
    return ref


def suite(device, ref):
    generator = torch.Generator().manual_seed(42)
    cases = []
    for rows, width, pad in [(1, 1, 0), (3, 5, 2), (7, 64, 0), (3, 257, 9), (4, 1024, 0)]:
        backing = torch.randn(rows, width + pad, generator=generator)
        x = backing[:, :width]
        weight = torch.randn(width, generator=generator)
        if rows > 1:
            x[0].zero_()
        expected = torch.empty(rows, width)
        ref(x.data_ptr(), weight.data_ptr(), expected.data_ptr(), rows, width, x.stride(0), 1e-5)
        reference_torch = torch.nn.functional.rms_norm(x, (width,), weight, eps=1e-5)
        torch.testing.assert_close(reference_torch, expected, rtol=2e-5, atol=2e-6)
        actual = run_kernel(backing.to(device)[:, :width], weight.to(device)).cpu()
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        cases.append(dict(rows=rows, width=width, row_stride=width+pad,
                          max_abs_error=(actual-expected).abs().max().item()))
    return cases


def paired_times():
    torch.manual_seed(42)
    x = torch.randn(256, 1024, device="cuda")
    w = torch.randn(1024, device="cuda")
    methods = {"triton": lambda: run_kernel(x, w),
               "torch": lambda: torch.nn.functional.rms_norm(x, (1024,), w, eps=1e-5)}
    for fn in methods.values():
        for _ in range(10):
            fn()
    torch.cuda.synchronize()
    pairs = []
    for rnd in range(20):
        row = {}
        for name in (("torch", "triton") if rnd%2==0 else ("triton", "torch")):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(50):
                methods[name]()
            end.record()
            end.synchronize()
            row[name] = start.elapsed_time(end) / 50
        pairs.append(row)
    return {"shape":[256,1024], "ms_per_call":pairs,
            "median_paired_torch_over_triton":statistics.median(r["torch"]/r["triton"] for r in pairs)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    interpreter = os.getenv("TRITON_INTERPRET") == "1"
    if (args.device == "cpu") != interpreter:
        parser.error("Use TRITON_INTERPRET=1 for CPU or unset it for CUDA.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA device unavailable.")
    data = {"device":args.device,"interpreter":interpreter,"torch":str(torch.__version__),
            "triton":str(triton.__version__),"python":platform.python_version()}
    with tempfile.TemporaryDirectory() as temp:
        data["cases"] = suite(args.device, configure_reference(temp))
    if args.device == "cuda":
        data["gpu"] = torch.cuda.get_device_name()
        data["cuda_runtime"] = torch.version.cuda
        data["timing"] = paired_times()
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(args.output.read_text())


if __name__ == "__main__":
    main()
